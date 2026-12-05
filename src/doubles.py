"""Gen 6 doubles battle as a finite-horizon zero-sum stochastic game.

This module only knows how ONE TURN plays out: given a state and both players'
joint actions, it returns the exact list of (probability, next state). The
generic solver in stochastic.py does the game theory (backward induction over
stage matrix games, each solved by the LP in matrix_game.py).

Mechanics are checked against Pokemon Showdown's simulator source (sim/battle-actions.ts,
data/moves.ts, data/conditions.ts and the data/mods/gen6 overrides), cited as [PS] below.

Modelled (Gen 6 / ORAS):
  * Turn order: switches first (faster first), then by priority bracket, then by
    Speed with stat stages and paralysis (x0.25 in Gen 6 [PS gen6 conditions]);
    Trick Room reverses Speed inside a bracket. Order is fixed at the start of the
    turn. Speed ties branch with equal probability.
  * Priorities: Protect +4, Fake Out +3, Wide Guard +3, Extreme Speed +2, Feint +2,
    Trick Room -7, everything else 0.
  * Damage: @smogon/calc rolls (burn halves physical damage inside the calc). Each
    hit independently: miss with prob 1-accuracy, else crit with prob 1/16 (crit
    rolls), else one of 16 equally likely rolls. The 0.75 spread modifier applies when
    a spread move has more than one target, counting protected targets [PS: spreadHit
    is set before the Protect check].
  * Single-target moves aimed at an empty slot retarget to the other foe.
  * Stall counter [PS 'stall']: Protect succeeds with prob (1/3)^k, where k counts
    consecutive turns of successful Protect OR Wide Guard (Wide Guard never fails in
    Gen 6 but adds to the counter). Protect / Wide Guard fail if nothing moves after
    them. Feint (+2) hits through Protect and lifts it and the side's Wide Guard;
    the broken Protect still counts for the counter.
  * Wide Guard protects its side from damaging spread moves.
  * Fake Out only on the user's first move action since entering [PS activeMoveActions];
    flinches a target that has not moved yet.
  * Before moving [PS onBeforeMove order]: frozen (thaws with prob 1/5, else no move),
    then flinch, then paralysis (no move with prob 1/4).
  * Status: burn (1/8 per turn in Gen 6), poison (1/8), paralysis, freeze. One status
    at a time; immunities: Fire to burn, Poison/Steel to poison, Electric to paralysis,
    Ice to freeze, no freezing in harsh sunshine; Safeguard (5 turns) blocks status from
    foes. Lum Berry cures a new status at once (single use). A damaging Fire move thaws
    a frozen target.
  * Status sources: Will-O-Wisp (85%, burn), Nuzzle (paralysis), secondary chances:
    Fire Punch 10% burn, Ice Beam 10% freeze, Sludge Bomb 30% poison. Secondaries only
    when the hit connects and the target survives.
  * Dragon Ascent and Close Combat lower the user's Def and SpD by 1 after hitting.
    Swords Dance +2 Atk. Stages capped at +-6.
  * Focus Sash: at full HP a hit that would KO leaves 1 HP (once).
  * Intimidate on entry: each active foe -1 Atk.
  * Primal/Delta Stream weather: set on entry, ends when its holder leaves the field
    (no other holder active), replaced by another such weather on entry. Damaging Fire
    moves fail in Heavy Rain, damaging Water moves fail in Harsh Sunshine.
  * Trick Room: 5 turns including the turn it is set; using it while active ends it.
  * Faint replacement: forced when there is no choice; otherwise a separate
    simultaneous 'replace' stage game (both players choose who comes in where).
  * The game ends as soon as one side has no Pokemon left; at turns_left == 0 the
    2016 time-out rule (rules.py) decides it.

Not modelled (state in the report): Skill Swap (needs abilities as state); the Gen 6
rule that a Mega Evolving Pokemon moves at its pre-Mega Speed that turn (Rayquaza is
the fastest Pokemon in both forms in our positions, so the order is unchanged);
Lightning Rod and Eject Button (not present in the positions solved); hidden information.
"""
from __future__ import annotations

import itertools
from functools import lru_cache
from typing import NamedTuple

from damage import CRIT, DamageServer
from rules import timeout_value


def replace(obj, **changes):
    """Copy of a NamedTuple with some fields changed (NamedTuples hash and copy in C)."""
    return obj._replace(**changes)


EVANS, WOLFE = 0, 1
SIDE_NAME = ("evans", "wolfe")
CALC_WEATHER = {"": None, "sun": "Harsh Sunshine", "rain": "Heavy Rain", "wind": "Strong Winds"}
WEATHER_SETTER = {"Kyogre-Primal": "rain", "Groudon-Primal": "sun", "Rayquaza-Mega": "wind"}
INTIMIDATORS = {"Hitmontop"}
ATK, DEF, SPA, SPD, SPE = range(5)
STAGE_KEYS = ("atk", "def", "spa", "spd", "spe")
STATUS_IMMUNE_TYPES = {"brn": {"Fire"}, "psn": {"Poison", "Steel"}, "par": {"Electric"}, "frz": {"Ice"}}
RESIDUAL = {"brn": 8, "psn": 8}  # 1/8 max HP per turn in Gen 6


class MoveInfo(NamedTuple):
    # kind: 'single' | 'spread' | 'status' | 'protect' | 'wideguard' | 'self'
    #       | 'trickroom' | 'safeguard'
    kind: str
    priority: int = 0
    accuracy: float = 1.0
    type: str = ""
    effect: tuple = ()           # (chance, status): secondary for damaging moves, primary for 'status'


MOVES = {
    # Evans
    "Eruption": MoveInfo("spread", 0, 1.0, "Fire"),
    "Precipice Blades": MoveInfo("spread", 0, 0.85, "Ground"),
    "Fire Punch": MoveInfo("single", 0, 1.0, "Fire", (0.1, "brn")),
    "Gyro Ball": MoveInfo("single", 0, 1.0, "Steel"),
    "Trick Room": MoveInfo("trickroom", -7),
    "Safeguard": MoveInfo("safeguard"),
    "Will-O-Wisp": MoveInfo("status", 0, 0.85, "Fire", (1.0, "brn")),
    "Sludge Bomb": MoveInfo("single", 0, 1.0, "Poison", (0.3, "psn")),
    "Hidden Power Water": MoveInfo("single", 0, 1.0, "Water"),
    # Wolfe
    "Dragon Ascent": MoveInfo("single", 0, 1.0, "Flying"),
    "Extreme Speed": MoveInfo("single", 2, 1.0, "Normal"),
    "Swords Dance": MoveInfo("self"),
    "Fake Out": MoveInfo("single", 3, 1.0, "Normal"),
    "Close Combat": MoveInfo("single", 0, 1.0, "Fighting"),
    "Feint": MoveInfo("single", 2, 1.0, "Normal"),
    "Wide Guard": MoveInfo("wideguard", 3),
    "Origin Pulse": MoveInfo("spread", 0, 0.85, "Water"),
    "Water Spout": MoveInfo("spread", 0, 1.0, "Water"),
    "Ice Beam": MoveInfo("single", 0, 1.0, "Ice", (0.1, "frz")),
    "Nuzzle": MoveInfo("single", 0, 1.0, "Electric", (1.0, "par")),
    # shared
    "Protect": MoveInfo("protect", 4),
}
SELF_DROP = {"Dragon Ascent", "Close Combat"}
HP_POWERED = {"Eruption", "Water Spout"}


class Mon(NamedTuple):
    name: str                      # key into teams.json (in-battle form)
    hp: int                        # 0 = fainted
    boosts: tuple = (0, 0, 0, 0, 0)
    status: str = ""               # '', 'psn', 'brn', 'par', 'frz'
    sash: bool = False             # Focus Sash still held
    lum: bool = False              # Lum Berry still held
    protects: int = 0              # stall counter: consecutive turns of successful Protect/Wide Guard
    fresh: bool = False            # Fake Out allowed this turn


class State(NamedTuple):
    turns_left: int
    active: tuple                  # (evans (slot0, slot1), wolfe (slot0, slot1)); Mon or None
    bench: tuple                   # (evans tuple[Mon], wolfe tuple[Mon]), sorted by name
    weather: str = ""              # '', 'sun', 'rain', 'wind'
    trick_room: int = 0            # turns of Trick Room left, including this one
    safeguard: tuple = (0, 0)      # turns of Safeguard left on each side
    phase: str = "move"            # 'move' or 'replace' (choosing who replaces a fainted Pokemon)


class _Turn(NamedTuple):
    """Per-turn bookkeeping that matters only until the end of the turn."""
    protected: frozenset = frozenset()     # {(side, slot)} currently protected
    stalled: frozenset = frozenset()       # {(side, slot)} whose stall counter goes up
    wideguard: frozenset = frozenset()     # {side}
    flinched: frozenset = frozenset()      # {(side, slot)}
    entered: frozenset = frozenset()       # {(side, slot)} switched in this turn
    over: bool = False                     # a side was wiped out mid-turn


def _stage_mult(s: int) -> float:
    return (2 + s) / 2 if s >= 0 else 2 / (2 - s)


class DoublesGame:
    """Static data (sets, stats, movesets, rounding) plus the transition function.

    movesets: {name: [move, ...]} for the Pokemon that can appear, already pruned.
    brought_max_hp: (Evans' total max HP of all four brought, Wolfe's) for the timer rule.
    hp_step: HP is rounded to multiples of this after every change (1 = exact).
    """

    def __init__(self, movesets: dict, brought_max_hp: tuple[int, int], hp_step: int = 1,
                 server: DamageServer | None = None):
        self.server = server or DamageServer()
        self.movesets = movesets
        self.brought_max_hp = brought_max_hp
        self.hp_step = hp_step
        self.fail_if_last = True   # Protect/Wide Guard fail when nothing moves after them [PS willAct]
        self._stats = {}
        self.dist = lru_cache(maxsize=None)(self._dist)
        self.transition = lru_cache(maxsize=None)(self._transition)

    # ---------------- static data ----------------

    def register(self, side: int, name: str):
        if (side, name) not in self._stats:
            self._stats[(side, name)] = self.server.stats(SIDE_NAME[side], name)

    def max_hp(self, side: int, name: str) -> int:
        return self._stats[(side, name)]["maxHP"]

    def types(self, side: int, name: str) -> set:
        return set(self._stats[(side, name)]["types"])

    def speed(self, side: int, mon: Mon) -> float:
        spe = self._stats[(side, mon.name)]["stats"]["spe"] * _stage_mult(mon.boosts[SPE])
        return spe * 0.25 if mon.status == "par" else spe

    def snap(self, hp: int, cap: int) -> int:
        """Round HP to the grid; a Pokemon still standing keeps at least 1 HP; full HP stays exact."""
        if hp <= 0:
            return 0
        if hp >= cap:
            return cap
        return min(cap, max(1, self.hp_step * round(hp / self.hp_step)))

    def _dist(self, aside: int, attacker: Mon, dside: int, defender: Mon, move: str,
              weather: str, spread: bool) -> tuple:
        """((damage, prob), ...) for one hit that connects (accuracy handled by the caller)."""
        a = {"side": SIDE_NAME[aside], "name": attacker.name, "status": attacker.status,
             "boosts": dict(zip(STAGE_KEYS, attacker.boosts))}
        if move in HP_POWERED:
            a["curHP"] = attacker.hp
        d = {"side": SIDE_NAME[dside], "name": defender.name, "status": defender.status,
             "boosts": dict(zip(STAGE_KEYS, defender.boosts))}
        r = self.server.calc(a, d, move, weather=CALC_WEATHER[weather], spread=spread)
        out = {}
        for x in r["rolls"]:
            out[x] = out.get(x, 0.0) + (1 - CRIT) / 16
        for x in r["crit_rolls"]:
            out[x] = out.get(x, 0.0) + CRIT / 16
        return tuple(sorted(out.items()))

    # ---------------- actions ----------------

    def mon_actions(self, s: State, side: int, slot: int) -> list:
        m = s.active[side][slot]
        if m is None:
            return [("none",)]
        foe = 1 - side
        foes = [j for j in (0, 1) if s.active[foe][j] is not None]
        acts = []
        for mv in self.movesets[m.name]:
            info = MOVES[mv]
            if mv == "Fake Out" and not m.fresh:
                continue
            if info.kind in ("single", "status"):
                acts += [("move", mv, j) for j in foes]
            else:
                acts.append(("move", mv, None))
        acts += [("switch", b.name) for b in s.bench[side]]
        return acts

    def replace_actions(self, s: State, side: int) -> list:
        """Who comes in where, after a faint. Each action is a tuple of ('place', slot, name)."""
        empty = [j for j in (0, 1) if s.active[side][j] is None]
        names = [b.name for b in s.bench[side]]
        k = min(len(empty), len(names))
        if k == 0:
            return [("none",)]
        return [tuple(("place", j, n) for j, n in zip(slots, chosen))
                for slots in itertools.combinations(empty, k)
                for chosen in itertools.permutations(names, k)]

    def side_actions(self, s: State, side: int) -> list:
        if s.phase == "replace":
            return self.replace_actions(s, side)
        a0, a1 = self.mon_actions(s, side, 0), self.mon_actions(s, side, 1)
        return [(x, y) for x, y in itertools.product(a0, a1)
                if not (x[0] == "switch" and y[0] == "switch" and x[1] == y[1])]

    def row_actions(self, s: State) -> list:
        return self.side_actions(s, EVANS)

    def col_actions(self, s: State) -> list:
        return self.side_actions(s, WOLFE)

    # ---------------- terminal ----------------

    def terminal(self, s: State):
        alive = [sum(m is not None for m in s.active[k]) + len(s.bench[k]) for k in (EVANS, WOLFE)]
        if alive[WOLFE] == 0:
            return 1.0
        if alive[EVANS] == 0:
            return 0.0
        if s.turns_left <= 0:
            hp = [[m.hp for m in s.active[k] if m is not None] + [m.hp for m in s.bench[k]]
                  for k in (EVANS, WOLFE)]
            return timeout_value(hp[EVANS], self.brought_max_hp[EVANS], hp[WOLFE], self.brought_max_hp[WOLFE])
        return None

    # ---------------- state edits ----------------

    @staticmethod
    def _set(s: State, side: int, slot: int, mon: Mon | None) -> State:
        act = list(s.active)
        pair = list(act[side])
        pair[slot] = mon
        act[side] = tuple(pair)
        return replace(s, active=tuple(act))

    def _weather_after_leave(self, s: State, leaving: Mon) -> str:
        w = WEATHER_SETTER.get(leaving.name)
        if w is None or w != s.weather:
            return s.weather
        holders = [m for k in (EVANS, WOLFE) for m in s.active[k]
                   if m is not None and m is not leaving and WEATHER_SETTER.get(m.name) == w]
        return s.weather if holders else ""

    def _enter(self, s: State, side: int, slot: int, mon: Mon) -> State:
        """Put mon into an empty slot and apply entry abilities."""
        mon = replace(mon, boosts=(0, 0, 0, 0, 0), protects=0, fresh=True)
        s = self._set(s, side, slot, mon)
        if mon.name in WEATHER_SETTER:
            s = replace(s, weather=WEATHER_SETTER[mon.name])
        if mon.name in INTIMIDATORS:
            foe = 1 - side
            for j in (0, 1):
                f = s.active[foe][j]
                if f is not None:
                    b = list(f.boosts)
                    b[ATK] = max(-6, b[ATK] - 1)
                    s = self._set(s, foe, j, replace(f, boosts=tuple(b)))
        return s

    def _faint(self, s: State, side: int, slot: int) -> State:
        mon = s.active[side][slot]
        s = replace(s, weather=self._weather_after_leave(s, mon))
        return self._set(s, side, slot, None)

    @staticmethod
    def _wiped(s: State, side: int) -> bool:
        return all(m is None for m in s.active[side]) and not s.bench[side]

    def can_status(self, s: State, side: int, mon: Mon | None, status: str) -> bool:
        if mon is None or mon.status:
            return False
        if self.types(side, mon.name) & STATUS_IMMUNE_TYPES[status]:
            return False
        if status == "frz" and s.weather == "sun":
            return False
        return s.safeguard[side] == 0

    def _give_status(self, s: State, side: int, slot: int, status: str) -> State:
        m = s.active[side][slot]
        m = replace(m, lum=False) if m.lum else replace(m, status=status)  # Lum cures at once
        return self._set(s, side, slot, m)

    # ---------------- one turn ----------------

    def _order(self, s: State, a, b) -> list[tuple[float, list]]:
        """All move orders with their probabilities (several only when Speeds tie)."""
        entries = []
        for side, joint in ((EVANS, a), (WOLFE, b)):
            for slot, act in enumerate(joint):
                if act[0] != "move":
                    continue
                spe = self.speed(side, s.active[side][slot])
                entries.append((MOVES[act[1]].priority, -spe if s.trick_room > 0 else spe, side, slot, act))
        entries.sort(key=lambda e: (-e[0], -e[1]))
        groups = [list(g) for _, g in itertools.groupby(entries, key=lambda e: (e[0], e[1]))]
        orders = [(1.0, [])]
        for g in groups:
            perms = list(itertools.permutations(g)) if len(g) > 1 else [tuple(g)]
            orders = [(p / len(perms), o + [(e[2], e[3], e[4]) for e in perm])
                      for p, o in orders for perm in perms]
        return orders

    def _switches(self, s: State, a, b) -> tuple[State, frozenset]:
        sw = []
        for side, joint in ((EVANS, a), (WOLFE, b)):
            for slot, act in enumerate(joint):
                if act[0] == "switch":
                    sw.append((self.speed(side, s.active[side][slot]), side, slot, act[1]))
        entered = set()
        for _, side, slot, name in sorted(sw, reverse=True):
            out = s.active[side][slot]
            incoming = next(m for m in s.bench[side] if m.name == name)
            bench = [m for m in s.bench[side] if m.name != name]
            bench.append(replace(out, boosts=(0, 0, 0, 0, 0), protects=0, fresh=False))
            benches = list(s.bench)
            benches[side] = tuple(sorted(bench, key=lambda m: m.name))
            s = replace(s, bench=tuple(benches), weather=self._weather_after_leave(s, out))
            s = self._set(s, side, slot, None)
            s = self._enter(s, side, slot, incoming)
            entered.add((side, slot))
        return s, frozenset(entered)

    def _apply(self, s: State, t: _Turn, side: int, slot: int, act, last: bool) -> list:
        """Branches after one Pokemon's turn: first whether it gets to move at all."""
        user = s.active[side][slot]
        if t.over or user is None:
            return [(1.0, s, t)]
        out = []
        pre = [(1.0, s)]
        if user.status == "frz":  # thaw check comes first
            pre = [(0.2, self._set(s, side, slot, replace(user, status="")))]
            out.append((0.8, s, t))
        for p, st in pre:
            if (side, slot) in t.flinched:
                out.append((p, st, t))
                continue
            if st.active[side][slot].status == "par":
                out.append((0.25 * p, st, t))
                p *= 0.75
            out += [(p * q, st2, t2) for q, st2, t2 in self._execute(st, t, side, slot, act, last)]
        return out

    def _execute(self, s: State, t: _Turn, side: int, slot: int, act, last: bool) -> list:
        user = s.active[side][slot]
        mv, target = act[1], act[2]
        info = MOVES[mv]
        foe = 1 - side

        if info.kind == "self":  # Swords Dance
            b = list(user.boosts)
            b[ATK] = min(6, b[ATK] + 2)
            return [(1.0, self._set(s, side, slot, replace(user, boosts=tuple(b))), t)]
        if info.kind == "trickroom":
            return [(1.0, replace(s, trick_room=0 if s.trick_room > 0 else 5), t)]
        if info.kind == "safeguard":
            if s.safeguard[side] > 0:
                return [(1.0, s, t)]  # fails while already up
            sg = list(s.safeguard)
            sg[side] = 5
            return [(1.0, replace(s, safeguard=tuple(sg)), t)]
        if info.kind == "wideguard":
            if last and self.fail_if_last:
                return [(1.0, s, t)]  # fails if nothing moves after it
            return [(1.0, s, replace(t, wideguard=t.wideguard | {side}, stalled=t.stalled | {(side, slot)}))]
        if info.kind == "protect":
            if last and self.fail_if_last:
                return [(1.0, s, t)]
            p = (1 / 3) ** user.protects
            ok = (p, s, replace(t, protected=t.protected | {(side, slot)}, stalled=t.stalled | {(side, slot)}))
            return [ok] if p >= 1 else [ok, (1 - p, s, t)]

        # ---- moves aimed at foes ----
        if info.kind in ("single", "spread") and (
                (info.type == "Fire" and s.weather == "rain") or (info.type == "Water" and s.weather == "sun")):
            return [(1.0, s, t)]  # damaging move evaporates / fizzles
        if info.kind in ("single", "status"):
            slots = [target] if s.active[foe][target] is not None else []
            if not slots:
                slots = [j for j in (0, 1) if s.active[foe][j] is not None][:1]
        else:
            slots = [j for j in (0, 1) if s.active[foe][j] is not None]
        if not slots:
            return [(1.0, s, t)]
        spread = info.kind == "spread" and len(slots) > 1

        if mv == "Feint":  # lifts the target's Protect and its side's Wide Guard
            t = replace(t, protected=t.protected - {(foe, j) for j in slots},
                        wideguard=t.wideguard - {foe})
        hit_slots = [j for j in slots
                     if (foe, j) not in t.protected and not (info.kind == "spread" and foe in t.wideguard)]

        if info.kind == "status":  # Will-O-Wisp
            out = []
            for j in hit_slots:
                if not self.can_status(s, foe, s.active[foe][j], info.effect[1]):
                    return [(1.0, s, t)]
                out = [(info.accuracy, self._give_status(s, foe, j, info.effect[1]), t)]
                if info.accuracy < 1:
                    out.append((1 - info.accuracy, s, t))
            return out or [(1.0, s, t)]

        # damage tables use the state as it was when the move started (simultaneous spread hits)
        tables = {j: self.dist(side, user, foe, s.active[foe][j], mv, s.weather, spread) for j in hit_slots}
        branches = [(1.0, s, False)]  # (prob, state, did the move connect with anyone)
        for j in hit_slots:
            outcomes = [(1 - info.accuracy, None)] if info.accuracy < 1 else []
            outcomes += [(info.accuracy * q, d) for d, q in tables[j]]
            new = {}
            for p, st, hit in branches:
                for q, dmg in outcomes:
                    if dmg is None or dmg <= 0:  # miss, or immune (0 damage)
                        new[(st, hit)] = new.get((st, hit), 0.0) + p * q
                        continue
                    for r, st2 in self._hit(st, foe, j, dmg, info):
                        new[(st2, True)] = new.get((st2, True), 0.0) + p * q * r
            branches = [(p, st, hit) for (st, hit), p in new.items()]

        out = []
        for p, st, hit in branches:
            t2 = t
            if hit and mv in SELF_DROP and st.active[side][slot] is not None:
                u = st.active[side][slot]
                b = list(u.boosts)
                b[DEF], b[SPD] = max(-6, b[DEF] - 1), max(-6, b[SPD] - 1)
                st = self._set(st, side, slot, replace(u, boosts=tuple(b)))
            if mv == "Fake Out" and hit:
                t2 = replace(t2, flinched=t2.flinched | {(foe, j) for j in hit_slots})
            if self._wiped(st, foe):
                t2 = replace(t2, over=True)
            out.append((p, st, t2))
        return out

    def _hit(self, s: State, foe: int, j: int, dmg: int, info: MoveInfo) -> list[tuple[float, State]]:
        """Apply dmg to (foe, j), then the move's secondary effect if the target survives."""
        tgt = s.active[foe][j]
        cap = self.max_hp(foe, tgt.name)
        if tgt.sash and tgt.hp == cap and dmg >= tgt.hp:
            tgt = replace(tgt, hp=1, sash=False)
        elif dmg >= tgt.hp:
            return [(1.0, self._faint(s, foe, j))]
        else:
            tgt = replace(tgt, hp=self.snap(tgt.hp - dmg, cap))
        if tgt.status == "frz" and info.type == "Fire":
            tgt = replace(tgt, status="")
        s = self._set(s, foe, j, tgt)
        if info.effect and self.can_status(s, foe, tgt, info.effect[1]):
            chance, status = info.effect
            hit = (chance, self._give_status(s, foe, j, status))
            return [hit] if chance >= 1 else [hit, (1 - chance, s)]
        return [(1.0, s)]

    def _end_of_turn(self, s: State, t: _Turn) -> State:
        if t.over:
            return replace(s, turns_left=s.turns_left - 1)
        # residual damage: poison and burn, 1/8 max HP each in Gen 6
        for side in (EVANS, WOLFE):
            for j in (0, 1):
                m = s.active[side][j]
                if m is not None and m.status in RESIDUAL:
                    cap = self.max_hp(side, m.name)
                    hp = m.hp - max(1, cap // RESIDUAL[m.status])
                    s = self._faint(s, side, j) if hp <= 0 else self._set(s, side, j, replace(m, hp=self.snap(hp, cap)))
        # counters
        for side in (EVANS, WOLFE):
            for j in (0, 1):
                m = s.active[side][j]
                if m is None:
                    continue
                stall = m.protects + 1 if (side, j) in t.stalled else 0
                fresh = m.fresh and (side, j) in t.entered
                s = self._set(s, side, j, replace(m, protects=stall, fresh=fresh))
        s = replace(s, trick_room=max(0, s.trick_room - 1), turns_left=s.turns_left - 1,
                    safeguard=tuple(max(0, x - 1) for x in s.safeguard))
        # replacements: a real choice for either side -> separate 'replace' stage game
        sides = [k for k in (EVANS, WOLFE) if s.bench[k] and any(m is None for m in s.active[k])]
        if any(len(s.bench[k]) > sum(m is None for m in s.active[k]) for k in sides):
            return replace(s, phase="replace")
        forced = {k: self.replace_actions(s, k)[0] for k in sides}
        return self._place(s, forced.get(EVANS, ("none",)), forced.get(WOLFE, ("none",)))

    def _place(self, s: State, a, b) -> State:
        """Bring in replacements (faster first, for entry-ability order) and resume moves."""
        entries = []
        for side, choice in ((EVANS, a), (WOLFE, b)):
            if choice == ("none",):
                continue
            for _, j, name in choice:
                m = next(x for x in s.bench[side] if x.name == name)
                entries.append((self.speed(side, m), side, j, m))
        benches = list(s.bench)
        for _, side, _, m in entries:
            benches[side] = tuple(x for x in benches[side] if x.name != m.name)
        s = replace(s, bench=tuple(benches), phase="move")
        for _, side, j, m in sorted(entries, key=lambda e: -e[0]):
            s = self._enter(s, side, j, m)
        return s

    def _transition(self, s: State, a, b) -> list[tuple[float, State]]:
        if s.phase == "replace":
            return [(1.0, self._place(s, a, b))]
        s1, entered = self._switches(s, a, b)
        result: dict[State, float] = {}
        for p_order, order in self._order(s, a, b):
            branches = {(s1, _Turn(entered=entered)): p_order}
            for k, (side, slot, act) in enumerate(order):
                last = k == len(order) - 1
                new = {}
                for (st, t), p in branches.items():
                    for q, st2, t2 in self._apply(st, t, side, slot, act, last):
                        new[(st2, t2)] = new.get((st2, t2), 0.0) + p * q
                branches = new
            for (st, t), p in branches.items():
                st2 = self._end_of_turn(st, t)
                result[st2] = result.get(st2, 0.0) + p
        return [(p, st) for st, p in result.items()]
