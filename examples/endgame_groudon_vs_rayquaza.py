"""Exact 1v1 endgame: Evans' Primal Groudon vs Wolfe's Mega Rayquaza.

This is close to the end of Final Game 1 (Evans' last Pokémon was Groudon, facing
Mega Rayquaza and Hitmontop), cut down to a 1v1 so it is exactly solvable.
It is a TEMPLATE for the real endgames: plug in the HP values you transcribe
from the VOD and extend the state to 2v1/2v2 the same way.

Modelled (Gen 6):
  * Delta Stream active (Rayquaza Mega Evolved after Groudon was in), so no sun boost,
    and Precipice Blades does nothing (Rayquaza is Flying) -> Groudon: Eruption, Fire Punch, Protect.
  * Rayquaza: Dragon Ascent (-1 Def/-1 SpD to itself on a hit), Extreme Speed, Swords Dance, Protect.
  * Rayquaza is faster and Extreme Speed has priority, so Rayquaza always moves first.
  * Eruption's power scales with Groudon's current HP (handled by the calc).
  * Focus Sash on Rayquaza (survives one hit at full HP on 1 HP).
  * Consecutive Protect succeeds with probability (1/3)^k after k consecutive successes.
  * 16 damage rolls, 1/16 crit at 1.5x, 100% accuracy for every move here.
  * HP is rounded to multiples of --hp-step (default 4 HP, about 2%) after every hit,
    and damage rolls are rounded the same way. With step 1 the model is exact but the
    state space explodes (a 4-turn solve does not finish in minutes); report the step
    you use and check the answer is stable when you halve it.
  * Timer: the game ends after HORIZON more turns; then the 2016 time-out rule (src/rules.py):
    more Pokemon left, then HP% over the max HP of all FOUR Pokemon brought, then total HP.
    The other six Pokemon are treated as fainted, so this is a stylised 1v1, not a real position.

Not modelled: Hitmontop (it is a 1v1), burn/flinch side effects, Red Orb/Primal
re-activation. Say so in the write-up.

Run:  python3 examples/endgame_groudon_vs_rayquaza.py --groudon 100 --rayquaza 100 --turns 5
"""
from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from damage import CRIT, DamageServer, calc_batch  # noqa: E402
from rules import timeout_value  # noqa: E402

EVANS_BROUGHT = ["Gengar-Mega", "Kyogre-Primal", "Groudon-Primal", "Bronzong"]
WOLFE_BROUGHT = ["Kyogre-Primal", "Rayquaza-Mega", "Raichu", "Hitmontop"]


def brought_max_hp():
    srv = DamageServer()
    return (sum(srv.stats("evans", n)["maxHP"] for n in EVANS_BROUGHT),
            sum(srv.stats("wolfe", n)["maxHP"] for n in WOLFE_BROUGHT))
from stochastic import StochasticGame  # noqa: E402

G = {"side": "evans", "name": "Groudon-Primal"}
R = {"side": "wolfe", "name": "Rayquaza-Mega"}
WEATHER = "Strong Winds"
ATK_STAGES = [0, 2, 4, 6]
DEF_STAGES = [0, -1, -2, -3, -4, -5, -6]


def snap(hp: int, step: int, cap: int) -> int:
    """Round to the nearest multiple of step; a Pokémon still standing keeps >= 1 step."""
    if hp <= 0:
        return 0
    return min(cap, max(step, step * round(hp / step)))


def build_tables(step: int = 1):
    """One batched calc for every (move, boost, HP) combination the game can reach."""
    probe = calc_batch([{"attacker": R, "defender": G, "move": "Extreme Speed",
                         "field": {"weather": WEATHER, "spread": False}},
                        {"attacker": G, "defender": R, "move": "Fire Punch",
                         "field": {"weather": WEATHER, "spread": False}}])
    g_max, r_max = probe[0]["defenderMaxHP"], probe[1]["defenderMaxHP"]

    reqs, keys = [], []
    for a in ATK_STAGES:
        for mv in ("Dragon Ascent", "Extreme Speed"):
            reqs.append({"attacker": {**R, "boosts": {"atk": a}}, "defender": G, "move": mv,
                         "field": {"weather": WEATHER, "spread": False}})
            keys.append(("R", mv, a))
    for d in DEF_STAGES:
        reqs.append({"attacker": G, "defender": {**R, "boosts": {"def": d}}, "move": "Fire Punch",
                     "field": {"weather": WEATHER, "spread": False}})
        keys.append(("G", "Fire Punch", d))
        for hp in range(1, g_max + 1):
            reqs.append({"attacker": {**G, "curHP": hp}, "defender": {**R, "boosts": {"spd": d}},
                         "move": "Eruption", "field": {"weather": WEATHER, "spread": False}})
            keys.append(("G", "Eruption", d, hp))
    res = calc_batch(reqs)
    table = {}
    for k, r in zip(keys, res):
        dist = {}
        for x in r["rolls"]:
            x = step * round(x / step)
            dist[x] = dist.get(x, 0) + (1 - CRIT) / 16
        for x in r["crit_rolls"]:
            x = step * round(x / step)
            dist[x] = dist.get(x, 0) + CRIT / 16
        table[k] = tuple(dist.items())
    return g_max, r_max, table


def make_game(g_max, r_max, table, horizon, step=1):
    e_all, w_all = brought_max_hp()
    # state = (turns_left, g_hp, r_hp, r_atk, r_def, sash, g_protects, r_protects)
    def terminal(s):
        t, g, r, *_ = s
        if g <= 0:
            return 0.0
        if r <= 0:
            return 1.0
        if t == 0:
            return timeout_value([g], e_all, [r], w_all)
        return None

    def row_actions(s):
        return ["Eruption", "Fire Punch", "Protect"]

    def col_actions(s):
        return ["Dragon Ascent", "Extreme Speed", "Swords Dance", "Protect"]

    def protect_outcomes(k, used):
        if not used:
            return [(1.0, False)]
        p = (1 / 3) ** k
        return [(p, True), (1 - p, False)] if p < 1 else [(1.0, True)]

    @lru_cache(maxsize=None)
    def transition(s, a, b):
        t, g, r, atk, df, sash, gk, rk = s
        out = {}
        for pg, g_prot in protect_outcomes(gk, a == "Protect"):
            for pr, r_prot in protect_outcomes(rk, b == "Protect"):
                base = pg * pr
                # --- Rayquaza moves first ---
                if b in ("Dragon Ascent", "Extreme Speed") and not g_prot:
                    r_branches = [(p, d, b == "Dragon Ascent") for d, p in table[("R", b, atk)]]
                else:
                    r_branches = [(1.0, 0, False)]
                new_atk = min(atk + 2, 6) if b == "Swords Dance" else atk
                for p1, dmg1, dropped in r_branches:
                    g2 = snap(g - dmg1, step, g_max)
                    df2 = max(df - 1, -6) if dropped else df
                    # --- Groudon moves second, if alive ---
                    if g2 > 0 and a != "Protect" and not r_prot:
                        key = ("G", "Eruption", df, g2) if a == "Eruption" else ("G", "Fire Punch", df)
                        g_branches = list(table[key])
                    else:
                        g_branches = [(0, 1.0)]
                    for dmg2, p2 in g_branches:
                        r2, sash2 = r, sash
                        if dmg2 > 0:
                            if sash and r == r_max and dmg2 >= r:
                                r2, sash2 = step, False  # 1 HP, shown as the smallest bucket
                            else:
                                r2 = snap(r - dmg2, step, r_max)
                        nxt = (t - 1, max(g2, 0), max(r2, 0), new_atk, df2, sash2,
                               gk + 1 if g_prot else 0, rk + 1 if r_prot else 0)
                        out[nxt] = out.get(nxt, 0) + base * p1 * p2
        return list((p, s2) for s2, p in out.items())

    return StochasticGame(terminal, row_actions, col_actions, transition)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groudon", type=float, default=100, help="Groudon HP %%")
    ap.add_argument("--rayquaza", type=float, default=100, help="Rayquaza HP %%")
    ap.add_argument("--atk", type=int, default=0, choices=ATK_STAGES, help="Rayquaza Attack stage")
    ap.add_argument("--turns", type=int, default=5, help="turns before the timer ends the game")
    ap.add_argument("--no-sash", action="store_true")
    ap.add_argument("--hp-step", type=int, default=4, help="HP rounding step (1 = exact)")
    args = ap.parse_args()

    g_max, r_max, table = build_tables(args.hp_step)
    g = snap(round(g_max * args.groudon / 100), args.hp_step, g_max)
    r = snap(round(r_max * args.rayquaza / 100), args.hp_step, r_max)
    if args.rayquaza >= 100:
        r = r_max  # keep "full HP" exact so the Focus Sash check works
    game = make_game(g_max, r_max, table, args.turns, args.hp_step)
    s0 = (args.turns, g, r, args.atk, 0, not args.no_sash, 0, 0)
    v, sol = game.solve(s0)
    print(f"Groudon {g}/{g_max} HP vs Mega Rayquaza {r}/{r_max} HP (+{args.atk} Atk), "
          f"{args.turns} turns left, sash={'on' if s0[5] else 'off'}")
    print(f"Evans' win probability under equilibrium play: {v:.4f}")
    if sol is not None:
        print(sol.pretty(game.row_actions(s0), game.col_actions(s0)))
    print(f"(solved {len(game._memo)} states, HP step {args.hp_step})")


if __name__ == "__main__":
    main()
