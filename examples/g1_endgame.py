"""Final Game 1, the endgame from turn 8 or turn 9, solved to the END OF THE GAME CLOCK.

Why this endgame is special: the move log says the clock ran out after G1 T10 and Wolfe Glick
won 3-1 on Pokemon remaining. So from the start of T8 exactly 3 turns were left (2 from T9).
The horizon is the real one, not a cutoff, under the assumption that both players knew how many
turns they had left (VERIFY on the VOD: is the 15-min game clock shown on screen?).

Positions reconstructed from data/worlds_2016_masters_final_moves.csv and damage calcs:

  Start of T8 (3 turns left):
    Evans: Primal Groudon (199 max; Fake Out chip on G1 T2, 9-11 dmg -> ~189; -1 Atk from
           Hitmontop's Intimidate at the end of T7), Mega Gengar (fresh; HP ESTIMATE, see below).
           Bench: Bronzong on 8 HP (log, G1 T4), Lum Berry unused.
    Wolfe: Mega Rayquaza (full, Focus Sash, +2 Atk from T6 Swords Dance; Mega Evolves on T8, as it
           did), Hitmontop (fresh, entered end of T7; HP ESTIMATE, "left in red" by Origin Pulse
           on T4: calc 114-135 of 157 -> 22-43 left). Bench: Primal Kyogre (HP ESTIMATE:
           Sludge Bomb 54-64 on T1 plus Origin Pulse 43-51 on T4 -> ~96/201, no status).
    Field: Trick Room on its last turn (set T4); Delta Stream (Rayquaza Mega Evolves).
  Mega Gengar HP: on T1 Gengar Sludge Bombed Kyogre BEFORE Kyogre's Water Spout (Gengar is
    faster), so Spout came from ~143/201 HP: 130-154 vs Gengar's 145 HP. It survived (log), so it
    had about 1-15 HP left. Default 8.

  Start of T9 (2 turns left), after T8 as played (Dragon Ascent KO'd Bronzong as it switched in;
    Hitmontop's Fake Out flinched Groudon):
    Evans: Groudon (~179 after a second Fake Out), Gengar (re-entered, fresh).
    Wolfe: Rayquaza (+2 Atk, -1 Def, -1 SpD after Dragon Ascent), Hitmontop (not fresh). Bench Kyogre.
    Field: Trick Room over; Delta Stream.

Pruned: Skill Swap (not modelled). Everything else is in the action sets.
Run:  python examples/g1_endgame.py --turn 9 --hp-step 8
      python examples/g1_endgame.py --turn 8 --hp-step 16
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from doubles import EVANS, WOLFE, DoublesGame, Mon, State  # noqa: E402
from stochastic import StochasticGame  # noqa: E402

MOVESETS = {
    "Groudon-Primal": ["Eruption", "Precipice Blades", "Fire Punch", "Protect"],
    "Gengar-Mega": ["Sludge Bomb", "Will-O-Wisp", "Hidden Power Water", "Protect"],
    "Bronzong": ["Gyro Ball", "Trick Room", "Safeguard"],
    "Rayquaza-Mega": ["Dragon Ascent", "Extreme Speed", "Swords Dance", "Protect"],
    "Hitmontop": ["Fake Out", "Close Combat", "Feint", "Wide Guard"],
    "Kyogre-Primal": ["Water Spout", "Origin Pulse", "Ice Beam", "Protect"],
}
EVANS_BROUGHT = ["Gengar-Mega", "Kyogre-Primal", "Groudon-Primal", "Bronzong"]
WOLFE_BROUGHT = ["Kyogre-Primal", "Rayquaza-Mega", "Raichu", "Hitmontop"]
# slots: Evans (0 Groudon, 1 Gengar); Wolfe (0 Rayquaza, 1 Hitmontop)
WOLFE_ACTUAL = {8: (("move", "Dragon Ascent", 1), ("move", "Fake Out", 0)),
                9: (("move", "Dragon Ascent", 1), ("move", "Wide Guard", None))}
EVANS_ACTUAL_T9 = (("move", "Protect", None), ("move", "Will-O-Wisp", 0))


def label(joint) -> str:
    def one(a):
        if a[0] == "switch":
            return f"->{a[1]}"
        if a[0] == "none":
            return "-"
        return a[1] + ("" if a[2] is None else f"@{a[2]}")
    return " + ".join(one(a) for a in joint)


def build(turn, step, gengar_hp, top_hp, kyogre_hp):
    g = DoublesGame(MOVESETS, (0, 0), hp_step=step)
    for n in EVANS_BROUGHT:
        g.register(EVANS, n)
    for n in WOLFE_BROUGHT:
        g.register(WOLFE, n)
    g.brought_max_hp = (sum(g.max_hp(EVANS, n) for n in EVANS_BROUGHT),
                        sum(g.max_hp(WOLFE, n) for n in WOLFE_BROUGHT))
    mx = lambda side, n: g.max_hp(side, n)  # noqa: E731
    snap = lambda side, n, hp: g.snap(hp, mx(side, n))  # noqa: E731
    kyogre = Mon("Kyogre-Primal", snap(WOLFE, "Kyogre-Primal", kyogre_hp))
    if turn == 8:
        s0 = State(
            turns_left=3,
            active=((Mon("Groudon-Primal", snap(EVANS, "Groudon-Primal", 189), boosts=(-1, 0, 0, 0, 0)),
                     Mon("Gengar-Mega", gengar_hp, fresh=True)),
                    (Mon("Rayquaza-Mega", mx(WOLFE, "Rayquaza-Mega"), boosts=(2, 0, 0, 0, 0), sash=True),
                     Mon("Hitmontop", snap(WOLFE, "Hitmontop", top_hp), fresh=True))),
            bench=((Mon("Bronzong", 8, lum=True),), (kyogre,)),
            weather="wind", trick_room=1)
    else:
        s0 = State(
            turns_left=2,
            active=((Mon("Groudon-Primal", snap(EVANS, "Groudon-Primal", 179), boosts=(-1, 0, 0, 0, 0)),
                     Mon("Gengar-Mega", gengar_hp, fresh=True)),
                    (Mon("Rayquaza-Mega", mx(WOLFE, "Rayquaza-Mega"), boosts=(2, -1, 0, -1, 0), sash=True),
                     Mon("Hitmontop", snap(WOLFE, "Hitmontop", top_hp)))),
            bench=((), (kyogre,)),
            weather="wind", trick_room=0)
    return g, s0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turn", type=int, choices=(8, 9), default=9)
    ap.add_argument("--hp-step", type=int, default=8)
    ap.add_argument("--gengar", type=int, default=8, help="Mega Gengar HP (ESTIMATE, 1-15)")
    ap.add_argument("--top", type=int, default=30, help="Hitmontop HP (ESTIMATE, 22-43 of 157)")
    ap.add_argument("--kyogre", type=int, default=96, help="Wolfe's Kyogre HP (ESTIMATE, of 201)")
    ap.add_argument("--workers", type=int, default=1, help="processes for the root's child games")
    args = ap.parse_args()

    kw = dict(turn=args.turn, step=args.hp_step, gengar_hp=args.gengar, top_hp=args.top, kyogre_hp=args.kyogre)
    g, s0 = build(**kw)
    if args.workers > 1:
        from parallel_root import ParallelRootGame
        game = ParallelRootGame.create(__file__, kw, g, s0, args.workers)
    else:
        game = StochasticGame(g.terminal, g.row_actions, g.col_actions, g._transition, double_oracle=True)
    t0 = time.time()
    v, sol = game.solve(s0)
    rows, cols = game.row_actions(s0), game.col_actions(s0)
    print(f"G1 T{args.turn}, {s0.turns_left} turns to the clock, HP step {args.hp_step}, "
          f"Gengar {args.gengar}, Hitmontop {args.top}, Kyogre {args.kyogre} (estimates)")
    print(f"solved {len(game._memo) + len(getattr(game, 'child_values', {}))} states (root + children; workers' memo not counted) in {time.time() - t0:.1f}s; root game {len(rows)}x{len(cols)}\n")
    print(f"Evans' equilibrium win probability V = {v:.4f}")
    for who, acts, mix in (("Evans", rows, sol.row), ("Wolfe", cols, sol.col)):
        print(f"{who}'s optimal mix:")
        for a, p in zip(acts, mix):
            if p > 1e-6:
                print(f"  {p:.3f}  {label(a)}")

    j = cols.index(WOLFE_ACTUAL[args.turn])
    print(f"\nEvans' rows against Wolfe's actual move ({label(cols[j])}), and each row's guarantee:")
    picks = [r for r in rows if args.turn == 8 and r[1][0] == "switch"] or [EVANS_ACTUAL_T9]
    col = np.array([game.entry(s0, r, cols[j]) for r in rows])
    best = int(np.argmax(col))
    print(f"  best reply to Wolfe's actual move: {label(rows[best])} = {col[best]:.4f}")
    for r in picks:
        vals = np.array([game.entry(s0, r, c) for c in cols])
        print(f"  {label(r):<45} vs actual {vals[j]:.4f}   guarantee {vals.min():.4f}   "
              f"loss {v - vals.min():.4f}   l_E {v - vals @ sol.col:.4f}   r {col[best] - vals[j]:.4f}")
    if args.workers > 1:
        game.close()


if __name__ == "__main__":
    main()
