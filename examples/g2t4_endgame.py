"""Claim 4: Final Game 2, turn 4. Should Evans' Groudon have used Eruption instead of Protect?

Position at the start of G2 T4, reconstructed from data/worlds_2016_masters_final_moves.csv:
  Evans: Bronzong (full HP, -1 Atk from Hitmontop's T3 Intimidate), Primal Groudon (full HP,
         came in after Kyogre fainted on T3, so not Intimidated). No Pokemon in reserve.
  Wolfe: Hitmontop (about 50% after T2's Origin Pulse; Eject Button used on T2; first turn
         since switching in on T3, so Fake Out works), Mega Rayquaza (full HP, Focus Sash,
         -1 Def/-1 SpD from T3's Dragon Ascent). Reserve: Primal Kyogre, poisoned (G2 T1).
  Field: Trick Room set on T3, so 4 turns left including this one (ends after T7, as in the log).
         Rayquaza Mega Evolves at the start of T4, so Delta Stream replaces Desolate Land
         before anyone moves: Evans' Eruption is NOT sun-boosted this turn.

HP values marked ESTIMATE must be replaced by the exact reconstruction (task T11).

Pruned before solving (each needs one line in the report):
  * Bronzong's Skill Swap: ability changes are not modelled (limitation, not a dominance argument).
  * Bronzong's Safeguard is kept: it now blocks the 10% Ice Beam freeze from Kyogre.
  * Bronzong still holds its Lum Berry (nothing statused it before T4).
  * Rayquaza is assumed to Mega Evolve on T4, as it did.

Run:  python examples/g2t4_endgame.py --turns 3 --hp-step 8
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
    "Bronzong": ["Gyro Ball", "Trick Room", "Safeguard"],
    "Rayquaza-Mega": ["Dragon Ascent", "Extreme Speed", "Swords Dance", "Protect"],
    "Hitmontop": ["Fake Out", "Close Combat", "Feint", "Wide Guard"],
    "Kyogre-Primal": ["Origin Pulse", "Water Spout", "Ice Beam", "Protect"],
}
EVANS_BROUGHT = ["Gengar-Mega", "Kyogre-Primal", "Groudon-Primal", "Bronzong"]
WOLFE_BROUGHT = ["Kyogre-Primal", "Rayquaza-Mega", "Raichu", "Hitmontop"]

# Slots: Evans (0 Bronzong, 1 Groudon); Wolfe (0 Hitmontop, 1 Rayquaza)
EVANS_ACTUAL = (("move", "Gyro Ball", 1), ("move", "Protect", None))
EVANS_CLAIM = (("move", "Gyro Ball", 1), ("move", "Eruption", None))
WOLFE_ACTUAL = (("move", "Fake Out", 0), ("move", "Swords Dance", None))


def label(joint) -> str:
    def one(a):
        if a[0] == "switch":
            return f"->{a[1]}"
        if a[0] == "none":
            return "-"
        return a[1] + ("" if a[2] is None else f"@{a[2]}")
    return " + ".join(one(a) for a in joint)


def build(turns: int, step: int, top_pct: float, kyogre_pct: float):
    g = DoublesGame(MOVESETS, (0, 0), hp_step=step)
    for n in EVANS_BROUGHT:
        g.register(EVANS, n)
    for n in WOLFE_BROUGHT:
        g.register(WOLFE, n)
    g.brought_max_hp = (sum(g.max_hp(EVANS, n) for n in EVANS_BROUGHT),
                        sum(g.max_hp(WOLFE, n) for n in WOLFE_BROUGHT))
    mx = lambda side, n: g.max_hp(side, n)  # noqa: E731
    pct = lambda side, n, p: g.snap(round(mx(side, n) * p / 100), mx(side, n))  # noqa: E731
    s0 = State(
        turns_left=turns,
        active=(
            (Mon("Bronzong", mx(EVANS, "Bronzong"), boosts=(-1, 0, 0, 0, 0), lum=True),
             Mon("Groudon-Primal", mx(EVANS, "Groudon-Primal"))),
            (Mon("Hitmontop", pct(WOLFE, "Hitmontop", top_pct), fresh=True),
             Mon("Rayquaza-Mega", mx(WOLFE, "Rayquaza-Mega"), boosts=(0, -1, 0, -1, 0), sash=True)),
        ),
        bench=((), (Mon("Kyogre-Primal", pct(WOLFE, "Kyogre-Primal", kyogre_pct), status="psn"),)),
        weather="wind",
        trick_room=4,
    )
    return g, s0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=3, help="turns before the timer rule decides the game")
    ap.add_argument("--hp-step", type=int, default=8, help="HP rounding step (1 = exact)")
    ap.add_argument("--top", type=float, default=50, help="Hitmontop HP %% (ESTIMATE: 'about 50%%')")
    ap.add_argument("--kyogre", type=float, default=60, help="Wolfe's Kyogre HP %% (ESTIMATE)")
    ap.add_argument("--full", action="store_true", help="build every stage matrix in full (slow; for checking)")
    ap.add_argument("--workers", type=int, default=1, help="processes for the root's child games")
    args = ap.parse_args()

    kw = dict(turns=args.turns, step=args.hp_step, top_pct=args.top, kyogre_pct=args.kyogre)
    g, s0 = build(**kw)
    if args.workers > 1:
        from parallel_root import ParallelRootGame
        game = ParallelRootGame.create(__file__, kw, g, s0, args.workers)
    else:
        game = StochasticGame(g.terminal, g.row_actions, g.col_actions, g._transition,
                              double_oracle=not args.full)
    t0 = time.time()
    v, sol = game.solve(s0)
    rows, cols = game.row_actions(s0), game.col_actions(s0)
    # only the two rows the claim is about, against every Wolfe reply
    M = np.full((len(rows), len(cols)), np.nan)
    for i in (rows.index(EVANS_ACTUAL), rows.index(EVANS_CLAIM)):
        M[i] = [game.entry(s0, rows[i], c) for c in cols]
    dt = time.time() - t0

    print(f"G2 T4, horizon {args.turns} turns, HP step {args.hp_step}, "
          f"Hitmontop {args.top}%, Kyogre {args.kyogre}% (estimates)")
    print(f"solved {len(game._memo)} states in {dt:.1f}s "
          f"({'double oracle' if game.double_oracle else 'full matrices'}); "
          f"root game {len(rows)}x{len(cols)}\n")
    print(f"Evans' equilibrium win probability V = {v:.4f}")
    print("Evans' optimal mix:")
    for r, p in zip(rows, sol.row):
        if p > 1e-6:
            print(f"  {p:.3f}  {label(r)}")
    print("Wolfe's optimal mix:")
    for c, p in zip(cols, sol.col):
        if p > 1e-6:
            print(f"  {p:.3f}  {label(c)}")

    i_act, i_claim, j_act = rows.index(EVANS_ACTUAL), rows.index(EVANS_CLAIM), cols.index(WOLFE_ACTUAL)
    print("\nClaim 4 (rows: Evans' options; 'guarantee' = worst case over all Wolfe replies):")
    for name, i in (("played  " + label(EVANS_ACTUAL), i_act), ("claimed " + label(EVANS_CLAIM), i_claim)):
        print(f"  {name:<40} vs Wolfe's actual: {M[i, j_act]:.4f}   guarantee: {M[i].min():.4f}"
              f"   vs Wolfe's eq. mix: {M[i] @ sol.col:.4f}")
    print(f"  (equilibrium value {v:.4f}; a row's loss is V minus its guarantee)")

    # report section 3.8: l_E(a) = V - (M beta*)_a and r(a) = max_a' M[a', b_t] - M[a, b_t]
    col = np.array([game.entry(s0, r, cols[j_act]) for r in rows])
    best = int(np.argmax(col))
    print(f"\nBest reply to Wolfe's actual move: {label(rows[best])} = {col[best]:.4f}")
    for name, i in (("played ", i_act), ("claimed", i_claim)):
        print(f"  {name} l_E = {v - M[i] @ sol.col:.4f}   r = {col[best] - col[i]:.4f}")
    if args.workers > 1:
        game.close()


if __name__ == "__main__":
    main()
