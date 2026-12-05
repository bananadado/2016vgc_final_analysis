"""Claim 1: Final Game 1, Turn 1 as a one-shot matrix game with uncertain payoffs.

Board (from Evans' report): Evans' Gengar + Primal Kyogre vs Wolfe's Rayquaza + Primal Kyogre,
Evans has Groudon and Bronzong in the back, Wolfe has Raichu and Hitmontop.

Actions after pruning (state the pruning argument in the report):
  Evans (row):    A  Sludge Bomb Kyogre + Thunder Kyogre          <- what he played
                  B  Sludge Bomb Kyogre + Origin Pulse
                  C  Sludge Bomb Kyogre + switch Kyogre -> Groudon   <- what he says was right
  Wolfe (column): X  switch Rayquaza -> Raichu + Water Spout        <- what he played
                  Y  Protect Rayquaza + Water Spout
                  Z  attack with Rayquaza + Water Spout

Each entry is Evans' WIN PROBABILITY from the position that results. These positions
have eight Pokemon alive and cannot be solved exactly, so each entry gets a RANGE
[low, high] with a one-line reason, in data/g1t1_payoff_ranges.csv (group judgement).
The script then reports which conclusions hold across all the ranges (plan, section 10):

  1. the equilibrium at the midpoints of the ranges;
  2. over 10,000 matrices sampled uniformly from the ranges: how often each of Evans'
     options can be part of an optimal strategy, and how often it is optimal on its own;
  3. what the actual choice (A) gives up against a best-responding Wolfe (its loss);
  4. thresholds: with the other entries at their midpoints, the value of each single
     entry at which switching (C) starts or stops being playable in an optimal strategy.

Run:  python examples/g1t1_matrix_game.py            (needs the ranges filled in)
      python examples/g1t1_matrix_game.py --demo     (MADE-UP ranges, only to show the output)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from matrix_game import solve  # noqa: E402
from sensitivity import max_weight, sample, thresholds  # noqa: E402

ROWS = ["A: SB Kyogre + Thunder", "B: SB Kyogre + Origin Pulse", "C: SB Kyogre + switch to Groudon"]
COLS = ["X: Ray -> Raichu + Spout", "Y: Protect Ray + Spout", "Z: Ray attacks + Spout"]
ACTUAL_ROW, CLAIM_ROW = 0, 2

DEMO_LOW = [[0.10, 0.45, 0.35], [0.25, 0.30, 0.25], [0.40, 0.20, 0.20]]  # MADE-UP
DEMO_HIGH = [[0.30, 0.65, 0.55], [0.45, 0.50, 0.45], [0.60, 0.40, 0.40]]  # MADE-UP


def read_ranges(path: Path):
    low, high = np.full((3, 3), np.nan), np.full((3, 3), np.nan)
    missing = []
    with open(path, newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            i, j = ROWS.index(rec["row"]), COLS.index(rec["col"])
            if not rec["low"].strip() or not rec["high"].strip():
                missing.append((rec["row"], rec["col"]))
                continue
            low[i, j], high[i, j] = float(rec["low"]), float(rec["high"])
            if not 0 <= low[i, j] <= high[i, j] <= 1:
                sys.exit(f"bad range for {rec['row']} / {rec['col']}: need 0 <= low <= high <= 1")
    return low, high, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="use MADE-UP ranges to show the output")
    ap.add_argument("--ranges", default=str(ROOT / "data" / "g1t1_payoff_ranges.csv"))
    ap.add_argument("--samples", type=int, default=10_000)
    args = ap.parse_args()

    if args.demo:
        print("*** DEMO: the ranges are invented placeholders, not analysis ***\n")
        low, high = np.array(DEMO_LOW), np.array(DEMO_HIGH)
    else:
        low, high, missing = read_ranges(Path(args.ranges))
        if missing:
            print("Ranges not filled in yet for:")
            for m in missing:
                print("  ", m)
            sys.exit("Fill data/g1t1_payoff_ranges.csv (low, high, reasoning), or run with --demo.")

    mid = (low + high) / 2
    sol = solve(mid)
    print("1. Equilibrium at the midpoints of the ranges")
    print(sol.pretty(ROWS, COLS))

    res = sample(low, high, n=args.samples)
    print(f"\n2. Over {args.samples} matrices sampled from the ranges")
    print(f"   value: mean {res['value'].mean():.3f}, 5%-95% [{np.quantile(res['value'], .05):.3f}, "
          f"{np.quantile(res['value'], .95):.3f}]")
    for r, name in enumerate(ROWS):
        print(f"   {name:<36} playable in an optimal strategy: {res['in_support'][:, r].mean():6.1%}   "
              f"optimal on its own: {res['pure_optimal'][:, r].mean():6.1%}")

    loss = res["loss"][:, ACTUAL_ROW]
    print(f"\n3. Loss of the actual choice ({ROWS[ACTUAL_ROW]}) against a best-responding Wolfe")
    print(f"   at midpoints: {sol.value - mid[ACTUAL_ROW].min():.3f};  over samples: mean {loss.mean():.3f}, "
          f"5%-95% [{np.quantile(loss, .05):.3f}, {np.quantile(loss, .95):.3f}]")
    print(f"   max weight of {ROWS[CLAIM_ROW][:1]} in an optimal strategy at midpoints: "
          f"{max_weight(mid, CLAIM_ROW):.3f}")

    print(f"\n4. Thresholds for {ROWS[CLAIM_ROW]} (others at midpoints)")
    th = thresholds(mid, low, high, CLAIM_ROW)
    if not th:
        print("   none: within the ranges, no single entry changes whether switching is playable")
    for i, j, t, before, after in th:
        state = lambda f: "playable" if f else "never optimal"  # noqa: E731
        print(f"   entry ({ROWS[i][:1]}, {COLS[j][:1]}): {state(before)} below {t:.4f}, {state(after)} above")


if __name__ == "__main__":
    main()
