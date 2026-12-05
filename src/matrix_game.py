"""Two-player zero-sum matrix games.

A[i, j] is the payoff to the ROW player (the maximiser) when row plays i and
column plays j. In this project the row player is usually Evans and the payoff is
his probability of winning the game from the resulting position.

solve(A) returns the minimax value and an optimal mixed strategy for each player,
found by linear programming (von Neumann's minimax theorem guarantees both exist).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class Solution:
    value: float
    row: np.ndarray  # optimal mixed strategy for the row player
    col: np.ndarray  # optimal mixed strategy for the column player

    def pretty(self, row_labels=None, col_labels=None) -> str:
        rl = row_labels or [f"r{i}" for i in range(len(self.row))]
        cl = col_labels or [f"c{j}" for j in range(len(self.col))]
        lines = [f"value = {self.value:.4f}", "row player:"]
        lines += [f"  {l:<36} {p:.3f}" for l, p in zip(rl, self.row) if p > 1e-9]
        lines.append("column player:")
        lines += [f"  {l:<36} {p:.3f}" for l, p in zip(cl, self.col) if p > 1e-9]
        return "\n".join(lines)


def _maximin(A: np.ndarray) -> tuple[float, np.ndarray]:
    """max_x min_j (x^T A)_j over the simplex. Variables: x_1..x_m, v."""
    m, n = A.shape
    # minimise -v  subject to  v - (A^T x)_j <= 0 for all j,  sum x = 1,  x >= 0
    c = np.zeros(m + 1)
    c[-1] = -1.0
    A_ub = np.hstack([-A.T, np.ones((n, 1))])
    b_ub = np.zeros(n)
    A_eq = np.hstack([np.ones((1, m)), np.zeros((1, 1))])
    b_eq = np.array([1.0])
    bounds = [(0, None)] * m + [(None, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")
    x = np.clip(res.x[:m], 0, None)
    return float(res.x[-1]), x / x.sum()


def solve(A) -> Solution:
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.size == 0:
        raise ValueError("payoff matrix must be a non-empty 2-D array")
    v_row, x = _maximin(A)
    v_col, y = _maximin(-A.T)  # column player maximises -A
    v_col = -v_col
    if abs(v_row - v_col) > 1e-6:
        raise RuntimeError(f"minimax mismatch {v_row} vs {v_col}")  # should never happen
    return Solution(value=(v_row + v_col) / 2, row=x, col=y)


def remove_dominated(A, row_labels, col_labels, tol=1e-12):
    """Iterated elimination of strictly dominated pure strategies.

    Returns the reduced matrix and the surviving labels. Useful for the write-up:
    it shows which options are never worth considering before solving.
    """
    A = np.asarray(A, dtype=float)
    rows, cols = list(range(A.shape[0])), list(range(A.shape[1]))
    changed = True
    while changed:
        changed = False
        sub = A[np.ix_(rows, cols)]
        for i in range(len(rows)):
            if any(np.all(sub[k] > sub[i] + tol) for k in range(len(rows)) if k != i):
                rows.pop(i)
                changed = True
                break
        if changed:
            continue
        for j in range(len(cols)):
            if any(np.all(sub[:, k] < sub[:, j] - tol) for k in range(len(cols)) if k != j):
                cols.pop(j)
                changed = True
                break
    return A[np.ix_(rows, cols)], [row_labels[i] for i in rows], [col_labels[j] for j in cols]


def exploitability(A, row_strategy, col_strategy) -> tuple[float, float]:
    """How much each player loses by playing the given (e.g. observed) strategy
    instead of an optimal one, against a best-responding opponent.

    Returns (row_loss, col_loss), both >= 0. A pure strategy is a one-hot vector.
    """
    A = np.asarray(A, dtype=float)
    v = solve(A).value
    row_guarantee = float(np.min(np.asarray(row_strategy) @ A))
    col_guarantee = float(np.max(A @ np.asarray(col_strategy)))
    return v - row_guarantee, col_guarantee - v
