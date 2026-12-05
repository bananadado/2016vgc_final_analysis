"""Sensitivity analysis for a matrix game whose entries are only known up to ranges.

Used for early turns (claim 1, G1 T1) where the continuation values cannot be
solved exactly: each entry A[i, j] is given a range [low, high] and we ask which
conclusions hold across the whole range (coursework plan, section 10).

"Row r is optimal" is made precise with an LP, because optimal strategies are
often not unique (ties, degenerate games):

    max_weight(A, r) = max { x_r : x in the simplex, (x^T A)_j >= val(A) for every column j }

is the largest probability row r has in ANY optimal strategy of the row player.
  * max_weight > 0   <=> r is in the support of some optimal strategy
  * guarantee(A, r) = min_j A[r, j] equals val(A) <=> playing r for sure is optimal
Both are well defined even when the LP solver's own answer is one of many.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from matrix_game import solve

TOL = 1e-7


def max_weight(A, r: int) -> float:
    """Largest probability row r receives in any optimal row strategy."""
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    v = solve(A).value
    c = np.zeros(m)
    c[r] = -1.0                                   # maximise x_r
    res = linprog(c, A_ub=-A.T, b_ub=-(v - TOL) * np.ones(n),
                  A_eq=np.ones((1, m)), b_eq=[1.0], bounds=[(0, None)] * m, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return float(res.x[r])


def guarantee(A, r: int) -> float:
    """What playing row r for sure guarantees against a best-responding column player."""
    return float(np.min(np.asarray(A, dtype=float)[r]))


def sample(low, high, n: int = 10_000, seed: int = 0):
    """Sample n matrices with entries independently uniform on [low, high]; solve each.

    Returns dict of arrays: value (n,), in_support (n, m) bool, pure_optimal (n, m) bool,
    loss (n, m) = value - guarantee of each pure row (its exploitability).
    """
    low, high = np.asarray(low, float), np.asarray(high, float)
    if np.any(high < low):
        raise ValueError("a high bound is below its low bound")
    rng = np.random.default_rng(seed)
    m = low.shape[0]
    value = np.empty(n)
    in_support = np.zeros((n, m), bool)
    loss = np.empty((n, m))
    for k in range(n):
        A = rng.uniform(low, high)
        v = solve(A).value
        value[k] = v
        loss[k] = v - A.min(axis=1)
        in_support[k] = [max_weight(A, r) > 1e-6 for r in range(m)]
    return {"value": value, "in_support": in_support, "pure_optimal": loss <= 1e-6, "loss": loss}


def thresholds(base, low, high, r: int, grid: int = 401, tol: float = 1e-6):
    """One-at-a-time sweeps: vary entry (i, j) over [low, high] with the rest at `base`.

    Returns a list of (i, j, t, before, after): at entry value t, whether row r can be
    played in an optimal strategy (max_weight > tol) switches from `before` to `after`.
    Crossings are found on a grid, then refined by bisection.
    """
    base, low, high = (np.asarray(x, float) for x in (base, low, high))
    out = []

    def ok(i, j, x):
        A = base.copy()
        A[i, j] = x
        return max_weight(A, r) > tol

    for i in range(base.shape[0]):
        for j in range(base.shape[1]):
            if high[i, j] <= low[i, j]:
                continue
            xs = np.linspace(low[i, j], high[i, j], grid)
            flags = [ok(i, j, x) for x in xs]
            for k in range(grid - 1):
                if flags[k] != flags[k + 1]:
                    a, b = xs[k], xs[k + 1]
                    for _ in range(40):
                        mid = (a + b) / 2
                        if ok(i, j, mid) == flags[k]:
                            a = mid
                        else:
                            b = mid
                    out.append((i, j, (a + b) / 2, flags[k], flags[k + 1]))
    return out
