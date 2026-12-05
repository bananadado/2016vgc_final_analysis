"""Finite-horizon, two-player zero-sum stochastic games with simultaneous moves.

You describe a game by four functions of a hashable state:

    terminal(s)     -> float in [0, 1] (row player's win probability) or None
    row_actions(s)  -> list of action labels for the row player (Evans)
    col_actions(s)  -> list of action labels for the column player (Wolfe)
    transition(s, a, b) -> list of (probability, next_state); probabilities sum to 1

The value of a non-terminal state is the minimax value of the matrix game

    M[a, b] = sum_{s'} P(s' | s, a, b) * V(s')

(Shapley, 1953). The state must make the game acyclic, e.g. by carrying a turn
counter that stops at the time limit; then this recursion is plain backward
induction and terminates.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Callable, Hashable

import numpy as np

from matrix_game import Solution, solve

State = Hashable


@dataclass
class StochasticGame:
    terminal: Callable[[State], float | None]
    row_actions: Callable[[State], list]
    col_actions: Callable[[State], list]
    transition: Callable[[State, object, object], list[tuple[float, State]]]
    double_oracle: bool = False   # solve each stage game without building the whole matrix
    tol: float = 1e-8
    _memo: dict = field(default_factory=dict, repr=False)
    _stack: set = field(default_factory=set, repr=False)

    def value(self, s: State) -> float:
        return self.solve(s)[0]

    def entry(self, s: State, a, b) -> float:
        """One stage-matrix entry: expected continuation value after (a, b)."""
        outcomes = self.transition(s, a, b)
        total = sum(p for p, _ in outcomes)
        if abs(total - 1) > 1e-9:
            raise ValueError(f"probabilities at {s}, {a}, {b} sum to {total}")
        return sum(p * self.value(t) for p, t in outcomes if p > 0)

    def stage_matrix(self, s: State) -> tuple[np.ndarray, list, list]:
        rows, cols = self.row_actions(s), self.col_actions(s)
        M = np.empty((len(rows), len(cols)))
        for i, a in enumerate(rows):
            for j, b in enumerate(cols):
                M[i, j] = self.entry(s, a, b)
        return M, rows, cols

    def _solve_double_oracle(self, s: State) -> Solution:
        """Double oracle (McMahan, Gordon and Blum, ICML 2003) on one stage game.

        Solve the game restricted to rows R and columns C, then compute each player's
        best response over ALL actions to the other's restricted equilibrium mix:
            lower = min_j x^T M[:, j]   (what Evans' mix x guarantees in the full game)
            upper = max_i M[i, :] y     (what Wolfe's mix y concedes in the full game)
        so lower <= val(M) <= upper. Inside R every row earns <= v against y (y is optimal
        in the restricted game), so if upper > v the best-response row is new; likewise for
        columns. Add them and repeat. When neither is new, lower = v = upper: x and y are
        optimal in the full game. Terminates because the action sets are finite. Only the
        entries in the rows of supp(x) and columns of supp(y) are ever evaluated.
        """
        rows, cols = self.row_actions(s), self.col_actions(s)
        cache: dict[tuple[int, int], float] = {}

        def M(i, j):
            if (i, j) not in cache:
                cache[(i, j)] = self.entry(s, rows[i], cols[j])
            return cache[(i, j)]

        R, C = [0], [0]
        while True:
            sol = solve([[M(i, j) for j in C] for i in R])
            y = [(j, q) for j, q in zip(C, sol.col) if q > 1e-12]
            x = [(i, p) for i, p in zip(R, sol.row) if p > 1e-12]
            row_pay = [sum(q * M(i, j) for j, q in y) for i in range(len(rows))]
            col_pay = [sum(p * M(i, j) for i, p in x) for j in range(len(cols))]
            br_r, br_c = int(np.argmax(row_pay)), int(np.argmin(col_pay))
            grew = False
            if row_pay[br_r] > sol.value + self.tol and br_r not in R:
                R.append(br_r)
                grew = True
            if col_pay[br_c] < sol.value - self.tol and br_c not in C:
                C.append(br_c)
                grew = True
            if not grew:
                gap = max(row_pay[br_r] - sol.value, sol.value - col_pay[br_c])
                if gap > 1e-6:
                    raise RuntimeError(f"double oracle stopped uncertified (gap {gap:.2e}) at {s}")
                xr, yc = np.zeros(len(rows)), np.zeros(len(cols))
                xr[R], yc[C] = sol.row, sol.col
                return Solution(value=sol.value, row=xr, col=yc)

    def solve(self, s: State) -> tuple[float, Solution | None]:
        if s in self._memo:
            return self._memo[s]
        t = self.terminal(s)
        if t is not None:
            self._memo[s] = (float(t), None)
            return self._memo[s]
        if s in self._stack:
            raise RecursionError(f"cycle through state {s}: add a turn counter to the state")
        self._stack.add(s)
        if self.double_oracle:
            sol = self._solve_double_oracle(s)
        else:
            M, _, _ = self.stage_matrix(s)
            sol = solve(M)
        self._stack.discard(s)
        self._memo[s] = (sol.value, sol)
        return self._memo[s]


sys.setrecursionlimit(100_000)
