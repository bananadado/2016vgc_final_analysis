"""Parallel evaluation of the ROOT stage game of a StochasticGame.

The root's double oracle runs in the main process exactly as in stochastic.py. Only the
expensive part is farmed out: an entry M(s0)_{ab} = sum_{s'} P(s'|s0,a,b) V(s') needs V(s')
for every child s', and each child is an independent smaller game. Workers solve children
with their own memo tables (so some grandchildren are solved twice, by different workers;
the values are identical because the recursion is deterministic).

Usage (from an example script with a `build(**kwargs) -> (DoublesGame, s0)` function):
    game = ParallelRootGame.create(__file__, build_kwargs, workers=12, ...)
"""
from __future__ import annotations

import importlib.util
import multiprocessing as mp
import sys
from pathlib import Path

from stochastic import StochasticGame

_worker_game = None


def _init(script: str, kwargs: dict):
    global _worker_game
    sys.path.insert(0, str(Path(script).resolve().parent.parent / "src"))
    spec = importlib.util.spec_from_file_location("endgame_script", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    g, _ = mod.build(**kwargs)
    _worker_game = StochasticGame(g.terminal, g.row_actions, g.col_actions, g._transition,
                                  double_oracle=True)


def _value(s):
    return _worker_game.value(s)


class ParallelRootGame(StochasticGame):
    root = None
    pool = None
    workers = 1
    child_values: dict

    @classmethod
    def create(cls, script: str, build_kwargs: dict, g, s0, workers: int):
        game = cls(g.terminal, g.row_actions, g.col_actions, g._transition, double_oracle=True)
        game.root, game.workers, game.child_values = s0, workers, {}
        game.pool = mp.get_context("spawn").Pool(workers, initializer=_init,
                                                 initargs=(str(Path(script).resolve()), build_kwargs))
        return game

    def entry(self, s, a, b):
        if s != self.root:
            return super().entry(s, a, b)
        outcomes = [(p, t) for p, t in self.transition(s, a, b) if p > 0]
        total = sum(p for p, _ in outcomes)
        if abs(total - 1) > 1e-9:
            raise ValueError(f"probabilities at root, {a}, {b} sum to {total}")
        todo = list({t for _, t in outcomes if t not in self.child_values
                     and self.terminal(t) is None})
        if todo:
            chunk = max(1, len(todo) // (4 * self.workers))
            for t, v in zip(todo, self.pool.map(_value, todo, chunksize=chunk)):
                self.child_values[t] = v
        return sum(p * (self.child_values[t] if t in self.child_values else self.terminal(t))
                   for p, t in outcomes)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
