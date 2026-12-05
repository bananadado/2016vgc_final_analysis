import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from damage import calc, damage_distribution, ko_probability  # noqa: E402
from matrix_game import exploitability, remove_dominated, solve  # noqa: E402
from stochastic import StochasticGame  # noqa: E402


# ---------- matrix games ----------

def test_matching_pennies():
    s = solve([[1, 0], [0, 1]])
    assert s.value == pytest.approx(0.5)
    assert s.row == pytest.approx([0.5, 0.5])


def test_rock_paper_scissors():
    s = solve([[0.5, 0, 1], [1, 0.5, 0], [0, 1, 0.5]])
    assert s.value == pytest.approx(0.5)
    assert s.col == pytest.approx([1 / 3] * 3, abs=1e-6)


def test_saddle_point():
    # row 1 dominates row 0; column 0 is then best for the column player -> value 3
    s = solve([[1, 2], [3, 4]])
    assert s.value == pytest.approx(3)


def test_2x2_mixed_formula():
    a, b, c, d = 0.9, 0.2, 0.3, 0.7
    s = solve([[a, b], [c, d]])
    p = (d - c) / (a - b - c + d)
    assert s.row[0] == pytest.approx(p, abs=1e-6)
    assert s.value == pytest.approx((a * d - b * c) / (a - b - c + d), abs=1e-6)


def test_dominance():
    A = [[1, 1], [0, 0], [0.5, 2]]
    R, rl, cl = remove_dominated(A, ["a", "b", "c"], ["x", "y"])
    assert "b" not in rl


def test_exploitability_of_pure_strategy_in_pennies():
    row_loss, _ = exploitability([[1, 0], [0, 1]], [1, 0], [0.5, 0.5])
    assert row_loss == pytest.approx(0.5)


# ---------- stochastic games ----------

def test_repeated_pennies_with_chance():
    """Each turn: matching pennies; a match ends the game in the row player's
    favour with prob 0.5, otherwise play on; after `horizon` turns the column
    player wins. Value has a closed form."""
    horizon = 4

    def terminal(s):
        t, done = s
        if done is not None:
            return done
        return 0.0 if t == horizon else None

    def transition(s, a, b):
        t, _ = s
        if a == b:
            return [(0.5, (t + 1, 1.0)), (0.5, (t + 1, None))]
        return [(1.0, (t + 1, None))]

    g = StochasticGame(terminal, lambda s: ["H", "T"], lambda s: ["H", "T"], transition)
    # each turn: P(row wins this turn) = 0.5 (match) * 0.5 = 0.25 under optimal play
    expected = 1 - 0.75 ** horizon
    assert g.value((0, None)) == pytest.approx(expected)


def test_cycle_detection():
    g = StochasticGame(lambda s: None, lambda s: ["x"], lambda s: ["y"], lambda s, a, b: [(1.0, s)])
    with pytest.raises(RecursionError):
        g.value("loop")


# ---------- damage model (validated against Evans' own published calcs) ----------

def test_extreme_speed_calc_matches_evans_report():
    r = calc({"side": "wolfe", "name": "Rayquaza-Mega", "species": "Rayquaza", "ability": "Air Lock",
              "boosts": {"atk": 2}}, {"side": "evans", "name": "Kyogre-Primal"}, "Extreme Speed")
    assert (r["rolls"][0], r["rolls"][-1]) == (86, 102)


def test_origin_pulse_vs_gengar_matches_evans_report():
    r = calc({"side": "wolfe", "name": "Kyogre-Primal"}, {"side": "evans", "name": "Gengar-Mega"},
             "Origin Pulse", weather="Heavy Rain")
    assert (r["rolls"][0], r["rolls"][-1]) == (136, 162)
    assert r["defenderMaxHP"] == 145
    # Evans: "68.8% chance to OHKO" (non-crit rolls only)
    assert sum(x >= 145 for x in r["rolls"]) / 16 == pytest.approx(0.6875)


def test_distribution_sums_to_one():
    r = calc({"side": "evans", "name": "Kyogre-Primal"}, {"side": "wolfe", "name": "Kyogre-Primal"},
             "Thunder", weather="Harsh Sunshine")
    assert sum(damage_distribution(r, "Thunder", "Harsh Sunshine").values()) == pytest.approx(1)
    assert damage_distribution(r, "Thunder", "Harsh Sunshine")[0] == pytest.approx(0.5)


def test_focus_sash():
    r = calc({"side": "evans", "name": "Kyogre-Primal"}, {"side": "wolfe", "name": "Rayquaza-Mega"},
             "Ice Beam", weather="Heavy Rain", spread=False)
    assert ko_probability(r, "Ice Beam", r["defenderMaxHP"], sash=True) == 0


# ---------- double oracle (exact; must agree with the full LP) ----------

def test_double_oracle_matches_full_lp_on_random_games():
    rng = np.random.default_rng(0)
    for _ in range(200):
        m, n = rng.integers(1, 9, size=2)
        A = rng.random((m, n))
        g = StochasticGame(lambda s: None if s == "root" else A[s[0], s[1]],
                           lambda s: list(range(m)), lambda s: list(range(n)),
                           lambda s, a, b: [(1.0, (a, b))], double_oracle=True)
        v, sol = g.solve("root")
        assert v == pytest.approx(solve(A).value, abs=1e-7)
        # the returned mixes are optimal in the FULL game, not just the restricted one
        assert float(np.min(sol.row @ A)) == pytest.approx(v, abs=1e-7)
        assert float(np.max(A @ sol.col)) == pytest.approx(v, abs=1e-7)


def test_double_oracle_repeated_pennies():
    horizon = 4

    def terminal(s):
        t, done = s
        if done is not None:
            return done
        return 0.0 if t == horizon else None

    def transition(s, a, b):
        t, _ = s
        if a == b:
            return [(0.5, (t + 1, 1.0)), (0.5, (t + 1, None))]
        return [(1.0, (t + 1, None))]

    g = StochasticGame(terminal, lambda s: ["H", "T"], lambda s: ["H", "T"], transition, double_oracle=True)
    assert g.value((0, None)) == pytest.approx(1 - 0.75 ** horizon)
