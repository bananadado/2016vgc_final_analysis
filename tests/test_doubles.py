"""Tests for the 2016 timer rule and the doubles turn engine.

The strongest check is test_matches_independent_1v1_solver: the doubles engine,
restricted to one Pokemon per side, must give exactly the value of the separately
written 1v1 model in examples/endgame_groudon_vs_rayquaza.py.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from doubles import EVANS, WOLFE, DoublesGame, Mon, State, replace  # noqa: E402
from rules import TIE_VALUE, timeout_value  # noqa: E402
from stochastic import StochasticGame  # noqa: E402

NONE = ("none",)


# ---------- 2016 time-out rule ----------

def test_timeout_pokemon_count_first():
    # Evans has more HP% but fewer Pokemon: Wolfe wins
    assert timeout_value([200], 700, [1, 1], 700) == 0.0


def test_timeout_uses_all_four_as_denominator():
    # same count; 100/400 = 25% beats 150/700 ~ 21%, although 150 > 100
    assert timeout_value([100], 400, [150], 700) == 1.0


def test_timeout_total_hp_then_tie():
    assert timeout_value([100], 400, [200], 800) == 0.0   # equal %, Wolfe more HP
    assert timeout_value([100], 400, [100], 400) == TIE_VALUE


# ---------- engine fixtures ----------

@pytest.fixture(scope="module")
def game():
    g = DoublesGame({
        "Groudon-Primal": ["Eruption", "Fire Punch", "Protect"],
        "Bronzong": ["Gyro Ball", "Trick Room"],
        "Rayquaza-Mega": ["Dragon Ascent", "Extreme Speed", "Swords Dance", "Protect"],
        "Hitmontop": ["Fake Out", "Close Combat", "Feint", "Wide Guard"],
        "Kyogre-Primal": ["Origin Pulse", "Water Spout", "Ice Beam", "Protect"],
        "Gengar-Mega": ["Will-O-Wisp", "Sludge Bomb"],
        "Raichu": ["Nuzzle"],
    }, (1000, 1000))
    for side, n in [(EVANS, "Groudon-Primal"), (EVANS, "Bronzong"), (WOLFE, "Rayquaza-Mega"),
                    (WOLFE, "Hitmontop"), (WOLFE, "Kyogre-Primal"), (WOLFE, "Gengar-Mega"),
                    (WOLFE, "Raichu")]:
        g.register(side, n)
    return g


def full(g, side, name, **kw):
    return Mon(name, g.max_hp(side, name), **kw)


def board(g, **kw):
    s = State(turns_left=5,
              active=((full(g, EVANS, "Bronzong"), full(g, EVANS, "Groudon-Primal")),
                      (full(g, WOLFE, "Hitmontop", fresh=True), full(g, WOLFE, "Rayquaza-Mega", sash=True))),
              bench=((), (full(g, WOLFE, "Kyogre-Primal"),)), weather="wind")
    return replace(s, **kw)


def mv(name, target=None):
    return ("move", name, target)


# ---------- mechanics ----------

def test_probabilities_sum_to_one(game):
    s = board(game)
    for a in game.row_actions(s)[:6]:
        for b in game.col_actions(s)[:12]:
            assert sum(p for p, _ in game.transition(s, a, b)) == pytest.approx(1)


def test_fake_out_flinches_and_only_when_fresh(game):
    s = board(game)
    out = game.transition(s, (mv("Gyro Ball", 1), mv("Protect")), (mv("Fake Out", 0), mv("Swords Dance")))
    # Bronzong flinched, so Rayquaza is never damaged
    assert all(st.active[WOLFE][1].hp == game.max_hp(WOLFE, "Rayquaza-Mega") for _, st in out)
    stale = board(game, active=(s.active[EVANS], (replace(s.active[WOLFE][0], fresh=False), s.active[WOLFE][1])))
    assert not any(a[1] == "Fake Out" for a in game.mon_actions(stale, WOLFE, 0) if a[0] == "move")


def test_fresh_flag_cleared_after_one_turn(game):
    s = board(game)
    out = game.transition(s, (mv("Trick Room"), mv("Protect")), (mv("Wide Guard"), mv("Protect")))
    assert all(not st.active[WOLFE][0].fresh for _, st in out)


def test_protect_blocks_and_feint_breaks_it(game):
    s = board(game)
    blocked = game.transition(s, (mv("Trick Room"), mv("Protect")), (mv("Wide Guard"), mv("Dragon Ascent", 1)))
    g_max = game.max_hp(EVANS, "Groudon-Primal")
    assert all(st.active[EVANS][1] is not None and st.active[EVANS][1].hp == g_max for _, st in blocked)
    feinted = game.transition(s, (mv("Trick Room"), mv("Protect")), (mv("Feint", 1), mv("Swords Dance")))
    assert all(st.active[EVANS][1].hp < g_max for _, st in feinted)


def test_consecutive_protect_success_probability(game):
    s = board(game)
    g2 = replace(s.active[EVANS][1], protects=1)
    s = board(game, active=((s.active[EVANS][0], g2), s.active[WOLFE]))
    out = game.transition(s, (mv("Trick Room"), mv("Protect")), (mv("Wide Guard"), mv("Extreme Speed", 1)))
    g_max = game.max_hp(EVANS, "Groudon-Primal")
    p_untouched = sum(p for p, st in out if st.active[EVANS][1].hp == g_max)
    assert p_untouched == pytest.approx(1 / 3)


def test_wide_guard_blocks_spread(game):
    s = board(game)
    out = game.transition(s, (mv("Trick Room"), mv("Eruption")), (mv("Wide Guard"), mv("Swords Dance")))
    assert all(st.active[WOLFE][0].hp == game.max_hp(WOLFE, "Hitmontop") for _, st in out)


def test_trick_room_reverses_speed_order(game):
    s = board(game)
    a, b = (mv("Gyro Ball", 1), mv("Fire Punch", 1)), (mv("Close Combat", 1), mv("Dragon Ascent", 1))
    ev = lambda order: [(side, slot) for side, slot, _ in order]  # noqa: E731
    normal = ev(game._order(s, a, b)[0][1])
    tr = ev(game._order(replace(s, trick_room=3), a, b)[0][1])
    assert normal == list(reversed(tr))


def test_trick_room_counts_down_and_toggles(game):
    s = board(game, trick_room=0)
    out = game.transition(s, (mv("Trick Room"), mv("Protect")), (mv("Wide Guard"), mv("Protect")))
    assert {st.trick_room for _, st in out} == {4}  # set this turn -> 4 more turns
    s = board(game, trick_room=3)
    out = game.transition(s, (mv("Trick Room"), mv("Protect")), (mv("Wide Guard"), mv("Protect")))
    assert {st.trick_room for _, st in out} == {0}  # using it again ends it


def test_switch_in_sets_weather_and_intimidates(game):
    s = board(game)
    # Rayquaza switches to Kyogre: rain replaces Delta Stream
    out = game.transition(s, (mv("Trick Room"), mv("Protect")), (mv("Wide Guard"), ("switch", "Kyogre-Primal")))
    assert {st.weather for _, st in out} == {"rain"}
    # Hitmontop leaves and comes back -> Intimidate both Evans Pokemon again
    s2 = board(game, active=(s.active[EVANS], (full(game, WOLFE, "Kyogre-Primal"), s.active[WOLFE][1])),
               bench=((), (full(game, WOLFE, "Hitmontop"),)))
    out = game.transition(s2, (mv("Trick Room"), mv("Protect")), (("switch", "Hitmontop"), mv("Protect")))
    assert all(st.active[EVANS][0].boosts[0] == -1 and st.active[EVANS][1].boosts[0] == -1 for _, st in out)


def test_fire_moves_fail_in_rain(game):
    s = board(game, weather="rain")
    out = game.transition(s, (mv("Trick Room"), mv("Fire Punch", 0)), (mv("Wide Guard"), mv("Swords Dance")))
    assert all(st.active[WOLFE][0].hp == game.max_hp(WOLFE, "Hitmontop") for _, st in out)


def test_focus_sash(game):
    s = board(game)
    # Fire Punch with -1 SpD Rayquaza; whatever the damage, a full-HP Sash holder survives
    out = game.transition(s, (mv("Trick Room"), mv("Eruption")), (mv("Wide Guard"), mv("Swords Dance")))
    ray = [st.active[WOLFE][1] for _, st in out]
    assert all(r is not None for r in ray)


def test_forced_replacement_after_faint(game):
    s = board(game)
    weak = replace(s.active[WOLFE][0], hp=1, fresh=False)
    s = board(game, active=(s.active[EVANS], (weak, s.active[WOLFE][1])))
    out = game.transition(s, (mv("Gyro Ball", 0), mv("Protect")), (mv("Wide Guard"), mv("Swords Dance")))
    for _, st in out:
        assert st.active[WOLFE][0].name == "Kyogre-Primal" and st.bench[WOLFE] == ()
        assert st.weather == "rain"


# ---------- cross-check against the independent 1v1 solver ----------

def _load_1v1():
    spec = importlib.util.spec_from_file_location("e1v1", ROOT / "examples" / "endgame_groudon_vs_rayquaza.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("turns,g_pct,r_pct", [(2, 100, 100), (2, 60, 100), (3, 45, 70)])
def test_matches_independent_1v1_solver(turns, g_pct, r_pct, monkeypatch):
    # The 1v1 example has no secondary effects, so compare without Fire Punch's 10% burn.
    import doubles
    monkeypatch.setitem(doubles.MOVES, "Fire Punch", doubles.MoveInfo("single", 0, 1.0, "Fire"))
    e = _load_1v1()
    g_max, r_max, table = e.build_tables(1)
    one = e.make_game(g_max, r_max, table, turns, 1)
    g_hp = round(g_max * g_pct / 100)
    r_hp = r_max if r_pct >= 100 else round(r_max * r_pct / 100)
    v1 = one.value((turns, g_hp, r_hp, 0, 0, True, 0, 0))

    d = DoublesGame({"Groudon-Primal": ["Eruption", "Fire Punch", "Protect"],
                     "Rayquaza-Mega": ["Dragon Ascent", "Extreme Speed", "Swords Dance", "Protect"]},
                    (g_max, r_max), hp_step=1)
    d.fail_if_last = False  # the 1v1 example lets a second Protect in the same turn succeed
    d.register(EVANS, "Groudon-Primal")
    d.register(WOLFE, "Rayquaza-Mega")
    s = State(turns_left=turns,
              active=((Mon("Groudon-Primal", g_hp), None), (Mon("Rayquaza-Mega", r_hp, sash=True), None)),
              bench=((), ()), weather="wind")
    # The 1v1 example scores an equal HP% as 0.5; the 2016 rule then compares total HP.
    # To test the TURN ENGINE alone, give the doubles game the 1v1 example's tiebreak.
    def terminal_like_1v1(st):
        t = d.terminal(st)
        if st.turns_left <= 0 and t is not None:
            alive = [m for k in (EVANS, WOLFE) for m in st.active[k] if m is not None]
            if len(alive) == 2 and alive[0].hp * r_max == alive[1].hp * g_max:
                return 0.5
        return t

    v2 = StochasticGame(terminal_like_1v1, d.row_actions, d.col_actions, d.transition).value(s)
    assert v2 == pytest.approx(v1, abs=1e-9)


def test_2016_tiebreak_changes_the_full_hp_1v1():
    """Both full HP after 2 turns is an equal HP%; the 2016 rule then gives it to the
    side with more total HP (Groudon 199 > Rayquaza 181), doubling Evans' value."""
    d = DoublesGame({"Groudon-Primal": ["Eruption", "Fire Punch", "Protect"],
                     "Rayquaza-Mega": ["Dragon Ascent", "Extreme Speed", "Swords Dance", "Protect"]},
                    (0, 0), hp_step=1)
    d.fail_if_last = False
    d.register(EVANS, "Groudon-Primal")
    d.register(WOLFE, "Rayquaza-Mega")
    g_max, r_max = d.max_hp(EVANS, "Groudon-Primal"), d.max_hp(WOLFE, "Rayquaza-Mega")
    d.brought_max_hp = (g_max, r_max)
    s = State(turns_left=2, active=((Mon("Groudon-Primal", g_max), None),
                                    (Mon("Rayquaza-Mega", r_max, sash=True), None)),
              bench=((), ()), weather="wind")
    v = StochasticGame(d.terminal, d.row_actions, d.col_actions, d.transition).value(s)
    assert v == pytest.approx(1 / 3)


# ---------- mechanics added after checking Pokemon Showdown's source ----------

def _p(out, pred):
    return sum(p for p, st in out if pred(st))


def test_wide_guard_raises_stall_counter(game):
    s = board(game)
    out = game.transition(s, (mv("Trick Room"), mv("Protect")), (mv("Wide Guard"), mv("Swords Dance")))
    assert all(st.active[WOLFE][0].protects == 1 for _, st in out)


def test_feint_broken_protect_still_counts(game):
    s = board(game)
    out = game.transition(s, (mv("Trick Room"), mv("Protect")), (mv("Feint", 1), mv("Swords Dance")))
    assert all(st.active[EVANS][1].protects == 1 for _, st in out)


def test_protect_fails_when_last_to_move(game):
    s = board(game)
    # Groudon and Rayquaza both Protect, Bronzong switches nothing, Hitmontop protects too:
    # whoever is last of the +4 bracket has nothing after it and fails.
    one = State(turns_left=3, active=((None, s.active[EVANS][1]), (None, s.active[WOLFE][1])),
                bench=((), ()), weather="wind")
    out = game.transition(one, (("none",), mv("Protect")), (("none",), mv("Protect")))
    # Rayquaza is faster, so Groudon's Protect is last: its counter stays 0, Rayquaza's goes to 1
    assert all(st.active[EVANS][1].protects == 0 and st.active[WOLFE][1].protects == 1 for _, st in out)


def test_will_o_wisp_accuracy_and_burn_residual(game):
    s = board(game, active=(board(game).active[EVANS],
                            (full(game, WOLFE, "Gengar-Mega", fresh=False), full(game, WOLFE, "Rayquaza-Mega"))))
    out = game.transition(s, (mv("Trick Room"), mv("Protect")), (mv("Will-O-Wisp", 0), mv("Swords Dance")))
    # Bronzong holds no Lum in this fixture: burned with prob 0.85, then loses 1/8 at end of turn
    burned = [st for p, st in out if st.active[EVANS][0].status == "brn"]
    assert _p(out, lambda st: st.active[EVANS][0].status == "brn") == pytest.approx(0.85)
    b_max = game.max_hp(EVANS, "Bronzong")
    assert burned[0].active[EVANS][0].hp == b_max - b_max // 8


def test_fire_type_cannot_be_burned_and_lum_cures(game):
    base = board(game)
    gengar = (full(game, WOLFE, "Gengar-Mega"), full(game, WOLFE, "Rayquaza-Mega"))
    s = board(game, active=(base.active[EVANS], gengar))
    out = game.transition(s, (mv("Trick Room"), mv("Fire Punch", 1)), (mv("Will-O-Wisp", 1), mv("Swords Dance")))
    assert all(st.active[EVANS][1].status == "" for _, st in out)          # Groudon is Fire type
    lum = (replace(base.active[EVANS][0], lum=True), base.active[EVANS][1])
    s = board(game, active=(lum, gengar))
    out = game.transition(s, (mv("Trick Room"), mv("Protect")), (mv("Will-O-Wisp", 0), mv("Swords Dance")))
    hit = [st for _, st in out if not st.active[EVANS][0].lum]
    assert hit and all(st.active[EVANS][0].status == "" for st in hit)    # Lum used, no burn
    assert _p(out, lambda st: not st.active[EVANS][0].lum) == pytest.approx(0.85)


def test_safeguard_blocks_status(game):
    s = board(game, safeguard=(3, 0),
              active=(board(game).active[EVANS],
                      (full(game, WOLFE, "Gengar-Mega"), full(game, WOLFE, "Rayquaza-Mega"))))
    out = game.transition(s, (mv("Trick Room"), mv("Protect")), (mv("Will-O-Wisp", 0), mv("Swords Dance")))
    assert all(st.active[EVANS][0].status == "" for _, st in out)
    assert {st.safeguard for _, st in out} == {(2, 0)}


def test_full_paralysis_and_speed(game):
    s = board(game)
    ray = replace(s.active[WOLFE][1], status="par")
    s = board(game, active=(s.active[EVANS], (s.active[WOLFE][0], ray)))
    out = game.transition(s, (mv("Trick Room"), mv("Protect")), (mv("Wide Guard"), mv("Swords Dance")))
    assert _p(out, lambda st: st.active[WOLFE][1].boosts[0] == 0) == pytest.approx(0.25)
    assert game.speed(WOLFE, ray) == pytest.approx(0.25 * game.speed(WOLFE, replace(ray, status="")))


def test_nuzzle_paralyses_but_not_ground_types(game):
    s = board(game, active=(board(game).active[EVANS],
                            (full(game, WOLFE, "Raichu"), full(game, WOLFE, "Rayquaza-Mega"))))
    out = game.transition(s, (mv("Trick Room"), mv("Protect")), (mv("Nuzzle", 0), mv("Swords Dance")))
    assert all(st.active[EVANS][0].status == "par" for _, st in out)       # Bronzong
    out = game.transition(s, (mv("Trick Room"), mv("Fire Punch", 1)), (mv("Nuzzle", 1), mv("Swords Dance")))
    assert all(st.active[EVANS][1].status == "" for _, st in out)          # Groudon: Ground, immune


def test_freeze_thaws_one_in_five(game):
    s = board(game)
    ray = replace(s.active[WOLFE][1], status="frz")
    s = board(game, active=(s.active[EVANS], (s.active[WOLFE][0], ray)))
    out = game.transition(s, (mv("Trick Room"), mv("Protect")), (mv("Wide Guard"), mv("Swords Dance")))
    assert _p(out, lambda st: st.active[WOLFE][1].boosts[0] == 2) == pytest.approx(0.2)


def test_secondary_burn_only_if_target_survives(game):
    s = board(game)
    out = game.transition(s, (mv("Trick Room"), mv("Fire Punch", 0)), (mv("Close Combat", 0), mv("Swords Dance")))
    top_alive = [(p, st) for p, st in out if st.active[WOLFE][0] is not None and st.active[WOLFE][0].name == "Hitmontop"]
    p_alive = sum(p for p, _ in top_alive)
    p_burn = sum(p for p, st in top_alive if st.active[WOLFE][0].status == "brn")
    assert p_burn == pytest.approx(0.1 * p_alive)


def test_replacement_choice_is_its_own_stage_game(game):
    s = board(game)
    weak = replace(s.active[WOLFE][0], hp=1, fresh=False)
    two_bench = (full(game, WOLFE, "Gengar-Mega"), full(game, WOLFE, "Kyogre-Primal"))
    s = board(game, active=(s.active[EVANS], (weak, s.active[WOLFE][1])), bench=((), two_bench))
    out = game.transition(s, (mv("Gyro Ball", 0), mv("Protect")), (mv("Wide Guard"), mv("Swords Dance")))
    after = [st for _, st in out if st.active[WOLFE][0] is None]
    assert after and all(st.phase == "replace" for st in after)
    st = after[0]
    choices = game.col_actions(st)
    assert len(choices) == 2 and game.row_actions(st) == [("none",)]
    (_, nxt), = game.transition(st, ("none",), choices[0])
    assert nxt.phase == "move" and nxt.active[WOLFE][0] is not None and len(nxt.bench[WOLFE]) == 1


def test_fire_punch_burn_matters_in_the_1v1():
    """With the 10% burn chance the doubles engine must DIFFER from the 1v1 example at
    (3 turns, Groudon 45%, Rayquaza 70%): a burned Rayquaza deals half physical damage."""
    e = _load_1v1()
    g_max, r_max, table = e.build_tables(1)
    v1 = e.make_game(g_max, r_max, table, 3, 1).value((3, round(g_max * .45), round(r_max * .7), 0, 0, True, 0, 0))
    d = DoublesGame({"Groudon-Primal": ["Eruption", "Fire Punch", "Protect"],
                     "Rayquaza-Mega": ["Dragon Ascent", "Extreme Speed", "Swords Dance", "Protect"]},
                    (g_max, r_max), hp_step=1)
    d.fail_if_last = False
    d.register(EVANS, "Groudon-Primal")
    d.register(WOLFE, "Rayquaza-Mega")
    s = State(turns_left=3, active=((Mon("Groudon-Primal", round(g_max * .45)), None),
                                    (Mon("Rayquaza-Mega", round(r_max * .7), sash=True), None)),
              bench=((), ()), weather="wind")
    v2 = StochasticGame(d.terminal, d.row_actions, d.col_actions, d.transition).value(s)
    assert v2 > v1
