"""Tournament rules that decide a game, as opposed to battle mechanics.

Source: Play! Pokemon, "2016 VGC Rules, Format, and Penalty Guidelines" (edited 7 Jan 2016),
s3.2.1 (tethered time limits: 90 s team preview, 45 s per turn, 15 min per game) and
s3.4.1 (time outs). When the game clock runs out, after the current turn resolves:

  1. the player with more Pokemon remaining wins;
  2. otherwise, the higher (current HP of remaining Pokemon) / (max HP of all four brought) wins;
  3. otherwise, the higher total HP remaining wins;
  4. otherwise the game is a tie.

The real limit is wall-clock time. Our models stand in for it with a fixed number of turns
left; that is a modelling assumption, and results are reported for several horizons.
"""
from __future__ import annotations

TIE_VALUE = 0.5  # a tied game is replayed (s3.4.2); we score it as a coin flip


def timeout_value(evans_hp: list[int], evans_max_hp_all_four: int,
                  wolfe_hp: list[int], wolfe_max_hp_all_four: int) -> float:
    """Evans' result (1 win, 0 loss, TIE_VALUE tie) when the clock runs out.

    evans_hp / wolfe_hp: current HP of each Pokemon still standing (active or bench).
    *_max_hp_all_four: sum of the max HP of all four Pokemon that player brought,
    including fainted ones, which is the denominator the rules specify.
    """
    e = [h for h in evans_hp if h > 0]
    w = [h for h in wolfe_hp if h > 0]
    if len(e) != len(w):
        return 1.0 if len(e) > len(w) else 0.0
    # compare sum(e)/E with sum(w)/W exactly, by cross-multiplying integers
    lhs, rhs = sum(e) * wolfe_max_hp_all_four, sum(w) * evans_max_hp_all_four
    if lhs != rhs:
        return 1.0 if lhs > rhs else 0.0
    if sum(e) != sum(w):
        return 1.0 if sum(e) > sum(w) else 0.0
    return TIE_VALUE
