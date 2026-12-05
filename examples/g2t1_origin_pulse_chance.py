"""Final, Game 2, Turn 1: how likely was Wolfe's Origin Pulse to KO Evans' Mega Gengar?

Evans' report says the OHKO chance was 68.8% on damage rolls, and "only 58%"
once Origin Pulse's 85% accuracy is included, and 25% with an alternative EV spread.
This script recomputes those numbers exactly, including critical hits, which the
quoted figures leave out. It is a single chance node; in the full model this
probability weights the two continuation positions (Gengar alive vs fainted).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from damage import calc, damage_distribution, ko_probability  # noqa: E402

KYOGRE = {"side": "wolfe", "name": "Kyogre-Primal"}
for label, name in [("actual spread (76 HP / 240 Def)", "Gengar-Mega"),
                    ("alternative (156 HP / 160 Def)", "Gengar-Mega (alt spread)")]:
    defender = {"side": "evans", "name": name, "species": "Gengar-Mega"}
    r = calc(KYOGRE, defender, "Origin Pulse", weather="Heavy Rain", spread=True)
    hp = r["defenderMaxHP"]
    rolls_only = sum(x >= hp for x in r["rolls"]) / 16
    with_acc_no_crit = 0.85 * rolls_only
    exact = ko_probability(r, "Origin Pulse", hp, weather="Heavy Rain")
    print(f"{label}: {r['desc']}")
    print(f"  P(KO | hit, no crit) = {rolls_only:.4f}")
    print(f"  x 85% accuracy       = {with_acc_no_crit:.4f}   (Evans' method)")
    print(f"  exact incl. crits    = {exact:.4f}\n")
