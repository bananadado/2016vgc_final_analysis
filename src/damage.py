"""Python side of the Gen 6 damage model.

Calls src/damage.js (the Pokémon Showdown calculator) in one batch and turns the
16 damage rolls into probabilities. Mechanics assumed (Gen 6, ORAS):

  * each of the 16 rolls (85%..100%) is equally likely;
  * critical hit chance 1/16 at stage 0, multiplier 1.5x (crit_rolls from the calc);
  * the move hits with probability ACCURACY[move]/100 (no evasion/accuracy stages).

Everything not listed here (secondary effects, flinches, paralysis) is handled
by whoever builds the game model, if it matters for the position.
"""
from __future__ import annotations

import json
import subprocess
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRIT = 1 / 16

# Accuracy in percent, in the weather that applies in the final (see notes).
ACCURACY = {
    "Origin Pulse": 85,
    "Precipice Blades": 85,
    "Thunder": 70,        # 100 in rain (Heavy Rain counts); 50 in harsh sun -> use thunder_accuracy()
    "Ice Beam": 100, "Sludge Bomb": 100, "Water Spout": 100, "Eruption": 100,
    "Fire Punch": 100, "Gyro Ball": 100, "Dragon Ascent": 100, "Extreme Speed": 100,
    "Close Combat": 100, "Fake Out": 100, "Feint": 100, "Volt Switch": 100, "Nuzzle": 100,
    "Hidden Power Water": 100, "Brave Bird": 100,
}


def thunder_accuracy(weather: str | None) -> int:
    if weather in ("Heavy Rain", "Rain"):
        return 100
    if weather in ("Harsh Sunshine", "Sun"):
        return 50
    return 70


def calc_batch(requests: list[dict]) -> list[dict]:
    out = subprocess.run(
        ["node", str(ROOT / "src" / "damage.js")],
        input=json.dumps(requests), capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)


class DamageServer:
    """One long-lived `node src/damage.js --serve` process, with a result cache.

    The game models ask for thousands of distinct calcs (Eruption power depends on
    HP, attack and defence depend on stat stages), so start-up cost per call matters.
    """

    def __init__(self):
        self._proc = None
        self._cache: dict[str, dict] = {}

    def _start(self):
        self._proc = subprocess.Popen(
            ["node", str(ROOT / "src" / "damage.js"), "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )

    def calc(self, attacker: dict, defender: dict, move: str,
             weather: str | None = None, spread: bool = False) -> dict:
        req = {"attacker": attacker, "defender": defender, "move": move,
               "field": {"weather": weather, "spread": spread}}
        key = json.dumps(req, sort_keys=True)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if self._proc is None or self._proc.poll() is not None:
            self._start()
        self._proc.stdin.write(key + "\n")
        self._proc.stdin.flush()
        res = json.loads(self._proc.stdout.readline())
        if "error" in res:
            raise RuntimeError(f"damage.js: {res['error']} for {key}")
        self._cache[key] = res
        return res

    def stats(self, side: str, name: str) -> dict:
        """Level-50 stats of a set in teams.json: {'maxHP', 'stats': {hp, atk, ...}, 'types'}."""
        key = json.dumps({"stats": {"side": side, "name": name}}, sort_keys=True)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if self._proc is None or self._proc.poll() is not None:
            self._start()
        self._proc.stdin.write(key + "\n")
        self._proc.stdin.flush()
        res = json.loads(self._proc.stdout.readline())
        if "error" in res:
            raise RuntimeError(f"damage.js: {res['error']} for {key}")
        self._cache[key] = res
        return res

    def close(self):
        if self._proc is not None:
            self._proc.stdin.close()
            self._proc.wait(timeout=10)
            self._proc = None


@lru_cache(maxsize=None)
def _calc_cached(key: str) -> dict:
    return calc_batch([json.loads(key)])[0]


def calc(attacker: dict, defender: dict, move: str, weather: str | None = None, spread: bool = True) -> dict:
    req = {"attacker": attacker, "defender": defender, "move": move,
           "field": {"weather": weather, "spread": spread}}
    return _calc_cached(json.dumps(req, sort_keys=True))


def damage_distribution(res: dict, move: str, weather: str | None = None, accuracy: int | None = None) -> dict[int, float]:
    """Exact distribution of damage dealt (0 = miss), including crits and accuracy."""
    acc = accuracy if accuracy is not None else (
        thunder_accuracy(weather) if move == "Thunder" else ACCURACY.get(move, 100))
    hit = acc / 100
    dist: dict[int, float] = {}
    if hit < 1:
        dist[0] = 1 - hit
    for r in res["rolls"]:
        dist[r] = dist.get(r, 0) + hit * (1 - CRIT) / 16
    for r in res["crit_rolls"]:
        dist[r] = dist.get(r, 0) + hit * CRIT / 16
    return dist


def ko_probability(res: dict, move: str, current_hp: int, weather: str | None = None,
                   accuracy: int | None = None, sash: bool = False) -> float:
    """P(this hit KOs a target on current_hp). With sash=True a full-HP target survives on 1 HP."""
    if sash and current_hp == res["defenderMaxHP"]:
        return 0.0
    dist = damage_distribution(res, move, weather, accuracy)
    return sum(p for d, p in dist.items() if d >= current_hp)
