# VGC 2016 Worlds final — game-theoretic analysis

Code and data for analysing Wolfe Glick vs Jonathan Evans (2016 World Championships,
VG Masters final, Glick won 2–0) as a two-player zero-sum stochastic game.

## Setup

```
npm install            # @smogon/calc (Pokémon Showdown damage calculator, Gen 6)
pip install numpy scipy pytest
python -m pytest -q tests     # ~3 min; the 1v1 cross-check is the slow part
```

## Layout

| Path | What it is |
|---|---|
| `data/teams.json` | Both finalists' exact sets (items, natures, EVs, IVs, moves), with sources |
| `data/transcription_template.csv` | One row per turn; fill from the official VOD |
| `data/worlds_2016_masters_final_moves.csv` | Move log of both games: one row per Pokémon action |
| `src/damage.js` | Gen 6 damage rolls + crit rolls via `@smogon/calc` (batched, JSON in/out) |
| `src/damage.py` | Turns rolls into probabilities (16 rolls, 1/16 crits, accuracy, Focus Sash) |
| `src/matrix_game.py` | Zero-sum matrix games: LP solve, dominance pruning, exploitability |
| `src/stochastic.py` | Simultaneous-move stochastic games by backward induction (Shapley stage games); optional exact double oracle per stage |
| `src/doubles.py` | Gen 6 doubles turn engine (2v2 with bench): turn order, Trick Room, Protect, Fake Out, Wide Guard, weather, Intimidate, Sash, replacements |
| `src/rules.py` | 2016 time-out rule: Pokémon remaining, then HP% over all four brought, then total HP |
| `examples/endgame_groudon_vs_rayquaza.py` | Exact 1v1 endgame with real sets (template for real endgames) |
| `examples/g2t1_origin_pulse_chance.py` | Chance node: G2 T1 Origin Pulse KO on Gengar |
| `examples/g2t4_endgame.py` | Claim 4: G2 T4 endgame, Protect vs Eruption (`--turns`, `--hp-step`) |
| `examples/g1t1_matrix_game.py` | G1 T1 (the Raichu turn) as a 3×3 matrix game; payoffs to be filled |
| `examples/g1_endgame.py` | G1 T8/T9 endgame to the real game clock (`--turn`, `--hp-step`, `--workers`) |
| `src/parallel_root.py` | Solves the root's child games in parallel processes (`--workers`) |
| `src/sensitivity.py` | Which conclusions survive when matrix entries are only known up to ranges (G1 T1) |
| `results/*.txt` | Solver outputs used in the case study |
| `docs/case_studies.tex` | Case Study 2 write-up: exact endgame results and method |

## Validation

The damage model reproduces the calcs Evans quotes in his team report exactly:
+2 Extreme Speed into his Kyogre 86–102, and Origin Pulse into his Mega Gengar
136–162 (68.8% to OHKO on rolls). See `tests/test_solver.py`.

## Modelling assumptions (state these in the report)

- Complete information: both teams' sets treated as known (2016 used closed team sheets).
- Pokémon brought and leads taken as given.
- Endgame HP rounded to a fixed step; check results are unchanged when the step is halved.
- Timer: the real limit is 15 min of game time (2016 VGC rules s3.2.1); we use a fixed number of
  turns left, then the s3.4.1 rule: more Pokémon remaining, then HP% over all four brought, then total HP.
