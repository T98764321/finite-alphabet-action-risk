# Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures

This repository provides selected experiment code and numerical results accompanying the paper [Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures](https://arxiv.org/abs/2612.26515).

## Repository overview

The repository contains code and evidence for the following experimental lines.

| Experimental line | Main implementation | Results |
|---|---|---|
| Nested finite-alphabet codebook and channel audits | `scripts/experiment07A`–`scripts/experiment07G2` | Selected audit and phase tables in `results/` |
| Joint capacity-control recovery and decoder audits | `scripts/experiment07H*`, `scripts/experiment07I*` | Decoder, calibration, and phase-audit tables in `results/` |
| Matched-rate packet-erasure evaluation | `experiments/operational_packet_erasure/` | `operational_packet_erasure_results/` and independent seed-range directories |
| Disjoint closed-loop evaluation | `experiments/operational_packet_erasure/route_b_v2_disjoint_closed_loop.py` | `results/route_b_v2_disjoint_closed_loop_seed300_339/` |
| Bitstream fallback audit | `scripts/experiment07D_nearest_base_fallback.py` and related codec code | `results/v34_closed_loop_bitstream_seed200_239/` |
| Pair-score prediction validation | `scripts/run_action_risk_predictive_validation.py` | `results/action_risk_predictive_validation/` |
| Continuous-cost selector development and mean-shift validation | `scripts/continuous_cost_selector_experiment.py`, `scripts/continuous_cost_mean_shift_validation.py` | `results/continuous_cost_selector_development/`, `results/continuous_cost_selector_heldout/`, and `results/continuous_cost_mean_shift_independent_280_319/` |
| Predictive phase analysis and action-separation certificate | `scripts/path1_phase_transition.py`, `scripts/seed_block_predictive_calibration.py`, `scripts/path3_action_separation_feasibility.py` | Corresponding directories under `results/` |

## Metrics and main findings

The reported metrics describe different aspects of the system: reconstruction distortion, step-level Lyapunov-event rate, source–action pair score, and cumulative LQR cost.

In the historical V61 matched-rate comparison, the layered code had higher reconstruction distortion than the equal-rate flat code in all four tested erasure settings. Its event rate was lower under base-loss stress and higher in the other three settings. In the disjoint closed-loop evaluation, semantic distortion was higher for the layered code across the tested grid, while event rate and cumulative LQR cost varied with the erasure regime.

The continuous-cost mean-shift study compares a nominal selector with a shifted-mean oracle over 40 seed/codebook clusters, three block lengths, three erasure scenarios, and three shift levels. Their group-mean differences are small across the reported metrics. Comparisons with flat selection vary by block length, erasure scenario, and metric. Further details are in the study summary and protocol under `results/continuous_cost_mean_shift_independent_280_319/`.

## Data and experiment provenance

The `results/` directory contains selected seed-level, trajectory-level, calibration, audit, and summary tables. Each experiment directory includes its relevant protocol or metadata where applicable. The curated release omits raw NPZ trajectory archives, temporary files, backups, and exploratory pilot outputs.

### V61 matched-rate table

The V61 matched-rate table is computed from:

`experiments/operational_packet_erasure/operational_packet_erasure_results/operational_packet_erasure_seed_results.csv`

It uses the `baseline` configuration, `N=48`, 100 blocks per seed, `sigma_y=0`, `fallback_action=0`, and seeds 0–19. Aggregating these 20 seed clusters reproduces the eight reported layered/flat means across the four erasure settings to the five decimal places shown in the manuscript.

The file in `operational_packet_erasure_local_reproduction/` is a separate reproduction of the seed-0–19 run. Its file hash differs from the main result file, while the selected matched-rate aggregates agree at the reported precision. The directories `operational_packet_erasure_independent_seed20_39/`, `operational_packet_erasure_independent_seed40_59/`, and `operational_packet_erasure_independent_seed60_99/` contain independent replications; they are not the row-level source of the V61 table.

The disjoint closed-loop evaluation and pair-score predictive validation are separate evaluation lines. The stopped-regret/costate audit reuses the disjoint closed-loop trajectories.

## Reproduction

Install the pinned dependencies:

~~~bash
python -m pip install -r requirements.txt
~~~

Run commands from the repository root. Each script lists its command-line options with `--help`. Selected result tables are included for inspection without rerunning the experiments; some computational runs may be expensive.

## Release contents

This is a curated computational release. Manuscript source and compiled PDF are maintained separately.
