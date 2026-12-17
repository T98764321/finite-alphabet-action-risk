# Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures

This repository contains selected experiment code and numerical evidence accompanying the paper, now publicly available on arXiv as [arXiv:2612.26515](https://arxiv.org/abs/2612.26515) ([HTML version](https://arxiv.org/html/2612.26515v1)). The manuscript source and compiled PDF are maintained separately from this curated computational repository.

## Paper

- **Title:** Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures
- **arXiv:** [2612.26515](https://arxiv.org/abs/2612.26515)
- **HTML:** [arXiv:2612.26515v1](https://arxiv.org/html/2612.26515v1)

## Repository scope

The release is organized around the following experimental components:

| Component | Main code | Evidence |
|---|---|---|
| Nested finite-alphabet codebook and channel audits | `scripts/experiment07A`–`scripts/experiment07G2` | Selected audit and phase tables under `results/` |
| Joint capacity-control recovery and decoder audits | `scripts/experiment07H*`, `scripts/experiment07I*` | Decoder, calibration, and phase-audit tables under `results/` |
| Matched-rate packet-erasure evaluation | `experiments/operational_packet_erasure/` | Main seed-0–19 data under `operational_packet_erasure_results/`; independent replications under the corresponding seed-range directories |
| Disjoint closed-loop evaluation | `experiments/operational_packet_erasure/route_b_v2_disjoint_closed_loop.py` | `results/route_b_v2_disjoint_closed_loop_seed300_339/` |
| Bitstream fallback audit | `scripts/experiment07D_nearest_base_fallback.py` and related codec code | `results/v34_closed_loop_bitstream_seed200_239/` |
| Independent pair-score prediction validation | `scripts/run_action_risk_predictive_validation.py` | `results/action_risk_predictive_validation/` |
| Earlier continuous-cost selector development (historical) | `scripts/continuous_cost_selector_experiment.py` | `results/continuous_cost_selector_development/`, `results/continuous_cost_selector_heldout/` |
| Corrected continuous-cost mean-shift validation | `scripts/continuous_cost_mean_shift_validation.py`, `scripts/continuous_cost_mean_shift_event_diagnostic.py` | `results/continuous_cost_mean_shift_independent_280_319/` |
| Predictive phase analysis | `scripts/path1_phase_transition.py`, `scripts/seed_block_predictive_calibration.py` | `results/path1_phase_transition/`, `results/seed_block_phase_figures/` |
| Local action-separation certificate | `scripts/path3_action_separation_feasibility.py` | `results/path3_action_separation/` |

## Interpretation of reported metrics

The experiments report distinct quantities that should not be conflated:

- Reconstruction distortion measures reconstruction quality.
- The step-level event rate measures the frequency of the specified Lyapunov event.
- The source–action pair score evaluates the corresponding paired prediction or selection task.
- Cumulative LQR cost measures closed-loop control performance.

The historical V61 matched-rate comparison found higher reconstruction distortion for the layered code than for the equal-rate flat code in all four tested erasure settings. Its event rate was lower under base-loss stress and higher in the other three settings. In the disjoint closed-loop evaluation, the layered code had higher semantic distortion across the tested grid, while event rate and cumulative LQR cost varied with the erasure regime.

## Data organization and evaluation roles

The `results/` directory contains selected seed-level, trajectory-level, calibration, audit, and summary tables. The corrected mean-shift study uses direct sampling from the stated source-conditioned support balls; its protocol and numerical summary are recorded under `results/continuous_cost_mean_shift_independent_280_319/`. Running the study generates seed-level metrics and paired seed-cluster bootstrap summaries. Raw trajectory archives and exploratory or pilot outputs are not part of this curated release.

### Matched-rate table provenance

The V61 matched-rate table is computed from the seed-level file:

`experiments/operational_packet_erasure/operational_packet_erasure_results/operational_packet_erasure_seed_results.csv`

The reported table uses the `baseline` configuration, `N=48`, 100 blocks per seed, `sigma_y=0`, and `fallback_action=0`, using seeds 0–19. Aggregating these 20 seed clusters reproduces all eight reported layered/flat means across the four erasure settings to the five decimal places shown in the manuscript.

The file under `operational_packet_erasure_local_reproduction/` is a separate local reproduction of the seed-0–19 run. Its file hash differs from the main result file, but the selected `N=48` matched-rate aggregates agree exactly at the reported precision.

The directories `operational_packet_erasure_independent_seed20_39/`, `operational_packet_erasure_independent_seed40_59/`, and `operational_packet_erasure_independent_seed60_99/` contain independent seed-range replications. They are robustness checks, not the row-level source of the V61 matched-rate table, and should not be pooled into or substituted for its reported estimates.

### Other evaluation roles

The disjoint closed-loop evaluation and the action-risk predictive validation are distinct evaluation lines. The stopped-regret/costate audit reuses the disjoint closed-loop trajectories rather than constituting an independent experiment.

### Supplementary mean-shift results

The additional tables committed in `results/mean_shift_update/` extend the corrected mean-shift study:

- `seed_metrics.csv` contains the seed-level results for seeds 280–319.
- `paired_cluster_bootstrap.csv` contains the paired seed-cluster bootstrap comparisons.
- `calibration_summary.csv` records the separate event-risk diagnostic for the event `V(Y_next) > 0.7 V(Y) + 0.15`.

For this event definition and operating grid, all 48 source-class/action/shift combinations had empirical Monte Carlo event frequencies of either 0 or 1, producing zero Brier scores. The event-margin diagnostic script reports margin quantiles, while `calibration_summary.csv` contains the archived calibration summary. The mean-shift experiment protocol and results are documented in `results/continuous_cost_mean_shift_independent_280_319/`.

## Reproducibility

The Python scripts are provided as the experiment implementations. Run them from the repository root so their relative paths resolve as intended. The selected result tables are included to make the reported analyses inspectable without rerunning every experiment.

The pinned third-party dependencies are listed in `requirements.txt`. Each script exposes its supported command-line options through `--help`; run computational scripts individually from the repository root.

## Scope of this release

This repository is a curated computational release. It does not include the manuscript source or compiled PDF, temporary files, backup scripts, pilot outputs, or raw NPZ trajectory archives.

## Environment

The curated scripts were syntax-checked with Python in the project environment.
The directly used third-party dependencies and tested versions are pinned in
`requirements.txt`. Install them with:

    python -m pip install -r requirements.txt

Run commands from the repository root so that relative result paths resolve
as intended. Individual script options can be inspected with `--help`.
The included result tables are curated outputs used for the reported analyses;
rerunning computational experiments may be expensive.

## Main analysis entry points

- `scripts/run_action_risk_predictive_validation.py`
- `scripts/continuous_cost_selector_experiment.py` (historical selector development)
- `scripts/continuous_cost_mean_shift_validation.py`
- `scripts/continuous_cost_mean_shift_event_diagnostic.py`
- `scripts/derive_selector_stage_decomposition.py`
- `scripts/path1_phase_transition.py`
- `scripts/path3_action_separation_feasibility.py`
- `experiments/operational_packet_erasure/route_b_v2_disjoint_closed_loop.py`
- `experiments/operational_packet_erasure/run_operational_packet_erasure_independent.py`
