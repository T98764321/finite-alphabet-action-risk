# Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures

This repository contains selected source code, experiment protocols, and numerical results accompanying [Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures](https://arxiv.org/abs/2612.26515).

## Paper

Tian Zhang and Zhirong Su, *Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures*, arXiv:2612.26515v1 [cs.IT], cross-listed to Systems and Control (eess.SY), 2026.

- [arXiv abstract and version record](https://arxiv.org/abs/2612.26515)

## Repository overview

The paper develops a source-conditioned excess-drift matrix for finite-alphabet encoder–decoder design. The matrix assigns a one-step Lyapunov cost to each source–action pair, allowing communication paths to be evaluated in terms of the physical action ultimately applied after decoding and fallback.

The repository is organized around the following experimental components.

| Experimental component | Main code | Included results |
|---|---|---|
| Nested codebooks, packet erasures, fallback, and capacity audits | `scripts/experiment07*.py` | Selected phase, decoder, and audit tables under `results/` |
| Joint rate-distortion analysis (07E4) | `scripts/experiment07E4_joint_rate_distortion.py` | `results/experiment07E4_joint_rate_distortion/joint_rate_distortion.json` |
| Joint capacity-control recovery (07H) | `scripts/experiment07H_joint_capacity_control.py` | Audit, summary, and seed-level results under `results/experiment07H_joint_capacity_control_recovery01/` |
| Matched-rate operational packet-erasure experiment | `experiments/operational_packet_erasure/run_operational_packet_erasure_independent.py` | Independent seed 20–39 replication |
| Bitstream fallback evaluation | `scripts/experiment07D_nearest_base_fallback.py` and related codec code | the bitstream fallback result set under `results/` |
| Disjoint closed-loop comparison | `experiments/operational_packet_erasure/route_b_v2_disjoint_closed_loop.py` | `results/route_b_v2_disjoint_closed_loop_seed300_339/` |
| Pair-risk prediction validation | `scripts/run_action_risk_predictive_validation.py` | `results/action_risk_predictive_validation/` |
| Continuous-cost selector development and held-out evaluation | `scripts/continuous_cost_selector_experiment.py` | `results/continuous_cost_selector_development/` and `results/continuous_cost_selector_heldout/` |
| Independent mean-shift stress test | `scripts/continuous_cost_mean_shift_validation.py` and `scripts/continuous_cost_mean_shift_event_diagnostic.py` | `results/continuous_cost_mean_shift_independent_280_319/` |
| Predictive phase analysis and action-separation certificate | `scripts/path1_phase_transition.py`, `scripts/seed_block_predictive_calibration.py`, `scripts/finalize_seed_block_phase_figures.py`, and `scripts/path3_action_separation_feasibility.py` | Corresponding directories under `results/` |
| Proposition III.10 exact interval certificate | `scripts/proposition_III_10_interval_certificate.py` | `results/proposition_III_10_interval_certificate.json` |

## Metrics and reported findings

Four quantities are kept distinct throughout the experiments:

- **Reconstruction distortion** measures semantic reconstruction error.
- **Step-level Lyapunov-event rate** measures the frequency of the specified one-step physical event.
- **Source–action pair score** is the risk objective used to evaluate encoder–decoder paths.
- **Cumulative LQR cost** measures trajectory-level closed-loop performance.

The matched-rate experiment compares layered and flat codebooks at equal offered index-bit rates. Table IV reports the $N=48$ baseline at zero control noise and fallback action 0; both arms transmit four offered index bits per 48-symbol block. The flat arm has lower reconstruction distortion in all four erasure settings and lower Lyapunov risk in the first three. Under base-loss stress, the layered arm has lower Lyapunov risk despite its higher distortion. At the mild-progressive setting, the paired seed-level differences (layered minus flat) are 0.02149 for reconstruction distortion and 0.05625 for Lyapunov-event rate. Under base-loss stress, the distortion difference is 0.03030 and the Lyapunov-risk difference is -0.02043. These condition-specific contrasts show why the two measures must be reported separately.

The independent pair-risk validation uses 40 seed/codebook clusters, block lengths $N\in\{24,48,96\}$, three erasure scenarios, 50 source blocks per cluster-condition, and 20 packet/state/noise replays per block. Predicted pair risk closely tracks both the realized pair score and the realized one-step physical excess drift. The seed/codebook cluster is the inference unit.

The bitstream fallback audit evaluates P0, P1, and P2 through their actual message encoders and decoders. The disjoint closed-loop study compares the layered operational code with a matched-rate flat code over 40 paired seed clusters and a horizon of 100 steps. Source labels are exogenous in this study, and trajectory-level LQR cost is reported separately from semantic distortion and step-level event rate.

The continuous-cost mean-shift study uses 40 independent seed/codebook clusters (seeds 280–319), three block lengths, three erasure scenarios, and mean-shift levels 0, 0.5, and 1. Its comparisons among the nominal selector, shifted-mean oracle, and flat selector depend on the metric and operating condition.

## Data provenance and interpretation

The `results/` directory contains selected seed-level, trajectory-level, calibration, audit, and summary files. The release includes the 07E4 joint rate-distortion result and the 07H audit, summary, and seed-level CSV files.

### Matched-rate source data

The paper's Table IV uses the baseline configuration at $N=48$, 100 blocks per seed, zero control noise, fallback action 0, and 20 seed/codebook clusters (seeds 0–19). The row-level CSV for those 20 clusters is not included in this repository. The available file under `experiments/operational_packet_erasure/operational_packet_erasure_independent_seed20_39/` is an independent seed 20–39 replication; it is not the row-level source of Table IV.

### Pair-risk prediction validation

The paper's 40-cluster prediction validation is stored under `results/action_risk_predictive_validation/`. In particular, `calibration_summary.csv` compares mean predicted pair risk with realized pair risk and realized physical excess drift. `pooled_calibration.csv` reports pooled seed-cluster residuals and intervals. These files contain the results used for the paper's predictive validation.

### Mean-shift aggregate calibration

`results/mean_shift_update/calibration_summary.csv` is retained as a legacy aggregate result. The predictive-validation results are stored separately under `results/action_risk_predictive_validation/`. The script `scripts/continuous_cost_mean_shift_event_diagnostic.py` produces `event_margin_diagnostic.csv`, which reports event rates and event-margin quantiles for 48 source-class/action combinations across the three mean-shift levels.

### Predictive phase analysis inputs

The 07H seed-level results are included at `results/experiment07H_joint_capacity_control_recovery01/joint_capacity_control_seed_results.csv`. The upstream 07I raw seed-level input CSVs are not included. The matched 07H/07I event audit and published phase summaries are retained under `results/seed_block_phase_figures/` and `results/path1_phase_transition/`. The final figure-assembly script also requires intermediate CSV outputs produced by the seed-block calibration script.

The stopped-regret/costate audit reuses trajectories from the disjoint closed-loop evaluation. Existing result-directory names are retained to keep file references stable.

### Proposition III.10 interval certificate

The exact rational certificate accompanies Proposition III.10 of arXiv:2612.26515v1. Run it from the repository root with:

~~~bash
python scripts/proposition_III_10_interval_certificate.py
~~~

The script uses only the Python standard library and writes `results/proposition_III_10_interval_certificate.json`. It constructs the rational Sturm sequence, verifies the three root-isolating intervals and their endpoint variation counts, checks the Weyl eigenvalue enclosures and square-root endpoints, and evaluates all 48 region triples and 12 ordered action pairs using outward rational interval arithmetic. The JSON records the exact rational bounds, worst cases, and checks against the conservative bounds stated in the paper.

## Reproduction

Install the pinned Python dependencies from the repository root:

~~~bash
python -m pip install -r requirements.txt
~~~

The pair-risk prediction validation can be rerun with:

~~~bash
python scripts/run_action_risk_predictive_validation.py --out results/action_risk_predictive_validation_reproduction --clusters 40 --blocks 50 --replays 20 --bootstrap 4000
~~~

The continuous-cost mean-shift validation can be rerun to a new output directory with:

~~~bash
python scripts/continuous_cost_mean_shift_validation.py --outdir results/continuous_cost_mean_shift_reproduction
~~~

Some earlier 07A–07I stages also depend on intermediate experiment outputs that are not included in this release, so those scripts are not all standalone reproduction commands.

## Citation

If you use this repository, please cite the accompanying paper. Machine-readable citation metadata is provided in `CITATION.cff`.

## Release contents

This repository is a curated computational release. The manuscript source and compiled PDF are maintained separately.
