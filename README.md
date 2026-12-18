# Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures

Reproducibility repository for the paper:

**Tian Zhang and Zhirong Su**, “Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures,” [arXiv:2612.26515v1](https://arxiv.org/abs/2612.26515).

The repository is organized around the paper's Sections III–VII and Appendix C. The paper is the reference for mathematical definitions, experimental protocols, and reported conclusions. The notes below distinguish materials currently included in this repository from analyses whose scripts or derived tables are not included.

## Paper-to-repository map

| Paper section | Study or result | Repository materials |
|---|---|---|
| III, Appendix C | Finite-action separation and uniform parameter-box certificate | `scripts/proposition_III_10_interval_certificate.py`; `results/proposition_III_10_interval_certificate.json` |
| V | Source-conditioned action risk and continuous excess-drift cost | Implementations used by the operational and selector experiments below |
| VI-A, VII-A | Matched-rate packet-erasure experiment | `experiments/operational_packet_erasure/run_operational_packet_erasure_independent.py`; supporting nested-codebook implementation `scripts/experiment07A_nested_codebook_v2.py`; saved seed-level and summary results in `experiments/operational_packet_erasure/operational_packet_erasure_independent_seed20_39/` |
| VI-C, VII-B.1 | Bitstream-based fallback audit | Saved bitstream replay outputs in `results/v34_closed_loop_bitstream_seed200_239/`. The dedicated replay script is not included in this repository. |
| VI-D, VII-B.2 | Disjoint closed-loop evaluation | `experiments/operational_packet_erasure/route_b_v2_disjoint_closed_loop.py`; `results/route_b_v2_disjoint_closed_loop_seed300_339/` |
| VI-E, VII-B.3 | Finite-horizon persistence and stopped-regret validation | Uses the VI-D trajectories in `results/route_b_v2_disjoint_closed_loop_seed300_339/trajectory_level_results.csv`. The stopped-regret post-processing script and derived tables are not included. |
| VI-F, VII-C.1–3 | Binary-risk selector development, factorial mechanism audit, independent validation, and threshold sensitivity | The binary-risk held-out arm is recorded in `results/continuous_cost_selector_heldout/`. The dedicated factorial-audit and threshold-sensitivity scripts and full derived tables are not included. |
| VI-G, VII-D | Continuous excess-drift selector and independent mean-shift validation | `scripts/continuous_cost_selector_experiment.py`; `scripts/continuous_cost_mean_shift_validation.py`; `scripts/continuous_cost_mean_shift_event_diagnostic.py`. Selector records are in `results/continuous_cost_selector_development/` and `results/continuous_cost_selector_heldout/`; mean-shift summaries and seed-level updates are in `results/continuous_cost_mean_shift_independent_280_319/` and `results/mean_shift_update/`. |
| VI-H, VII-E | Independent predictive validation of action risk | `scripts/run_action_risk_predictive_validation.py`; `scripts/summarize_action_risk_validation.py`; `results/action_risk_predictive_validation/` |
| V, supplementary analysis | Action-separation perturbation analysis | `scripts/path3_action_separation_feasibility.py`; `results/path3_action_separation/` |

The paper reports reconstruction distortion, one-step Lyapunov-event rate, source–action pair risk, and cumulative closed-loop LQR cost as distinct quantities. These measures are not interchangeable; the repository keeps the corresponding experiments and result files separate.

## Reproduction

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the matched-rate packet-erasure experiment:

```bash
python experiments/operational_packet_erasure/run_operational_packet_erasure_independent.py --outdir results/operational_packet_erasure_reproduction --seeds 20 --seed-start 20 --blocks 100 --N 12 24 48 96
```

Run the disjoint closed-loop evaluation:

```bash
python experiments/operational_packet_erasure/route_b_v2_disjoint_closed_loop.py --seed-start 300 --seed-count 40 --horizon 100 --output-dir results/route_b_v2_disjoint_closed_loop_reproduction
```

Run the independent continuous-cost mean-shift validation:

```bash
python scripts/continuous_cost_mean_shift_validation.py --outdir results/continuous_cost_mean_shift_reproduction
```

Run the independent pair-risk predictive validation:

```bash
python scripts/run_action_risk_predictive_validation.py --out results/action_risk_predictive_validation_reproduction --clusters 40 --blocks 50 --replays 20 --bootstrap 4000
```

Verify the interval certificate:

```bash
python scripts/proposition_III_10_interval_certificate.py
```

The certificate script uses the Python standard library and regenerates `results/proposition_III_10_interval_certificate.json`. It checks the rational Sturm sequence and root intervals, Weyl eigenvalue enclosures, square-root endpoint bounds, 48 region triples, and 12 ordered action pairs.

## Scope of the released materials

The repository contains the principal executable studies and selected result records cited above. Some paper analyses are represented by their saved input trajectories or summary records, while their dedicated post-processing scripts or full derived tables are not included; these cases are identified explicitly in the map. In particular, the bitstream fallback replay, stopped-regret post-processing, and full binary-risk factorial/threshold audit are not presented as independently reproducible from the files currently listed here.

## Retained supporting research records\n\nThe following earlier experiment scripts and derived records are retained for provenance and follow-up analysis. They are not substitutes for the paper's principal independent validation studies.\n\n| Supporting line | Retained materials |\n|---|---|\n| Earlier packet-erasure, fallback, and capacity audits | `scripts/experiment07B_test_channel_audit.py`, `scripts/experiment07D_nearest_base_fallback.py`, `scripts/experiment07E4_joint_rate_distortion.py`, `scripts/experiment07F1_layered_erasure_audit.py`, `scripts/experiment07F2_codebook_scaling.py`, `scripts/experiment07G2_full_grid_control_coupling.py`, `scripts/experiment07H_joint_capacity_control.py`; related scripts `scripts/experiment07I_decoder_audit.py`, `scripts/experiment07I_lyapunov_noise_threshold.py`, and `scripts/experiment07I_posterior_risk_decoder.py` |\n| Retained capacity and phase-transition records | `results/experiment07H_joint_capacity_control_recovery01/`, `results/experiment07E4_joint_rate_distortion/`, `results/path1_phase_transition/`, and `results/seed_block_phase_figures/` |\n| Reproduction and post-processing utilities | `scripts/finalize_seed_block_phase_figures.py`, `scripts/path1_phase_transition.py`, and `scripts/seed_block_predictive_calibration.py` |\n\nThese records document earlier development and supporting diagnostics. Their sampling designs and inferential roles differ from the independent seed-cluster studies mapped to Sections VI–VII.

## Citation

Please cite the arXiv version:

Tian Zhang and Zhirong Su, “Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures,” arXiv:2612.26515, 2026.

Machine-readable citation metadata is provided in `CITATION.cff`.
