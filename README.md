# Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures

Reproduction code and numerical results for [arXiv:2612.26515](https://arxiv.org/abs/2612.26515).

**Tian Zhang and Zhirong Su** · arXiv:2612.26515v1 · cs.IT (cross-listed to eess.SY)

## Paper-to-code map

| Paper component | Code | Results |
|---|---|---|
| Matched-rate packet-erasure experiment (Sections VI-B, VII-A) | `experiments/operational_packet_erasure/run_operational_packet_erasure_independent.py`; `scripts/experiment07A_nested_codebook_v2.py` | `experiments/operational_packet_erasure/operational_packet_erasure_independent_seed20_39/` |
| Bitstream fallback audit (Sections VI-C, VII-B.1) | `scripts/experiment07D_nearest_base_fallback.py` and associated codec scripts | Fallback audit outputs under `results/` |
| Disjoint closed-loop evaluation (Sections VI-D, VII-B.2) | `experiments/operational_packet_erasure/route_b_v2_disjoint_closed_loop.py` | `results/route_b_v2_disjoint_closed_loop_seed300_339/` |
| Stopped-regret and radius-sensitivity audit (Sections VI-E, VII-B.3) | `experiments/operational_packet_erasure/route_b_v2_disjoint_closed_loop.py` and the associated analysis scripts | `results/route_b_v2_disjoint_closed_loop_seed300_339/` |
| Binary-risk selector development and validation (Section VI-F, VII-C) | `scripts/path1_phase_transition.py`, `scripts/seed_block_predictive_calibration.py`, `scripts/finalize_seed_block_phase_figures.py`, and the relevant `experiment07*.py` scripts | `results/path1_phase_transition/` and `results/seed_block_phase_figures/` |
| Continuous excess-drift selector and mean-shift validation (Sections VI-G, VII-D) | `scripts/continuous_cost_selector_experiment.py`, `scripts/continuous_cost_mean_shift_validation.py`, `scripts/continuous_cost_mean_shift_event_diagnostic.py` | `results/continuous_cost_selector_development/`, `results/continuous_cost_selector_heldout/`, and `results/continuous_cost_mean_shift_independent_280_319/` |
| Independent pair-risk prediction validation (Sections VI-H, VII-E) | `scripts/run_action_risk_predictive_validation.py` | `results/action_risk_predictive_validation/` |
| Action-separation feasibility analysis | `scripts/path3_action_separation_feasibility.py` | `results/path3_action_separation/` |
| Exact interval certificate (Appendix C, Proposition III.10) | `scripts/proposition_III_10_interval_certificate.py` | `results/proposition_III_10_interval_certificate.json` |

## Reproduction

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the independent pair-risk prediction validation:

```bash
python scripts/run_action_risk_predictive_validation.py --out results/action_risk_predictive_validation_reproduction --clusters 40 --blocks 50 --replays 20 --bootstrap 4000
```

Run the independent continuous-cost mean-shift validation:

```bash
python scripts/continuous_cost_mean_shift_validation.py --outdir results/continuous_cost_mean_shift_reproduction
```

Verify the exact interval certificate for Proposition III.10:

```bash
python scripts/proposition_III_10_interval_certificate.py
```

The certificate uses the Python standard library and regenerates `results/proposition_III_10_interval_certificate.json`. It verifies the rational Sturm sequence and root intervals, Weyl eigenvalue enclosures, square-root endpoint bounds, all 48 region triples, and all 12 ordered action pairs.

## Quantities reported

The experiments report reconstruction distortion, the one-step Lyapunov-event rate, source–action pair risk, and cumulative closed-loop LQR cost as distinct performance measures.

## Citation

Please cite the accompanying paper:

Tian Zhang and Zhirong Su, “Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures,” arXiv:2612.26515, 2026.

Machine-readable citation metadata is provided in `CITATION.cff`.
