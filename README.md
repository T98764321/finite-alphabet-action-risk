# Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures

Reproduction materials for [arXiv:2612.26515](https://arxiv.org/abs/2612.26515).

**Tian Zhang and Zhirong Su** · arXiv:2612.26515v1 · cs.IT (cross-listed to eess.SY)

## Paper-to-code map

| Paper component | Code | Saved results |
|---|---|---|
| Matched-rate packet-erasure experiment (VI-B, VII-A) | `experiments/operational_packet_erasure/run_operational_packet_erasure_independent.py`; `scripts/experiment07A_nested_codebook_v2.py` | `experiments/operational_packet_erasure/operational_packet_erasure_independent_seed20_39/` |
| Bitstream fallback audit (VI-C, VII-B.1) | The seed-200–239 result set is retained; its bitstream replay script is not currently included. | `results/v34_closed_loop_bitstream_seed200_239/` |
| Disjoint closed-loop evaluation (VI-D, VII-B.2) | `experiments/operational_packet_erasure/route_b_v2_disjoint_closed_loop.py` | `results/route_b_v2_disjoint_closed_loop_seed300_339/` |
| Stopped-regret and radius-sensitivity audit (VI-E, VII-B.3) | Uses the trajectories from the disjoint closed-loop run; the stopped-regret post-processing script is not currently included. | Trajectory inputs: `results/route_b_v2_disjoint_closed_loop_seed300_339/trajectory_level_results.csv` |
| Continuous excess-drift selector (VI-G) | `scripts/continuous_cost_selector_experiment.py` | `results/continuous_cost_selector_development/`; `results/continuous_cost_selector_heldout/` |
| Mean-shift validation (VI-G, VII-D) | `scripts/continuous_cost_mean_shift_validation.py`; `scripts/continuous_cost_mean_shift_event_diagnostic.py` | `results/continuous_cost_mean_shift_independent_280_319/`; seed-level records in `results/mean_shift_update/` |
| Independent pair-risk prediction validation (VI-H, VII-E) | `scripts/run_action_risk_predictive_validation.py` | `results/action_risk_predictive_validation/` |
| Action-separation perturbation analysis | `scripts/path3_action_separation_feasibility.py` | `results/path3_action_separation/` |
| Uniform interval certificate (Appendix C, Proposition III.10) | `scripts/proposition_III_10_interval_certificate.py` | `results/proposition_III_10_interval_certificate.json` |

The repository also retains earlier capacity, decoder, and phase-boundary experiments under their original `experiment07*` names. They are supporting research records and are not used as substitutes for the paper's later independent validation studies.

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

The certificate uses the Python standard library and regenerates `results/proposition_III_10_interval_certificate.json`. It checks the rational Sturm sequence and root intervals, Weyl eigenvalue enclosures, square-root endpoint bounds, 48 region triples, and 12 ordered action pairs.

## Reported quantities

The paper reports reconstruction distortion, one-step Lyapunov-event rate, source–action pair risk, and cumulative closed-loop LQR cost as distinct quantities.

## Citation

Tian Zhang and Zhirong Su, “Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures,” arXiv:2612.26515, 2026.

Machine-readable citation metadata is provided in `CITATION.cff`.
