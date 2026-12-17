# Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures

Reproduction materials for [arXiv:2612.26515](https://arxiv.org/abs/2612.26515).

**Tian Zhang and Zhirong Su** · arXiv:2612.26515v1 · cs.IT (cross-listed to eess.SY)

## Paper-to-code map

| Paper component | Code | Saved results |
|---|---|---|
| Matched-rate packet-erasure experiment (VI-B, VII-A) | `experiments/operational_packet_erasure/run_operational_packet_erasure_independent.py`; `scripts/experiment07A_nested_codebook_v2.py` | `experiments/operational_packet_erasure/operational_packet_erasure_independent_seed20_39/` |
| Bitstream fallback audit (VI-C, VII-B.1) | The seed-200–239 result set is retained; its bitstream replay script is not included. | `results/v34_closed_loop_bitstream_seed200_239/` |
| Disjoint closed-loop evaluation (VI-D, VII-B.2) | `experiments/operational_packet_erasure/route_b_v2_disjoint_closed_loop.py` | `results/route_b_v2_disjoint_closed_loop_seed300_339/` |
| Stopped-regret and radius-sensitivity audit (VI-E, VII-B.3) | The trajectory data are available; the stopped-regret post-processing script and derived tables are not included. | `results/route_b_v2_disjoint_closed_loop_seed300_339/trajectory_level_results.csv` |
| Binary-risk selector development and factorial audit (VI-F, VII-C.1–3) | The held-out binary-risk arm is included in the selector experiment; the dedicated factorial-audit and binary-risk development scripts/results are not included. | Held-out selector records: `results/continuous_cost_selector_heldout/` |
| Continuous excess-drift selector (VI-G) | `scripts/continuous_cost_selector_experiment.py` | `results/continuous_cost_selector_development/`; `results/continuous_cost_selector_heldout/` |
| Mean-shift validation (VI-G, VII-D) | `scripts/continuous_cost_mean_shift_validation.py`; `scripts/continuous_cost_mean_shift_event_diagnostic.py` | `results/continuous_cost_mean_shift_independent_280_319/`; seed-level records in `results/mean_shift_update/` |
| Independent pair-risk prediction validation (VI-H, VII-E) | `scripts/run_action_risk_predictive_validation.py` | `results/action_risk_predictive_validation/` |
| Action-separation perturbation analysis | `scripts/path3_action_separation_feasibility.py` | `results/path3_action_separation/` |
| Uniform interval certificate (Appendix C, Proposition III.10) | `scripts/proposition_III_10_interval_certificate.py` | `results/proposition_III_10_interval_certificate.json` |

## Reproduction

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Reproduce the matched-rate packet-erasure experiment:

```bash
python experiments/operational_packet_erasure/run_operational_packet_erasure_independent.py --outdir results/operational_packet_erasure_reproduction --seeds 20 --seed-start 20 --blocks 100 --N 12 24 48 96
```

Reproduce the disjoint closed-loop evaluation:

```bash
python experiments/operational_packet_erasure/route_b_v2_disjoint_closed_loop.py --seed-start 300 --seed-count 40 --horizon 100 --output-dir results/route_b_v2_disjoint_closed_loop_reproduction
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
