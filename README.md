# Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures

Reproducibility repository for the paper:

**Tian Zhang and Zhirong Su**, “Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures,” [arXiv:2612.26515v1](https://arxiv.org/abs/2612.26515).

The repository is organized around the paper's Sections III–VII and Appendix C. The paper is the reference for mathematical definitions, experimental protocols, and reported conclusions. The notes below distinguish materials currently included in this repository from analyses whose scripts or derived tables are not included.

## Paper-to-repository map

| Paper section | Study or result | Repository materials |
|---|---|---|
| III, Appendix C | Finite-action separation and uniform parameter-box certificate | `scripts/proposition_III_10_interval_certificate.py`; `results/proposition_III_10_interval_certificate.json` |
| V | Source-conditioned action risk and continuous excess-drift cost | Implementations used by the operational and selector experiments below |
| VI-B, VII-A | Matched-rate packet-erasure experiment | `experiments/operational_packet_erasure/run_operational_packet_erasure_independent.py`; saved seed-level and summary results in `experiments/operational_packet_erasure/operational_packet_erasure_independent_seed20_39/` |
| VI-C, VII-B.1 | Bitstream-based fallback audit | `scripts/v34_closed_loop_independent.py` generates the independent V34 paired closed-loop batch; `scripts/v34_message_codec_audit.py` checks bitstream serialization and decoding. Saved paired results are in `results/v34_closed_loop_bitstream_seed200_239/`. |
| VI-D, VII-B.2 | Disjoint closed-loop evaluation | `experiments/operational_packet_erasure/route_b_v2_disjoint_closed_loop.py`; `results/route_b_v2_disjoint_closed_loop_seed300_339/` |
| VI-E, VII-B.3 | Finite-horizon persistence and stopped-regret validation | The dedicated stopped-regret post-processing script and required time-resolved state/action/noise histories have not been recovered. The saved VI-D trajectory aggregates are insufficient to reconstruct first-exit times and stopped-regret quantities. This part is not yet independently reproducible from the released files. |
| VI-F, VII-C.1–3 | Binary-risk selector development, factorial mechanism audit, independent validation, and threshold sensitivity | Factorial generation and summaries: `experiments/operational_packet_erasure/audit_zero_path_factorial.py`, `audit_zero_path_factorial_layers.py`, `summarize_zero_path_factorial.py`, and `summarize_factorial_layers.py`; full factorial outputs are in `experiments/operational_packet_erasure/zero_path_factorial_audit/` and `zero_path_factorial_layer_audit/`. The independent M9/threshold-sensitivity generator is `experiments/operational_packet_erasure/validate_zero_path_riskaware_heldout_lambda0275_m9.py`; its generated result directory is not yet archived. |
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

Run the V34 paired closed-loop bitstream study (40 seed/codebook clusters):

```bash
python scripts/v34_closed_loop_independent.py --seed-start 200 --seed-count 40 --horizon 100 --output-dir results/v34_closed_loop_reproduction
```

Run its bitstream codec audit:

```bash
python scripts/v34_message_codec_audit.py --seed-start 200 --seed-count 40 --horizon 100
```

Reproduce the zero-path factorial mechanism audit and its source-layer decomposition in a clean temporary directory (the scripts create fixed output-directory names):

```bash
REPRO_TMP=$(mktemp -d)
cp experiments/operational_packet_erasure/{run_operational_packet_erasure_v2_ablation2.py,audit_zero_path_factorial.py,audit_zero_path_factorial_layers.py,summarize_zero_path_factorial.py,summarize_factorial_layers.py,summarize_final_factorial_evidence.py,validate_zero_path_riskaware_heldout_lambda0275_m9.py} "$REPRO_TMP/"
(
  cd "$REPRO_TMP"
  python audit_zero_path_factorial.py
  python summarize_zero_path_factorial.py
  python audit_zero_path_factorial_layers.py
  python summarize_factorial_layers.py
  python summarize_final_factorial_evidence.py
)
```

The M9 independent binary-risk validation and threshold-sensitivity study can be run separately in a clean directory containing the operational experiment module and its validation script:

```bash
M9_TMP=$(mktemp -d)
cp experiments/operational_packet_erasure/{run_operational_packet_erasure_v2_ablation2.py,validate_zero_path_riskaware_heldout_lambda0275_m9.py} "$M9_TMP/"
(cd "$M9_TMP" && python validate_zero_path_riskaware_heldout_lambda0275_m9.py)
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

The repository contains the principal executable studies and result records cited above. The V34 bitstream study and binary-risk factorial mechanism audit now have their generation scripts and associated result records. The M9/threshold-sensitivity generator is included, but its generated result directory still needs to be archived. VI-E stopped-regret remains incomplete because the dedicated post-processing implementation and required time-resolved histories have not been recovered.

## Citation

Please cite the arXiv version:

Tian Zhang and Zhirong Su, “Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures,” arXiv:2612.26515, 2026.

Machine-readable citation metadata is provided in `CITATION.cff`.
