# Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures

Reproducibility materials for **Tian Zhang and Zhirong Su**, “Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures,” [arXiv:2612.26515v1](https://arxiv.org/abs/2612.26515).

## Paper-to-repository map

| Paper section | Study or result | Repository materials |
|---|---|---|
| III, Table II, Appendix C | Finite-action separation and uniform parameter-box certificate | `scripts/proposition_III_10_interval_certificate.py`; `results/proposition_III_10_interval_certificate.json` |
| VI-B, VII-A (Table IV) | Operational matched-rate comparison at N = 48 | `results/table_iv_operational_matched_rate.csv`; run `python scripts/verify_table_iv.py` to verify all eight reported cells. |
| III-B | Random-direction shell audit of the geometric conditions (Table I) | `audit/v48/h_family_random_audit.py`; `audit/v48/results/H_family_random_audit.csv`; run `python scripts/reproduce_table_i.py` to regenerate and verify the archived results. |
| V | Source-conditioned action risk and continuous excess-drift cost | The conditional Lyapunov event-risk matrix `R_{0.005}` in Table III is reconstructed by `scripts/reproduce_table_iii_risk_matrix.py` using the shared operational model; continuous excess-drift cost is implemented in the operational and selector experiments below |
| VI-B, VII-A | Matched-rate packet-erasure experiment and Table V calibration | `experiments/operational_packet_erasure/run_operational_packet_erasure_independent.py`; the 100 selected seed-level records underlying Table V are archived in `results/table_v_100_seed_calibration/table_v_seed_level.csv`, with batch totals in `table_v_batch_summary.csv`. Run `python scripts/reproduce_table_v.py` to verify the four batch summaries and pooled counts. |
| VI-C, VII-B.1 | Bitstream-based fallback audit | `scripts/v34_closed_loop_independent.py` generates the independent V34 paired closed-loop batch; `scripts/v34_message_codec_audit.py` checks bitstream serialization and decoding. Saved paired results are in `results/v34_closed_loop_bitstream_seed200_239/`. |
| VI-D, VII-B.2 | Disjoint closed-loop evaluation | `experiments/operational_packet_erasure/route_b_v2_disjoint_closed_loop.py`; `results/route_b_v2_disjoint_closed_loop_seed300_339/` |
| VI-E, VII-B.3 | Finite-horizon persistence and stopped-regret validation | `scripts/route_b_v2_geometric_regret_lqr_audit.py` reproduces the seed-300–339 closed-loop batch with the three tested radii and computes persistence, first-exit, stopped geometric-regret, and stopped LQR-lookahead-regret quantities. It uses the same deterministic source, state, channel, noise, flat-codebook, and nested-codebook streams as the VI-D generator. Outputs include `geometry_regret_trajectory_results.csv`, `geometry_regret_summary.csv`, and `study_metadata.json`. The 54-row, 18-cell-per-radius summary is archived at `results/route_b_v2_geometric_regret_rho_audit_seed300_339/geometry_regret_summary.csv`. |
| VI-F, VII-C.1–3 | Binary-risk selector development, factorial mechanism audit, independent validation, and threshold sensitivity | Factorial generation and summaries: `experiments/operational_packet_erasure/audit_zero_path_factorial.py`, `audit_zero_path_factorial_layers.py`, `summarize_zero_path_factorial.py`, and `summarize_factorial_layers.py`; factorial outputs are in `experiments/operational_packet_erasure/zero_path_factorial_audit/` and `zero_path_factorial_layer_audit/`. The completed M9 held-out validation and threshold-sensitivity study uses `experiments/operational_packet_erasure/validate_zero_path_riskaware_heldout_lambda0275_m9.py`: seeds 200–239, 40 seed clusters, N = 24, 48, 96, and a frozen lambda = 0.275 candidate. Its recorded outputs comprise 2,160 held-out seed metrics, 43,200 threshold-sensitivity seed metrics, and 360 threshold-sensitivity summaries. The paired-bootstrap archive contains 20 risk contrasts over the same 40 clusters. The seven archived result files are included in `results/risk_aware_zero_path_heldout_lambda0275_m9/` (2,160 held-out seed metrics, 43,200 threshold-sensitivity seed metrics, 360 threshold-sensitivity summaries, the held-out protocol, lambda summary, and paired-bootstrap audits). |
| VI-F, VII-C.2 | Development comparison and risk-constrained multiplier selection (Table XVI) | `results/table_xvi_development/development_seed_metrics.csv` and the three refinement outputs `refinement_per_N_summary.csv`, `refinement_lambda_selection.csv`, and `refinement_selection.json`; run `python scripts/reproduce_table_xvi.py` to recompute the per-block-length constraints and final selection. The independent held-out validation is reported separately in Table XVII. |
| VI-G, VII-D | Continuous excess-drift selector and independent mean-shift validation | `scripts/continuous_cost_selector_experiment.py`; `scripts/continuous_cost_mean_shift_validation.py`; `scripts/continuous_cost_mean_shift_event_diagnostic.py`. Selector records are in `results/continuous_cost_selector_development/` and `results/continuous_cost_selector_heldout/`; mean-shift summaries and seed-level updates are in `results/continuous_cost_mean_shift_independent_280_319/` and `results/mean_shift_update/`. |
| VI-H, VII-E | Independent predictive validation of action risk | `scripts/run_action_risk_predictive_validation.py`; `scripts/summarize_action_risk_validation.py`; `results/action_risk_predictive_validation/` |
| V, supplementary analysis | Action-separation perturbation analysis | `scripts/path3_action_separation_feasibility.py`; `results/path3_action_separation/` |

Table IV uses the eight-cell aggregate archived in `results/table_iv_operational_matched_rate.csv`. The `operational_packet_erasure_independent_seed20_39/` directory is a separate seed batch and is retained as supporting experiment material; it is not used as the Table IV source.

Reconstruction distortion, one-step Lyapunov-event rate, source–action pair risk, and cumulative closed-loop LQR cost are reported as separate performance measures.

## Reproduction

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Verify the archived Table IV values:

```bash
python scripts/verify_table_iv.py
```

Run a separate 20-seed operational packet-erasure batch (seeds 20–39). This is an additional experiment run, not the archived Table IV source:

```bash
python experiments/operational_packet_erasure/run_operational_packet_erasure_independent.py --outdir results/operational_packet_erasure_reproduction --seeds 20 --seed-start 20 --blocks 100 --N 12 24 48 96
```

Run the disjoint closed-loop evaluation:

```bash
python experiments/operational_packet_erasure/route_b_v2_disjoint_closed_loop.py --seed-start 300 --seed-count 40 --horizon 100 --output-dir results/route_b_v2_disjoint_closed_loop_reproduction
```

Reproduce the VI-E persistence and stopped-regret audit on the same deterministic seed/codebook batch:

```bash
python scripts/route_b_v2_geometric_regret_lqr_audit.py --seed-start 300 --seed-count 40 --horizon 100 --output-dir results/route_b_v2_geometric_regret_rho_audit_seed300_339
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

Run the M9 independent binary-risk validation and threshold-sensitivity study separately in a clean directory:

```bash
M9_TMP=$(mktemp -d)
cp experiments/operational_packet_erasure/{run_operational_packet_erasure_v2_ablation2.py,validate_zero_path_riskaware_heldout_lambda0275_m9.py} "$M9_TMP/"
(cd "$M9_TMP" && python validate_zero_path_riskaware_heldout_lambda0275_m9.py)
```

Run the independent continuous-cost mean-shift validation:

```bash
python scripts/continuous_cost_mean_shift_validation.py --outdir results/continuous_cost_mean_shift_reproduction
```

Run the independent pair-risk predictive validation and rebuild its paired-comparison and pooled-calibration tables:

```bash
PRED_TMP=results/action_risk_predictive_validation_reproduction
python scripts/run_action_risk_predictive_validation.py --out "$PRED_TMP" --clusters 40 --blocks 50 --replays 20 --bootstrap 4000
python scripts/summarize_action_risk_validation.py --results "$PRED_TMP"
```

Reproduce continuous-cost selector development and held-out evaluation in a fresh checkout so the archived result directories remain unchanged:

```bash
SEL_TMP=$(mktemp -d)
git clone --depth 1 https://github.com/T98764321/finite-alphabet-action-risk.git "$SEL_TMP/repo"
(
  cd "$SEL_TMP/repo"
  python scripts/continuous_cost_selector_experiment.py --mode development
  python scripts/continuous_cost_selector_experiment.py --mode heldout --lambda-L 0.5
)
```

Verify the interval certificate:

```bash
python scripts/proposition_III_10_interval_certificate.py
```

The certificate script uses the Python standard library and regenerates `results/proposition_III_10_interval_certificate.json`. It checks the rational Sturm sequence and root intervals, Weyl eigenvalue enclosures, square-root endpoint bounds, 48 region triples, and 12 ordered action pairs.

## Reproduction coverage

The VI-E audit script is included and regenerates the persistence and stopped-regret trajectory records from the seed-300–339 deterministic batch; its 54-row summary covering all 3 radii, 3 block lengths, 3 erasure conditions, and 2 coding arms is included. The M9 independent binary-risk validation and threshold-sensitivity study was completed on seeds 200–239 with the frozen lambda = 0.275 setting. The repository archive at `results/risk_aware_zero_path_heldout_lambda0275_m9/` contains 2,160 held-out seed metrics, 43,200 threshold-sensitivity seed metrics, 360 threshold-sensitivity summaries, the held-out protocol, lambda summary, and paired-bootstrap audits over 40 seed clusters. The M9 generator and its shared operational dependency are included here.

## Citation

Please cite the arXiv version:

Tian Zhang and Zhirong Su, “Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures,” arXiv:2612.26515, 2026.

Machine-readable citation metadata is provided in `CITATION.cff`.
