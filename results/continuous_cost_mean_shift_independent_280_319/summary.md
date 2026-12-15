# Independent mean-shift validation

This study evaluates the continuous-cost selector under controlled shifts of the source-conditioned state means. It uses 40 seed/codebook clusters (280–319), block lengths 24, 48, and 96, three packet-erasure scenarios, mean-shift levels 0, 0.5, and 1, and 100 blocks per condition. The continuous-cost multiplier is fixed at 0.5. The nominal selector retains the alpha=0 cost matrix; the shifted-mean oracle recomputes the cost at the shifted conditional means. All arms share source, state, noise, and erasure realizations.

For source class s, the state is sampled uniformly from the ball centered at c_s + alpha*r_s*u_s with radius (1-alpha)*r_s. The direction u_s is the normalized B.T @ (a_j-a_s) for the action j with the smallest nominal off-diagonal cost in row s.

## Main findings

- The largest absolute group-mean differences between the nominal selector and shifted-mean oracle are 1.3021e-4 for reconstruction distortion, 5.1042e-4 for the realized Lyapunov-event rate, and 2.87e-4 for the empirical pair score.
- Some paired seed-cluster intervals resolve small differences; the result is close empirical performance, not exact equivalence.
- Reconstruction-distortion and event-rate group means are unchanged across the three shift levels, while the pair score changes only slightly.
- Comparisons with flat selection depend on block length, erasure scenario, and metric. The experiment does not establish uniform selector dominance.

## Event-margin diagnostic

For the event V(Y_next) > 0.7*V(Y) + 0.15, 200,000 Monte Carlo draws were used for each of the 48 combinations of shift level, source class, and action. All estimated conditional event probabilities were 0 or 1. No draw fell within 1e-3 of the threshold, and the smallest observed absolute margin was 0.0109355. The resulting zero Brier scores reflect this separation on the tested grid; they are not evidence of non-degenerate probability calibration.

## Reproduction

Run from the repository root:

~~~bash
python scripts/continuous_cost_mean_shift_validation.py --help
python scripts/continuous_cost_mean_shift_validation.py --outdir results/continuous_cost_mean_shift_runs/independent_280_319
python scripts/continuous_cost_mean_shift_event_diagnostic.py --mc-samples 200000
~~~

The validation script writes seed-level metrics, paired seed-cluster bootstrap summaries, and its protocol record. The diagnostic script writes the event-margin quantiles by shift level, source class, and action. Existing selector-development scripts and result directories are retained separately for provenance.
