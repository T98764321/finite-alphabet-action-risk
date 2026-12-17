# Independent mean-shift validation

This study evaluates the continuous-cost selector under controlled shifts of source-conditioned state means. It uses 40 seed/codebook clusters (280–319), block lengths 24, 48, and 96, three packet-erasure scenarios, shift levels 0, 0.5, and 1, and 100 blocks per condition. The continuous-cost multiplier is 0.5. The nominal selector uses the alpha=0 cost matrix; the shifted-mean oracle recomputes the cost at the shifted conditional means. All selectors share source, state, noise, and erasure realizations.

For source class s, states are sampled uniformly from the ball centered at c_s + alpha*r_s*u_s with radius (1-alpha)*r_s. The direction u_s is the normalized B.T @ (a_j-a_s), where j minimizes the nominal off-diagonal cost in row s.

## Main findings

- The largest absolute group-mean differences between the nominal selector and shifted-mean oracle are 1.3021e-4 for reconstruction distortion, 5.1042e-4 for the realized Lyapunov-event rate, and 2.87e-4 for the empirical pair score.
- Reconstruction-distortion and event-rate group means are unchanged across the three shift levels; the pair score changes only slightly.
- Paired seed-cluster intervals resolve some of these small differences.
- Comparisons with flat selection vary by block length, erasure scenario, and metric.

## Event-margin diagnostic

For the event V(Y_next) > 0.7*V(Y) + 0.15, 200,000 Monte Carlo draws were used for each of the 48 combinations of shift level, source class, and action. All estimated conditional event probabilities were 0 or 1, and no draw fell within 1e-3 of the threshold. The smallest observed absolute margin was 0.0109355.

## Reproduction

Run from the repository root:

~~~bash
python scripts/continuous_cost_mean_shift_validation.py --help
python scripts/continuous_cost_mean_shift_validation.py --outdir results/continuous_cost_mean_shift_runs/independent_280_319
python scripts/continuous_cost_mean_shift_event_diagnostic.py --mc-samples 200000
~~~

The validation script writes seed-level metrics, paired seed-cluster bootstrap summaries, and the protocol record. The diagnostic script writes event-margin quantiles by shift level, source class, and action. Earlier selector-development scripts and results remain available in their separate directories.
