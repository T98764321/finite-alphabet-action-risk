from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

OUT = Path("zero_path_factorial_layer_audit")
src = OUT / "source_layer_decomposition.csv"

df = pd.read_csv(src)

required = {
    "N", "seed", "scenario", "arm", "lambda",
    "decoder_stage", "source_symbol", "symbols",
    "errors", "lyapunov_events",
}
missing = required - set(df.columns)
if missing:
    raise RuntimeError(f"Missing columns: {sorted(missing)}")

# Combine selected and non-selected anchor rows using raw counts.
keys = [
    "N", "seed", "scenario", "arm", "lambda",
    "decoder_stage", "source_symbol",
]
counts = (
    df.groupby(keys, as_index=False)
      .agg(
          symbols=("symbols", "sum"),
          errors=("errors", "sum"),
          lyapunov_events=("lyapunov_events", "sum"),
      )
)

counts["distortion_rate"] = counts["errors"] / counts["symbols"]
counts["p_L_rate"] = (
    counts["lyapunov_events"] / counts["symbols"]
)

counts.to_csv(OUT / "source_layer_seed_counts.csv", index=False)

primary = counts[
    counts["scenario"] == "mild_progressive"
].copy()

# Pooled four-arm rates, weighted by the actual number of symbols.
pooled_keys = [
    "N", "arm", "lambda", "decoder_stage", "source_symbol"
]
pooled = (
    primary.groupby(pooled_keys, as_index=False)
    .agg(
        symbols=("symbols", "sum"),
        errors=("errors", "sum"),
        lyapunov_events=("lyapunov_events", "sum"),
    )
)
pooled["distortion_rate"] = pooled["errors"] / pooled["symbols"]
pooled["p_L_rate"] = pooled["lyapunov_events"] / pooled["symbols"]
pooled.to_csv(OUT / "source_layer_arm_rates.csv", index=False)

# Paired seed-level factorial contrasts.
index = ["N", "seed", "decoder_stage", "source_symbol"]
contrast_frames = []

for metric in ["p_L_rate", "distortion_rate"]:
    wide = primary.pivot_table(
        index=index,
        columns=["arm", "lambda"],
        values=metric,
        aggfunc="first",
    )

    required_cols = [
        ("random", 0.01),
        ("random", 0.3),
        ("zero_path", 0.01),
        ("zero_path", 0.3),
    ]
    missing_cols = [c for c in required_cols if c not in wide.columns]
    if missing_cols:
        raise RuntimeError(
            f"{metric}: missing factorial cells {missing_cols}"
        )

    r01 = wide[("random", 0.01)]
    r03 = wide[("random", 0.3)]
    z01 = wide[("zero_path", 0.01)]
    z03 = wide[("zero_path", 0.3)]

    contrasts = pd.DataFrame(index=wide.index)
    contrasts["codebook_effect_lambda_0.01"] = z01 - r01
    contrasts["codebook_effect_lambda_0.30"] = z03 - r03
    contrasts["lambda_effect_random"] = r03 - r01
    contrasts["lambda_effect_zero_path"] = z03 - z01
    contrasts["interaction"] = (z03 - z01) - (r03 - r01)
    contrasts = contrasts.reset_index()
    contrasts["metric"] = metric
    contrast_frames.append(contrasts)

paired = pd.concat(contrast_frames, ignore_index=True)
paired.to_csv(
    OUT / "source_layer_factorial_paired_seed_contrasts.csv",
    index=False,
)

# Summary statistics and paired 95% t confidence intervals.
summary_rows = []
contrast_names = [
    "codebook_effect_lambda_0.01",
    "codebook_effect_lambda_0.30",
    "lambda_effect_random",
    "lambda_effect_zero_path",
    "interaction",
]

for metric, g_metric in paired.groupby("metric"):
    for cell, g in g_metric.groupby(
        ["N", "decoder_stage", "source_symbol"]
    ):
        n_value, stage, source = cell
        for contrast in contrast_names:
            x = g[contrast].dropna().to_numpy(dtype=float)
            n = len(x)
            mean = float(np.mean(x))
            sd = float(np.std(x, ddof=1)) if n > 1 else float("nan")
            se = sd / np.sqrt(n) if n > 1 else float("nan")
            crit = float(t.ppf(0.975, n - 1)) if n > 1 else float("nan")
            half = crit * se if n > 1 else float("nan")

            summary_rows.append({
                "metric": metric,
                "N": n_value,
                "decoder_stage": stage,
                "source_symbol": source,
                "contrast": contrast,
                "seeds": n,
                "mean": mean,
                "std": sd,
                "ci95_low": mean - half,
                "ci95_high": mean + half,
                "min": float(np.min(x)),
                "max": float(np.max(x)),
            })

summary = pd.DataFrame(summary_rows)
summary.to_csv(
    OUT / "source_layer_factorial_contrast_summary.csv",
    index=False,
)

print("\n=== PAIRED FACTORIAL INTERACTION SUMMARY ===")
print(
    summary[summary.contrast == "interaction"]
    .to_string(index=False)
)

print("\n=== FOUR-ARM SOURCE/LAYER RATES ===")
print(pooled.to_string(index=False))

print("\nSaved outputs to", OUT)
