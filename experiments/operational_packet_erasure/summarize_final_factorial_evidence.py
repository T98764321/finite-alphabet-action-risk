from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

BLOCK_DIR = Path("zero_path_factorial_audit")
LAYER_DIR = Path("zero_path_factorial_layer_audit")

blocks = pd.read_csv(BLOCK_DIR / "block_level.csv")
blocks = blocks[blocks.scenario == "mild_progressive"].copy()

# First average within each independent seed. Blocks are not treated
# as independent replicates for confidence intervals.
seed_means = (
    blocks.groupby(["N", "seed", "arm", "lambda"], as_index=False)
    .agg(
        D_rec=("D_rec", "mean"),
        p_L=("p_L", "mean"),
    )
)

def summarize(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = x.mean()
    sd = x.std(ddof=1)
    half = t.ppf(0.975, n-1) * sd / np.sqrt(n)
    return {
        "seeds": n,
        "mean": mean,
        "std": sd,
        "ci95_low": mean-half,
        "ci95_high": mean+half,
        "min": x.min(),
        "max": x.max(),
    }

# Absolute operating points.
absolute_rows = []
for (N, arm, lam), g in seed_means.groupby(
    ["N", "arm", "lambda"]
):
    for metric in ["D_rec", "p_L"]:
        row = {
            "N": N, "arm": arm, "lambda": lam,
            "metric": metric,
        }
        row.update(summarize(g[metric]))
        absolute_rows.append(row)

absolute = pd.DataFrame(absolute_rows)
absolute.to_csv(
    BLOCK_DIR / "final_absolute_operating_points.csv",
    index=False,
)

# Paired factorial contrasts.
wide = seed_means.pivot(
    index=["N", "seed"],
    columns=["arm", "lambda"],
    values=["D_rec", "p_L"],
)

contrast_rows = []
for N in sorted(seed_means.N.unique()):
    for metric in ["D_rec", "p_L"]:
        r01 = wide.loc[N, (metric, "random", 0.01)]
        r03 = wide.loc[N, (metric, "random", 0.3)]
        z01 = wide.loc[N, (metric, "zero_path", 0.01)]
        z03 = wide.loc[N, (metric, "zero_path", 0.3)]

        contrasts = {
            "codebook_effect_lambda_001": z01-r01,
            "codebook_effect_lambda_030": z03-r03,
            "lambda_effect_random": r03-r01,
            "lambda_effect_zero_path": z03-z01,
            "interaction": (z03-z01)-(r03-r01),
        }

        for name, values in contrasts.items():
            row = {"N": N, "metric": metric, "contrast": name}
            row.update(summarize(values))
            contrast_rows.append(row)

contrasts = pd.DataFrame(contrast_rows)
contrasts.to_csv(
    BLOCK_DIR / "final_paired_factorial_contrasts.csv",
    index=False,
)

# Source-symbol contributions, weighted by the total number of
# source symbols in each seed/arm/lambda, then paired by seed.
src = pd.read_csv(LAYER_DIR / "source_layer_seed_counts.csv")
src = src[src.scenario == "mild_progressive"].copy()

den = (
    src.groupby(["N", "seed", "arm", "lambda"])
    .symbols.sum().rename("total_symbols").reset_index()
)
src = src.merge(den, on=["N", "seed", "arm", "lambda"])

src["p_contrib"] = src.lyapunov_events / src.total_symbols
src["d_contrib"] = src.errors / src.total_symbols

source_totals = (
    src.groupby(
        ["N", "seed", "arm", "lambda", "source_symbol"],
        as_index=False,
    )[["p_contrib", "d_contrib"]].sum()
)

source_wide = source_totals.pivot(
    index=["N", "seed", "source_symbol"],
    columns=["arm", "lambda"],
    values=["p_contrib", "d_contrib"],
)

source_rows = []
for N in sorted(source_totals.N.unique()):
    for metric in ["p_contrib", "d_contrib"]:
        for s in range(4):
            x = source_wide.loc[(N, slice(None), s), :]
            r01 = x[(metric, "random", 0.01)].to_numpy()
            r03 = x[(metric, "random", 0.3)].to_numpy()
            z01 = x[(metric, "zero_path", 0.01)].to_numpy()
            z03 = x[(metric, "zero_path", 0.3)].to_numpy()
            interaction = (z03-z01)-(r03-r01)

            row = {
                "N": N,
                "metric": metric,
                "source_symbol": s,
                "contrast": "interaction_contribution",
            }
            row.update(summarize(interaction))
            source_rows.append(row)

source_summary = pd.DataFrame(source_rows)
source_summary.to_csv(
    LAYER_DIR / "final_source_symbol_interaction.csv",
    index=False,
)

print("\n=== ABSOLUTE OPERATING POINTS ===")
print(absolute.to_string(index=False))

print("\n=== PAIRED FACTORIAL CONTRASTS ===")
print(contrasts.to_string(index=False))

print("\n=== SOURCE-SYMBOL WEIGHTED INTERACTIONS ===")
print(source_summary.to_string(index=False))

print("\nSaved summaries to:")
print(BLOCK_DIR)
print(LAYER_DIR)
