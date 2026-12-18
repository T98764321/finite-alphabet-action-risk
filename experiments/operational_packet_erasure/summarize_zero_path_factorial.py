from pathlib import Path
import pandas as pd

OUT = Path("zero_path_factorial_audit")

b = pd.read_csv(OUT / "block_level.csv")

# 1. Four separate experimental arms.
primary = b[b.scenario == "mild_progressive"].copy()

arm_summary = (
    primary.groupby(["N", "arm", "lambda"])
    .agg(
        blocks=("p_L", "size"),
        mean_D_rec=("D_rec", "mean"),
        mean_p_L=("p_L", "mean"),
    )
    .reset_index()
)
arm_summary.to_csv(OUT / "factorial_arm_summary.csv", index=False)

print("\n=== FOUR-ARM SUMMARY ===")
print(arm_summary.to_string(index=False))

# 2. Anchor selection frequency, by codebook and lambda.
z = primary[primary.arm == "zero_path"]

selection = (
    z.groupby(["N", "lambda", "seed"])
    .selected_anchor.mean()
    .reset_index(name="selection_rate")
)

selection_summary = (
    selection.groupby(["N", "lambda"])
    .selection_rate.agg(["mean", "std", "min", "max"])
    .reset_index()
)
selection_summary.to_csv(
    OUT / "factorial_anchor_selection.csv", index=False
)

print("\n=== ANCHOR SELECTION BY LAMBDA ===")
print(selection_summary.to_string(index=False))

# 3. Selected vs not selected, preserving lambda.
conditional = (
    z.groupby(["N", "lambda", "selected_anchor"])
    .agg(
        blocks=("p_L", "size"),
        mean_D_rec=("D_rec", "mean"),
        mean_p_L=("p_L", "mean"),
    )
    .reset_index()
)
conditional.to_csv(
    OUT / "factorial_selected_vs_not.csv", index=False
)

print("\n=== SELECTED VS NOT SELECTED ===")
print(conditional.to_string(index=False))

# 4. Paired seed-level comparisons for the factorial contrasts.
seed = (
    primary.groupby(["N", "seed", "arm", "lambda"])
    .agg(
        D_rec=("D_rec", "mean"),
        p_L=("p_L", "mean")
    )
    .reset_index()
)

wide = seed.pivot(
    index=["N", "seed"],
    columns=["arm", "lambda"],
    values=["D_rec", "p_L"]
)
wide.columns = [
    f"{metric}_{arm}_lambda_{lam:g}"
    for metric, arm, lam in wide.columns
]
wide = wide.reset_index()

# Factorial contrasts:
# codebook effect at each lambda;
# lambda effect within each codebook;
# difference-in-differences interaction.
for metric in ("p_L", "D_rec"):
    r01 = f"{metric}_random_lambda_0.01"
    r03 = f"{metric}_random_lambda_0.3"
    z01 = f"{metric}_zero_path_lambda_0.01"
    z03 = f"{metric}_zero_path_lambda_0.3"

    wide[f"{metric}_codebook_effect_lam001"] = wide[z01] - wide[r01]
    wide[f"{metric}_codebook_effect_lam03"] = wide[z03] - wide[r03]

    wide[f"{metric}_lambda_effect_random"] = wide[r03] - wide[r01]
    wide[f"{metric}_lambda_effect_zero_path"] = wide[z03] - wide[z01]

    wide[f"{metric}_interaction"] = (
        (wide[z03] - wide[z01]) - (wide[r03] - wide[r01])
    )

wide.to_csv(OUT / "factorial_paired_seed_contrasts.csv", index=False)

contrast_cols = [
    c for c in wide.columns
    if c not in ("N", "seed")
]

print("\n=== PAIRED SEED FACTORIAL CONTRASTS ===")
print(
    wide.groupby("N")[contrast_cols]
    .agg(["mean", "std", "min", "max"])
    .to_string()
)

# 5. Source-symbol and decoder-layer decomposition, preserving lambda.
d = pd.read_csv(OUT / "source_layer_decomposition.csv")

# The old file had already pooled lambda, so reconstruct the decomposition
# directly from block-level rows only for overall metrics is not sufficient.
# Report this explicitly rather than pretending the old decomposition is
# lambda-specific.
print("\nNOTE:")
print(
    "The previous source_layer_decomposition.csv pooled lambda values. "
    "It cannot be separated retrospectively from block_level.csv because "
    "the latter does not store per-symbol source/layer counts. "
    "The four-arm contrasts above remain valid."
)

print("\nSaved corrected factorial summaries in", OUT)
