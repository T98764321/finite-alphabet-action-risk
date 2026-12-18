from pathlib import Path

src = Path("audit_zero_path_factorial.py")
dst = Path("audit_zero_path_factorial_layers.py")

s = src.read_text()

replacements = [
    (
        'OUT = Path("zero_path_factorial_audit")',
        'OUT = Path("zero_path_factorial_layer_audit")'
    ),
    (
        'key = (n, scenario, arm, selected_anchor, stage, s)',
        'key = (n, seed, scenario, arm, lam, stage, s)'
    ),
    (
        'n, scenario, arm, selected, stage, source = key',
        'n, seed, scenario, arm, lam, stage, source = key'
    ),
    (
        '            "N": n,\n            "scenario": scenario,\n            "arm": arm,\n            "selected_anchor": selected,',
        '            "N": n,\n            "seed": seed,\n            "scenario": scenario,\n            "arm": arm,\n            "lambda": lam,'
    ),
]

for old, new in replacements:
    count = s.count(old)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one occurrence, found {count}:\n{old}"
        )
    s = s.replace(old, new)

# Replace the old decomposition print section with seed-paired
# factorial contrasts at each source-symbol / decoder-stage cell.
old_print = '''    print("\\n=== SOURCE/LAYER DECOMPOSITION: MILD PROGRESSIVE ===")
    print(
        decomp[
            (decomp.scenario == "mild_progressive")
            & (decomp.arm == "zero_path")
        ].to_string(index=False)
    )

    print("\\nOutput:", OUT)
'''

new_print = '''    # Paired seed-level factorial contrasts for every source/layer cell.
    primary_decomp = decomp[
        decomp.scenario == "mild_progressive"
    ].copy()

    index_cols = [
        "N", "seed", "scenario", "decoder_stage", "source_symbol"
    ]

    wide = primary_decomp.pivot_table(
        index=index_cols,
        columns=["arm", "lambda"],
        values=["p_L_rate", "distortion_rate"],
        aggfunc="first"
    )

    required = [
        ("p_L_rate", "random", 0.01),
        ("p_L_rate", "random", 0.3),
        ("p_L_rate", "zero_path", 0.01),
        ("p_L_rate", "zero_path", 0.3),
        ("distortion_rate", "random", 0.01),
        ("distortion_rate", "random", 0.3),
        ("distortion_rate", "zero_path", 0.01),
        ("distortion_rate", "zero_path", 0.3),
    ]

    missing = [c for c in required if c not in wide.columns]
    if missing:
        raise RuntimeError(
            "Missing factorial cells in source/layer table: "
            + repr(missing)
        )

    for metric in ("p_L_rate", "distortion_rate"):
        r01 = wide[(metric, "random", 0.01)]
        r03 = wide[(metric, "random", 0.3)]
        z01 = wide[(metric, "zero_path", 0.01)]
        z03 = wide[(metric, "zero_path", 0.3)]

        wide[(metric, "codebook_effect_lambda_0.01")] = z01 - r01
        wide[(metric, "codebook_effect_lambda_0.30")] = z03 - r03
        wide[(metric, "lambda_effect_random")] = r03 - r01
        wide[(metric, "lambda_effect_zero_path")] = z03 - z01
        wide[(metric, "interaction")] = (z03 - z01) - (r03 - r01)

    paired = wide.reset_index()
    paired.to_csv(
        OUT / "layer_factorial_paired_seed_contrasts.csv",
        index=False
    )

    # Summarize interaction effects over the 20 paired seeds.
    contrast_rows = []
    for metric in ("p_L_rate", "distortion_rate"):
        col = (metric, "interaction")
        tmp = wide[col].rename("interaction").reset_index()

        summary = (
            tmp.groupby(["N", "decoder_stage", "source_symbol"])
            .interaction.agg(["count", "mean", "std", "min", "max"])
            .reset_index()
        )
        summary["metric"] = metric
        contrast_rows.append(summary)

    contrast_summary = pd.concat(
        contrast_rows, ignore_index=True
    )
    contrast_summary.to_csv(
        OUT / "layer_factorial_interaction_summary.csv",
        index=False
    )

    # Also provide arm-level source/layer rates pooled over seeds.
    pooled_rows = []
    for keys, g in primary_decomp.groupby(
        ["N", "arm", "lambda", "decoder_stage", "source_symbol"]
    ):
        n, arm, lam, stage, source = keys
        count = int(g.symbols.sum())
        pooled_rows.append({
            "N": n,
            "arm": arm,
            "lambda": lam,
            "decoder_stage": stage,
            "source_symbol": source,
            "symbols": count,
            "distortion_rate": (
                (g.distortion_rate * g.symbols).sum() / count
            ),
            "p_L_rate": (
                (g.p_L_rate * g.symbols).sum() / count
            ),
        })

    pooled = pd.DataFrame(pooled_rows)
    pooled.to_csv(
        OUT / "layer_factorial_arm_rates.csv",
        index=False
    )

    print("\\n=== LAYER-LEVEL PAIRED INTERACTION SUMMARY ===")
    print(contrast_summary.to_string(index=False))

    print("\\n=== LAYER-LEVEL POOLED FOUR-ARM RATES ===")
    print(pooled.to_string(index=False))

    print("\\nOutput:", OUT)
'''

if s.count(old_print) != 1:
    raise RuntimeError(
        "Could not uniquely locate the old decomposition print section."
    )

s = s.replace(old_print, new_print)
dst.write_text(s)

print("Created:", dst)
print("The original factorial audit script is unchanged.")
