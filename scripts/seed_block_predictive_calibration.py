#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(
    description="Build seed-block predictive bounds from the upstream 07I seed-level CSV."
)
parser.add_argument("--input-07i", type=Path, required=True,
                    help="Path to noise_threshold_seed_results.csv")
parser.add_argument(
    "--outdir", type=Path,
    default=ROOT / "results/seed_block_predictive_calibration_reproduction",
    help="New output directory; existing directories are not overwritten."
)
args = parser.parse_args()
SOURCE = args.input_07i.expanduser().resolve()
OUT = args.outdir.expanduser()
if not OUT.is_absolute():
    OUT = ROOT / OUT
OUT = OUT.resolve()
OUT.mkdir(parents=True, exist_ok=False)

# ------------------------------------------------------------
# 1. Load and validate the actual 07I schema
# ------------------------------------------------------------

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

df = pd.read_csv(SOURCE)

required = [
    "seed", "protocol", "config", "control_noise_sigma_y",
    "q0", "q1", "q2",
    "E_L_given_EG_count", "E_G_count",
    "E_H_count", "E_S_count"
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise KeyError(
        f"07I 缺少字段 {missing}\n"
        f"实际字段：{list(df.columns)}"
    )

count_cols = [
    "E_L_given_EG_count", "E_G_count",
    "E_H_count", "E_S_count"
]
for c in count_cols:
    df[c] = pd.to_numeric(df[c], errors="raise")

df["seed"] = pd.to_numeric(df["seed"], errors="raise").astype(int)
df["control_noise_sigma_y"] = pd.to_numeric(
    df["control_noise_sigma_y"], errors="raise"
)

if (df[count_cols] < 0).any().any():
    raise ValueError("事件计数出现负数。")

if (df["E_L_given_EG_count"] > df["E_G_count"]).any():
    raise ValueError("E_L_given_EG_count > E_G_count。")

if (df["E_H_count"] > df["E_S_count"]).any():
    raise ValueError("E_H_count > E_S_count。")

# Verify event partition where the source definitions imply it.
bad_partition = (
    df["E_H_count"] + df["E_G_count"] != df["E_S_count"]
)
if bad_partition.any():
    raise ValueError(
        "发现 E_H_count + E_G_count != E_S_count，"
        f"共有 {int(bad_partition.sum())} 行。停止计算，先审计事件定义。"
    )

# Each seed × protocol × config × erasure × sigma should be unique.
cell_key = [
    "seed", "protocol", "config",
    "control_noise_sigma_y", "q0", "q1", "q2"
]
dup = df.duplicated(cell_key, keep=False)
if dup.any():
    raise ValueError(
        f"07I 原始实验键重复：{int(dup.sum())} 行参与重复。"
    )

# ------------------------------------------------------------
# 2. Aggregate erasure conditions inside each seed block
# ------------------------------------------------------------

block_key = [
    "seed", "protocol", "config", "control_noise_sigma_y"
]

blocks = (
    df.groupby(block_key, as_index=False)
      .agg(
          n_erasure_conditions=("q0", "size"),
          N_EL_EG=("E_L_given_EG_count", "sum"),
          N_EG=("E_G_count", "sum"),
          N_EH=("E_H_count", "sum"),
          N_ES=("E_S_count", "sum"),
      )
)

# Conservative handling of zero denominators:
# eta=1 if ES=0; qG=0 if EG=0.
blocks["eta_seed"] = np.where(
    blocks["N_ES"] > 0,
    blocks["N_EH"] / blocks["N_ES"],
    1.0
)
blocks["qG_seed"] = np.where(
    blocks["N_EG"] > 0,
    blocks["N_EL_EG"] / blocks["N_EG"],
    0.0
)

blocks["qL_seed"] = (
    (1.0 - blocks["eta_seed"]) * blocks["qG_seed"]
)
blocks["epsilon_critical_seed"] = 0.75 * blocks["qL_seed"]

# Expected design: 5 seeds × 125 erasure cells per block.
expected_seeds = {0, 1, 2, 3, 4}
observed_seeds = set(blocks["seed"].unique())

if observed_seeds != expected_seeds:
    raise ValueError(
        f"Seed 集合不符合预期：{sorted(observed_seeds)}"
    )

bad_n = blocks["n_erasure_conditions"] != 125
if bad_n.any():
    raise ValueError(
        "部分 seed/protocol/config/sigma block 不含 125 个 erasure "
        f"conditions：\n{blocks.loc[bad_n].head(20).to_string(index=False)}"
    )

blocks.to_csv(OUT / "seed_block_metrics.csv", index=False)

# ------------------------------------------------------------
# 3. Fixed-grid predictive lower bound
#
# For n=5 exchangeable seed blocks:
# min(X_1,...,X_5) is a one-sided lower prediction bound
# for X_6 with coverage at least 5/6.
#
# X_s here is the empirical seed-block qL statistic, not the
# latent population conditional probability.
# ------------------------------------------------------------

grid_key = ["protocol", "config", "control_noise_sigma_y"]

rows = []
for key, g in blocks.groupby(grid_key, sort=True):
    values = np.sort(g["qL_seed"].to_numpy(dtype=float))
    eps_values = np.sort(g["epsilon_critical_seed"].to_numpy(dtype=float))

    if len(values) != 5:
        raise ValueError(
            f"格点 {key} 的 seed 数量不是 5，而是 {len(values)}"
        )

    rows.append({
        "protocol": key[0],
        "config": key[1],
        "sigma_y": float(key[2]),
        "n_seeds": len(values),
        "qL_seed_min": float(values[0]),
        "qL_seed_second_min": float(values[1]),
        "qL_seed_median": float(values[2]),
        "qL_seed_max": float(values[-1]),
        "qL_predictive_lower_5of6": float(values[0]),
        "epsilon_critical_predictive_5of6": float(0.75 * values[0]),
        "epsilon_critical_seed_min": float(eps_values[0]),
        "epsilon_critical_seed_median": float(eps_values[2]),
        "epsilon_critical_seed_max": float(eps_values[-1]),
        "coverage_lower_bound": 5.0 / 6.0,
        "interpretation": "future seed-block empirical statistic",
    })

grid = pd.DataFrame(rows).sort_values(
    ["protocol", "config", "sigma_y"]
)
grid.to_csv(OUT / "grid_predictive_bounds.csv", index=False)

# ------------------------------------------------------------
# 4. Simultaneous prediction across the entire grid
#
# W_s = min_z qL_s(z).
# The five W_s are exchangeable if the complete seed vectors
# are exchangeable. Their minimum gives a simultaneous
# future-seed prediction bound for every grid point.
# ------------------------------------------------------------

seed_global = (
    blocks.groupby("seed", as_index=False)
    .agg(
        W_seed_global=("qL_seed", "min"),
        n_grid_cells=("qL_seed", "size")
    )
)

if seed_global["n_grid_cells"].nunique() != 1:
    raise ValueError("不同 seed 的格点数量不一致，不能进行全网格比较。")

W_sorted = np.sort(seed_global["W_seed_global"].to_numpy(float))
if len(W_sorted) != 5:
    raise ValueError("全局预测界要求恰好五个 seed。")

global_bound = float(W_sorted[0])
global_epsilon = 0.75 * global_bound

seed_global.to_csv(OUT / "global_seed_minima.csv", index=False)

# ------------------------------------------------------------
# 5. Diagnostics: how much of the phase region survives?
# ------------------------------------------------------------

# These are empirical/predictive thresholds, not population-risk CIs.
for eps in [0.01, 0.025, 0.05, 0.10, 0.15]:
    grid[f"predictive_nonvacuous_eps_{eps:g}"] = (
        eps < grid["epsilon_critical_predictive_5of6"]
    )

grid.to_csv(OUT / "grid_predictive_bounds.csv", index=False)

survival_rows = []
for eps in [0.01, 0.025, 0.05, 0.10, 0.15]:
    col = f"predictive_nonvacuous_eps_{eps:g}"
    survival_rows.append({
        "epsilon_target": eps,
        "number_of_grid_cells": int(len(grid)),
        "predictive_nonvacuous_cells": int(grid[col].sum()),
        "predictive_nonvacuous_fraction": float(grid[col].mean()),
        "global_simultaneous_nonvacuous": bool(eps < global_epsilon),
    })

survival = pd.DataFrame(survival_rows)
survival.to_csv(OUT / "phase_region_survival.csv", index=False)

# ------------------------------------------------------------
# 6. Audit
# ------------------------------------------------------------

audit = {
    "source": SOURCE.name,
    "raw_rows": int(len(df)),
    "seed_blocks": int(len(blocks)),
    "seeds": sorted(int(x) for x in observed_seeds),
    "protocols": sorted(str(x) for x in blocks["protocol"].unique()),
    "configs": sorted(str(x) for x in blocks["config"].unique()),
    "sigma_grid": sorted(
        float(x) for x in blocks["control_noise_sigma_y"].unique()
    ),
    "erasure_conditions_per_block_min": int(
        blocks["n_erasure_conditions"].min()
    ),
    "erasure_conditions_per_block_max": int(
        blocks["n_erasure_conditions"].max()
    ),
    "zero_ES_blocks": int((blocks["N_ES"] == 0).sum()),
    "zero_EG_blocks": int((blocks["N_EG"] == 0).sum()),
    "qL_seed_min": float(blocks["qL_seed"].min()),
    "qL_seed_max": float(blocks["qL_seed"].max()),
    "grid_cells": int(len(grid)),
    "per_grid_predictive_coverage_lower_bound": 5.0 / 6.0,
    "global_simultaneous_predictive_lower_bound": global_bound,
    "global_simultaneous_epsilon_boundary": global_epsilon,
    "global_simultaneous_coverage_lower_bound": 5.0 / 6.0,
    "theorem_scope": (
        "Predictive lower bound for the future seed's block-level empirical "
        "qL statistic, conditional on exchangeability of complete seed blocks."
    ),
    "scope": (
        "Predictive lower bound for the future seed's block-level empirical qL "
        "statistic, conditional on exchangeability of complete seed blocks; "
        "it does not bound latent population conditional qL."
    ),
    "estimand": (
        "Within each seed, sum event counts across the 125 erasure conditions, "
        "then compute eta=EH/ES, qG=EL_EG/EG, and qL=(1-eta)*qG."
    ),
}

(OUT / "audit.json").write_text(
    json.dumps(audit, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

# ------------------------------------------------------------
# 7. Console report
# ------------------------------------------------------------

print("\nSEED-BLOCK PREDICTIVE CALIBRATION")
print("=" * 66)
print(f"Raw 07I rows:                    {len(df):,}")
print(f"Seed blocks:                    {len(blocks):,}")
print(f"Protocol/config/noise grid:     {len(grid):,}")
print(f"Seeds:                          {sorted(observed_seeds)}")
print(f"Erasure conditions per block:   {blocks['n_erasure_conditions'].min()}–{blocks['n_erasure_conditions'].max()}")
print()
print("PER-GRID PREDICTION:")
print("  coverage lower bound:         5/6 = 0.833333")
print("  grid bounds CSV:              grid_predictive_bounds.csv")
print()
print("GLOBAL SIMULTANEOUS PREDICTION:")
print(f"  W_s values:                   {W_sorted.tolist()}")
print(f"  global qL predictive bound:   {global_bound:.10f}")
print(f"  global epsilon boundary:      {global_epsilon:.10f}")
print(f"  coverage lower bound:         5/6 = 0.833333")
print()
print("PHASE REGION SURVIVAL:")
print(survival.to_string(index=False))
print()
print("OUTPUT:", OUT)
print()
print("IMPORTANT:")
print("The bound applies to future seed-block empirical statistics under the stated exchangeability condition.")
