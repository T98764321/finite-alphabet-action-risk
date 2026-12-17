#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(
    description="Finalize phase figures from 07H/07I inputs and seed-block calibration outputs."
)
parser.add_argument("--input-07h", type=Path, required=True,
                    help="Path to joint_capacity_control_seed_results.csv")
parser.add_argument("--input-07i", type=Path, required=True,
                    help="Path to noise_threshold_seed_results.csv")
parser.add_argument("--calibration-dir", type=Path, required=True,
                    help="Directory containing grid_predictive_bounds.csv, seed_block_metrics.csv, and global_seed_minima.csv")
parser.add_argument(
    "--outdir", type=Path,
    default=ROOT / "results/seed_block_phase_figures_reproduction",
    help="New output directory; existing directories are not overwritten."
)
args = parser.parse_args()
def resolve_path(path):
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()

H_FILE = resolve_path(args.input_07h)
I_FILE = resolve_path(args.input_07i)
CAL_DIR = resolve_path(args.calibration_dir)
GRID_FILE = CAL_DIR / "grid_predictive_bounds.csv"
BLOCK_FILE = CAL_DIR / "seed_block_metrics.csv"
GLOBAL_FILE = CAL_DIR / "global_seed_minima.csv"
OUT = resolve_path(args.outdir)
OUT.mkdir(parents=True, exist_ok=False)

# ------------------------------------------------------------
# 1. Load inputs
# ------------------------------------------------------------

for f in [H_FILE, I_FILE, GRID_FILE, BLOCK_FILE, GLOBAL_FILE]:
    if not f.exists():
        raise FileNotFoundError(f"Required file not found: {f}")

h = pd.read_csv(H_FILE)
i = pd.read_csv(I_FILE)
grid = pd.read_csv(GRID_FILE)
blocks = pd.read_csv(BLOCK_FILE)
global_seed = pd.read_csv(GLOBAL_FILE)

event_cols = [
    "E_L_given_EG_count",
    "E_G_count",
    "E_H_count",
    "E_S_count",
]

required_h = [
    "seed", "protocol", "config", "control_noise_sigma_y",
    "q0", "q1", "q2", *event_cols
]
required_i = required_h.copy()

for name, frame, required in [
    ("07H", h, required_h),
    ("07I", i, required_i),
]:
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise KeyError(f"{name} missing columns: {missing}")

# ------------------------------------------------------------
# 2. Audit the seed-block prediction grid
# ------------------------------------------------------------

expected_seeds = {0, 1, 2, 3, 4}
observed_seeds = set(blocks["seed"].astype(int).unique())

if observed_seeds != expected_seeds:
    raise ValueError(
        f"Seed mismatch in block metrics: {sorted(observed_seeds)}"
    )

if len(grid) != 147:
    raise ValueError(f"Expected 147 grid cells, found {len(grid)}")

if blocks["n_erasure_conditions"].nunique() != 1:
    raise ValueError("Inconsistent erasure-condition counts across blocks")

if int(blocks["n_erasure_conditions"].iloc[0]) != 125:
    raise ValueError("Expected 125 erasure conditions per seed block")

if blocks.duplicated(
    ["seed", "protocol", "config", "control_noise_sigma_y"]
).any():
    raise ValueError("Duplicate seed-block keys detected")

if grid.duplicated(["protocol", "config", "sigma_y"]).any():
    raise ValueError("Duplicate predictive grid keys detected")

# Confirm all grid cells have exactly five seeds.
seed_counts = (
    blocks.groupby(["protocol", "config", "control_noise_sigma_y"])
    ["seed"].nunique()
)
if not (seed_counts == 5).all():
    raise ValueError("At least one grid cell does not contain five seeds")

# ------------------------------------------------------------
# 3. 07H / 07I matched-row audit
# ------------------------------------------------------------

match_keys = [
    "seed", "protocol", "config",
    "control_noise_sigma_y", "q0", "q1", "q2"
]

for frame in [h, i]:
    frame["seed"] = pd.to_numeric(frame["seed"], errors="raise").astype(int)
    frame["control_noise_sigma_y"] = pd.to_numeric(
        frame["control_noise_sigma_y"], errors="raise"
    )
    for c in event_cols:
        frame[c] = pd.to_numeric(frame[c], errors="raise")

if h.duplicated(match_keys).any():
    raise ValueError("07H contains duplicate matched-row keys")

if i.duplicated(match_keys).any():
    raise ValueError("07I contains duplicate matched-row keys")

# Restrict the comparison to the two baseline noise levels.
baseline_levels = [0.0, 0.005]
i_base = i[
    np.isclose(
        i["control_noise_sigma_y"].to_numpy(dtype=float)[:, None],
        np.array(baseline_levels)[None, :],
        atol=1e-12,
        rtol=0
    ).any(axis=1)
].copy()

h_base = h[
    np.isclose(
        h["control_noise_sigma_y"].to_numpy(dtype=float)[:, None],
        np.array(baseline_levels)[None, :],
        atol=1e-12,
        rtol=0
    ).any(axis=1)
].copy()

merged = h_base[match_keys + event_cols].merge(
    i_base[match_keys + event_cols],
    on=match_keys,
    how="inner",
    suffixes=("_07H", "_07I"),
    validate="one_to_one",
    indicator=True
)

if len(merged):
    for c in event_cols:
        merged[f"{c}_equal"] = (
            merged[f"{c}_07H"] == merged[f"{c}_07I"]
        )

    merged["all_event_counts_equal"] = merged[
        [f"{c}_equal" for c in event_cols]
    ].all(axis=1)
else:
    merged["all_event_counts_equal"] = pd.Series(dtype=bool)

merged.to_csv(OUT / "07H_07I_matched_event_audit.csv", index=False)

matched_sigma = sorted(
    float(x) for x in merged["control_noise_sigma_y"].unique()
) if len(merged) else []

unmatched_i_sigma = sorted(
    float(x) for x in i_base["control_noise_sigma_y"].unique()
    if not any(np.isclose(x, y, atol=1e-12, rtol=0) for y in matched_sigma)
)

# ------------------------------------------------------------
# 4. Plot A: protocol-specific predictive phase boundaries
# ------------------------------------------------------------

protocols = ["P0", "P1", "P2"]
available_protocols = set(grid["protocol"].astype(str).unique())

if not set(protocols).issubset(available_protocols):
    raise ValueError(
        f"Expected protocols P0/P1/P2; found {sorted(available_protocols)}"
    )

configs = sorted(grid["config"].astype(str).unique())

fig, axes = plt.subplots(
    1, 3, figsize=(17, 5.7), sharex=True, sharey=True
)

for ax, protocol in zip(axes, protocols):
    sub = grid[grid["protocol"].astype(str) == protocol]

    for config in configs:
        curve = (
            sub[sub["config"].astype(str) == config]
            .sort_values("sigma_y")
        )

        if curve.empty:
            continue

        ax.plot(
            curve["sigma_y"],
            curve["epsilon_critical_predictive_5of6"],
            marker="o",
            markersize=4,
            linewidth=1.7,
            label=config
        )

    # Keep axes and data only: no panel title or explanatory annotation.
    ax.set_xlabel(r"Control-noise level $\sigma_y$")
    ax.grid(True, alpha=0.25)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

axes[0].set_ylabel(
    r"Predictive boundary $\frac{3}{4}q_{L,\mathrm{pred}}$"
)

# Keep the capacity-configuration legend in the middle (P1) panel.
handles, labels = axes[1].get_legend_handles_labels()
if handles:
    axes[1].legend(
        handles, labels,
        loc="best",
        fontsize=8,
        frameon=True,
        framealpha=0.92
    )

# Tight y-range: retain a small headroom above the largest observed curve.
_ymax = float(grid["epsilon_critical_predictive_5of6"].max())
axes[0].set_ylim(0.0, _ymax * 1.04)
fig.tight_layout(pad=0.6)

fig.savefig(
    OUT / "protocol_specific_predictive_phase_boundaries.png",
    dpi=260, bbox_inches="tight"
)
fig.savefig(
    OUT / "protocol_specific_predictive_phase_boundaries.pdf",
    bbox_inches="tight"
)
plt.close(fig)

# ------------------------------------------------------------
# 5. Plot B: global simultaneous predictive boundary
# ------------------------------------------------------------

if len(global_seed) != 5:
    raise ValueError("Expected exactly five global seed minima")

if global_seed["W_seed_global"].isna().any():
    raise ValueError("Global seed minima contain NaN")

W = np.sort(global_seed["W_seed_global"].to_numpy(dtype=float))
global_qL = float(W[0])
global_epsilon = 0.75 * global_qL

fig, ax = plt.subplots(figsize=(9.5, 5.8))

# Show individual seed minima as a diagnostic distribution.
seed_ids = global_seed["seed"].to_numpy()
seed_vals = global_seed["W_seed_global"].to_numpy(dtype=float)

ax.scatter(
    seed_vals,
    np.arange(1, len(seed_vals) + 1),
    s=75,
    label="Seed minima",
    zorder=4
)

ax.axvline(
    global_qL,
    linestyle="--",
    linewidth=2,
    label="Global minimum"
)

ax.set_yticks(np.arange(1, len(seed_vals) + 1))
ax.set_yticklabels([f"Seed {int(s)}" for s in seed_ids])
ax.set_xlabel(r"Global seed-block minimum of $\widehat q_L$")
ax.set_ylabel("Seed")
# No title and no in-panel statistical annotation: those explanations belong in LaTeX.
ax.grid(True, axis="x", alpha=0.25)

# Keep the legend inside the axes, in the empty lower-right band.
# The extra lower y-range creates room without covering points or the
# vertical reference line. The observed seed rows remain at y = 1,...,5.
ax.set_ylim(-1.0, len(seed_vals) + 0.5)
ax.legend(
    loc="lower right",
    bbox_to_anchor=(0.98, 0.025),
    bbox_transform=ax.transAxes,
    borderaxespad=0.0,
    frameon=True,
    framealpha=0.95
)
fig.savefig(
    OUT / "global_simultaneous_predictive_bound.png",
    dpi=260, bbox_inches="tight"
)
fig.savefig(
    OUT / "global_simultaneous_predictive_bound.pdf",
    bbox_inches="tight"
)
plt.close(fig)

# ------------------------------------------------------------
# 6. Export explicit numerical summary and audit
# ------------------------------------------------------------

survival_rows = []
for eps in [0.01, 0.025, 0.05, 0.10, 0.15]:
    passed = (
        eps < grid["epsilon_critical_predictive_5of6"]
    )
    survival_rows.append({
        "epsilon_target": eps,
        "passing_grid_cells": int(passed.sum()),
        "total_grid_cells": int(len(grid)),
        "passing_fraction": float(passed.mean()),
        "global_simultaneous_pass": bool(eps < global_epsilon),
    })

survival = pd.DataFrame(survival_rows)
survival.to_csv(OUT / "predictive_phase_survival.csv", index=False)

audit = {
    "07H_rows": int(len(h)),
    "07I_rows": int(len(i)),
    "07I_baseline_rows": int(len(i_base)),
    "07H_baseline_rows": int(len(h_base)),
    "matched_rows": int(len(merged)),
    "matched_noise_levels": matched_sigma,
    "07I_baseline_noise_levels_without_07H_match": unmatched_i_sigma,
    "all_matched_event_counts_equal": (
        bool(merged["all_event_counts_equal"].all())
        if len(merged) else None
    ),
    "matched_event_count_mismatches": (
        int((~merged["all_event_counts_equal"]).sum())
        if len(merged) else None
    ),
    "matched_key_definition": match_keys,
    "matched_event_fields": event_cols,
    "seed_blocks": int(len(blocks)),
    "seed_ids": sorted(int(x) for x in blocks["seed"].unique()),
    "grid_cells": int(len(grid)),
    "protocols": sorted(str(x) for x in grid["protocol"].unique()),
    "configs": sorted(str(x) for x in grid["config"].unique()),
    "erasure_conditions_per_block": 125,
    "global_seed_minima_sorted": [float(x) for x in W],
    "global_qL_predictive_lower_bound": global_qL,
    "global_epsilon_boundary": global_epsilon,
    "predictive_coverage_lower_bound": 5.0 / 6.0,
    "survival": survival.to_dict(orient="records"),
    "interpretation": (
        "The 5/6 statement is a predictive coverage guarantee for the "
        "future complete seed-block empirical statistic, conditional on "
        "exchangeability of complete seed vectors. It is not a confidence "
        "bound for latent population conditional risk."
    ),
}

(OUT / "final_audit.json").write_text(
    json.dumps(audit, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

# ------------------------------------------------------------
# 7. Console report
# ------------------------------------------------------------

print("\nFINAL SEED-BLOCK PHASE FIGURE REPORT")
print("=" * 72)
print(f"07H rows: {len(h):,}")
print(f"07I rows: {len(i):,}")
print(f"Matched baseline rows: {len(merged):,}")
print(f"Matched noise levels: {matched_sigma}")
print(f"07I baseline levels without 07H match: {unmatched_i_sigma}")

if len(merged):
    equal_n = int(merged["all_event_counts_equal"].sum())
    print(f"Matched rows with all event counts equal: {equal_n:,}/{len(merged):,}")
else:
    print("No matched baseline rows; matching audit is INCONCLUSIVE.")

print()
print(f"Grid cells: {len(grid)}")
print(f"Global qL predictive lower bound: {global_qL:.10f}")
print(f"Global epsilon boundary: {global_epsilon:.10f}")
print("Predictive coverage lower bound: 5/6 = 0.833333")
print()
print("PHASE REGION SURVIVAL")
print(survival.to_string(index=False))
print()
print("OUTPUT DIRECTORY:", OUT)
print("FIGURE A: protocol_specific_predictive_phase_boundaries.png")
print("FIGURE B: global_simultaneous_predictive_bound.png")
print("AUDIT: final_audit.json")
