#!/usr/bin/env python3
"""Reconstruct the 100-seed calibration reported in Table V."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/table_v_100_seed_calibration/table_v_seed_level.csv"
OUT = DATA.parent / "table_v_batch_summary.csv"

EXPECTED = {
    "0-19": (20, 64313, 46274),
    "20-39": (20, 64422, 46099),
    "40-59": (20, 64197, 45959),
    "60-99": (40, 128876, 91202),
}

df = pd.read_csv(DATA)
required = {"seed", "batch", "N_error", "N_L_inter_error"}
missing = required.difference(df.columns)
if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

if len(df) != 100 or df["seed"].nunique() != 100:
    raise AssertionError("Table V input must contain exactly 100 unique seeds.")
if sorted(df["seed"].astype(int).tolist()) != list(range(100)):
    raise AssertionError("Expected seed IDs 0 through 99.")
if df.groupby("seed").size().ne(1).any():
    raise AssertionError("Each seed must occur exactly once.")

df["seed_ratio"] = df["N_L_inter_error"] / df["N_error"]
summary = (
    df.groupby("batch", sort=False)
    .agg(
        clusters=("seed", "nunique"),
        action_errors=("N_error", "sum"),
        joint_errors=("N_L_inter_error", "sum"),
        seed_ratio_sd=("seed_ratio", "std"),
    )
)
summary["ratio"] = summary["joint_errors"] / summary["action_errors"]

for batch, (n, action, joint) in EXPECTED.items():
    if batch not in summary.index:
        raise AssertionError(f"Missing batch {batch}")
    row = summary.loc[batch]
    observed = (int(row["clusters"]), int(row["action_errors"]), int(row["joint_errors"]))
    if observed != (n, action, joint):
        raise AssertionError(f"{batch}: expected {(n, action, joint)}, got {observed}")

if set(summary.index) != set(EXPECTED):
    raise AssertionError(f"Unexpected batches: {list(summary.index)}")

summary.to_csv(OUT, float_format="%.10f")
print(summary.to_string(float_format=lambda x: f"{x:.8f}"))
print(f"\nPooled action errors: {int(df['N_error'].sum())}")
print(f"Pooled joint errors: {int(df['N_L_inter_error'].sum())}")
print(f"Pooled ratio: {df['N_L_inter_error'].sum()/df['N_error'].sum():.7f}")
print(f"Saved: {OUT.relative_to(ROOT)}")
