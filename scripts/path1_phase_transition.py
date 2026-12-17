#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(
    description="Build phase-transition summaries from the upstream 07H/07I seed-level CSV files."
)
parser.add_argument("--input-07h", type=Path, required=True,
                    help="Path to joint_capacity_control_seed_results.csv")
parser.add_argument("--input-07i", type=Path, required=True,
                    help="Path to noise_threshold_seed_results.csv")
parser.add_argument(
    "--outdir", type=Path,
    default=ROOT / "results/path1_phase_transition_reproduction",
    help="New output directory; existing directories are not overwritten."
)
args = parser.parse_args()
H_FILE = args.input_07h.expanduser().resolve()
I_FILE = args.input_07i.expanduser().resolve()
OUT = args.outdir.expanduser()
if not OUT.is_absolute():
    OUT = ROOT / OUT
OUT = OUT.resolve()
OUT.mkdir(parents=True, exist_ok=False)

ALPHA = 0.05

ALIASES = {
    "seed": ["seed", "seed_id", "random_seed"],
    "protocol": ["protocol", "method", "policy"],
    "config": ["configuration", "config", "capacity_config"],
    "sigma": [
        "sigma_y", "control_noise_sigma_y", "sigma",
        "noise_sigma", "y_noise_sigma"
    ],
    "q0": ["q0", "erasure_q0", "erase_q0"],
    "q1": ["q1", "erasure_q1", "erase_q1"],
    "q2": ["q2", "erasure_q2", "erase_q2"],
    "EH": [
        "EH", "E_H", "EH_count", "E_H_count",
        "exceptional_errors_EH", "exceptional_error_count"
    ],
    "ES": [
        "ES", "E_S", "ES_count", "E_S_count",
        "E_S_count", "semantic_errors", "semantic_error_count"
    ],
    "EG": [
        "EG", "E_G", "EG_count", "E_G_count",
        "good_coupling_errors_EG", "good_error_count"
    ],
    "EL_EG": [
        "EL_EG", "E_L_E_G", "EL_and_EG",
        "E_L_intersect_E_G", "E_L_given_EG_count",
        "E_L_given_E_G_count"
    ],
    "eta": ["eta", "eta_hat"],
    "qG": ["qG", "q_g", "q_G"],
}

def norm(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower())

def find_col(df, key, required=True):
    cols = {norm(c): c for c in df.columns}
    for alias in ALIASES[key]:
        if norm(alias) in cols:
            return cols[norm(alias)]
    if required:
        raise KeyError(
            f"找不到字段 {key}。实际字段为：\n{list(df.columns)}\n"
            f"请检查原始 CSV 字段定义；脚本不会猜测计数列。"
        )
    return None

def standardize(df, label, with_sigma):
    out = pd.DataFrame(index=df.index)
    fields = ["seed", "protocol", "config", "q0", "q1", "q2"]
    if with_sigma:
        fields.append("sigma")
    for k in fields:
        out[k] = df[find_col(df, k)]
    for k in ["EH", "ES", "EG", "EL_EG", "eta", "qG"]:
        c = find_col(df, k, required=False)
        if c is not None:
            out[k] = df[c]

    out["seed"] = pd.to_numeric(out["seed"]).astype(int)
    out["protocol"] = out["protocol"].astype(str).str.strip().str.upper()
    out["config"] = out["config"].astype(str).str.strip()
    for k in ["q0", "q1", "q2", "sigma", "EH", "ES", "EG", "EL_EG", "eta", "qG"]:
        if k in out:
            out[k] = pd.to_numeric(out[k], errors="coerce")
    print(f"{label}: {len(out)} rows")
    return out

def rates_from_counts(df, label):
    needed = ["EH", "ES", "EG", "EL_EG"]
    missing = [x for x in needed if x not in df]
    if missing:
        raise ValueError(f"{label} 缺少原始事件计数字段：{missing}")

    if df[needed].isna().any().any():
        raise ValueError(f"{label} 事件计数中存在缺失值。")
    if (df[needed] < 0).any().any():
        raise ValueError(f"{label} 事件计数出现负数。")
    if (df["EH"] + df["EG"] != df["ES"]).any():
        raise ValueError(f"{label}: EH + EG != ES，事件划分审计失败。")
    if (df["EL_EG"] > df["EG"]).any():
        raise ValueError(f"{label}: EL_EG > EG，计数审计失败。")
    if (df["ES"] == 0).any() or (df["EG"] == 0).any():
        raise ValueError(f"{label}: ES 或 EG 为零，条件概率未定义。")

    df = df.copy()
    df["eta_emp"] = df["EH"] / df["ES"]
    df["qG_emp"] = df["EL_EG"] / df["EG"]
    return df

def assert_unique(df, keys, label):
    dup = df.duplicated(keys, keep=False)
    if dup.any():
        raise ValueError(
            f"{label} 存在重复实验键：{keys}\n"
            f"{df.loc[dup, keys].head(10).to_string(index=False)}"
        )

def mean_ci(x):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    m = x.mean()
    if n < 2:
        return m, np.nan, np.nan, n
    half = student_t.ppf(1 - ALPHA / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - half, m + half, n

# Load raw seed-level data.
for p in [H_FILE, I_FILE]:
    if not p.exists():
        raise FileNotFoundError(f"找不到实验文件：{p}")

raw_h = pd.read_csv(H_FILE)
raw_i = pd.read_csv(I_FILE)
print("07H columns:", list(raw_h.columns))
print("07I columns:", list(raw_i.columns))

h = standardize(raw_h, "07H", with_sigma=False)
i = standardize(raw_i, "07I", with_sigma=True)

# Recompute eta and qG from counts wherever possible.
h = rates_from_counts(h, "07H")

i_has_counts = all(k in i.columns for k in ["EH", "ES", "EG", "EL_EG"])
if i_has_counts:
    i = rates_from_counts(i, "07I")
    i["eta_source"] = "07I_noise_specific_counts"
else:
    if "qG" not in i:
        raise ValueError("07I 没有原始计数，也没有 qG 字段，无法计算。")
    i["qG_emp"] = i["qG"]
    if ((i["qG_emp"] < 0) | (i["qG_emp"] > 1)).any():
        raise ValueError("07I qG 超出 [0,1]。")

    # Fixed-eta fallback: use 07H sigma=0 eta, explicitly labeled.
    h_sigma_col = find_col(raw_h, "sigma", required=False)
    if h_sigma_col is not None:
        h["sigma"] = pd.to_numeric(raw_h[h_sigma_col], errors="coerce")
        h0 = h[np.isclose(h["sigma"], 0.0)].copy()
    else:
        h0 = h.copy()

    keys = ["seed", "protocol", "config", "q0", "q1", "q2"]
    assert_unique(h0, keys, "07H eta reference")
    eta_ref = h0[keys + ["eta_emp"]].rename(
        columns={"eta_emp": "eta_from_07H_sigma0"}
    )
    i = i.merge(eta_ref, on=keys, how="left", validate="many_to_one",
                indicator=True)
    if (i["_merge"] != "both").any():
        raise ValueError("07H/07I 匹配失败，存在未匹配实验单元。")
    i["eta_emp"] = i["eta_from_07H_sigma0"]
    i.drop(columns=["_merge", "eta_from_07H_sigma0"], inplace=True)
    i["eta_source"] = "07H_sigma0_fixed_eta"

if i["eta_emp"].isna().any() or i["qG_emp"].isna().any():
    raise ValueError("eta 或 qG 有未定义值。")
if ((i["eta_emp"] < 0) | (i["eta_emp"] > 1)).any():
    raise ValueError("eta 超出 [0,1]。")
if ((i["qG_emp"] < 0) | (i["qG_emp"] > 1)).any():
    raise ValueError("qG 超出 [0,1]。")

# Validate 07I design keys and compute empirical lower factor.
keys = ["seed", "protocol", "config", "q0", "q1", "q2"]
assert_unique(i, keys + ["sigma"], "07I")

i["qL_emp"] = (1 - i["eta_emp"]) * i["qG_emp"]
i["epsilon_crit_emp"] = 0.75 * i["qL_emp"]

# Export matched cell-level values.
cell_cols = keys + [
    "sigma", "EH", "ES", "EG", "EL_EG",
    "eta_emp", "qG_emp", "qL_emp", "epsilon_crit_emp", "eta_source"
]
cell_cols = [c for c in cell_cols if c in i.columns]
i[cell_cols].to_csv(OUT / "matched_cell_metrics.csv", index=False)

# Average erasure conditions within each seed first.
seed = (
    i.groupby(["seed", "protocol", "config", "sigma"], as_index=False)
     .agg(
         eta_seed_mean=("eta_emp", "mean"),
         qG_seed_mean=("qG_emp", "mean"),
         qL_seed_mean=("qL_emp", "mean"),
         epsilon_crit_seed_mean=("epsilon_crit_emp", "mean"),
         n_erasure_cells=("epsilon_crit_emp", "size"),
         eta_source=("eta_source", "first"),
     )
)
seed.to_csv(OUT / "seed_level_metrics.csv", index=False)

# Summarize across seeds, not across individual erasure cells.
rows = []
for (protocol, config, sigma), g in seed.groupby(
    ["protocol", "config", "sigma"]
):
    qlm, qll, qlu, n = mean_ci(g["qL_seed_mean"])
    em, el, eu, _ = mean_ci(g["epsilon_crit_seed_mean"])
    rows.append({
        "protocol": protocol,
        "config": config,
        "sigma": float(sigma),
        "n_seeds": n,
        "qL_mean": qlm,
        "qL_t95_lower": qll,
        "qL_t95_upper": qlu,
        "epsilon_critical_mean": em,
        "epsilon_critical_t95_lower": el,
        "epsilon_critical_t95_upper": eu,
        "eta_source": g["eta_source"].iloc[0],
    })

summary = pd.DataFrame(rows).sort_values(["protocol", "config", "sigma"])
summary.to_csv(OUT / "phase_boundary_summary.csv", index=False)

# Protocol-faceted phase-transition plot.
fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), sharex=True, sharey=True)
markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
configs = sorted(summary["config"].unique())

for ax, protocol in zip(axes, ["P0", "P1", "P2"]):
    sub = summary[summary["protocol"] == protocol]
    for j, config in enumerate(configs):
        d = sub[sub["config"] == config].sort_values("sigma")
        if d.empty:
            continue
        x = d["sigma"].to_numpy(float)
        y = d["epsilon_critical_mean"].to_numpy(float)
        lo = d["epsilon_critical_t95_lower"].to_numpy(float)
        hi = d["epsilon_critical_t95_upper"].to_numpy(float)

        line, = ax.plot(
            x, y, marker=markers[j % len(markers)],
            linewidth=1.8, markersize=4.5, label=config
        )
        valid = np.isfinite(lo) & np.isfinite(hi)
        if valid.any():
            ax.fill_between(
                x[valid], np.maximum(0, lo[valid]),
                np.maximum(0, hi[valid]),
                color=line.get_color(), alpha=0.15
            )

    ax.set_title(protocol)
    ax.set_xlabel(r"Noise level $\sigma_y$")
    ax.grid(True, alpha=0.25)
    ax.set_xlim(left=0)

# Give the highest boundary and confidence band enough headroom.
finite_upper = summary["epsilon_critical_t95_upper"].replace(
    [float("inf"), -float("inf")], float("nan")
).dropna()

if len(finite_upper):
    ymax_data = float(finite_upper.max())
else:
    ymax_data = float(summary["epsilon_critical_mean"].max())

ymax = max(0.10, ymax_data * 1.20, 0.05)
for ax in axes:
    ax.set_ylim(0, ymax)

axes[0].set_ylabel(
    r"Risk target $\epsilon$; non-vacuous below "
    r"$\epsilon_{\mathrm{crit}}=3q_L/4$"
)

handles, labels = axes[-1].get_legend_handles_labels()
if handles:
    fig.legend(handles, labels, loc="lower center",
               ncol=min(4, len(labels)), frameon=False,
               bbox_to_anchor=(0.5, -0.02))

fig.suptitle(
    "Protocol-specific empirical noise–risk phase boundaries\n"
    "Lines: seed-level means; bands: descriptive 95% t intervals",
    fontsize=13
)
fig.tight_layout(rect=[0, 0.09, 1, 0.91])
fig.savefig(OUT / "phase_transition_protocol_facets.png",
            dpi=240, bbox_inches="tight")
fig.savefig(OUT / "phase_transition_protocol_facets.pdf",
            bbox_inches="tight")
plt.close(fig)

audit = {
    "project": "repository root",
    "input_07H": H_FILE.name,
    "input_07I": I_FILE.name,
    "rows_07H": int(len(h)),
    "rows_07I": int(len(i)),
    "rows_matched": int(len(i)),
    "seeds": sorted(int(x) for x in i["seed"].unique()),
    "protocols": sorted(str(x) for x in i["protocol"].unique()),
    "configs": sorted(str(x) for x in i["config"].unique()),
    "sigma_grid": sorted(float(x) for x in i["sigma"].unique()),
    "eta_source": sorted(str(x) for x in i["eta_source"].unique()),
    "qG_min": float(i["qG_emp"].min()),
    "qG_max": float(i["qG_emp"].max()),
    "eta_min": float(i["eta_emp"].min()),
    "eta_max": float(i["eta_emp"].max()),
    "strict_nonvacuity_condition": "epsilon < 3*qL/4",
    "inference_unit": "seed-level means after within-seed erasure averaging",
    "interval_scope": "Descriptive two-sided Student-t 95% intervals across seed-level means.",
    "noise_specific_eta": bool(i_has_counts),
}
if not i_has_counts:
    audit["eta_fallback_warning"] = (
        "07I did not contain all raw event counts. eta is fixed from matched "
        "07H sigma=0 cells; higher-noise boundaries rely on that assumption."
    )

(OUT / "audit.json").write_text(
    json.dumps(audit, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\nPATH 1 COMPLETE")
print("Output:", OUT)
print("Figure:", OUT / "phase_transition_protocol_facets.png")
print("Summary:", OUT / "phase_boundary_summary.csv")
print("Audit:", OUT / "audit.json")
print("Eta source:", audit["eta_source"])
