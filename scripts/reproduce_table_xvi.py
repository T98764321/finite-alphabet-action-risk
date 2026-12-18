#!/usr/bin/env python3
"""Recompute and verify the Table XVI development selection."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/table_xvi_development/development_seed_metrics.csv"
REFERENCE_DIR = ROOT / "results/table_xvi_development"

N_VALUES = {24, 48, 96}
LAMBDAS = {0.275, 0.300}
ARMS = {"random", "zero_path"}
SCENARIO = "mild_progressive"
RISK_LIMIT = 0.02


def stats(values):
    x = np.asarray(values, dtype=float)
    n = len(x)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    half = float(t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    return {
        "seeds": n,
        "mean": mean,
        "std": sd,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "min": float(x.min()),
        "max": float(x.max()),
    }


def assert_frame_matches(actual, expected, name):
    if list(actual.columns) != list(expected.columns):
        raise AssertionError(f"{name}: column mismatch")
    if actual.shape != expected.shape:
        raise AssertionError(
            f"{name}: shape mismatch {actual.shape} != {expected.shape}"
        )

    for column in actual.columns:
        a = actual[column]
        b = expected[column]
        if pd.api.types.is_numeric_dtype(a):
            if not np.allclose(
                a.to_numpy(dtype=float),
                b.to_numpy(dtype=float),
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
            ):
                raise AssertionError(f"{name}: mismatch in {column}")
        elif not np.array_equal(a.to_numpy(), b.to_numpy()):
            raise AssertionError(f"{name}: mismatch in {column}")


def main():
    if not DATA.is_file():
        raise FileNotFoundError(DATA)

    df = pd.read_csv(DATA)
    required = {
        "N", "seed", "arm", "lambda", "scenario",
        "D_rec_observed", "p_L_observed",
        "p_L_predicted", "flat_p_L",
    }
    missing = required - set(df.columns)
    if missing:
        raise AssertionError(f"Missing columns: {sorted(missing)}")

    df = df[df["scenario"] == SCENARIO].copy()

    if df.duplicated(["N", "seed", "arm", "lambda"]).any():
        raise AssertionError("Duplicate seed-level records.")

    if set(df["N"].unique()) != N_VALUES:
        raise AssertionError("Unexpected N values.")
    if set(df["lambda"].unique()) != LAMBDAS:
        raise AssertionError("Unexpected lambda values.")
    if set(df["arm"].unique()) != ARMS:
        raise AssertionError("Unexpected arms.")
    if df["seed"].nunique() != 40:
        raise AssertionError("Expected 40 development seeds.")

    df["risk_gap"] = df["p_L_observed"] - df["flat_p_L"]
    df["prediction_error"] = (
        df["p_L_observed"] - df["p_L_predicted"]
    )

    rows = []
    for (N, arm, lam), group in df.groupby(
        ["N", "arm", "lambda"], sort=True
    ):
        if group["seed"].nunique() != 40 or len(group) != 40:
            raise AssertionError(
                f"Expected 40 unique seeds for N={N}, "
                f"arm={arm}, lambda={lam}"
            )

        risk_stats = stats(group["risk_gap"])
        rows.append({
            "N": int(N),
            "arm": arm,
            "lambda": float(lam),
            "mean_D_rec": float(group["D_rec_observed"].mean()),
            "mean_p_L": float(group["p_L_observed"].mean()),
            "mean_flat_p_L": float(group["flat_p_L"].mean()),
            "mean_risk_gap": risk_stats["mean"],
            "seed_pass_count": int(
                (group["risk_gap"] <= RISK_LIMIT).sum()
            ),
            "risk_gap_ci95_low": risk_stats["ci95_low"],
            "risk_gap_ci95_high": risk_stats["ci95_high"],
            "mean_prediction_error": float(
                group["prediction_error"].mean()
            ),
        })

    per_n = pd.DataFrame(rows)

    zero_path = per_n[per_n["arm"] == "zero_path"].copy()
    selection_rows = []

    for lam, group in zero_path.groupby("lambda", sort=True):
        group = group.sort_values("N")
        all_n_present = set(group["N"]) == N_VALUES
        mean_pass = bool(
            (group["mean_risk_gap"] <= RISK_LIMIT).all()
        )
        ci_pass = bool(
            (group["risk_gap_ci95_high"] <= RISK_LIMIT).all()
        )
        feasible = all_n_present and mean_pass and ci_pass

        def at_n(column, n):
            return float(group.loc[group["N"] == n, column].iloc[0])

        selection_rows.append({
            "lambda": float(lam),
            "all_N_present": all_n_present,
            "all_N_mean_gap_le_0p02": mean_pass,
            "all_N_upper_CI_le_0p02": ci_pass,
            "feasible": feasible,
            "mean_D_rec_equal_N_weight": float(
                group["mean_D_rec"].mean()
            ),
            "mean_risk_gap_equal_N_weight": float(
                group["mean_risk_gap"].mean()
            ),
            "N24_gap": at_n("mean_risk_gap", 24),
            "N48_gap": at_n("mean_risk_gap", 48),
            "N96_gap": at_n("mean_risk_gap", 96),
            "N24_upper_CI": at_n("risk_gap_ci95_high", 24),
            "N48_upper_CI": at_n("risk_gap_ci95_high", 48),
            "N96_upper_CI": at_n("risk_gap_ci95_high", 96),
        })

    selection = pd.DataFrame(selection_rows)
    feasible = selection[selection["feasible"]]

    result = {
        "selection_rule": (
            "Among lambdas whose per-N mean risk gap and paired "
            "95% CI upper bound are both <= 0.02 for N=24,48,96, "
            "select the one with minimum equally weighted mean D_rec."
        ),
        "feasible_lambdas": feasible["lambda"].tolist(),
        "selected_lambda": None,
    }

    if len(feasible):
        best = feasible.sort_values(
            ["mean_D_rec_equal_N_weight", "lambda"]
        ).iloc[0]
        result["selected_lambda"] = float(best["lambda"])
        result["selected_mean_D_rec"] = float(
            best["mean_D_rec_equal_N_weight"]
        )
    else:
        result["reason"] = (
            "No lambda satisfies the prespecified per-N risk criterion."
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        per_n_path = tmp / "refinement_per_N_summary.csv"
        selection_path = tmp / "refinement_lambda_selection.csv"
        result_path = tmp / "refinement_selection.json"

        per_n.to_csv(per_n_path, index=False)
        selection.to_csv(selection_path, index=False)
        result_path.write_text(json.dumps(result, indent=2))

        assert_frame_matches(
            pd.read_csv(per_n_path),
            pd.read_csv(REFERENCE_DIR / "refinement_per_N_summary.csv"),
            "Per-N summary",
        )
        assert_frame_matches(
            pd.read_csv(selection_path),
            pd.read_csv(
                REFERENCE_DIR / "refinement_lambda_selection.csv"
            ),
            "Lambda selection",
        )

        reference_result = json.loads(
            (REFERENCE_DIR / "refinement_selection.json").read_text()
        )
        if result != reference_result:
            raise AssertionError(
                "Recomputed selection JSON differs from archived result."
            )

    print("\nPASS: Table XVI statistics and selection reproduced.")
    print("\nPer-N summary:")
    print(per_n.to_string(index=False))
    print("\nLambda selection:")
    print(selection.to_string(index=False))
    print("\nFinal selection:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
