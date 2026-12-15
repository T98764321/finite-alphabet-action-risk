#!/usr/bin/env python3
"""Continuous excess-drift cost selector: development and held-out validation."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OPE_PATH = (
    ROOT
    / "experiments/operational_packet_erasure/"
      "run_operational_packet_erasure_v2_ablation2.py"
)

OUT_DEV = ROOT / "results/continuous_cost_selector_development"
OUT_HELD = ROOT / "results/continuous_cost_selector_heldout"

NS = (24, 48, 96)
SCENARIOS = {
    "none": (0.0, 0.0, 0.0),
    "mild_progressive": (0.05, 0.10, 0.20),
    "base_loss_stress": (0.25, 0.10, 0.05),
}

ALLOCATION = (16, 4, 4)
DC = 0.15
DG = 0.05
BLOCKS = 100

DEV_SEEDS = tuple(range(8))
HELD_SEEDS = tuple(range(200, 240))

LAMBDA_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
BINARY_LAMBDA = 0.275
RELATIVE_COST_TOL = 0.02
RISK_MC = 50000


def load_ope():
    spec = importlib.util.spec_from_file_location("ope_continuous_cost", OPE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load operational module: {OPE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def continuous_cost_matrix(ope):
    """Source-conditioned expected excess-drift cost L[s,a]."""
    H = np.asarray(ope.H, dtype=float)
    eigvals, U = np.linalg.eigh(H)
    Hm12 = (U * (1.0 / np.sqrt(eigvals))) @ U.T
    B = np.eye(3) - 0.5 * Hm12

    v2, v3 = U[:, 1], U[:, 2]
    directions = np.stack((
        v3,
        -0.5 * v3 + (math.sqrt(3.0) / 2.0) * v2,
        -0.5 * v3 - (math.sqrt(3.0) / 2.0) * v2,
    ))

    r = float(ope.RADIUS)
    delta = float(ope.DELTA)
    rho = float(ope.RHO)
    sigma = float(ope.SIGMA_Y)

    centers = np.vstack((
        np.zeros(3),
        (r - delta / 2.0) * directions,
    ))
    actions = np.vstack((
        np.zeros(3),
        (B @ (r * directions).T).T,
    ))
    radii = np.array([rho, delta / 2.0, delta / 2.0, delta / 2.0])

    drift = np.zeros((4, 4), dtype=float)
    b_frob_sq = float(np.sum(B * B))

    for s in range(4):
        for a in range(4):
            mean = actions[a] - B @ centers[s]
            drift[s, a] = 0.5 * (
                float(mean @ mean)
                + radii[s] ** 2 * b_frob_sq / 5.0
                + 3.0 * sigma ** 2
                - float(centers[s] @ centers[s])
                - 3.0 * radii[s] ** 2 / 5.0
            )

    L = drift - np.diag(drift)[:, None]
    np.fill_diagonal(L, 0.0)
    return B, centers, actions, L


def binary_risk_matrix(ope, B, centers, actions):
    """Monte Carlo P(E_L | source class, decoded action)."""
    rng = np.random.default_rng(99173)
    R = np.zeros((4, 4), dtype=float)

    for s in range(4):
        labels = np.full(RISK_MC, s, dtype=int)
        y = ope.sample_states(labels, rng, centers)
        noise = rng.normal(0.0, float(ope.SIGMA_Y), size=(RISK_MC, 3))
        v0 = 0.5 * np.sum(y * y, axis=1)

        for a in range(4):
            yn = actions[a] - y @ B.T + noise
            v1 = 0.5 * np.sum(yn * yn, axis=1)
            R[s, a] = np.mean(v1 > 0.7 * v0 + 0.15)

    return R


def make_codebooks(ope, n, seed, add_zero_path=True):
    rng = np.random.default_rng(seed)
    result = ope.make_codebooks(n, ALLOCATION, DC, DG, rng)

    if isinstance(result, dict):
        base = np.asarray(result["base"])
        child = np.asarray(result["child"])
        grand = np.asarray(result["grand"])
    else:
        base, child, grand = (np.asarray(x) for x in result[:3])

    if add_zero_path:
        m1 = child.shape[1]
        m2 = grand.shape[2]

        base = np.concatenate(
            [base, np.zeros((1, n), dtype=base.dtype)], axis=0
        )
        child = np.concatenate(
            [child, np.zeros((1, m1, n), dtype=child.dtype)], axis=0
        )
        grand = np.concatenate(
            [grand, np.zeros((1, m1, m2, n), dtype=grand.dtype)], axis=0
        )

    return base, child, grand


def enumerate_paths(base, child, grand):
    return [
        (base[i], child[i, j], grand[i, j, k])
        for i in range(base.shape[0])
        for j in range(child.shape[1])
        for k in range(grand.shape[2])
    ]


def branch_probabilities(q):
    q0, q1, q2 = q
    return np.array([
        q0,
        (1.0 - q0) * q1,
        (1.0 - q0) * (1.0 - q1) * q2,
        (1.0 - q0) * (1.0 - q1) * (1.0 - q2),
    ])


def choose_path(source, paths, q, L, R, selector, lam):
    """Minimize expected Hamming distortion plus a risk penalty."""
    probs = branch_probabilities(q)
    best_path = None
    best_value = float("inf")

    for b, c, g in paths:
        decoded = (np.zeros_like(source), b, c, g)
        expected_distortion = 0.0
        expected_penalty = 0.0

        for h, rec in enumerate(decoded):
            expected_distortion += (
                probs[h] * np.count_nonzero(source != rec)
            )

            if selector == "continuous":
                expected_penalty += probs[h] * float(np.sum(L[source, rec]))
            elif selector == "binary":
                expected_penalty += probs[h] * float(np.sum(R[source, rec]))

        value = expected_distortion + lam * expected_penalty
        if value < best_value:
            best_value = value
            best_path = (b, c, g)

    return best_path


def decode_path(path, erasures):
    b, c, g = path
    e0, e1, e2 = erasures
    return np.where(e0, 0, np.where(e1, b, np.where(e2, c, g))).astype(int)


def simulate_condition(
    ope, seed, n, scenario, lam, L, R, B, centers, actions
):
    q = SCENARIOS[scenario]

    # Shared source, state, noise and erasure realizations across all arms.
    # Common random numbers across erasure scenarios:
    # source, states and control noise depend only on (seed, N).
    source_rng = np.random.default_rng(seed * 1000003 + n * 101)
    source = source_rng.integers(0, 4, size=(BLOCKS, n))
    states = np.stack([
        ope.sample_states(source[t], source_rng, centers)
        for t in range(BLOCKS)
    ])
    noise = source_rng.normal(
        0.0, float(ope.SIGMA_Y), size=(BLOCKS, n, 3)
    )

    erasure_rng = np.random.default_rng(
        seed * 104729 + n * 37 + list(SCENARIOS).index(scenario)
    )
    erasure_masks = [
        tuple(erasure_rng.random(n) < qv for qv in q)
        for _ in range(BLOCKS)
    ]

    base, child, grand = make_codebooks(
        ope, n, seed * 31 + n, add_zero_path=True
    )
    paths = enumerate_paths(base, child, grand)

    flat_rng = np.random.default_rng(seed * 7919 + n)
    flat = flat_rng.integers(0, 4, size=(256, n))

    rows = []
    selectors = (
        ("hamming", "hamming", 0.0),
        ("binary_risk", "binary", BINARY_LAMBDA),
        ("continuous_cost", "continuous", lam),
    )

    for name, objective, selector_lambda in selectors:
        pair_counts = np.zeros((4, 4), dtype=np.int64)
        errors = 0
        lyap_events = 0

        for t in range(BLOCKS):
            x = source[t]
            path = choose_path(
                x, paths, q, L, R, objective, selector_lambda
            )
            rec = decode_path(path, erasure_masks[t])

            np.add.at(pair_counts, (x, rec), 1)
            errors += int(np.count_nonzero(x != rec))

            yn = actions[rec] - states[t] @ B.T + noise[t]
            v0 = 0.5 * np.sum(states[t] ** 2, axis=1)
            v1 = 0.5 * np.sum(yn ** 2, axis=1)
            lyap_events += int(np.count_nonzero(v1 > 0.7 * v0 + 0.15))

        total = BLOCKS * n
        rows.append({
            "selector": name,
            "lambda": selector_lambda,
            "D": errors / total,
            "pL": lyap_events / total,
            "J_L_pair": float(np.sum(pair_counts * L) / total),
        })

    # Flat code: a symbol is received only if all three packets survive.
    flat_counts = np.zeros((4, 4), dtype=np.int64)
    flat_errors = 0
    flat_lyap = 0

    for t in range(BLOCKS):
        x = source[t]
        matches = np.sum(flat == x[None, :], axis=1)
        flat_rec = flat[int(np.argmax(matches))]

        e0, e1, e2 = erasure_masks[t]
        survives = ~(e0 | e1 | e2)
        rec = np.where(survives, flat_rec, 0).astype(int)

        np.add.at(flat_counts, (x, rec), 1)
        flat_errors += int(np.count_nonzero(x != rec))

        yn = actions[rec] - states[t] @ B.T + noise[t]
        v0 = 0.5 * np.sum(states[t] ** 2, axis=1)
        v1 = 0.5 * np.sum(yn ** 2, axis=1)
        flat_lyap += int(np.count_nonzero(v1 > 0.7 * v0 + 0.15))

    total = BLOCKS * n
    rows.append({
        "selector": "flat",
        "lambda": 0.0,
        "D": flat_errors / total,
        "pL": flat_lyap / total,
        "J_L_pair": float(np.sum(flat_counts * L) / total),
    })

    return rows



def choose_path_index(source, paths, q, L, R, selector, lam):
    """Same objective and first-minimizer tie rule as choose_path."""
    probs = branch_probabilities(q)
    best_index = None
    best_value = float("inf")

    for idx, (b, c, g) in enumerate(paths):
        decoded = (np.zeros_like(source), b, c, g)
        value = 0.0

        for h, rec in enumerate(decoded):
            value += probs[h] * np.count_nonzero(source != rec)

            if selector == "continuous":
                value += lam * probs[h] * float(np.sum(L[source, rec]))
            elif selector == "binary":
                value += lam * probs[h] * float(np.sum(R[source, rec]))

        if value < best_value:
            best_value = value
            best_index = idx

    return best_index


def expected_path_metrics(source, path, q, L, R):
    """Expected one-step distortion and binary Lyapunov risk."""
    b, c, g = path
    decoded = (np.zeros_like(source), b, c, g)
    probs = branch_probabilities(q)

    distortion = 0.0
    risk = 0.0
    for prob, rec in zip(probs, decoded):
        distortion += prob * float(np.mean(source != rec))
        risk += prob * float(np.mean(R[source, rec]))

    return np.array([distortion, risk], dtype=float)


def run_path_switch_audit(seed, n, lam, L, R):
    """Paired scenario audit with identical codebooks and source blocks."""
    source_rng = np.random.default_rng(seed * 1000003 + n * 101)
    sources = source_rng.integers(0, 4, size=(BLOCKS, n))

    base, child, grand = make_codebooks(
        load_ope(), n, seed * 31 + n, add_zero_path=True
    )
    paths = enumerate_paths(base, child, grand)

    comparisons = (
        ("none", "mild_progressive"),
        ("mild_progressive", "base_loss_stress"),
        ("none", "base_loss_stress"),
    )
    rows = []

    for old_name, new_name in comparisons:
        q_old = SCENARIOS[old_name]
        q_new = SCENARIOS[new_name]

        switched = 0
        depth = np.zeros(2, dtype=float)
        selection = np.zeros(2, dtype=float)
        total = np.zeros(2, dtype=float)

        switch_depth = np.zeros(2, dtype=float)
        switch_selection = np.zeros(2, dtype=float)
        switch_count = 0

        for x in sources:
            idx_old = choose_path_index(
                x, paths, q_old, L, R, "continuous", lam
            )
            idx_new = choose_path_index(
                x, paths, q_new, L, R, "continuous", lam
            )

            path_old = paths[idx_old]
            path_new = paths[idx_new]
            is_switch = idx_old != idx_new
            switched += int(is_switch)

            z_old_old = expected_path_metrics(x, path_old, q_old, L, R)
            z_new_old = expected_path_metrics(x, path_old, q_new, L, R)
            z_new_new = expected_path_metrics(x, path_new, q_new, L, R)

            d_eff = z_new_old - z_old_old
            s_eff = z_new_new - z_new_old
            t_eff = z_new_new - z_old_old

            depth += d_eff
            selection += s_eff
            total += t_eff

            if is_switch:
                switch_count += 1
                switch_depth += d_eff
                switch_selection += s_eff

        denom = float(BLOCKS)
        row = {
            "seed": seed,
            "N": n,
            "lambda": float(lam),
            "comparison": f"{old_name}_to_{new_name}",
            "switch_rate": switched / denom,
            "depth_delta_D": depth[0] / denom,
            "depth_delta_R": depth[1] / denom,
            "selection_delta_D": selection[0] / denom,
            "selection_delta_R": selection[1] / denom,
            "total_delta_D": total[0] / denom,
            "total_delta_R": total[1] / denom,
            "decomposition_error_D": (
                total[0] - depth[0] - selection[0]
            ) / denom,
            "decomposition_error_R": (
                total[1] - depth[1] - selection[1]
            ) / denom,
            "switch_count": switch_count,
            "switch_conditional_depth_delta_D": (
                switch_depth[0] / switch_count if switch_count else 0.0
            ),
            "switch_conditional_depth_delta_R": (
                switch_depth[1] / switch_count if switch_count else 0.0
            ),
            "switch_conditional_selection_delta_D": (
                switch_selection[0] / switch_count if switch_count else 0.0
            ),
            "switch_conditional_selection_delta_R": (
                switch_selection[1] / switch_count if switch_count else 0.0
            ),
        }
        rows.append(row)

    return rows


def write_path_audit_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No path-switch audit rows to write.")
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_seed_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "seed", "N", "scenario", "selector", "lambda",
        "D", "pL", "J_L_pair",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row[k] for k in fields} for row in rows)


def run(mode, frozen_lambda=None):
    ope = load_ope()
    B, centers, actions, L = continuous_cost_matrix(ope)
    R = binary_risk_matrix(ope, B, centers, actions)

    seeds = DEV_SEEDS if mode == "development" else HELD_SEEDS
    lambdas = LAMBDA_GRID if mode == "development" else (frozen_lambda,)
    out = OUT_DEV if mode == "development" else OUT_HELD
    out.mkdir(parents=True, exist_ok=True)

    all_rows = []
    all_path_audit_rows = []

    for seed in seeds:
        for n in NS:
            for lam in lambdas:
                for scenario in SCENARIOS:
                    rows = simulate_condition(
                        ope, seed, n, scenario, float(lam),
                        L, R, B, centers, actions,
                    )
                    for row in rows:
                        all_rows.append({
                            "seed": seed,
                            "N": n,
                            "scenario": scenario,
                            **row,
                        })

                all_path_audit_rows.extend(
                    run_path_switch_audit(seed, n, float(lam), L, R)
                )

    filename = (
        "development_seed_metrics.csv"
        if mode == "development"
        else "heldout_seed_metrics.csv"
    )
    write_seed_csv(out / filename, all_rows)
    write_path_audit_csv(
        out / "path_switch_audit.csv", all_path_audit_rows
    )

    if mode == "development":
        flat_map = {
            (r["seed"], r["N"], r["scenario"]): r
            for r in all_rows if r["selector"] == "flat"
        }
        selection = {}

        for lam in lambdas:
            candidate = [
                r for r in all_rows
                if r["selector"] == "continuous_cost"
                and r["lambda"] == float(lam)
            ]
            relative_gaps = []

            for r in candidate:
                f = flat_map[(r["seed"], r["N"], r["scenario"])]
                if f["J_L_pair"] > 0:
                    relative_gaps.append(
                        (r["J_L_pair"] - f["J_L_pair"]) / f["J_L_pair"]
                    )

            selection[str(lam)] = {
                "mean_D": float(np.mean([r["D"] for r in candidate])),
                "mean_relative_J_L_gap": float(np.mean(relative_gaps)),
                "feasible": bool(
                    np.mean(relative_gaps) <= RELATIVE_COST_TOL
                ),
            }

        feasible = [
            float(lam) for lam, result in selection.items()
            if result["feasible"]
        ]

        if feasible:
            chosen = min(
                feasible,
                key=lambda lam: selection[str(lam)]["mean_D"],
            )
            rule = (
                "Lowest mean distortion among lambdas whose pooled "
                "mean relative J_L gap is at most 2%."
            )
        else:
            chosen = min(
                (float(x) for x in lambdas),
                key=lambda lam: selection[str(lam)]["mean_relative_J_L_gap"],
            )
            rule = (
                "No lambda met the 2% relative-cost tolerance. "
                "Selected the lambda with the smallest mean relative "
                "J_L gap; the constraint is infeasible on development data."
            )

        selection["_frozen_choice"] = {
            "lambda_L": chosen,
            "rule": rule,
        }
        (out / "lambda_selection.json").write_text(
            json.dumps(selection, indent=2), encoding="utf-8"
        )
        print(json.dumps(selection["_frozen_choice"], indent=2))

    else:
        protocol = {
            "frozen_lambda_L": float(frozen_lambda),
            "heldout_seeds": list(seeds),
            "relative_cost_tolerance": RELATIVE_COST_TOL,
            "heldout_tuning": False,
        }
        (out / "heldout_protocol.json").write_text(
            json.dumps(protocol, indent=2), encoding="utf-8"
        )

    print(f"Saved {len(all_rows)} rows under {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("development", "heldout"), required=True
    )
    parser.add_argument("--lambda-L", type=float, default=None)
    args = parser.parse_args()

    if args.mode == "heldout" and args.lambda_L is None:
        parser.error(
            "Held-out mode requires --lambda-L from the frozen development choice."
        )

    run(args.mode, args.lambda_L)


if __name__ == "__main__":
    main()
