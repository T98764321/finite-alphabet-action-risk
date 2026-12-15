from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import continuous_cost_selector_experiment as base


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "continuous_cost_mean_shift_runs" / "independent_280_319"

SEEDS = tuple(range(280, 320))
NS = (24, 48, 96)
ALPHAS = (0.0, 0.5, 1.0)
BLOCKS = 100
LAMBDA_L = 0.5
RISK_MC = 50000

SCENARIOS = {
    "none": (0.0, 0.0, 0.0),
    "mild_progressive": (0.05, 0.10, 0.20),
    "base_loss_stress": (0.25, 0.10, 0.05),
}


def sample_ball(center, radius, rng):
    """Uniform sample from a three-dimensional ball."""
    direction = rng.normal(size=3)
    norm = np.linalg.norm(direction)
    while norm < 1e-14:
        direction = rng.normal(size=3)
        norm = np.linalg.norm(direction)
    direction /= norm
    return center + radius * rng.random() ** (1.0 / 3.0) * direction


def sample_states(labels, rng, centers, radii, shifts, alpha):
    """Uniform balls centered at c_s + alpha*r_s*u_s."""
    out = np.empty((len(labels), 3), dtype=float)
    for i, s in enumerate(labels):
        center = centers[s] + alpha * radii[s] * shifts[s]
        radius = (1.0 - alpha) * radii[s]
        out[i] = sample_ball(center, radius, rng)
    return out


def pair_cost(B, actions, means):
    """Expected excess-drift cost; common additive terms cancel."""
    L = np.zeros((4, 4), dtype=float)
    for s in range(4):
        for a in range(4):
            if a == s:
                continue
            va = actions[a] - B @ means[s]
            vs = actions[s] - B @ means[s]
            L[s, a] = 0.5 * (va @ va - vs @ vs)
    return L


def make_shift_directions(B, actions, L0):
    """Choose the worst nominal off-diagonal direction in each row."""
    shifts = np.zeros((4, 3), dtype=float)
    targets = []
    for s in range(4):
        candidates = [a for a in range(4) if a != s]
        a_star = min(candidates, key=lambda a: L0[s, a])
        v = B.T @ (actions[a_star] - actions[s])
        shifts[s] = v / np.linalg.norm(v)
        targets.append(a_star)
    return shifts, targets


def make_binary_risk(ope, B, centers, radii, actions, shifts):
    """Binary Lyapunov-event risk under the corrected alpha=0 sampler."""
    rng = np.random.default_rng(99173)
    R = np.zeros((4, 4), dtype=float)

    for s in range(4):
        labels = np.full(RISK_MC, s, dtype=int)
        y = sample_states(labels, rng, centers, radii, shifts, 0.0)
        noise = rng.normal(
            0.0, float(ope.SIGMA_Y), size=(RISK_MC, 3)
        )
        v0 = 0.5 * np.sum(y * y, axis=1)

        for a in range(4):
            yn = actions[a] - y @ B.T + noise
            v1 = 0.5 * np.sum(yn * yn, axis=1)
            R[s, a] = np.mean(v1 > 0.7 * v0 + 0.15)

    return R


def make_erasure_masks(seed, n, scenario, blocks):
    q = SCENARIOS[scenario]
    rng = np.random.default_rng(
        seed * 104729 + n * 37 + list(SCENARIOS).index(scenario)
    )
    return [
        tuple(rng.random(n) < qv for qv in q)
        for _ in range(blocks)
    ]


def evaluate(source, rec, states, noise, B, actions, L_eval):
    counts = np.zeros((4, 4), dtype=np.int64)
    np.add.at(counts, (source, rec), 1)

    errors = int(np.count_nonzero(source != rec))
    yn = actions[rec] - states @ B.T + noise
    v0 = 0.5 * np.sum(states * states, axis=1)
    v1 = 0.5 * np.sum(yn * yn, axis=1)
    events = int(np.count_nonzero(v1 > 0.7 * v0 + 0.15))
    pair_risk = float(np.sum(counts * L_eval))
    return errors, events, pair_risk


def run_condition(ope, seed, n, scenario, alpha, blocks,
                  B, centers, radii, actions, shifts, L0, R):
    q = SCENARIOS[scenario]

    # Shared source and codebooks across alpha values and selectors.
    source_rng = np.random.default_rng(seed * 1000003 + n * 101)
    source = source_rng.integers(0, 4, size=(blocks, n))

    # Independent deterministic streams for states and control noise.
    state_rng = np.random.default_rng(seed * 2000003 + n * 211 + 17)
    states = np.stack([
        sample_states(source[t], state_rng, centers, radii, shifts, alpha)
        for t in range(blocks)
    ])

    noise_rng = np.random.default_rng(seed * 3000017 + n * 307 + 29)
    noise = noise_rng.normal(
        0.0, float(ope.SIGMA_Y), size=(blocks, n, 3)
    )

    masks = make_erasure_masks(seed, n, scenario, blocks)

    base_code, child, grand = base.make_codebooks(
        ope, n, seed * 31 + n, add_zero_path=True
    )
    paths = base.enumerate_paths(base_code, child, grand)

    flat_rng = np.random.default_rng(seed * 7919 + n)
    flat = flat_rng.integers(0, 4, size=(256, n))

    shifted_means = centers + alpha * radii[:, None] * shifts
    L_eval = pair_cost(B, actions, shifted_means)

    # Check that the analytic nominal matrix agrees with the original
    # continuous-cost construction, up to numerical precision.
    if alpha == 0.0:
        if not np.allclose(L_eval, L0, atol=1e-9, rtol=1e-9):
            raise RuntimeError(
                "Nominal pair-cost matrix does not match the original matrix."
            )

    selectors = (
        ("hamming", "hamming", 0.0, L0),
        ("binary_risk", "binary", base.BINARY_LAMBDA, L0),
        ("continuous_nominal", "continuous", LAMBDA_L, L0),
        ("continuous_shifted_oracle", "continuous", LAMBDA_L, L_eval),
    )

    totals = {
        name: {"errors": 0, "events": 0, "pair": 0.0}
        for name, _, _, _ in selectors
    }

    flat_errors = 0
    flat_events = 0
    flat_pair = 0.0

    for t in range(blocks):
        x = source[t]

        for name, objective, lam, L_select in selectors:
            path = base.choose_path(
                x, paths, q, L_select, R, objective, lam
            )
            rec = base.decode_path(path, masks[t])
            e, p, j = evaluate(
                x, rec, states[t], noise[t], B, actions, L_eval
            )
            totals[name]["errors"] += e
            totals[name]["events"] += p
            totals[name]["pair"] += j

        matches = np.sum(flat == x[None, :], axis=1)
        flat_rec = flat[int(np.argmax(matches))]
        e0, e1, e2 = masks[t]
        survives = ~(e0 | e1 | e2)
        rec = np.where(survives, flat_rec, 0).astype(int)

        e, p, j = evaluate(
            x, rec, states[t], noise[t], B, actions, L_eval
        )
        flat_errors += e
        flat_events += p
        flat_pair += j

    total = blocks * n
    rows = []

    for name, vals in totals.items():
        rows.append({
            "seed": seed,
            "N": n,
            "scenario": scenario,
            "alpha": alpha,
            "selector": name,
            "lambda": (
                LAMBDA_L if name.startswith("continuous")
                else base.BINARY_LAMBDA if name == "binary_risk"
                else 0.0
            ),
            "D": vals["errors"] / total,
            "pL": vals["events"] / total,
            "J_L_pair": vals["pair"] / total,
        })

    rows.append({
        "seed": seed,
        "N": n,
        "scenario": scenario,
        "alpha": alpha,
        "selector": "flat",
        "lambda": 0.0,
        "D": flat_errors / total,
        "pL": flat_events / total,
        "J_L_pair": flat_pair / total,
    })

    return rows


def write_csv(path, rows):
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_summary(rows, reps, seed=7331):
    rng = np.random.default_rng(seed)
    keys = sorted({
        (r["N"], r["scenario"], r["alpha"]) for r in rows
    })
    summary = []

    for n, scenario, alpha in keys:
        subset = [
            r for r in rows
            if (r["N"], r["scenario"], r["alpha"])
            == (n, scenario, alpha)
        ]
        by_seed = {}
        for r in subset:
            by_seed.setdefault(r["seed"], {})[r["selector"]] = r

        seeds = sorted(by_seed)
        for metric in ("D", "pL", "J_L_pair"):
            diffs = np.array([
                by_seed[s]["continuous_nominal"][metric]
                - by_seed[s]["flat"][metric]
                for s in seeds
            ])

            boot = np.empty(reps)
            for b in range(reps):
                ix = rng.integers(0, len(diffs), size=len(diffs))
                boot[b] = np.mean(diffs[ix])

            summary.append({
                "N": n,
                "scenario": scenario,
                "alpha": alpha,
                "contrast": "continuous_nominal_minus_flat",
                "metric": metric,
                "clusters": len(diffs),
                "mean_difference": float(np.mean(diffs)),
                "ci95_low": float(np.quantile(boot, 0.025)),
                "ci95_high": float(np.quantile(boot, 0.975)),
            })

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--outdir", type=Path, default=OUT)
    args = parser.parse_args()

    # The imported original module resolves its OPE path from its own location.
    ope = base.load_ope()
    B, centers, actions, L0 = base.continuous_cost_matrix(ope)

    radii = np.array([
        float(ope.RHO),
        float(ope.DELTA) / 2.0,
        float(ope.DELTA) / 2.0,
        float(ope.DELTA) / 2.0,
    ])

    shifts, targets = make_shift_directions(B, actions, L0)
    R = make_binary_risk(ope, B, centers, radii, actions, shifts)

    if args.smoke:
        seeds = (280,)
        ns = (24,)
        scenarios = ("none",)
        blocks = 4
    else:
        seeds = SEEDS
        ns = NS
        scenarios = tuple(SCENARIOS)
        blocks = BLOCKS

    # Never overwrite an earlier run.
    args.outdir.mkdir(parents=True, exist_ok=False)

    all_rows = []
    for seed in seeds:
        for n in ns:
            for scenario in scenarios:
                for alpha in ALPHAS:
                    print(
                        f"seed={seed} N={n} scenario={scenario} alpha={alpha}",
                        flush=True,
                    )
                    all_rows.extend(run_condition(
                        ope, seed, n, scenario, alpha, blocks,
                        B, centers, radii, actions, shifts, L0, R,
                    ))

    write_csv(args.outdir / "seed_metrics.csv", all_rows)

    if not args.smoke:
        summary = bootstrap_summary(
            all_rows, args.bootstrap_reps
        )
        write_csv(args.outdir / "paired_cluster_bootstrap.csv", summary)

    protocol = {
        "seeds": list(seeds),
        "N": list(ns),
        "scenarios": list(scenarios),
        "alphas": list(ALPHAS),
        "blocks_per_condition": blocks,
        "lambda_L": LAMBDA_L,
        "binary_lambda": base.BINARY_LAMBDA,
        "state_distribution": (
            "Uniform ball centered at c_s + alpha*r_s*u_s "
            "with radius (1-alpha)*r_s"
        ),
        "shift_direction": (
            "u_s is normalized B.T@(a_j-a_s), with j minimizing "
            "the nominal off-diagonal cost in row s"
        ),
        "target_actions_by_class": targets,
        "nominal_selector": "always selects using alpha=0 nominal L",
        "shifted_oracle": "diagnostic selector using the shifted-mean L",
        "evaluation": "shifted-mean pair cost and realized Lyapunov events",
        "smoke_test": bool(args.smoke),
    }
    (args.outdir / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    print(f"\nCompleted. Results: {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
