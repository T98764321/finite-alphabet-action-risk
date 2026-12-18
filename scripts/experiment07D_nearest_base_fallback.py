#!/usr/bin/env python3
"""Experiment 07D: counterfactual nearest-base fallback audit."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import experiment07A_nested_codebook_v2 as exp


def run_one(n, m0, m1, m2, seed, trials, slack):
    base, level1, level2 = exp.generate_nested_codebook(
        n, m0, m1, m2, seed
    )

    rng = np.random.default_rng(100000 + seed)
    thresholds = tuple(d + slack for d in exp.TARGETS)

    baseline_errors = np.zeros(3, dtype=np.int64)
    counterfactual_errors = np.zeros(3, dtype=np.int64)
    best_of_two_errors = np.zeros(3, dtype=np.int64)

    path_counts = {
        "default": 0,
        "base_only": 0,
        "level1_prefix": 0,
        "full_level2": 0,
    }

    default_nearest_errors = 0
    default_fixed_errors = 0
    nearest_beats_fixed = 0
    nearest_ties_fixed = 0

    for _ in range(trials):
        source = rng.integers(0, exp.Q, size=n, dtype=np.int8)

        result = exp.find_path(
            source, base, level1, level2, thresholds
        )

        if result is None:
            path_counts["default"] += 1

            # Original behavior: fixed all-zero reconstruction.
            fixed = np.zeros(n, dtype=np.int8)

            # Counterfactual: nearest available Base codeword.
            distances = np.mean(base != source[None, :], axis=1)
            nearest_id = int(np.argmin(distances))
            nearest = base[nearest_id]

            baseline_recs = (fixed, fixed, fixed)
            counterfactual_recs = (nearest, nearest, nearest)

            fixed_errors = int(np.sum(source != fixed))
            nearest_errors = int(np.sum(source != nearest))

            best = nearest if nearest_errors < fixed_errors else fixed
            best_of_two_recs = (best, best, best)

            default_fixed_errors += fixed_errors
            default_nearest_errors += nearest_errors

            if nearest_errors < fixed_errors:
                nearest_beats_fixed += 1
            elif nearest_errors == fixed_errors:
                nearest_ties_fixed += 1

        else:
            level = int(result["level"])

            if level == 0:
                path_counts["base_only"] += 1
            elif level == 1:
                path_counts["level1_prefix"] += 1
            else:
                path_counts["full_level2"] += 1

            rec0 = result["base"]
            rec1 = result["level1"] if level >= 1 else rec0
            rec2 = result["level2"] if level >= 2 else rec1

            baseline_recs = (rec0, rec1, rec2)
            counterfactual_recs = baseline_recs
            best_of_two_recs = baseline_recs

        for layer in range(3):
            baseline_errors[layer] += np.sum(
                source != baseline_recs[layer]
            )
            counterfactual_errors[layer] += np.sum(
                source != counterfactual_recs[layer]
            )
            best_of_two_errors[layer] += np.sum(
                source != best_of_two_recs[layer]
            )

    denominator = trials * n

    baseline_distortions = baseline_errors / denominator
    counterfactual_distortions = counterfactual_errors / denominator
    best_of_two_distortions = best_of_two_errors / denominator

    return {
        "N": n,
        "seed": seed,
        "M0": m0,
        "M1": m1,
        "M2": m2,
        "trials": trials,
        "slack": slack,
        "path_counts": path_counts,
        "default_rate": path_counts["default"] / trials,
        "baseline_system_distortion": baseline_distortions.tolist(),
        "nearest_base_system_distortion": counterfactual_distortions.tolist(),
        "absolute_improvement": (
            baseline_distortions - counterfactual_distortions
        ).tolist(),
        "best_of_two_system_distortion": best_of_two_distortions.tolist(),
        "best_of_two_improvement": (
            baseline_distortions - best_of_two_distortions
        ).tolist(),
        "default_fixed_distortion": (
            default_fixed_errors / (path_counts["default"] * n)
            if path_counts["default"] else None
        ),
        "default_nearest_distortion": (
            default_nearest_errors / (path_counts["default"] * n)
            if path_counts["default"] else None
        ),
        "nearest_beats_fixed_blocks": nearest_beats_fixed,
        "nearest_ties_fixed_blocks": nearest_ties_fixed,
        "default_blocks": path_counts["default"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--M0", type=int, required=True)
    parser.add_argument("--M1", type=int, required=True)
    parser.add_argument("--M2", type=int, required=True)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--slack", type=float, default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    slack = args.slack if args.slack is not None else 1.0 / args.N

    rows = []
    for seed in range(args.seeds):
        print(f"Running N={args.N}, seed={seed} ...", flush=True)
        row = run_one(
            args.N, args.M0, args.M1, args.M2,
            seed, args.trials, slack,
        )
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)

    summary = {
        "experiment": "07D",
        "purpose": "Counterfactual nearest-base fallback comparison",
        "source_script": "experiment07A_nested_codebook_v2.py",
        "N": args.N,
        "M0": args.M0,
        "M1": args.M1,
        "M2": args.M2,
        "seeds": args.seeds,
        "trials_per_seed": args.trials,
        "slack": slack,
        "rows": rows,
    }

    with (output / "comparison.json").open("w") as f:
        json.dump(summary, f, indent=2)

    with (output / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "N", "seed", "M0", "M1", "M2", "trials", "slack",
                "default_rate",
                "baseline_system_distortion",
                "nearest_base_system_distortion",
                "absolute_improvement",
                "best_of_two_system_distortion",
                "best_of_two_improvement",
                "default_fixed_distortion",
                "default_nearest_distortion",
                "nearest_beats_fixed_blocks",
                "nearest_ties_fixed_blocks",
                "default_blocks",
                "path_counts",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"\nExperiment 07D completed: {output}")


if __name__ == "__main__":
    main()
