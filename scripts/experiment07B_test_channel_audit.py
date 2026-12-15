#!/usr/bin/env python3
"""Experiment 07B: empirical test-channel and selection-bias audit."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

import experiment07A_nested_codebook_v2 as exp


Q = exp.Q
PATH_TYPES = {
    -1: "default",
     0: "base_only",
     1: "level1_prefix",
     2: "full_level2",
}


def add_transition_counts(counts, parent, child):
    """Accumulate parent-symbol x child-symbol transition counts."""
    parent = np.asarray(parent).reshape(-1)
    child = np.asarray(child).reshape(-1)
    np.add.at(counts, (parent, child), 1)


def row_normalize(counts):
    counts = np.asarray(counts, dtype=float)
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(
        counts,
        totals,
        out=np.full_like(counts, np.nan),
        where=totals > 0,
    )


def channel_metrics(counts, target):
    empirical = row_normalize(counts)
    valid = np.isfinite(empirical).all(axis=1)

    if not np.any(valid):
        return {
            "empirical": empirical.tolist(),
            "max_abs_error": None,
            "max_row_tv": None,
            "weighted_tv": None,
            "valid_source_rows": 0,
        }

    differences = np.abs(empirical[valid] - target)
    row_tv = 0.5 * differences.sum(axis=1)

    row_weights = counts.sum(axis=1).astype(float)
    row_weights = row_weights[valid]
    row_weights /= row_weights.sum()

    return {
        "empirical": empirical.tolist(),
        "max_abs_error": float(differences.max()),
        "max_row_tv": float(row_tv.max()),
        "weighted_tv": float(np.sum(row_weights * row_tv)),
        "valid_source_rows": int(valid.sum()),
    }


def confusion_metrics(counts, target):
    return channel_metrics(counts, target)


def matrix_records(seed, matrix_name, counts):
    records = []
    for i in range(Q):
        for j in range(Q):
            records.append({
                "seed": seed,
                "matrix": matrix_name,
                "source_or_parent": i,
                "reconstruction_or_child": j,
                "count": int(counts[i, j]),
            })
    return records


def audit_one(n, m0, m1, m2, seed, trials, slack):
    base, level1, level2 = exp.generate_nested_codebook(
        n, m0, m1, m2, seed
    )

    target01 = exp.q_matrix(exp.A01)
    target12 = exp.q_matrix(exp.A12)
    target_source = [
        exp.q_matrix(d) for d in exp.TARGETS
    ]

    # Audit all generated codebook edges, before encoder selection.
    generated01 = np.zeros((Q, Q), dtype=np.int64)
    generated12 = np.zeros((Q, Q), dtype=np.int64)

    add_transition_counts(
        generated01,
        np.broadcast_to(base[:, None, :], level1.shape),
        level1,
    )
    add_transition_counts(
        generated12,
        np.broadcast_to(level1[:, :, None, :], level2.shape),
        level2,
    )

    # Selected codeword transitions after find_path.
    selected01 = np.zeros((Q, Q), dtype=np.int64)
    selected12 = np.zeros((Q, Q), dtype=np.int64)

    # All-block source/reconstruction confusion matrices.
    all_confusion = np.zeros((3, Q, Q), dtype=np.int64)

    # Confusion matrices separated by actual path/fallback type.
    # Axis order: path type (-1,0,1,2), layer, source, reconstruction.
    path_confusion = np.zeros((4, 3, Q, Q), dtype=np.int64)

    # Only blocks for which that layer's prefix was successfully found.
    conditional_confusion = np.zeros((3, Q, Q), dtype=np.int64)
    conditional_blocks = np.zeros(3, dtype=np.int64)

    path_counts = {key: 0 for key in PATH_TYPES}
    rng = np.random.default_rng(100000 + seed)
    thresholds = tuple(d + slack for d in exp.TARGETS)

    for _ in range(trials):
        source = rng.integers(0, Q, size=n, dtype=np.int8)

        result = exp.find_path(
            source, base, level1, level2, thresholds
        )

        if result is None:
            path_level = -1
            rec0 = np.zeros(n, dtype=np.int8)
            rec1 = rec0
            rec2 = rec0
        else:
            path_level = int(result["level"])
            rec0 = result["base"]

            rec1 = (
                result["level1"]
                if path_level >= 1
                else rec0
            )
            rec2 = (
                result["level2"]
                if path_level >= 2
                else rec1
            )

            if path_level >= 1:
                add_transition_counts(
                    selected01,
                    rec0,
                    rec1,
                )

            if path_level >= 2:
                add_transition_counts(
                    selected12,
                    rec1,
                    rec2,
                )

        path_counts[path_level] += 1
        reconstructions = (rec0, rec1, rec2)
        path_axis = path_level + 1

        for layer, reconstruction in enumerate(reconstructions):
            np.add.at(
                all_confusion[layer],
                (source, reconstruction),
                1,
            )
            np.add.at(
                path_confusion[path_axis, layer],
                (source, reconstruction),
                1,
            )

            if path_level >= layer:
                np.add.at(
                    conditional_confusion[layer],
                    (source, reconstruction),
                    1,
                )
                conditional_blocks[layer] += 1

    generated01_metrics = channel_metrics(generated01, target01)
    generated12_metrics = channel_metrics(generated12, target12)
    selected01_metrics = channel_metrics(selected01, target01)
    selected12_metrics = channel_metrics(selected12, target12)

    all_source_metrics = [
        confusion_metrics(all_confusion[k], target_source[k])
        for k in range(3)
    ]
    conditional_source_metrics = [
        confusion_metrics(conditional_confusion[k], target_source[k])
        for k in range(3)
    ]

    path_names = ["default", "base_only", "level1_prefix", "full_level2"]

    separated_metrics = {}
    for path_axis, path_name in enumerate(path_names):
        separated_metrics[path_name] = [
            confusion_metrics(
                path_confusion[path_axis, layer],
                target_source[layer],
            )
            for layer in range(3)
        ]

    return {
        "N": n,
        "seed": seed,
        "M0": m0,
        "M1": m1,
        "M2": m2,
        "trials": trials,
        "slack": slack,
        "thresholds": thresholds,
        "path_counts": {
            PATH_TYPES[k]: int(v)
            for k, v in path_counts.items()
        },
        "path_success_rates": {
            PATH_TYPES[k]: float(v / trials)
            for k, v in path_counts.items()
        },
        "generated_transitions": {
            "base_to_level1": {
                "counts": generated01.tolist(),
                **generated01_metrics,
            },
            "level1_to_level2": {
                "counts": generated12.tolist(),
                **generated12_metrics,
            },
        },
        "selected_transitions": {
            "base_to_level1": {
                "counts": selected01.tolist(),
                **selected01_metrics,
            },
            "level1_to_level2": {
                "counts": selected12.tolist(),
                **selected12_metrics,
            },
        },
        "source_to_reconstruction": {
            "all_blocks": all_source_metrics,
            "successful_prefix_only": conditional_source_metrics,
            "successful_prefix_block_counts": conditional_blocks.tolist(),
            "by_path_type": separated_metrics,
        },
        "confusion_counts": {
            "all_blocks": all_confusion.tolist(),
            "successful_prefix_only": conditional_confusion.tolist(),
            "by_path_type": path_confusion.tolist(),
        },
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

    if min(args.N, args.M0, args.M1, args.M2,
           args.seeds, args.trials) <= 0:
        parser.error("N, M0, M1, M2, seeds and trials must be positive")

    slack = args.slack if args.slack is not None else 1.0 / args.N
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    results = []
    confusion_rows = []

    for seed in range(args.seeds):
        print(f"Auditing N={args.N}, seed={seed} ...", flush=True)

        result = audit_one(
            args.N, args.M0, args.M1, args.M2,
            seed, args.trials, slack,
        )
        results.append(result)

        for section_name in (
            "generated_transitions",
            "selected_transitions",
        ):
            for matrix_name, item in result[section_name].items():
                counts = np.asarray(item["counts"])
                confusion_rows.extend(
                    matrix_records(seed, f"{section_name}.{matrix_name}", counts)
                )

        for matrix_name, matrices in (
            ("source_all_blocks", result["confusion_counts"]["all_blocks"]),
            ("source_successful_prefix", result["confusion_counts"]["successful_prefix_only"]),
        ):
            for layer, counts in enumerate(matrices):
                confusion_rows.extend(
                    matrix_records(seed, f"{matrix_name}.layer{layer}", np.asarray(counts))
                )

        for path_axis, path_name in enumerate(
            ["default", "base_only", "level1_prefix", "full_level2"]
        ):
            for layer, counts in enumerate(
                result["confusion_counts"]["by_path_type"][path_axis]
            ):
                confusion_rows.extend(
                    matrix_records(
                        seed,
                        f"path.{path_name}.layer{layer}",
                        np.asarray(counts),
                    )
                )

        print(json.dumps({
            "seed": seed,
            "path_counts": result["path_counts"],
            "generated01_max_abs": result["generated_transitions"]["base_to_level1"]["max_abs_error"],
            "generated12_max_abs": result["generated_transitions"]["level1_to_level2"]["max_abs_error"],
            "selected01_max_abs": result["selected_transitions"]["base_to_level1"]["max_abs_error"],
            "selected12_max_abs": result["selected_transitions"]["level1_to_level2"]["max_abs_error"],
        }, indent=2), flush=True)

    metadata = {
        "experiment": "07B",
        "purpose": "Empirical test-channel and encoder-selection-bias audit",
        "source_script": "experiment07A_nested_codebook_v2.py",
        "N": args.N,
        "M0": args.M0,
        "M1": args.M1,
        "M2": args.M2,
        "seeds": args.seeds,
        "trials_per_seed": args.trials,
        "slack": slack,
        "targets": exp.TARGETS,
        "A01": exp.A01,
        "A12": exp.A12,
        "results": results,
    }

    with (output / "audit.json").open("w") as f:
        json.dump(metadata, f, indent=2, allow_nan=True)

    with (output / "matrices.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "seed", "matrix", "source_or_parent",
                "reconstruction_or_child", "count",
            ],
        )
        writer.writeheader()
        writer.writerows(confusion_rows)

    print("\nExperiment 07B audit completed.")
    print(f"JSON: {output / 'audit.json'}")
    print(f"Matrices: {output / 'matrices.csv'}")


if __name__ == "__main__":
    main()
