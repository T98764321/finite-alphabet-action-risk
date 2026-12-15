#!/usr/bin/env python3
"""
Experiment 07A
Random nested quaternary successive-refinement codebook.

This is a finite-size construction experiment, NOT an optimality proof.

Outputs:
  results/experiment07A/summary.csv
  results/experiment07A/confusion_matrices.csv
  results/experiment07A/run_metadata.json
  logs/experiment07A.log
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from pathlib import Path

import numpy as np


Q = 4

TARGETS = (0.30, 0.10, 0.02)

A01 = (TARGETS[0] - TARGETS[1]) / (
    1.0 - 4.0 * TARGETS[1] / 3.0
)

A12 = (TARGETS[1] - TARGETS[2]) / (
    1.0 - 4.0 * TARGETS[2] / 3.0
)


def q_matrix(d: float) -> np.ndarray:
    """Four-ary symmetric transition matrix."""
    return (
        (1.0 - 4.0 * d / 3.0) * np.eye(Q)
        + (d / 3.0) * np.ones((Q, Q))
    )


def sample_children(
    parent: np.ndarray,
    transition: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate 'count' child codewords conditional on one parent.

    Output shape: (count, N).
    """
    n = len(parent)
    cdf = np.cumsum(transition, axis=1)

    uniforms = rng.random((count, n))
    thresholds = cdf[parent][None, :, :]

    return np.sum(
        uniforms[:, :, None] > thresholds,
        axis=2,
    ).astype(np.int8)


def generate_nested_codebook(
    n: int,
    m0: int,
    m1: int,
    m2: int,
    seed: int,
):
    """
    Tree:
      base[m0]
      level1[m0, m1]
      level2[m0, m1, m2]

    The child distributions follow the prescribed degradation
    channels Q(A01) and Q(A12).
    """
    rng = np.random.default_rng(seed)

    base = rng.integers(
        0, Q, size=(m0, n), dtype=np.int8
    )

    level1 = np.empty((m0, m1, n), dtype=np.int8)
    level2 = np.empty((m0, m1, m2, n), dtype=np.int8)

    transition01 = q_matrix(A01)
    transition12 = q_matrix(A12)

    for i in range(m0):
        level1[i] = sample_children(
            base[i], transition01, m1, rng
        )

        for j in range(m1):
            level2[i, j] = sample_children(
                level1[i, j], transition12, m2, rng
            )

    return base, level1, level2


def block_distortion(
    source: np.ndarray,
    reconstruction: np.ndarray,
) -> float:
    return float(np.mean(source != reconstruction))


def find_path(source, base, level1, level2, thresholds):
    """
    Vectorized, chunked search over nested codebook paths.

    Priority:
      1. deepest feasible prefix;
      2. level 2: lexicographically minimize (d2, d1, d0, i, j, k);
      3. level 1: lexicographically minimize (d1, d0, i, j);
      4. level 0: lexicographically minimize (d0, i).

    The feasibility constraints are:
      d0 <= T0
      d1 <= T1 and d1 <= d0
      d2 <= T2 and d2 <= d1
    """
    import numpy as np

    source = np.asarray(source)
    base = np.asarray(base)
    level1 = np.asarray(level1)
    level2 = np.asarray(level2)

    t0, t1, t2 = thresholds

    # Base distortion for every base codeword.
    d0 = np.mean(base != source[None, :], axis=1)
    base_ids = np.flatnonzero(d0 <= t0)

    if base_ids.size == 0:
        return None

    # Best feasible Base-only fallback.
    base_order = np.lexsort((base_ids, d0[base_ids]))
    best_base_id = int(base_ids[base_order[0]])
    best_base_d = float(d0[best_base_id])

    # Compute all Base/E1 pair distortions at once.
    d1 = np.mean(
        level1 != source[None, None, :],
        axis=2
    )

    feasible_pairs = (
        (d0[:, None] <= t0)
        & (d1 <= t1)
        & (d1 <= d0[:, None])
    )

    pair_i, pair_j = np.nonzero(feasible_pairs)

    if pair_i.size == 0:
        return {
            "level": 0,
            "base": base[best_base_id].copy(),
            "level1": None,
            "level2": None,
            "distortions": (best_base_d, None, None),
            "indices": (best_base_id, None, None),
        }

    # Best feasible Base+E1 fallback.
    pair_d0 = d0[pair_i]
    pair_d1 = d1[pair_i, pair_j]

    order1 = np.lexsort((
        pair_j,
        pair_i,
        pair_d0,
        pair_d1,
    ))

    best1_pos = int(order1[0])
    best1_i = int(pair_i[best1_pos])
    best1_j = int(pair_j[best1_pos])
    best1_d0 = float(d0[best1_i])
    best1_d1 = float(d1[best1_i, best1_j])

    # Search E2 only for feasible Base/E1 pairs.
    # Chunking bounds temporary memory usage.
    chunk_size = 4096
    best_full_key = None
    best_full_indices = None

    for start in range(0, pair_i.size, chunk_size):
        stop = min(start + chunk_size, pair_i.size)

        ii = pair_i[start:stop]
        jj = pair_j[start:stop]

        d0_chunk = d0[ii]
        d1_chunk = d1[ii, jj]

        # Shape: (number_of_pairs_in_chunk, M2, N)
        candidates = level2[ii, jj, :, :]

        # Shape: (number_of_pairs_in_chunk, M2)
        d2_chunk = np.mean(
            candidates != source[None, None, :],
            axis=2
        )

        feasible2 = (
            (d2_chunk <= t2)
            & (d2_chunk <= d1_chunk[:, None])
        )

        local_rows, local_ks = np.nonzero(feasible2)

        if local_rows.size == 0:
            continue

        local_d2 = d2_chunk[local_rows, local_ks]
        local_d1 = d1_chunk[local_rows]
        local_d0 = d0_chunk[local_rows]
        local_i = ii[local_rows]
        local_j = jj[local_rows]

        # np.lexsort uses the last key as the primary key.
        local_order = np.lexsort((
            local_ks,
            local_j,
            local_i,
            local_d0,
            local_d1,
            local_d2,
        ))

        p = int(local_order[0])

        candidate_key = (
            float(local_d2[p]),
            float(local_d1[p]),
            float(local_d0[p]),
            int(local_i[p]),
            int(local_j[p]),
            int(local_ks[p]),
        )

        if best_full_key is None or candidate_key < best_full_key:
            best_full_key = candidate_key
            best_full_indices = candidate_key[3:]

    if best_full_indices is not None:
        i, j, k = best_full_indices
        return {
            "level": 2,
            "base": base[i].copy(),
            "level1": level1[i, j].copy(),
            "level2": level2[i, j, k].copy(),
            "distortions": (
                float(d0[i]),
                float(d1[i, j]),
                float(np.mean(level2[i, j, k] != source)),
            ),
            "indices": (i, j, k),
        }

    # No complete path: fall back to the best feasible E1 prefix.
    return {
        "level": 1,
        "base": base[best1_i].copy(),
        "level1": level1[best1_i, best1_j].copy(),
        "level2": None,
        "distortions": (best1_d0, best1_d1, None),
        "indices": (best1_i, best1_j, None),
    }

def update_confusion(
    matrix: np.ndarray,
    source: np.ndarray,
    reconstruction: np.ndarray,
):
    for y, yhat in zip(source, reconstruction):
        matrix[int(y), int(yhat)] += 1


def run_one(
    n: int,
    m0: int,
    m1: int,
    m2: int,
    seed: int,
    trials: int,
    slack: float,
):
    codebook_seed = seed
    source_seed = 100000 + seed
    default_label = 0

    base, level1, level2 = generate_nested_codebook(
        n, m0, m1, m2, codebook_seed
    )

    thresholds = tuple(d + slack for d in TARGETS)
    rng = np.random.default_rng(source_seed)

    # Nested prefix success counts.
    prefix_successes = np.zeros(3, dtype=np.int64)

    # Conditional distortion sums, each conditioned on
    # successful availability of that particular prefix.
    conditional_error_sums = np.zeros(3, dtype=np.int64)

    # System distortion sums include every block,
    # including fallback blocks.
    system_error_sums = np.zeros(3, dtype=np.int64)

    # Each layer's confusion matrix includes all source blocks.
    confusion = np.zeros((3, Q, Q), dtype=np.int64)

    for _ in range(trials):
        source = rng.integers(0, Q, size=n, dtype=np.int8)

        result = find_path(
            source, base, level1, level2, thresholds
        )

        if result is None:
            # No base prefix: use the fixed default reconstruction
            # at every layer.
            reconstructions = tuple(
                np.full(n, default_label, dtype=np.int8)
                for _ in range(3)
            )
            level = -1
        else:
            level = result["level"]

            # Base reconstruction is available for every
            # successful prefix.
            rec0 = result["base"]

            # Enhancement failures fall back to the deepest
            # available lower prefix.
            rec1 = (
                result["level1"]
                if level >= 1
                else rec0
            )
            rec2 = (
                result["level2"]
                if level >= 2
                else rec1
            )

            reconstructions = (rec0, rec1, rec2)

            for layer in range(level + 1):
                prefix_successes[layer] += 1

        for layer, reconstruction in enumerate(reconstructions):
            errors = int(np.sum(source != reconstruction))

            system_error_sums[layer] += errors

            # Conditional statistics only use blocks for which
            # this particular prefix was successfully encoded.
            if level >= layer:
                conditional_error_sums[layer] += errors

            update_confusion(
                confusion[layer], source, reconstruction
            )

    success_rates = prefix_successes / trials
    failure_rates = 1.0 - success_rates

    conditional_distortions = np.array([
        conditional_error_sums[k] / (prefix_successes[k] * n)
        if prefix_successes[k] > 0 else float("nan")
        for k in range(3)
    ])

    system_distortions = (
        system_error_sums / (trials * n)
    )

    fixed_lengths = (
        math.ceil(math.log2(m0)),
        math.ceil(math.log2(m1)),
        math.ceil(math.log2(m2)),
    )

    row = {
        "N": n,
        "seed": seed,
        "M0": m0,
        "M1": m1,
        "M2": m2,
        "total_leaf_codewords": m0 * m1 * m2,
        "base_bits": fixed_lengths[0],
        "enhancement1_bits": fixed_lengths[1],
        "enhancement2_bits": fixed_lengths[2],
        "total_index_bits": sum(fixed_lengths),
        "trials": trials,
        "default_label": default_label,

        "S0_successes": int(prefix_successes[0]),
        "S1_successes": int(prefix_successes[1]),
        "S2_successes": int(prefix_successes[2]),

        "S0_success_rate": float(success_rates[0]),
        "S1_success_rate": float(success_rates[1]),
        "S2_success_rate": float(success_rates[2]),

        "S0_failure_rate": float(failure_rates[0]),
        "S1_failure_rate": float(failure_rates[1]),
        "S2_failure_rate": float(failure_rates[2]),

        "slack": slack,
        "threshold_D0": thresholds[0],
        "threshold_D1": thresholds[1],
        "threshold_D2": thresholds[2],

        "D0_conditional": float(conditional_distortions[0]),
        "D1_conditional": float(conditional_distortions[1]),
        "D2_conditional": float(conditional_distortions[2]),

        "D0_system": float(system_distortions[0]),
        "D1_system": float(system_distortions[1]),
        "D2_system": float(system_distortions[2]),

        "nested_success_counts_valid": bool(
            prefix_successes[2]
            <= prefix_successes[1]
            <= prefix_successes[0]
        ),

        "system_distortion_order_valid": bool(
            system_distortions[2]
            <= system_distortions[1] + 1e-12
            <= system_distortions[0] + 1e-12
        ),
    }

    return row, confusion

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--N", type=int, nargs="+",
                        default=[4, 8, 12])
    parser.add_argument("--M0", type=int, default=8)
    parser.add_argument("--M1", type=int, default=8)
    parser.add_argument("--M2", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--slack", type=float, default=None)
    parser.add_argument("--output", type=str,
                        default="results/experiment07A_v2")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    log_path = Path("logs/experiment07A_v2.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    rows = []
    confusion_rows = []

    for n in args.N:
        slack = args.slack if args.slack is not None else 1.0 / n

        for seed in range(args.seeds):
            row, confusion = run_one(
                n=n,
                m0=args.M0,
                m1=args.M1,
                m2=args.M2,
                seed=seed,
                trials=args.trials,
                slack=slack,
            )

            rows.append(row)

            for layer in range(3):
                for y in range(Q):
                    for yhat in range(Q):
                        confusion_rows.append({
                            "N": n,
                            "seed": seed,
                            "layer": layer,
                            "true_label": y,
                            "decoded_label": yhat,
                            "count": int(confusion[layer, y, yhat]),
                        })

            logging.info(json.dumps(row))
            print(json.dumps(row, indent=2))

    summary_path = output / "summary.csv"

    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    confusion_path = output / "confusion_matrices.csv"

    with confusion_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(confusion_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(confusion_rows)

    metadata = {
        "experiment": "07A-V2",
        "description": "Nested-prefix distortion-constrained quaternary codebook with fallback",
        "targets": TARGETS,
        "a01": A01,
        "a12": A12,
        "N": args.N,
        "M0": args.M0,
        "M1": args.M1,
        "M2": args.M2,
        "seeds": args.seeds,
        "trials_per_seed": args.trials,
        "search": "exhaustive first-feasible nested path",
        "slack_rule": "1/N unless explicitly overridden",
        "note": (
            "Conditional distortions are measured only on "
            "successful encodings. Unconditional distortion "
            "currently excludes failed blocks and is therefore "
            "not a fallback-control risk estimate."
        ),
    }

    with (output / "run_metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    print("\nExperiment 07A completed.")
    print(f"Summary: {summary_path}")
    print(f"Confusions: {confusion_path}")
    print(f"Metadata: {output / 'run_metadata.json'}")
    print(f"Log: {log_path}")


if __name__ == "__main__":
    main()
