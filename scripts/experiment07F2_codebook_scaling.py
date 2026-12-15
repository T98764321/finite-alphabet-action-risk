#!/usr/bin/env python3
"""07F-2: nested codebook scaling audit, paired on identical source blocks."""

import csv
import math
from pathlib import Path

import numpy as np
import experiment07A_nested_codebook_v2 as exp


N = 12
M0, M1, M2 = 210, 431, 44
FACTORS = (2, 4)
SEEDS = range(5)
TRIALS = 2000
OUTPUT = Path("results/experiment07F2_codebook_scaling")


def build_max_variant(base, level1, level2, branch, seed):
    """Build a nested 4x variant while preserving the entire baseline tree."""
    rng = np.random.default_rng(900000 + 1000 * seed + branch)
    t01 = exp.q_matrix(exp.A01)
    t12 = exp.q_matrix(exp.A12)

    if branch == 0:  # Expand Base; generate complete descendants for new parents.
        extra = 3 * M0
        new_base = rng.integers(0, exp.Q, size=(extra, N), dtype=np.int8)
        b = np.concatenate((base, new_base), axis=0)

        l1 = np.empty((4 * M0, M1, N), dtype=np.int8)
        l1[:M0] = level1
        l2 = np.empty((4 * M0, M1, M2, N), dtype=np.int8)
        l2[:M0] = level2

        for i in range(M0, 4 * M0):
            l1[i] = exp.sample_children(b[i], t01, M1, rng)
            for j in range(M1):
                l2[i, j] = exp.sample_children(l1[i, j], t12, M2, rng)
        return b, l1, l2

    if branch == 1:  # Expand E1 under every existing Base parent.
        extra = 3 * M1
        b = base
        l1 = np.empty((M0, 4 * M1, N), dtype=np.int8)
        l1[:, :M1] = level1
        l2 = np.empty((M0, 4 * M1, M2, N), dtype=np.int8)
        l2[:, :M1] = level2

        for i in range(M0):
            children = exp.sample_children(b[i], t01, extra, rng)
            l1[i, M1:] = children
            for j in range(extra):
                l2[i, M1 + j] = exp.sample_children(
                    children[j], t12, M2, rng
                )
        return b, l1, l2

    # Expand E2 under every existing Base/E1 parent.
    extra = 3 * M2
    b, l1 = base, level1
    l2 = np.empty((M0, M1, 4 * M2, N), dtype=np.int8)
    l2[:, :, :M2] = level2

    for i in range(M0):
        for j in range(M1):
            l2[i, j, M2:] = exp.sample_children(
                l1[i, j], t12, extra, rng
            )
    return b, l1, l2


def evaluate(config, seed, sources, codebook):
    b, l1, l2 = codebook
    m0, m1, m2 = len(b), l1.shape[1], l2.shape[2]
    thresholds = tuple(d + 1.0 / N for d in exp.TARGETS)

    success = np.zeros(3, dtype=np.int64)
    conditional_errors = np.zeros(3, dtype=np.int64)
    system_errors = np.zeros(3, dtype=np.int64)
    paths = {"default": 0, "base_only": 0, "level1": 0, "full": 0}

    for source in sources:
        result = exp.find_path(source, b, l1, l2, thresholds)

        if result is None:
            paths["default"] += 1
            # P2: choose nearest Base only if strictly better than zero.
            zero = np.zeros(N, dtype=np.int8)
            distances = np.mean(b != source[None, :], axis=1)
            nearest = b[int(np.argmin(distances))]
            rec0 = nearest if np.sum(source != nearest) < np.sum(source != zero) else zero
            recs = (rec0, rec0, rec0)
            level = -1
        else:
            level = int(result["level"])
            paths[("base_only", "level1", "full")[level]] += 1
            rec0 = result["base"]
            rec1 = result["level1"] if level >= 1 else rec0
            rec2 = result["level2"] if level >= 2 else rec1
            recs = (rec0, rec1, rec2)

            for k in range(level + 1):
                success[k] += 1
                conditional_errors[k] += int(np.sum(source != recs[k]))

        for k in range(3):
            system_errors[k] += int(np.sum(source != recs[k]))

    rates = success / len(sources)
    cond_d = [
        conditional_errors[k] / (success[k] * N) if success[k] else float("nan")
        for k in range(3)
    ]
    sys_d = system_errors / (len(sources) * N)

    bits0, bits1, bits2 = math.ceil(math.log2(m0)), math.ceil(math.log2(m1)), math.ceil(math.log2(m2))
    control_bits = 2 * len(sources)
    index_bits = bits0 * len(sources) + bits1 * success[1] + bits2 * success[2]

    return {
        "config": config, "seed": seed, "N": N, "trials": len(sources),
        "M0": m0, "M1": m1, "M2": m2,
        "S0_success_rate": rates[0], "S1_success_rate": rates[1],
        "S2_success_rate": rates[2],
        "S0_conditional_D": cond_d[0], "S1_conditional_D": cond_d[1],
        "S2_conditional_D": cond_d[2],
        "D0_system": sys_d[0], "D1_system": sys_d[1], "D2_system": sys_d[2],
        "default_rate": paths["default"] / len(sources),
        "base_only_rate": paths["base_only"] / len(sources),
        "level1_rate": paths["level1"] / len(sources),
        "full_rate": paths["full"] / len(sources),
        "fallback_below_full_rate": 1.0 - rates[2],
        "control_bits": control_bits, "index_bits": int(index_bits),
        "total_bits": int(control_bits + index_bits),
        "bits_per_symbol": (control_bits + index_bits) / (len(sources) * N),
        "pC": "NA_no_physical_action_mapping",
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    OUTPUT.mkdir(parents=True)

    rows = []
    for seed in SEEDS:
        base, level1, level2 = exp.generate_nested_codebook(
            N, M0, M1, M2, seed
        )
        source_rng = np.random.default_rng(100000 + seed)
        sources = source_rng.integers(
            0, exp.Q, size=(TRIALS, N), dtype=np.int8
        )

        rows.append(evaluate("Baseline", seed, sources, (base, level1, level2)))

        for branch, name in ((0, "Base"), (1, "E1"), (2, "E2")):
            max_tree = build_max_variant(
                base, level1, level2, branch, seed
            )
            for factor in FACTORS:
                if branch == 0:
                    tree = (
                        max_tree[0][:factor*M0],
                        max_tree[1][:factor*M0],
                        max_tree[2][:factor*M0],
                    )
                elif branch == 1:
                    tree = (
                        base,
                        max_tree[1][:, :factor*M1],
                        max_tree[2][:, :factor*M1],
                    )
                else:
                    tree = (
                        base, level1,
                        max_tree[2][:, :, :factor*M2],
                    )

                rows.append(evaluate(
                    f"{name}-{factor}x", seed, sources, tree
                ))

            del max_tree

        print(f"Completed seed {seed + 1}/{len(SEEDS)}")

    fields = list(rows[0].keys())
    with (OUTPUT / "paired_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # Seed-paired differences against baseline, retaining every seed.
    lookup = {(r["config"], r["seed"]): r for r in rows}
    comparison_fields = [
        "config", "seed", "delta_S0", "delta_S1", "delta_S2",
        "delta_D2_system", "delta_bits_per_symbol",
    ]
    with (OUTPUT / "paired_differences.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=comparison_fields)
        writer.writeheader()
        for r in rows:
            if r["config"] == "Baseline":
                continue
            base_row = lookup[("Baseline", r["seed"])]
            writer.writerow({
                "config": r["config"], "seed": r["seed"],
                "delta_S0": r["S0_success_rate"] - base_row["S0_success_rate"],
                "delta_S1": r["S1_success_rate"] - base_row["S1_success_rate"],
                "delta_S2": r["S2_success_rate"] - base_row["S2_success_rate"],
                "delta_D2_system": r["D2_system"] - base_row["D2_system"],
                "delta_bits_per_symbol": r["bits_per_symbol"] - base_row["bits_per_symbol"],
            })

    print(f"07F-2 complete: {OUTPUT}")


if __name__ == "__main__":
    main()
