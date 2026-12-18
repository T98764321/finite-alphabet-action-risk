#!/usr/bin/env python3
"""Experiment 07F-1: independent layered packet-erasure audit."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import experiment07A_nested_codebook_v2 as exp

E4_PATH = ROOT / "results/experiment07E4_joint_rate_distortion/joint_rate_distortion.json"
D_PATHS = {
    4: ROOT / "results/experiment07D_N4/comparison.json",
    8: ROOT / "results/experiment07D_N8/comparison.json",
    12: ROOT / "results/experiment07D_N12/comparison.json",
}
OUTPUT = ROOT / "results/experiment07F1_layered_erasure_audit"

PROTOCOLS = ("P0", "P1", "P2")
Q_VALUES = (0.0, 0.01, 0.05, 0.10, 0.20)
ATOL = 1e-12


def mean_distortion(source, reconstruction):
    return float(np.mean(source != reconstruction))


def build_seed_data(e4, drow):
    """Rebuild exact 07E paths and protocol-specific fallback reconstructions."""
    n = int(e4["N"])
    seed = int(e4["seed"])
    trials = int(e4["trials"])
    m0, m1, m2 = int(e4["M0"]), int(e4["M1"]), int(e4["M2"])

    base, level1, level2 = exp.generate_nested_codebook(
        n, m0, m1, m2, seed
    )

    thresholds = tuple(
        d + 1.0 / n for d in exp.TARGETS
    )

    source_rng = np.random.default_rng(100000 + seed)
    sources = source_rng.integers(
        0, exp.Q, size=(trials, n), dtype=np.int8
    )

    # Three reconstruction stages for each protocol.
    base_rec = {
        p: np.empty((trials, n), dtype=np.int8)
        for p in PROTOCOLS
    }
    e1_rec = {
        p: np.empty((trials, n), dtype=np.int8)
        for p in PROTOCOLS
    }
    e2_rec = {
        p: np.empty((trials, n), dtype=np.int8)
        for p in PROTOCOLS
    }

    statuses = np.zeros(trials, dtype=np.int8)
    path_counts = {
        "default": 0,
        "base_only": 0,
        "level1_prefix": 0,
        "full_level2": 0,
    }

    zero = np.zeros(n, dtype=np.int8)

    for t, source in enumerate(sources):
        result = exp.find_path(
            source, base, level1, level2, thresholds
        )

        if result is None:
            statuses[t] = 0
            path_counts["default"] += 1

            distances = np.mean(
                base != source[None, :], axis=1
            )
            nearest_id = int(np.argmin(distances))
            nearest = base[nearest_id]

            fixed_errors = int(np.sum(source != zero))
            nearest_errors = int(np.sum(source != nearest))

            # P2 uses nearest only when strictly better.
            best = nearest if nearest_errors < fixed_errors else zero

            recs = {
                "P0": zero,
                "P1": nearest,
                "P2": best,
            }

            for p in PROTOCOLS:
                base_rec[p][t] = recs[p]
                e1_rec[p][t] = recs[p]
                e2_rec[p][t] = recs[p]

        else:
            level = int(result["level"])
            statuses[t] = level + 1

            if level == 0:
                path_counts["base_only"] += 1
            elif level == 1:
                path_counts["level1_prefix"] += 1
            elif level == 2:
                path_counts["full_level2"] += 1
            else:
                raise AssertionError(f"Invalid path level: {level}")

            rec0 = result["base"]
            rec1 = result["level1"] if level >= 1 else rec0
            rec2 = result["level2"] if level >= 2 else rec1

            for p in PROTOCOLS:
                base_rec[p][t] = rec0
                e1_rec[p][t] = rec1
                e2_rec[p][t] = rec2

    assert sum(path_counts.values()) == trials
    assert path_counts == e4["path_counts"], (
        f"N={n}, seed={seed}: path-count mismatch"
    )

    # Reproduce the frozen 07E4 no-erasure distortions.
    no_erasure = {}
    for p in PROTOCOLS:
        no_erasure[p] = [
            mean_distortion(sources, base_rec[p]),
            mean_distortion(sources, e1_rec[p]),
            mean_distortion(sources, e2_rec[p]),
        ]

        assert np.allclose(
            no_erasure[p],
            e4["distortions"][p],
            rtol=0,
            atol=ATOL,
        ), f"N={n}, seed={seed}, {p}: 07E4 baseline mismatch"

    # 07D cross-check: P0/P1/P2 no-erasure distortions.
    d_expected = {
        "P0": drow["baseline_system_distortion"],
        "P1": drow["nearest_base_system_distortion"],
        "P2": drow["best_of_two_system_distortion"],
    }
    for p in PROTOCOLS:
        assert np.allclose(
            no_erasure[p], d_expected[p], rtol=0, atol=ATOL
        ), f"N={n}, seed={seed}, {p}: 07D mismatch"

    return {
        "N": n,
        "seed": seed,
        "trials": trials,
        "sources": sources,
        "statuses": statuses,
        "path_counts": path_counts,
        "base_rec": base_rec,
        "e1_rec": e1_rec,
        "e2_rec": e2_rec,
        "no_erasure": no_erasure,
        "e4": e4,
    }


def theoretical_distortions(data, protocol, q0, q1, q2):
    """Exact finite-sample expectation under independent packet erasures."""
    sources = data["sources"]
    base = data["base_rec"][protocol]
    e1 = data["e1_rec"][protocol]
    e2 = data["e2_rec"][protocol]

    default = np.zeros_like(sources)
    d_default = mean_distortion(sources, default)

    d_base = np.array([
        mean_distortion(sources, base)
    ])

    d_e1 = np.array([
        mean_distortion(sources, e1)
    ])

    d_e2 = np.array([
        mean_distortion(sources, e2)
    ])

    d0 = q0 * d_default + (1 - q0) * d_base[0]

    d1 = (
        q0 * d_default
        + (1 - q0) * (
            q1 * d_base[0]
            + (1 - q1) * d_e1[0]
        )
    )

    d2 = (
        q0 * d_default
        + (1 - q0) * (
            q1 * d_base[0]
            + (1 - q1) * (
                q2 * d_e1[0]
                + (1 - q2) * d_e2[0]
            )
        )
    )

    return np.array([d0, d1, d2]), d_default


def simulate_erasure(data, protocol, q0, q1, q2, uniforms):
    """Simulate the actual receiver with prefix fallback."""
    sources = data["sources"]
    statuses = data["statuses"]

    base = data["base_rec"][protocol]
    e1 = data["e1_rec"][protocol]
    e2 = data["e2_rec"][protocol]

    erased = uniforms < np.array([q0, q1, q2])[None, :]
    base_ok = ~erased[:, 0]
    e1_ok = ~erased[:, 1]
    e2_ok = ~erased[:, 2]

    output = np.zeros(
        (3, len(sources), sources.shape[1]),
        dtype=np.int8
    )

    # Base quality: only Base availability matters.
    output[0] = np.where(
        base_ok[:, None], base, 0
    )

    # Layer 1: E1 is only useful when its prefix exists.
    use_e1 = (
        base_ok
        & (statuses >= 2)
        & e1_ok
    )
    output[1] = np.where(
        base_ok[:, None], base, 0
    )
    output[1, use_e1] = e1[use_e1]

    # Layer 2: require Base, then E1 if it exists,
    # then E2 if the full prefix exists.
    use_e1_for_layer2 = (
        base_ok
        & (statuses >= 2)
        & e1_ok
    )
    use_e2 = (
        use_e1_for_layer2
        & (statuses >= 3)
        & e2_ok
    )

    output[2] = np.where(
        base_ok[:, None], base, 0
    )
    output[2, use_e1_for_layer2] = e1[use_e1_for_layer2]
    output[2, use_e2] = e2[use_e2]

    errors = np.sum(
        output != sources[None, :, :],
        axis=(1, 2),
    )
    return errors / (len(sources) * sources.shape[1])


def communication_accounting(data, protocol):
    """Transmitted bits; packet erasures do not imply retransmissions."""
    e4 = data["e4"]
    return {
        "total_bits": int(e4["total_bits"][protocol]),
        "bits_per_symbol": float(e4["bits_per_symbol"][protocol]),
        "control_bits": int(e4["control_bits"][protocol]),
        "index_bits": int(e4["index_bits"][protocol]),
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing results: {OUTPUT}"
        )

    e4_data = json.loads(E4_PATH.read_text())
    e4_records = e4_data["records"]

    d_data = {
        n: json.loads(path.read_text())
        for n, path in D_PATHS.items()
    }
    d_lookup = {
        (n, row["seed"]): row
        for n, obj in d_data.items()
        for row in obj["rows"]
    }

    OUTPUT.mkdir(parents=True)

    all_rows = []
    summary_rows = []
    seed_audits = []

    for e4 in e4_records:
        n = int(e4["N"])
        seed = int(e4["seed"])
        key = (n, seed)

        assert key in d_lookup
        data = build_seed_data(e4, d_lookup[key])

        trials = data["trials"]
        # Common random numbers across all q combinations.
        channel_rng = np.random.default_rng(700000 + seed)
        uniforms = channel_rng.random((trials, 3))

        # Verify zero-erasure reproduction before channel sweep.
        for p in PROTOCOLS:
            zero_result = simulate_erasure(
                data, p, 0.0, 0.0, 0.0, uniforms
            )
            assert np.allclose(
                zero_result,
                data["no_erasure"][p],
                rtol=0,
                atol=ATOL,
            )

        seed_audits.append({
            "N": n,
            "seed": seed,
            "trials": trials,
            "path_counts_match_07E4": True,
            "no_erasure_matches_07E4": True,
            "no_erasure_matches_07D": True,
        })

        for q0 in Q_VALUES:
            for q1 in Q_VALUES:
                for q2 in Q_VALUES:
                    for p in PROTOCOLS:
                        theory, d_default = theoretical_distortions(
                            data, p, q0, q1, q2
                        )
                        simulated = simulate_erasure(
                            data, p, q0, q1, q2, uniforms
                        )

                        max_error = float(
                            np.max(np.abs(simulated - theory))
                        )

                        comm = communication_accounting(data, p)

                        row = {
                            "N": n,
                            "seed": seed,
                            "trials": trials,
                            "protocol": p,
                            "q0": q0,
                            "q1": q1,
                            "q2": q2,
                            "D_default": d_default,
                            "D0_theory": float(theory[0]),
                            "D1_theory": float(theory[1]),
                            "D2_theory": float(theory[2]),
                            "D0_simulated": float(simulated[0]),
                            "D1_simulated": float(simulated[1]),
                            "D2_simulated": float(simulated[2]),
                            "max_abs_theory_simulation_error": max_error,
                            "total_bits": comm["total_bits"],
                            "control_bits": comm["control_bits"],
                            "index_bits": comm["index_bits"],
                            "bits_per_symbol": comm["bits_per_symbol"],
                            "path_default": data["path_counts"]["default"],
                            "path_base_only": data["path_counts"]["base_only"],
                            "path_level1": data["path_counts"]["level1_prefix"],
                            "path_full": data["path_counts"]["full_level2"],
                        }
                        all_rows.append(row)

    # Paired assertions: P2 is no worse than P0/P1 for every
    # N, seed, and channel-erasure combination.
    lookup = {
        (
            r["N"], r["seed"], r["q0"], r["q1"], r["q2"], r["protocol"]
        ): r
        for r in all_rows
    }

    pair_checks = 0
    for n in (4, 8, 12):
        for seed in range(5):
            for q0 in Q_VALUES:
                for q1 in Q_VALUES:
                    for q2 in Q_VALUES:
                        p0 = lookup[(n, seed, q0, q1, q2, "P0")]
                        p1 = lookup[(n, seed, q0, q1, q2, "P1")]
                        p2 = lookup[(n, seed, q0, q1, q2, "P2")]

                        for layer in range(3):
                            key = f"D{layer}_theory"
                            assert p2[key] <= p0[key] + ATOL
                            assert p2[key] <= p1[key] + ATOL

                            key = f"D{layer}_simulated"
                            assert p2[key] <= p0[key] + ATOL
                            assert p2[key] <= p1[key] + ATOL

                        assert p1["total_bits"] == p2["total_bits"]
                        pair_checks += 1

    # Aggregate mean and sample SD over five seeds.
    group_keys = sorted({
        (r["N"], r["q0"], r["q1"], r["q2"], r["protocol"])
        for r in all_rows
    })

    for n, q0, q1, q2, p in group_keys:
        group = [
            r for r in all_rows
            if (
                r["N"] == n and r["q0"] == q0
                and r["q1"] == q1 and r["q2"] == q2
                and r["protocol"] == p
            )
        ]

        out = {
            "N": n,
            "q0": q0,
            "q1": q1,
            "q2": q2,
            "protocol": p,
            "bits_per_symbol_mean": float(np.mean([
                r["bits_per_symbol"] for r in group
            ])),
        }

        for field in (
            "D0_theory", "D1_theory", "D2_theory",
            "D0_simulated", "D1_simulated", "D2_simulated",
            "max_abs_theory_simulation_error",
        ):
            values = np.array([r[field] for r in group], dtype=float)
            out[field + "_mean"] = float(np.mean(values))
            out[field + "_sd"] = float(np.std(values, ddof=1))

        summary_rows.append(out)

    def write_csv(path, rows):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(rows)

    write_csv(OUTPUT / "erasure_seed_results.csv", all_rows)
    write_csv(OUTPUT / "erasure_summary.csv", summary_rows)

    audit = {
        "experiment": "07F-1",
        "description": (
            "Independent Base/E1/E2 packet erasures with "
            "successive-prefix fallback"
        ),
        "source": str(E4_PATH),
        "seed_runs": len(seed_audits),
        "erasure_probability_grid": list(Q_VALUES),
        "combinations_per_seed_protocol": len(Q_VALUES) ** 3,
        "protocols": list(PROTOCOLS),
        "records": len(all_rows),
        "paired_seed_channel_comparisons": pair_checks,
        "checks": {
            "path_counts_match_07E4": True,
            "no_erasure_reproduces_07E4": True,
            "no_erasure_reproduces_07D": True,
            "P2_theoretical_distortion_no_worse_than_P0_P1": True,
            "P2_simulated_distortion_no_worse_than_P0_P1": True,
            "P1_P2_transmitted_bits_equal": True,
        },
        "seed_audits": seed_audits,
        "theory": {
            "D0": "q0*Ddef + (1-q0)*Dbase0",
            "D1": (
                "q0*Ddef + (1-q0)*"
                "(q1*Dbase1 + (1-q1)*DE1_1)"
            ),
            "D2": (
                "q0*Ddef + (1-q0)*"
                "(q1*Dbase2 + (1-q1)*"
                "(q2*DE1_2 + (1-q2)*DE2_2))"
            ),
        },
        "limitations": [
            "Independent packet erasures are assumed across layers.",
            "Erasures are independent of source blocks and codebook paths.",
            "No retransmission or feedback is modeled.",
            "Transmitted bits are unchanged by packet erasures.",
            "No physical-layer FEC, synchronization loss, or bit-error model is included.",
            "Monte Carlo results use common random numbers across the q grid.",
            "Theoretical values are exact conditional expectations for the empirical finite source-block set.",
        ],
    }

    (OUTPUT / "audit.json").write_text(
        json.dumps(audit, indent=2)
    )

    print("=" * 68)
    print("07F-1 LAYERED PACKET-ERASURE AUDIT")
    print("=" * 68)
    print("Seed runs:", len(seed_audits))
    print("q grid:", Q_VALUES)
    print("Rows:", len(all_rows))
    print("Paired comparisons:", pair_checks)

    for n in (4, 8, 12):
        print(f"\nN={n}")
        for q in (0.0, 0.05, 0.20):
            subset = [
                r for r in summary_rows
                if r["N"] == n
                and r["q0"] == q
                and r["q1"] == q
                and r["q2"] == q
            ]
            print(f"  q0=q1=q2={q:.2f}")
            for r in subset:
                print(
                    f"    {r['protocol']}: "
                    f"rate={r['bits_per_symbol_mean']:.6f}, "
                    f"D=({r['D0_theory_mean']:.6f},"
                    f"{r['D1_theory_mean']:.6f},"
                    f"{r['D2_theory_mean']:.6f}), "
                    f"sim_error="
                    f"{r['max_abs_theory_simulation_error_mean']:.6g}"
                )

    print("\nALL ASSERTIONS PASSED")
    print("Seed results:", OUTPUT / "erasure_seed_results.csv")
    print("Summary:", OUTPUT / "erasure_summary.csv")
    print("Audit:", OUTPUT / "audit.json")


if __name__ == "__main__":
    main()
