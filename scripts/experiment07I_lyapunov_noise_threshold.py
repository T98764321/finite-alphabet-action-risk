#!/usr/bin/env python3
"""07I: paired Lyapunov-coupling noise-threshold evaluation."""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import experiment07H_joint_capacity_control as h

OUTPUT = ROOT / "results/experiment07I_lyapunov_noise_threshold"
BASELINE_CSV = (
    ROOT
    / "results/experiment07H_joint_capacity_control_recovery01"
    / "joint_capacity_control_seed_results.csv"
)

SIGMAS = (0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.15)
ANCHOR = 0.005
ATOL = 1e-12

METRICS = (
    "qG", "eta", "q", "pL", "pC",
    "semantic_error_rate", "D2_system", "bits_per_symbol",
)

COUNT_FIELDS = (
    "E_L_given_EG_count", "E_G_count", "E_H_count",
    "E_S_count", "lyapunov_failures", "capture_failures",
    "semantic_errors",
)


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def json_safe(x):
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def key_of(r):
    return (
        int(r["seed"]), r["config"], r["protocol"],
        float(r["control_noise_sigma_y"]),
        float(r["q0"]), float(r["q1"]), float(r["q2"]),
    )


def as_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def same_value(a, b):
    try:
        x, y = float(a), float(b)
        if math.isnan(x) and math.isnan(y):
            return True
        return math.isclose(x, y, rel_tol=0.0, abs_tol=ATOL)
    except (TypeError, ValueError):
        return str(a) == str(b)


def load_and_check_baseline():
    rows = read_csv(BASELINE_CSV)
    expected = 26250
    keys = [key_of(r) for r in rows]

    assert len(rows) == expected, (len(rows), expected)
    assert len(set(keys)) == expected, "Duplicate 07H keys"
    assert {float(r["control_noise_sigma_y"]) for r in rows} == {
        0.0, ANCHOR
    }
    assert {int(r["seed"]) for r in rows} == set(h.SEEDS)
    assert {r["config"] for r in rows} == set(h.CONFIGS)
    assert {r["protocol"] for r in rows} == set(h.PROTOCOLS)

    return {key_of(r): r for r in rows}


def build_seed_inputs(seed, e4):
    n = int(e4["N"])
    trials = int(e4["trials"])

    source_rng = np.random.default_rng(100000 + seed)
    sources = source_rng.integers(
        0, h.exp.Q, size=(trials, n), dtype=np.int8
    )

    channel_rng = np.random.default_rng(700000 + seed)
    uniforms = channel_rng.random((trials, 3))

    H, B, centers, actions = h.g2.control_geometry()
    state_rng = np.random.default_rng(900000 + 1000 * n + seed)
    states = h.g2.sample_states(sources, centers, state_rng)

    return (
        n, trials, sources, uniforms, states,
        (H, B, centers, actions),
    )


def build_paired_noises(seed, n, states):
    # Exact 07H sigma=0.005 realization is the common-random-number anchor.
    anchor_noise = h.generate_noise(seed, n, ANCHOR, states)
    z = anchor_noise / ANCHOR

    noises = {}
    for sigma in SIGMAS:
        if sigma == 0.0:
            noises[sigma] = np.zeros_like(states)
        elif sigma == ANCHOR:
            noises[sigma] = anchor_noise
        else:
            noises[sigma] = sigma * z

    return noises, z


def compare_07h(seed_rows, baseline):
    fields = [
        f for f in next(iter(baseline.values())).keys()
        if f != "control_noise_sigma_y"
    ]
    result = {
        "sigma_0_rows_compared": 0,
        "sigma_005_rows_compared": 0,
        "all_fields_match": True,
        "mismatches": [],
    }

    for row in seed_rows:
        sigma = float(row["control_noise_sigma_y"])
        if sigma not in (0.0, ANCHOR):
            continue

        k = key_of(row)
        old = baseline.get(k)
        if old is None:
            raise AssertionError(f"Missing 07H baseline key: {k}")

        if sigma == 0.0:
            result["sigma_0_rows_compared"] += 1
        else:
            result["sigma_005_rows_compared"] += 1

        for field in fields:
            if field not in row or not same_value(row[field], old[field]):
                result["all_fields_match"] = False
                if len(result["mismatches"]) < 20:
                    result["mismatches"].append({
                        "key": list(k),
                        "field": field,
                        "07I": row.get(field),
                        "07H": old.get(field),
                    })

    if result["sigma_0_rows_compared"] != 13125:
        raise AssertionError("Wrong number of sigma=0 baseline comparisons")
    if result["sigma_005_rows_compared"] != 13125:
        raise AssertionError("Wrong number of sigma=0.005 comparisons")
    if not result["all_fields_match"]:
        raise AssertionError(
            "07I baseline mismatch: " + repr(result["mismatches"])
        )

    return result


def build_paired_differences(rows):
    groups = defaultdict(dict)

    for r in rows:
        k = (
            int(r["seed"]), r["config"], r["protocol"],
            float(r["q0"]), float(r["q1"]), float(r["q2"]),
        )
        groups[k][float(r["control_noise_sigma_y"])] = r

    out = []
    for k, path in sorted(groups.items()):
        assert set(path) == set(SIGMAS), k

        for low, high in zip(SIGMAS[:-1], SIGMAS[1:]):
            a, b = path[low], path[high]
            row = {
                "seed": k[0], "config": k[1], "protocol": k[2],
                "q0": k[3], "q1": k[4], "q2": k[5],
                "sigma_low": low, "sigma_high": high,
            }

            for metric in METRICS:
                x, y = as_float(a[metric]), as_float(b[metric])
                row["delta_" + metric] = (
                    y - x if math.isfinite(x) and math.isfinite(y)
                    else float("nan")
                )

            for field in COUNT_FIELDS:
                row["delta_" + field] = (
                    int(b[field]) - int(a[field])
                )

            out.append(row)

    return out


def build_threshold_breakdown(rows):
    groups = defaultdict(dict)

    for r in rows:
        k = (
            int(r["seed"]), r["config"], r["protocol"],
            float(r["q0"]), float(r["q1"]), float(r["q2"]),
        )
        groups[k][float(r["control_noise_sigma_y"])] = r

    out = []
    for k, path in sorted(groups.items()):
        first_breakdown = None
        first_undefined = None
        defined_qg = []

        for sigma in SIGMAS:
            r = path[sigma]
            eg = int(r["E_G_count"])
            elg = int(r["E_L_given_EG_count"])

            if eg == 0:
                if first_undefined is None:
                    first_undefined = sigma
            else:
                qg = elg / eg
                defined_qg.append(qg)
                if elg < eg and first_breakdown is None:
                    first_breakdown = sigma

        if first_breakdown is not None:
            status = "observed_qG_breakdown"
        elif first_undefined is not None:
            status = "EG_undefined_at_some_level"
        else:
            status = "no_breakdown_observed_on_grid"

        out.append({
            "seed": k[0], "config": k[1], "protocol": k[2],
            "q0": k[3], "q1": k[4], "q2": k[5],
            "first_observed_qG_below_1_sigma": (
                first_breakdown if first_breakdown is not None else ""
            ),
            "first_EG_zero_sigma": (
                first_undefined if first_undefined is not None else ""
            ),
            "grid_status": status,
            "minimum_defined_qG_on_grid": (
                min(defined_qg) if defined_qg else float("nan")
            ),
            "defined_sigma_levels": len(defined_qg),
            "EG_zero_sigma_levels": len(SIGMAS) - len(defined_qg),
        })

    return out


def build_five_seed_threshold_summary(breakdown_rows):
    groups = defaultdict(list)
    for r in breakdown_rows:
        k = (
            r["config"], r["protocol"],
            float(r["q0"]), float(r["q1"]), float(r["q2"]),
        )
        groups[k].append(r)

    out = []
    for k, rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: int(r["seed"]))
        firsts = [
            (
                float(r["first_observed_qG_below_1_sigma"])
                if r["first_observed_qG_below_1_sigma"] != ""
                else None
            )
            for r in rows
        ]
        observed = [x for x in firsts if x is not None]

        out.append({
            "config": k[0], "protocol": k[1],
            "q0": k[2], "q1": k[3], "q2": k[4],
            "independent_seeds": len(rows),
            "seeds_with_observed_breakdown": len(observed),
            "seeds_without_observed_breakdown": len(rows) - len(observed),
            "mean_first_breakdown_sigma_among_observed": (
                float(np.mean(observed)) if observed else float("nan")
            ),
            "first_breakdown_sigma_by_seed": json.dumps(
                firsts, separators=(",", ":")
            ),
        })

    return out


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT}"
        )
    if not BASELINE_CSV.is_file():
        raise FileNotFoundError(BASELINE_CSV)

    baseline = load_and_check_baseline()
    e4_records = h.load_e4_records()
    erasure_grid = h.make_erasure_grid()
    assert len(erasure_grid) == 125

    expected = (
        len(h.CONFIGS) * len(h.PROTOCOLS) * len(erasure_grid)
        * len(h.SEEDS) * len(SIGMAS)
    )
    assert expected == 91875

    seed_rows = []
    noise_audits = []

    for seed in h.SEEDS:
        e4 = e4_records[seed]
        n, trials, sources, uniforms, states, geometry = build_seed_inputs(
            seed, e4
        )
        noises, z = build_paired_noises(seed, n, states)
        codebooks = h.build_capacity_codebooks(e4)

        noise_audits.append({
            "seed": seed,
            "standardized_noise_shape": list(z.shape),
            "standardized_noise_mean": float(np.mean(z)),
            "standardized_noise_sd": float(np.std(z, ddof=1)),
            "sigma_empirical_sd": {
                str(s): float(np.std(noises[s], ddof=1))
                for s in SIGMAS
            },
        })

        for config in h.CONFIGS:
            data = h.build_config_data(
                e4=e4,
                config_name=config,
                codebooks=codebooks[config],
                sources=sources,
                uniforms=uniforms,
                states=states,
                geometry=geometry,
            )
            costs = h.communication_costs(data, e4)

            for sigma in SIGMAS:
                noise = noises[sigma]

                for q0, q1, q2 in erasure_grid:
                    for protocol in h.PROTOCOLS:
                        decoded = h.effective_reconstruction(
                            data, protocol, q0, q1, q2
                        )
                        metrics = h.control_metrics(data, decoded, noise)

                        row = {
                            "seed": seed,
                            "N": n,
                            "trials": trials,
                            "config": config,
                            "M0": data["M0"],
                            "M1": data["M1"],
                            "M2": data["M2"],
                            "protocol": protocol,
                            "control_noise_sigma_y": sigma,
                            "q0": q0, "q1": q1, "q2": q2,
                            "b0": costs["b0"],
                            "b1": costs["b1"],
                            "b2": costs["b2"],
                            "index_bits": costs["index_bits"][protocol],
                            "control_bits": costs["control_bits"][protocol],
                            "total_bits": costs["total_bits"][protocol],
                            "bits_per_block": costs["bits_per_block"][protocol],
                            "bits_per_symbol": costs["bits_per_symbol"][protocol],
                            "path_default": data["path_counts"]["default"],
                            "path_base_only": data["path_counts"]["base_only"],
                            "path_level1_prefix": data["path_counts"]["level1_prefix"],
                            "path_full_level2": data["path_counts"]["full_level2"],
                        }
                        row.update(metrics)
                        seed_rows.append(row)

        count = sum(int(r["seed"]) == seed for r in seed_rows)
        expected_per_seed = (
            len(h.CONFIGS) * len(h.PROTOCOLS)
            * len(erasure_grid) * len(SIGMAS)
        )
        assert count == expected_per_seed, (seed, count)
        print(
            f"[07I] completed seed={seed}; rows={len(seed_rows)}",
            flush=True,
        )

    assert len(seed_rows) == expected
    keys = [key_of(r) for r in seed_rows]
    assert len(set(keys)) == expected, "Duplicate 07I record keys"

    # Exact comparison with frozen 07H at sigma=0 and sigma=0.005.
    baseline_comparison = compare_07h(seed_rows, baseline)

    # Preserve 07H seed-level summary/inference implementation.
    summary_rows = h.summarize_seed_rows(seed_rows)
    paired_rows = build_paired_differences(seed_rows)
    breakdown_rows = build_threshold_breakdown(seed_rows)
    threshold_summary = build_five_seed_threshold_summary(breakdown_rows)

    assert len(summary_rows) == 18375
    assert len(paired_rows) == 78750
    assert len(breakdown_rows) == 13125
    assert len(threshold_summary) == 2625

    # Raw-count consistency and undefined qG checks.
    eg_zero = 0
    qg_below_one = 0
    zero_noise_count = 0

    for r in seed_rows:
        eg = int(r["E_G_count"])
        elg = int(r["E_L_given_EG_count"])
        assert 0 <= elg <= eg

        if eg == 0:
            eg_zero += 1
            assert math.isnan(as_float(r["qG"])), (
                "qG must be undefined when E_G_count=0"
            )
        else:
            assert math.isclose(
                as_float(r["qG"]), elg / eg,
                rel_tol=0.0, abs_tol=ATOL,
            )
            if elg < eg:
                qg_below_one += 1

        if float(r["control_noise_sigma_y"]) == 0.0:
            zero_noise_count += 1
            assert int(r["lyapunov_failures"]) == int(
                r["E_G_count"]
            )
            assert int(r["capture_failures"]) == int(r["semantic_errors"])

    # Write only after all computational and baseline checks pass.
    OUTPUT.mkdir(parents=True, exist_ok=False)

    write_csv(OUTPUT / "noise_threshold_seed_results.csv", seed_rows)
    write_csv(OUTPUT / "noise_threshold_summary.csv", summary_rows)
    write_csv(
        OUTPUT / "noise_threshold_paired_differences.csv", paired_rows
    )
    write_csv(
        OUTPUT / "noise_threshold_breakdown.csv", breakdown_rows
    )
    write_csv(
        OUTPUT / "noise_threshold_breakdown_seed_summary.csv",
        threshold_summary,
    )

    audit = {
        "experiment": "07I",
        "title": "Lyapunov Coupling Noise-Threshold Evaluation",
        "source_07H_script": str(
            ROOT / "scripts/experiment07H_joint_capacity_control.py"
        ),
        "source_07H_baseline_csv": str(BASELINE_CSV),
        "output_directory": str(OUTPUT),
        "N": 12,
        "seeds": list(h.SEEDS),
        "trials_per_seed": 2000,
        "capacity_configurations": list(h.CONFIGS),
        "protocols": list(h.PROTOCOLS),
        "erasure_triples": len(erasure_grid),
        "sigma_y_grid": list(SIGMAS),
        "noise_pairing": {
            "method": "common standardized Gaussian direction",
            "anchor_sigma_y": ANCHOR,
            "anchor": "exact 07H sigma=0.005 realization",
            "formula": "xi_sigma = sigma * xi_0.005_07H / 0.005",
            "sigma_0.005_uses_original_noise_array": True,
            "sigma_0_is_exact_zero": True,
        },
        "counts": {
            "seed_rows": len(seed_rows),
            "summary_rows": len(summary_rows),
            "paired_adjacent_sigma_rows": len(paired_rows),
            "threshold_breakdown_rows": len(breakdown_rows),
            "five_seed_threshold_rows": len(threshold_summary),
        },
        "07H_baseline_comparison": baseline_comparison,
        "seed_level_inference": {
            "independent_units": "five codebook/source seeds",
            "degrees_of_freedom": 4,
            "critical_t_95_two_sided": h.T_CRIT_DF4,
            "symbol_level_iid_inference": False,
            "125_erasure_triples": "repeated measures within each seed",
        },
        "event_definitions": {
            "E_S": "effective_action != true_label",
            "E_H": "true_label > 0 and effective_action == 0 and E_S",
            "E_G": "E_S and not E_H",
            "E_L": "V(y_plus) > 0.7*V(y) + 0.15",
            "qG": "count(E_L intersect E_G)/count(E_G), undefined if E_G=0",
        },
        "threshold_definition": {
            "breakdown": "first tested sigma with E_G_count>0 and E_L_given_EG_count<E_G_count",
            "undefined": "E_G_count=0; not classified as success or breakdown",
            "no_breakdown": "no qG<1 observed on this finite tested grid",
            "interpretation": "empirical finite-sample threshold, not a universal theorem",
        },
        "raw_count_audit": {
            "EG_zero_cells": eg_zero,
            "qG_below_one_cells": qg_below_one,
            "zero_noise_cells_checked": zero_noise_count,
            "qG_matches_raw_counts": True,
            "qG_undefined_when_EG_zero": True,
            "zero_noise_EL_equals_EG": True,
            "zero_noise_capture_equals_semantic_error": True,
        },
        "checks": {
            "07H_baseline_rows": 26250,
            "07H_baseline_unique_keys": 26250,
            "07I_expected_rows": 91875,
            "07I_actual_rows": len(seed_rows),
            "07I_unique_keys": len(set(keys)),
            "sigma_0_exact_07H_match": (
                baseline_comparison["sigma_0_rows_compared"] == 13125
            ),
            "sigma_005_exact_07H_match": (
                baseline_comparison["sigma_005_rows_compared"] == 13125
            ),
            "all_anchor_fields_match": baseline_comparison["all_fields_match"],
        },
        "noise_seed_audits": noise_audits,
        "limitations": [
            "The state distribution is the 07G2 within-region sampling design, not a worst-case state-space proof.",
            "The Gaussian perturbation is a y-space control-noise stress test, not a packet-erasure model.",
            "Five seeds provide limited seed-level uncertainty resolution.",
            "The 125 erasure triples are repeated conditions within each seed, not independent replicates.",
            "The first observed breakdown is restricted to the finite tested sigma grid.",
            "The noise sweep does not establish an operational communication rate.",
        ],
    }

    (OUTPUT / "audit.json").write_text(
        json.dumps(json_safe(audit), indent=2, sort_keys=True)
    )

    print()
    print("========== 07I COMPLETE ==========")
    print("Output:", OUTPUT)
    print("Seed rows:", len(seed_rows))
    print("Summary rows:", len(summary_rows))
    print("Paired differences:", len(paired_rows))
    print("Threshold rows:", len(breakdown_rows))
    print("EG=0 cells:", eg_zero)
    print("qG<1 cells:", qg_below_one)
    print("07H sigma=0 and sigma=0.005 anchors match exactly.")
    print("All assertions passed.")


if __name__ == "__main__":
    main()
