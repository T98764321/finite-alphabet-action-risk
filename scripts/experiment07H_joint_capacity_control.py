
#!/usr/bin/env python3
"""
Experiment 07H:
Joint capacity-rate-distortion-physical-control evaluation.

This experiment:
  - reuses the exact 07A nested codebook generator;
  - reuses the exact 07F2 capacity-expansion implementation;
  - reuses the 07G2 protocol, erasure, state and control semantics;
  - evaluates all seven capacity configurations;
  - evaluates P0/P1/P2 over the full 125-point erasure grid;
  - evaluates sigma_y in {0, 0.005};
  - reports seed-level uncertainty, not symbol-level iid CIs.

No existing experiment output is overwritten.
"""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import experiment07A_nested_codebook_v2 as exp
import experiment07F2_codebook_scaling as f2
import experiment07G2_full_grid_control_coupling as g2


E4_PATH = (
    ROOT
    / "results/experiment07E4_joint_rate_distortion/"
      "joint_rate_distortion.json"
)

OUTPUT = ROOT / "results/experiment07H_joint_capacity_control_recovery01"

N_EXPECTED = 12
SEEDS = tuple(range(5))
TRIALS_EXPECTED = 2000

PROTOCOLS = ("P0", "P1", "P2")
Q_VALUES = tuple(g2.Q_VALUES)
SIGMAS = tuple(g2.SIGMAS)

FACTORS = (2, 4)

CONFIGS = (
    "Baseline",
    "Base-2x",
    "Base-4x",
    "E1-2x",
    "E1-4x",
    "E2-2x",
    "E2-4x",
)

T_CRIT_DF4 = 2.776445105197798
ATOL = 1e-12


# ------------------------------------------------------------
# General helpers
# ------------------------------------------------------------

def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")

    fields = list(rows[0].keys())

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="raise",
        )
        writer.writeheader()
        writer.writerows(rows)


def json_safe(value):
    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if math.isfinite(value) else None

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    return value


def finite_mean(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if len(x) else np.nan


def finite_sd(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    return (
        float(np.std(x, ddof=1))
        if len(x) > 1
        else np.nan
    )


def seed_interval(values):
    """
    Descriptive t interval using independent seeds as units.
    df = 4 for the planned five-seed design.
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) < 2:
        return np.nan, np.nan, np.nan, np.nan

    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    half = T_CRIT_DF4 * sd / math.sqrt(len(x))

    return mean, sd, mean - half, mean + half


def hamming_distortion(source, reconstruction):
    return float(np.mean(source != reconstruction))


def make_erasure_grid():
    return [
        (q0, q1, q2)
        for q0 in Q_VALUES
        for q1 in Q_VALUES
        for q2 in Q_VALUES
    ]


# ------------------------------------------------------------
# E4 records and exact baseline metadata
# ------------------------------------------------------------

def load_e4_records():
    if not E4_PATH.is_file():
        raise FileNotFoundError(E4_PATH)

    data = json.loads(E4_PATH.read_text())

    records = {}

    for row in data["records"]:
        n = int(row["N"])
        seed = int(row["seed"])

        if n != N_EXPECTED:
            continue

        if seed not in SEEDS:
            continue

        records[seed] = row

    if set(records) != set(SEEDS):
        raise AssertionError(
            f"Unexpected E4 seeds: {sorted(records)}"
        )

    for seed, row in records.items():
        assert int(row["trials"]) == TRIALS_EXPECTED
        assert (
            int(row["M0"]),
            int(row["M1"]),
            int(row["M2"]),
        ) == (210, 431, 44)

    return records


# ------------------------------------------------------------
# Exact 07F2 capacity expansion
# ------------------------------------------------------------

def build_capacity_codebooks(e4):
    """
    Returns all seven configurations.

    Expansion logic is delegated to the frozen 07F2 function.
    The original Baseline arrays are retained as exact prefixes.
    """
    n = int(e4["N"])
    seed = int(e4["seed"])

    m0 = int(e4["M0"])
    m1 = int(e4["M1"])
    m2 = int(e4["M2"])

    base, level1, level2 = exp.generate_nested_codebook(
        n, m0, m1, m2, seed
    )

    result = {
        "Baseline": (base, level1, level2),
    }

    # Branch 0: Base expansion.
    max_base, max_l1, max_l2 = f2.build_max_variant(
        base, level1, level2, branch=0, seed=seed
    )

    result["Base-2x"] = (
        max_base[:2 * m0],
        max_l1[:2 * m0],
        max_l2[:2 * m0],
    )

    result["Base-4x"] = (
        max_base[:4 * m0],
        max_l1[:4 * m0],
        max_l2[:4 * m0],
    )

    # Branch 1: E1 expansion.
    max_base, max_l1, max_l2 = f2.build_max_variant(
        base, level1, level2, branch=1, seed=seed
    )

    result["E1-2x"] = (
        base,
        max_l1[:, :2 * m1],
        max_l2[:, :2 * m1],
    )

    result["E1-4x"] = (
        base,
        max_l1[:, :4 * m1],
        max_l2[:, :4 * m1],
    )

    # Branch 2: E2 expansion.
    max_base, max_l1, max_l2 = f2.build_max_variant(
        base, level1, level2, branch=2, seed=seed
    )

    result["E2-2x"] = (
        base,
        level1,
        max_l2[:, :, :2 * m2],
    )

    result["E2-4x"] = (
        base,
        level1,
        max_l2[:, :, :4 * m2],
    )

    assert tuple(result.keys()) == CONFIGS

    # Verify exact Baseline prefix preservation.
    for name, (b, l1, l2) in result.items():
        assert np.array_equal(b[:m0], base)
        assert np.array_equal(l1[:m0, :m1], level1)
        assert np.array_equal(l2[:m0, :m1, :m2], level2)

    expected_shapes = {
        "Baseline": (m0, m1, m2),
        "Base-2x": (2 * m0, m1, m2),
        "Base-4x": (4 * m0, m1, m2),
        "E1-2x": (m0, 2 * m1, m2),
        "E1-4x": (m0, 4 * m1, m2),
        "E2-2x": (m0, m1, 2 * m2),
        "E2-4x": (m0, m1, 4 * m2),
    }

    for name, (b, l1, l2) in result.items():
        assert (
            b.shape[0],
            l1.shape[1],
            l2.shape[2],
        ) == expected_shapes[name]

    return result


# ------------------------------------------------------------
# Per-configuration source/path/reconstruction construction
# ------------------------------------------------------------

def build_config_data(
    e4,
    config_name,
    codebooks,
    sources,
    uniforms,
    states,
    geometry,
):
    n = int(e4["N"])
    seed = int(e4["seed"])
    trials = int(e4["trials"])

    base, level1, level2 = codebooks

    thresholds = tuple(
        d + 1.0 / n for d in exp.TARGETS
    )

    recs = {
        p: [
            np.empty((trials, n), dtype=np.int8)
            for _ in range(3)
        ]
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
        path = exp.find_path(
            source,
            base,
            level1,
            level2,
            thresholds,
        )

        if path is None:
            statuses[t] = 0
            path_counts["default"] += 1

            distances = np.mean(
                base != source[None, :],
                axis=1,
            )

            nearest = base[int(np.argmin(distances))]

            fixed_errors = int(np.sum(source != zero))
            nearest_errors = int(np.sum(source != nearest))

            best = (
                nearest
                if nearest_errors < fixed_errors
                else zero
            )

            fallback = {
                "P0": zero,
                "P1": nearest,
                "P2": best,
            }

            for protocol in PROTOCOLS:
                for stage in range(3):
                    recs[protocol][stage][t] = fallback[protocol]

        else:
            level = int(path["level"])
            statuses[t] = level + 1

            if level == 0:
                path_counts["base_only"] += 1
            elif level == 1:
                path_counts["level1_prefix"] += 1
            elif level == 2:
                path_counts["full_level2"] += 1
            else:
                raise AssertionError(
                    f"Invalid path level: {level}"
                )

            rec0 = path["base"]
            rec1 = (
                path["level1"]
                if level >= 1
                else rec0
            )
            rec2 = (
                path["level2"]
                if level >= 2
                else rec1
            )

            for protocol in PROTOCOLS:
                recs[protocol][0][t] = rec0
                recs[protocol][1][t] = rec1
                recs[protocol][2][t] = rec2

    assert sum(path_counts.values()) == trials

    # Baseline must reproduce frozen 07E4 path counts
    # and all three no-erasure distortion vectors.
    if config_name == "Baseline":
        assert path_counts == e4["path_counts"], (
            f"Seed {seed}: Baseline path-count mismatch"
        )

        for protocol in PROTOCOLS:
            observed = [
                hamming_distortion(
                    sources,
                    recs[protocol][stage],
                )
                for stage in range(3)
            ]

            assert np.allclose(
                observed,
                np.asarray(
                    e4["distortions"][protocol],
                    dtype=float,
                ),
                rtol=0,
                atol=ATOL,
            ), (
                f"Seed {seed}: Baseline {protocol} "
                "distortion mismatch against 07E4"
            )

    H, B, centers, actions = geometry

    return {
        "N": n,
        "seed": seed,
        "trials": trials,
        "config": config_name,
        "M0": int(base.shape[0]),
        "M1": int(level1.shape[1]),
        "M2": int(level2.shape[2]),
        "sources": sources,
        "statuses": statuses,
        "recs": recs,
        "uniforms": uniforms,
        "states": states,
        "H": H,
        "B": B,
        "centers": centers,
        "actions": actions,
        "path_counts": path_counts,
    }


# ------------------------------------------------------------
# Exact 07E4 message accounting
# ------------------------------------------------------------

def communication_costs(data, e4):
    """
    Exact 07E4 accounting identities.

    I_P0 = S0*b0 + S1*b1 + S2*b2
    F    = (T-S0)*b0
    I_P1 = I_P2 = I_P0 + F

    B_P = 2*T + I_P
    R_P = B_P/(T*N)
    """
    m0 = data["M0"]
    m1 = data["M1"]
    m2 = data["M2"]

    trials = data["trials"]
    n = data["N"]

    b0 = int(math.ceil(math.log2(m0)))
    b1 = int(math.ceil(math.log2(m1)))
    b2 = int(math.ceil(math.log2(m2)))

    statuses = data["statuses"]

    S0 = int(np.sum(statuses >= 1))
    S1 = int(np.sum(statuses >= 2))
    S2 = int(np.sum(statuses >= 3))

    I0 = S0 * b0 + S1 * b1 + S2 * b2
    fallback_extra = (trials - S0) * b0

    index_bits = {
        "P0": I0,
        "P1": I0 + fallback_extra,
        "P2": I0 + fallback_extra,
    }

    control_bits = {
        p: 2 * trials for p in PROTOCOLS
    }

    total_bits = {
        p: control_bits[p] + index_bits[p]
        for p in PROTOCOLS
    }

    bits_per_block = {
        p: total_bits[p] / trials
        for p in PROTOCOLS
    }

    bits_per_symbol = {
        p: total_bits[p] / (trials * n)
        for p in PROTOCOLS
    }

    # Exact Baseline reproduction of 07E4.
    if data["config"] == "Baseline":
        assert [S0, S1, S2] == [
            int(x) for x in e4["prefix_successes"]
        ]

        assert I0 == int(e4["P0_index_formula_bits"])
        assert fallback_extra == int(
            e4["fallback_extra_bits"]
        )

        for p in PROTOCOLS:
            assert index_bits[p] == int(e4["index_bits"][p])
            assert control_bits[p] == int(e4["control_bits"][p])
            assert total_bits[p] == int(e4["total_bits"][p])

            assert np.isclose(
                bits_per_symbol[p],
                float(e4["bits_per_symbol"][p]),
                rtol=0,
                atol=ATOL,
            )

        assert total_bits["P1"] == total_bits["P2"]

    return {
        "b0": b0,
        "b1": b1,
        "b2": b2,
        "S0": S0,
        "S1": S1,
        "S2": S2,
        "fallback_extra_bits": fallback_extra,
        "index_bits": index_bits,
        "control_bits": control_bits,
        "total_bits": total_bits,
        "bits_per_block": bits_per_block,
        "bits_per_symbol": bits_per_symbol,
    }


# ------------------------------------------------------------
# Effective reconstruction: exact 07G2 semantics
# ------------------------------------------------------------

def effective_reconstruction(data, protocol, q0, q1, q2):
    sources = data["sources"]
    statuses = data["statuses"]

    base, e1, e2 = data["recs"][protocol]
    uniforms = data["uniforms"]

    erased = (
        uniforms
        < np.array([q0, q1, q2])[None, :]
    )

    base_ok = ~erased[:, 0]
    e1_ok = ~erased[:, 1]
    e2_ok = ~erased[:, 2]

    output = np.zeros_like(sources)

    if protocol == "P0":
        output[base_ok] = base[base_ok]

    elif protocol == "P1":
        output[base_ok] = base[base_ok]

        use_e1 = (
            base_ok
            & (statuses >= 2)
            & e1_ok
        )

        output[use_e1] = e1[use_e1]

    elif protocol == "P2":
        output[base_ok] = base[base_ok]

        use_e1 = (
            base_ok
            & (statuses >= 2)
            & e1_ok
        )

        output[use_e1] = e1[use_e1]

        use_e2 = (
            use_e1
            & (statuses >= 3)
            & e2_ok
        )

        output[use_e2] = e2[use_e2]

    else:
        raise ValueError(protocol)

    return output


# ------------------------------------------------------------
# Physical-control metrics: exact 07G2 event definitions
# ------------------------------------------------------------

def control_metrics(data, decoded, noise):
    true_labels = (
        data["sources"]
        .reshape(-1)
        .astype(int)
    )

    effective = (
        decoded
        .reshape(-1)
        .astype(int)
    )

    y = data["states"].reshape(-1, 3)
    xi = noise.reshape(-1, 3)

    B = data["B"]
    actions = data["actions"]

    y_plus = actions[effective] - y @ B.T + xi

    v_before = 0.5 * np.sum(y * y, axis=1)
    v_after = 0.5 * np.sum(y_plus * y_plus, axis=1)

    e_s = effective != true_labels

    e_h = (
        (true_labels > 0)
        & (effective == 0)
        & e_s
    )

    e_g = e_s & (~e_h)

    e_l = (
        v_after
        > (
            g2.LYAP_A * v_before
            + g2.LYAP_B
        )
    )

    e_c = (
        np.linalg.norm(y_plus, axis=1)
        > g2.RHO
    )

    n_s = int(np.sum(e_s))
    n_h = int(np.sum(e_h))
    n_g = int(np.sum(e_g))

    n_l_s = int(np.sum(e_l & e_s))
    n_l_g = int(np.sum(e_l & e_g))

    semantic_errors = n_s
    lyapunov_failures = int(np.sum(e_l))
    capture_failures = int(np.sum(e_c))

    result = {
        "symbols": len(true_labels),
        "semantic_errors": semantic_errors,
        "exceptional_errors_EH": n_h,
        "good_coupling_errors_EG": n_g,
        "lyapunov_failures": lyapunov_failures,
        "capture_failures": capture_failures,
        "eta": n_h / n_s if n_s else np.nan,
        "qG": n_l_g / n_g if n_g else np.nan,
        "q": n_l_s / n_s if n_s else np.nan,
        "pL": float(np.mean(e_l)),
        "pC": float(np.mean(e_c)),
        "semantic_error_rate": float(np.mean(e_s)),
        "D2_system": hamming_distortion(
            data["sources"], decoded
        ),
        "E_L_given_EG_count": n_l_g,
        "E_G_count": n_g,
        "E_H_count": n_h,
        "E_S_count": n_s,
    }

    # Exact deterministic geometry assertions.
    if np.all(noise == 0):
        assert capture_failures == semantic_errors, (
            "Zero-noise capture/semantic identity failed"
        )

        assert lyapunov_failures == n_g, (
            "Zero-noise Lyapunov/EG identity failed"
        )

        if n_s:
            assert np.isclose(
                result["q"],
                result["qG"] * (1.0 - result["eta"]),
                rtol=0,
                atol=ATOL,
            )

    return result


# ------------------------------------------------------------
# Shared noise generation
# ------------------------------------------------------------

def generate_noise(seed, n, sigma, states):
    if sigma == 0:
        return np.zeros_like(states)

    rng = np.random.default_rng(
        1100000
        + 10000 * n
        + 100 * seed
        + int(round(sigma * 1_000_000))
    )

    return rng.normal(
        0.0,
        sigma,
        size=states.shape,
    )


# ------------------------------------------------------------
# Pareto flags
# ------------------------------------------------------------

def is_dominated(values, candidate_index):
    """
    Minimization Pareto dominance.
    NaN candidates are excluded.
    """
    candidate = np.asarray(
        values[candidate_index],
        dtype=float,
    )

    if not np.all(np.isfinite(candidate)):
        return False

    for j, other in enumerate(values):
        if j == candidate_index:
            continue

        other = np.asarray(other, dtype=float)

        if not np.all(np.isfinite(other)):
            continue

        no_worse = np.all(other <= candidate)
        strictly_better = np.any(other < candidate)

        if no_worse and strictly_better:
            return True

    return False


def add_pareto_flags(rows):
    """
    Pareto comparisons across capacity configurations,
    separately for protocol, noise and erasure conditions.
    All objectives are minimized.
    """
    group_keys = sorted({
        (
            r["protocol"],
            r["control_noise_sigma_y"],
            r["q0"],
            r["q1"],
            r["q2"],
        )
        for r in rows
    })

    metrics = {
        "rate_distortion": (
            "bits_per_symbol_seed_mean",
            "D2_system_seed_mean",
        ),
        "rate_pL": (
            "bits_per_symbol_seed_mean",
            "pL_seed_mean",
        ),
        "rate_pC": (
            "bits_per_symbol_seed_mean",
            "pC_seed_mean",
        ),
        "joint_D2_pL": (
            "bits_per_symbol_seed_mean",
            "D2_system_seed_mean",
            "pL_seed_mean",
        ),
        "joint_D2_pC": (
            "bits_per_symbol_seed_mean",
            "D2_system_seed_mean",
            "pC_seed_mean",
        ),
    }

    for key in group_keys:
        group = [
            r for r in rows
            if (
                r["protocol"],
                r["control_noise_sigma_y"],
                r["q0"],
                r["q1"],
                r["q2"],
            ) == key
        ]

        for flag, fields in metrics.items():
            values = [
                [r[field] for field in fields]
                for r in group
            ]

            for i, row in enumerate(group):
                row["pareto_" + flag] = (
                    not is_dominated(values, i)
                )


def summarize_seed_rows(seed_rows):
    keys = sorted({
        (
            r["config"],
            r["protocol"],
            r["control_noise_sigma_y"],
            r["q0"],
            r["q1"],
            r["q2"],
        )
        for r in seed_rows
    })

    fields = (
        "semantic_error_rate",
        "D2_system",
        "eta",
        "qG",
        "q",
        "pL",
        "pC",
        "bits_per_symbol",
    )

    summary = []

    for config, protocol, sigma, q0, q1, q2 in keys:
        group = [
            r for r in seed_rows
            if (
                r["config"],
                r["protocol"],
                r["control_noise_sigma_y"],
                r["q0"],
                r["q1"],
                r["q2"],
            ) == (
                config,
                protocol,
                sigma,
                q0,
                q1,
                q2,
            )
        ]

        out = {
            "config": config,
            "protocol": protocol,
            "control_noise_sigma_y": sigma,
            "q0": q0,
            "q1": q1,
            "q2": q2,
            "seed_count": len(group),
        }

        for field in fields:
            values = [
                r[field] for r in group
            ]

            mean, sd, lo, hi = seed_interval(values)

            out[field + "_seed_mean"] = mean
            out[field + "_seed_sd"] = sd
            out[field + "_seed_t95_low"] = lo
            out[field + "_seed_t95_high"] = hi

        summary.append(out)

    add_pareto_flags(summary)

    return summary


# ------------------------------------------------------------
# No-erasure capacity summary
# ------------------------------------------------------------

def build_capacity_summary(config_records):
    """
    No-erasure distortion and communication-cost comparison.
    One record per config/protocol/seed, then seed aggregation.
    """
    keys = sorted({
        (r["config"], r["protocol"])
        for r in config_records
    })

    rows = []

    for config, protocol in keys:
        group = [
            r for r in config_records
            if (
                r["config"],
                r["protocol"],
            ) == (config, protocol)
        ]

        out = {
            "config": config,
            "protocol": protocol,
            "seed_count": len(group),
        }

        for field in (
            "D0_no_erasure",
            "D1_no_erasure",
            "D2_no_erasure",
            "bits_per_symbol",
        ):
            vals = [r[field] for r in group]
            mean, sd, lo, hi = seed_interval(vals)

            out[field + "_seed_mean"] = mean
            out[field + "_seed_sd"] = sd
            out[field + "_seed_t95_low"] = lo
            out[field + "_seed_t95_high"] = hi

        rows.append(out)

    # Capacity frontier: minimize rate and D2.
    values = [
        [
            r["bits_per_symbol_seed_mean"],
            r["D2_no_erasure_seed_mean"],
        ]
        for r in rows
    ]

    for i, row in enumerate(rows):
        row["pareto_no_erasure_rate_D2"] = (
            not is_dominated(values, i)
        )

    return rows


# ------------------------------------------------------------
# Main experiment
# ------------------------------------------------------------

def main():
    # Never overwrite an existing experiment directory.
    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT}"
        )

    if not E4_PATH.is_file():
        raise FileNotFoundError(E4_PATH)

    e4_records = load_e4_records()

    erasure_grid = make_erasure_grid()
    assert len(erasure_grid) == 125

    expected_records = (
        len(CONFIGS)
        * len(SEEDS)
        * len(erasure_grid)
        * len(PROTOCOLS)
        * len(SIGMAS)
    )

    assert expected_records == 26250

    # Prepare the output directory only after preflight.
    OUTPUT.mkdir(parents=True, exist_ok=False)

    seed_rows = []
    capacity_records = []
    seed_audits = []

    for seed in SEEDS:
        e4 = e4_records[seed]

        n = int(e4["N"])
        trials = int(e4["trials"])

        # Baseline source, channel, state generation exactly
        # follows 07G2's RNG construction.
        source_rng = np.random.default_rng(
            100000 + seed
        )

        sources = source_rng.integers(
            0,
            exp.Q,
            size=(trials, n),
            dtype=np.int8,
        )

        channel_rng = np.random.default_rng(
            700000 + seed
        )

        uniforms = channel_rng.random(
            (trials, 3)
        )

        H, B, centers, actions = g2.control_geometry()

        state_rng = np.random.default_rng(
            900000 + 1000 * n + seed
        )

        states = g2.sample_states(
            sources,
            centers,
            state_rng,
        )

        geometry = (H, B, centers, actions)

        # Build all seven codebook configurations.
        codebooks = build_capacity_codebooks(e4)

        # Generate each noise array once and reuse it across
        # all seven configurations, three protocols and
        # 125 erasure settings.
        noises = {
            sigma: generate_noise(
                seed, n, sigma, states
            )
            for sigma in SIGMAS
        }

        seed_config_audit = {
            "seed": seed,
            "N": n,
            "trials": trials,
            "configurations": {},
        }

        for config in CONFIGS:
            data = build_config_data(
                e4=e4,
                config_name=config,
                codebooks=codebooks[config],
                sources=sources,
                uniforms=uniforms,
                states=states,
                geometry=geometry,
            )

            costs = communication_costs(data, e4)

            # No-erasure capacity metrics.
            for protocol in PROTOCOLS:
                recs = data["recs"][protocol]

                capacity_records.append({
                    "seed": seed,
                    "config": config,
                    "protocol": protocol,
                    "N": n,
                    "M0": data["M0"],
                    "M1": data["M1"],
                    "M2": data["M2"],
                    "D0_no_erasure": hamming_distortion(
                        sources, recs[0]
                    ),
                    "D1_no_erasure": hamming_distortion(
                        sources, recs[1]
                    ),
                    "D2_no_erasure": hamming_distortion(
                        sources, recs[2]
                    ),
                    "b0": costs["b0"],
                    "b1": costs["b1"],
                    "b2": costs["b2"],
                    "S0": costs["S0"],
                    "S1": costs["S1"],
                    "S2": costs["S2"],
                    "index_bits": costs["index_bits"][protocol],
                    "control_bits": costs["control_bits"][protocol],
                    "total_bits": costs["total_bits"][protocol],
                    "bits_per_block": costs["bits_per_block"][protocol],
                    "bits_per_symbol": costs["bits_per_symbol"][protocol],
                })

            seed_config_audit["configurations"][config] = {
                "M0": data["M0"],
                "M1": data["M1"],
                "M2": data["M2"],
                "path_counts": data["path_counts"],
                "b0": costs["b0"],
                "b1": costs["b1"],
                "b2": costs["b2"],
                "S0": costs["S0"],
                "S1": costs["S1"],
                "S2": costs["S2"],
                "index_bits": costs["index_bits"],
                "control_bits": costs["control_bits"],
                "total_bits": costs["total_bits"],
                "bits_per_symbol": costs["bits_per_symbol"],
            }

            for sigma in SIGMAS:
                noise = noises[sigma]

                for q0, q1, q2 in erasure_grid:
                    for protocol in PROTOCOLS:
                        decoded = effective_reconstruction(
                            data,
                            protocol,
                            q0,
                            q1,
                            q2,
                        )

                        metrics = control_metrics(
                            data,
                            decoded,
                            noise,
                        )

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
                            "q0": q0,
                            "q1": q1,
                            "q2": q2,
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

        seed_audits.append(seed_config_audit)

        print(
            f"[07H] completed seed={seed}; "
            f"seed rows so far={len(seed_rows)}"
        )

    # --------------------------------------------------------
    # Record-count and structural checks
    # --------------------------------------------------------

    assert len(seed_rows) == expected_records

    expected_per_seed = (
        len(CONFIGS)
        * len(erasure_grid)
        * len(PROTOCOLS)
        * len(SIGMAS)
    )

    for seed in SEEDS:
        count = sum(
            r["seed"] == seed
            for r in seed_rows
        )
        assert count == expected_per_seed

    # No duplicate keys.
    unique_keys = {
        (
            r["seed"],
            r["config"],
            r["protocol"],
            r["control_noise_sigma_y"],
            r["q0"],
            r["q1"],
            r["q2"],
        )
        for r in seed_rows
    }

    assert len(unique_keys) == len(seed_rows)

    # --------------------------------------------------------
    # Aggregate seed-level results and Pareto frontiers
    # --------------------------------------------------------

    summary_rows = summarize_seed_rows(seed_rows)

    capacity_summary = build_capacity_summary(
        capacity_records
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    write_csv(
        OUTPUT / "joint_capacity_control_seed_results.csv",
        seed_rows,
    )

    write_csv(
        OUTPUT / "joint_capacity_control_summary.csv",
        summary_rows,
    )

    write_csv(
        OUTPUT / "no_erasure_capacity_seed_results.csv",
        capacity_records,
    )

    write_csv(
        OUTPUT / "no_erasure_capacity_summary.csv",
        capacity_summary,
    )

    audit = {
        "experiment": "07H",
        "title": (
            "Joint Capacity-Rate-Distortion-Physical-Control "
            "Evaluation"
        ),
        "source_07E4": str(E4_PATH),
        "source_07F2_script": str(
            SCRIPTS / "experiment07F2_codebook_scaling.py"
        ),
        "source_07G2_script": str(
            SCRIPTS / "experiment07G2_full_grid_control_coupling.py"
        ),
        "N": N_EXPECTED,
        "seeds": list(SEEDS),
        "trials_per_seed": TRIALS_EXPECTED,
        "capacity_configurations": list(CONFIGS),
        "protocols": list(PROTOCOLS),
        "erasure_probability_values": list(Q_VALUES),
        "erasure_triples": len(erasure_grid),
        "control_noise_sigmas_y": list(SIGMAS),
        "expected_records": expected_records,
        "actual_records": len(seed_rows),
        "seed_level_inference": {
            "independent_units": "five codebook/source seeds",
            "degrees_of_freedom": 4,
            "critical_t_95_two_sided": T_CRIT_DF4,
            "symbol_level_iid_confidence_intervals": False,
            "erasure_grid": (
                "125 repeated-measures conditions within each seed"
            ),
        },
        "communication_cost": {
            "b0": "ceil(log2(M0))",
            "b1": "ceil(log2(M1))",
            "b2": "ceil(log2(M2))",
            "S0": "count(status >= 1)",
            "S1": "count(status >= 2)",
            "S2": "count(status >= 3)",
            "P0_index_bits": "S0*b0 + S1*b1 + S2*b2",
            "fallback_extra_bits": "(trials-S0)*b0",
            "P1_index_bits": "P0_index_bits + fallback_extra_bits",
            "P2_index_bits": "P0_index_bits + fallback_extra_bits",
            "control_bits": "2*trials",
            "bits_per_symbol": (
                "(control_bits + index_bits)/(trials*N)"
            ),
        },
        "protocol_semantics": {
            "P0": "Base only; Base erasure produces zero reconstruction",
            "P1": "Base plus E1 prefix fallback",
            "P2": "Base plus E1 plus E2 prefix fallback",
        },
        "control_events": {
            "E_S": "effective_action != true_label",
            "E_H": (
                "true_label > 0 and effective_action == 0 and E_S"
            ),
            "E_G": "E_S and not E_H",
            "E_L": "V(y_plus) > 0.7*V(y) + 0.15",
            "E_C": "norm(y_plus) > rho",
        },
        "noise": {
            "model": "independent Gaussian coordinates in y-space",
            "sigma_y": list(SIGMAS),
            "same_noise_array_reused_across_conditions": True,
            "rng_seed_formula": (
                "1100000 + 10000*N + 100*seed "
                "+ round(sigma_y*1000000)"
            ),
        },
        "checks": {
            "baseline_path_counts_match_07E4": True,
            "baseline_three_protocol_distortions_match_07E4": True,
            "baseline_protocol_costs_match_07E4": True,
            "seven_capacity_shapes_verified": True,
            "baseline_codebook_prefix_preserved": True,
            "zero_noise_capture_equals_semantic_error": True,
            "zero_noise_lyapunov_equals_EG": True,
            "zero_noise_q_decomposition_verified_when_defined": True,
            "duplicate_record_keys": False,
            "all_expected_records_present": True,
        },
        "pareto_frontiers": {
            "per_erasure_protocol_sigma_group": [
                "rate_distortion",
                "rate_pL",
                "rate_pC",
                "joint_D2_pL",
                "joint_D2_pC",
            ],
            "no_erasure_capacity": [
                "rate_D2",
            ],
        },
        "seed_audits": seed_audits,
        "limitations": [
            (
                "The state distribution is the explicit 07G2 "
                "within-region sampling design, not a uniform "
                "worst-case control-risk proof."
            ),
            (
                "The sigma_y sweep is a control-noise stress test "
                "and is not inferred from the packet-erasure model."
            ),
            (
                "Five seeds provide limited seed-level uncertainty "
                "resolution; reported intervals are descriptive."
            ),
            (
                "The 125 erasure configurations are repeated "
                "conditions within each seed, not 125 independent "
                "replicates."
            ),
            (
                "The capacity expansion is a codebook-size intervention; "
                "it does not independently alter the physical control "
                "geometry or the state distribution."
            ),
        ],
    }

    (OUTPUT / "audit.json").write_text(
        json.dumps(
            json_safe(audit),
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print("========== 07H COMPLETE ==========")
    print(f"Output directory: {OUTPUT}")
    print(f"Seed rows: {len(seed_rows)}")
    print(f"Summary rows: {len(summary_rows)}")
    print(f"Capacity seed rows: {len(capacity_records)}")
    print(f"Capacity summary rows: {len(capacity_summary)}")
    print("All assertions passed.")


if __name__ == "__main__":
    main()
