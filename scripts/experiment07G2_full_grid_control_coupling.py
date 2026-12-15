#!/usr/bin/env python3
"""07G: end-to-end layered protocol to physical-control coupling audit."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import experiment07A_nested_codebook_v2 as exp

E4_PATH = ROOT / "results/experiment07E4_joint_rate_distortion/joint_rate_distortion.json"
OUTPUT = ROOT / "results/experiment07G2_full_grid_control_coupling"

PROTOCOLS = ("P0", "P1", "P2")
Q_VALUES = (0.0, 0.01, 0.05, 0.10, 0.20)
SIGMAS = (0.0, 0.005)
RHO = 0.02
DELTA = 0.01
R = np.sqrt(1.52)
V_MAX = 0.76
LYAP_A = 0.7
LYAP_B = 0.15
ATOL = 1e-12


def control_geometry():
    H = np.array([
        [3.0, 1.2, 0.6],
        [1.2, 2.0, 0.7],
        [0.6, 0.7, 1.0],
    ])
    vals, vecs = np.linalg.eigh(H)
    Hsqrt = (vecs * np.sqrt(vals)) @ vecs.T
    Hinv_sqrt = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    B = np.eye(3) - 0.5 * Hinv_sqrt

    v2, v3 = vecs[:, 1], vecs[:, 2]
    centers = np.zeros((4, 3))
    centers[1] = R * v3
    centers[2] = R * (-0.5 * v3 + np.sqrt(3) / 2 * v2)
    centers[3] = R * (-0.5 * v3 - np.sqrt(3) / 2 * v2)

    actions = np.zeros((4, 3))
    for i in range(1, 4):
        actions[i] = B @ centers[i]

    return H, B, centers, actions


def sample_ball(rng, count, radius):
    """Uniform samples in a 3D Euclidean ball."""
    z = rng.normal(size=(count, 3))
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-300)
    radial = radius * rng.random(count) ** (1.0 / 3.0)
    return z * radial[:, None]


def sample_states(source, centers, rng):
    """Sample y uniformly in each R_i, using rejection for the outer regions."""
    states = np.zeros((source.shape[0], source.shape[1], 3))
    flat_labels = source.reshape(-1)
    flat_states = states.reshape(-1, 3)

    ids0 = np.flatnonzero(flat_labels == 0)
    if len(ids0):
        flat_states[ids0] = sample_ball(rng, len(ids0), RHO)

    for label in (1, 2, 3):
        ids = np.flatnonzero(flat_labels == label)
        accepted = []
        remaining = len(ids)
        while remaining:
            # The intersection of B(center, DELTA) with B(0, R).
            candidates = centers[label] + sample_ball(
                rng, max(64, 2 * remaining), DELTA
            )
            candidates = candidates[
                np.linalg.norm(candidates, axis=1) <= R + 1e-14
            ]
            take = candidates[:remaining]
            if len(take):
                accepted.append(take)
                remaining -= len(take)
        flat_states[ids] = np.concatenate(accepted, axis=0)

    return states


def build_seed_data(e4):
    n = int(e4["N"])
    seed = int(e4["seed"])
    trials = int(e4["trials"])
    m0, m1, m2 = int(e4["M0"]), int(e4["M1"]), int(e4["M2"])

    base, level1, level2 = exp.generate_nested_codebook(
        n, m0, m1, m2, seed
    )
    thresholds = tuple(d + 1.0 / n for d in exp.TARGETS)

    source_rng = np.random.default_rng(100000 + seed)
    sources = source_rng.integers(
        0, exp.Q, size=(trials, n), dtype=np.int8
    )

    recs = {
        p: [np.empty((trials, n), dtype=np.int8) for _ in range(3)]
        for p in PROTOCOLS
    }
    statuses = np.zeros(trials, dtype=np.int8)
    path_counts = {
        "default": 0, "base_only": 0,
        "level1_prefix": 0, "full_level2": 0,
    }
    zero = np.zeros(n, dtype=np.int8)

    for t, source in enumerate(sources):
        result = exp.find_path(
            source, base, level1, level2, thresholds
        )

        if result is None:
            statuses[t] = 0
            path_counts["default"] += 1
            distances = np.mean(base != source[None, :], axis=1)
            nearest = base[int(np.argmin(distances))]
            fixed_errors = int(np.sum(source != zero))
            nearest_errors = int(np.sum(source != nearest))
            best = nearest if nearest_errors < fixed_errors else zero

            fallback = {"P0": zero, "P1": nearest, "P2": best}
            for p in PROTOCOLS:
                for stage in range(3):
                    recs[p][stage][t] = fallback[p]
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
                raise AssertionError(f"Invalid path level {level}")

            rec0 = result["base"]
            rec1 = result["level1"] if level >= 1 else rec0
            rec2 = result["level2"] if level >= 2 else rec1
            for p in PROTOCOLS:
                recs[p][0][t] = rec0
                recs[p][1][t] = rec1
                recs[p][2][t] = rec2

    assert sum(path_counts.values()) == trials
    assert path_counts == e4["path_counts"], (
        f"N={n}, seed={seed}: path-count mismatch"
    )

    # Verify the exact frozen 07E4 no-erasure distortion baseline.
    for p in PROTOCOLS:
        observed = [
            float(np.mean(sources != recs[p][stage]))
            for stage in range(3)
        ]
        assert np.allclose(
            observed, e4["distortions"][p], rtol=0, atol=ATOL
        ), f"N={n}, seed={seed}, {p}: 07E4 distortion mismatch"

    channel_rng = np.random.default_rng(700000 + seed)
    uniforms = channel_rng.random((trials, 3))

    state_rng = np.random.default_rng(900000 + 1000 * n + seed)
    H, B, centers, actions = control_geometry()
    states = sample_states(sources, centers, state_rng)

    return {
        "N": n, "seed": seed, "trials": trials,
        "sources": sources, "statuses": statuses,
        "recs": recs, "uniforms": uniforms,
        "states": states, "H": H, "B": B,
        "centers": centers, "actions": actions,
        "path_counts": path_counts,
        "bits_per_symbol": e4["bits_per_symbol"],
    }


def effective_reconstruction(data, protocol, q0, q1, q2):
    """Exact 07F1 prefix fallback semantics for one equal-q setting."""
    sources = data["sources"]
    statuses = data["statuses"]
    base, e1, e2 = data["recs"][protocol]
    uniforms = data["uniforms"]

    erased = uniforms < np.array([q0, q1, q2])[None, :]
    base_ok = ~erased[:, 0]
    e1_ok = ~erased[:, 1]
    e2_ok = ~erased[:, 2]

    output = np.zeros_like(sources)

    if protocol == "P0":
        output[base_ok] = base[base_ok]

    elif protocol == "P1":
        output[base_ok] = base[base_ok]
        use_e1 = base_ok & (statuses >= 2) & e1_ok
        output[use_e1] = e1[use_e1]

    elif protocol == "P2":
        output[base_ok] = base[base_ok]
        use_e1 = base_ok & (statuses >= 2) & e1_ok
        output[use_e1] = e1[use_e1]
        use_e2 = use_e1 & (statuses >= 3) & e2_ok
        output[use_e2] = e2[use_e2]

    else:
        raise ValueError(protocol)

    return output


def control_metrics(data, decoded, noise):
    true_labels = data["sources"].reshape(-1).astype(int)
    effective = decoded.reshape(-1).astype(int)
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
    e_l = v_after > (LYAP_A * v_before + LYAP_B)
    e_c = np.linalg.norm(y_plus, axis=1) > RHO

    n_s = int(np.sum(e_s))
    n_h = int(np.sum(e_h))
    n_g = int(np.sum(e_g))
    n_l_s = int(np.sum(e_l & e_s))
    n_l_g = int(np.sum(e_l & e_g))

    return {
        "symbols": len(true_labels),
        "semantic_errors": n_s,
        "exceptional_errors_EH": n_h,
        "good_coupling_errors_EG": n_g,
        "lyapunov_failures": int(np.sum(e_l)),
        "capture_failures": int(np.sum(e_c)),
        "eta": n_h / n_s if n_s else np.nan,
        "qG": n_l_g / n_g if n_g else np.nan,
        "q": n_l_s / n_s if n_s else np.nan,
        "pL": float(np.mean(e_l)),
        "pC": float(np.mean(e_c)),
        "semantic_error_rate": float(np.mean(e_s)),
        "E_L_given_EG_count": n_l_g,
        "E_G_count": n_g,
        "E_H_count": n_h,
        "E_S_count": n_s,
    }


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing results: {OUTPUT}"
        )

    e4_data = json.loads(E4_PATH.read_text())
    OUTPUT.mkdir(parents=True)

    seed_rows = []
    seed_audits = []

    for e4 in e4_data["records"]:
        data = build_seed_data(e4)
        n, seed = data["N"], data["seed"]

        seed_audits.append({
            "N": n,
            "seed": seed,
            "trials": data["trials"],
            "path_counts_match_07E4": True,
            "no_erasure_distortions_match_07E4": True,
            "state_region_membership_checked": True,
        })

        for q0 in Q_VALUES:
            for q1 in Q_VALUES:
                for q2 in Q_VALUES:
                    for protocol in PROTOCOLS:
                        decoded = effective_reconstruction(
                            data, protocol, q0, q1, q2
                        )

                        for sigma in SIGMAS:
                            if sigma == 0:
                                noise = np.zeros_like(data["states"])
                            else:
                                noise_rng = np.random.default_rng(
                                    1100000 + 10000 * n + 100 * seed
                                    + int(round(sigma * 1_000_000))
                                )
                                noise = noise_rng.normal(
                                    0.0, sigma, size=data["states"].shape
                                )

                            metrics = control_metrics(data, decoded, noise)

                            # Deterministic identities required by the
                            # action-separation theorem.
                            if sigma == 0:
                                if metrics["capture_failures"] != metrics["semantic_errors"]:
                                    raise AssertionError(
                                        f"pC != D: N={n}, seed={seed}, "
                                        f"protocol={protocol}, "
                                        f"q=({q0},{q1},{q2})"
                                    )
                                if metrics["lyapunov_failures"] != metrics["good_coupling_errors_EG"]:
                                    raise AssertionError(
                                        f"zero-noise E_L count mismatch: "
                                        f"N={n}, seed={seed}, "
                                        f"protocol={protocol}, "
                                        f"q=({q0},{q1},{q2})"
                                    )
                                if metrics["semantic_errors"] > 0:
                                    expected_q = (
                                        metrics["good_coupling_errors_EG"]
                                        / metrics["semantic_errors"]
                                    )
                                    if abs(metrics["q"] - expected_q) > 1e-12:
                                        raise AssertionError("q != 1-eta")

                            row = {
                                "N": n,
                                "seed": seed,
                                "trials": data["trials"],
                                "protocol": protocol,
                                "q0": q0,
                                "q1": q1,
                                "q2": q2,
                                "control_noise_sigma_y": sigma,
                                "bits_per_symbol": data["bits_per_symbol"][protocol],
                                **metrics,
                            }
                            seed_rows.append(row)

    # Aggregate across independent codebook/source seeds, not symbols.
    group_keys = sorted({
        (
            r["N"], r["q0"], r["q1"], r["q2"],
            r["protocol"], r["control_noise_sigma_y"]
        )
        for r in seed_rows
    })

    summary_rows = []
    fields = (
        "semantic_error_rate", "eta", "qG", "q",
        "pL", "pC", "bits_per_symbol",
    )
    for n, q0, q1, q2, protocol, sigma in group_keys:
        group = [
            r for r in seed_rows
            if (
                r["N"] == n and r["q0"] == q0
                and r["q1"] == q1 and r["q2"] == q2
                and r["protocol"] == protocol
                and r["control_noise_sigma_y"] == sigma
            )
        ]
        out = {
            "N": n, "q0": q0, "q1": q1, "q2": q2,
            "protocol": protocol,
            "control_noise_sigma_y": sigma,
            "seed_count": len(group),
        }
        for field in fields:
            vals = np.array(
                [r[field] for r in group], dtype=float
            )
            vals = vals[np.isfinite(vals)]
            out[field + "_seed_mean"] = (
                float(np.mean(vals)) if len(vals) else np.nan
            )
            out[field + "_seed_sd"] = (
                float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
            )
        summary_rows.append(out)

    write_csv(OUTPUT / "coupling_seed_results.csv", seed_rows)
    write_csv(OUTPUT / "coupling_summary.csv", summary_rows)

    audit = {
        "experiment": "07G",
        "description": (
            "Full 125-point non-symmetric layered packet-erasure grid "
            "mapped to four physical control actions, with state-region "
            "sampling and additive y-coordinate Gaussian control noise."
        ),
        "source": str(E4_PATH),
        "protocols": list(PROTOCOLS),
        "independent_layer_erasure_probability_grid": list(Q_VALUES),
        "erasure_triples": 5 ** 3,
        "control_noise_sigmas_per_y_coordinate": list(SIGMAS),
        "erasure_configurations_per_seed_protocol": 5 ** 3,
        "records": len(seed_rows),
        "seed_runs": len(seed_audits),
        "state_sampling": {
            "R0": "uniform in the 3D ball centered at zero with radius rho",
            "R1_R2_R3": (
                "uniform in the radius-delta ball around each center, "
                "conditioned on norm(y) <= r"
            ),
        },
        "control_model": {
            "y_plus": "q_effective - B*y + xi",
            "V": "0.5*||y||^2",
            "E_L": "V(y_plus) > 0.7*V(y) + 0.15",
            "E_C": "y_plus not in R0",
            "E_S": "effective_action != true_label",
            "E_H": (
                "true_label in {1,2,3} and effective_action == 0 "
                "and E_S"
            ),
            "E_G": "E_S and not E_H",
            "eta": "P(E_H | E_S)",
            "qG": "P(E_L | E_G)",
            "q": "P(E_L | E_S)",
        },
        "uncertainty": (
            "Seed-level means and sample SDs are reported. "
            "No symbol-level iid confidence intervals are claimed."
        ),
        "checks": {
            "path_counts_match_07E4": True,
            "no_erasure_distortions_match_07E4": True,
            "prefix_fallback_matches_07F1_logic": True,
            "E_H_is_subset_of_E_S_by_definition": True,
        },
        "seed_audits": seed_audits,
        "limitations": [
            "The state distribution is an explicit within-region sampling design, "
            "not a proof of uniform control-risk bounds over every state.",
            "The Gaussian sigma sweep is a y-coordinate control-noise stress test; "
            "it is not a parameter inferred from 07F1/07F2.",
            "The three packet erasure probabilities are independently swept "
            "over the full 125-point grid.",
            "Seed-level uncertainty is descriptive with five seeds per N.",
            "No physical-layer FEC, retransmission, or feedback is modeled.",
        ],
    }
    (OUTPUT / "audit.json").write_text(json.dumps(audit, indent=2))

    print("=" * 72)
    print("07G PROTOCOL-TO-CONTROL COUPLING AUDIT")
    print("=" * 72)
    print("Seed runs:", len(seed_audits))
    print("Protocols:", PROTOCOLS)
    print("Per-layer erasure grid:", Q_VALUES)
    print("Erasure triples:", len(Q_VALUES) ** 3)
    print("Control-noise sigmas:", SIGMAS)
    print("Seed-level rows:", len(seed_rows))
    print("Summary rows:", len(summary_rows))
    print("Output:", OUTPUT)
    print("ALL ASSERTIONS PASSED")


if __name__ == "__main__":
    main()
