#!/usr/bin/env python3
"""07I: posterior-risk decoding of orphan enhancement packets."""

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
import experiment07G2_full_grid_control_coupling as g2
import experiment07H_joint_capacity_control as h


OUTPUT = ROOT / "results/experiment07I_posterior_risk_decoder"

SEEDS = tuple(range(5))
N_EXPECTED = 12
TRIALS_EXPECTED = 2000

Q_ERASURE = 0.20
SIGMAS = (0.0, 0.005)

TRAIN_FRACTION = 0.50
CALIBRATION_BLOCKS = 20000

LYAP_A = g2.LYAP_A
LYAP_B = g2.LYAP_B

# Explicitly retain the same five seeds and N=12 Baseline codebooks.
# The train/test split is performed within each seed and at block level.


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
            extrasaction="raise",
        )
        writer.writeheader()
        writer.writerows(rows)


def lyapunov_failure(states, actions, B, noise):
    y_plus = (
        actions[None, :, :]
        - states[:, None, :] @ B.T
        + noise[:, None, :]
    )
    v_before = 0.5 * np.sum(states * states, axis=1)
    v_after = 0.5 * np.sum(y_plus * y_plus, axis=2)
    threshold = LYAP_A * v_before[:, None] + LYAP_B
    return v_after > threshold


def estimate_risk_matrix(seed, sigma, H, B, centers, actions):
    """Independent calibration; no held-out test states are used."""
    rng = np.random.default_rng(3100000 + seed)
    labels = rng.integers(
        0, exp.Q,
        size=(CALIBRATION_BLOCKS, N_EXPECTED),
        dtype=np.int8,
    )
    states = g2.sample_states(labels, centers, rng)

    noise = h.generate_noise(
        seed=500 + seed,
        n=N_EXPECTED,
        sigma=sigma,
        states=states,
    )

    flat_labels = labels.reshape(-1)
    flat_states = states.reshape(-1, 3)
    flat_noise = noise.reshape(-1, 3)

    failures = lyapunov_failure(
        flat_states, actions, B, flat_noise
    )

    risk = np.zeros((exp.Q, exp.Q), dtype=float)
    counts = np.zeros(exp.Q, dtype=np.int64)

    for s in range(exp.Q):
        mask = flat_labels == s
        counts[s] = int(mask.sum())
        if counts[s] == 0:
            raise AssertionError(f"No calibration samples for label {s}")
        risk[s] = failures[mask].mean(axis=0)

    return risk, counts


def make_path_records(sources, base, level1, level2, thresholds):
    """
    Save the exact indices returned by find_path.

    For status 0, P2 transmits its selected fallback symbol:
      0,...,M0-1 -> corresponding Base codeword
      M0         -> reserved zero reconstruction
    """
    trials, n = sources.shape
    m0 = int(base.shape[0])

    statuses = np.zeros(trials, dtype=np.int8)
    indices = np.full((trials, 3), -1, dtype=np.int32)

    for t, source in enumerate(sources):
        path = exp.find_path(
            source, base, level1, level2, thresholds
        )

        if path is None:
            distances = np.mean(
                base != source[None, :], axis=1
            )
            nearest_id = int(np.argmin(distances))
            nearest = base[nearest_id]

            zero_errors = int(np.sum(source != 0))
            nearest_errors = int(np.sum(source != nearest))

            # This is the explicitly transmitted P2 fallback symbol.
            indices[t, 0] = (
                nearest_id if nearest_errors < zero_errors else m0
            )
            statuses[t] = 0
        else:
            level = int(path["level"])
            statuses[t] = level + 1
            path_indices = path["indices"]

            indices[t, 0] = int(path_indices[0])
            if level >= 1:
                indices[t, 1] = int(path_indices[1])
            if level >= 2:
                indices[t, 2] = int(path_indices[2])

    return statuses, indices


def received_fields(status, index_row, erased):
    """
    Return only fields actually available to the receiver.

    The status header is always received. Index fields are available
    only when their packet is present and the corresponding layer exists.
    """
    fields = []

    if status == 0:
        if not erased[0]:
            fields.append((0, int(index_row[0])))
        return fields

    if not erased[0]:
        fields.append((0, int(index_row[0])))
    if status >= 2 and not erased[1]:
        fields.append((1, int(index_row[1])))
    if status >= 3 and not erased[2]:
        fields.append((2, int(index_row[2])))

    return fields


def posterior_from_training(
    train_labels,
    train_status,
    train_indices,
    status,
    observed_fields,
):
    """
    Empirical conditional posterior with transparent backoff.

    Matching hierarchy:
      1. all received fields;
      2. progressively fewer received fields;
      3. status-conditional empirical prior.

    The function never accesses test labels, true path metadata,
    reconstruction arrays, or erased indices.
    """
    status_mask = train_status == status
    candidates = np.flatnonzero(status_mask)

    if len(candidates) == 0:
        return np.full(exp.Q, 1.0 / exp.Q), 0, 0

    # Try the largest observed-field subset first.
    for keep in range(len(observed_fields), 0, -1):
        selected = observed_fields[:keep]
        mask = status_mask.copy()

        for field, value in selected:
            mask &= train_indices[:, field] == value

        ids = np.flatnonzero(mask)
        if len(ids):
            counts = np.bincount(
                train_labels[ids].astype(int),
                minlength=exp.Q,
            ).astype(float)
            return counts / counts.sum(), len(ids), keep

    # No observed-index combination was represented in training.
    ids = candidates
    counts = np.bincount(
        train_labels[ids].astype(int),
        minlength=exp.Q,
    ).astype(float)
    return counts / counts.sum(), len(ids), 0


def decode_posterior(
    train_labels,
    train_status,
    train_indices,
    test_status,
    test_indices,
    test_uniforms,
    risk,
):
    n_test, n = train_labels.shape[0], test_labels_width(train_labels)
    actions = np.empty((len(test_status), n), dtype=np.int8)

    support_rows = []
    pattern_counts = {}

    erased = test_uniforms < Q_ERASURE

    for t in range(len(test_status)):
        status = int(test_status[t])
        mask = tuple(int(x) for x in erased[t])
        pattern_counts[mask] = pattern_counts.get(mask, 0) + 1

        fields = received_fields(
            status,
            test_indices[t],
            erased[t],
        )

        for coordinate in range(n):
            posterior, support, used_fields = posterior_from_training(
                train_labels[:, coordinate],
                train_status,
                train_indices,
                status,
                fields,
            )

            expected_risk = posterior @ risk
            actions[t, coordinate] = int(np.argmin(expected_risk))

            support_rows.append({
                "block": t,
                "coordinate": coordinate,
                "status": status,
                "erasure_mask": "".join(map(str, mask)),
                "received_field_count": len(fields),
                "matched_field_count": used_fields,
                "training_support": support,
            })

    return actions, support_rows, pattern_counts


def test_labels_width(train_labels):
    return int(train_labels.shape[1])


def contiguous_prefix_decode(statuses, indices, uniforms, base, level1, level2):
    """P2's original contiguous-prefix reconstruction rule."""
    n_test = len(statuses)
    n = base.shape[1]
    out = np.zeros((n_test, n), dtype=np.int8)
    erased = uniforms < Q_ERASURE

    for t in range(n_test):
        status = int(statuses[t])

        if status == 0:
            if not erased[t, 0]:
                symbol = int(indices[t, 0])
                if symbol < len(base):
                    out[t] = base[symbol]
            continue

        if erased[t, 0]:
            continue

        i = int(indices[t, 0])
        out[t] = base[i]

        if status >= 2 and not erased[t, 1]:
            j = int(indices[t, 1])
            out[t] = level1[i, j]

            if status >= 3 and not erased[t, 2]:
                k = int(indices[t, 2])
                out[t] = level2[i, j, k]

    return out


def metric_row(
    seed, sigma, decoder, labels, decoded, states, noise, actions
):
    flat_labels = labels.reshape(-1).astype(int)
    flat_decoded = decoded.reshape(-1).astype(int)
    flat_states = states.reshape(-1, 3)
    flat_noise = noise.reshape(-1, 3)

    failures = lyapunov_failure(
        flat_states, actions, g2.control_geometry()[1], flat_noise
    )
    row_ids = np.arange(len(flat_labels))
    lyap = failures[row_ids, flat_decoded]

    y_plus = (
        actions[flat_decoded]
        - flat_states @ g2.control_geometry()[1].T
        + flat_noise
    )
    capture = np.linalg.norm(y_plus, axis=1) > g2.RHO

    return {
        "seed": seed,
        "sigma": sigma,
        "decoder": decoder,
        "semantic_error": float(np.mean(flat_decoded != flat_labels)),
        "D2_system": float(np.mean(flat_decoded != flat_labels)),
        "pL": float(np.mean(lyap)),
        "pC": float(np.mean(capture)),
        "action_error": float(np.mean(flat_decoded != flat_labels)),
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {OUTPUT}"
        )

    e4_records = h.load_e4_records()
    H, B, centers, actions = g2.control_geometry()

    risk_matrices = {}
    calibration_counts = {}

    for sigma in SIGMAS:
        # Risk calibration is independent of every seed's held-out test data.
        risk, counts = estimate_risk_matrix(
            seed=0,
            sigma=sigma,
            H=H,
            B=B,
            centers=centers,
            actions=actions,
        )
        risk_matrices[sigma] = risk
        calibration_counts[sigma] = counts.tolist()

    metric_rows = []
    support_rows = []
    pattern_rows = []

    for seed in SEEDS:
        e4 = e4_records[seed]
        n = int(e4["N"])
        trials = int(e4["trials"])

        if n != N_EXPECTED or trials != TRIALS_EXPECTED:
            raise AssertionError(
                f"Unexpected seed record: seed={seed}, N={n}, trials={trials}"
            )

        source_rng = np.random.default_rng(100000 + seed)
        sources = source_rng.integers(
            0, exp.Q, size=(trials, n), dtype=np.int8
        )

        channel_rng = np.random.default_rng(700000 + seed)
        uniforms = channel_rng.random((trials, 3))

        state_rng = np.random.default_rng(
            900000 + 1000 * n + seed
        )
        states = g2.sample_states(sources, centers, state_rng)

        codebooks = h.build_capacity_codebooks(e4)
        base, level1, level2 = codebooks["Baseline"]

        thresholds = tuple(
            d + 1.0 / n for d in exp.TARGETS
        )

        statuses, indices = make_path_records(
            sources, base, level1, level2, thresholds
        )

        # Verify that the independently reconstructed status sequence
        # exactly matches the frozen 07H Baseline construction.
        data = h.build_config_data(
            e4=e4,
            config_name="Baseline",
            codebooks=(base, level1, level2),
            sources=sources,
            uniforms=uniforms,
            states=states,
            geometry=(H, B, centers, actions),
        )
        if not np.array_equal(statuses, data["statuses"]):
            raise AssertionError(f"Status mismatch for seed {seed}")

        rng = np.random.default_rng(410000 + seed)
        permutation = rng.permutation(trials)
        n_train = int(round(TRAIN_FRACTION * trials))
        train_ids = permutation[:n_train]
        test_ids = permutation[n_train:]

        train_labels = sources[train_ids]
        train_status = statuses[train_ids]
        train_indices = indices[train_ids]

        test_labels = sources[test_ids]
        test_status = statuses[test_ids]
        test_indices = indices[test_ids]
        test_uniforms = uniforms[test_ids]
        test_states = states[test_ids]

        for sigma in SIGMAS:
            noise = h.generate_noise(
                seed, n, sigma, states
            )
            test_noise = noise[test_ids]

            prefix = contiguous_prefix_decode(
                test_status,
                test_indices,
                test_uniforms,
                base,
                level1,
                level2,
            )

            posterior, diagnostics, patterns = decode_posterior(
                train_labels=train_labels,
                train_status=train_status,
                train_indices=train_indices,
                test_status=test_status,
                test_indices=test_indices,
                test_uniforms=test_uniforms,
                risk=risk_matrices[sigma],
            )

            metric_rows.append(metric_row(
                seed, sigma, "contiguous_prefix",
                test_labels, prefix, test_states, test_noise, actions,
            ))
            metric_rows.append(metric_row(
                seed, sigma, "posterior_risk",
                test_labels, posterior, test_states, test_noise, actions,
            ))

            for row in diagnostics:
                row["seed"] = seed
                row["sigma"] = sigma
                support_rows.append(row)

            for mask, count in sorted(patterns.items()):
                pattern_rows.append({
                    "seed": seed,
                    "sigma": sigma,
                    "erasure_mask": "".join(map(str, mask)),
                    "test_blocks": count,
                })

        print(
            f"seed={seed}: train_blocks={len(train_ids)}, "
            f"test_blocks={len(test_ids)}, "
            f"path_counts={data['path_counts']}"
        )

    OUTPUT.mkdir(parents=True, exist_ok=False)

    write_csv(OUTPUT / "seed_metrics.csv", metric_rows)
    write_csv(OUTPUT / "posterior_support.csv", support_rows)
    write_csv(OUTPUT / "erasure_patterns.csv", pattern_rows)

    summary = {
        "experiment": "07I posterior-risk decoder",
        "scope": {
            "config": "Baseline",
            "protocol": "P2",
            "N": N_EXPECTED,
            "seeds": list(SEEDS),
            "trials_per_seed": TRIALS_EXPECTED,
            "train_fraction": TRAIN_FRACTION,
            "erasure_probability_each_packet": Q_ERASURE,
            "sigmas": list(SIGMAS),
            "calibration_blocks": CALIBRATION_BLOCKS,
        },
        "risk_matrices": {
            str(sigma): risk_matrices[sigma].tolist()
            for sigma in SIGMAS
        },
        "risk_calibration_counts_per_label": {
            str(sigma): calibration_counts[sigma]
            for sigma in SIGMAS
        },
        "notes": [
            "Training and test partitions are block-disjoint within each seed.",
            "Risk calibration uses independent state/noise samples.",
            "Status is treated as an always-received header.",
            "Only successfully received index fields enter posterior matching.",
            "No test labels, erased indices, or reconstruction vectors enter decoding.",
            "Posterior support and backoff levels are recorded per test coordinate.",
            "The primary endpoint is held-out one-step Lyapunov failure probability pL.",
            "No cumulative LQR or uniform stability guarantee is claimed.",
        ],
    }

    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print(f"\nCompleted. Results: {OUTPUT}")


if __name__ == "__main__":
    main()
