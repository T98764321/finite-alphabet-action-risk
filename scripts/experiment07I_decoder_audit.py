#!/usr/bin/env python3
"""P0 audit: compare four decoders under the fixed V31 nominal risk matrix."""

import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import experiment07A_nested_codebook_v2 as exp
import experiment07G2_full_grid_control_coupling as g2
import experiment07H_joint_capacity_control as h


OUTPUT = ROOT / "results/experiment07I_decoder_audit"

SEEDS = tuple(range(5))
N_EXPECTED = 12
TRIALS_EXPECTED = 2000
Q_ERASURE = 0.20
TRAIN_FRACTION = 0.50
SPLIT_SEED_OFFSET = 410000

# Rows: true source symbol. Columns: decoded action.
# Fixed V31 nominal continuous excess-drift matrix.
RISK = np.array([
    [0.0,         0.429592615, 0.287208898, 0.287208898],
    [0.426108159, 0.0,         1.141167443, 1.141167443],
    [0.284879326, 1.142322327, 0.0,         0.716326060],
    [0.284879326, 1.142322327, 0.716326060, 0.0],
], dtype=float)

DECODERS = (
    "contiguous_prefix",
    "base_only_posterior",
    "all_received_posterior",
    "source_informed_best_of_two",
)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0]), extrasaction="raise"
        )
        writer.writeheader()
        writer.writerows(rows)


def received_fields(status, index_row, erased):
    """Fields actually observed by the receiver; status is public."""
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


def make_path_records(sources, base, level1, level2, thresholds):
    """Store the exact path indices and the transmitted status-0 fallback."""
    trials, n = sources.shape
    m0 = int(base.shape[0])

    statuses = np.zeros(trials, dtype=np.int8)
    indices = np.full((trials, 3), -1, dtype=np.int32)

    for t, source in enumerate(sources):
        path = exp.find_path(
            source, base, level1, level2, thresholds
        )

        if path is None:
            distances = np.mean(base != source[None, :], axis=1)
            nearest_id = int(np.argmin(distances))
            nearest = base[nearest_id]

            zero_errors = int(np.sum(source != 0))
            nearest_errors = int(np.sum(source != nearest))

            # P2 fallback symbol: Base index, or M0 for zero reconstruction.
            indices[t, 0] = (
                nearest_id if nearest_errors < zero_errors else m0
            )
            statuses[t] = 0
        else:
            level = int(path["level"])
            path_indices = path["indices"]
            statuses[t] = level + 1

            indices[t, 0] = int(path_indices[0])
            if level >= 1:
                indices[t, 1] = int(path_indices[1])
            if level >= 2:
                indices[t, 2] = int(path_indices[2])

    return statuses, indices


def contiguous_prefix_decode(statuses, indices, uniforms,
                             base, level1, level2):
    """Original P2 contiguous-prefix receiver, including zero fallback."""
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


def source_informed_oracle(sources, statuses, indices, uniforms, base,
                           level1, level2):
    """
    Non-deployable benchmark.

    When Base is erased, compare the whole-block zero reconstruction with
    the nearest-Base reconstruction using the true source block.
    Otherwise use the ordinary contiguous-prefix receiver.
    """
    out = contiguous_prefix_decode(
        statuses, indices, uniforms, base, level1, level2
    )
    erased = uniforms < Q_ERASURE
    zero = np.zeros(base.shape[1], dtype=np.int8)

    for t in range(len(statuses)):
        if not erased[t, 0]:
            continue

        source = sources[t]
        nearest_id = int(np.argmin(
            np.mean(base != source[None, :], axis=1)
        ))
        nearest = base[nearest_id]

        zero_errors = int(np.sum(source != zero))
        nearest_errors = int(np.sum(source != nearest))
        out[t] = nearest if nearest_errors < zero_errors else zero

    return out


def posterior_from_training(train_labels, train_status, train_indices,
                            status, observed_fields):
    """
    Empirical conditional posterior.

    Enumerate every nonempty subset of the actually observed fields.
    Prefer the largest subset size; within that size choose maximum
    training support, with deterministic field-order tie-breaking.
    Missing parent fields are marginalized by not conditioning on them.
    """
    status_mask = train_status == status
    candidates = np.flatnonzero(status_mask)

    if len(candidates) == 0:
        posterior = np.full(exp.Q, 1.0 / exp.Q, dtype=float)
        return posterior, 0, 0, "uniform_prior", ""

    fields = tuple(sorted(observed_fields))

    for keep in range(len(fields), 0, -1):
        best = None

        for selected in itertools.combinations(fields, keep):
            mask = status_mask.copy()
            for field, value in selected:
                mask &= train_indices[:, field] == value

            ids = np.flatnonzero(mask)
            if len(ids) == 0:
                continue

            # Max support; combinations are already in deterministic order.
            if best is None or len(ids) > best[0]:
                best = (len(ids), selected, ids)

        if best is not None:
            support, selected, ids = best
            counts = np.bincount(
                train_labels[ids].astype(int), minlength=exp.Q
            ).astype(float)
            posterior = counts / counts.sum()
            used = ";".join(str(field) for field, _ in selected)
            return posterior, support, keep, "matched_subset", used

    ids = candidates
    counts = np.bincount(
        train_labels[ids].astype(int), minlength=exp.Q
    ).astype(float)
    posterior = counts / counts.sum()
    return posterior, len(ids), 0, "status_prior", ""


def posterior_decode(train_labels, train_status, train_indices,
                     test_status, test_indices, test_uniforms, base_only):
    n_test, n = test_labels_shape(test_status, train_labels)
    actions = np.empty((n_test, n), dtype=np.int8)
    probabilities = np.empty((n_test, n, exp.Q), dtype=float)

    support_rows = []
    erased = test_uniforms < Q_ERASURE

    for t in range(n_test):
        status = int(test_status[t])
        fields = received_fields(
            status, test_indices[t], erased[t]
        )

        if base_only:
            fields = [item for item in fields if item[0] == 0]

        for coordinate in range(n):
            posterior, support, used_count, fallback, used_fields = (
                posterior_from_training(
                    train_labels[:, coordinate],
                    train_status,
                    train_indices,
                    status,
                    fields,
                )
            )

            probabilities[t, coordinate] = posterior
            actions[t, coordinate] = int(
                np.argmin(posterior @ RISK)
            )

            support_rows.append({
                "block": t,
                "coordinate": coordinate,
                "status": status,
                "erasure_mask": "".join(
                    str(int(x)) for x in erased[t]
                ),
                "observed_fields": ";".join(
                    str(field) for field, _ in fields
                ),
                "matched_fields": used_fields,
                "received_field_count": len(fields),
                "matched_field_count": used_count,
                "training_support": support,
                "fallback": fallback,
            })

    return actions, probabilities, support_rows


def test_labels_shape(test_status, train_labels):
    return len(test_status), int(train_labels.shape[1])


def calibration_metrics(probabilities, labels):
    """Multiclass Brier score and clipped log loss per source coordinate."""
    flat_p = probabilities.reshape(-1, exp.Q)
    flat_y = labels.reshape(-1).astype(int)

    one_hot = np.eye(exp.Q, dtype=float)[flat_y]
    brier = np.sum((flat_p - one_hot) ** 2, axis=1).mean()

    chosen = np.clip(flat_p[np.arange(len(flat_y)), flat_y], 1e-12, 1.0)
    log_loss = -np.log(chosen).mean()

    map_prediction = np.argmax(flat_p, axis=1)
    map_accuracy = np.mean(map_prediction == flat_y)

    return float(brier), float(log_loss), float(map_accuracy)


def metric_values(labels, decoded):
    flat_labels = labels.reshape(-1).astype(int)
    flat_decoded = decoded.reshape(-1).astype(int)

    distortion = float(np.mean(flat_labels != flat_decoded))
    action_error = float(np.mean(flat_decoded != flat_labels))
    nominal_risk = float(np.mean(RISK[flat_labels, flat_decoded]))

    return {
        "reconstruction_distortion": distortion,
        "effective_action_error_rate": action_error,
        "nominal_excess_drift_risk": nominal_risk,
        "semantic_error_rate": action_error,
        "n_symbols": int(len(flat_labels)),
    }


def grouped_metric_rows(seed, labels, decoded_by_name, uniforms, statuses):
    erased = uniforms < Q_ERASURE
    groups = defaultdict(list)

    for t in range(len(statuses)):
        status = int(statuses[t])
        mask = "".join(str(int(x)) for x in erased[t])

        has_received_e1 = status >= 2 and not erased[t, 1]
        has_received_e2 = status >= 3 and not erased[t, 2]

        orphan = bool(
            erased[t, 0] and (has_received_e1 or has_received_e2)
        )

        groups[(mask, status, orphan)].append(t)

    rows = []
    for (mask, status, orphan), block_ids in sorted(groups.items()):
        ids = np.asarray(block_ids, dtype=int)

        for decoder, decoded in decoded_by_name.items():
            values = metric_values(labels[ids], decoded[ids])
            rows.append({
                "seed": seed,
                "erasure_mask": mask,
                "status": status,
                "base_erased_enhancement_received": int(orphan),
                "test_blocks": len(ids),
                "decoder": decoder,
                **values,
            })

    return rows


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {OUTPUT}"
        )

    e4_records = h.load_e4_records()
    metric_rows = []
    pattern_rows = []
    support_rows = []
    calibration_rows = []
    seed_rows = []

    for seed in SEEDS:
        e4 = e4_records[seed]
        n = int(e4["N"])
        trials = int(e4["trials"])

        if n != N_EXPECTED or trials != TRIALS_EXPECTED:
            raise AssertionError(
                f"Unexpected E4 record: seed={seed}, N={n}, trials={trials}"
            )

        # Reproduce the frozen 07H source/channel generation streams.
        source_rng = np.random.default_rng(100000 + seed)
        sources = source_rng.integers(
            0, exp.Q, size=(trials, n), dtype=np.int8
        )

        channel_rng = np.random.default_rng(700000 + seed)
        uniforms = channel_rng.random((trials, 3))

        codebooks = h.build_capacity_codebooks(e4)
        base, level1, level2 = codebooks["Baseline"]
        thresholds = tuple(d + 1.0 / n for d in exp.TARGETS)

        statuses, indices = make_path_records(
            sources, base, level1, level2, thresholds
        )

        # Reproduce the original 07I state stream and geometry exactly.
        H, B, centers, actions = g2.control_geometry()
        state_rng = np.random.default_rng(900000 + 1000 * n + seed)
        states = g2.sample_states(sources, centers, state_rng)

        # Verify against the frozen 07H Baseline construction.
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

        split_rng = np.random.default_rng(SPLIT_SEED_OFFSET + seed)
        permutation = split_rng.permutation(trials)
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

        prefix = contiguous_prefix_decode(
            test_status, test_indices, test_uniforms,
            base, level1, level2,
        )

        base_posterior, base_probabilities, base_support = posterior_decode(
            train_labels, train_status, train_indices,
            test_status, test_indices, test_uniforms,
            base_only=True,
        )

        all_posterior, all_probabilities, all_support = posterior_decode(
            train_labels, train_status, train_indices,
            test_status, test_indices, test_uniforms,
            base_only=False,
        )

        oracle = source_informed_oracle(
            test_labels, test_status, test_indices, test_uniforms,
            base, level1, level2,
        )

        decoded_by_name = {
            "contiguous_prefix": prefix,
            "base_only_posterior": base_posterior,
            "all_received_posterior": all_posterior,
            "source_informed_best_of_two": oracle,
        }

        # Aggregate metrics on the same held-out blocks.
        for decoder in DECODERS:
            values = metric_values(test_labels, decoded_by_name[decoder])
            metric_rows.append({
                "seed": seed,
                "decoder": decoder,
                "train_blocks": len(train_ids),
                "test_blocks": len(test_ids),
                **values,
            })

        # Posterior calibration is evaluated only for probabilistic decoders.
        for decoder, probabilities in (
            ("base_only_posterior", base_probabilities),
            ("all_received_posterior", all_probabilities),
        ):
            brier, log_loss, map_accuracy = calibration_metrics(
                probabilities, test_labels
            )
            calibration_rows.append({
                "seed": seed,
                "decoder": decoder,
                "brier_score": brier,
                "log_loss": log_loss,
                "posterior_map_accuracy": map_accuracy,
            })

        for decoder, rows in (
            ("base_only_posterior", base_support),
            ("all_received_posterior", all_support),
        ):
            for row in rows:
                support_rows.append({"seed": seed, "decoder": decoder, **row})

        pattern_rows.extend(grouped_metric_rows(
            seed, test_labels, decoded_by_name, test_uniforms, test_status
        ))

        erased = test_uniforms < Q_ERASURE
        has_received_e1 = (test_status >= 2) & (~erased[:, 1])
        has_received_e2 = (test_status >= 3) & (~erased[:, 2])
        orphan_mask = (
            erased[:, 0]
            & (has_received_e1 | has_received_e2)
        )
        orphan_blocks = int(orphan_mask.sum())

        seed_rows.append({
            "seed": seed,
            "train_blocks": len(train_ids),
            "test_blocks": len(test_ids),
            "status_0_blocks": int(np.sum(test_status == 0)),
            "base_erased_blocks": int(np.sum(erased[:, 0])),
            "base_erased_enhancement_received_blocks": orphan_blocks,
            "status_counts_test": json.dumps({
                str(int(s)): int(np.sum(test_status == s))
                for s in np.unique(test_status)
            }, sort_keys=True),
        })

        print(
            f"seed={seed}: train={len(train_ids)}, test={len(test_ids)}, "
            f"orphan-enhancement blocks={orphan_blocks}"
        )

    # The two Hamming metrics are intentionally identical under this
    # symbol/action representation. Check rather than conceal that fact.
    for row in metric_rows:
        if not np.isclose(
            row["reconstruction_distortion"],
            row["effective_action_error_rate"],
            atol=0.0,
            rtol=0.0,
        ):
            raise AssertionError("Hamming distortion/action error mismatch")

    OUTPUT.mkdir(parents=True, exist_ok=False)

    write_csv(OUTPUT / "seed_metrics.csv", metric_rows)
    write_csv(OUTPUT / "erasure_pattern_metrics.csv", pattern_rows)
    write_csv(OUTPUT / "posterior_calibration.csv", calibration_rows)
    write_csv(OUTPUT / "posterior_support.csv", support_rows)
    write_csv(OUTPUT / "seed_diagnostics.csv", seed_rows)

    summary = {
        "experiment": "07I_decoder_audit",
        "seeds": list(SEEDS),
        "N": N_EXPECTED,
        "trials_per_seed": TRIALS_EXPECTED,
        "train_fraction": TRAIN_FRACTION,
        "erasure_probability_per_layer": Q_ERASURE,
        "risk_matrix_source": "fixed V31 nominal continuous excess-drift matrix",
        "risk_matrix_row_source_column_action": RISK.tolist(),
        "risk_definition": "mean of L[true_source, decoded_action]",
        "decoders": list(DECODERS),
        "notes": [
            "No held-out labels are used by either posterior decoder.",
            "All nonempty subsets of actually received fields are searched.",
            "Unknown parent fields are marginalized by not conditioning on them.",
            "Source-informed best-of-two is an oracle benchmark, not deployable.",
            "Reconstruction distortion and action error are the same Hamming "
            "quantity under the current symbol/action alphabet.",
            "No old 07G2 discrete Lyapunov failure metric is used.",
        ],
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    print(f"\nWrote audit outputs to: {OUTPUT}")
    print("PASS: held-out evaluation completed.")
    print("PASS: fixed V31 nominal risk used.")
    print("PASS: old 07I output directory was not modified.")


if __name__ == "__main__":
    main()
