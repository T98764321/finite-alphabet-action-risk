#!/usr/bin/env python3
"""Independent fresh-seed replication of the V34 paired closed-loop study.

No E4 result file and no 07 experiment module is imported.  The V34 model,
codebook allocation, nested-channel law, path-feasibility rule, P0/P1/P2
fallback semantics, and paired closed-loop metrics are implemented here.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

# V34 closed-loop design
HORIZON_DEFAULT = 100
SEED_START_DEFAULT = 200
SEED_COUNT_DEFAULT = 40
N_VALUES = (4, 8, 12, 24, 48, 96)
ERASURE_LEVELS = (0.05, 0.20)
SIGMA_Y = 0.005
TARGETS = (0.30, 0.10, 0.02)
M_CONFIG = {
    4: (6, 8, 4),
    8: (35, 57, 13),
    12: (210, 431, 44),
    # V34 large-block risk-aware study uses the fixed eight-bit allocation.
    # Reuse this allocation here while retaining the P0/P1/P2 fallback arms.
    24: (16, 4, 4),
    48: (16, 4, 4),
    96: (16, 4, 4),
}
PROTOCOLS = ("P0", "P1", "P2")
PROTOCOL_NAMES = {
    "P0": "zero-fallback",
    "P1": "nearest-Base-fallback",
    "P2": "best-of-two-fallback",
}

# V34 / 07G nominal geometry
H = np.array(
    [[3.0, 1.2, 0.6], [1.2, 2.0, 0.7], [0.6, 0.7, 1.0]],
    dtype=float,
)
R = math.sqrt(1.52)
RHO = 0.02
DELTA = 0.01
V_MAX = 0.76
ATOL = 1e-12


def control_geometry():
    vals, vecs = np.linalg.eigh(H)
    h_inv_sqrt = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    B = np.eye(3) - 0.5 * h_inv_sqrt
    v2, v3 = vecs[:, 1], vecs[:, 2]
    centers = np.zeros((4, 3), dtype=float)
    centers[1] = R * v3
    centers[2] = R * (-0.5 * v3 + (math.sqrt(3.0) / 2.0) * v2)
    centers[3] = R * (-0.5 * v3 - (math.sqrt(3.0) / 2.0) * v2)
    actions = (B @ centers.T).T
    return B, centers, actions


def sample_ball(rng: np.random.Generator, count: int, radius: float):
    z = rng.normal(size=(count, 3))
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-300)
    radial = radius * rng.random(count) ** (1.0 / 3.0)
    return z * radial[:, None]


def q_matrix(d: float):
    return (1.0 - 4.0 * d / 3.0) * np.eye(4) + (d / 3.0) * np.ones((4, 4))


def draw_children(parent: np.ndarray, count: int, transition: np.ndarray,
                  rng: np.random.Generator):
    """Draw `count` conditionally independent child sequences from parent."""
    cdf = np.cumsum(transition[parent.astype(np.int64)], axis=-1)
    uniforms = rng.random((count, parent.size))
    return np.sum(uniforms[:, :, None] > cdf[None, :, :], axis=-1).astype(np.int8)


def generate_nested_codebook(n: int, m0: int, m1: int, m2: int, seed: int):
    """V34 nested four-ary codebook with Q(0.10) and Q(0.02) channels."""
    rng = np.random.default_rng(seed)
    q01 = q_matrix(0.10)
    q12 = q_matrix(0.02)
    base = rng.integers(0, 4, size=(m0, n), dtype=np.int8)
    level1 = np.empty((m0, m1, n), dtype=np.int8)
    level2 = np.empty((m0, m1, m2, n), dtype=np.int8)
    for i in range(m0):
        level1[i] = draw_children(base[i], m1, q01, rng)
        for j in range(m1):
            level2[i, j] = draw_children(level1[i, j], m2, q12, rng)
    return base, level1, level2


def find_path(source: np.ndarray, base: np.ndarray, level1: np.ndarray,
              level2: np.ndarray, thresholds):
    """Deepest feasible prefix, with the V34 lexicographic tie-breaks."""
    n = int(source.size)
    t0, t1, t2 = thresholds
    best2_key = None
    best2_idx = None
    best1_key = None
    best1_idx = None
    best0_key = None
    best0_idx = None

    d0_all = np.count_nonzero(base != source[None, :], axis=1)
    for i in range(base.shape[0]):
        d0 = int(d0_all[i])
        if d0 > t0 * n + ATOL:
            continue
        key0 = (d0, i)
        if best0_key is None or key0 < best0_key:
            best0_key, best0_idx = key0, i

        d1_all = np.count_nonzero(level1[i] != source[None, :], axis=1)
        feasible_j = np.flatnonzero(
            (d1_all <= t1 * n + ATOL) & (d1_all <= d0)
        )
        for j0 in feasible_j:
            j = int(j0)
            d1 = int(d1_all[j])
            key1 = (d1, d0, i, j)
            if best1_key is None or key1 < best1_key:
                best1_key, best1_idx = key1, (i, j)

            d2_all = np.count_nonzero(level2[i, j] != source[None, :], axis=1)
            feasible_k = np.flatnonzero(
                (d2_all <= t2 * n + ATOL) & (d2_all <= d1)
            )
            for k0 in feasible_k:
                k = int(k0)
                key2 = (int(d2_all[k]), d1, d0, i, j, k)
                if best2_key is None or key2 < best2_key:
                    best2_key, best2_idx = key2, (i, j, k)

    if best2_idx is not None:
        i, j, k = best2_idx
        return {
            "level": 2, "base": base[i].copy(),
            "level1": level1[i, j].copy(), "level2": level2[i, j, k].copy(),
            "indices": (i, j, k),
        }
    if best1_idx is not None:
        i, j = best1_idx
        return {
            "level": 1, "base": base[i].copy(),
            "level1": level1[i, j].copy(), "level2": None,
            "indices": (i, j, -1),
        }
    if best0_idx is not None:
        i = int(best0_idx)
        return {
            "level": 0, "base": base[i].copy(),
            "level1": None, "level2": None,
            "indices": (i, -1, -1),
        }
    return None


def make_initial_states(labels, rng, centers):
    n = labels.size
    y0 = np.zeros((n, 3), dtype=float)
    ids0 = np.flatnonzero(labels == 0)
    if ids0.size:
        y0[ids0] = sample_ball(rng, len(ids0), RHO)
    for label in (1, 2, 3):
        ids = np.flatnonzero(labels == label)
        if not ids.size:
            continue
        accepted = []
        remaining = len(ids)
        while remaining:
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
        y0[ids] = np.concatenate(accepted, axis=0)
    return y0


def make_block_reconstructions(sources, base, level1, level2, thresholds):
    T, N = sources.shape
    recs = {p: [np.empty((T, N), dtype=np.int8) for _ in range(3)] for p in PROTOCOLS}
    statuses = np.zeros(T, dtype=np.int8)
    path_indices = np.full((T, 3), -1, dtype=np.int32)
    zero = np.zeros(N, dtype=np.int8)
    for t0 in range(T):
        source = sources[t0]
        result = find_path(source, base, level1, level2, thresholds)
        if result is None:
            distances = np.mean(base != source[None, :], axis=1)
            nearest = base[int(np.argmin(distances))]
            zero_errors = int(np.sum(source != zero))
            nearest_errors = int(np.sum(source != nearest))
            best = nearest if nearest_errors < zero_errors else zero
            fallback = {"P0": zero, "P1": nearest, "P2": best}
            for p in PROTOCOLS:
                for stage in range(3):
                    recs[p][stage][t0] = fallback[p]
            statuses[t0] = 0
            continue
        level = int(result["level"])
        statuses[t0] = level + 1
        path_indices[t0] = result["indices"]
        r0 = result["base"]
        r1 = result["level1"] if level >= 1 else r0
        r2 = result["level2"] if level >= 2 else r1
        for p in PROTOCOLS:
            recs[p][0][t0] = r0
            recs[p][1][t0] = r1
            recs[p][2][t0] = r2
    return recs, statuses, path_indices



def message_width(m):
    return math.ceil(math.log2(m))


def message_to_bits(value, nbits):
    value = int(value)
    if not 0 <= value < (1 << nbits):
        raise ValueError(f"{value} does not fit in {nbits} bits")
    return format(value, f"0{nbits}b")


def encode_message(protocol, status, ids, M):
    M0, M1, M2 = M
    b0, b1, b2 = map(message_width, M)
    base_id, e1_id, e2_id = ids

    if status not in (0, 1, 2, 3):
        raise ValueError(f"Invalid status: {status}")

    stream = message_to_bits(status, 2)

    if status == 0:
        if protocol == "P0":
            if any(x is not None for x in ids):
                raise ValueError("P0 fallback must have no indices")
        elif protocol == "P1":
            if base_id is None or not 0 <= base_id < M0:
                raise ValueError("Invalid P1 fallback index")
            stream += message_to_bits(base_id, b0)
        elif protocol == "P2":
            if base_id is None or not 0 <= base_id <= M0:
                raise ValueError("Invalid P2 fallback symbol")
            stream += message_to_bits(base_id, message_width(M0 + 1))
        else:
            raise ValueError(protocol)

        if e1_id is not None or e2_id is not None:
            raise ValueError("Enhancement index on fallback path")
        return stream

    if base_id is None or not 0 <= base_id < M0:
        raise ValueError("Invalid Base index")
    stream += message_to_bits(base_id, b0)

    if status >= 2:
        if e1_id is None or not 0 <= e1_id < M1:
            raise ValueError("Invalid E1 index")
        stream += message_to_bits(e1_id, b1)
    elif e1_id is not None:
        raise ValueError("Unexpected E1 index")

    if status >= 3:
        if e2_id is None or not 0 <= e2_id < M2:
            raise ValueError("Invalid E2 index")
        stream += message_to_bits(e2_id, b2)
    elif e2_id is not None:
        raise ValueError("Unexpected E2 index")

    return stream


def decode_message(stream, offset, protocol, codebooks, M, N):
    base, level1, level2 = codebooks
    M0, M1, M2 = M
    b0, b1, b2 = map(message_width, M)

    def take(nbits):
        nonlocal offset
        if offset + nbits > len(stream):
            raise ValueError("Truncated bitstream")
        value = int(stream[offset:offset + nbits], 2)
        offset += nbits
        return value

    status = take(2)

    if status == 0:
        if protocol == "P0":
            rec = np.zeros(N, dtype=np.int8)
        elif protocol == "P1":
            symbol = take(b0)
            if symbol >= M0:
                raise ValueError("Invalid P1 fallback symbol")
            rec = base[symbol].copy()
        elif protocol == "P2":
            symbol = take(message_width(M0 + 1))
            if symbol > M0:
                raise ValueError("Invalid P2 fallback symbol")
            rec = (
                np.zeros(N, dtype=np.int8)
                if symbol == M0 else base[symbol].copy()
            )
        else:
            raise ValueError(protocol)

        return status, (rec.copy(), rec.copy(), rec.copy()), offset

    i = take(b0)
    if i >= M0:
        raise ValueError("Invalid Base index")
    rec0 = base[i].copy()

    if status >= 2:
        j = take(b1)
        if j >= M1:
            raise ValueError("Invalid E1 index")
        rec1 = level1[i, j].copy()
    else:
        j = None
        rec1 = rec0.copy()

    if status >= 3:
        k = take(b2)
        if k >= M2:
            raise ValueError("Invalid E2 index")
        rec2 = level2[i, j, k].copy()
    else:
        rec2 = rec1.copy()

    return status, (rec0, rec1, rec2), offset


def build_wire_messages(sources, codebooks, statuses, path_indices, M):
    """Encode and independently decode all protocol messages."""
    base = codebooks[0]
    horizon, N = sources.shape

    streams = {p: [] for p in PROTOCOLS}

    for t in range(horizon):
        status = int(statuses[t])

        if status == 0:
            distances = np.mean(
                base != sources[t][None, :], axis=1
            )
            nearest_id = int(np.argmin(distances))
            zero_errors = int(np.sum(sources[t] != 0))
            nearest_errors = int(
                np.sum(sources[t] != base[nearest_id])
            )
            best_id = (
                nearest_id if nearest_errors < zero_errors else M[0]
            )
            ids_by_protocol = {
                "P0": (None, None, None),
                "P1": (nearest_id, None, None),
                "P2": (best_id, None, None),
            }
        else:
            i, j, k = map(int, path_indices[t])
            if status == 1:
                ids = (i, None, None)
            elif status == 2:
                ids = (i, j, None)
            else:
                ids = (i, j, k)
            ids_by_protocol = {p: ids for p in PROTOCOLS}

        for protocol in PROTOCOLS:
            streams[protocol].append(
                encode_message(
                    protocol, status, ids_by_protocol[protocol], M
                )
            )

    bitstreams = {
        p: "".join(parts) for p, parts in streams.items()
    }

    wire_recs = {}
    wire_statuses = {}
    bit_lengths = {}

    for protocol in PROTOCOLS:
        stream = bitstreams[protocol]
        arrays = [
            np.empty((horizon, N), dtype=np.int8)
            for _ in range(3)
        ]
        status_array = np.empty(horizon, dtype=np.int8)
        offset = 0

        for t in range(horizon):
            status, stages, offset = decode_message(
                stream, offset, protocol, codebooks, M, N
            )
            status_array[t] = status
            for layer in range(3):
                arrays[layer][t] = stages[layer]

        if offset != len(stream):
            raise AssertionError(
                f"{protocol}: {len(stream) - offset} unconsumed bits"
            )
        if not np.array_equal(status_array, statuses):
            raise AssertionError(
                f"{protocol}: decoded statuses differ from encoder"
            )

        wire_recs[protocol] = arrays
        wire_statuses[protocol] = status_array
        bit_lengths[protocol] = len(stream)

    return wire_recs, wire_statuses, bit_lengths


def decode_one_step(recs, statuses, uniforms, protocol, q, t0):
    base, e1, e2 = (recs[protocol][stage][t0] for stage in range(3))
    status = statuses[t0]
    erased = uniforms < q
    base_ok, e1_ok, e2_ok = ~erased[:, 0], ~erased[:, 1], ~erased[:, 2]
    out = np.zeros_like(base)
    if protocol == "P0":
        out[base_ok] = base[base_ok]
    elif protocol == "P1":
        out[base_ok] = base[base_ok]
        use_e1 = base_ok & (status >= 2) & e1_ok
        out[use_e1] = e1[use_e1]
    elif protocol == "P2":
        out[base_ok] = base[base_ok]
        use_e1 = base_ok & (status >= 2) & e1_ok
        out[use_e1] = e1[use_e1]
        use_e2 = use_e1 & (status >= 3) & e2_ok
        out[use_e2] = e2[use_e2]
    else:
        raise ValueError(protocol)
    return out


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(np.mean(values))
    if n < 2:
        return mean, float("nan"), float("nan")
    se = float(np.std(values, ddof=1) / math.sqrt(n))
    crit = float(student_t.ppf(0.975, n - 1))
    return mean, mean - crit * se, mean + crit * se


def simulate_seed_condition(seed, N, horizon, q_values, out_dir):
    m0, m1, m2 = M_CONFIG[N]
    base, level1, level2 = generate_nested_codebook(N, m0, m1, m2, seed)
    thresholds = tuple(d + 1.0 / N for d in TARGETS)

    source_rng = np.random.default_rng(100000 + seed)
    sources = source_rng.integers(0, 4, size=(horizon, N), dtype=np.int8)
    recs, statuses, path_indices = make_block_reconstructions(
        sources, base, level1, level2, thresholds
    )
    codebooks = (base, level1, level2)
    wire_recs, wire_statuses, message_bit_lengths = build_wire_messages(
        sources, codebooks, statuses, path_indices, (m0, m1, m2)
    )

    # Verify the wire-decoded stages against the encoder-side reference.
    for protocol in PROTOCOLS:
        if not np.array_equal(wire_statuses[protocol], statuses):
            raise AssertionError(f"{protocol}: status roundtrip failed")
        for layer in range(3):
            if not np.array_equal(
                wire_recs[protocol][layer], recs[protocol][layer]
            ):
                raise AssertionError(
                    f"{protocol}: reconstruction roundtrip failed "
                    f"at layer {layer}"
                )

    B, centers, actions = control_geometry()
    state_rng = np.random.default_rng(900000 + 1000 * N + seed)
    y0 = make_initial_states(sources[0], state_rng, centers)
    channel_rng = np.random.default_rng(700000 + seed)
    uniforms = channel_rng.random((horizon, N, 3))
    noise_rng = np.random.default_rng(1100000 + 10000 * N + 100 * seed)
    noise = noise_rng.normal(0.0, SIGMA_Y, size=(horizon, N, 3))

    seed_rows, trajectory_rows, costate_rows = [], [], []
    for q in q_values:
        arm_data = {}
        for protocol in PROTOCOLS:
            y = y0.copy()
            y_hist = np.empty((horizon + 1, N, 3), dtype=float)
            u_hist = np.empty((horizon, N, 3), dtype=float)
            j_hist = np.empty((horizon, N), dtype=np.int8)
            y_hist[0] = y
            cumulative_cost = np.zeros(N)
            cumulative_state_cost = np.zeros(N)
            cumulative_action_cost = np.zeros(N)
            semantic_error_count = np.zeros(N, dtype=np.int64)
            violation_count = np.zeros(N, dtype=np.int64)
            cf_drift_total = 0.0
            sa_counts = np.zeros((4, 4), dtype=np.int64)
            exceptional_count = 0

            for t0 in range(horizon):
                decoded = decode_one_step(
                    wire_recs, wire_statuses[protocol],
                    uniforms[t0], protocol, q, t0
                )
                source_t = sources[t0].astype(np.int64)
                decoded_t = decoded.astype(np.int64)
                j_hist[t0] = decoded_t
                err = decoded_t != source_t
                semantic_error_count += err.astype(np.int64)
                exceptional_count += int(np.sum((source_t > 0) & (decoded_t == 0) & err))
                np.add.at(sa_counts, (source_t, decoded_t), 1)

                u = actions[decoded]
                u_hist[t0] = u
                xi = noise[t0]
                state_cost = np.einsum("bi,ij,bj->b", y, H, y)
                action_cost = np.einsum("bi,bi->b", u, u)
                cumulative_state_cost += state_cost
                cumulative_action_cost += action_cost
                cumulative_cost += state_cost + action_cost

                y_next = u - y @ B.T + xi
                u_correct = actions[source_t]
                y_next_correct = u_correct - y @ B.T + xi
                cf = 0.5 * (
                    np.einsum("bi,bi->b", y_next, y_next)
                    - np.einsum("bi,bi->b", y_next_correct, y_next_correct)
                )
                cf_drift_total += float(np.sum(cf))
                violation_count += (np.linalg.norm(y_next, axis=1) > V_MAX).astype(np.int64)
                y = y_next
                y_hist[t0 + 1] = y

            arm_data[protocol] = {
                "y": y_hist, "u": u_hist, "j": j_hist,
                "cost": cumulative_cost,
                "state_cost": cumulative_state_cost,
                "action_cost": cumulative_action_cost,
                "semantic_errors": semantic_error_count,
                "violations": violation_count,
                "cf_drift_total": cf_drift_total,
                "exceptional_count": exceptional_count,
                "sa_counts": sa_counts,
            }
            seed_rows.append({
                "N": N, "seed": seed, "horizon": horizon, "q": q,
                "sigma_y": SIGMA_Y, "protocol": protocol,
                "protocol_name": PROTOCOL_NAMES[protocol],
                "semantic_distortion": float(semantic_error_count.sum() / (horizon * N)),
                "cumulative_lqr_cost_mean_per_trajectory": float(cumulative_cost.mean()),
                "cumulative_lqr_cost_total": float(cumulative_cost.sum()),
                "state_cost_total": float(cumulative_state_cost.sum()),
                "action_cost_total": float(cumulative_action_cost.sum()),
                "state_constraint_violation_rate": float(violation_count.sum() / (horizon * N)),
                "trajectory_violation_probability": float(np.mean(violation_count > 0)),
                "exceptional_error_count": int(exceptional_count),
                "continuous_excess_drift_per_symbol": float(cf_drift_total / (horizon * N)),
                "continuous_excess_drift_total": float(cf_drift_total),
                "codebook_M0": m0, "codebook_M1": m1, "codebook_M2": m2,
                "path_level_0_fraction": float(np.mean(statuses == 1)),
                "path_level_1_fraction": float(np.mean(statuses == 2)),
                "path_level_2_fraction": float(np.mean(statuses == 3)),
                "no_path_fraction": float(np.mean(statuses == 0)),
                "message_total_bits": int(message_bit_lengths[protocol]),
                "message_bits_per_block": float(
                    message_bit_lengths[protocol] / horizon
                ),
                "message_bits_per_symbol": float(
                    message_bit_lengths[protocol] / (horizon * N)
                ),
            })
            for k in range(N):
                trajectory_rows.append({
                    "N": N, "seed": seed, "q": q, "protocol": protocol,
                    "trajectory_id": k,
                    "cumulative_lqr_cost": float(cumulative_cost[k]),
                    "state_cost": float(cumulative_state_cost[k]),
                    "action_cost": float(cumulative_action_cost[k]),
                    "semantic_error_count": int(semantic_error_count[k]),
                    "semantic_distortion": float(semantic_error_count[k] / horizon),
                    "state_constraint_violation_count": int(violation_count[k]),
                    "state_constraint_violation_rate": float(violation_count[k] / horizon),
                    "trajectory_violation": int(violation_count[k] > 0),
                })

        # Exact P2--P0 costate decomposition, seed-level and summed over N paths.
        p0, p2 = arm_data["P0"], arm_data["P2"]
        e = p2["y"] - p0["y"]
        v = p2["u"] - p0["u"]
        lam = np.zeros((horizon + 1, N, 3), dtype=float)
        for t0 in range(horizon - 1, -1, -1):
            lam[t0] = np.einsum("ij,bj->bi", H, p0["y"][t0]) - lam[t0 + 1] @ B
        alignment = -float(np.sum((p0["u"] + lam[1:]) * v))
        action_energy = float(np.sum(v * v))
        state_energy = float(np.einsum("tbi,ij,tbj->", e[:-1], H, e[:-1]))
        delta_j = float(np.sum(p2["cost"] - p0["cost"]))
        identity_rhs = -2.0 * alignment + action_energy + state_energy
        costate_rows.append({
            "N": N, "seed": seed, "q": q,
            "alignment_A": alignment,
            "twice_alignment_2A": 2.0 * alignment,
            "action_deviation_energy": action_energy,
            "state_deviation_energy": state_energy,
            "total_deviation_energy": action_energy + state_energy,
            "delta_lqr_total_P2_minus_P0": delta_j,
            "identity_rhs": identity_rhs,
            "identity_residual": delta_j - identity_rhs,
            "delta_lqr_per_trajectory": delta_j / N,
            "state_energy_share": state_energy / (action_energy + state_energy)
                if action_energy + state_energy > 0 else float("nan"),
        })

        # Save the complete paired trajectories for both erasure conditions.
        np.savez_compressed(
            out_dir / f"trajectory_N{N}_seed{seed}_q{q:.2f}.npz",
            sources=sources, uniforms=uniforms, noise=noise, y0=y0,
            path_indices=path_indices, path_status=statuses,
            y0_P0=p0["y"], u0_P0=p0["u"], j0_P0=p0["j"],
            y1_P1=arm_data["P1"]["y"], u1_P1=arm_data["P1"]["u"], j1_P1=arm_data["P1"]["j"],
            y2_P2=p2["y"], u2_P2=p2["u"], j2_P2=p2["j"],
            H=H, B=B, actions=actions,
        )
    return seed_rows, trajectory_rows, costate_rows


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(seed_rows, costate_rows):
    metrics = (
        "semantic_distortion",
        "cumulative_lqr_cost_mean_per_trajectory",
        "state_cost_total",
        "action_cost_total",
        "state_constraint_violation_rate",
        "trajectory_violation_probability",
        "continuous_excess_drift_per_symbol",
    )
    arm_summary = []
    for N in N_VALUES:
        for q in ERASURE_LEVELS:
            for p in PROTOCOLS:
                group = [r for r in seed_rows if r["N"] == N and r["q"] == q and r["protocol"] == p]
                row = {"N": N, "q": q, "protocol": p, "seed_count": len(group)}
                for metric in metrics:
                    m, lo, hi = mean_ci([r[metric] for r in group])
                    row[f"{metric}_mean"] = m
                    row[f"{metric}_ci95_low"] = lo
                    row[f"{metric}_ci95_high"] = hi
                arm_summary.append(row)

    paired_summary = []
    for N in N_VALUES:
        for q in ERASURE_LEVELS:
            for left, right in (("P1", "P0"), ("P2", "P0"), ("P2", "P1")):
                for metric in metrics:
                    L = {r["seed"]: r[metric] for r in seed_rows
                         if r["N"] == N and r["q"] == q and r["protocol"] == left}
                    Rv = {r["seed"]: r[metric] for r in seed_rows
                          if r["N"] == N and r["q"] == q and r["protocol"] == right}
                    common = sorted(set(L) & set(Rv))
                    diffs = [L[s] - Rv[s] for s in common]
                    m, lo, hi = mean_ci(diffs)
                    paired_summary.append({
                        "N": N, "q": q, "contrast": f"{left}-{right}",
                        "metric": metric, "seed_count": len(common),
                        "mean_difference": m, "ci95_low": lo, "ci95_high": hi,
                    })

    costate_summary = []
    for N in N_VALUES:
        for q in ERASURE_LEVELS:
            group = [r for r in costate_rows if r["N"] == N and r["q"] == q]
            row = {"N": N, "q": q, "seed_count": len(group)}
            for metric in (
                "alignment_A", "twice_alignment_2A", "action_deviation_energy",
                "state_deviation_energy", "total_deviation_energy",
                "delta_lqr_total_P2_minus_P0", "delta_lqr_per_trajectory",
                "identity_residual", "state_energy_share",
            ):
                m, lo, hi = mean_ci([r[metric] for r in group])
                row[f"{metric}_mean"] = m
                row[f"{metric}_ci95_low"] = lo
                row[f"{metric}_ci95_high"] = hi
            costate_summary.append(row)
    return arm_summary, paired_summary, costate_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-start", type=int, default=SEED_START_DEFAULT)
    parser.add_argument("--seed-count", type=int, default=SEED_COUNT_DEFAULT)
    parser.add_argument("--horizon", type=int, default=HORIZON_DEFAULT)
    parser.add_argument("--output-dir", default="results/v34_closed_loop_independent_seed200_239_N4_8_12_24_48_96")
    args = parser.parse_args()
    if args.seed_count < 2 or args.horizon < 1:
        parser.error("seed-count must be >=2 and horizon must be >=1")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    seeds = range(args.seed_start, args.seed_start + args.seed_count)
    all_seed_rows, all_trajectory_rows, all_costate_rows = [], [], []
    for seed in seeds:
        for N in N_VALUES:
            print(f"[run] seed={seed} N={N}", flush=True)
            a, b, c = simulate_seed_condition(seed, N, args.horizon, ERASURE_LEVELS, out)
            all_seed_rows.extend(a)
            all_trajectory_rows.extend(b)
            all_costate_rows.extend(c)

    arm_summary, paired_summary, costate_summary = summarize(all_seed_rows, all_costate_rows)
    write_csv(out / "seed_level_results.csv", all_seed_rows)
    write_csv(out / "trajectory_level_results.csv", all_trajectory_rows)
    write_csv(out / "costate_seed_results.csv", all_costate_rows)
    write_csv(out / "arm_summary.csv", arm_summary)
    write_csv(out / "paired_differences.csv", paired_summary)
    write_csv(out / "costate_summary.csv", costate_summary)

    max_identity_residual = max(abs(r["identity_residual"]) for r in all_costate_rows)
    metadata = {
        "study": "V34 independent fresh-seed paired closed-loop replication with large-block extension",
        "seed_start": args.seed_start,
        "seed_count": args.seed_count,
        "seeds": [args.seed_start, args.seed_start + args.seed_count - 1],
        "N_values": list(N_VALUES),
        "large_block_allocation_note": "N=24,48,96 use the fixed (16,4,4) eight-bit nested-codebook allocation specified for the V34 large-block risk-aware study; P0/P1/P2 fallback semantics are retained for the paired closed-loop comparison.",
        "horizon": args.horizon,
        "erasure_levels": list(ERASURE_LEVELS),
        "sigma_y": SIGMA_Y,
        "targets": list(TARGETS),
        "codebook_allocations": {str(k): list(v) for k, v in M_CONFIG.items()},
        "source_law": "iid uniform on {0,1,2,3} at each time and coordinate",
        "initial_state_law": "V34 source-conditioned region sampler using the first source block",
        "protocols": PROTOCOL_NAMES,
        "stage_cost": "y.T @ H @ y + u.T @ u",
        "plant": "y_next = u - B @ y + xi",
        "paired_randomness": "shared sources, erasure uniforms, initial state, and process noise across P0/P1/P2; separate deterministic streams by source/channel/state/noise",
        "independent_unit": "seed/codebook cluster; N parallel paths and time steps are not treated as independent replicates",
        "max_abs_costate_identity_residual": max_identity_residual,
        "no_E4_or_07_module_dependency": True,
    }
    (out / "study_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps({
        "output_dir": str(out),
        "seed_count": args.seed_count,
        "conditions": len(N_VALUES) * len(ERASURE_LEVELS),
        "seed_level_protocol_records": len(all_seed_rows),
        "paired_seed_contrasts_per_metric": len(paired_summary),
        "max_abs_costate_identity_residual": max_identity_residual,
    }, indent=2))


if __name__ == "__main__":
    main()
