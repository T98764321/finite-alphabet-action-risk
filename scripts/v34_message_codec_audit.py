from __future__ import annotations

import argparse
import json
import math

import numpy as np

import v34_closed_loop_independent as v34


def width(m):
    return math.ceil(math.log2(m))


def to_bits(value, nbits):
    value = int(value)
    if not 0 <= value < (1 << nbits):
        raise ValueError(f"{value} does not fit in {nbits} bits")
    return format(value, f"0{nbits}b")


def encode(protocol, status, ids, M):
    M0, M1, M2 = M
    b0, b1, b2 = map(width, M)

    if status not in (0, 1, 2, 3):
        raise ValueError(f"Invalid status: {status}")

    base_id, e1_id, e2_id = ids
    stream = to_bits(status, 2)

    if status == 0:
        if protocol == "P0":
            if any(x is not None for x in ids):
                raise ValueError("P0 default must have no indices")
        elif protocol == "P1":
            if base_id is None or not 0 <= base_id < M0:
                raise ValueError("Invalid P1 fallback index")
            stream += to_bits(base_id, b0)
        else:
            if base_id is None or not 0 <= base_id <= M0:
                raise ValueError("Invalid P2 fallback symbol")
            stream += to_bits(base_id, width(M0 + 1))

        if e1_id is not None or e2_id is not None:
            raise ValueError("Enhancement index on default path")
        return stream

    if base_id is None or not 0 <= base_id < M0:
        raise ValueError("Invalid Base index")
    stream += to_bits(base_id, b0)

    if status >= 2:
        if e1_id is None or not 0 <= e1_id < M1:
            raise ValueError("Invalid E1 index")
        stream += to_bits(e1_id, b1)
    elif e1_id is not None:
        raise ValueError("Unexpected E1 index")

    if status >= 3:
        if e2_id is None or not 0 <= e2_id < M2:
            raise ValueError("Invalid E2 index")
        stream += to_bits(e2_id, b2)
    elif e2_id is not None:
        raise ValueError("Unexpected E2 index")

    return stream


def decode_one(stream, offset, protocol, codebooks, M, N):
    base, level1, level2 = codebooks
    M0, M1, M2 = M
    b0, b1, b2 = map(width, M)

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
        else:
            if protocol == "P1":
                symbol = take(b0)
                if symbol >= M0:
                    raise ValueError("Invalid P1 fallback symbol")
                rec = base[symbol].copy()
            else:
                symbol = take(width(M0 + 1))
                if symbol > M0:
                    raise ValueError("Invalid P2 fallback symbol")
                rec = (
                    np.zeros(N, dtype=np.int8)
                    if symbol == M0
                    else base[symbol].copy()
                )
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


def audit_one(seed, N, horizon, q_values):
    M = v34.M_CONFIG[N]
    M0, M1, M2 = M

    codebooks = v34.generate_nested_codebook(N, *M, seed)

    source_rng = np.random.default_rng(100000 + seed)
    sources = source_rng.integers(
        0, 4, size=(horizon, N), dtype=np.int8
    )

    original_recs, statuses, path_indices = (
        v34.make_block_reconstructions(
            sources, *codebooks,
            tuple(d + 1.0 / N for d in v34.TARGETS)
        )
    )

    # Reproduce the original V34 channel uniforms exactly.
    channel_rng = np.random.default_rng(700000 + seed)
    uniforms = channel_rng.random((horizon, N, 3))

    # Build three actual protocol bitstreams.
    streams = {p: [] for p in v34.PROTOCOLS}

    for t in range(horizon):
        status = int(statuses[t])

        if status == 0:
            distances = np.mean(
                codebooks[0] != sources[t][None, :], axis=1
            )
            nearest_id = int(np.argmin(distances))

            zero_errors = int(np.sum(sources[t] != 0))
            nearest_errors = int(
                np.sum(sources[t] != codebooks[0][nearest_id])
            )
            best_id = (
                nearest_id if nearest_errors < zero_errors else M0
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
            ids_by_protocol = {p: ids for p in v34.PROTOCOLS}

        for protocol in v34.PROTOCOLS:
            streams[protocol].append(
                encode(protocol, status, ids_by_protocol[protocol], M)
            )

    bitstreams = {
        p: "".join(parts) for p, parts in streams.items()
    }

    # Independently parse each bitstream and reconstruct the codewords.
    decoded_recs = {}
    decoded_statuses = {}

    for protocol in v34.PROTOCOLS:
        rec_arrays = [
            np.empty((horizon, N), dtype=np.int8)
            for _ in range(3)
        ]
        status_array = np.empty(horizon, dtype=np.int8)

        offset = 0
        stream = bitstreams[protocol]

        for t in range(horizon):
            status, stages, offset = decode_one(
                stream, offset, protocol, codebooks, M, N
            )
            status_array[t] = status
            for layer in range(3):
                rec_arrays[layer][t] = stages[layer]

        if offset != len(stream):
            raise AssertionError(
                f"Unconsumed bits: seed={seed}, N={N}, "
                f"protocol={protocol}, remaining={len(stream)-offset}"
            )

        if not np.array_equal(status_array, statuses):
            raise AssertionError(
                f"Decoded status mismatch: seed={seed}, N={N}, "
                f"protocol={protocol}"
            )

        decoded_statuses[protocol] = status_array
        decoded_recs[protocol] = rec_arrays

        # Compare every reconstructed stage with the original V34 arrays.
        for layer in range(3):
            if not np.array_equal(
                rec_arrays[layer], original_recs[protocol][layer]
            ):
                mismatch = int(np.sum(
                    rec_arrays[layer] != original_recs[protocol][layer]
                ))
                raise AssertionError(
                    f"Reconstruction mismatch: seed={seed}, N={N}, "
                    f"protocol={protocol}, layer={layer}, "
                    f"mismatched_symbols={mismatch}"
                )

    # Check actual stream lengths against the exact 07H accounting.
    b0, b1, b2 = map(width, M)
    S0 = int(np.sum(statuses >= 1))
    S1 = int(np.sum(statuses >= 2))
    S2 = int(np.sum(statuses >= 3))

    I0 = S0 * b0 + S1 * b1 + S2 * b2
    fallback_extra = (horizon - S0) * b0

    fallback_extra_p2 = (horizon - S0) * width(M0 + 1)

    expected_index_bits = {
        "P0": I0,
        "P1": I0 + fallback_extra,
        "P2": I0 + fallback_extra_p2,
    }

    bit_accounting = {}
    for protocol in v34.PROTOCOLS:
        actual_total = len(bitstreams[protocol])
        actual_index = actual_total - 2 * horizon
        expected_index = expected_index_bits[protocol]
        expected_total = 2 * horizon + expected_index

        if actual_index != expected_index:
            raise AssertionError(
                f"Index-bit mismatch: seed={seed}, N={N}, "
                f"protocol={protocol}, actual={actual_index}, "
                f"expected={expected_index}"
            )
        if actual_total != expected_total:
            raise AssertionError(
                f"Total-bit mismatch: seed={seed}, N={N}, "
                f"protocol={protocol}"
            )

        bit_accounting[protocol] = {
            "actual_total_bits": actual_total,
            "expected_total_bits": expected_total,
            "actual_index_bits": actual_index,
            "expected_index_bits": expected_index,
            "control_bits": 2 * horizon,
            "bits_per_symbol": actual_total / (horizon * N),
        }

    # Feed the independently decoded reconstructions through the same
    # per-symbol erasure decoder and compare against the original V34 path.
    for q in q_values:
        for protocol in v34.PROTOCOLS:
            for t in range(horizon):
                old_output = v34.decode_one_step(
                    original_recs, statuses, uniforms[t],
                    protocol, q, t
                )
                new_output = v34.decode_one_step(
                    decoded_recs, decoded_statuses[protocol],
                    uniforms[t], protocol, q, t
                )

                if not np.array_equal(old_output, new_output):
                    raise AssertionError(
                        f"Erasure-decoding mismatch: seed={seed}, "
                        f"N={N}, q={q}, protocol={protocol}, t={t}"
                    )

    return {
        "seed": seed,
        "N": N,
        "horizon": horizon,
        "status_counts": {
            str(s): int(np.sum(statuses == s))
            for s in range(4)
        },
        "prefix_successes": [S0, S1, S2],
        "bit_accounting": bit_accounting,
        "checks": {
            "status_roundtrip": True,
            "all_three_reconstruction_stages": True,
            "actual_bitstream_lengths": True,
            "fixed_uniforms_erasure_outputs": True,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-start", type=int, default=200)
    parser.add_argument("--seed-count", type=int, default=40)
    parser.add_argument("--horizon", type=int, default=100)
    args = parser.parse_args()

    if args.seed_count < 1 or args.horizon < 1:
        parser.error("seed-count and horizon must be positive")

    records = []
    for seed in range(args.seed_start, args.seed_start + args.seed_count):
        for N in v34.N_VALUES:
            print(f"[audit] seed={seed} N={N}", flush=True)
            records.append(
                audit_one(
                    seed, N, args.horizon, v34.ERASURE_LEVELS
                )
            )

    summary = {
        "study": "V34 independent message codec consistency audit",
        "seed_start": args.seed_start,
        "seed_count": args.seed_count,
        "horizon": args.horizon,
        "N_values": list(v34.N_VALUES),
        "erasure_levels": list(v34.ERASURE_LEVELS),
        "condition_count": len(records),
        "all_conditions_passed": all(
            all(r["checks"].values()) for r in records
        ),
        "checks": [
            "status roundtrip",
            "all three reconstruction stages match V34",
            "actual bitstream lengths match 07H accounting",
            "fixed-uniforms erasure outputs match V34",
        ],
        "records": records,
    }

    print("\n===== AUDIT SUMMARY =====")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
