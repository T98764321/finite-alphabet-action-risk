#!/usr/bin/env python3
"""07E-4: Real-path binary communication and distortion audit."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import experiment07A_nested_codebook_v2 as exp


ROOT = Path("results")
OUTPUT = ROOT / "experiment07E4_joint_rate_distortion"

if OUTPUT.exists():
    raise FileExistsError(f"Refusing to overwrite {OUTPUT}")

OUTPUT.mkdir(parents=True)

PROTOCOLS = ("P0", "P1", "P2")


def width(m):
    return math.ceil(math.log2(m))


def to_bits(value, nbits):
    value = int(value)
    if not 0 <= value < (1 << nbits):
        raise ValueError(
            f"Value {value} does not fit in {nbits} bits"
        )
    return format(value, f"0{nbits}b")


def encode(protocol, status, base_id, e1_id, e2_id, M):
    M0, M1, M2 = M
    b0, b1, b2 = map(width, M)

    if protocol not in PROTOCOLS:
        raise ValueError("Unknown protocol")

    if status not in (0, 1, 2, 3):
        raise ValueError("Invalid status")

    stream = to_bits(status, 2)

    if status == 0:
        if protocol == "P0":
            if any(v is not None for v in (base_id, e1_id, e2_id)):
                raise ValueError("P0 default must have no indices")
        elif protocol == "P1":
            if base_id is None or not 0 <= base_id < M0:
                raise ValueError("Invalid P1 fallback index")
            stream += to_bits(base_id, b0)
        else:
            if base_id is None or not 0 <= base_id <= M0:
                raise ValueError("Invalid P2 fallback symbol")
            stream += to_bits(base_id, b0)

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


def decode_one(stream, offset, protocol, codebooks, M):
    """Decode exactly one message, without access to source."""
    base, level1, level2 = codebooks
    M0, M1, M2 = M
    b0, b1, b2 = map(width, M)

    def take(n):
        nonlocal offset
        if offset + n > len(stream):
            raise ValueError("Truncated bitstream")
        value = int(stream[offset:offset+n], 2)
        offset += n
        return value

    status = take(2)

    if status == 0:
        if protocol == "P0":
            rec = np.zeros(exp_N, dtype=np.int8)
        else:
            symbol = take(b0)

            if protocol == "P1":
                if symbol >= M0:
                    raise ValueError("Invalid P1 fallback symbol")
                rec = base[symbol].copy()
            else:
                if symbol > M0:
                    raise ValueError("Invalid P2 fallback symbol")
                if symbol == M0:
                    rec = np.zeros(exp_N, dtype=np.int8)
                else:
                    rec = base[symbol].copy()

        return (rec.copy(), rec.copy(), rec.copy()), offset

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

    return (rec0, rec1, rec2), offset


def audit_seed(N, seed, arow, drow):
    global exp_N
    exp_N = N

    trials = int(arow["trials"])
    slack = float(arow["slack"])
    M = tuple(int(arow[k]) for k in ("M0", "M1", "M2"))
    M0, M1, M2 = M

    b0, b1, b2 = map(width, M)

    assert width(M0 + 1) == b0, (
        f"N={N}: P2 sentinel does not fit Base field"
    )

    codebooks = exp.generate_nested_codebook(
        N, M0, M1, M2, seed
    )
    base, level1, level2 = codebooks

    thresholds = tuple(d + slack for d in exp.TARGETS)
    rng = np.random.default_rng(100000 + seed)

    # Build real source blocks and path-dependent protocol messages.
    sources = []
    streams = {p: [] for p in PROTOCOLS}

    path_counts = {
        "default": 0,
        "base_only": 0,
        "level1_prefix": 0,
        "full_level2": 0,
    }

    prefix_successes = [0, 0, 0]

    for _ in range(trials):
        source = rng.integers(
            0, exp.Q, size=N, dtype=np.int8
        )
        sources.append(source)

        result = exp.find_path(
            source, base, level1, level2, thresholds
        )

        if result is None:
            status = 0
            path_counts["default"] += 1

            distances = np.mean(
                base != source[None, :], axis=1
            )
            nearest_id = int(np.argmin(distances))

            fixed_errors = int(np.sum(source != 0))
            nearest_errors = int(
                np.sum(source != base[nearest_id])
            )

            # Match 07D: ties select the fixed default.
            best_id = (
                nearest_id
                if nearest_errors < fixed_errors
                else M0
            )

            ids = (None, None, None)

        else:
            level = int(result["level"])
            ids = tuple(result["indices"])

            if level == 0:
                status = 1
                path_counts["base_only"] += 1
            elif level == 1:
                status = 2
                path_counts["level1_prefix"] += 1
            elif level == 2:
                status = 3
                path_counts["full_level2"] += 1
            else:
                raise AssertionError(f"Invalid path level {level}")

            nearest_id = None
            best_id = None

        if status >= 1:
            prefix_successes[0] += 1
        if status >= 2:
            prefix_successes[1] += 1
        if status >= 3:
            prefix_successes[2] += 1

        for protocol in PROTOCOLS:
            if status == 0:
                if protocol == "P0":
                    msg_ids = (None, None, None)
                elif protocol == "P1":
                    msg_ids = (nearest_id, None, None)
                else:
                    msg_ids = (best_id, None, None)
            else:
                msg_ids = ids

            streams[protocol].append(
                encode(protocol, status, *msg_ids, M)
            )

    assert sum(path_counts.values()) == trials

    # Concatenate actual messages into one bitstream per protocol.
    bitstreams = {
        p: "".join(streams[p])
        for p in PROTOCOLS
    }

    # Independently parse the concatenated bitstreams and reconstruct.
    distortion_errors = {
        p: np.zeros(3, dtype=np.int64)
        for p in PROTOCOLS
    }

    actual_total_bits = {}
    actual_control_bits = {}
    actual_index_bits = {}

    for protocol in PROTOCOLS:
        stream = bitstreams[protocol]
        offset = 0

        for source in sources:
            decoded, offset = decode_one(
                stream, offset, protocol, codebooks, M
            )

            for layer in range(3):
                distortion_errors[protocol][layer] += int(
                    np.sum(source != decoded[layer])
                )

        assert offset == len(stream), (
            f"N={N}, seed={seed}, {protocol}: "
            "unconsumed trailing bits"
        )

        actual_total_bits[protocol] = len(stream)
        actual_control_bits[protocol] = 2 * trials
        actual_index_bits[protocol] = (
            actual_total_bits[protocol]
            - actual_control_bits[protocol]
        )

    distortions = {
        p: (
            distortion_errors[p] / (trials * N)
        ).tolist()
        for p in PROTOCOLS
    }

    # Verify against the frozen 07D per-seed results.
    expected = {
        "P0": drow["baseline_system_distortion"],
        "P1": drow["nearest_base_system_distortion"],
        "P2": drow["best_of_two_system_distortion"],
    }

    for p in PROTOCOLS:
        assert np.allclose(
            distortions[p],
            np.asarray(expected[p], dtype=float),
            rtol=0,
            atol=1e-12,
        ), f"N={N}, seed={seed}: {p} distortion mismatch"

    # Exact accounting identities.
    S0, S1, S2 = prefix_successes

    expected_P0_index = (
        S0 * b0 + S1 * b1 + S2 * b2
    )
    expected_fallback_extra = (trials - S0) * b0

    assert actual_index_bits["P0"] == expected_P0_index

    assert actual_index_bits["P1"] == (
        expected_P0_index + expected_fallback_extra
    )
    assert actual_index_bits["P2"] == (
        expected_P0_index + expected_fallback_extra
    )

    assert actual_total_bits["P1"] == actual_total_bits["P2"]

    return {
        "N": N,
        "seed": seed,
        "trials": trials,
        "M0": M0,
        "M1": M1,
        "M2": M2,
        "b0": b0,
        "b1": b1,
        "b2": b2,
        "path_counts": path_counts,
        "prefix_successes": prefix_successes,
        "distortions": distortions,
        "index_bits": actual_index_bits,
        "control_bits": actual_control_bits,
        "total_bits": actual_total_bits,
        "bits_per_block": {
            p: actual_total_bits[p] / trials
            for p in PROTOCOLS
        },
        "bits_per_symbol": {
            p: actual_total_bits[p] / (trials * N)
            for p in PROTOCOLS
        },
        "P0_index_formula_bits": expected_P0_index,
        "fallback_extra_bits": expected_fallback_extra,
        "P1_equals_P2_message_length": True,
        "matches_07D_distortion": True,
        "bitstream_fully_consumed": True,
    }


all_rows = []
flat_rows = []

for N in (4, 8, 12):
    a_path = ROOT / f"experiment07A_v2_scaled_N{N}" / "summary.csv"
    d_path = ROOT / f"experiment07D_N{N}" / "comparison.json"

    with a_path.open(newline="") as f:
        a_rows = list(csv.DictReader(f))

    d_rows = json.loads(d_path.read_text())["rows"]

    a_by_seed = {int(r["seed"]): r for r in a_rows}
    d_by_seed = {int(r["seed"]): r for r in d_rows}

    assert set(a_by_seed) == set(d_by_seed) == set(range(5))

    print("\n" + "=" * 72)
    print(f"07E-4 REAL-PATH JOINT AUDIT — N={N}")
    print("=" * 72)

    n_rows = []

    for seed in range(5):
        row = audit_seed(
            N, seed, a_by_seed[seed], d_by_seed[seed]
        )
        n_rows.append(row)
        all_rows.append(row)

        print(
            f"seed={seed}: "
            f"paths={row['path_counts']}, "
            f"bits/block={row['bits_per_block']}, "
            f"D_P2={row['distortions']['P2']}"
        )

    for p in PROTOCOLS:
        rates = np.array([
            r["bits_per_symbol"][p] for r in n_rows
        ])
        block_bits = np.array([
            r["bits_per_block"][p] for r in n_rows
        ])
        D = np.array([
            r["distortions"][p] for r in n_rows
        ])

        print(
            f"{p}: rate={rates.mean():.8f} "
            f"+/- {rates.std(ddof=1):.8f} bits/symbol; "
            f"bits/block={block_bits.mean():.8f}; "
            f"D={D.mean(axis=0)}"
        )

    assert all(
        r["P1_equals_P2_message_length"]
        for r in n_rows
    )
    assert all(r["matches_07D_distortion"] for r in n_rows)

    print("PASS: all 5 seeds match 07D.")
    print("PASS: bitstream lengths match exact index formulas.")
    print("PASS: P1 and P2 have identical message lengths.")

    for r in n_rows:
        for p in PROTOCOLS:
            flat_rows.append({
                "N": N,
                "seed": r["seed"],
                "protocol": p,
                "bits_per_block": r["bits_per_block"][p],
                "bits_per_symbol": r["bits_per_symbol"][p],
                "index_bits_per_block": (
                    r["index_bits"][p] / r["trials"]
                ),
                "control_bits_per_block": (
                    r["control_bits"][p] / r["trials"]
                ),
                "D0": r["distortions"][p][0],
                "D1": r["distortions"][p][1],
                "D2": r["distortions"][p][2],
            })


json_path = OUTPUT / "joint_rate_distortion.json"
csv_path = OUTPUT / "joint_rate_distortion.csv"

json_path.write_text(json.dumps({
    "experiment": "07E-4",
    "description": (
        "Real-path binary serialization, parsing, "
        "communication accounting, and distortion audit"
    ),
    "records": all_rows,
    "scope": [
        "Actual 07A-V2 path decisions",
        "Actual P0/P1/P2 per-block binary messages",
        "Concatenated bitstream parsing",
        "Two-bit path status per block",
        "Exact index payload accounting",
        "Per-seed reproduction of 07D distortions",
        "No physical channel coding",
        "No framing, synchronization, checksum, or feedback overhead",
    ],
}, indent=2))

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(flat_rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(flat_rows)

print("\n" + "=" * 72)
print("07E-4 COMPLETE")
print("Seed-run records:", len(all_rows))
print("Protocol rows:", len(flat_rows))
print("JSON:", json_path)
print("CSV:", csv_path)
print("ALL JOINT RATE-DISTORTION CHECKS PASSED")
print("=" * 72)
