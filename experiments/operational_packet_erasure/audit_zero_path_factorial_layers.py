#!/usr/bin/env python3
import csv
import importlib.util
import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import ncx2

SPEC = importlib.util.spec_from_file_location(
    "ope", "run_operational_packet_erasure_v2_ablation2.py"
)
ope = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ope)

OUT = Path("zero_path_factorial_layer_audit")
OUT.mkdir(exist_ok=False)

N_VALUES = (24, 48, 96)
SEEDS = range(100, 120)
BLOCKS = 100

ALLOCATION = (16, 4, 4)
DC, DG = 0.15, 0.05

# The two prespecified held-out arms.
ARMS = (
    ("random", 0.01),
    ("random", 0.3),
    ("zero_path", 0.01),
    ("zero_path", 0.3),
)

B, CENTERS, ACTIONS = ope.geometry()


def estimate_risk_matrix():
    rng = np.random.default_rng(20261208)
    risk = np.zeros((4, 4), dtype=float)

    for s in range(4):
        batch_means = []

        for _ in range(20):
            labels = np.full(50000, s, dtype=np.int8)
            y = ope.sample_states(labels, rng, CENTERS)
            threshold = 0.7 * np.sum(y*y, axis=1) + 0.3

            row = []
            for r in range(4):
                z = ACTIONS[r] - y @ B.T
                z2 = np.sum(z*z, axis=1)
                p = ncx2.sf(
                    threshold / float(ope.SIGMA_Y)**2,
                    df=3,
                    nc=z2 / float(ope.SIGMA_Y)**2,
                )
                row.append(float(p.mean()))

            batch_means.append(row)

        risk[s] = np.mean(batch_means, axis=0)

    return risk


RISK = estimate_risk_matrix()


def make_anchored_codebook(base, child, grand, rng):
    b, c, g = base.copy(), child.copy(), grand.copy()

    b[0, :] = 0

    for j in range(c.shape[1]):
        c[0, j] = ope.mutate(b[0], DC, rng)
        if j == 0:
            c[0, j, :] = 0

        for k in range(g.shape[2]):
            g[0, j, k] = ope.mutate(c[0, j], DG, rng)
            if j == 0 and k == 0:
                g[0, j, k, :] = 0

    assert np.all(b[0] == 0)
    assert np.all(c[0, 0] == 0)
    assert np.all(g[0, 0, 0] == 0)

    return b, c, g


def encode_with_path(source, base, child, grand, q, lam):
    q0, q1, q2 = map(float, q)

    w0 = (1-q0)*q1
    w1 = (1-q0)*(1-q1)*q2
    w2 = (1-q0)*(1-q1)*(1-q2)

    d0 = np.count_nonzero(base != source, axis=1)
    d1 = np.count_nonzero(
        child != source[None, None, :], axis=2
    )
    d2 = np.count_nonzero(
        grand != source[None, None, None, :], axis=3
    )

    distortion = (
        w0*d0[:, None, None]
        + w1*d1[:, :, None]
        + w2*d2
    )

    r1 = np.sum(RISK[source[None, :], base], axis=1)
    r2 = np.sum(RISK[source[None, None, :], child], axis=2)
    r3 = np.sum(
        RISK[source[None, None, None, :], grand], axis=3
    )

    control = (
        w0*r1[:, None, None]
        + w1*r2[:, :, None]
        + w2*r3
    )

    i, j, k = np.unravel_index(
        int(np.argmin(distortion + lam*control)),
        distortion.shape
    )

    recs = (
        base[i].copy(),
        child[i, j].copy(),
        grand[i, j, k].copy()
    )
    return recs, (int(i), int(j), int(k))


def actual_events(source, rec, y, noise):
    yn = ACTIONS[rec.astype(np.int64)] - y @ B.T + noise
    event = (
        np.sum(yn*yn, axis=1)
        > 0.7*np.sum(y*y, axis=1) + 0.3
    )
    return event


def stage_name(u, q):
    q0, q1, q2 = q
    if u[0] < q0:
        return "base_erased"
    if u[1] < q1:
        return "base_only"
    if u[2] < q2:
        return "base_child"
    return "all_received"


def main():
    block_rows = []
    source_layer = defaultdict(
        lambda: {"symbols": 0, "errors": 0, "lyapunov_events": 0}
    )
    selection_rows = []

    for n in N_VALUES:
        for seed in SEEDS:
            trial_rng = np.random.default_rng(
                710000 + 10007*seed + 101*n
            )

            sources = trial_rng.integers(
                0, 4, size=(BLOCKS, n), dtype=np.int8
            )
            states = [
                ope.sample_states(src, trial_rng, CENTERS)
                for src in sources
            ]
            noises = [
                trial_rng.normal(
                    0.0, ope.SIGMA_Y, size=(n, 3)
                )
                for _ in sources
            ]
            uniforms = trial_rng.random(
                (BLOCKS, len(ope.SCENARIOS), 3)
            )

            crng = np.random.default_rng(
                910000 + 1000003*seed + 1009*n
                + 97*ALLOCATION[0]
                + 31*ALLOCATION[1]
                + 13*ALLOCATION[2]
                + int(DC*10000)
                + int(DG*100000)
            )

            base0, child0, grand0 = ope.make_codebooks(
                n, ALLOCATION, DC, DG, crng
            )
            base_anchor, child_anchor, grand_anchor = (
                make_anchored_codebook(
                    base0, child0, grand0, crng
                )
            )

            codebooks = {
                "random": (base0, child0, grand0),
                "zero_path": (
                    base_anchor, child_anchor, grand_anchor
                ),
            }

            for bi, source in enumerate(sources):
                y, noise = states[bi], noises[bi]

                for si, (scenario, q_tuple) in enumerate(
                    ope.SCENARIOS.items()
                ):
                    q = np.asarray(q_tuple, dtype=float)
                    u = uniforms[bi, si]
                    stage = stage_name(u, q)

                    for arm, lam in ARMS:
                        base, child, grand = codebooks[arm]
                        recs, path = encode_with_path(
                            source, base, child, grand, q, lam
                        )
                        rec = ope.decode_layered(u, q, recs)
                        events = actual_events(
                            source, rec, y, noise
                        )
                        symbol_errors = (rec != source)

                        # Only the zero_path arm has a designated anchor.
                        selected_anchor = (
                            arm == "zero_path" and path == (0, 0, 0)
                        )

                        block_rows.append({
                            "N": n,
                            "seed": seed,
                            "block": bi,
                            "scenario": scenario,
                            "arm": arm,
                            "lambda": lam,
                            "selected_i": path[0],
                            "selected_j": path[1],
                            "selected_k": path[2],
                            "selected_anchor": selected_anchor,
                            "decoder_stage": stage,
                            "D_rec": float(symbol_errors.mean()),
                            "p_L": float(events.mean()),
                            "source_zero_fraction": float(
                                np.mean(source == 0)
                            ),
                        })

                        selection_rows.append({
                            "N": n,
                            "seed": seed,
                            "scenario": scenario,
                            "arm": arm,
                            "selected_anchor": selected_anchor,
                        })

                        for s in range(4):
                            mask = source == s
                            if not np.any(mask):
                                continue

                            key = (
                                n, seed, scenario, arm, lam,
                                selected_anchor, stage, s
                            )
                            z = source_layer[key]
                            z["symbols"] += int(mask.sum())
                            z["errors"] += int(
                                symbol_errors[mask].sum()
                            )
                            z["lyapunov_events"] += int(
                                events[mask].sum()
                            )

            print(
                f"completed N={n}, held-out seed={seed}",
                flush=True
            )

    blocks = pd.DataFrame(block_rows)
    blocks.to_csv(OUT/"block_level.csv", index=False)

    selection = pd.DataFrame(selection_rows)
    selection.to_csv(OUT/"path_selection_block_level.csv", index=False)

    # Anchor selection frequency, by N and scenario.
    selected_summary = (
        selection[selection.arm == "zero_path"]
        .groupby(["N", "scenario", "seed"])
        .selected_anchor.mean()
        .rename("selection_rate")
        .reset_index()
    )
    selected_summary.to_csv(
        OUT/"anchor_selection_by_seed.csv", index=False
    )

    selection_agg = (
        selected_summary.groupby(["N", "scenario"])
        .selection_rate.agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    selection_agg.to_csv(
        OUT/"anchor_selection_summary.csv", index=False
    )

    # Conditional block metrics: selected anchor vs not selected.
    conditional = (
        blocks[blocks.arm == "zero_path"]
        .groupby([
            "N", "scenario", "selected_anchor"
        ])
        .agg(
            blocks=("p_L", "size"),
            mean_D_rec=("D_rec", "mean"),
            mean_p_L=("p_L", "mean"),
        )
        .reset_index()
    )
    conditional.to_csv(
        OUT/"selected_vs_not_selected.csv", index=False
    )

    # Source-symbol and decoder-stage decomposition.
    rows = []
    for key, value in source_layer.items():
        n, seed, scenario, arm, lam, selected, stage, source = key
        count = value["symbols"]
        rows.append({
            "N": n,
            "seed": seed,
            "scenario": scenario,
            "arm": arm,
            "lambda": lam,
            "selected_anchor": selected,
            "decoder_stage": stage,
            "source_symbol": source,
            "symbols": count,
            "errors": value["errors"],
            "lyapunov_events": value["lyapunov_events"],
            "distortion_rate": value["errors"]/count,
            "p_L_rate": value["lyapunov_events"]/count,
        })

    decomp = pd.DataFrame(rows)
    decomp.to_csv(OUT/"source_layer_decomposition.csv", index=False)

    # A concise primary-scenario summary.
    primary = blocks[
        blocks.scenario == "mild_progressive"
    ]
    primary_summary = (
        primary.groupby(["N", "arm"])
        .agg(
            blocks=("p_L", "size"),
            mean_D_rec=("D_rec", "mean"),
            mean_p_L=("p_L", "mean"),
        )
        .reset_index()
    )
    primary_summary.to_csv(
        OUT/"primary_arm_summary.csv", index=False
    )

    print("\n=== ANCHOR SELECTION FREQUENCY ===")
    print(selection_agg.to_string(index=False))

    print("\n=== SELECTED VS NOT SELECTED ===")
    print(
        conditional[
            conditional.scenario == "mild_progressive"
        ].to_string(index=False)
    )

    print("\n=== PRIMARY ARM SUMMARY ===")
    print(primary_summary.to_string(index=False))

    print("\n=== SOURCE/LAYER DECOMPOSITION: MILD PROGRESSIVE ===")
    print(
        decomp[
            (decomp.scenario == "mild_progressive")
            & (decomp.arm == "zero_path")
        ].to_string(index=False)
    )

    print("\nOutput:", OUT)


if __name__ == "__main__":
    main()
