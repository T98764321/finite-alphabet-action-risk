#!/usr/bin/env python3
"""Preregistered 8-bit layered-code design with development/held-out seeds.

Development seeds compare 12 prespecified layered designs against a matched-rate
flat code. A deterministic rule selects one design. Only that selected design
and the flat comparator are evaluated on independent held-out seed clusters.
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import numpy as np

H = np.array([[3.0, 1.2, 0.6], [1.2, 2.0, 0.7], [0.6, 0.7, 1.0]])
RADIUS = math.sqrt(1.52)
DELTA = 0.01
RHO = 0.02
SIGMA_Y = 0.005
NS = (24, 48, 96)
SCENARIOS = {
    "none": (0.0, 0.0, 0.0),
    "mild_progressive": (0.05, 0.10, 0.20),
    "base_loss_stress": (0.25, 0.10, 0.05),
}
# All allocations have exactly 8 offered bits per source block and 256 paths.
ALLOCATIONS = {
    "base_heavy": (16, 4, 4),       # 4 + 2 + 2 bits
    "balanced": (8, 8, 4),         # 3 + 3 + 2 bits
    "enhancement_heavy": (8, 4, 8),# 3 + 2 + 3 bits
}
Q_PAIRS = ((0.05, 0.01), (0.05, 0.05), (0.15, 0.01), (0.15, 0.05))
DESIGNS = [(a, dc, dg) for a in ALLOCATIONS for dc, dg in Q_PAIRS]
DEV_SEEDS = 8
HELDOUT_SEEDS = 20


def geometry():
    vals, vecs = np.linalg.eigh(H)
    hinv = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    B = np.eye(3) - 0.5 * hinv
    v2, v3 = vecs[:, 1], vecs[:, 2]
    w = np.stack([v3, -0.5*v3 + (math.sqrt(3)/2)*v2,
                  -0.5*v3 - (math.sqrt(3)/2)*v2])
    centers = RADIUS * w
    actions = np.vstack([np.zeros(3), (B @ centers.T).T])
    return B, centers, actions


def mutate(parent, d, rng):
    child = parent.copy()
    mask = rng.random(parent.shape) < d
    alt = rng.integers(0, 3, size=parent.shape)
    child[mask] = (alt + (alt >= parent))[mask]
    return child


def make_codebooks(n, allocation, dc, dg, rng):
    m0, m1, m2 = allocation
    base = rng.integers(0, 4, size=(m0, n), dtype=np.int8)
    child = np.empty((m0, m1, n), dtype=np.int8)
    grand = np.empty((m0, m1, m2, n), dtype=np.int8)
    for i in range(m0):
        for j in range(m1):
            child[i, j] = mutate(base[i], dc, rng)
            for k in range(m2):
                grand[i, j, k] = mutate(child[i, j], dg, rng)
    return base, child, grand


def sample_states(labels, rng, centers):
    y = np.empty((len(labels), 3), dtype=float)
    for t, label in enumerate(labels):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        if label == 0:
            radius = RHO * rng.random() ** (1/3)
            y[t] = radius * direction
        else:
            w = centers[label - 1] / RADIUS
            radius = (DELTA/2) * rng.random() ** (1/3)
            y[t] = (RADIUS - DELTA/2) * w + radius * direction
    return y


def encode(source, base, child, grand, q):
    q0, q1, q2 = q
    w0 = (1-q0)*q1
    w1 = (1-q0)*(1-q1)*q2
    w2 = (1-q0)*(1-q1)*(1-q2)
    d0 = np.count_nonzero(base != source, axis=1)
    d1 = np.count_nonzero(child != source[None, None, :], axis=2)
    d2 = np.count_nonzero(grand != source[None, None, None, :], axis=3)
    cost = w0*d0[:, None, None] + w1*d1[:, :, None] + w2*d2
    i, j, k = np.unravel_index(int(np.argmin(cost)), cost.shape)
    return (base[i].copy(), child[i, j].copy(), grand[i, j, k].copy())


def encode_base_only(source, base):
    distances = np.count_nonzero(base != source[None, :], axis=1)
    return base[int(np.argmin(distances))].copy()


def decode_layered(u, q, recs):
    # If Base is erased, fallback action 0 is used. Later packets are unusable.
    if u[0] < q[0]:
        return np.zeros(recs[0].shape, dtype=np.int8)
    if u[1] < q[1]:
        return recs[0]
    if u[2] < q[2]:
        return recs[1]
    return recs[2]


def decode_base_only(u, q, recs):
    # Same Base-erasure fallback as layered, but enhancement packets are ignored.
    if u[0] < q[0]:
        return np.zeros(recs[0].shape, dtype=np.int8)
    return recs[0]


def nearest_flat(source, flat):
    # Deterministic first-index tie break, using only the public codebook.
    matches = (flat == source[None, :]).sum(axis=1)
    return flat[int(np.argmax(matches))].copy()


def metric_counts(source, rec, y, noise, B, actions):
    err = rec != source
    exceptional = err & (source > 0) & (rec == 0)
    ordinary = err & ~exceptional
    yn = actions[rec.astype(np.int64)] - y @ B.T + noise
    v0 = 0.5*np.sum(y*y, axis=1)
    v1 = 0.5*np.sum(yn*yn, axis=1)
    lyap = v1 > (0.7*v0 + 0.15)
    return {
        "n_symbols": int(source.size),
        "n_error": int(err.sum()),
        "n_exceptional": int(exceptional.sum()),
        "n_ordinary": int(ordinary.sum()),
        "n_lyap": int(lyap.sum()),
        "n_lyap_error": int((lyap & err).sum()),
        "n_lyap_ordinary": int((lyap & ordinary).sum()),
    }


def add_counts(dst, src):
    for k, v in src.items():
        dst[k] = dst.get(k, 0) + v


def summarize_counts(c):
    n = c["n_symbols"]
    ne = c["n_error"]
    no = c["n_ordinary"]
    return {
        "D_rec": c["n_error"]/n,
        "p_L": c["n_lyap"]/n,
        "eta": c["n_exceptional"]/ne if ne else float("nan"),
        "q": c["n_lyap_error"]/ne if ne else float("nan"),
        "q_G": c["n_lyap_ordinary"]/no if no else float("nan"),
        **c,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="operational_packet_erasure_v2_results")
    ap.add_argument("--dev-seeds", type=int, default=DEV_SEEDS)
    ap.add_argument("--heldout-seeds", type=int, default=HELDOUT_SEEDS)
    ap.add_argument("--blocks", type=int, default=100)
    ap.add_argument("--N", type=int, nargs="+", default=list(NS))
    args = ap.parse_args()
    if args.dev_seeds < 4 or args.heldout_seeds < 10 or args.blocks < 20:
        raise SystemExit("Require dev-seeds>=4, heldout-seeds>=10, blocks>=20")

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=False)
    B, centers, actions = geometry()
    rows = []
    total_seeds = args.dev_seeds + args.heldout_seeds

    # Development pass only. No held-out data are generated before selection.
    for n in args.N:
        for seed in range(args.dev_seeds):
            split = "development"
            # Source/state/noise randomness is independent of codebook generation.
            trial_rng = np.random.default_rng(710000 + 10007*seed + 101*n)
            source_blocks = trial_rng.integers(0, 4, size=(args.blocks, n), dtype=np.int8)
            states = [sample_states(src, trial_rng, centers) for src in source_blocks]
            noises = [trial_rng.normal(0.0, SIGMA_Y, size=(n, 3)) for _ in source_blocks]
            erasure_uniforms = trial_rng.random((args.blocks, len(SCENARIOS), 3))
            flat_rng = np.random.default_rng(810000 + 10009*seed + 103*n)
            flat = flat_rng.integers(0, 4, size=(256, n), dtype=np.int8)
            flat_recs = [nearest_flat(src, flat) for src in source_blocks]

            active_designs = DESIGNS

            for design_idx, (allocation_name, dc, dg) in enumerate(active_designs):
                allocation = ALLOCATIONS[allocation_name]
                design_id = f"{allocation_name}__dc{dc:.3f}__dg{dg:.3f}"
                crng = np.random.default_rng(910000 + 1000003*seed + 1009*n +
                                             97*allocation[0] + 31*allocation[1] +
                                             13*allocation[2] + int(dc*10000) + int(dg*100000))
                base, child, grand = make_codebooks(n, allocation, dc, dg, crng)
                b0, b1, b2 = (int(math.ceil(math.log2(x))) for x in allocation)
                btotal = b0+b1+b2
                accum = {(scenario, arm): {} for scenario in SCENARIOS
                         for arm in ("layered", "base_only", "base_only_opt", "flat")}
                for bi, source in enumerate(source_blocks):
                    flat_rec = flat_recs[bi]
                    y = states[bi]
                    noise = noises[bi]
                    base_only_opt_code = encode_base_only(source, base)
                    for si, (scenario, q_tuple) in enumerate(SCENARIOS.items()):
                        q = np.asarray(q_tuple, dtype=float)
                        recs = encode(source, base, child, grand, q)
                        u = erasure_uniforms[bi, si]
                        layered_rec = decode_layered(u, q, recs)
                        base_only_rec = decode_base_only(u, q, recs)
                        base_only_opt_rec = decode_base_only(
                            u, q, (base_only_opt_code,)
                        )
                        # Flat uses the same three packet-erasure events.
                        # Its 8-bit index is recoverable only if all fragments arrive.
                        flat_received = bool(np.all(u >= q))
                        flat_rec_used = flat_rec if flat_received else np.zeros(n, dtype=np.int8)
                        add_counts(accum[(scenario, "layered")], metric_counts(source, layered_rec, y, noise, B, actions))
                        add_counts(accum[(scenario, "base_only")], metric_counts(source, base_only_rec, y, noise, B, actions))
                        add_counts(accum[(scenario, "base_only_opt")], metric_counts(source, base_only_opt_rec, y, noise, B, actions))
                        add_counts(accum[(scenario, "flat")], metric_counts(source, flat_rec_used, y, noise, B, actions))
                for (scenario, arm), counts in accum.items():
                    vals = summarize_counts(counts)
                    q_tuple = SCENARIOS[scenario]
                    rows.append({
                        "split": split, "seed": seed, "N": n, "design_id": design_id,
                        "allocation": allocation_name, "M0": allocation[0],
                        "m1": allocation[1], "m2": allocation[2],
                        "d_child": dc, "d_grandchild": dg,
                        "b0": b0, "b1": b1, "b2": b2, "b_total": btotal,
                        "b_transmitted": (b0 if arm == "base_only_opt" else (8 if arm == "flat" else btotal)),
                        "R_offered_bits_per_symbol": (b0 if arm == "base_only_opt" else (8 if arm == "flat" else btotal))/n,
                        "arm": arm, "erasure_scenario": scenario,
                        "q0": q_tuple[0], "q1": q_tuple[1], "q2": q_tuple[2],
                        "sigma_y": SIGMA_Y, **vals,
                    })
            print(f"completed split={split} N={n} seed={seed+1}/{total_seeds}", flush=True)

        # After all development seeds for this N, selection is global across N;
        # held-out seeds are intentionally processed only after all N development
        # runs, so selection is created in a separate development-only pass below.
        if n != args.N[-1] and args.dev_seeds > 0:
            pass

    # The design selection is computed using development rows only. The selection
    # rule is fixed in advance: average over N at mild_progressive; require the
    # layered-minus-flat mean p_L increase <= 0.02; among feasible candidates,
    # minimize mean D_rec. If none is feasible, choose minimum D_rec and flag it.
    dev = [r for r in rows if r["split"] == "development"]
    # Held-out rows cannot be generated until selection is fixed. The run above
    # therefore must not include held-out seeds; guard against accidental misuse.
    if any(r["split"] == "heldout" for r in rows):
        raise RuntimeError("Internal ordering error: held-out data generated before selection")

    by_design = {}
    for r in dev:
        if r["erasure_scenario"] != "mild_progressive":
            continue
        by_design.setdefault(r["design_id"], {"layered_D": [], "flat_D": [], "layered_pL": [], "flat_pL": []})
        z = by_design[r["design_id"]]
        if r["arm"] == "layered":
            z["layered_D"].append(r["D_rec"])
            z["layered_pL"].append(r["p_L"])
        elif r["arm"] == "flat":
            z["flat_D"].append(r["D_rec"])
            z["flat_pL"].append(r["p_L"])
    candidates = []
    for did, z in by_design.items():
        d = float(np.mean(z["layered_D"]))
        flat_d = float(np.mean(z["flat_D"]))
        pl_gap = float(np.mean(z["layered_pL"]) - np.mean(z["flat_pL"]))
        candidates.append({"design_id": did, "mean_D_rec": d, "flat_mean_D_rec": flat_d,
                           "mean_pL_gap": pl_gap, "feasible_pL_gap_le_0p02": pl_gap <= 0.02})
    feasible = [x for x in candidates if x["feasible_pL_gap_le_0p02"]]
    pool = feasible if feasible else candidates
    best = min(pool, key=lambda x: (x["mean_D_rec"], x["design_id"]))
    selected = next(x for x in DESIGNS if f"{x[0]}__dc{x[1]:.3f}__dg{x[2]:.3f}" == best["design_id"])
    selection = {
        "selection_rule": "Among 12 prespecified designs, retain those with development mean p_L(layered)-p_L(flat)<=0.02 under mild_progressive, then minimize development mean D_rec averaged equally over N and seeds. If none feasible, minimize D_rec and flag no feasible candidate.",
        "development_seeds": args.dev_seeds,
        "heldout_seeds": args.heldout_seeds,
        "blocks_per_seed_condition": args.blocks,
        "selected_design": {"design_id": best["design_id"], "allocation": selected[0],
                            "d_child": selected[1], "d_grandchild": selected[2]},
        "selected_candidate_development_metrics": best,
        "any_feasible_candidate": bool(feasible),
        "all_development_candidates": candidates,
    }
    (out/"selection.json").write_text(json.dumps(selection, indent=2))

    # Held-out evaluation pass, now with selection frozen. Same seed/source/state
    # generators as the development pass, but disjoint seed indices.
    held_rows = []
    for n in args.N:
        for seed in range(args.dev_seeds, total_seeds):
            trial_rng = np.random.default_rng(710000 + 10007*seed + 101*n)
            source_blocks = trial_rng.integers(0, 4, size=(args.blocks, n), dtype=np.int8)
            states = [sample_states(src, trial_rng, centers) for src in source_blocks]
            noises = [trial_rng.normal(0.0, SIGMA_Y, size=(n, 3)) for _ in source_blocks]
            erasure_uniforms = trial_rng.random((args.blocks, len(SCENARIOS), 3))
            flat_rng = np.random.default_rng(810000 + 10009*seed + 103*n)
            flat = flat_rng.integers(0, 4, size=(256, n), dtype=np.int8)
            flat_recs = [nearest_flat(src, flat) for src in source_blocks]
            allocation_name, dc, dg = selected
            allocation = ALLOCATIONS[allocation_name]
            crng = np.random.default_rng(910000 + 1000003*seed + 1009*n +
                                         97*allocation[0] + 31*allocation[1] +
                                         13*allocation[2] + int(dc*10000) + int(dg*100000))
            base, child, grand = make_codebooks(n, allocation, dc, dg, crng)
            b0, b1, b2 = (int(math.ceil(math.log2(x))) for x in allocation)
            btotal = b0+b1+b2
            accum = {(scenario, arm): {} for scenario in SCENARIOS
                         for arm in ("layered", "base_only", "base_only_opt", "flat")}
            for bi, source in enumerate(source_blocks):
                flat_rec = flat_recs[bi]
                y, noise = states[bi], noises[bi]
                base_only_opt_code = encode_base_only(source, base)
                for si, (scenario, q_tuple) in enumerate(SCENARIOS.items()):
                    q = np.asarray(q_tuple, dtype=float)
                    recs = encode(source, base, child, grand, q)
                    u = erasure_uniforms[bi, si]
                    layered_rec = decode_layered(u, q, recs)
                    base_only_rec = decode_base_only(u, q, recs)
                    base_only_opt_rec = decode_base_only(
                        u, q, (base_only_opt_code,)
                    )
                    # Flat uses the same three packet-erasure events.
                    # Its 8-bit index is recoverable only if all fragments arrive.
                    flat_received = bool(np.all(u >= q))
                    flat_rec_used = flat_rec if flat_received else np.zeros(n, dtype=np.int8)
                    add_counts(accum[(scenario, "layered")], metric_counts(source, layered_rec, y, noise, B, actions))
                    add_counts(accum[(scenario, "base_only")], metric_counts(source, base_only_rec, y, noise, B, actions))
                    add_counts(accum[(scenario, "base_only_opt")], metric_counts(source, base_only_opt_rec, y, noise, B, actions))
                    add_counts(accum[(scenario, "flat")], metric_counts(source, flat_rec_used, y, noise, B, actions))
            for (scenario, arm), counts in accum.items():
                vals = summarize_counts(counts)
                q_tuple = SCENARIOS[scenario]
                held_rows.append({
                    "split": "heldout", "seed": seed, "N": n,
                    "design_id": best["design_id"], "allocation": allocation_name,
                    "M0": allocation[0], "m1": allocation[1], "m2": allocation[2],
                    "d_child": dc, "d_grandchild": dg,
                    "b0": b0, "b1": b1, "b2": b2, "b_total": btotal,
                    "b_transmitted": (b0 if arm == "base_only_opt" else (8 if arm == "flat" else btotal)),
                    "R_offered_bits_per_symbol": (b0 if arm == "base_only_opt" else (8 if arm == "flat" else btotal))/n,
                    "arm": arm, "erasure_scenario": scenario,
                    "q0": q_tuple[0], "q1": q_tuple[1], "q2": q_tuple[2],
                    "sigma_y": SIGMA_Y, **vals,
                })
            print(f"completed heldout N={n} seed={seed+1}/{total_seeds}", flush=True)

    # Write development and held-out data separately; the held-out file contains
    # only the frozen selected design and its flat comparator.
    def write_csv(path, data):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader(); w.writerows(data)
    write_csv(out/"development_all_candidates.csv", dev)
    write_csv(out/"heldout_selected_vs_flat.csv", held_rows)
    summary = []
    for split_name, data in (("development", dev), ("heldout", held_rows)):
        groups = {}
        for r in data:
            key = (r["split"], r["design_id"], r["N"], r["erasure_scenario"], r["arm"])
            groups.setdefault(key, []).append(r)
        for key, group in groups.items():
            row = dict(zip(("split", "design_id", "N", "erasure_scenario", "arm"), key))
            row["n_seed_clusters"] = len(group)
            for metric in ("D_rec", "p_L", "eta", "q", "q_G"):
                vals = np.asarray([g[metric] for g in group], dtype=float)
                vals = vals[np.isfinite(vals)]
                row[metric+"_mean"] = float(vals.mean()) if len(vals) else float("nan")
                row[metric+"_sd_seed"] = float(vals.std(ddof=1)) if len(vals)>1 else float("nan")
            summary.append(row)
    write_csv(out/"summary.csv", summary)
    print("Selection:", json.dumps(selection, sort_keys=True), flush=True)
    print("Wrote", out, flush=True)

if __name__ == "__main__":
    main()
