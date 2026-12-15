#!/usr/bin/env python3
"""Finite-block operational layered-vs-flat packet-erasure experiment.

Each layered packet carries a local branch index: Base carries k0, Enhancement 1
carries k1 conditional on k0, and Enhancement 2 carries k2 conditional on (k0,k1).
Only a contiguous received prefix can be decoded.
The decoder uses only received packets, the erasure pattern, and the public
codebook. The flat arm sends one fixed-length index packet at the same total
offered-bit budget and with a packet-erasure probability chosen to match the
layered arm's expected received-bit fraction.
"""
from __future__ import annotations
import argparse, csv, math
from pathlib import Path
import numpy as np

H = np.array([[3.0, 1.2, 0.6], [1.2, 2.0, 0.7], [0.6, 0.7, 1.0]])
RADIUS = math.sqrt(1.52)
DELTA = 0.01
RHO = 0.02
D_CHILD = 0.10
D_GRANDCHILD = 0.02
NOISE_LEVELS = (0.0, 0.005)
ERASURE_SCENARIOS = {
    "none": (0.0, 0.0, 0.0),
    "mild_progressive": (0.05, 0.10, 0.20),
    "uniform_moderate": (0.20, 0.20, 0.20),
    "base_loss_stress": (0.25, 0.10, 0.05),
}
CONFIGS = {
    "baseline": (4, 2, 2),
    "base_x2": (8, 2, 2),
    "enh1_x2": (4, 4, 2),
    "enh2_x2": (4, 2, 4),
}
FALLBACKS = (0, 1, 2)


def geometry():
    vals, vecs = np.linalg.eigh(H)
    h_inv_sqrt = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    B = np.eye(3) - 0.5 * h_inv_sqrt
    v2, v3 = vecs[:, 1], vecs[:, 2]
    w = np.stack([
        v3,
        -0.5 * v3 + (math.sqrt(3.0) / 2.0) * v2,
        -0.5 * v3 - (math.sqrt(3.0) / 2.0) * v2,
    ])
    centers = RADIUS * w
    actions = np.vstack([np.zeros(3), (B @ centers.T).T])
    return B, centers, actions


def mutate(parent: np.ndarray, d: float, rng: np.random.Generator) -> np.ndarray:
    child = parent.copy()
    mask = rng.random(parent.shape) < d
    alt = rng.integers(0, 3, size=parent.shape)
    replacement = alt + (alt >= parent)
    child[mask] = replacement[mask]
    return child


def make_codebooks(n: int, m0: int, m1: int, m2: int, b_total: int,
                   rng: np.random.Generator):
    base = rng.integers(0, 4, size=(m0, n), dtype=np.int8)
    child = np.empty((m0, m1, n), dtype=np.int8)
    grand = np.empty((m0, m1, m2, n), dtype=np.int8)
    for a in range(m0):
        for b in range(m1):
            child[a, b] = mutate(base[a], D_CHILD, rng)
            for c in range(m2):
                grand[a, b, c] = mutate(child[a, b], D_GRANDCHILD, rng)
    flat = rng.integers(0, 4, size=(1 << b_total, n), dtype=np.int8)
    return base, child, grand, flat


def sample_states(labels: np.ndarray, rng: np.random.Generator, centers: np.ndarray):
    n = labels.size
    y = np.empty((n, 3), dtype=float)
    for t, label in enumerate(labels):
        if label == 0:
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            radius = RHO * rng.random() ** (1.0 / 3.0)
            y[t] = radius * direction
        else:
            w = centers[label - 1] / RADIUS
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            radius = (DELTA / 2.0) * rng.random() ** (1.0 / 3.0)
            y[t] = (RADIUS - DELTA / 2.0) * w + radius * direction
    return y


def encode_one(source, base, child, grand, q):
    # Choose a path to minimize expected Hamming distortion under the known
    # packet-erasure law. The fallback contribution is path-independent.
    q0, q1, q2 = q
    w0 = (1.0 - q0) * q1
    w1 = (1.0 - q0) * (1.0 - q1) * q2
    w2 = (1.0 - q0) * (1.0 - q1) * (1.0 - q2)
    d0 = np.count_nonzero(base != source, axis=1)
    d1 = np.count_nonzero(child != source[None, None, :], axis=2)
    d2 = np.count_nonzero(grand != source[None, None, None, :], axis=3)
    cost = w0 * d0[:, None, None] + w1 * d1[:, :, None] + w2 * d2
    k0, k1, k2 = np.unravel_index(int(np.argmin(cost)), cost.shape)
    # Each enhancement index is local to its decoded parent prefix.
    return int(k0), int(k1), int(k2)


def decode_layered(u, q, reconstructions, fallback):
    if u[0] < q[0]:
        return np.full(reconstructions[0].shape, fallback, dtype=np.int8)
    if u[1] < q[1]:
        return reconstructions[0]
    if u[2] < q[2]:
        return reconstructions[1]
    return reconstructions[2]


def metrics(source, reconstruction, y, noise, B, actions):
    action = reconstruction.astype(np.int64)
    action_error = action != source
    exceptional = action_error & (source > 0) & (action == 0)
    ordinary = action_error & ~exceptional
    y_next = actions[action] - y @ B.T + noise
    v_now = 0.5 * np.sum(y * y, axis=1)
    v_next = 0.5 * np.sum(y_next * y_next, axis=1)
    lyap = v_next > (0.7 * v_now + 0.15)
    nerr = int(action_error.sum())
    nh = int(exceptional.sum())
    ng = int(ordinary.sum())
    nlyap_err = int((lyap & action_error).sum())
    nlyap_g = int((lyap & ordinary).sum())
    return {
        "D_rec": float(np.mean(reconstruction != source)),
        "P_e": float(np.mean(action_error)),
        "p_L": float(np.mean(lyap)),
        "eta": float(nh / nerr) if nerr else float("nan"),
        "q": float(nlyap_err / nerr) if nerr else float("nan"),
        "q_G": float(nlyap_g / ng) if ng else float("nan"),
        "N_error": nerr,
        "N_exceptional": nh,
        "N_ordinary": ng,
        "N_L_inter_error": nlyap_err,
        "N_L_inter_ordinary": nlyap_g,
    }


def fano_lb(pe):
    if pe <= 0.0 or pe >= 1.0:
        h = 0.0
    else:
        h = -pe * math.log2(pe) - (1.0 - pe) * math.log2(1.0 - pe)
    return max(0.0, 2.0 - h - pe * math.log2(3.0))


def run(outdir: Path, seeds: int, blocks: int, ns, seed_start: int):
    outdir.mkdir(parents=True, exist_ok=True)
    B, centers, actions = geometry()
    rows = []
    for n in ns:
        for config, (m0, m1, m2) in CONFIGS.items():
            # Local branching indices: each enhancement index is conditional on its prefix.
            L0, L1, L2 = m0, m1, m2
            b0, b1, b2 = (math.ceil(math.log2(x)) for x in (L0, L1, L2))
            btotal = b0 + b1 + b2
            rate = btotal / n
            qvecs = list(ERASURE_SCENARIOS.items())
            for seed in range(seed_start, seed_start + seeds):
                code_rng = np.random.default_rng(810000 + 1009 * seed + 31 * n + m0 * 7 + m1 * 3 + m2)
                base, child, grand, flat = make_codebooks(n, m0, m1, m2, btotal, code_rng)
                trial_rng = np.random.default_rng(910000 + 2017 * seed + 43 * n + m0 * 11 + m1 * 5 + m2)
                source_blocks = trial_rng.integers(0, 4, size=(blocks, n), dtype=np.int8)
                flat_indices = np.empty(blocks, dtype=np.int64)
                # Batch the flat nearest-neighbour search to avoid one large allocation per block.
                for lo in range(0, blocks, 16):
                    hi = min(blocks, lo + 16)
                    matches = (flat[None, :, :] == source_blocks[lo:hi, None, :]).sum(axis=2)
                    flat_indices[lo:hi] = np.argmax(matches, axis=1)
                # Seed-level accumulators preserve the seed as the inferential unit.
                accum = {}
                for scenario, q in qvecs:
                    qflat = (b0 * q[0] + b1 * q[1] + b2 * q[2]) / btotal
                    for sigma in NOISE_LEVELS:
                        for fallback in FALLBACKS:
                            for arm in ("layered", "flat"):
                                key = (scenario, sigma, fallback, arm)
                                accum[key] = {k: 0.0 for k in (
                                    "D_rec", "P_e", "p_L", "N_error", "N_exceptional",
                                    "N_ordinary", "N_L_inter_error", "N_L_inter_ordinary",
                                    "received_bits", "blocks")}
                for block_index in range(blocks):
                    source = source_blocks[block_index]
                    y = sample_states(source, trial_rng, centers)
                    flat_idx = int(flat_indices[block_index])
                    flat_rec = flat[flat_idx].copy()
                    uniforms = trial_rng.random(4)
                    noises = {sigma: (np.zeros((n, 3)) if sigma == 0 else trial_rng.normal(0.0, sigma, size=(n, 3))) for sigma in NOISE_LEVELS}
                    for scenario, q in qvecs:
                        q = np.asarray(q)
                        k0, k1, k2 = encode_one(source, base, child, grand, q)
                        recs = (base[k0].copy(), child[k0, k1].copy(), grand[k0, k1, k2].copy())
                        qflat = (b0 * q[0] + b1 * q[1] + b2 * q[2]) / btotal
                        layered_u = uniforms[:3]
                        flat_u = uniforms[3]
                        recv = np.array([layered_u[i] >= q[i] for i in range(3)], dtype=bool)
                        received_bits = float(b0 * recv[0] + b1 * recv[1] + b2 * recv[2])
                        for sigma in NOISE_LEVELS:
                            noise = noises[sigma]
                            for fallback in FALLBACKS:
                                # The fallback is used only when every packet is erased.
                                layered_rec = decode_layered(layered_u, q, recs, fallback)
                                flat_rec_used = flat_rec if flat_u >= qflat else np.full(n, fallback, dtype=np.int8)
                                for arm, reconstruction in (("layered", layered_rec), ("flat", flat_rec_used)):
                                    m = metrics(source, reconstruction, y, noise, B, actions)
                                    key = (scenario, sigma, fallback, arm)
                                    a = accum[key]
                                    a["D_rec"] += m["D_rec"]
                                    a["P_e"] += m["P_e"]
                                    a["p_L"] += m["p_L"]
                                    for field in ("N_error", "N_exceptional", "N_ordinary", "N_L_inter_error", "N_L_inter_ordinary"):
                                        a[field] += m[field]
                                    a["received_bits"] += received_bits if arm == "layered" else (btotal if flat_u >= qflat else 0.0)
                                    a["blocks"] += 1
                for (scenario, sigma, fallback, arm), a in accum.items():
                    total_symbols = blocks * n
                    nerr = int(a["N_error"])
                    nh = int(a["N_exceptional"])
                    ng = int(a["N_ordinary"])
                    nli = int(a["N_L_inter_error"])
                    nlg = int(a["N_L_inter_ordinary"])
                    q_emp = nli / nerr if nerr else float("nan")
                    eta_emp = nh / nerr if nerr else float("nan")
                    qg_emp = nlg / ng if ng else float("nan")
                    pe = a["P_e"] / blocks
                    drec = a["D_rec"] / blocks
                    pl = a["p_L"] / blocks
                    rows.append({
                        "N": n, "config": config, "seed": seed, "blocks": blocks,
                        "M0": m0, "children_per_base": m1, "grandchildren_per_child": m2,
                        "L0": L0, "L1_prefix": L1, "L2_prefix": L2,
                        "b0": b0, "b1": b1, "b2": b2, "b_total": btotal,
                        "R_offered_bits_per_symbol": rate,
                        "arm": arm, "erasure_scenario": scenario,
                        "q0": ERASURE_SCENARIOS[scenario][0],
                        "q1": ERASURE_SCENARIOS[scenario][1],
                        "q2": ERASURE_SCENARIOS[scenario][2],
                        "q_flat": (b0 * ERASURE_SCENARIOS[scenario][0] + b1 * ERASURE_SCENARIOS[scenario][1] + b2 * ERASURE_SCENARIOS[scenario][2]) / btotal,
                        "sigma_y": sigma, "fallback_action": fallback,
                        "D_rec": drec, "P_e": pe, "p_L": pl,
                        "eta": eta_emp, "q": q_emp, "q_G": qg_emp,
                        "fano_rhs_plugin_at_empirical_Pe": fano_lb(pe),
                        "mean_received_bits_per_block": a["received_bits"] / blocks,
                        "N_error": nerr, "N_exceptional": nh, "N_ordinary": ng,
                        "N_L_inter_error": nli, "N_L_inter_ordinary": nlg,
                    })
                print(f"completed N={n} config={config} seed={seed+1}/{seeds}", flush=True)
    path = outdir / "operational_packet_erasure_seed_results.csv"
    fields = list(rows[0])
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    # Equal-seed descriptive summary. No symbol-level iid inference is used.
    summary_keys = ("N", "config", "arm", "erasure_scenario", "sigma_y", "fallback_action")
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in summary_keys)
        grouped.setdefault(key, []).append(row)
    summary = []
    metrics_cols = ("R_offered_bits_per_symbol", "D_rec", "P_e", "p_L", "eta", "q", "q_G", "fano_rhs_plugin_at_empirical_Pe", "mean_received_bits_per_block")
    for key, group in grouped.items():
        item = dict(zip(summary_keys, key))
        item["n_seed_clusters"] = len(group)
        for col in metrics_cols:
            vals = np.array([float(x[col]) for x in group], dtype=float)
            vals = vals[np.isfinite(vals)]
            item[col + "_mean"] = float(vals.mean()) if len(vals) else float("nan")
            item[col + "_sd_seed"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        summary.append(item)
    spath = outdir / "operational_packet_erasure_summary.csv"
    with spath.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader(); w.writerows(summary)
    print(f"Wrote {path}")
    print(f"Wrote {spath}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="operational_packet_erasure_results")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--blocks", type=int, default=100)
    ap.add_argument("--N", type=int, nargs="+", default=[12, 24, 48, 96])
    args = ap.parse_args()
    run(Path(args.outdir), args.seeds, args.blocks, args.N, args.seed_start)

if __name__ == "__main__":
    main()
