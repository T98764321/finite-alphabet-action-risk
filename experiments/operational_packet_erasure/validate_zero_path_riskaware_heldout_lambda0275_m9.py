#!/usr/bin/env python3
import importlib.util
import csv
import json
import math
import numpy as np
from pathlib import Path

from scipy.stats import ncx2

ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "run_operational_packet_erasure_v2_ablation2.py"

if not SCRIPT.is_file():
    raise FileNotFoundError(f"Required experiment module not found: {SCRIPT}")

spec = importlib.util.spec_from_file_location("ope", SCRIPT)
if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load experiment module: {SCRIPT}")

ope = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ope)

OUT = Path("risk_aware_zero_path_heldout_lambda0275_m9")
OUT.mkdir(exist_ok=False)

N_VALUES = (24, 48, 96)
HELDOUT_SEEDS = 40
BLOCKS = 100

ALLOCATION = (16, 4, 4)
DC = 0.15
DG = 0.05

LAMBDAS = (0.0, 0.01, 0.275)
SCENARIOS = ope.SCENARIOS

B, centers, actions = ope.geometry()


def estimate_risk_matrix():
    rng = np.random.default_rng(20261208)
    result = np.zeros((4, 4), dtype=float)

    batch_count = 20
    batch_size = 50000
    sigma = float(ope.SIGMA_Y)

    for s in range(4):
        batch_means = np.zeros((batch_count, 4))

        for batch in range(batch_count):
            labels = np.full(batch_size, s, dtype=np.int8)
            y = ope.sample_states(labels, rng, centers)

            y2 = np.sum(y*y, axis=1)
            threshold = 0.7*y2 + 0.3

            for r in range(4):
                z = actions[r] - y @ B.T
                z2 = np.sum(z*z, axis=1)

                if sigma == 0:
                    risk = (z2 > threshold).astype(float)
                else:
                    risk = ncx2.sf(
                        threshold / sigma**2,
                        df=3,
                        nc=z2 / sigma**2
                    )

                batch_means[batch, r] = risk.mean()

        result[s] = batch_means.mean(axis=0)

    return result


RISK = estimate_risk_matrix()


ALPHAS = (0.6, 0.7, 0.8, 0.9)
TAUS = (0.10, 0.125, 0.15, 0.175, 0.20)

_original_metric_counts = ope.metric_counts

def metric_counts_m9(source, rec, y, noise, B, actions):
    counts = _original_metric_counts(source, rec, y, noise, B, actions)

    yn = actions[rec.astype(np.int64)] - y @ B.T + noise
    v0 = 0.5 * np.sum(y*y, axis=1)
    v1 = 0.5 * np.sum(yn*yn, axis=1)

    err = rec != source
    exceptional = err & (source > 0) & (rec == 0)
    ordinary = err & ~exceptional

    for alpha in ALPHAS:
        for tau in TAUS:
            key = f"n_lyap_a{alpha:.2f}_t{tau:.3f}"
            lyap = v1 > alpha*v0 + tau
            counts[key] = int(lyap.sum())
            counts[key + "_exceptional"] = int((lyap & exceptional).sum())
            counts[key + "_ordinary"] = int((lyap & ordinary).sum())

    return counts

ope.metric_counts = metric_counts_m9

def threshold_key(alpha, tau):
    return f"n_lyap_a{alpha:.2f}_t{tau:.3f}"


def add_zero_path(base, child, grand, dc, dg, rng):
    """Replace one root subtree while preserving its parent-child generation."""
    b = base.copy()
    c = child.copy()
    g = grand.copy()

    b[0, :] = 0

    # Regenerate only the subtree below root 0.
    # The designated child and grandchild form the exact zero path.
    for j in range(c.shape[1]):
        c[0, j] = ope.mutate(b[0], dc, rng)
        if j == 0:
            c[0, j, :] = 0

        for k in range(g.shape[2]):
            g[0, j, k] = ope.mutate(c[0, j], dg, rng)
            if j == 0 and k == 0:
                g[0, j, k, :] = 0

    assert np.all(b[0] == 0)
    assert np.all(c[0, 0] == 0)
    assert np.all(g[0, 0, 0] == 0)

    return b, c, g


def encode_riskaware(source, base, child, grand, q, risk, lam):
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

    # Expected distortion for the three received-packet outcomes.
    distortion = (
        w0*d0[:, None, None]
        + w1*d1[:, :, None]
        + w2*d2
    )

    # Expected control risk for the same outcomes.
    r1 = np.sum(risk[source[None, :], base], axis=1)
    r2 = np.sum(risk[source[None, None, :], child], axis=2)
    r3 = np.sum(
        risk[source[None, None, None, :], grand], axis=3
    )

    control = (
        w0*r1[:, None, None]
        + w1*r2[:, :, None]
        + w2*r3
    )

    objective = distortion + lam*control
    i, j, k = np.unravel_index(
        int(np.argmin(objective)), objective.shape
    )

    return (
        base[i].copy(),
        child[i, j].copy(),
        grand[i, j, k].copy()
    )


def expected_metrics(source, recs, q, risk):
    q0, q1, q2 = map(float, q)
    base, child, grand = recs

    distortion = (
        q0*np.count_nonzero(source != 0)
        + (1-q0)*q1*np.count_nonzero(source != base)
        + (1-q0)*(1-q1)*q2*np.count_nonzero(source != child)
        + (1-q0)*(1-q1)*(1-q2)*np.count_nonzero(source != grand)
    ) / source.size

    control = (
        q0*np.sum(risk[source, 0])
        + (1-q0)*q1*np.sum(risk[source, base])
        + (1-q0)*(1-q1)*q2*np.sum(risk[source, child])
        + (1-q0)*(1-q1)*(1-q2)*np.sum(risk[source, grand])
    ) / source.size

    return float(distortion), float(control)


def make_arm_codebooks(base, child, grand, arm, dc, dg, rng):
    if arm == "random":
        return base, child, grand
    if arm == "zero_path":
        return add_zero_path(base, child, grand, dc, dg, rng)
    raise ValueError(arm)


def main():
    print("Conditional risk matrix:")
    print(np.array2string(RISK, precision=12))

    rows = []
    m9_rows = []

    # Independent held-out evaluation only. No parameter selection.
    for n in N_VALUES:
        for seed in range(200, 200 + HELDOUT_SEEDS):
            trial_rng = np.random.default_rng(
                710000 + 10007*seed + 101*n
            )

            source_blocks = trial_rng.integers(
                0, 4, size=(BLOCKS, n), dtype=np.int8
            )
            states = [
                ope.sample_states(src, trial_rng, centers)
                for src in source_blocks
            ]
            noises = [
                trial_rng.normal(
                    0.0, ope.SIGMA_Y, size=(n, 3)
                )
                for _ in source_blocks
            ]
            erasure_uniforms = trial_rng.random(
                (BLOCKS, len(SCENARIOS), 3)
            )

            flat_rng = np.random.default_rng(
                810000 + 10009*seed + 103*n
            )
            flat = flat_rng.integers(
                0, 4, size=(256, n), dtype=np.int8
            )
            flat_recs = [
                ope.nearest_flat(src, flat)
                for src in source_blocks
            ]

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

            codebooks = {
                arm: make_arm_codebooks(
                    base0, child0, grand0, arm, DC, DG, crng
                )
                for arm in ("random", "zero_path")
            }

            # Accumulators retain the original block/seed clustering.
            accum = {
                (arm, lam, scenario): {}
                for arm in codebooks
                for lam in LAMBDAS
                for scenario in SCENARIOS
            }

            predictions = {
                (arm, lam, scenario): {"D": [], "P": []}
                for arm in codebooks
                for lam in LAMBDAS
                for scenario in SCENARIOS
            }

            flat_accum = {scenario: {} for scenario in SCENARIOS}

            for bi, source in enumerate(source_blocks):
                y = states[bi]
                noise = noises[bi]
                flat_rec = flat_recs[bi]

                for si, (scenario, q_tuple) in enumerate(
                    SCENARIOS.items()
                ):
                    q = np.asarray(q_tuple, dtype=float)
                    u = erasure_uniforms[bi, si]

                    flat_received = bool(np.all(u >= q))
                    flat_used = (
                        flat_rec if flat_received
                        else np.zeros(n, dtype=np.int8)
                    )

                    ope.add_counts(
                        flat_accum[scenario],
                        ope.metric_counts(
                            source, flat_used, y, noise, B, actions
                        )
                    )

                    for arm, (base, child, grand) in codebooks.items():
                        for lam in LAMBDAS:
                            if lam == 0.0:
                                recs = ope.encode(
                                    source, base, child, grand, q
                                )
                            else:
                                recs = encode_riskaware(
                                    source, base, child, grand,
                                    q, RISK, lam
                                )

                            decoded = ope.decode_layered(u, q, recs)

                            ope.add_counts(
                                accum[(arm, lam, scenario)],
                                ope.metric_counts(
                                    source, decoded, y, noise, B, actions
                                )
                            )

                            d_pred, p_pred = expected_metrics(
                                source, recs, q, RISK
                            )
                            predictions[(arm, lam, scenario)]["D"].append(
                                d_pred
                            )
                            predictions[(arm, lam, scenario)]["P"].append(
                                p_pred
                            )

            for scenario in SCENARIOS:
                flat_summary = ope.summarize_counts(
                    flat_accum[scenario]
                )

                for arm in codebooks:
                    for lam in LAMBDAS:
                        summary = ope.summarize_counts(
                            accum[(arm, lam, scenario)]
                        )
                        pred = predictions[(arm, lam, scenario)]

                        rows.append({
                            "N": n,
                            "seed": seed,
                            "arm": arm,
                            "lambda": lam,
                            "scenario": scenario,
                            "D_rec_observed": summary["D_rec"],
                            "p_L_observed": summary["p_L"],
                            "D_rec_predicted": float(np.mean(pred["D"])),
                            "p_L_predicted": float(np.mean(pred["P"])),
                            "flat_D_rec": flat_summary["D_rec"],
                            "flat_p_L": flat_summary["p_L"],
                        })
 
                        n_symbols = accum[(arm, lam, scenario)]["n_symbols"]
                        flat_n_symbols = flat_accum[scenario]["n_symbols"]

                        for alpha in ALPHAS:
                            for tau in TAUS:
                                key = threshold_key(alpha, tau)
                                layer_counts = accum[(arm, lam, scenario)]
                                flat_counts = flat_accum[scenario]

                                def ratio(num, den):
                                    return float(num / den) if den else float("nan")

                                layer_l_exc = layer_counts[key + "_exceptional"]
                                layer_l_ord = layer_counts[key + "_ordinary"]
                                flat_l_exc = flat_counts[key + "_exceptional"]
                                flat_l_ord = flat_counts[key + "_ordinary"]

                                p_layered = ratio(layer_counts[key], n_symbols)
                                p_flat = ratio(flat_counts[key], flat_n_symbols)

                                q_layered = ratio(
                                    layer_l_exc + layer_l_ord,
                                    layer_counts["n_error"]
                                )
                                qh_layered = ratio(
                                    layer_l_exc, layer_counts["n_exceptional"]
                                )
                                qg_layered = ratio(
                                    layer_l_ord, layer_counts["n_ordinary"]
                                )
                                eta_layered = ratio(
                                    layer_counts["n_exceptional"],
                                    layer_counts["n_error"]
                                )

                                q_flat = ratio(
                                    flat_l_exc + flat_l_ord,
                                    flat_counts["n_error"]
                                )
                                qh_flat = ratio(
                                    flat_l_exc, flat_counts["n_exceptional"]
                                )
                                qg_flat = ratio(
                                    flat_l_ord, flat_counts["n_ordinary"]
                                )
                                eta_flat = ratio(
                                    flat_counts["n_exceptional"],
                                    flat_counts["n_error"]
                                )

                                m9_rows.append({
                                    "N": n,
                                    "seed": seed,
                                    "arm": arm,
                                    "lambda": lam,
                                    "scenario": scenario,
                                    "alpha": alpha,
                                    "tau": tau,
                                    "p_L_observed": p_layered,
                                    "flat_p_L": p_flat,
                                    "p_L_gap_vs_flat": p_layered - p_flat,
                                    "q_observed": q_layered,
                                    "q_H_observed": qh_layered,
                                    "q_G_observed": qg_layered,
                                    "eta_observed": eta_layered,
                                    "flat_q": q_flat,
                                    "flat_q_H": qh_flat,
                                    "flat_q_G": qg_flat,
                                    "flat_eta": eta_flat,
                                    "D_rec_observed": summary["D_rec"],
                                    "flat_D_rec": flat_summary["D_rec"],
                                })

            print(
                f"completed N={n}, held-out seed={seed-199}/{HELDOUT_SEEDS}",
                flush=True
            )

    # Save all seed-cluster-level observations.
    with (OUT/"development_seed_metrics.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Equal weighting over N and development seed clusters.
    summary_rows = []
    for arm in ("random", "zero_path"):
        for lam in LAMBDAS:
            subset = [
                r for r in rows
                if r["arm"] == arm
                and r["lambda"] == lam
                and r["scenario"] == "mild_progressive"
            ]

            mean_d = float(np.mean([
                r["D_rec_observed"] for r in subset
            ]))
            mean_p = float(np.mean([
                r["p_L_observed"] for r in subset
            ]))
            mean_flat_p = float(np.mean([
                r["flat_p_L"] for r in subset
            ]))
            mean_pred_p = float(np.mean([
                r["p_L_predicted"] for r in subset
            ]))

            summary_rows.append({
                "arm": arm,
                "lambda": lam,
                "mean_D_rec": mean_d,
                "mean_p_L_observed": mean_p,
                "mean_p_L_predicted": mean_pred_p,
                "mean_flat_p_L": mean_flat_p,
                "observed_p_L_gap_vs_flat": mean_p-mean_flat_p,
                "feasible_gap_le_0p02": mean_p-mean_flat_p <= 0.02,
            })

    with (OUT/"lambda_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(summary_rows[0])
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # The held-out set is evaluation-only.
    # No parameter selection or feasibility-based tuning is performed here.
    protocol = {
        "heldout_seed_ids": list(range(200, 200 + HELDOUT_SEEDS)),
        "N_values": list(N_VALUES),
        "lambda_values": list(LAMBDAS),
        "primary_scenario": "mild_progressive",
        "primary_feasibility_threshold": 0.02,
        "prespecified_candidate": {
            "arm": "zero_path",
            "lambda": 0.275
        },
        "comparators": [
            {"arm": "random", "lambda": 0.0},
            {"arm": "random", "lambda": 0.01}
        ],
        "selection_on_heldout": False
    }

    (OUT/"heldout_protocol.json").write_text(
        json.dumps(protocol, indent=2)
    )

    with (OUT/"threshold_sensitivity_seed_metrics.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(m9_rows[0]))
        writer.writeheader()
        writer.writerows(m9_rows)

    # Average over N within each held-out seed first. The confidence
    # intervals therefore use the seed, not individual blocks, as cluster.
    m9_summary = []
    groups = {}
    for row in m9_rows:
        key = (
            row["arm"], row["lambda"], row["scenario"],
            row["alpha"], row["tau"]
        )
        groups.setdefault(key, {}).setdefault(row["seed"], []).append(row)

    for key, seed_groups in groups.items():
        arm, lam, scenario, alpha, tau = key
        seed_values = []
        metric_names = (
            "p_L_observed", "flat_p_L", "p_L_gap_vs_flat",
            "q_observed", "q_H_observed", "q_G_observed", "eta_observed",
            "flat_q", "flat_q_H", "flat_q_G", "flat_eta",
            "D_rec_observed", "flat_D_rec"
        )
        for seed, observations in seed_groups.items():
            seed_values.append({
                name: float(np.mean([r[name] for r in observations]))
                for name in metric_names
            })

        record = {
            "arm": arm,
            "lambda": lam,
            "scenario": scenario,
            "alpha": alpha,
            "tau": tau,
            "seed_clusters": len(seed_values),
        }

        for name in (
            "p_L_observed", "flat_p_L", "p_L_gap_vs_flat",
            "q_observed", "q_H_observed", "q_G_observed", "eta_observed",
            "flat_q", "flat_q_H", "flat_q_G", "flat_eta",
            "D_rec_observed", "flat_D_rec"
        ):
            values = np.asarray([v[name] for v in seed_values], dtype=float)
            mean = float(values.mean())
            se = (
                float(values.std(ddof=1) / np.sqrt(len(values)))
                if len(values) > 1 else float("nan")
            )
            record[f"mean_{name}"] = mean
            record[f"ci95_low_{name}"] = mean - 1.96*se
            record[f"ci95_high_{name}"] = mean + 1.96*se

        m9_summary.append(record)

    with (OUT/"threshold_sensitivity_summary.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(m9_summary[0]))
        writer.writeheader()
        writer.writerows(m9_summary)

    # The original threshold must reproduce the original observed p_L.
    check = []
    for row in m9_rows:
        if row["alpha"] == 0.7 and row["tau"] == 0.15:
            original = next(
                r for r in rows
                if r["N"] == row["N"]
                and r["seed"] == row["seed"]
                and r["arm"] == row["arm"]
                and r["lambda"] == row["lambda"]
                and r["scenario"] == row["scenario"]
            )
            check.append(
                abs(row["p_L_observed"] - original["p_L_observed"])
            )

    max_original_threshold_difference = max(check, default=float("nan"))
    print(
        "M9 original-threshold consistency, max absolute difference:",
        max_original_threshold_difference
    )
    if max_original_threshold_difference > 1e-12:
        raise RuntimeError("M9 original-threshold consistency check failed")

    print("\nMILD-PROGRESSIVE SUMMARY")
    for row in summary_rows:
        print(row)

    print("\nHELD-OUT PROTOCOL")
    print(json.dumps(protocol, indent=2))
    print("\nOutput:", OUT)


if __name__ == "__main__":
    main()
