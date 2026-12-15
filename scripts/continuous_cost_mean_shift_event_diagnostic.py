#!/usr/bin/env python3
"""Reproduce the event-margin diagnostic for the corrected mean-shift geometry."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import continuous_cost_selector_experiment as base
from continuous_cost_mean_shift_validation import make_shift_directions, sample_states

ALPHAS = (0.0, 0.5, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mc-samples", type=int, default=200_000)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/continuous_cost_mean_shift_independent_280_319/event_margin_diagnostic.csv"),
    )
    args = parser.parse_args()

    ope = base.load_ope()
    B, centers, actions, L0 = base.continuous_cost_matrix(ope)
    radii = np.array([
        float(ope.RHO),
        float(ope.DELTA) / 2.0,
        float(ope.DELTA) / 2.0,
        float(ope.DELTA) / 2.0,
    ])
    shifts, _ = make_shift_directions(B, actions, L0)

    rows = []
    quantiles = [0.0, 0.001, 0.01, 0.5, 0.99, 0.999, 1.0]
    for k, alpha in enumerate(ALPHAS):
        rng = np.random.default_rng(814721 + 1009 * k)
        for source_class in range(4):
            labels = np.full(args.mc_samples, source_class, dtype=int)
            states = sample_states(labels, rng, centers, radii, shifts, alpha)
            noise = rng.normal(
                0.0, float(ope.SIGMA_Y), size=(args.mc_samples, 3)
            )
            v0 = 0.5 * np.sum(states * states, axis=1)

            for action in range(4):
                next_states = actions[action] - states @ B.T + noise
                v1 = 0.5 * np.sum(next_states * next_states, axis=1)
                margin = v1 - 0.7 * v0 - 0.15
                q = np.quantile(margin, quantiles)
                rows.append({
                    "alpha": alpha,
                    "source_class": source_class,
                    "action": action,
                    "mc_samples": args.mc_samples,
                    "event_rate": float(np.mean(margin > 0.0)),
                    "margin_min": float(q[0]),
                    "margin_q001": float(q[1]),
                    "margin_q01": float(q[2]),
                    "margin_median": float(q[3]),
                    "margin_q99": float(q[4]),
                    "margin_q999": float(q[5]),
                    "margin_max": float(q[6]),
                    "near_threshold_rate": float(np.mean(np.abs(margin) < 1e-3)),
                })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
