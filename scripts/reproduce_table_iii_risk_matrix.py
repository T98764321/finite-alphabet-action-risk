#!/usr/bin/env python3
"""Reconstruct the conditional Lyapunov event-risk matrix reported in Table III.

The calculation uses the shared operational model and the fixed Monte Carlo
protocol used for the paper: sigma_y=0.005, 20 batches, and 50,000 states
per source class per batch.
"""

import importlib.util
from pathlib import Path

import numpy as np
from scipy.stats import ncx2

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "experiments/operational_packet_erasure/run_operational_packet_erasure_v2_ablation2.py"

if not MODEL.is_file():
    raise FileNotFoundError(f"Required shared model not found: {MODEL}")

spec = importlib.util.spec_from_file_location("operational_model", MODEL)
if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load shared model: {MODEL}")

ope = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ope)

SEED = 20261208
BATCHES = 20
BATCH_SIZE = 50_000
SIGMA = float(ope.SIGMA_Y)
THRESHOLD_ALPHA = 0.7
THRESHOLD_OFFSET = 0.3


def estimate_table_iii():
    rng = np.random.default_rng(SEED)
    B, centers, actions = ope.geometry()
    matrix = np.zeros((4, 4), dtype=float)
    standard_errors = np.zeros((4, 4), dtype=float)

    for source in range(4):
        batch_means = np.zeros((BATCHES, 4), dtype=float)
        labels = np.full(BATCH_SIZE, source, dtype=np.int8)

        for batch in range(BATCHES):
            y = ope.sample_states(labels, rng, centers)
            y2 = np.sum(y * y, axis=1)
            threshold = THRESHOLD_ALPHA * y2 + THRESHOLD_OFFSET

            for action in range(4):
                residual = actions[action] - y @ B.T
                noncentrality = np.sum(residual * residual, axis=1)
                if SIGMA == 0:
                    event_risk = (noncentrality > threshold).astype(float)
                else:
                    event_risk = ncx2.sf(
                        threshold / SIGMA**2,
                        df=3,
                        nc=noncentrality / SIGMA**2,
                    )
                batch_means[batch, action] = event_risk.mean()

        matrix[source] = batch_means.mean(axis=0)
        standard_errors[source] = batch_means.std(axis=0, ddof=1) / np.sqrt(BATCHES)

    return matrix, standard_errors


def truncate_8(x):
    """Match the paper table's eight-decimal truncation (not rounding)."""
    return np.trunc(np.asarray(x) * 1e8) / 1e8


if __name__ == "__main__":
    matrix, standard_errors = estimate_table_iii()
    print(f"sigma_y: {SIGMA}")
    print(f"Seed: {SEED}")
    print(f"Batches per source: {BATCHES}")
    print(f"Draws per batch: {BATCH_SIZE}")
    print(f"Draws per source: {BATCHES * BATCH_SIZE}")
    print("\nReconstructed Table III matrix (full precision):")
    print(np.array2string(matrix, precision=12, suppress_small=False))
    print("\nBatch-mean standard errors:")
    print(np.array2string(standard_errors, precision=15, suppress_small=False))
    print(f"\nMaximum standard error: {standard_errors.max():.15g}")
    print("\nTable III display values (truncate to 8 decimal places):")
    print(np.array2string(truncate_8(matrix), precision=8, suppress_small=False))
