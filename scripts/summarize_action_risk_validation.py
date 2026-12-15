#!/usr/bin/env python3
"""Rebuild the paired-comparison and pooled-calibration tables.

Run after run_action_risk_predictive_validation.py. All inference is at the
seed/codebook-cluster level: blocks are averaged within each condition, then
condition-level quantities are paired or averaged within cluster.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t


def interval(x: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = float(x.mean())
    half = float(t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n))
    return mean, mean - half, mean + half


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, required=True,
                    help='Directory containing block_level_validation.csv')
    args = ap.parse_args()
    out = args.results
    df = pd.read_csv(out / 'block_level_validation.csv')
    cell = (df.groupby(['seed_cluster', 'N', 'scenario', 'arm'], as_index=False)
              .agg(predicted_distortion=('predicted_distortion', 'mean'),
                   predicted_pair_risk=('predicted_pair_risk', 'mean'),
                   realized_pair_risk=('realized_pair_risk', 'mean'),
                   realized_one_step_excess_drift=(
                       'realized_one_step_excess_drift', 'mean')))

    # Condition-specific paired contrasts: continuous minus comparator.
    paired_rows = []
    for (n_block, scenario), group in cell.groupby(['N', 'scenario'], sort=True):
        continuous = group[group.arm == 'continuous'].set_index('seed_cluster')
        for comparator in ('flat', 'hamming'):
            other = group[group.arm == comparator].set_index('seed_cluster')
            row = {'N': n_block, 'scenario': scenario,
                   'comparator': comparator}
            for metric, column in (
                ('D_rec_diff', 'predicted_distortion'),
                ('pair_risk_diff', 'realized_pair_risk'),
                ('physical_excess_drift_diff', 'realized_one_step_excess_drift'),
            ):
                mean, lo, hi = interval(
                    (continuous[column] - other[column]).to_numpy())
                row[metric] = mean
                row[metric.replace('_diff', '_ci_low')] = lo
                row[metric.replace('_diff', '_ci_high')] = hi
            paired_rows.append(row)
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(out / 'paired_selector_comparisons.csv', index=False)

    pooled_rows = []
    for comparator in ('flat', 'hamming'):
        for metric, column in (
            ('predicted_distortion', 'predicted_distortion'),
            ('realized_pair_risk', 'realized_pair_risk'),
            ('realized_one_step_excess_drift', 'realized_one_step_excess_drift'),
        ):
            comp = cell[cell.arm == comparator].pivot(
                index='seed_cluster', columns=['N', 'scenario'], values=column)
            cont = cell[cell.arm == 'continuous'].pivot(
                index='seed_cluster', columns=['N', 'scenario'], values=column)
            mean, lo, hi = interval((cont - comp).mean(axis=1).to_numpy())
            pooled_rows.append({
                'comparator': comparator, 'metric': metric,
                'mean_difference': mean, 'ci_low': lo, 'ci_high': hi,
                'clusters': int(cont.shape[0]),
            })
    pd.DataFrame(pooled_rows).to_csv(
        out / 'pooled_selector_comparisons.csv', index=False)

    calibration_rows = []
    for arm in ('continuous', 'flat', 'hamming'):
        arm_data = cell[cell.arm == arm]
        for observed_name, observed_column in (
            ('pair', 'realized_pair_risk'),
            ('physical excess drift', 'realized_one_step_excess_drift'),
        ):
            observed = arm_data.pivot(index='seed_cluster',
                                      columns=['N', 'scenario'],
                                      values=observed_column)
            predicted = arm_data.pivot(index='seed_cluster',
                                       columns=['N', 'scenario'],
                                       values='predicted_pair_risk')
            mean, lo, hi = interval((observed - predicted).mean(axis=1).to_numpy())
            calibration_rows.append({
                'arm': arm, 'observed_quantity': observed_name,
                'mean_residual': mean, 'ci_low': lo, 'ci_high': hi,
            })
    pd.DataFrame(calibration_rows).to_csv(
        out / 'pooled_calibration.csv', index=False)


if __name__ == '__main__':
    main()
