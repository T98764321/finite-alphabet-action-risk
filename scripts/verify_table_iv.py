#!/usr/bin/env python3
"""Verify the eight archived operating cells reported in Table IV.

The published five-decimal display follows the six-decimal aggregate
rendering used when the table values were prepared.
"""

import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/table_iv_operational_matched_rate.csv"

EXPECTED = {
    ("none", "layered"): (0.66237, 0.49819, 0.75211),
    ("none", "flat"): (0.63669, 0.47788, 0.75057),
    ("mild_progressive", "layered"): (0.66993, 0.48202, 0.71953),
    ("mild_progressive", "flat"): (0.64844, 0.42577, 0.65672),
    ("uniform_moderate", "layered"): (0.68377, 0.40792, 0.59666),
    ("uniform_moderate", "flat"): (0.65953, 0.37996, 0.57623),
    ("base_loss_stress", "layered"): (0.68521, 0.37822, 0.55225),
    ("base_loss_stress", "flat"): (0.65491, 0.39865, 0.60885),
}


def main():
    with DATA.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    if len(rows) != 8:
        raise AssertionError(f"Expected 8 Table IV rows, found {len(rows)}")

    observed = set()
    for row in rows:
        if (
            int(row["N"]) != 48
            or row["config"] != "baseline"
            or float(row["sigma_y"]) != 0.0
            or int(row["fallback_action"]) != 0
            or int(row["n_seed_clusters"]) != 20
        ):
            raise AssertionError(f"Unexpected Table IV condition: {row}")

        key = (row["erasure_scenario"], row["arm"])
        if key in observed or key not in EXPECTED:
            raise AssertionError(f"Duplicate or unexpected Table IV cell: {key}")
        observed.add(key)

        values = (
            float(row["D_rec_mean"]),
            float(row["p_L_mean"]),
            float(row["q_mean"]),
        )
        rounded = tuple(
            float(Decimal(f"{value:.6f}").quantize(Decimal("0.00001"), rounding=ROUND_HALF_UP))
            for value in values
        )
        if rounded != EXPECTED[key]:
            raise AssertionError(
                f"{key}: expected {EXPECTED[key]}, observed {rounded}"
            )

        if abs(float(row["R_offered_bits_per_symbol_mean"]) - 1 / 12) > 1e-12:
            raise AssertionError(f"Offered rate mismatch in {key}")
        if abs(float(row["q_G_mean"]) - 1.0) > 1e-12:
            raise AssertionError(f"q_G mismatch in {key}")

    if observed != set(EXPECTED):
        raise AssertionError(f"Missing Table IV cells: {set(EXPECTED) - observed}")

    print("PASS: all eight Table IV cells match the arXiv values to five decimals.")
    print(f"Validated source: {DATA.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
