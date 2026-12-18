#!/usr/bin/env python3
"""Reproduce and verify the Table I random-direction shell audit."""

import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "audit/v48/h_family_random_audit.py"
REFERENCE = ROOT / "audit/v48/results/H_family_random_audit.csv"


def main():
    for path in (SOURCE, REFERENCE):
        if not path.is_file():
            raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        "h_family_random_audit", SOURCE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with tempfile.TemporaryDirectory() as tmp:
        reproduced_path = Path(tmp) / "H_family_random_audit.csv"
        module.main(out=str(reproduced_path))
        reproduced = pd.read_csv(reproduced_path)

    reference = pd.read_csv(REFERENCE)

    if list(reproduced.columns) != list(reference.columns):
        raise AssertionError("Table I column mismatch.")

    if reproduced.shape != reference.shape:
        raise AssertionError(
            f"Table I shape mismatch: {reproduced.shape} "
            f"versus {reference.shape}"
        )

    for column in reference.columns:
        a = reproduced[column].to_numpy()
        b = reference[column].to_numpy()

        if np.issubdtype(reference[column].dtype, np.number):
            if not np.allclose(a, b, rtol=0.0, atol=1e-12,
                               equal_nan=True):
                raise AssertionError(
                    f"Table I mismatch in column {column}"
                )
        elif not np.array_equal(a, b):
            raise AssertionError(
                f"Table I mismatch in column {column}"
            )

    print("\nPASS: Table I reproduced exactly within numerical tolerance.")
    print(reference.to_string(index=False))
    print("\nReference:", REFERENCE)


if __name__ == "__main__":
    main()
