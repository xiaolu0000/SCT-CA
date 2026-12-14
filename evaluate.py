"""Evaluate a seven-class SCT-CA simulation on the full study area.

python evaluate.py --initial initial.tif --reference observed.tif --simulated simulation.tif

All maps must use internal codes 1 through 7 and the same grid and study mask.
OA and multiclass FoM are fractions. Kappa is an unscaled coefficient.
"""

import argparse
import json

import numpy as np
import rasterio


def metrics(initial, reference, simulated):
    """Compare initial, observed and simulated land use on the same cells."""
    maps = [np.ma.asarray(a) for a in (initial, reference, simulated)]
    if any(a.ndim != 2 or a.shape != maps[0].shape for a in maps):
        raise ValueError("Expected three land-use maps with the same 2D shape")

    def study_mask(a):
        return ~np.ma.getmaskarray(a) & np.isin(a.data, np.arange(1, 8))

    domain = study_mask(maps[0])
    if not domain.any():
        raise ValueError("No land-use cells with codes 1 through 7")
    for name, a in zip(("reference", "simulated"), maps[1:]):
        if not np.array_equal(domain, study_mask(a)):
            raise ValueError(f"The {name} and initial study masks differ")

    before, observed, predicted = (a.data[domain].astype(np.int16) for a in maps)
    # Rows represent observed classes and columns represent simulated classes.
    pairs = (observed - 1) * 7 + predicted - 1
    matrix = np.bincount(pairs, minlength=49).reshape(7, 7)
    n = int(matrix.sum())
    correct = int(matrix.trace())
    # Integer products avoid rounding in the expected agreement calculation.
    expected_num = sum(int(r) * int(c) for r, c in zip(matrix.sum(1), matrix.sum(0)))
    denominator = n * n - expected_num
    kappa = (n * correct - expected_num) / denominator if denominator else None

    # Changed cells count as hits only when the destination class is correct.
    observed_change = before != observed
    predicted_change = before != predicted
    hits = int(np.count_nonzero(observed_change & (observed == predicted)))
    union = int(np.count_nonzero(observed_change | predicted_change))
    # Use the original SCT-CA convention of zero FoM when neither map changes.
    return {"FoM": hits / union if union else 0.0, "OA": correct / n, "Kappa": kappa}


def evaluate(initial, reference, simulated):
    """Read aligned, single-band maps without resampling categorical labels."""
    arrays = []
    grid = None
    for path in (initial, reference, simulated):
        with rasterio.open(path) as src:
            if src.count != 1:
                raise ValueError(f"Expected a single land-use band in {path}")
            current = (src.shape, src.transform, src.crs)
            if grid is not None and current != grid:
                raise ValueError(f"Grid or coordinate system mismatch in {path}")
            grid = current
            arrays.append(src.read(1, masked=True))
    return metrics(*arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--simulated", required=True)
    args = parser.parse_args()
    scores = evaluate(args.initial, args.reference, args.simulated)
    print(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
