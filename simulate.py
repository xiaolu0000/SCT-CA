"""Allocate seven-class land-use change using SCT-CA."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio

from allocation import allocate, CA_CONFIG
from evaluate import evaluate


def counts(image, domain):
    return np.bincount(image[domain], minlength=8)[1:8].astype(np.int64)


def read_probabilities(path, grid):
    with rasterio.open(path) as source:
        if (
            source.shape,
            source.transform,
            source.crs,
        ) != grid or source.count != 7:
            raise ValueError(f"Grid or band count mismatch in {path}")
        expected = tuple(f"class_{k}_potential" for k in range(1, 8))
        if source.descriptions != expected:
            raise ValueError(
                "Expected probability bands class_1_potential through class_7_potential"
            )
        return source.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--probability", type=Path, required=True)
    parser.add_argument(
        "--reference", type=Path, help="Optional observed final map for FoM, OA and Kappa"
    )
    parser.add_argument(
        "--goal",
        nargs=7,
        type=int,
        required=True,
        help="Target cell counts for classes 1 through 7",
    )
    parser.add_argument("--seed", type=int, default=CA_CONFIG["default_seed"])
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    args = parser.parse_args()
    with rasterio.open(args.initial) as source:
        if source.count != 1:
            parser.error("Expected one initial land-use band")
        initial = source.read(1)
        profile = source.profile.copy()
        grid = source.shape, source.transform, source.crs
    study = np.isin(initial, np.arange(1, 8))
    if not study.any():
        parser.error("No initial cells with class codes 1 to 7")
    initial = np.where(study, initial, 0).astype(np.int16)
    goal = np.asarray(args.goal, dtype=np.int64)
    old = counts(initial, study)
    if (
        min(goal) < 0
        or goal.sum() != study.sum()
        or goal[4] != old[4]
        or goal[6] < old[6]
    ):
        parser.error(
            "Demand must conserve the study area and water count and retain existing built-up land"
        )
    raw = read_probabilities(args.probability, grid)
    valid = study & np.isfinite(raw).all(0) & (raw >= 0).all(0) & (raw.sum(0) > 0)
    if not valid.any() or not np.allclose(raw[:, valid].sum(0), 1, atol=1e-5):
        parser.error("Expected valid seven-class probabilities summing to one")
    args.output.mkdir(parents=True, exist_ok=False)
    result = allocate(initial, raw, valid, goal, CA_CONFIG, args.seed)
    if (
        not np.array_equal(result == 5, initial == 5)
        or np.any(result[initial == 7] != 7)
        or np.any(result[~valid] != initial[~valid])
        or not np.isin(result[study], np.arange(1, 8)).all()
    ):
        raise RuntimeError("Allocation violated land-use constraints")
    result[~study] = -999
    profile.update(
        driver="GTiff", dtype="int16", nodata=-999, count=1, compress="deflate"
    )
    simulation = args.output / "simulation.tif"
    with rasterio.open(simulation, "w", **profile) as dst:
        dst.write(result, 1)
    if args.reference is not None:
        scores = evaluate(args.initial, args.reference, simulation)
        print(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
