"""Train the SCT network or predict a seven-band land-use suitability raster."""

import argparse
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import as_strided
from osgeo import gdal
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

from model import BATCH_SIZE, CONFIG, create_model, make_dataset, pack_batch

RAW_TO_INTERNAL = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 7: 6, 8: 7}


def read_features(p):
    ds = gdal.Open(p)
    if ds is None:
        raise IOError(p)
    return ds.ReadAsArray().transpose(1, 2, 0)


def read_grid(p):
    ds = gdal.Open(p)
    gt, pr = ds.GetGeoTransform(), ds.GetProjection()
    ds = None
    return gt, pr


def write_probabilities(p, data, gt, pr, nd=-999):
    drv = gdal.GetDriverByName("GTiff")
    out = drv.Create(
        p,
        data.shape[1],
        data.shape[0],
        data.shape[2],
        gdal.GDT_Float32,
        ["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=3", "BIGTIFF=IF_SAFER"],
    )
    out.SetGeoTransform(gt)
    out.SetProjection(pr)
    for b in range(data.shape[2]):
        bb = out.GetRasterBand(b + 1)
        bb.WriteArray(data[:, :, b])
        bb.SetNoDataValue(nd)
        bb.SetDescription(f"class_{b+1}_potential")
        bb.FlushCache()
    out.FlushCache()
    out = None


def gen_coords(img, ws=5, lbl=15, nd=-999, th=0.8):
    h, w = img.shape[:2]
    half = ws // 2
    mv = int(th * ws * ws)
    lb = img[:, :, lbl]
    cv = np.zeros((h, w), dtype=bool)
    cv[half : h - half, half : w - half] = True
    cv &= np.isin(lb, list(RAW_TO_INTERNAL))
    ic, jc = np.where(cv)
    features = img[:, :, :15]
    vb = (
        np.isfinite(features).all(2)
        & (np.abs(features) < 1e20).all(2)
        & (features != nd).all(2)
    ).astype(np.uint8)
    integral = np.zeros((h + 1, w + 1), dtype=np.int32)
    integral[1:, 1:] = np.cumsum(np.cumsum(vb.astype(np.int32), axis=0), axis=1)
    i1, j1 = ic - half, jc - half
    i2, j2 = ic + half + 1, jc + half + 1
    wc = integral[i2, j2] - integral[i1, j2] - integral[i2, j1] + integral[i1, j1]
    return (
        np.column_stack([ic[wc >= mv], jc[wc >= mv]]),
        lb[ic[wc >= mv], jc[wc >= mv]].astype(np.int32),
    )


def prediction_groups(image, groups_path):
    coords, _ = gen_coords(image)
    n = len(coords)
    if n == 0:
        raise ValueError("No eligible center cells")
    with np.load(groups_path) as groups:
        order = groups["order"]
        if int(groups["batch_size"]) != BATCH_SIZE or not np.array_equal(
            groups["coords"], coords
        ):
            raise ValueError("Saved groups do not match the input grid or batch size")
    if (
        order.shape != (n,)
        or order.dtype.kind not in "iu"
        or not np.array_equal(np.sort(order), np.arange(n))
    ):
        raise ValueError(
            "The prediction order must be a permutation of the coordinate indices"
        )
    return coords, order


def predict_grouped(model, features, groups_path, output):
    image = read_features(str(features))
    if image.ndim != 3 or image.shape[2] < 16 or min(image.shape[:2]) < 5:
        raise ValueError(
            "Expected 15 drivers and one raw class band on a grid of at least 5 by 5"
        )
    coords, order = prediction_groups(image, groups_path)
    feature = image[:, :, :15].astype(np.float32)
    feature[(feature == -999) | ~np.isfinite(feature) | (np.abs(feature) >= 1e20)] = 0
    strides = feature.strides
    views = as_strided(
        feature,
        shape=(image.shape[0] - 4, image.shape[1] - 4, 5, 5, 15),
        strides=(strides[0], strides[1], strides[0], strides[1], strides[2]),
        writeable=False,
    )
    probability = np.full((*image.shape[:2], 7), -999, np.float32)
    infer = tf.function(
        lambda values: model(values, training=False),
        input_signature=[
            {
                "patch": tf.TensorSpec((512, 5, 5, 15), tf.float32),
                "valid_token": tf.TensorSpec((512,), tf.bool),
            }
        ],
    )
    for start in range(0, len(order), 512):
        ids = order[start : start + 512]
        rows, cols = coords[ids, 0], coords[ids, 1]
        inputs = pack_batch(views[rows - 2, cols - 2])
        values = infer(inputs).numpy()[: len(ids)]
        assert np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()
        assert np.allclose(values.sum(1), 1, atol=1e-5)
        probability[rows, cols] = values
    path = output / "probability.tif"
    assert not path.exists()
    transform, projection = read_grid(str(features))
    write_probabilities(str(path), probability, transform, projection)
    return path


def train(model, patch_path, split_path, output):
    patches = np.load(patch_path, mmap_mode="r")
    with np.load(split_path) as data:
        raw = data["labels"]
        train_idx, val_idx = data["train"], data["val"]
        partitions = [train_idx, val_idx]
    if (
        patches.shape != (len(raw), 5, 5, 15)
        or raw.ndim != 1
        or not np.isin(raw, np.arange(1, 8)).all()
    ):
        raise ValueError("Expected N x 5 x 5 x 15 patches and N labels in 1..7")
    if (
        any(x.ndim != 1 or x.dtype.kind not in "iu" for x in partitions)
        or not len(train_idx)
        or not len(val_idx)
    ):
        raise ValueError(
            "Expected integer index vectors with nonempty train and validation sets"
        )
    ids = np.concatenate(partitions)
    if ids.min() < 0 or ids.max() >= len(raw) or len(np.unique(ids)) != len(ids):
        raise ValueError("Split indices must be distinct and in range")
    labels = to_categorical(raw - 1, 7)
    weight_path = output / "best.weights.h5"
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ModelCheckpoint(
            str(weight_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
        ),
        ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=5, min_lr=1e-6),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
    model.fit(
        make_dataset(patches[train_idx], labels[train_idx], True),
        validation_data=make_dataset(patches[val_idx], labels[val_idx]),
        epochs=40,
        callbacks=callbacks,
        verbose=2,
    )
    return weight_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", required=True, choices=["train", "predict", "train-predict"]
    )
    parser.add_argument("--patches", type=Path, help="Training patches (.npy)")
    parser.add_argument("--splits", type=Path, help="Labels and split indices (.npz)")
    parser.add_argument(
        "--features", type=Path, help="Driver stack with raw center labels in band 16"
    )
    parser.add_argument(
        "--groups",
        type=Path,
        help="Saved center coordinates and prediction order (.npz)",
    )
    parser.add_argument("--weights", type=Path, help="HDF5 weights for prediction only")
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    args = parser.parse_args()
    if args.mode != "predict" and (not args.patches or not args.splits):
        parser.error("Training requires --patches and --splits")
    if args.mode != "train" and (not args.features or not args.groups):
        parser.error("Prediction requires --features and --groups")
    if args.mode == "predict" and not args.weights:
        parser.error("Prediction requires --weights")
    if args.mode != "predict" and args.weights:
        parser.error("--weights is only used for prediction without training")
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.random.set_seed(42)
    np.random.seed(42)
    args.output.mkdir(parents=True, exist_ok=False)
    model = create_model(CONFIG)
    weights = args.weights
    if args.mode != "predict":
        weights = train(model, args.patches, args.splits, args.output)
    if args.mode != "train":
        model.load_weights(str(weights))
        probability = predict_grouped(model, args.features, args.groups, args.output)
        print("Saved", probability)


if __name__ == "__main__":
    main()
