# SCT-CA

**Integrating channel attention and multiscale spatial interactions into multiclass land-use and land-cover change simulation**

SCT-CA estimates land-use suitability for seven classes and allocates change on a raster grid. The network learns which of 15 drivers to emphasize in each patch. Center-cell self-attention links locations in the same prediction batch, and a convolutional network combines the updated center with its local surroundings.

The cellular automaton (CA) uses the normalized Shannon entropy of the predicted probabilities to weight three neighborhoods. Low entropy favors the 7 × 7 window. High entropy favors the 3 × 3 window. The weights stay fixed during a simulation, while the land-use composition of each window changes after every update.

[Model parameters and class codes](PARAMETERS.md) · [Run configuration](run.example.json) · [Training environment](environment-train.yml) · [Allocation environment](environment-ca.yml)

## Choose a starting point

| What you have | Where to start | Output |
|---|---|---|
| Training patches, split indices and prediction inputs | [Configured run](#configured-run) with `weights` set to `null` | Best weights, suitability and simulated land use |
| Trained weights and prediction inputs | [Configured run](#configured-run) with a weights path | Suitability and simulated land use |
| A seven-band suitability map | [Allocation only](#allocation-only) | Simulated land use |
| Initial, observed and simulated maps | [Evaluation only](#evaluation-only) | Multiclass FoM, OA and Kappa |

The repository contains the implementation and example settings. Supply your own rasters, prepared sample arrays, prediction groups and class demand. The example uses illustrative paths and counts. Study data, trained weights and simulation results are excluded.

## Environments

Run the commands from the repository root. The two Conda environments separate TensorFlow and GDAL from the CuPy allocation code.

```sh
conda env create -f environment-train.yml
conda env create -f environment-ca.yml
```

| Environment | Purpose | Main dependencies |
|---|---|---|
| `sct-train` | Training and prediction | Python 3.9, TensorFlow 2.6, Keras 2.6, NumPy 1.19.5, GDAL |
| `sct-ca` | Allocation and evaluation | Python 3.9, NumPy 1.23.5, SciPy, Rasterio, CuPy for CUDA 11.x |

Allocation requires an NVIDIA GPU with a compatible driver and CUDA runtime. The reference setup used CUDA 11.8. Evaluation alone requires only NumPy and Rasterio and runs on CPU. For a quick environment check, run the following commands.

```sh
conda run -n sct-train python -c "import tensorflow, keras, numpy; from osgeo import gdal, gdal_array"
conda run -n sct-ca python -c "import rasterio, cupy as cp; from cupyx.scipy.ndimage import uniform_filter; print(uniform_filter(cp.ones((5,5), dtype=cp.float32), 3).mean().item())"
```

## Configured run

1. Copy [run.example.json](run.example.json) to `run.json`. Relative paths resolve from the directory containing the JSON file.
2. Set the input paths and replace `goal` with the **seven final cell counts** for your study area in [internal class order](PARAMETERS.md#land-use-classes). The example counts sum to 10,000.
3. Set `weights` to a trained HDF5 file to skip training. Set `reference` to `null` for a projection without an observed final map. Choose a new output directory for each run.
4. Preview the commands, then run the workflow. The preview requires only Python and does not open input rasters.

```sh
python run.py run.json --dry-run
python run.py run.json
```

By default, [run.py](run.py) calls the two environments through `conda run`. You can also set `train_env` and `ca_env` to absolute paths to their Python executables if the environments are already configured. On Windows, forward slashes work in JSON paths. Git ignores the local `run.json`, `data/` and `runs/` paths.

### Inputs

| JSON key | File or value | Required format |
|---|---|---|
| `patches` | NumPy `.npy` | Training only. Shape `(N, 5, 5, 15)`, with the same driver order and preprocessing as prediction. Use float32. |
| `splits` | NumPy `.npz` | Training only. `labels` contains N internal codes 1–7. `train` and `val` are nonempty, disjoint vectors of zero-based sample indices. |
| `weights` | HDF5 file or `null` | Use weights from the same network architecture, or train from the supplied samples. |
| `features` | GeoTIFF | Bands 1–15 contain drivers. Band 16 contains raw class codes for selecting valid centers. Extra bands are ignored. |
| `groups` | NumPy `.npz` | `coords` has shape `(M, 2)` in zero-based row, column order. `order` is a permutation of 0 through M−1. `batch_size` is 512. |
| `initial` | Single-band GeoTIFF | Initial states in internal codes 1–7. Values outside this range are background. |
| `reference` | Single-band GeoTIFF or `null` | Observed final states for evaluation only. Use the same grid, study mask and internal codes as the initial map. |
| `goal` | Seven nonnegative integers | Final counts, including unchanged cells. Their sum must equal the study area in cells. Keep water constant and built-up land at or above its initial count. |
| `seed` | Integer, default 42 in the template | Controls the stochastic CA allocation. The network uses its own fixed seeds. |
| `output` | Directory | The workflow creates `network/` and `allocation/` beneath it. Both subdirectories must be new. |

**Prediction groups affect suitability.** Generate coordinates with `gen_coords` in [train_predict.py](train_predict.py) and retain the same order across comparable runs. Each batch determines which center cells can exchange information. For a new study area, the following example creates one reproducible grouping in the training environment.

Run this snippet once for a new grid. Choose a new filename if a group file already exists.

```python
import numpy as np
from train_predict import BATCH_SIZE, gen_coords, read_features

image = read_features("data/features.tif")
coords, _ = gen_coords(image)
order = np.random.RandomState(42).permutation(len(coords))
np.savez_compressed("data/prediction_groups.npz", coords=coords,
                    order=order, batch_size=BATCH_SIZE)
```

Use the original group file to reproduce an existing prediction. All input rasters must share the same dimensions, transform and coordinate reference system.

### Outputs

| Path relative to `output` | Contents |
|---|---|
| `network/best.weights.h5` | Checkpoint with the lowest validation loss, generated during training |
| `network/probability.tif` | Seven float32 suitability bands in internal class order, with NoData −999 |
| `allocation/simulation.tif` | Single-band int16 land-use map, with NoData −999 |

With a reference map, the program also prints the evaluation metrics as JSON. The CA stops when it reaches all targets or the iteration limit. Check the final counts against demand, especially for rare classes.

## Allocation only

Run this command in `sct-ca`. Replace the example counts with your demand. The suitability raster must have band descriptions `class_1_potential` through `class_7_potential`. Each valid probability vector must sum to one. Cells without valid probabilities retain their initial state.

```sh
python simulate.py --initial data/initial.tif --probability data/probability.tif --goal 4500 1800 100 200 1400 100 1900 --seed 42 --output runs/allocation
```

Add `--reference data/observed.tif` to evaluate the result. Supply future demand externally for a projection. The allocation program does not estimate a Markov transition matrix.

## Evaluation only

```sh
python evaluate.py --initial data/initial.tif --reference data/observed.tif --simulated runs/allocation/simulation.tif
```

[Evaluation](evaluate.py) covers the full study mask, including cells whose initial state was retained because suitability was unavailable. It rejects mismatched grids or masks.

- **Multiclass FoM** divides correctly simulated changes by the union of observed and simulated changes. A correct location with the wrong destination class counts as an error. If neither map changes, this implementation returns 0.
- **Overall accuracy (OA)** is the fraction of cells whose final class matches the observed class.
- **Cohen’s Kappa** adjusts agreement for the class marginals. It returns `null` when expected agreement equals one.

FoM and OA are fractions. Multiply them by 100 for percentages. Kappa is reported as a coefficient.
