# SCT-CA parameters

[Return to the README](README.md) · [Run configuration](run.example.json)

These tables describe the defaults in the source code. The JSON configuration supplies inputs, demand, output paths and the CA seed. Changing the architecture or the allocation coefficients requires editing the corresponding Python module.

## Land-use classes

Use the internal codes for training labels, initial states, reference maps, probability bands and simulated states. The raw codes apply to band 16 of the feature raster. The last column gives the class-specific neighborhood coefficient, separate from the entropy-based weights for the three window sizes.

| Internal code and position in `goal` | Raw code | Class | Neighborhood coefficient |
|---:|---:|---|---:|
| 1 | 1 | Cropland | 0.1019 |
| 2 | 2 | Forest | 0.6059 |
| 3 | 3 | Grassland | 0.1000 |
| 4 | 4 | Shrubland | 0.2000 |
| 5 | 5 | Water bodies | 0.6000 |
| 6 | 7 | Barren land | 0.1000 |
| 7 | 8 | Built-up land | 1.0000 |

In particular, raw code 7 denotes barren land, while internal code 7 denotes built-up land. Recode the CA inputs before running [simulate.py](simulate.py).

## Suitability network

Defined in [model.py](model.py).

| Component | Default | Interpretation |
|---|---|---|
| Input | 5 × 5 × 15 | One patch per center cell, with 15 drivers |
| SE channel attention | Reduction ratio 4 | Global average pooling, then 15 → 3 → 15 units with ReLU and sigmoid |
| Batch size | 512 | One center token per patch. Padding is masked in attention and training loss. |
| Center-cell self-attention | 4 heads × 16 dimensions | Joint query, key and value projection from 15 to 192 features |
| Scaled dot product | Divisor 4 | Square root of the 16-dimensional key size |
| Output projection | 64 → 15 | Residual connection and layer normalization with ε = 10⁻⁶ |
| Center replacement | Row 2, column 2 | Zero-based index in the reweighted patch |
| Convolution | 32 filters, 3 × 3 | Unit stride, valid padding and ReLU |
| Pooling | 2 × 2 | Max pooling followed by flattening |
| Dense layers | 64 and 32 units | ReLU with dropout rates 0.2 and 0.3 |
| Output | 7 units | Softmax in internal class order |
| Trainable parameters | 12,960 | Default network |

## Training and prediction

Defined in [train_predict.py](train_predict.py) and [model.py](model.py).

| Setting | Default |
|---|---|
| Optimizer and initial learning rate | Adam, 0.001 |
| Loss | Categorical cross-entropy on one-hot labels |
| Training limit | 40 epochs |
| Early stopping | Restore the best weights after 10 epochs without improvement in validation loss |
| Checkpoint | Save weights at the lowest validation loss |
| Learning-rate scheduler | Multiply by 0.1 after 5 epochs without improvement in validation loss, down to 10⁻⁶ |
| Random seeds | 42 for TensorFlow, NumPy and training-data shuffling |
| Training shuffle buffer | Smaller of the training set size and 100,000 samples |
| Training and validation split | Provided as index arrays in the sample file |
| Eligible prediction centers | Valid raw code in band 16, full 5 × 5 window and at least 20 valid driver cells |
| Invalid driver values | −999, nonfinite values or absolute values ≥ 10²⁰. Invalid entries are replaced with zero before inference. |
| Prediction groups | Saved coordinate permutation in batches of 512, with a masked final batch if needed |

A driver cell is valid only when all 15 values are valid. Keep the driver order, preprocessing and prediction groups consistent when comparing models or rerunning a prediction.

## Entropy-adaptive allocation

Defined in [allocation.py](allocation.py). The three window widths are measured in cells. The focal cell is excluded from the class counts.

| Parameter | Value | Role |
|---|---:|---|
| Window widths | 3, 5, 7 | Respectively 8, 24 and 48 neighbors |
| Lower sigmoid midpoint `t1` | 0.0832990750670433 | Controls the decrease in the 7 × 7 weight |
| Upper sigmoid midpoint `t2` | 0.1282531827688217 | Controls the increase in the 3 × 3 weight |
| Smoothing parameter `tau` | 0.1 | Controls the slope of both sigmoids |
| Suitability exponent `alpha` | 0.8408 | Raise the seven probabilities to this power and renormalize |
| Neighborhood exponent `beta` | 1.0181 | Raise each local class fraction to this power |
| Initial inertia | 1 per class | Adjusts the diagonal transition coefficients as class counts change |
| Inertia adjustment rate | 0.1 | Used in the demand gap update |
| Maximum iterations | 100 | Stop earlier if all seven counts reach their targets |
| Allocation seed | 42 | Override with `seed` in JSON or `--seed` on the command line |
| Output NoData | −999 | Applies outside the study mask |

### Computing scale weights

Let $p_c$ be the original suitability probability for class $c$ at one cell. Compute entropy before applying the suitability exponent.

$$
H = -\frac{\sum_{c=1}^{7} p_c \ln p_c}{\ln 7},
\qquad
s_i = \frac{1}{1+\exp(-(H-t_i)/\tau)},\quad i\in\{1,2\}.
$$

$$
(w_3,w_5,w_7) = (s_2,\;\max(s_1-s_2,0),\;1-s_1).
$$

The three weights sum to one. Low entropy places greater weight on broader neighborhoods. As entropy increases, the 3 × 3 weight rises. The 5 × 5 contribution peaks between the two midpoints.

For window width $r$, let $n_{r,c}$ count neighbors of class $c$ in the current map, and let $a_c$ be its class coefficient. The neighborhood effect at each iteration is

$$
N_c = a_c \sum_{r\in\{3,5,7\}} w_r
\left(\frac{n_{r,c}}{r^2-1}\right)^{\beta}.
$$

Outside cells contribute zero to class counts. The denominator remains fixed at the edge. The CA combines this effect with transformed suitability and the transition coefficient, normalizes across destinations and samples a candidate class. Demand and suitability constraints determine which changes are accepted.

## Transition coefficients

Rows give the current class and columns give the candidate class. Zero prohibits the transition. At each iteration, the CA multiplies diagonal entries by class-specific inertia.

| From / to | Cropland | Forest | Grassland | Shrubland | Water | Barren | Built-up |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cropland | 1 | 0.5 | 0.01 | 0.01 | 0 | 0.05 | 1 |
| Forest | 0.6 | 1 | 0.01 | 0.01 | 0 | 0.01 | 0.3 |
| Grassland | 1 | 1 | 1 | 0.5 | 0 | 0.1 | 1 |
| Shrubland | 1 | 0.5 | 0.01 | 1 | 0 | 0.3 | 1 |
| Water | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| Barren | 0.8 | 0.1 | 0.1 | 0.5 | 0 | 1 | 1 |
| Built-up | 0 | 0 | 0 | 0 | 0 | 0 | 1 |

Water cells remain fixed and no other class can become water. Built-up cells retain their class. The demand vector sets target areas in cells, while the matrix constrains where transitions can occur.
