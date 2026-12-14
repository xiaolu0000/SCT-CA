"""Entropy-adaptive three-scale cellular automaton for seven land-use classes."""

import cupy as cp
from cupyx.scipy.ndimage import uniform_filter
import numpy as np

CA_CONFIG = {
    "entropy": {"t1": 0.0832990750670433, "t2": 0.1282531827688217, "tau": 0.1},
    "ca": {
        "weights": [0.1019, 0.6059, 0.1, 0.2, 0.6, 0.1, 1.0],
        "alpha": 0.8408,
        "beta": 1.0181,
        "iterations": 100,
    },
    "default_seed": 42,
}

# Rows are source classes and columns are destinations. Water is fixed and
# existing built-up cells cannot change to another class.
CHANGE_COST = cp.array(
    [
        [1, 0.5, 0.01, 0.01, 0, 0.05, 1.0],
        [0.6, 1, 0.01, 0.01, 0, 0.01, 0.3],
        [1.0, 1.0, 1, 0.5, 0, 0.1, 1.0],
        [1.0, 0.5, 0.01, 1, 0, 0.3, 1.0],
        [0, 0, 0, 0, 1, 0, 0],
        [0.8, 0.1, 0.1, 0.5, 0, 1, 1.0],
        [0, 0, 0, 0, 0, 0, 1],
    ],
    dtype=cp.float64,
)


def normalized_entropy(raw, valid):
    """Compute entropy from the original probabilities before the CA power transform."""
    entropy = np.zeros(valid.shape, dtype=np.float32)
    for start in range(0, valid.shape[0], 256):
        block = slice(start, start + 256)
        p = raw[:, block].astype(np.float64)
        p = np.where(valid[None, block], p, 0)
        p /= np.maximum(p.sum(axis=0), 1e-30)[None]
        h = -(p * np.log(np.maximum(p, 1e-30))).sum(axis=0) / np.log(7)
        entropy[block] = np.where(valid[block], np.clip(h, 0, 1), 0)
    return entropy


def scale_weights(entropy, t1, t2, tau):
    """Return fixed weights for the 3x3, 5x5 and 7x7 windows, respectively."""
    if not (0 <= t1 < t2 <= 1 and tau > 0):
        raise ValueError("Invalid entropy thresholds or smoothing parameter")
    s1 = 1 / (1 + cp.exp(-(entropy - t1) / tau))
    s2 = 1 / (1 + cp.exp(-(entropy - t2) / tau))
    return cp.stack([s2, cp.maximum(s1 - s2, 0), 1 - s1], axis=-1).astype(cp.float32)


def neighbour_component(image, k, radius, beta, weight):
    """中心不计入；研究区外和栅格外均按0处理，与原CA边界保持一致。"""
    indicator = (image == k).astype(cp.float32)
    number = (
        cp.rint(
            uniform_filter(indicator, size=radius, mode="constant", cval=0)
            * (radius * radius)
        )
        - indicator
    )
    fraction = number / (radius * radius - 1)
    if beta != 1:
        fraction = fraction**beta
    # 先复现每个尺度的原float16邻域项，再float32融合，最后还原float16。
    return (fraction * weight).astype(cp.float16)


def neighborhood(image, scales, weights, beta):
    """Recompute the class composition after each synchronous update."""
    output = cp.empty((*image.shape, 7), cp.float16)
    for k, weight in enumerate(weights):
        combined = cp.zeros(image.shape, cp.float32)
        for channel, width in enumerate((3, 5, 7)):
            component = neighbour_component(image, k + 1, width, beta, weight)
            combined += component.astype(cp.float32) * scales[..., channel]
        output[..., k] = combined.astype(cp.float16)
    return output


def transition_cost(image, inertia):
    table = CHANGE_COST.astype(cp.float16)
    diag = cp.arange(7)
    table[diag, diag] = (table[diag, diag] * inertia).astype(cp.float16)
    return cp.concatenate([cp.zeros((1, 7), cp.float16), table])[image]


def change_effect_of_inertia(
    cur_diff_list, pre_diff_list, inertia, accelerate_rate=0.1
):
    """
    Changing Inertia Coefficient of Each Land Use Type

    Parameters:
    ---------------------
    cur_diff_list: list
        goal - cur
    pre_diff_list: list
        goal - pre
    accelerate_rate: float
        accelerate_rate
    """

    for idx in range(len(cur_diff_list)):
        cur_diff = float(cur_diff_list[idx])
        pre_diff = float(pre_diff_list[idx])

        if abs(cur_diff) < abs(pre_diff):
            adj_rate = cur_diff / pre_diff + accelerate_rate
            if adj_rate > 1:
                if cur_diff < 0:

                    inertia[idx] /= adj_rate
                elif cur_diff > 0:

                    inertia[idx] *= adj_rate

        elif cur_diff < pre_diff < 0:
            inertia[idx] *= pre_diff / cur_diff
        elif cur_diff > pre_diff > 0:
            inertia[idx] *= cur_diff / pre_diff


def count_land_use(img, landuse_count=7):
    """
    Return the number of each land use type

    Parameters:
    ------------------
    img: ndarray
        land use image
    landuse_count: int
        number of land use types
    """

    land_use_count_list = []
    for idx in range(landuse_count):
        landuse = idx + 1
        land_use_count_list.append(int(cp.count_nonzero(img == landuse)))
    return cp.array(land_use_count_list)


def propose(image, probability, scales, weights, beta, inertia):
    """Sample a destination for each cell. Zero-mass rows yield no transition."""
    effect = neighborhood(image, scales, weights, beta)
    mass = effect * probability * transition_cost(image, inertia)
    total = cp.sum(mass, axis=2, keepdims=True)
    mass = mass / cp.where(total > 0, total, cp.float16(1))
    draws = cp.random.uniform(size=(*image.shape, 1), dtype=cp.float32)
    return 8 - cp.sum((cp.cumsum(mass, axis=2) > draws).astype(cp.int8), axis=2)


def update(image, probability, valid, proposals, initial, current, goal, inertia, step):
    """Apply class-pair demand limits to proposals from a single landscape state."""
    result = image.copy()
    sources = cp.arange(1, 8)
    cp.random.shuffle(sources)
    destinations = cp.arange(1, 8)
    cp.random.shuffle(destinations)
    for source in sources:
        for dest in destinations:
            if source == dest:
                continue
            i, j = source - 1, dest - 1
            if step > 10 and (current[i] <= goal[i] or current[j] >= goal[j]):
                continue
            shrinking = initial[i] >= goal[i]
            growing = initial[j] <= goal[j]
            if shrinking and current[i] <= goal[i]:
                inertia[i] = 1
                continue
            if growing and current[j] >= goal[j]:
                inertia[j] = 1
                continue
            potential = probability[:, :, j]
            threshold = (cp.random.rand() + 1 / 4.0 + 0.1) / (step + 1)
            selected = (
                valid
                & (potential > threshold)
                & (proposals == dest)
                & (image == source)
            )
            values = potential[selected]
            if values.size > 100000:
                # Preserve the original cutoff in raster order. This is not a top-k sort.
                selected &= potential > values[99999]
            count = cp.count_nonzero(selected)
            if (shrinking and current[i] - count < goal[i]) or (
                growing and current[j] + count > goal[j]
            ):
                excess = count - min(current[i] - goal[i], goal[j] - current[j])
                rows, cols = cp.where(selected)
                indices = cp.arange(len(rows))
                cp.random.shuffle(indices)
                discard = indices[:excess]
                selected[rows[discard], cols[discard]] = False
            accepted = cp.count_nonzero(selected)
            current[i] -= accepted
            current[j] += accepted
            result[selected] = dest
    return result


def allocate(initial, raw, valid, goal, config, seed):
    """Allocate a target class count vector. Initial values outside the study area are 0."""
    settings = config["ca"]
    entropy = cp.asarray(normalized_entropy(raw, valid))
    scales = scale_weights(entropy, **config["entropy"])
    image = cp.asarray(initial, dtype=cp.uint8)
    probability = cp.asarray(np.moveaxis(raw, 0, -1), cp.float16)
    if settings["alpha"] != 1:
        powered = cp.maximum(probability.astype(cp.float32), 0) ** settings["alpha"]
        total = cp.sum(powered, axis=2, keepdims=True)
        probability = (powered / cp.maximum(total, 1e-12)).astype(cp.float16)
        del powered, total
    mask = cp.asarray(valid)
    goal = cp.asarray(goal)
    start = count_land_use(image)
    previous = start.copy()
    inertia = cp.ones(7, dtype=cp.float64)
    cp.random.seed(seed)
    for step in range(settings["iterations"]):
        current = count_land_use(image)
        change_effect_of_inertia(goal - current, goal - previous, inertia)
        previous = current.copy()
        if bool(cp.all(current == goal)):
            break
        proposals = propose(
            image, probability, scales, settings["weights"], settings["beta"], inertia
        )
        image = update(
            image, probability, mask, proposals, start, current, goal, inertia, step
        )
        del proposals
    return cp.asnumpy(image).astype(np.int16)
