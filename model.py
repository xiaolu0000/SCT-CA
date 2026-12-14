"""SCT suitability network with channel recalibration and batch-wise center attention."""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Reshape,
    Multiply,
    LayerNormalization,
    Layer,
    Lambda,
)

BATCH_SIZE = 512
CONFIG = {
    "learning_rate": 0.001,
    "dense": [64, 32],
    "dropout": [0.2, 0.3],
    "heads": 4,
    "head_dim": 16,
    "se_reduction": 4,
}


def pack_batch(patches):
    """固定512输入；最后一批补零，补位像元不参与注意力。"""
    count = len(patches)
    if not 0 < count <= BATCH_SIZE:
        raise ValueError("每批应包含1～512个真实小块")
    values = np.zeros((BATCH_SIZE, 5, 5, 15), dtype=np.float32)
    values[:count] = patches
    return {"patch": values, "valid_token": np.arange(BATCH_SIZE) < count}


def make_dataset(features, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((features, labels))
    if training:
        ds = ds.shuffle(
            min(len(labels), 100000), seed=42, reshuffle_each_iteration=True
        )

    def pad(x, y):
        count = tf.shape(y)[0]
        x = tf.pad(x, [[0, BATCH_SIZE - count], [0, 0], [0, 0], [0, 0]])
        y = tf.pad(y, [[0, BATCH_SIZE - count], [0, 0]])
        valid = tf.range(BATCH_SIZE) < count
        x.set_shape((BATCH_SIZE, 5, 5, 15))
        y.set_shape((BATCH_SIZE, labels.shape[1]))
        return {"patch": x, "valid_token": valid}, y, tf.cast(valid, tf.float32)

    return (
        ds.batch(BATCH_SIZE, drop_remainder=False).map(pad).prefetch(tf.data.AUTOTUNE)
    )


class CenterMHA(Layer):
    """(B,15)→(B,15): 512个中心像元间多头自注意力, 计算j对i的影响"""

    def __init__(self, num_heads=4, head_dim=16, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.head_dim = head_dim

    def build(self, input_shape):
        D = int(input_shape[0][-1])
        H = self.num_heads
        Dk = self.head_dim
        self.qkv = Dense(H * Dk * 3, name="qkv")  # 合并QKV投影
        self.out_proj = Dense(D, name="oproj")  # 输出投影回15维
        self.ln = LayerNormalization(epsilon=1e-6, name="ln")
        super().build(input_shape)

    def attend(self, x, valid):
        B = tf.shape(x)[0]
        H = self.num_heads
        Dk = self.head_dim
        qkv = self.qkv(x)  # (B,H*Dk*3)
        qkv = tf.reshape(qkv, [B, H, 3, Dk])
        q, k, v = qkv[:, :, 0, :], qkv[:, :, 1, :], qkv[:, :, 2, :]  # each (B,H,Dk)
        # 缩放点积注意力
        # b、j分别表示两个独立的像元；h表示相同的注意力头。
        s = tf.einsum("bhd,jhd->bhj", q, k) / tf.sqrt(
            tf.cast(Dk, tf.float32)
        )  # (B,H,B)
        mask = (
            tf.cast(valid, tf.bool)[:, None, None]
            & tf.cast(valid, tf.bool)[None, None, :]
        )
        a = tf.nn.softmax(tf.where(mask, s, tf.constant(-1e9)), axis=-1)
        a = tf.where(mask, a, tf.zeros_like(a))
        o = tf.einsum("bhj,jhd->bhd", a, v)  # (B,H,Dk)
        o = tf.reshape(o, [B, H * Dk])
        enhanced = self.ln(x + self.out_proj(o))
        return enhanced * tf.cast(valid[:, None], enhanced.dtype), a

    def call(self, inputs):
        x, valid = inputs
        return self.attend(x, valid)[0]

    def get_config(self):
        c = super().get_config()
        c.update({"num_heads": self.num_heads, "head_dim": self.head_dim})
        return c


def se_block(x, nb=15, red=4, name="se"):
    gap = GlobalAveragePooling2D(name=f"{name}_gap")(x)
    rd = max(1, nb // red)
    e = Dense(rd, activation="relu", name=f"{name}_d1")(gap)
    e = Dense(nb, activation="sigmoid", name=f"{name}_d2")(e)
    w = Reshape((1, 1, nb), name=f"{name}_rsp")(e)
    return Multiply(name=f"{name}_scl")([x, w])


def replace_center_fn(inputs):
    patch, new_center = inputs  # patch:(B,5,5,15), new_center:(B,15)
    B = tf.shape(patch)[0]
    flat = tf.reshape(patch, [B, 25, 15])  # 展平空间维
    indices = tf.stack([tf.range(B), tf.fill([B], 12)], axis=1)  # 位置12=中心
    flat_new = tf.tensor_scatter_nd_update(flat, indices, new_center)
    return tf.reshape(flat_new, [B, 5, 5, 15])


def create_model(config):
    """SE, cross-location center-cell attention, local convolution and classification."""
    inputs = Input(shape=(5, 5, 15), name="patch")
    valid = Input(shape=(), dtype=tf.bool, name="valid_token")
    attended = se_block(inputs, nb=15, red=config["se_reduction"], name="se")
    center = Lambda(lambda t: t[:, 2, 2, :], name="extract_center")(attended)
    enhanced = CenterMHA(
        num_heads=config["heads"], head_dim=config["head_dim"], name="cmha"
    )([center, valid])
    x = Lambda(replace_center_fn, name="replace_center")([attended, enhanced])
    x = Conv2D(32, 3, activation="relu", padding="valid", name="c1")(x)
    x = MaxPooling2D(2, name="p1")(x)
    x = Flatten(name="f1")(x)
    for i, (width, drop) in enumerate(zip(config["dense"], config["dropout"]), 1):
        x = Dense(width, activation="relu", name=f"d{i}")(x)
        x = Dropout(drop, name=f"dr{i}")(x)
    output = Dense(7, activation="softmax", name="out")(x)
    model = Model({"patch": inputs, "valid_token": valid}, output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config["learning_rate"]),
        loss="categorical_crossentropy",
    )
    return model
