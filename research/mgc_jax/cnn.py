"""1D-CNN auf Mel-Fenstern in reinem JAX (H4). Architektur fix, nicht getunt.

Eingabe (B, T, 128): Zeit x Mel-Bänder, die Mel-Bänder sind die Kanäle.
Conv1D(128->64, k=5) + ReLU, MaxPool 2, Conv1D(64->64, k=5) + ReLU, Mittel über die Zeit, Dense(64->10).
Adam wie in models.py, eigener Schritt, weil die Parameterstruktur ein Dict ist.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

N_MELS = 128
N_CLASSES = 10
KERNEL = 5
CHANNELS = 64


def init_cnn(key: jax.Array) -> dict:
    k1, k2, k3 = jax.random.split(key, 3)

    def conv(k, c_in, c_out):
        scale = jnp.sqrt(2.0 / (KERNEL * c_in))  # He-Init, passend zu ReLU
        return jax.random.normal(k, (KERNEL, c_in, c_out)) * scale, jnp.zeros(c_out)

    return {
        "conv1": conv(k1, N_MELS, CHANNELS),
        "conv2": conv(k2, CHANNELS, CHANNELS),
        "dense": (jax.random.normal(k3, (CHANNELS, N_CLASSES)) * jnp.sqrt(2.0 / CHANNELS),
                  jnp.zeros(N_CLASSES)),
    }


def _conv1d(x: jnp.ndarray, W: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    y = jax.lax.conv_general_dilated(x, W, window_strides=(1,), padding="VALID",
                                     dimension_numbers=("NWC", "WIO", "NWC"))
    return y + b


def _maxpool2(x: jnp.ndarray) -> jnp.ndarray:
    return jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, 2, 1), (1, 2, 1), "VALID")


def forward(params: dict, x: jnp.ndarray) -> jnp.ndarray:
    h = jax.nn.relu(_conv1d(x, *params["conv1"]))
    h = _maxpool2(h)
    h = jax.nn.relu(_conv1d(h, *params["conv2"]))
    h = jnp.mean(h, axis=1)
    W, b = params["dense"]
    return h @ W + b


def loss_fn(params: dict, x: jnp.ndarray, y: jnp.ndarray, l2: float) -> jnp.ndarray:
    log_p = jax.nn.log_softmax(forward(params, x))
    nll = -jnp.mean(jnp.take_along_axis(log_p, y[:, None], axis=1))
    reg = sum(jnp.sum(W * W) for W, _ in params.values())
    return nll + l2 * reg


@partial(jax.jit, static_argnames=("lr", "l2"))
def _train_step(params, opt, x, y, lr: float, l2: float):
    b1, b2, eps = 0.9, 0.999, 1e-8
    loss, grads = jax.value_and_grad(loss_fn)(params, x, y, l2)
    t = opt["t"] + 1
    m = jax.tree_util.tree_map(lambda m_, g: b1 * m_ + (1 - b1) * g, opt["m"], grads)
    v = jax.tree_util.tree_map(lambda v_, g: b2 * v_ + (1 - b2) * g * g, opt["v"], grads)
    m_hat = jax.tree_util.tree_map(lambda m_: m_ / (1 - b1 ** t), m)
    v_hat = jax.tree_util.tree_map(lambda v_: v_ / (1 - b2 ** t), v)
    params = jax.tree_util.tree_map(lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + eps),
                                    params, m_hat, v_hat)
    return params, {"m": m, "v": v, "t": t}, loss


def train_cnn(X: np.ndarray, y: np.ndarray, *, steps: int = 600, batch_size: int = 64,
              lr: float = 1e-3, l2: float = 1e-4, seed: int = 0) -> dict:
    """Mini-Batch-Adam auf Fenster-Ebene. X: (N, T, 128), bereits standardisiert; y: (N,) Klassen."""
    assert X.ndim == 3 and X.shape[2] == N_MELS, "erwartet (N, T, 128)"
    key = jax.random.PRNGKey(seed)
    key, k_init = jax.random.split(key)
    params = init_cnn(k_init)
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    opt = {"m": zeros, "v": zeros, "t": jnp.array(0, dtype=jnp.int32)}
    Xj, yj = jnp.asarray(X, dtype=jnp.float32), jnp.asarray(y, dtype=jnp.int32)
    rng = np.random.default_rng(seed)
    n = len(y)
    for _ in range(steps):
        idx = rng.choice(n, size=min(batch_size, n), replace=False)
        params, opt, _ = _train_step(params, opt, Xj[idx], yj[idx], lr=lr, l2=l2)
    return params


@jax.jit
def _proba(params: dict, x: jnp.ndarray) -> jnp.ndarray:
    return jax.nn.softmax(forward(params, x), axis=1)


def window_proba(params: dict, X: np.ndarray, batch: int = 512) -> np.ndarray:
    """Softmax-Wahrscheinlichkeiten je Fenster, in Blöcken berechnet, um den Speicher zu begrenzen."""
    out = [np.asarray(_proba(params, jnp.asarray(X[i:i + batch], dtype=jnp.float32)))
           for i in range(0, len(X), batch)]
    return np.concatenate(out, axis=0)
