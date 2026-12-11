"""
Run the trained MLP with NumPy only (no TensorFlow needed).

Training uses TensorFlow/Keras. For the web app we export the learned weights
(Dense kernels/biases and BatchNorm statistics) to models/mlp_weights.npz and
compute the same forward pass here:  Dense -> BatchNorm -> ReLU (x3) -> Dense -> sigmoid.
Dropout does nothing at prediction time, so it is skipped.
"""
from __future__ import annotations

import numpy as np


def export_weights(keras_model, path) -> None:
    """Save every Dense and BatchNormalization layer's weights, in order."""
    arrays = {}
    i = 0
    for layer in keras_model.layers:
        kind = type(layer).__name__
        if kind == "Dense":
            k, b = layer.get_weights()
            arrays[f"{i:02d}_dense_kernel"], arrays[f"{i:02d}_dense_bias"] = k, b
            i += 1
        elif kind == "BatchNormalization":
            g, beta, mean, var = layer.get_weights()
            arrays[f"{i:02d}_bn_gamma"], arrays[f"{i:02d}_bn_beta"] = g, beta
            arrays[f"{i:02d}_bn_mean"], arrays[f"{i:02d}_bn_var"] = mean, var
            arrays[f"{i:02d}_bn_eps"] = np.array(layer.epsilon)
            i += 1
    np.savez(path, **arrays)


class NumpyMLP:
    """Drop-in replacement for the Keras model at prediction time."""

    def __init__(self, path):
        z = np.load(path)
        names = sorted({k[:2] for k in z.files})
        self.steps = []
        for n in names:
            if f"{n}_dense_kernel" in z.files:
                self.steps.append(("dense", z[f"{n}_dense_kernel"], z[f"{n}_dense_bias"]))
            else:
                scale = z[f"{n}_bn_gamma"] / np.sqrt(z[f"{n}_bn_var"] + float(z[f"{n}_bn_eps"]))
                shift = z[f"{n}_bn_beta"] - z[f"{n}_bn_mean"] * scale
                self.steps.append(("bn", scale, shift))

    def predict(self, X: np.ndarray) -> np.ndarray:
        h = np.asarray(X, dtype=np.float64)
        n_dense = sum(s[0] == "dense" for s in self.steps)
        seen = 0
        for kind, a, b in self.steps:
            if kind == "dense":
                h = h @ a + b
                seen += 1
                if seen == n_dense:                 # output layer
                    return 1.0 / (1.0 + np.exp(-h.ravel()))
            else:                                   # batch norm, then ReLU
                h = np.maximum(h * a + b, 0.0)
        raise RuntimeError("model has no output layer")
