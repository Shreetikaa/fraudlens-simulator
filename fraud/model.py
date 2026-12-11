"""The Deep Feedforward Neural Network (MLP) from the project proposal."""
from __future__ import annotations

from . import config


def build_mlp(n_features: int, loss: str = "weighted_bce", seed: int = 42,
              lr: float = config.LEARNING_RATE):
    """Input -> [Dense128-BN-ReLU-Dropout0.2] -> [Dense64-BN-ReLU-Dropout0.2]
             -> [Dense32-BN-ReLU-Dropout0.3] -> Dense1(sigmoid)

    loss: "weighted_bce" (train with class_weight) or "focal"."""
    from tensorflow import keras
    from tensorflow.keras import layers

    keras.utils.set_random_seed(seed)
    inputs = keras.Input(shape=(n_features,), name="transaction_features")
    x = inputs
    for units, drop in [(128, 0.2), (64, 0.2), (32, 0.3)]:
        x = layers.Dense(units, kernel_initializer="he_normal")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(drop)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="fraud_probability")(x)
    model = keras.Model(inputs, outputs, name=f"fraud_mlp_{loss}")

    if loss == "focal":
        loss_fn = keras.losses.BinaryFocalCrossentropy(
            apply_class_balancing=True, alpha=config.FOCAL_ALPHA, gamma=config.FOCAL_GAMMA)
    else:
        loss_fn = keras.losses.BinaryCrossentropy()
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss=loss_fn,
                  metrics=[keras.metrics.AUC(curve="PR", name="auprc"),
                           keras.metrics.AUC(curve="ROC", name="roc_auc"),
                           keras.metrics.Precision(name="precision"),
                           keras.metrics.Recall(name="recall")])
    return model


def risk_level(prob: float, threshold: float) -> str:
    if prob >= threshold:
        return "HIGH"
    if prob >= threshold / 2:
        return "MEDIUM"
    return "LOW"
