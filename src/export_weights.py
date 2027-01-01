"""Save the ANN weights for the online API, and check the results match."""
from pathlib import Path

import numpy as np
import tensorflow as tf

MODELS = Path(__file__).resolve().parent.parent / "models"

model = tf.keras.models.load_model(
    MODELS / "ann_credit_default_model.keras", compile=False
)
dense = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense)]

arrays = {}
for i, layer in enumerate(dense):
    arrays[f"w{i}"], arrays[f"b{i}"] = layer.get_weights()
np.savez(MODELS / "ann_weights.npz", **arrays)

# Compare the NumPy calculation with TensorFlow on random scaled inputs
x = np.random.default_rng(0).normal(size=(1000, 3)).astype("float32")
out = x
for i in range(len(dense)):
    out = out @ arrays[f"w{i}"] + arrays[f"b{i}"]
    if i < len(dense) - 1:
        out = np.maximum(out, 0)
out = 1 / (1 + np.exp(-out))

difference = np.abs(out - model.predict(x, verbose=0)).max()
print("Dense layers:", len(dense))
print("Largest difference:", difference)
assert difference < 1e-5, "Results do not match. Do not deploy."
print("OK: saved models/ann_weights.npz")