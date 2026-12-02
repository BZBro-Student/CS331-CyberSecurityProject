# predictor.py
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from . import config


class PhishingPredictor:
    def __init__(
        self,
        model_path: Path = config.MODEL_PATHS["ensemble"],
        weights_path: Path = config.WEIGHTS_FILE,
    ):
        self.model = tf.keras.models.load_model(model_path)
        self.weights_path = weights_path
        self.weights = self._load_weights()

    def _load_weights(self) -> dict[str, float]:
        if self.weights_path.exists():
            try:
                data = json.loads(self.weights_path.read_text(encoding="utf-8"))
                return self._validate_and_normalize(data)
            except (json.JSONDecodeError, ValueError):
                pass
        return self._validate_and_normalize(config.DEFAULT_MODEL_WEIGHTS)

    def _validate_and_normalize(self, weights: dict[str, float]) -> dict[str, float]:
        required = set(config.DEFAULT_MODEL_WEIGHTS.keys())
        if set(weights.keys()) != required:
            raise ValueError(f"Weights must contain exact keys: {required}")
        if any(w < 0 for w in weights.values()):
            raise ValueError("Weights must be non-negative.")

        total = sum(weights.values())
        if total == 0:
            raise ValueError("At least one weight must be greater than 0.")

        return {k: float(v) / total for k, v in weights.items()}

    def set_weights(self, weights: dict[str, float], persist: bool = True) -> dict[str, float]:
        """Update weights at runtime and optionally save them to weights.json."""
        self.weights = self._validate_and_normalize(weights)
        if persist:
            self.weights_path.write_text(json.dumps(self.weights, indent=2), encoding="utf-8")
        return self.weights

    def predict_email(
        self,
        sender: str,
        subject: str,
        body: str,
        urls: float | int,
        weights: dict[str, float] | None = None,
    ) -> dict:
        """Score a single email and return the final probability plus per-model breakdown."""
        active_weights = (
            self._validate_and_normalize(weights) if weights is not None else self.weights
        )

        # Match the exact (1, 1) input shapes used during training in data.py
        inputs = {
            "sender": tf.constant([[sender]], dtype=tf.string),
            "subject": tf.constant([[subject]], dtype=tf.string),
            "body": tf.constant([[body]], dtype=tf.string),
            "urls": tf.constant([[float(urls)]], dtype=tf.float32),
        }

        outputs = self.model(inputs, training=False)

        breakdown = {
            name: float(outputs[name].numpy()[0, 0])
            for name in active_weights
        }
        final_score = sum(
            active_weights[name] * breakdown[name] for name in active_weights
        )

        return {
            "score": final_score,
            "breakdown": breakdown,
            "weights_used": active_weights,
        }