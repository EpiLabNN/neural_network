"""A small NumPy feedforward regressor trained by backpropagation and Adam."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class BetaEstimator:
    """21 -> 32 tanh -> 1 linear beta estimator by default.

    Features are log1p-transformed then standardized with training statistics.
    Targets are standardized for optimization. Predictions are unbounded linear
    regression outputs; neither true test labels nor beta bounds are used.
    """

    def __init__(self, input_size: int = 21, hidden_size: int = 32, seed: int = 3346):
        for name, value in (("input_size", input_size), ("hidden_size", hidden_size)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.seed = seed
        self.history: dict[str, list[float]] = {"train_mse": [], "validation_mse": []}
        self.best_epoch = 0
        self._fitted = False

    def _features(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.input_size:
            raise ValueError(f"X must have shape (n_outbreaks, {self.input_size})")
        if not np.all(np.isfinite(X)) or np.any(X < 0):
            raise ValueError("X must contain finite, nonnegative counts")
        return np.log1p(X)

    @staticmethod
    def _targets(y: np.ndarray, rows: int) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        if y.shape != (rows,) or rows == 0:
            raise ValueError("y must be a nonempty vector matching the number of rows")
        if not np.all(np.isfinite(y)) or np.any(y < 0):
            raise ValueError("beta targets must be finite and nonnegative")
        return y

    def _forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = np.tanh(X @ self.W1 + self.b1)
        return hidden, (hidden @ self.W2 + self.b2).ravel()

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_validation: np.ndarray,
        y_validation: np.ndarray,
        epochs: int = 300,
        batch_size: int = 64,
        learning_rate: float = 0.001,
        patience: int = 30,
    ) -> dict[str, list[float]]:
        """Train, select the lowest validation-MSE weights, and return history.

        Calling fit again starts a fresh reproducible training run. Validation
        data select the stopping epoch but never fit normalization statistics.
        """
        for name, value in (("epochs", epochs), ("batch_size", batch_size), ("patience", patience)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        train = self._features(X_train)
        validation = self._features(X_validation)
        targets = self._targets(y_train, len(train))
        validation_targets = self._targets(y_validation, len(validation))
        self.feature_mean = train.mean(axis=0)
        self.feature_scale = train.std(axis=0)
        self.feature_scale[self.feature_scale < 1e-8] = 1.0
        self.target_mean = float(targets.mean())
        self.target_scale = float(targets.std())
        if self.target_scale < 1e-8:
            self.target_scale = 1.0
        train = (train - self.feature_mean) / self.feature_scale
        validation = (validation - self.feature_mean) / self.feature_scale
        targets = (targets - self.target_mean) / self.target_scale
        validation_targets = (validation_targets - self.target_mean) / self.target_scale

        rng = np.random.default_rng(self.seed)
        self.W1 = rng.normal(0, np.sqrt(1 / self.input_size), (self.input_size, self.hidden_size))
        self.b1 = np.zeros(self.hidden_size)
        self.W2 = rng.normal(0, np.sqrt(1 / self.hidden_size), (self.hidden_size, 1))
        self.b2 = np.zeros(1)
        parameters = [self.W1, self.b1, self.W2, self.b2]
        first_moments = [np.zeros_like(p) for p in parameters]
        second_moments = [np.zeros_like(p) for p in parameters]
        self.history = {"train_mse": [], "validation_mse": []}
        best_loss, stale_epochs, step = np.inf, 0, 0
        best_weights = [p.copy() for p in parameters]

        for epoch in range(epochs):
            order = rng.permutation(len(train))
            for start in range(0, len(train), batch_size):
                indices = order[start:start + batch_size]
                X_batch, y_batch = train[indices], targets[indices]
                hidden, prediction = self._forward(X_batch)
                output_gradient = (2 / len(indices)) * (prediction - y_batch)[:, None]
                hidden_gradient = (output_gradient @ self.W2.T) * (1 - hidden**2)
                gradients = [
                    X_batch.T @ hidden_gradient,
                    hidden_gradient.sum(axis=0),
                    hidden.T @ output_gradient,
                    output_gradient.sum(axis=0),
                ]
                step += 1
                for parameter, gradient, first, second in zip(
                    parameters, gradients, first_moments, second_moments,
                ):
                    first *= 0.9
                    first += 0.1 * gradient
                    second *= 0.999
                    second += 0.001 * gradient**2
                    parameter -= learning_rate * (first / (1 - 0.9**step)) / (
                        np.sqrt(second / (1 - 0.999**step)) + 1e-8
                    )

            train_mse = float(np.mean((self._forward(train)[1] - targets)**2) * self.target_scale**2)
            val_mse = float(np.mean((self._forward(validation)[1] - validation_targets)**2) * self.target_scale**2)
            if not np.isfinite(train_mse) or not np.isfinite(val_mse):
                self._fitted = False
                raise FloatingPointError("Training diverged; reduce learning_rate")
            self.history["train_mse"].append(train_mse)
            self.history["validation_mse"].append(val_mse)
            if val_mse < best_loss:
                best_loss, stale_epochs = val_mse, 0
                best_weights = [p.copy() for p in parameters]
                self.best_epoch = epoch + 1
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break

        self.W1, self.b1, self.W2, self.b2 = best_weights
        self._fitted = True
        return self.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return one beta estimate in units of inverse days for each row."""
        if not self._fitted:
            raise RuntimeError("Call fit or load a saved model before predict")
        features = (self._features(X) - self.feature_mean) / self.feature_scale
        return self._forward(features)[1] * self.target_scale + self.target_mean

    def save(self, path: str | Path) -> Path:
        """Save weights and preprocessing statistics as a pickle-free NPZ."""
        if not self._fitted:
            raise RuntimeError("Cannot save an unfitted model")
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = json.dumps({
            "format_version": 1, "input_size": self.input_size,
            "hidden_size": self.hidden_size, "seed": self.seed,
            "best_epoch": self.best_epoch,
        })
        np.savez_compressed(
            path, metadata=metadata, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
            feature_mean=self.feature_mean, feature_scale=self.feature_scale,
            target_mean=self.target_mean, target_scale=self.target_scale,
            train_mse=self.history["train_mse"], validation_mse=self.history["validation_mse"],
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> BetaEstimator:
        """Restore a model without allowing pickle deserialization."""
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"].item()))
            if metadata.get("format_version") != 1:
                raise ValueError("Unsupported model format")
            model = cls(metadata["input_size"], metadata["hidden_size"], metadata["seed"])
            shapes = {
                "W1": (model.input_size, model.hidden_size), "b1": (model.hidden_size,),
                "W2": (model.hidden_size, 1), "b2": (1,),
                "feature_mean": (model.input_size,), "feature_scale": (model.input_size,),
            }
            for name, shape in shapes.items():
                value = np.asarray(data[name], dtype=float)
                if value.shape != shape or not np.all(np.isfinite(value)):
                    raise ValueError(f"Invalid saved model array: {name}")
                setattr(model, name, value.copy())
            model.target_mean = float(data["target_mean"].item())
            model.target_scale = float(data["target_scale"].item())
            if (not np.isfinite(model.target_mean) or not np.isfinite(model.target_scale)
                    or model.target_scale <= 0 or np.any(model.feature_scale <= 0)):
                raise ValueError("Invalid saved model normalization statistics")
            model.history = {key: data[key].astype(float).tolist()
                             for key in ("train_mse", "validation_mse")}
            model.best_epoch = int(metadata["best_epoch"])
            model._fitted = True
            return model
