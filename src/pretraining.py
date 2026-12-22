"""Pretraining: turn source-task data into an encoder worth transferring.

Two objectives, because "pretraining" is not one thing:

* **Supervised** — train the full network on the source label (plan downgrade).
  The representation is shaped by a *different* decision boundary over the same
  drivers, which is the closest small-scale analogue of ImageNet pretraining.
* **Self-supervised** — train a denoising autoencoder on source features only,
  no labels at all.  Each row is corrupted by zeroing 15% of its entries and the
  network must reconstruct the clean row.  The bottleneck (24 -> 12) is the
  representation; the decoder is thrown away.

Both return a :class:`PretrainResult` whose ``model`` is the *pretrained* network
and whose encoder is the first ``config.ENCODER_LAYERS`` layers.  Nothing here
knows about the target task: that separation is what makes "pretraining" and
"fine-tuning" distinguishable stages rather than one long training run.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config, metrics, training
from .nn import MLP, binary_cross_entropy_with_logits, mean_squared_error
from .optim import build_optimizer
from .rng import Rng

Array = np.ndarray


# ---------------------------------------------------------------------------
# Result record
# ---------------------------------------------------------------------------
@dataclass
class PretrainResult:
    name: str
    objective: str
    model: MLP
    history: List[Dict[str, float]] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    seconds: float = 0.0
    config: Dict[str, object] = field(default_factory=dict)
    extra: Dict[str, float] = field(default_factory=dict)

    @property
    def encoder_layers(self) -> int:
        return config.ENCODER_LAYERS

    @property
    def epochs_run(self) -> int:
        return len(self.history)

    @property
    def final_train_loss(self) -> float:
        return float(self.history[-1]["train_loss"]) if self.history else float("nan")

    def encoder_parameters(self) -> List[Tuple[Array, Array]]:
        return self.model.encoder_parameters(self.encoder_layers)

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "objective": self.objective,
            "architecture": list(self.model.layer_sizes),
            "encoder_layers": self.encoder_layers,
            "encoder_widths": list(self.model.layer_sizes[: self.encoder_layers + 1]),
            "parameters": self.model.n_parameters,
            "encoder_parameters": int(
                sum(W.size + b.size for W, b in self.encoder_parameters())
            ),
            "epochs_run": self.epochs_run,
            "best_epoch": self.best_epoch,
            "best_validation_loss": self.best_val_loss,
            "final_train_loss": self.final_train_loss,
            "seconds": self.seconds,
            "config": self.config,
            "extra": self.extra,
            "trainable_layers": [
                index for index, flag in enumerate(self.model.trainable) if flag
            ],
        }


# ---------------------------------------------------------------------------
# Source holdout
# ---------------------------------------------------------------------------
def stratified_holdout(y: Array, fraction: float, seed: int) -> Tuple[List[int], List[int]]:
    """Split source row indices into (fit, validation), keeping the base rate."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be inside (0, 1)")
    y = np.asarray(y)
    rng = Rng(seed)
    fit: List[int] = []
    holdout: List[int] = []
    for label in np.unique(y):
        class_indices = np.flatnonzero(y == label).tolist()
        rng.shuffle(class_indices)
        n_holdout = max(1, int(round(len(class_indices) * fraction)))
        holdout.extend(class_indices[:n_holdout])
        fit.extend(class_indices[n_holdout:])
    rng.shuffle(fit)
    return sorted(fit), sorted(holdout)


# ---------------------------------------------------------------------------
# Supervised pretraining
# ---------------------------------------------------------------------------
def pretrain_supervised(
    X_source: Array,
    y_source: Array,
    seed: int = config.PRETRAIN_SEED,
    epochs: int = config.PRETRAIN_EPOCHS,
    batch_size: int = config.PRETRAIN_BATCH_SIZE,
    learning_rate: float = config.PRETRAIN_LEARNING_RATE,
    l2: float = config.PRETRAIN_L2,
    patience: int = config.PRETRAIN_PATIENCE,
    validation_fraction: float = config.PRETRAIN_VALIDATION_FRACTION,
) -> PretrainResult:
    """Train ``input -> 24 -> 12 -> 1`` on the source label."""
    X_source = np.asarray(X_source, dtype=np.float64)
    y_source = np.asarray(y_source).reshape(-1)
    if X_source.shape[0] != y_source.size:
        raise ValueError("source matrix and labels disagree")

    fit_indices, holdout_indices = stratified_holdout(
        y_source, validation_fraction, seed + 101
    )
    model = MLP(
        [X_source.shape[1]] + list(config.ENCODER_HIDDEN) + [1],
        hidden_activation=config.HIDDEN_ACTIVATION,
        output_activation="sigmoid",
        seed=seed,
        initialisation=config.INITIALISATION,
    )
    started = time.perf_counter()
    result = training.train_mlp(
        model,
        X_source[fit_indices],
        y_source[fit_indices],
        X_source[holdout_indices],
        y_source[holdout_indices],
        training.TrainingConfig(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            optimizer=config.OPTIMIZER,
            l2=l2,
            dropout=0.0,
            patience=patience,
            shuffle=True,
            seed=seed,
        ),
    )
    holdout_probabilities = model.predict_proba(X_source[holdout_indices])
    return PretrainResult(
        name="supervised_source",
        objective="supervised binary classification on the source label (downgrade)",
        model=model,
        history=result.history,
        best_epoch=result.best_epoch,
        best_val_loss=result.best_val_loss,
        seconds=time.perf_counter() - started,
        config={
            "source_rows": int(X_source.shape[0]),
            "fit_rows": len(fit_indices),
            "validation_rows": len(holdout_indices),
            "source_positive_rate": float(np.mean(y_source)),
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "l2": l2,
            "patience": patience,
            "seed": seed,
        },
        extra={
            "source_holdout_roc_auc": float(
                metrics.roc_auc(y_source[holdout_indices], holdout_probabilities)
            ),
            "source_holdout_log_loss": float(
                metrics.log_loss(y_source[holdout_indices], holdout_probabilities)
            ),
        },
    )


# ---------------------------------------------------------------------------
# Self-supervised (denoising autoencoder) pretraining
# ---------------------------------------------------------------------------
def _denoise_mask(shape: Tuple[int, int], probability: float, rng: Rng) -> Array:
    """1.0 = keep, 0.0 = corrupted, drawn independently per entry."""
    if not 0.0 <= probability < 1.0:
        raise ValueError("probability must be in [0, 1)")
    values = [
        1.0 if rng.random() >= probability else 0.0
        for _ in range(shape[0] * shape[1])
    ]
    return np.array(values, dtype=np.float64).reshape(shape)


def pretrain_self_supervised(
    X_source: Array,
    seed: int = config.PRETRAIN_SEED,
    epochs: int = config.AUTOENCODER_EPOCHS,
    batch_size: int = config.AUTOENCODER_BATCH_SIZE,
    learning_rate: float = config.AUTOENCODER_LEARNING_RATE,
    l2: float = config.AUTOENCODER_L2,
    patience: int = config.AUTOENCODER_PATIENCE,
    corruption: float = config.DENOISE_PROBABILITY,
    validation_fraction: float = config.PRETRAIN_VALIDATION_FRACTION,
) -> PretrainResult:
    """Denoising autoencoder: ``14 -> 24 -> 12 -> 24 -> 14``, no labels used."""
    X_source = np.asarray(X_source, dtype=np.float64)
    if X_source.ndim != 2:
        raise ValueError("expected a 2-D feature matrix")

    rng_split = Rng(seed + 202)
    order = rng_split.permutation(X_source.shape[0])
    n_validation = max(1, int(round(X_source.shape[0] * validation_fraction)))
    validation_indices = sorted(order[:n_validation])
    fit_indices = sorted(order[n_validation:])

    X_fit = X_source[fit_indices]
    X_validation = X_source[validation_indices]
    n_features = X_source.shape[1]

    model = MLP(
        [n_features] + list(config.ENCODER_HIDDEN) + list(reversed(config.ENCODER_HIDDEN)) + [n_features],
        hidden_activation=config.HIDDEN_ACTIVATION,
        output_activation="linear",
        seed=seed,
        initialisation=config.INITIALISATION,
    )
    optimiser = build_optimizer(
        config.OPTIMIZER, model, learning_rate=learning_rate, l2=l2
    )
    shuffle_rng = Rng(seed + 203)
    mask_rng = Rng(seed + 204)
    # One fixed corruption pattern for validation, so the monitored number is
    # comparable epoch to epoch instead of moving with the mask.
    validation_mask = _denoise_mask(X_validation.shape, corruption, Rng(seed + 205))
    train_mask = _denoise_mask(X_fit.shape, corruption, Rng(seed + 206))

    result = PretrainResult(
        name="self_supervised_source",
        objective="denoising autoencoder reconstruction on source features (no labels)",
        model=model,
        config={
            "source_rows": int(X_source.shape[0]),
            "fit_rows": len(fit_indices),
            "validation_rows": len(validation_indices),
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "l2": l2,
            "patience": patience,
            "corruption_probability": corruption,
            "seed": seed,
        },
    )
    best_parameters = model.get_params().copy()
    epochs_without_improvement = 0
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        batch_losses: List[float] = []
        for index in training.batch_indices(
            X_fit.shape[0], batch_size, shuffle_rng, shuffle=True
        ):
            clean = X_fit[index]
            noisy = clean * _denoise_mask(clean.shape, corruption, mask_rng)
            reconstruction = model.forward(noisy, training=False)
            loss, d_predictions = mean_squared_error(reconstruction, clean)
            optimiser.step(model.backward(d_predictions))
            batch_losses.append(loss)

        train_loss = float(
            mean_squared_error(
                model.forward(X_fit * train_mask, training=False), X_fit
            )[0]
        )
        validation_loss = mean_squared_error(
            model.forward(X_validation * validation_mask, training=False), X_validation
        )[0]
        clean_loss = mean_squared_error(model.forward(X_validation, training=False), X_validation)[0]
        result.history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "validation_loss": float(validation_loss),
                "clean_validation_loss": float(clean_loss),
                "train_loss_batch_mean": float(np.mean(batch_losses)),
            }
        )

        if validation_loss < result.best_val_loss - 1e-5:
            result.best_val_loss = float(validation_loss)
            result.best_epoch = epoch
            best_parameters = model.get_params().copy()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if patience and epochs_without_improvement >= patience:
                break

    if result.best_epoch == 0:
        result.best_epoch = 1
        result.best_val_loss = float(result.history[0]["validation_loss"])

    model.set_params(best_parameters)
    result.seconds = time.perf_counter() - started
    result.extra = {
        "best_denoised_validation_mse": float(result.best_val_loss),
        "clean_validation_mse": float(
            mean_squared_error(model.forward(X_validation, training=False), X_validation)[0]
        ),
        "input_variance": float(np.mean(X_validation.var(axis=0))),
    }
    return result


def pretrain_all(
    X_source: Array,
    y_source: Array,
    seed: int = config.PRETRAIN_SEED,
    epochs: Optional[int] = None,
) -> Dict[str, PretrainResult]:
    """Both pretrained encoders, so the target experiment has two priors to try."""
    supervised_epochs = epochs if epochs is not None else config.PRETRAIN_EPOCHS
    return {
        "supervised": pretrain_supervised(
            X_source, y_source, seed=seed, epochs=supervised_epochs
        ),
        "self_supervised": pretrain_self_supervised(
            X_source, seed=seed + 1, epochs=supervised_epochs
        ),
    }


def reconstruction_baseline(X: Array) -> float:
    """MSE of predicting the training mean of each column: the honest floor."""
    X = np.asarray(X, dtype=np.float64)
    return float(np.mean((X - X.mean(axis=0, keepdims=True)) ** 2))


def describe_history(result: PretrainResult) -> Dict[str, float]:
    """Small summary used in the provenance record."""
    if not result.history:
        raise ValueError("empty pretraining history")
    losses = [row["validation_loss"] for row in result.history]
    return {
        "epochs_run": float(len(losses)),
        "first_validation_loss": float(losses[0]),
        "best_validation_loss": float(min(losses)),
        "last_validation_loss": float(losses[-1]),
        "relative_improvement": float(1.0 - min(losses) / losses[0]) if losses[0] else 0.0,
        "finite": float(1.0 if all(math.isfinite(value) for value in losses) else 0.0),
    }
