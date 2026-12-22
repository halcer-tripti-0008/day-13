"""Controlled training loop shared by every arm of the transfer experiment.

The loop is deliberately the same code for a from-scratch run, a feature
extraction run and a fine-tuning run.  The only difference between them is the
model's ``trainable`` mask and the starting parameters, which arrive already set
on the ``MLP``.  That is what makes the comparison fair: the batching, the loss,
the early-stopping rule, the checkpoint rule and the threshold rule cannot drift
between arms.

Validation data is used for monitoring and checkpoint selection only.  The test
split is never touched by the loop.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from . import config, metrics
from .nn import MLP, binary_cross_entropy_with_logits
from .optim import OPTIMIZER_NAMES, build_optimizer
from .rng import Rng

Array = np.ndarray


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class TrainingConfig:
    epochs: int = config.EPOCHS
    batch_size: int = config.BATCH_SIZE
    learning_rate: float = config.LEARNING_RATE
    optimizer: str = config.OPTIMIZER
    momentum: float = config.MOMENTUM
    beta1: float = config.ADAM_BETA1
    beta2: float = config.ADAM_BETA2
    epsilon: float = config.ADAM_EPSILON
    l2: float = config.L2_PENALTY
    dropout: float = config.DROPOUT
    patience: int = config.EARLY_STOPPING_PATIENCE
    min_delta: float = config.EARLY_STOPPING_MIN_DELTA
    shuffle: bool = config.SHUFFLE
    seed: int = config.SEED

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.optimizer not in OPTIMIZER_NAMES:
            raise ValueError(
                f"optimizer {self.optimizer!r} not in {OPTIMIZER_NAMES}"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.l2 < 0:
            raise ValueError("l2 must be non-negative")
        if self.patience < 0:
            raise ValueError("patience must be >= 0 (0 disables early stopping)")
        if self.min_delta < 0:
            raise ValueError("min_delta must be non-negative")

    @property
    def early_stopping(self) -> bool:
        return self.patience > 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "optimizer": self.optimizer,
            "momentum": self.momentum,
            "adam_beta1": self.beta1,
            "adam_beta2": self.beta2,
            "adam_epsilon": self.epsilon,
            "l2_penalty": self.l2,
            "dropout": self.dropout,
            "early_stopping_patience": self.patience,
            "early_stopping_min_delta": self.min_delta,
            "shuffle": self.shuffle,
            "shuffle_seed": self.seed,
            "dropout_seed": self.seed + 1,
        }

    def label(self) -> str:
        """Compact description used in charts and tables."""
        parts = [self.optimizer, f"lr={self.learning_rate:g}", f"batch={self.batch_size}"]
        if self.dropout:
            parts.append(f"dropout={self.dropout:g}")
        if self.l2:
            parts.append(f"l2={self.l2:g}")
        if not self.shuffle:
            parts.append("no-shuffle")
        if not self.early_stopping:
            parts.append("no-early-stop")
        return ", ".join(parts)


@dataclass
class TrainingResult:
    history: List[Dict[str, float]] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    stopped_epoch: int = 0
    best_parameters: Optional[Array] = None
    seconds: float = 0.0
    n_batches_per_epoch: int = 0
    n_trainable_parameters: int = 0
    optimizer: str = "adam"

    @property
    def epochs_run(self) -> int:
        return len(self.history)

    @property
    def early_stopped(self) -> bool:
        return self.stopped_epoch > 0


# ---------------------------------------------------------------------------
# Batch construction
# ---------------------------------------------------------------------------
def batch_indices(n_rows: int, batch_size: int, rng: Rng, shuffle: bool = True) -> Iterator[Array]:
    """Yield mini-batch row indices covering every row exactly once."""
    if n_rows <= 0:
        raise ValueError("cannot batch an empty dataset")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    order = np.array(rng.permutation(n_rows) if shuffle else list(range(n_rows)), dtype=np.int64)
    for start in range(0, n_rows, batch_size):
        yield order[start : start + batch_size]


# ---------------------------------------------------------------------------
# Loss helpers
# ---------------------------------------------------------------------------
def evaluate_loss(model: MLP, X: Array, y: Array) -> float:
    """Validation/inference loss: dropout is off by construction."""
    logits = model.forward(X, training=False)
    loss, _ = binary_cross_entropy_with_logits(logits, y)
    return loss


def baseline_loss(y: Array) -> float:
    """Cross-entropy of always predicting the training positive rate."""
    rate = float(np.mean(y))
    return float(-(rate * math.log(rate) + (1.0 - rate) * math.log(1.0 - rate)))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_mlp(
    model: MLP,
    X_train: Array,
    y_train: Array,
    X_validation: Array,
    y_validation: Array,
    training: TrainingConfig,
) -> TrainingResult:
    """Train ``model`` in place and return the curve plus the best checkpoint.

    The model is left loaded with the parameters from the epoch with the lowest
    validation loss.  That checkpoint — not the last epoch — is what gets
    evaluated on the test split.
    """
    if X_train.shape[0] != y_train.size:
        raise ValueError(f"X_train has {X_train.shape[0]} rows but y_train has {y_train.size}")
    if X_validation.shape[0] != y_validation.size:
        raise ValueError("validation matrix and labels disagree")
    if X_train.shape[1] != model.layer_sizes[0]:
        raise ValueError(
            f"X_train has {X_train.shape[1]} features, model expects {model.layer_sizes[0]}"
        )

    shuffle_rng = Rng(training.seed)
    dropout_rng = Rng(training.seed + 1)
    optimiser = build_optimizer(
        training.optimizer,
        model,
        learning_rate=training.learning_rate,
        l2=training.l2,
        momentum=training.momentum,
        beta1=training.beta1,
        beta2=training.beta2,
        epsilon=training.epsilon,
    )

    result = TrainingResult(
        best_parameters=model.get_params().copy(),
        optimizer=training.optimizer,
    )
    result.n_batches_per_epoch = int(np.ceil(X_train.shape[0] / training.batch_size))
    result.n_trainable_parameters = model.n_trainable_parameters
    best_parameters = model.get_params().copy()
    epochs_without_improvement = 0
    started = time.perf_counter()

    for epoch in range(1, training.epochs + 1):
        batch_losses: List[float] = []
        for index in batch_indices(
            X_train.shape[0], training.batch_size, shuffle_rng, shuffle=training.shuffle
        ):
            X_batch = X_train[index]
            y_batch = y_train[index]

            logits = model.forward(X_batch, training=True, rng=dropout_rng)
            loss, d_logits = binary_cross_entropy_with_logits(logits, y_batch)
            grads = model.backward(d_logits)
            optimiser.step(grads)
            batch_losses.append(loss)

        train_loss = evaluate_loss(model, X_train, y_train)
        validation_loss = evaluate_loss(model, X_validation, y_validation)

        train_pred = (model.predict_proba(X_train) >= 0.5).astype(int)
        validation_probabilities = model.predict_proba(X_validation)
        validation_pred = (validation_probabilities >= 0.5).astype(int)
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "train_loss_batch_mean": float(np.mean(batch_losses)),
            "train_accuracy": metrics.accuracy(y_train, train_pred),
            "validation_accuracy": metrics.accuracy(y_validation, validation_pred),
            "validation_f1": metrics.f1_score(y_validation, validation_pred),
            "validation_roc_auc": metrics.roc_auc(y_validation, validation_probabilities),
            "learning_rate": training.learning_rate,
        }
        result.history.append(row)

        if validation_loss < result.best_val_loss - training.min_delta:
            result.best_val_loss = validation_loss
            result.best_epoch = epoch
            best_parameters = model.get_params().copy()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if training.early_stopping and epochs_without_improvement >= training.patience:
                result.stopped_epoch = epoch
                break

    if result.best_epoch == 0:  # never improved on the initial checkpoint
        result.best_epoch = 1
        result.best_val_loss = result.history[0]["validation_loss"]

    model.set_params(best_parameters)
    result.best_parameters = best_parameters
    result.seconds = time.perf_counter() - started
    return result


# ---------------------------------------------------------------------------
# Curve diagnosis
# ---------------------------------------------------------------------------
def summarise_curve(result: TrainingResult, baseline: Optional[float] = None) -> Dict[str, float]:
    """Turn a curve into the numbers used to classify under-/overfitting.

    ``baseline`` is the constant-predictor cross-entropy: the only fair
    reference for "is this loss high?", because a noisy 31%-positive task has an
    irreducible loss floor.
    """
    if not result.history:
        raise ValueError("empty training history")
    last = result.history[-1]
    best = result.history[result.best_epoch - 1]
    best_train_loss = min(row["train_loss"] for row in result.history)
    train_losses = [row["train_loss"] for row in result.history]
    volatility = max(
        (abs(later - earlier) for earlier, later in zip(train_losses, train_losses[1:])),
        default=0.0,
    )
    gap = float(last["validation_loss"] - last["train_loss"])
    summary = {
        "best_epoch": float(result.best_epoch),
        "epochs_run": float(len(result.history)),
        "best_validation_loss": float(result.best_val_loss),
        "best_train_loss": float(best_train_loss),
        "final_train_loss": float(last["train_loss"]),
        "final_validation_loss": float(last["validation_loss"]),
        "train_loss_volatility": float(volatility),
        "final_gap_validation_minus_train": gap,
        "final_train_accuracy": float(last["train_accuracy"]),
        "final_validation_accuracy": float(last["validation_accuracy"]),
        "accuracy_gap": float(last["train_accuracy"] - last["validation_accuracy"]),
        "validation_auc_at_best_epoch": float(best["validation_roc_auc"]),
        "early_stopped": float(1.0 if result.early_stopped else 0.0),
        "seconds": float(result.seconds),
        "n_batches_per_epoch": float(result.n_batches_per_epoch),
    }
    if baseline is not None:
        summary["baseline_loss"] = float(baseline)
        summary["relative_loss_reduction"] = float(
            1.0 - summary["final_train_loss"] / baseline
        )
    return summary


def diagnose_curve(summary: Dict[str, float]) -> Tuple[str, str]:
    """Name the failure mode from evidence, in a fixed priority order."""
    train_loss = summary["final_train_loss"]
    validation_loss = summary["final_validation_loss"]
    best_train_loss = summary.get("best_train_loss", train_loss)
    accuracy_gap = summary["accuracy_gap"]
    gap = summary["final_gap_validation_minus_train"]
    baseline = summary.get("baseline_loss")

    if not math.isfinite(train_loss) or not math.isfinite(validation_loss):
        return (
            "diverging",
            "the loss became non-finite, so the step size is outside the stable "
            "range for this network — lower the learning rate",
        )
    if train_loss > 1.10 * best_train_loss + 1e-12:
        return (
            "diverging",
            f"final training loss {train_loss:.3f} is {train_loss / best_train_loss:.1f}x "
            f"its best value {best_train_loss:.3f}: optimisation is oscillating rather "
            "than settling, the usual symptom of too large a learning rate",
        )
    if baseline is not None and train_loss > 0.98 * baseline:
        return (
            "underfitting",
            f"training loss {train_loss:.3f} is no better than the constant-predictor "
            f"loss {baseline:.3f}; the network has not extracted the available signal",
        )
    if gap > 0.08 and accuracy_gap > 0.03:
        return (
            "overfitting",
            f"validation loss is {gap:+.3f} above training loss while training accuracy "
            f"leads by {accuracy_gap:+.3f}; the model is memorising the training rows",
        )
    return (
        "healthy_generalisation",
        f"training and validation loss stay within {abs(gap):.3f} of each other "
        f"(train {train_loss:.3f}, validation {validation_loss:.3f})"
        + (
            f" and both beat the constant-predictor loss {baseline:.3f}"
            if baseline is not None
            else ""
        ),
    )


def learning_curve_series(result: TrainingResult) -> List[Dict[str, object]]:
    """Loss series ready for :func:`src.svgplot.line_chart`."""
    epochs = [int(row["epoch"]) for row in result.history]
    return [
        {
            "name": "train_loss",
            "points": [(epoch, row["train_loss"]) for epoch, row in zip(epochs, result.history)],
            "color": "#1f4e79",
        },
        {
            "name": "validation_loss",
            "points": [
                (epoch, row["validation_loss"]) for epoch, row in zip(epochs, result.history)
            ],
            "color": "#c00000",
        },
    ]
