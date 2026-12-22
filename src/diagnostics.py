"""Diagnostics that describe the *shift*, not the model.

A transfer result means nothing without a measurement of how far apart the two
domains are.  Two numbers do that here:

* **per-feature standardised mean difference** (``src.data.domain_shift_table``),
  the covariate shift;
* a **domain classifier** — can a small network tell source rows from target
  rows?  AUC 0.5 means the domains are indistinguishable, AUC 1.0 means a
  trivially separable shift.  If a domain classifier is near-perfect, a frozen
  encoder's features are being applied far outside the distribution they were
  fitted on, and that belongs in the report as a caveat, not a footnote.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from . import config, data, metrics, training
from .nn import MLP
from .rng import Rng

Array = np.ndarray


def label_shift(prepared) -> Dict[str, float]:
    """Base-rate difference between the source label and the target label."""
    source_rate = float(np.mean(prepared.source_labels))
    target_rate = float(np.mean(prepared.target_labels))
    return {
        "source_positive_rate": source_rate,
        "target_positive_rate": target_rate,
        "absolute_difference": abs(target_rate - source_rate),
        "source_label": config.SOURCE_TARGET_COLUMN,
        "target_label": config.TARGET_COLUMN,
    }


def domain_classifier(
    prepared,
    seed: int = config.PRETRAIN_SEED,
    epochs: int = 40,
    test_fraction: float = 0.4,
) -> Dict[str, object]:
    """Train source-vs-target discrimination on the shared feature space.

    Rows are pooled (source 0, target 1), shuffled and split; the classifier is
    the same 24-12-1 network the rest of the exercise uses, so a high AUC cannot
    be blamed on extra capacity.
    """
    source = np.asarray(prepared.X_source, dtype=np.float64)
    target = np.asarray(prepared.X_target_train, dtype=np.float64)
    X = np.vstack([source, target])
    y = np.concatenate(
        [np.zeros(source.shape[0], dtype=np.int64), np.ones(target.shape[0], dtype=np.int64)]
    )

    order = Rng(seed).permutation(X.shape[0])
    n_test = max(1, int(round(X.shape[0] * test_fraction)))
    test_indices = np.array(order[:n_test], dtype=np.int64)
    train_indices = np.array(order[n_test:], dtype=np.int64)

    model = MLP(
        [X.shape[1]] + list(config.ENCODER_HIDDEN) + [1],
        hidden_activation=config.HIDDEN_ACTIVATION,
        output_activation="sigmoid",
        seed=seed,
        initialisation=config.INITIALISATION,
    )
    result = training.train_mlp(
        model,
        X[train_indices],
        y[train_indices],
        X[test_indices],
        y[test_indices],
        training.TrainingConfig(
            epochs=epochs,
            batch_size=128,
            learning_rate=config.LEARNING_RATE,
            optimizer=config.OPTIMIZER,
            l2=config.L2_PENALTY,
            dropout=0.0,
            patience=0,
            shuffle=True,
            seed=seed,
        ),
    )
    probabilities = model.predict_proba(X[test_indices])
    auc = float(metrics.roc_auc(y[test_indices], probabilities))
    accuracy = float(np.mean((probabilities >= 0.5).astype(np.int64) == y[test_indices]))
    return {
        "auc": auc,
        "accuracy": accuracy,
        "n_train": int(train_indices.size),
        "n_test": int(test_indices.size),
        "epochs_run": int(result.epochs_run),
        "best_validation_loss": float(result.best_val_loss),
        "interpretation": (
            "domains are trivially separable: the frozen encoder is applied well "
            "outside its pretraining distribution"
            if auc >= 0.9
            else "domains are distinguishable but overlapping: a covariate shift the "
            "encoder may survive"
            if auc >= 0.7
            else "domains are close to indistinguishable on these features"
        ),
    }


def shift_summary(prepared) -> Dict[str, object]:
    """Everything the report needs to describe the domain gap."""
    table: List[Dict[str, float]] = prepared.shift
    smd = [float(row["smd"]) for row in table]
    largest = max(table, key=lambda row: abs(float(row["smd"]))) if table else None
    return {
        "features": table,
        "max_abs_smd": abs(float(largest["smd"])) if largest else 0.0,
        "max_abs_smd_feature": largest["feature"] if largest else "",
        "mean_abs_smd": float(np.mean([abs(value) for value in smd])) if smd else 0.0,
        "n_features_over_0_5": int(sum(1 for value in smd if abs(value) >= 0.5)),
        "n_features_over_0_2": int(sum(1 for value in smd if abs(value) >= 0.2)),
        "severity": data.domain_shift_severity(smd),
        "labels": label_shift(prepared),
    }
