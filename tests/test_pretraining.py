"""Pretraining: two objectives, deterministic, and demonstrably learning something."""

from __future__ import annotations

import numpy as np
import pytest

from src import config, pretraining


def test_supervised_pretraining_learns_the_source_task(pretrained):
    result = pretrained["supervised"]
    assert result.history, "no pretraining history recorded"
    assert result.extra["source_holdout_roc_auc"] > 0.65, (
        "6 epochs should already beat chance on the source task; "
        f"got {result.extra['source_holdout_roc_auc']:.3f}"
    )
    assert result.history[-1]["train_loss"] <= result.history[0]["train_loss"]


def test_supervised_pretraining_is_deterministic(prepared):
    first = pretraining.pretrain_supervised(
        prepared.X_source, prepared.source_labels, seed=config.PRETRAIN_SEED, epochs=4
    )
    second = pretraining.pretrain_supervised(
        prepared.X_source, prepared.source_labels, seed=config.PRETRAIN_SEED, epochs=4
    )
    assert np.array_equal(first.model.get_params(), second.model.get_params())
    assert first.history == second.history


def test_self_supervised_pretraining_reconstructs_better_than_the_mean(prepared, pretrained):
    result = pretrained["self_supervised"]
    clean_mse = result.extra["clean_validation_mse"]
    variance = result.extra["input_variance"]
    assert clean_mse < 0.6 * variance, (
        "a denoising autoencoder that cannot beat a column-mean predictor has learned "
        f"nothing (mse {clean_mse:.4f} vs variance {variance:.4f})"
    )


def test_self_supervised_pretraining_cannot_see_the_labels():
    """The signature is the guarantee: no label argument, so no label leakage."""
    import inspect

    parameters = set(inspect.signature(pretraining.pretrain_self_supervised).parameters)
    assert not {"y", "y_source", "labels"} & parameters
    assert "objective" in inspect.getsource(pretraining.pretrain_self_supervised)


def test_self_supervised_encoder_has_the_target_architecture(pretrained):
    encoder = pretrained["self_supervised"].encoder_parameters()
    shapes = [(W.shape, b.shape) for W, b in encoder]
    assert shapes == [((14, 24), (24,)), ((24, 12), (12,))]
    assert pretrained["self_supervised"].encoder_layers == config.ENCODER_LAYERS


def test_stratified_holdout_keeps_both_classes():
    y = np.array([0] * 80 + [1] * 40)
    fit, holdout = pretraining.stratified_holdout(y, 0.25, seed=1)
    assert len(fit) + len(holdout) == y.size
    assert not set(fit) & set(holdout)
    assert y[holdout].sum() > 0 and (y[holdout] == 0).sum() > 0
    assert abs(y[holdout].mean() - y.mean()) < 0.1


def test_pretrain_all_returns_both_objectives(prepared):
    results = pretraining.pretrain_all(
        prepared.X_source, prepared.source_labels, seed=5, epochs=2
    )
    assert set(results) == {"supervised", "self_supervised"}
    for result in results.values():
        assert result.epochs_run >= 1
        assert np.isfinite(result.model.get_params()).all()


def test_reconstruction_baseline_is_the_column_mean():
    X = np.array([[0.0, 10.0], [2.0, 10.0]])
    # column 0 has variance 1, column 1 has variance 0 -> mean squared error 0.5
    assert pretraining.reconstruction_baseline(X) == pytest.approx(0.5)
