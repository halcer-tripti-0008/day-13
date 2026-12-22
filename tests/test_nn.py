"""Network, gradients and the freeze mask that the transfer arms depend on."""

from __future__ import annotations

import numpy as np
import pytest

from src import config
from src.nn import (
    MLP,
    analytic_gradient,
    binary_cross_entropy_with_logits,
    numerical_gradient,
)


def test_analytic_gradient_matches_numerical():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(12, 3))
    y = (rng.random(12) < 0.5).astype(np.float64)
    model = MLP([3, 5, 1], seed=1)

    def loss_fn(candidate: MLP, features: np.ndarray, targets: np.ndarray) -> float:
        logits = candidate.forward(features, training=False)
        loss, _ = binary_cross_entropy_with_logits(logits, targets)
        return loss

    numeric = numerical_gradient(loss_fn, model, X, y)
    analytic = analytic_gradient(binary_cross_entropy_with_logits, model, X, y)
    assert numeric.shape == analytic.shape
    assert np.max(np.abs(numeric - analytic)) < 1e-5


def test_inference_forward_is_deterministic():
    model = MLP([4, 6, 1], seed=5)
    X = np.random.default_rng(0).normal(size=(7, 4))
    assert np.array_equal(model.forward(X), model.forward(X))
    assert np.array_equal(model.predict_proba(X), model.predict_proba(X))


def test_freeze_layers_keeps_the_output_layer_trainable():
    model = MLP([14, 24, 12, 1], seed=0)
    model.freeze_layers(2)
    assert model.trainable == [False, False, True]
    assert model.n_frozen_layers == 2
    assert model.n_trainable_parameters == 12 + 1
    assert model.n_parameters == 14 * 24 + 24 + 24 * 12 + 12 + 12 + 1


def test_freezing_every_layer_is_refused():
    model = MLP([14, 24, 12, 1], seed=0)
    with pytest.raises(ValueError):
        model.freeze_layers(3)
    with pytest.raises(ValueError):
        model.freeze_layers(-1)


def test_unfreeze_all_restores_training():
    model = MLP([14, 24, 12, 1], seed=0).freeze_layers(2)
    model.unfreeze_all()
    assert model.trainable == [True, True, True]
    assert model.n_trainable_parameters == model.n_parameters


def test_encoder_parameters_round_trip():
    donor = MLP([14, 24, 12, 1], seed=7)
    recipient = MLP([14, 24, 12, 1], seed=99)
    assert not np.array_equal(donor.get_params(), recipient.get_params())
    recipient.load_encoder(donor.encoder_parameters(config.ENCODER_LAYERS))
    for (donor_w, donor_b), (got_w, got_b) in zip(
        donor.encoder_parameters(2), recipient.encoder_parameters(2)
    ):
        assert np.array_equal(donor_w, got_w)
        assert np.array_equal(donor_b, got_b)


def test_loading_a_mismatched_encoder_is_refused():
    donor = MLP([14, 32, 16, 1], seed=0)
    recipient = MLP([14, 24, 12, 1], seed=0)
    with pytest.raises(ValueError):
        recipient.load_encoder(donor.encoder_parameters(2))


def test_copy_preserves_the_freeze_mask():
    model = MLP([14, 24, 12, 1], seed=0).freeze_layers(2)
    clone = model.copy()
    assert clone.trainable == model.trainable
    assert np.array_equal(clone.get_params(), model.get_params())
    clone.layers[0].W[0, 0] += 1.0
    assert not np.array_equal(clone.get_params(), model.get_params())
