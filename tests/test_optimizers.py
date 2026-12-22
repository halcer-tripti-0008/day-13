"""Optimisers, and the bit-for-bit guarantee that "frozen" has to mean."""

from __future__ import annotations

import numpy as np
import pytest

from src.nn import MLP, binary_cross_entropy_with_logits
from src.optim import build_optimizer


def _gradients(model: MLP, X: np.ndarray, y: np.ndarray):
    logits = model.forward(X, training=False)
    _, d_logits = binary_cross_entropy_with_logits(logits, y)
    return model.backward(d_logits)


@pytest.mark.parametrize("name", ["sgd", "momentum", "adam"])
def test_frozen_layers_do_not_move(name):
    X = np.random.default_rng(0).normal(size=(16, 14))
    y = (np.random.default_rng(1).random(16) < 0.5).astype(np.float64)
    model = MLP([14, 24, 12, 1], seed=0).freeze_layers(2)
    before = [(layer.W.copy(), layer.b.copy()) for layer in model.layers[:2]]
    head_before = model.layers[2].W.copy()

    optimiser = build_optimizer(name, model, learning_rate=0.01, l2=1e-3)
    for _ in range(25):
        optimiser.step(_gradients(model, X, y))

    for (before_w, before_b), layer in zip(before, model.layers[:2]):
        assert np.array_equal(before_w, layer.W), f"{name} moved a frozen weight"
        assert np.array_equal(before_b, layer.b), f"{name} moved a frozen bias"
    assert not np.array_equal(head_before, model.layers[2].W)


def test_adam_first_step_has_the_expected_magnitude():
    X = np.random.default_rng(0).normal(size=(8, 3))
    y = (np.random.default_rng(1).random(8) < 0.5).astype(np.float64)
    model = MLP([3, 1], seed=0)
    start = model.layers[0].W.copy()
    optimiser = build_optimizer("adam", model, learning_rate=0.01)
    optimiser.step(_gradients(model, X, y))
    step = np.abs(model.layers[0].W - start)
    # Bias-corrected Adam's first step is lr * sign(gradient), i.e. lr per weight.
    assert np.allclose(step, 0.01, atol=1e-6)


def test_sgd_applies_weight_decay_to_weights_only():
    X = np.zeros((4, 2))
    y = np.zeros(4)
    model = MLP([2, 1], seed=0)
    model.layers[0].W = np.full((2, 1), 1.0)
    model.layers[0].b = np.full((1,), 1.0)
    optimiser = build_optimizer("sgd", model, learning_rate=0.1, l2=0.5)
    optimiser.step(_gradients(model, X, y))
    # Zero inputs mean the data gradient on W is zero, so only the decay term acts.
    assert np.allclose(model.layers[0].W, 1.0 - 0.1 * 0.5 * 1.0)
    # The bias has no decay term; it moves only by the real gradient.
    expected_bias = 1.0 - 0.1 * (1.0 / (1.0 + np.exp(-1.0)))
    assert np.allclose(model.layers[0].b, expected_bias)


def test_unknown_optimizer_is_refused():
    model = MLP([2, 1], seed=0)
    with pytest.raises(ValueError):
        build_optimizer("rmsprop", model, learning_rate=0.1)
