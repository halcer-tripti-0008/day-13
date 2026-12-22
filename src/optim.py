"""Optimisers: plain SGD, SGD with momentum, and Adam.

Each optimiser owns the update rule only.  The training loop still computes the
loss and backpropagates it, which keeps the experiment honest: changing
``optimizer`` changes how a gradient becomes a step, not what the gradient is.

L2 is folded into the weight gradient (``g + lambda*w``) for weights only, not
for biases — decaying a bias toward zero is not a useful prior.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .nn import MLP

Array = np.ndarray
Gradients = List[Tuple[Array, Array]]

#: Names accepted by :func:`build_optimizer`.
OPTIMIZER_NAMES = ("sgd", "momentum", "adam")


class Optimizer:
    """Common interface: ``step(grads)`` mutates the model in place."""

    name = "base"

    def __init__(self, model: MLP, learning_rate: float, l2: float = 0.0) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if l2 < 0:
            raise ValueError("l2 must be non-negative")
        self.model = model
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        self.t = 0

    def _regularised(self, layer, d_w: Array) -> Array:
        return d_w + self.l2 * layer.W if self.l2 else d_w

    def _updatable(self) -> List[int]:
        """Layer indices the model allows to change.

        A frozen layer is skipped *before* any state is touched, so its
        parameters stay bit-for-bit identical and its optimiser moments stay
        zero.  ``tests/test_transfer.py`` asserts the bit-for-bit part.
        """
        return [index for index, flag in enumerate(self.model.trainable) if flag]

    def step(self, grads: Gradients) -> None:
        raise NotImplementedError

    def to_dict(self) -> Dict[str, object]:
        return {"optimizer": self.name, "learning_rate": self.learning_rate, "l2": self.l2}


class SGD(Optimizer):
    """``w <- w - lr * (g + l2*w)``."""

    name = "sgd"

    def step(self, grads: Gradients) -> None:
        self.t += 1
        for index in self._updatable():
            layer = self.model.layers[index]
            d_w, d_b = grads[index]
            layer.W -= self.learning_rate * self._regularised(layer, d_w)
            layer.b -= self.learning_rate * d_b


class Momentum(Optimizer):
    """Classic heavy-ball momentum: ``v <- mu*v + g; w <- w - lr*v``."""

    name = "momentum"

    def __init__(
        self,
        model: MLP,
        learning_rate: float,
        l2: float = 0.0,
        momentum: float = 0.9,
    ) -> None:
        super().__init__(model, learning_rate, l2)
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        self.momentum = float(momentum)
        self.v_w = [np.zeros_like(layer.W) for layer in model.layers]
        self.v_b = [np.zeros_like(layer.b) for layer in model.layers]

    def step(self, grads: Gradients) -> None:
        self.t += 1
        for index in self._updatable():
            layer = self.model.layers[index]
            d_w, d_b = grads[index]
            self.v_w[index] = self.momentum * self.v_w[index] + self._regularised(layer, d_w)
            self.v_b[index] = self.momentum * self.v_b[index] + d_b
            layer.W -= self.learning_rate * self.v_w[index]
            layer.b -= self.learning_rate * self.v_b[index]

    def to_dict(self) -> Dict[str, object]:
        return super().to_dict() | {"momentum": self.momentum}


class Adam(Optimizer):
    """Bias-corrected Adam: ``w <- w - lr * m_hat / (sqrt(v_hat) + eps)``."""

    name = "adam"

    def __init__(
        self,
        model: MLP,
        learning_rate: float,
        l2: float = 0.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__(model, learning_rate, l2)
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("Adam beta values must be in [0, 1)")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.m_w = [np.zeros_like(layer.W) for layer in model.layers]
        self.m_b = [np.zeros_like(layer.b) for layer in model.layers]
        self.v_w = [np.zeros_like(layer.W) for layer in model.layers]
        self.v_b = [np.zeros_like(layer.b) for layer in model.layers]

    def step(self, grads: Gradients) -> None:
        self.t += 1
        bias1 = 1.0 - self.beta1**self.t
        bias2 = 1.0 - self.beta2**self.t
        for index in self._updatable():
            layer = self.model.layers[index]
            d_w, d_b = grads[index]
            d_w = self._regularised(layer, d_w)
            self.m_w[index] = self.beta1 * self.m_w[index] + (1.0 - self.beta1) * d_w
            self.v_w[index] = self.beta2 * self.v_w[index] + (1.0 - self.beta2) * d_w**2
            self.m_b[index] = self.beta1 * self.m_b[index] + (1.0 - self.beta1) * d_b
            self.v_b[index] = self.beta2 * self.v_b[index] + (1.0 - self.beta2) * d_b**2

            m_w_hat = self.m_w[index] / bias1
            v_w_hat = self.v_w[index] / bias2
            m_b_hat = self.m_b[index] / bias1
            v_b_hat = self.v_b[index] / bias2

            layer.W -= self.learning_rate * m_w_hat / (np.sqrt(v_w_hat) + self.epsilon)
            layer.b -= self.learning_rate * m_b_hat / (np.sqrt(v_b_hat) + self.epsilon)

    def to_dict(self) -> Dict[str, object]:
        return super().to_dict() | {
            "adam_beta1": self.beta1,
            "adam_beta2": self.beta2,
            "adam_epsilon": self.epsilon,
        }


def build_optimizer(
    name: str,
    model: MLP,
    learning_rate: float,
    l2: float = 0.0,
    momentum: float = 0.9,
    beta1: float = 0.9,
    beta2: float = 0.999,
    epsilon: float = 1e-8,
) -> Optimizer:
    """Factory used by the training loop and by the tests."""
    normalised = name.strip().lower()
    if normalised == "sgd":
        return SGD(model, learning_rate=learning_rate, l2=l2)
    if normalised == "momentum":
        return Momentum(model, learning_rate=learning_rate, l2=l2, momentum=momentum)
    if normalised == "adam":
        return Adam(
            model,
            learning_rate=learning_rate,
            l2=l2,
            beta1=beta1,
            beta2=beta2,
            epsilon=epsilon,
        )
    raise ValueError(f"unknown optimizer {name!r}; expected one of {OPTIMIZER_NAMES}")
