"""A small NumPy neural network with per-layer freezing.

This is the Day 11/12 ANN core with the one thing Day 13 needs: a **trainable
mask** per layer, so a pretrained encoder can be frozen while a fresh output
layer is trained on top of it.  Everything else (dense layers, activations,
losses, backpropagation, dropout) is unchanged, so a transfer experiment and a
from-scratch experiment run the identical network family.

Design rules that the tests rely on:

* ``MLP.forward(X)`` defaults to inference mode: no dropout, deterministic.
* ``MLP.forward(X, training=True, rng=...)`` applies inverted dropout to every
  hidden layer.  Surviving activations are divided by ``1 - p``, so inference
  needs no scaling.
* The output layer is always linear during training: the loss owns the sigmoid.
* ``freeze_layers(k)`` marks the first ``k`` layers non-trainable.  The optimiser
  skips them, so their parameters stay bit-for-bit identical — which is exactly
  what "frozen" has to mean for a feature-extraction experiment to be honest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .rng import Rng

Array = np.ndarray


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------
def relu(z: Array) -> Array:
    return np.maximum(z, 0.0)


def relu_backward(d_a: Array, z: Array) -> Array:
    return d_a * (z > 0.0).astype(d_a.dtype)


def sigmoid(z: Array) -> Array:
    out = np.empty_like(z, dtype=np.float64)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def sigmoid_backward(d_a: Array, a: Array) -> Array:
    return d_a * a * (1.0 - a)


def softmax(z: Array) -> Array:
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def softmax_backward(d_a: Array, a: Array) -> Array:
    return a * (d_a - np.sum(d_a * a, axis=1, keepdims=True))


def tanh(z: Array) -> Array:
    return np.tanh(z)


def tanh_backward(d_a: Array, a: Array) -> Array:
    return d_a * (1.0 - a**2)


def linear(z: Array) -> Array:
    return z


def linear_backward(d_a: Array, z: Array) -> Array:
    return d_a


ACTIVATIONS = {
    "relu": (relu, relu_backward),
    "sigmoid": (sigmoid, sigmoid_backward),
    "softmax": (softmax, softmax_backward),
    "tanh": (tanh, tanh_backward),
    "linear": (linear, linear_backward),
}

#: Activations whose backward pass is expressed in terms of their output.
OUTPUT_BASED_ACTIVATIONS = {"sigmoid", "softmax", "tanh"}


# ---------------------------------------------------------------------------
# Losses: logits in, (scalar loss, dLoss/dLogits) out
# ---------------------------------------------------------------------------
def binary_cross_entropy_with_logits(logits: Array, targets: Array) -> Tuple[float, Array]:
    """Numerically stable BCE: ``max(z,0) - z*y + log1p(exp(-|z|))``."""
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1)
    if logits.shape != targets.shape:
        raise ValueError(f"logits {logits.shape} != targets {targets.shape}")
    if not np.all(np.isin(targets, (0.0, 1.0))):
        raise ValueError("binary targets must be 0/1")

    n = logits.size
    per_row = np.maximum(logits, 0.0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))
    loss = float(np.sum(per_row) / n)
    d_logits = (sigmoid(logits) - targets) / n
    return loss, d_logits.reshape(-1, 1)


def mean_squared_error(predictions: Array, targets: Array) -> Tuple[float, Array]:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    diff = predictions - targets
    return float(np.mean(diff**2)), (2.0 * diff / diff.size)


def softmax_cross_entropy_with_logits(logits: Array, class_index: Array) -> Tuple[float, Array]:
    logits = np.asarray(logits, dtype=np.float64)
    class_index = np.asarray(class_index, dtype=np.int64).reshape(-1)
    n = logits.shape[0]
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_normaliser = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_normaliser
    loss = float(-np.mean(log_probs[np.arange(n), class_index]))
    d_logits = np.exp(log_probs)
    d_logits[np.arange(n), class_index] -= 1.0
    return loss, d_logits / n


LOSS_SELECTION = {
    "binary_classification": {
        "output_activation": "sigmoid",
        "loss": "binary_cross_entropy_with_logits",
        "targets": "one 0/1 column",
        "predict": "probability of the positive class",
    },
    "multi_class_classification": {
        "output_activation": "softmax",
        "loss": "softmax_cross_entropy_with_logits",
        "targets": "one integer class index per row",
        "predict": "probability vector over classes",
    },
    "regression": {
        "output_activation": "linear",
        "loss": "mean_squared_error",
        "targets": "one real-valued column",
        "predict": "the real value",
    },
}


# ---------------------------------------------------------------------------
# Dense layer
# ---------------------------------------------------------------------------
@dataclass
class Dense:
    n_in: int
    n_out: int
    activation: str = "relu"
    W: Array = field(default=None, repr=False)  # type: ignore[assignment]
    b: Array = field(default=None, repr=False)  # type: ignore[assignment]
    z: Optional[Array] = field(default=None, repr=False)
    a_prev: Optional[Array] = field(default=None, repr=False)
    a: Optional[Array] = field(default=None, repr=False)
    a_pre_dropout: Optional[Array] = field(default=None, repr=False)
    dropout_mask: Optional[Array] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.W is None or self.b is None:
            raise ValueError("Dense weights and biases must be supplied")
        if self.W.shape != (self.n_in, self.n_out):
            raise ValueError(f"W shape {self.W.shape} != {(self.n_in, self.n_out)}")
        if self.b.shape != (self.n_out,):
            raise ValueError(f"b shape {self.b.shape} != {(self.n_out,)}")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {self.activation!r}")

    def forward(self, X: Array) -> Array:
        if X.ndim != 2 or X.shape[1] != self.n_in:
            raise ValueError(f"expected X of shape (batch, {self.n_in}), got {X.shape}")
        self.a_prev = X
        self.z = X @ self.W + self.b
        self.a = ACTIVATIONS[self.activation][0](self.z)
        return self.a

    def apply_dropout(self, probability: float, rng: Rng) -> Array:
        """Inverted dropout: keep with prob ``1-p`` and scale by ``1/(1-p)``."""
        if not 0.0 <= probability < 1.0:
            raise ValueError("dropout probability must be in [0, 1)")
        if probability == 0.0:
            self.a_pre_dropout = None
            self.dropout_mask = None
            return self.a
        self.a_pre_dropout = self.a
        kept = np.array(
            [1.0 if rng.random() >= probability else 0.0 for _ in range(self.a.size)],
            dtype=np.float64,
        ).reshape(self.a.shape)
        self.dropout_mask = kept / (1.0 - probability)
        self.a = self.a * self.dropout_mask
        return self.a

    def backward(self, d_a: Array, from_logits: bool = False) -> Tuple[Array, Array, Array]:
        if self.z is None:
            raise RuntimeError("forward must be called before backward")
        if self.dropout_mask is not None:
            d_a = d_a * self.dropout_mask
        if from_logits:
            d_z = d_a
        else:
            backward_fn = ACTIVATIONS[self.activation][1]
            activation_output = (
                self.a_pre_dropout if self.a_pre_dropout is not None else self.a
            )
            d_z = backward_fn(
                d_a, activation_output if self.activation in OUTPUT_BASED_ACTIVATIONS else self.z
            )
        d_w = self.a_prev.T @ d_z  # type: ignore[union-attr]
        d_b = d_z.sum(axis=0)
        d_x = d_z @ self.W.T
        return d_x, d_w, d_b


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class MLP:
    def __init__(
        self,
        layer_sizes: Sequence[int],
        hidden_activation: str = "relu",
        output_activation: str = "sigmoid",
        seed: int = 0,
        initialisation: str = "he_normal",
        dropout: float = 0.0,
    ) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("need at least an input and an output layer")
        if any(size <= 0 for size in layer_sizes):
            raise ValueError("layer sizes must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.layer_sizes = list(layer_sizes)
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.initialisation = initialisation
        self.dropout = float(dropout)
        self.seed = int(seed)

        rng = Rng(seed)
        self.layers: List[Dense] = []
        for index, (n_in, n_out) in enumerate(zip(self.layer_sizes[:-1], self.layer_sizes[1:])):
            is_output = index == len(self.layer_sizes) - 2
            activation = "linear" if is_output else hidden_activation
            W, b = self._initialise(rng, n_in, n_out, is_output)
            self.layers.append(Dense(n_in, n_out, activation, W=W, b=b))
        #: One flag per layer; ``False`` means "frozen: never updated".
        self.trainable: List[bool] = [True] * len(self.layers)

    def _initialise(
        self, rng: Rng, n_in: int, n_out: int, is_output: bool
    ) -> Tuple[Array, Array]:
        if self.initialisation == "he_normal":
            scale = np.sqrt(2.0 / n_in) if not is_output else np.sqrt(1.0 / n_in)
            W = np.array(
                [[rng.normal(0.0, scale) for _ in range(n_out)] for _ in range(n_in)],
                dtype=np.float64,
            )
        elif self.initialisation == "xavier":
            limit = np.sqrt(6.0 / (n_in + n_out))
            W = np.array(
                [[rng.uniform(-limit, limit) for _ in range(n_out)] for _ in range(n_in)],
                dtype=np.float64,
            )
        else:
            raise ValueError(f"unknown initialisation {self.initialisation!r}")
        b = np.zeros(n_out, dtype=np.float64)
        return W, b

    # -- introspection ------------------------------------------------------
    @property
    def n_parameters(self) -> int:
        return int(sum(layer.W.size + layer.b.size for layer in self.layers))

    @property
    def n_trainable_parameters(self) -> int:
        return int(
            sum(
                layer.W.size + layer.b.size
                for layer, flag in zip(self.layers, self.trainable)
                if flag
            )
        )

    @property
    def n_frozen_layers(self) -> int:
        return int(sum(1 for flag in self.trainable if not flag))

    # -- freezing (transfer learning) ---------------------------------------
    def freeze_layers(self, n_layers: int) -> "MLP":
        """Freeze the first ``n_layers`` layers, keep the rest trainable.

        The output layer can never be frozen: an arm with nothing to train is a
        bug, not an experiment, so that case raises instead of silently
        producing an untrained model.
        """
        if n_layers < 0:
            raise ValueError("n_layers must be non-negative")
        if n_layers > len(self.layers) - 1:
            raise ValueError(
                f"cannot freeze {n_layers} of {len(self.layers)} layers: the output "
                "layer must stay trainable"
            )
        self.trainable = [index >= n_layers for index in range(len(self.layers))]
        return self

    def unfreeze_all(self) -> "MLP":
        self.trainable = [True] * len(self.layers)
        return self

    def encoder_parameters(self, n_layers: int) -> List[Tuple[Array, Array]]:
        """Return ``(W, b)`` copies of the first ``n_layers`` layers."""
        if not 0 <= n_layers <= len(self.layers):
            raise ValueError(f"n_layers must be in [0, {len(self.layers)}]")
        return [
            (layer.W.copy(), layer.b.copy()) for layer in self.layers[:n_layers]
        ]

    def load_encoder(self, parameters: Sequence[Tuple[Array, Array]]) -> "MLP":
        """Overwrite the first layers with a pretrained encoder's parameters."""
        if len(parameters) > len(self.layers):
            raise ValueError("encoder has more layers than the model")
        for layer, (W, b) in zip(self.layers, parameters):
            W = np.asarray(W, dtype=np.float64)
            b = np.asarray(b, dtype=np.float64)
            if W.shape != layer.W.shape or b.shape != layer.b.shape:
                raise ValueError(
                    f"encoder layer shape {(W.shape, b.shape)} does not match "
                    f"model layer {(layer.W.shape, layer.b.shape)}"
                )
            layer.W = W.copy()
            layer.b = b.copy()
        return self

    def shape_trace(self, batch_size: int) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        width = self.layer_sizes[0]
        for index, layer in enumerate(self.layers, start=1):
            is_output = layer is self.layers[-1]
            rows.append(
                {
                    "layer": index,
                    "name": f"dense_{index}",
                    "activation": self.output_activation if is_output else layer.activation,
                    "input_shape": (batch_size, layer.n_in),
                    "weight_shape": layer.W.shape,
                    "bias_shape": layer.b.shape,
                    "output_shape": (batch_size, layer.n_out),
                    "parameters": int(layer.W.size + layer.b.size),
                }
            )
            width = layer.n_out
        if width != self.layer_sizes[-1]:
            raise AssertionError("shape trace does not terminate at the output width")
        return rows

    # -- forward / backward -------------------------------------------------
    def forward(self, X: Array, training: bool = False, rng: Optional[Rng] = None) -> Array:
        out = np.asarray(X, dtype=np.float64)
        for index, layer in enumerate(self.layers):
            out = layer.forward(out)
            is_output = index == len(self.layers) - 1
            if training and not is_output and self.dropout > 0.0:
                if rng is None:
                    raise ValueError("training forward with dropout needs an Rng")
                out = layer.apply_dropout(self.dropout, rng)
            elif not is_output:
                layer.dropout_mask = None
                layer.a_pre_dropout = None
        return out

    def backward(self, d_logits: Array) -> List[Tuple[Array, Array]]:
        grads: List[Tuple[Array, Array]] = []
        d_a = d_logits
        n_layers = len(self.layers)
        for position in range(n_layers - 1, -1, -1):
            layer = self.layers[position]
            d_a, d_w, d_b = layer.backward(d_a, from_logits=position == n_layers - 1)
            grads.append((d_w, d_b))
        grads.reverse()
        return grads

    def predict_logits(self, X: Array) -> Array:
        return self.forward(X, training=False)

    def predict_proba(self, X: Array) -> Array:
        logits = self.forward(X, training=False)
        if self.output_activation == "sigmoid":
            return sigmoid(logits).reshape(-1)
        if self.output_activation == "softmax":
            return softmax(logits)
        return logits.reshape(-1)

    def predict(self, X: Array, threshold: float = 0.5) -> Array:
        if self.output_activation == "sigmoid":
            return (self.predict_proba(X) >= threshold).astype(np.int64)
        return np.argmax(self.predict_proba(X), axis=1)

    def input_gradient_wrt_logits(self, X: Array) -> Array:
        activations: List[Tuple[Dense, Array]] = []
        out = np.asarray(X, dtype=np.float64)
        for layer in self.layers:
            out = layer.forward(out)
            activations.append((layer, out))
        grad = np.ones_like(out)
        for position in range(len(activations) - 1, -1, -1):
            layer, a = activations[position]
            if position != len(activations) - 1:
                grad = ACTIVATIONS[layer.activation][1](grad, a)
            grad = grad @ layer.W.T
        return grad

    # -- flat parameters ----------------------------------------------------
    def get_params(self) -> Array:
        return np.concatenate(
            [np.concatenate([layer.W.ravel(), layer.b.ravel()]) for layer in self.layers]
        )

    def set_params(self, flat: Array) -> None:
        flat = np.asarray(flat, dtype=np.float64)
        if flat.size != self.n_parameters:
            raise ValueError(f"expected {self.n_parameters} parameters, got {flat.size}")
        offset = 0
        for layer in self.layers:
            n_w = layer.W.size
            layer.W = flat[offset : offset + n_w].reshape(layer.W.shape).copy()
            offset += n_w
            n_b = layer.b.size
            layer.b = flat[offset : offset + n_b].reshape(layer.b.shape).copy()
            offset += n_b

    def copy(self) -> "MLP":
        clone = MLP(
            self.layer_sizes,
            hidden_activation=self.hidden_activation,
            output_activation=self.output_activation,
            seed=self.seed,
            initialisation=self.initialisation,
            dropout=self.dropout,
        )
        clone.set_params(self.get_params())
        clone.trainable = list(self.trainable)
        return clone

    # -- persistence --------------------------------------------------------
    def save(self, path) -> None:
        arrays = {}
        for index, layer in enumerate(self.layers):
            arrays[f"W{index}"] = layer.W
            arrays[f"b{index}"] = layer.b
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path, layer_sizes: Sequence[int], **kwargs) -> "MLP":
        model = cls(layer_sizes, **kwargs)
        with np.load(path) as arrays:
            for index, layer in enumerate(model.layers):
                layer.W = arrays[f"W{index}"].copy()
                layer.b = arrays[f"b{index}"].copy()
        return model


# ---------------------------------------------------------------------------
# Gradient check helpers
# ---------------------------------------------------------------------------
def numerical_gradient(
    loss_fn, model: MLP, X: Array, y: Array, epsilon: float = 1e-6
) -> Array:
    flat = model.get_params().copy()
    grad = np.zeros_like(flat)
    for index in range(flat.size):
        original = flat[index]

        flat[index] = original + epsilon
        model.set_params(flat)
        loss_plus = loss_fn(model, X, y)

        flat[index] = original - epsilon
        model.set_params(flat)
        loss_minus = loss_fn(model, X, y)

        grad[index] = (loss_plus - loss_minus) / (2.0 * epsilon)
        flat[index] = original

    model.set_params(flat)
    return grad


def analytic_gradient(loss_fn_and_grad, model: MLP, X: Array, y: Array, l2: float = 0.0) -> Array:
    logits = model.forward(X, training=False)
    _, d_logits = loss_fn_and_grad(logits, y)
    grads = model.backward(d_logits)
    flat = []
    for layer, (d_w, d_b) in zip(model.layers, grads):
        if l2:
            d_w = d_w + l2 * layer.W
        flat.append(d_w.ravel())
        flat.append(d_b.ravel())
    return np.concatenate(flat)
