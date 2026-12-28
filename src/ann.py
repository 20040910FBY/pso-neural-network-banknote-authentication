from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def logistic(x: np.ndarray) -> np.ndarray:
    """Compute sigmoid: sigma(x) = 1 / (1 + exp(-x))."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    # Split by sign so exp() never overflows.
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def relu(x: np.ndarray) -> np.ndarray:
    """Apply ReLU: max(0, x)."""
    return np.maximum(0.0, np.asarray(x, dtype=np.float64))


def tanh(x: np.ndarray) -> np.ndarray:
    """Apply tanh."""
    return np.tanh(np.asarray(x, dtype=np.float64))


ACTIVATIONS = {"logistic": logistic, "relu": relu, "tanh": tanh}
ACTIVATION_NAMES = tuple(ACTIVATIONS)


def activation_from_gene(gene: float, thresholds: tuple[float, float] = (1.0 / 3.0, 2.0 / 3.0)) -> str:
    """Map an activation gene in [0, 1) to an activation name.

    <1/3 -> logistic, <2/3 -> ReLU, else tanh. This is the optional Going
    further extension from Task 3: one gene per hidden layer is appended
    to the PSO particle so PSO can choose the activation.
    """
    if not 0.0 <= gene <= 1.0:
        raise ValueError(f"activation gene must be in [0, 1], got {gene!r}")
    if gene < thresholds[0]:
        return "logistic"
    if gene < thresholds[1]:
        return "relu"
    return "tanh"


class MLP:
    """Build and run a fully connected MLP: forward pass, flat parameters, prediction."""

    def __init__(
        self,
        layer_sizes: Sequence[int],
        hidden_activations: Sequence[str] | None = None,
        output_activation: str = "logistic",
        allow_non_logistic_output: bool = False,
    ) -> None:
        # Binary 0/1 output: logistic and 0.5 threshold.
        if output_activation != "logistic" and not allow_non_logistic_output:
            raise ValueError(
                "output_activation must be 'logistic' for the binary coursework"
            )
        sizes = [int(n) for n in layer_sizes]
        if len(sizes) < 2:
            raise ValueError("layer_sizes must contain input and output sizes")
        if any(n <= 0 for n in sizes):
            raise ValueError("every layer size must be positive")
        self.layer_sizes = sizes
        n_hidden = len(sizes) - 2
        if hidden_activations is None:
            hidden_activations = ["logistic"] * n_hidden
        if len(hidden_activations) != n_hidden:
            raise ValueError(
                f"expected {n_hidden} hidden activations, got {len(hidden_activations)}"
            )
        for name in list(hidden_activations) + [output_activation]:
            if name not in ACTIVATIONS:
                raise ValueError(f"unknown activation: {name!r}")
        self.hidden_activations = list(hidden_activations)
        self.output_activation = output_activation
        self.activations = self.hidden_activations + [output_activation]

        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            self.weights.append(np.zeros((n_out, n_in), dtype=np.float64))  # row=output, col=input
            self.biases.append(np.zeros(n_out, dtype=np.float64))

    @property
    def n_params(self) -> int:
        # n_out*n_in weights + n_out biases per layer.
        return sum(w.size + b.size for w, b in zip(self.weights, self.biases))

    @property
    def n_hidden(self) -> int:
        return len(self.layer_sizes) - 2

    def param_layout(self) -> list[tuple[str, tuple[int, ...]]]:
        """Return the shape of W and b for each layer."""
        layout = []
        for layer, (w, b) in enumerate(zip(self.weights, self.biases), start=1):
            layout.append((f"layer{layer}.W", w.shape))
            layout.append((f"layer{layer}.b", b.shape))
        return layout

    def xavier_upper_bounds(self, bias_bound: float = 0.1) -> np.ndarray:
        """Return the Xavier upper bound for each parameter."""
        bounds: list[float] = []
        for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            limit = float(np.sqrt(6.0 / (n_in + n_out)))
            bounds.extend([limit] * (n_out * n_in))
            bounds.extend([bias_bound] * n_out)
        return np.asarray(bounds, dtype=np.float64)

    def get_params(self) -> np.ndarray:
        """Flatten W and b, layer by layer."""
        parts: list[np.ndarray] = []
        for w, b in zip(self.weights, self.biases):
            parts.append(w.ravel())
            parts.append(b.ravel())
        return np.concatenate(parts)

    def set_params(self, theta: np.ndarray) -> None:
        """Restore W and b from a flat parameter vector."""
        theta = np.asarray(theta, dtype=np.float64).ravel()
        if theta.size != self.n_params:
            raise ValueError(f"expected {self.n_params} parameters, got {theta.size}")
        offset = 0
        for layer in range(len(self.weights)):
            w = self.weights[layer]
            n = w.size
            w[:] = theta[offset : offset + n].reshape(w.shape)
            offset += n
            b = self.biases[layer]
            n = b.size
            b[:] = theta[offset : offset + n]
            offset += n

    def set_activation_genes(self, genes: Iterable[float]) -> None:
        """Set one hidden activation per gene."""
        genes = list(genes)
        if len(genes) != self.n_hidden:
            raise ValueError(f"expected {self.n_hidden} activation genes, got {len(genes)}")
        self.hidden_activations = [activation_from_gene(float(g)) for g in genes]
        self.activations = self.hidden_activations + [self.output_activation]

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Run the forward pass: z_l = a_{l-1} W_l^T + b_l, a_l = g_l(z_l)."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != self.layer_sizes[0]:
            raise ValueError(
                f"X has {X.shape[1]} features, network expects {self.layer_sizes[0]}"
            )
        A = X
        for w, b, name in zip(self.weights, self.biases, self.activations):
            A = ACTIVATIONS[name](A @ w.T + b)
        return A

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return the probability of class 1."""
        return self.forward(X).ravel()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return 1 if p >= 0.5, else 0."""
        return (self.predict_proba(X) >= 0.5).astype(np.int64)

    def describe(self) -> dict:
        """Return sizes, activations, parameter count and layout."""
        return {
            "layer_sizes": list(self.layer_sizes),
            "activations": list(self.activations),
            "n_params": self.n_params,
            "layout": self.param_layout(),
        }
