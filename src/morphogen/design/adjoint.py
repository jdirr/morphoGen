"""Inverse design by a neural adjoint over categorical and continuous variables (Ren,
Padilla & Malof 2020; Lin et al. 2026).

A *surrogate* learns the forward map ``f(x) = y`` from designs ``x`` to descriptors ``y``
of what they produce (the structural descriptors of an assembly, of an automaton's
structure...) on a dataset of simulations; the inverse problem ``f(x*) ≈ y*`` is then
solved on the surrogate alone, by gradients with respect to its inputs (the adjoint of
the network), from many starts at once, without simulating again during the search.

**Design spaces** (:class:`DesignSpace`): categorical variables (``c`` categories each;
a bit has two) and continuous variables within bounds. A design is a row of numbers:
the categories (integers ``0..c-1``), then the continuous values. The network sees a
bit as the probability of its category 1, a variable of more categories as the
probabilities of all of them (one-hot for a discrete design), and the continuous values.

**The network** (:class:`Network`): a perceptron of hidden layers of ``relu`` or
``tanh`` and a linear output, its weights drawn after He (``relu``) or Glorot
(``tanh``), its gradients with respect to the weights (training) and to the inputs (the
adjoint) written out. No batch normalization: at inference it is an affine map that the
neighbouring layers absorb, and the shallow, wide networks trained here by Adam do not
need it to converge.

**Training** (:func:`train_surrogate`): the descriptors are scaled to ``[0, 1]`` per
component by the least and greatest values of the training set (min-max), the loss is
their mean square error; Adam (Kingma & Ba 2015) on shuffled mini-batches, an ``L2``
penalty of the weights (``weight_decay``, added to their gradients), the rate halved
after ``plateau`` epochs without a better validation loss, the weights of the best
epoch kept and the training stopped after ``patience`` epochs without one. The validation
set holds whole designs: the runs of one design never stand on both sides, nor do the designs
of one of the ``groups`` given, such as the images of a tile or a tile at several densities
(:func:`split_designs`); otherwise the network is asked for what it was shown. Its error of each
descriptor is kept in the history, and :mod:`morphogen.design.checks` holds it against what
needs no network. A symmetry of
the designs (``augment``, e.g. :meth:`CyclicBlocks.augment`: the rotations of a square
tile) adds the images of the training designs with the same descriptors. Everything is
drawn from ``seed``.

**The inverse search** (:func:`invert`). Each categorical variable gets logits ``l``
(two for a bit), drawn from ``N(0, 1)``; the continuous values start from given designs
or uniformly within their bounds. A *warm start* (``warm``) begins some starts at the
given designs of least surrogate loss instead, one design each: the logit of its
category at ``warm_logit``, the others at 0, its continuous values as they are. At step
``t`` the relaxed categories are the Gumbel-softmax of the logits (Jang, Gu & Poole 2017;
Maddison, Mnih & Teh 2017; eq. 2 of Lin et al.)::

    s_j = exp((l_j + g_j) / τ) / Σ_k exp((l_k + g_k) / τ),   g ~ Gumbel(0, 1),

with fresh noise ``g`` at every step and a temperature ``τ`` falling geometrically from
10 to 1, ``τ_t = τ_1 (τ_0 / τ_1)^(1 - t / (T - 1))``: the relaxed design tends to a
one-hot sample as ``τ`` falls. The loss of a start is (eqs. 3–4, the squared norm
divided by the number ``d`` of descriptors)::

    L = |y* - f(x_soft)|² / d + λ Σ_i ReLU(|p_i - μ_i| - R_i / 2),

``μ_i`` and ``R_i`` the mean and range of the continuous variable ``i`` in the training
set: the penalty keeps the search where the surrogate was trained. Adam (rate 0.01, 500
steps by default) moves the logits and the continuous values, which are clamped to their
bounds after each step. Each start keeps its iterate of least relaxed loss and its last
one; their categories are the argmax of their logits (the continuous values rounded to
``grid`` if given: the grid of the simulations). The distinct designs (classes of
``equivalent`` designs, e.g. the rotations of a tile, counted once) are ranked by the
surrogate's loss of the discrete design, ``|y* - f(x)|² / d``, and the ``top`` best are
returned: candidates to simulate, as the surrogate errs.
"""

from __future__ import annotations

import itertools
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: The activations of the hidden layers
ACTIVATIONS = ("relu", "tanh")
#: The format of the files of the surrogates
FORMAT = "morphogen-adjoint-surrogate"


# -- design spaces ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DesignSpace:
    """Categorical variables of ``categories[i]`` categories (2 for a bit) and continuous
    variables within ``bounds`` (pairs ``(low, high)``). A design is a row: the
    categories (``0..c-1``), then the continuous values."""

    categories: tuple[int, ...] = ()
    bounds: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        cats = tuple(int(c) for c in self.categories)
        if any(c < 2 for c in cats):
            raise ValueError("categories: at least two per categorical variable")
        bnds = tuple((float(a), float(b)) for a, b in self.bounds)
        if any(not (math.isfinite(a) and math.isfinite(b) and a < b) for a, b in bnds):
            raise ValueError("bounds: finite pairs (low, high) with low < high")
        if not cats and not bnds:
            raise ValueError("a design space needs at least one variable")
        object.__setattr__(self, "categories", cats)
        object.__setattr__(self, "bounds", bnds)

    @classmethod
    def binary(cls, bits: int, bounds=()) -> DesignSpace:
        """``bits`` bits, then the continuous variables of ``bounds``."""
        return cls((2,) * int(bits), tuple(bounds))

    @property
    def n_categorical(self) -> int:
        return len(self.categories)

    @property
    def n_continuous(self) -> int:
        return len(self.bounds)

    @property
    def n_variables(self) -> int:
        return self.n_categorical + self.n_continuous

    @property
    def n_logits(self) -> int:
        """The logits of the relaxed categories: ``c`` per variable (two per bit)."""
        return int(sum(self.categories))

    @property
    def n_inputs(self) -> int:
        """The inputs of the network: one per bit, ``c`` per variable of more categories,
        one per continuous variable."""
        return int(sum(1 if c == 2 else c for c in self.categories)) + self.n_continuous

    @property
    def lower(self) -> np.ndarray:
        return np.array([b[0] for b in self.bounds], dtype=float)

    @property
    def upper(self) -> np.ndarray:
        return np.array([b[1] for b in self.bounds], dtype=float)

    def check(self, designs) -> np.ndarray:
        """The designs as a float array (n x :attr:`n_variables`), checked: whole categories
        in range, continuous values within their bounds."""
        x = np.atleast_2d(np.asarray(designs, dtype=float))
        if x.ndim != 2 or x.shape[1] != self.n_variables:
            raise ValueError(f"designs: rows of {self.n_variables} values, got shape {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("designs: finite values")
        cats = x[:, : self.n_categorical]
        if (
            np.any(cats != np.round(cats))
            or np.any(cats < 0)
            or np.any(cats >= np.array(self.categories, dtype=float))
        ):
            raise ValueError("designs: categories are whole numbers 0..c-1")
        cont = x[:, self.n_categorical :]
        tol = 1e-9 * (self.upper - self.lower)
        if np.any(cont < self.lower - tol) or np.any(cont > self.upper + tol):
            raise ValueError("designs: continuous values within their bounds")
        return x

    def encode(self, designs) -> np.ndarray:
        """The inputs of the network (n x :attr:`n_inputs`) of discrete designs."""
        x = self.check(designs)
        cols = []
        for i, c in enumerate(self.categories):
            k = x[:, i].astype(np.int64)
            if c == 2:
                cols.append(k[:, None].astype(float))
            else:
                cols.append(np.eye(c)[k])
        cols.append(x[:, self.n_categorical :])
        return np.hstack(cols)

    def random(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """``n`` designs drawn uniformly: each category, each value within its bounds."""
        cats = [rng.integers(c, size=int(n)).astype(float) for c in self.categories]
        cont = rng.uniform(self.lower, self.upper, size=(int(n), self.n_continuous))
        return np.column_stack([*cats, cont]) if cats else cont

    def _inputs(self, probabilities: np.ndarray, continuous: np.ndarray) -> np.ndarray:
        """The inputs of relaxed designs: the probabilities of the categories (n x
        :attr:`n_logits`), the continuous values."""
        cols, j = [], 0
        for c in self.categories:
            cols.append(probabilities[:, j + 1 : j + 2] if c == 2 else probabilities[:, j : j + c])
            j += c
        cols.append(continuous)
        return np.hstack(cols)

    def _probability_gradient(self, d_inputs: np.ndarray) -> np.ndarray:
        """The gradient with respect to the probabilities of the categories (n x
        :attr:`n_logits`) of a gradient with respect to the inputs."""
        out = np.zeros((d_inputs.shape[0], self.n_logits), dtype=d_inputs.dtype)
        j = k = 0
        for c in self.categories:
            if c == 2:
                out[:, j + 1] = d_inputs[:, k]
                k += 1
            else:
                out[:, j : j + c] = d_inputs[:, k : k + c]
                k += c
            j += c
        return out

    def _argmax(self, logits: np.ndarray) -> np.ndarray:
        """The categories (n x :attr:`n_categorical`) of the largest logits."""
        out = np.empty((logits.shape[0], self.n_categorical))
        j = 0
        for i, c in enumerate(self.categories):
            out[:, i] = np.argmax(logits[:, j : j + c], axis=1)
            j += c
        return out

    def to_dict(self) -> dict:
        return {"categories": list(self.categories), "bounds": [list(b) for b in self.bounds]}


def gumbel_softmax(logits, temperature: float, rng=None, *, noise=None) -> np.ndarray:
    """The Gumbel-softmax of ``logits`` along their last axis: ``softmax((l + g) / τ)``,
    ``g`` standard Gumbel noise drawn from ``rng`` (or given as ``noise``; none: no
    noise, the softmax at temperature ``τ``). Its argmax is a sample of the categories of
    probabilities ``softmax(l)`` (the Gumbel-max trick), and it tends to that one-hot
    sample as ``τ`` falls."""
    if not temperature > 0:
        raise ValueError("temperature: positive")
    z = np.asarray(logits, dtype=float)
    if noise is not None:
        z = z + np.asarray(noise, dtype=float)
    elif rng is not None:
        z = z + rng.gumbel(size=z.shape)
    z = z / float(temperature)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class CyclicBlocks:
    """A symmetry of designs whose first ``blocks * size`` variables are ``blocks``
    blocks of ``size`` that it permutes cyclically: the edges of a square tile listed
    clockwise, ``size`` sites each, under its rotations by quarter turns (``blocks=4``).
    The other variables are left alone."""

    blocks: int = 4
    size: int = 3

    def __post_init__(self) -> None:
        if int(self.blocks) < 2 or int(self.size) < 1:
            raise ValueError("blocks: at least two; size: at least one")

    def shifted(self, designs, k: int) -> np.ndarray:
        """The designs with their blocks shifted by ``k`` places (a turn by ``k`` quarter
        turns of a tile)."""
        x = np.array(designs, dtype=float, ndmin=2)
        m = int(self.blocks) * int(self.size)
        if x.shape[1] < m:
            raise ValueError(f"designs: at least {m} variables")
        part = x[:, :m].reshape(len(x), int(self.blocks), int(self.size))
        x[:, :m] = np.roll(part, int(k), axis=1).reshape(len(x), m)
        return x

    def augment(self, designs, descriptors) -> tuple[np.ndarray, np.ndarray]:
        """The designs and their images by every shift, each with the descriptors of its
        design (``blocks`` times as many rows)."""
        y = np.asarray(descriptors)
        xs = [self.shifted(designs, k) for k in range(int(self.blocks))]
        return np.vstack(xs), np.concatenate([y] * int(self.blocks), axis=0)

    def canonical(self, designs) -> np.ndarray:
        """The least of the shifts of each design (lexicographic order): equal for the
        designs of one class."""
        x = np.array(designs, dtype=float, ndmin=2)
        shifts = np.stack([self.shifted(x, k) for k in range(int(self.blocks))], axis=1)
        flat = shifts.reshape(-1, x.shape[1])
        rank = np.unique(flat, axis=0, return_inverse=True)[1].reshape(len(x), int(self.blocks))
        return shifts[np.arange(len(x)), np.argmin(rank, axis=1)]


# -- the network ---------------------------------------------------------------------------


class Network:
    """A perceptron: layers of ``sizes`` (inputs, hidden..., outputs), hidden layers of
    ``activation`` (:data:`ACTIVATIONS`), a linear output; weights after He (``relu``) or
    Glorot (``tanh``), zero biases, drawn from ``rng``."""

    def __init__(self, sizes, activation: str = "relu", rng=None, dtype="float64") -> None:
        sizes = tuple(int(s) for s in sizes)
        if len(sizes) < 2 or any(s < 1 for s in sizes):
            raise ValueError("sizes: inputs and outputs at least, each positive")
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation: one of {ACTIVATIONS}, got {activation!r}")
        rng = np.random.default_rng(0) if rng is None else rng
        self.sizes = sizes
        self.activation = activation
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for a, b in itertools.pairwise(sizes):
            std = math.sqrt(2.0 / a) if activation == "relu" else math.sqrt(2.0 / (a + b))
            self.weights.append((std * rng.standard_normal((a, b))).astype(dtype))
            self.biases.append(np.zeros(b, dtype=dtype))

    @property
    def dtype(self):
        return self.weights[0].dtype

    @property
    def n_weights(self) -> int:
        """The number of parameters (weights and biases)."""
        return int(sum(w.size + b.size for w, b in zip(self.weights, self.biases, strict=True)))

    def astype(self, dtype) -> Network:
        """A copy of the network in ``dtype``."""
        out = Network.__new__(Network)
        out.sizes, out.activation = self.sizes, self.activation
        out.weights = [w.astype(dtype) for w in self.weights]
        out.biases = [b.astype(dtype) for b in self.biases]
        return out

    def _act(self, z):
        return np.maximum(z, 0.0) if self.activation == "relu" else np.tanh(z)

    def forward(self, x, keep: bool = False):
        """The outputs of inputs ``x`` (n x inputs); with ``keep``, also the activations
        that :meth:`backward` needs."""
        a = np.asarray(x, dtype=self.dtype)
        cache = [a]
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            z = a @ w
            z += b
            a = z if i == last else self._act(z)
            if keep and i < last:
                cache.append(a)
        return (a, cache) if keep else a

    def __call__(self, x):
        return self.forward(x)

    def backward(self, cache, dy, inputs: bool = False):
        """The gradients of a loss with respect to the weights and biases (and to the
        inputs, with ``inputs``), given its gradient ``dy`` with respect to the outputs of
        the inputs of ``cache`` (:meth:`forward` with ``keep``)."""
        g = np.asarray(dy, dtype=self.dtype)
        gw: list[np.ndarray] = [None] * len(self.weights)  # type: ignore[list-item]
        gb: list[np.ndarray] = [None] * len(self.weights)  # type: ignore[list-item]
        for i in range(len(self.weights) - 1, -1, -1):
            a = cache[i]
            gw[i] = a.T @ g
            gb[i] = g.sum(axis=0)
            if i == 0 and not inputs:
                break
            g = g @ self.weights[i].T
            if i > 0:  # through the activation of layer i - 1
                g *= (a > 0.0) if self.activation == "relu" else (1.0 - a * a)
        return (gw, gb, g) if inputs else (gw, gb)

    def input_gradient(self, x, dy) -> np.ndarray:
        """The gradient of a loss with respect to the inputs ``x``, given its gradient
        ``dy`` with respect to the outputs (the adjoint of the network)."""
        cache = self.forward(x, keep=True)[1]
        g = np.asarray(dy, dtype=self.dtype)
        for i in range(len(self.weights) - 1, -1, -1):
            g = g @ self.weights[i].T
            if i > 0:
                a = cache[i]
                g *= (a > 0.0) if self.activation == "relu" else (1.0 - a * a)
        return g


# -- the surrogate -------------------------------------------------------------------------


@dataclass
class Surrogate:
    """A network trained on the designs of ``space`` and their descriptors: the
    descriptors scaled by ``(y - y_min) / y_range`` (min-max of the training set), the
    mean ``x_mean`` and range ``x_range`` of the continuous values of the training set
    (the bound penalty of :func:`invert`), the ``history`` of its training."""

    space: DesignSpace
    network: Network
    y_min: np.ndarray
    y_range: np.ndarray
    x_mean: np.ndarray
    x_range: np.ndarray
    history: dict = field(default_factory=dict)

    @property
    def n_outputs(self) -> int:
        return int(self.y_min.size)

    def scale(self, descriptors) -> np.ndarray:
        """Descriptors in the units of the network, ``[0, 1]`` over the training set."""
        return (np.asarray(descriptors, dtype=float) - self.y_min) / self.y_range

    def unscale(self, scaled) -> np.ndarray:
        """Descriptors in their own units from those of the network."""
        return np.asarray(scaled, dtype=float) * self.y_range + self.y_min

    def predict(self, designs) -> np.ndarray:
        """The descriptors (n x outputs) the surrogate predicts for discrete designs."""
        return self.unscale(self.network(self.space.encode(designs)))

    def errors(self, designs, descriptors) -> np.ndarray:
        """The mean square error of each design over its scaled descriptors."""
        gap = self.network(self.space.encode(designs)) - self.scale(descriptors)
        return np.mean(np.asarray(gap, dtype=float) ** 2, axis=1)

    def error(self, designs, descriptors) -> float:
        """The mean square error of the scaled descriptors (the loss of the training)."""
        return float(np.mean(self.errors(designs, descriptors)))

    def save(self, path) -> Path:
        """Writes the surrogate (``.npz``)."""
        path = Path(path)
        arrays = {
            "format": np.array(FORMAT),
            "space": np.array(json.dumps(self.space.to_dict())),
            "activation": np.array(self.network.activation),
            "sizes": np.array(self.network.sizes),
            "y_min": self.y_min,
            "y_range": self.y_range,
            "x_mean": self.x_mean,
            "x_range": self.x_range,
            "history": np.array(json.dumps(self.history)),
        }
        for i, (w, b) in enumerate(zip(self.network.weights, self.network.biases, strict=True)):
            arrays[f"weights_{i}"] = w
            arrays[f"biases_{i}"] = b
        with open(path, "wb") as f:
            np.savez_compressed(f, **arrays)
        return path

    @classmethod
    def load(cls, path) -> Surrogate:
        """Reads a surrogate of :meth:`save`."""
        with np.load(path, allow_pickle=False) as data:
            if "format" not in data or str(data["format"]) != FORMAT:
                raise ValueError(f"{path}: not a surrogate of morphogen.design.adjoint")
            spec = json.loads(str(data["space"]))
            space = DesignSpace(tuple(spec["categories"]), tuple(map(tuple, spec["bounds"])))
            sizes = tuple(int(s) for s in data["sizes"])
            net = Network.__new__(Network)
            net.sizes, net.activation = sizes, str(data["activation"])
            net.weights = [data[f"weights_{i}"] for i in range(len(sizes) - 1)]
            net.biases = [data[f"biases_{i}"] for i in range(len(sizes) - 1)]
            return cls(space, net, data["y_min"], data["y_range"], data["x_mean"],
                       data["x_range"], json.loads(str(data["history"])))  # fmt: skip


def _adam(params, grads, state, rate, beta1=0.9, beta2=0.999, eps=1e-8) -> None:
    """One step of Adam on the arrays ``params`` in place; ``state``: the moments and
    the count."""
    state["t"] += 1
    c1, c2 = 1.0 - beta1 ** state["t"], 1.0 - beta2 ** state["t"]
    for p, g, m, v in zip(params, grads, state["m"], state["v"], strict=True):
        m *= beta1
        m += (1.0 - beta1) * g
        v *= beta2
        v += (1.0 - beta2) * g * g
        p -= (rate / c1) * m / (np.sqrt(v / c2) + eps)


def design_groups(designs, groups=None) -> np.ndarray:
    """The group of each design, numbered by first appearance. ``groups``: a label of each design
    (numbers, names or rows), or a function of the designs that gives them
    (:meth:`CyclicBlocks.canonical`); by default, the designs that are equal."""
    x = np.array(designs, dtype=float, ndmin=2)
    labels = x if groups is None else np.asarray(groups(x) if callable(groups) else groups)
    if labels.ndim == 0 or len(labels) != len(x):
        raise ValueError("groups: a label of each design")
    _, first, group = np.unique(
        labels.reshape(len(x), -1), axis=0, return_index=True, return_inverse=True
    )
    return np.argsort(np.argsort(first))[group.reshape(-1)]


def split_designs(designs, fraction: float = 0.2, *, groups=None, seed=0):
    """The rows of the designs kept for a training and those held out of it (two arrays), the
    ``groups`` of :func:`design_groups` whole on one side or the other: as many groups, in the
    order drawn from ``seed`` (or from a generator), as come nearest to the ``fraction`` held out,
    one at least unless it is 0."""
    if not 0.0 <= float(fraction) < 1.0:
        raise ValueError("fraction: in [0, 1)")
    group = design_groups(designs, groups)
    count = int(group.max()) + 1 if group.size else 0
    rank = np.argsort(np.random.default_rng(seed).permutation(count))[group]
    rows = np.argsort(rank, kind="stable")
    wanted = round(float(fraction) * len(group))
    if wanted == 0:
        return rows, rows[:0]
    if count < 2:
        raise ValueError("groups: two at least, to hold one out")
    ends = np.cumsum(np.bincount(rank))[:-1]
    held = int(ends[np.argmin(np.abs(ends - wanted))])
    return rows[held:], rows[:held]


def train_surrogate(
    space: DesignSpace,
    designs,
    descriptors,
    *,
    hidden=(256, 256, 256),
    activation: str = "relu",
    epochs: int = 300,
    batch: int = 256,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    validation=0.2,
    groups=None,
    patience: int | None = 25,
    plateau: int | None = 5,
    factor: float = 0.5,
    augment: Callable | None = None,
    seed: int = 0,
    dtype="float32",
    callback: Callable[[int, float, float], None] | None = None,
) -> Surrogate:
    """A surrogate of the map from ``designs`` (rows of ``space``) to ``descriptors``
    (n x d), trained as the module says. ``validation``: the fraction of the designs set
    aside for the early stopping (drawn from ``seed``; 0: none, the training loss
    decides), whole ``groups`` of designs together (:func:`split_designs`; by default the equal
    designs), or a pair ``(designs, descriptors)``. ``augment(designs, descriptors)``
    returns the training set extended by a symmetry (applied after the split, to the
    training designs only). ``callback(epoch, train_loss, validation_loss)`` after each
    epoch. The training runs in ``dtype``. float32 is twice as fast as float64, but the
    surrogate it trains changes with the processor, whose BLAS kernels round differently:
    float64 gives the same surrogate on other machines."""
    x = space.check(designs)
    y = np.asarray(descriptors, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if y.shape[0] != x.shape[0] or not np.all(np.isfinite(y)):
        raise ValueError("descriptors: one finite row per design")
    if int(epochs) < 1 or int(batch) < 1 or not learning_rate > 0 or not 0 < factor < 1:
        raise ValueError("epochs, batch: at least one; learning_rate positive; factor in (0, 1)")
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    if isinstance(validation, tuple):
        xv, yv = space.check(validation[0]), np.asarray(validation[1], dtype=float)
        xt, yt = x, y
    else:
        frac = float(validation)
        if not 0.0 <= frac < 1.0:
            raise ValueError("validation: a fraction in [0, 1) or (designs, descriptors)")
        train, held = split_designs(x, frac, groups=groups, seed=rng)
        xv, yv, xt, yt = x[held], y[held], x[train], y[train]
    if augment is not None:
        xt, yt = augment(xt, yt)
        xt, yt = space.check(xt), np.asarray(yt, dtype=float)
    y_min = yt.min(axis=0)
    y_range = yt.max(axis=0) - y_min
    y_range = np.where(y_range > 0.0, y_range, 1.0)
    cont = xt[:, space.n_categorical :]
    x_mean = cont.mean(axis=0) if cont.size else np.zeros(0)
    x_range = (cont.max(axis=0) - cont.min(axis=0)) if cont.size else np.zeros(0)
    net = Network((space.n_inputs, *map(int, hidden), y.shape[1]), activation, rng, dtype)
    sur = Surrogate(space, net, y_min, y_range, x_mean, x_range)
    inputs = space.encode(xt).astype(dtype)
    target = sur.scale(yt).astype(dtype)
    checks = (space.encode(xv).astype(dtype), sur.scale(yv)) if len(xv) else None
    params = [*net.weights, *net.biases]
    state = {"t": 0, "m": [np.zeros_like(p) for p in params],
             "v": [np.zeros_like(p) for p in params]}  # fmt: skip
    n, d = inputs.shape[0], target.shape[1]
    rate = float(learning_rate)
    hist = {"train_loss": [], "validation_loss": [], "learning_rate": []}
    best, kept, best_epoch, wait, calm, stopped = np.inf, None, -1, 0, 0, False
    for epoch in range(int(epochs)):
        order = rng.permutation(n)
        total = 0.0
        for start in range(0, n, int(batch)):
            idx = order[start : start + int(batch)]
            out, cache = net.forward(inputs[idx], keep=True)
            gap = out - target[idx]
            total += float(np.sum(gap.astype(float) ** 2))
            gw, gb = net.backward(cache, (2.0 / (idx.size * d)) * gap)
            if weight_decay:
                gw = [g + weight_decay * w for g, w in zip(gw, net.weights, strict=True)]
            _adam(params, [*gw, *gb], state, rate)
        train_loss = total / (n * d)
        if checks is not None:
            val = float(np.mean((net(checks[0]).astype(float) - checks[1]) ** 2))
        else:
            val = train_loss
        hist["train_loss"].append(train_loss)
        hist["validation_loss"].append(val)
        hist["learning_rate"].append(rate)
        if callback is not None:
            callback(epoch, train_loss, val)
        if val < best * (1.0 - 1e-4):
            best, best_epoch, wait, calm = val, epoch, 0, 0
            kept = ([w.copy() for w in net.weights], [b.copy() for b in net.biases])
        else:
            wait += 1
            calm += 1
            if patience is not None and wait >= int(patience):
                stopped = True
                break
            if plateau is not None and calm >= int(plateau):
                rate *= float(factor)
                calm = 0
    if kept is not None:
        for p, q in zip(net.weights, kept[0], strict=True):
            p[...] = q
        for p, q in zip(net.biases, kept[1], strict=True):
            p[...] = q
    if checks is not None:  # of each descriptor, in its units, and the share it explains
        error = np.mean((sur.unscale(net(checks[0])) - yv) ** 2, axis=0)
        spread = np.var(yv, axis=0)
        hist["validation_rmse"] = np.sqrt(error).tolist()
        shares = zip(error.tolist(), spread.tolist(), strict=True)
        hist["validation_r2"] = [1.0 - a / b if b > 0 else None for a, b in shares]
    hist.update(best_epoch=best_epoch, best_loss=float(best), stopped=stopped,
                n_train=int(n), n_validation=len(xv), n_weights=net.n_weights,
                time_s=round(time.perf_counter() - t0, 3))  # fmt: skip
    sur.history = hist
    return sur


# -- the inverse search --------------------------------------------------------------------


@dataclass
class Inversion:
    """The result of :func:`invert`: the ``top`` distinct ``designs`` ranked by the
    surrogate's ``losses`` (mean squares of the scaled gaps to the target), their
    ``predicted`` descriptors, the ``target``, the number of ``starts`` and of
    ``distinct`` designs they reached, the ``history`` of the search (per step: the
    temperature, the mean and least relaxed loss over the starts) and, with ``paths``,
    the relaxed designs of every start at every step (steps x starts x variables: the
    probabilities of category 1 of the bits, the expected category of the others)."""

    designs: np.ndarray
    losses: np.ndarray
    predicted: np.ndarray
    target: np.ndarray
    starts: int
    distinct: int
    history: dict
    paths: np.ndarray | None = None


def _rounded(cont: np.ndarray, space: DesignSpace, grid) -> np.ndarray:
    """Continuous values rounded to the nearest point of ``grid`` (a step per variable,
    from its lower bound) within the bounds."""
    if grid is None or not space.n_continuous:
        return cont
    step = np.broadcast_to(np.asarray(grid, dtype=float), (space.n_continuous,))
    lo, hi = space.lower, space.upper
    out = lo + step * np.round((cont - lo) / step)
    return np.clip(out, lo, hi)


def invert(
    surrogate: Surrogate,
    target,
    *,
    starts: int = 1000,
    steps: int = 500,
    learning_rate: float = 0.01,
    temperature=(10.0, 1.0),
    penalty: float = 1.0,
    initial=None,
    top: int = 20,
    grid=None,
    equivalent: Callable | None = None,
    tolerance: float = 1e-3,
    seed: int = 0,
    chunk: int | None = None,
    discrete: bool = True,
    paths: bool = False,
    warm: int = 0,
    warm_logit: float = 3.0,
) -> Inversion:
    """Designs whose descriptors the surrogate predicts nearest ``target`` (descriptors
    in their own units), by the search of the module: ``starts`` starts of ``steps``
    steps of Adam at ``learning_rate``, the temperature falling geometrically from
    ``temperature[0]`` to ``temperature[1]``, the bound penalty of weight ``penalty``.
    ``initial``: designs whose continuous values start the search (rows drawn at random;
    none: uniform within the bounds). ``grid``: the step of the continuous values of the
    candidates (none: as found; two candidates are then the same when their continuous
    values differ by less than ``tolerance`` times their range). ``equivalent(designs)``
    maps designs to a representative of their class (e.g.
    :meth:`CyclicBlocks.canonical`), counted once. ``chunk``: the starts run together
    (all by default). With ``discrete``, the discrete design of each start (the argmax of
    its logits, without noise) is also evaluated at every step, and the best one it took
    is a candidate too (one more evaluation of the network per step; without it, the
    candidates are those of Lin et al.). ``warm``: the number of starts that begin at the
    designs of ``initial`` of least surrogate loss, one design each, the logit of its
    category at ``warm_logit`` and the others at 0 (0: every start from random logits, as
    Lin et al.). The search then stays near designs where the surrogate was trained, and
    with ``discrete`` a warm start's own design is a candidate unless the start finds a
    better one."""
    space = surrogate.space
    goal = surrogate.scale(np.asarray(target, dtype=float).reshape(-1))
    if goal.size != surrogate.n_outputs:
        raise ValueError(f"target: {surrogate.n_outputs} descriptors, got {goal.size}")
    if int(starts) < 1 or int(steps) < 1 or not learning_rate > 0 or int(top) < 1:
        raise ValueError("starts, steps, top: at least one; learning_rate positive")
    if int(warm) < 0 or not math.isfinite(float(warm_logit)):
        raise ValueError("warm: zero or more starts; warm_logit finite")
    t0, t1 = (float(t) for t in temperature)
    if not (t0 > 0 and t1 > 0):
        raise ValueError("temperature: two positive values (first, last)")
    clock = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_s, n_l, n_c = int(starts), space.n_logits, space.n_continuous
    logits = rng.standard_normal((n_s, n_l))
    lo, hi = space.lower, space.upper
    if initial is not None and n_c:
        init = space.check(initial)[:, space.n_categorical :]
        cont = init[rng.integers(len(init), size=n_s)].copy()
    else:
        cont = rng.uniform(lo, hi, size=(n_s, n_c))
    mu, half = surrogate.x_mean, 0.5 * surrogate.x_range
    net = surrogate.network
    d = goal.size
    goal_n = goal.astype(net.dtype)
    if int(warm) > 0:
        if initial is None:
            raise ValueError("warm: the designs of initial start the search")
        given = space.check(initial)
        pred = net(space.encode(given)).astype(float)
        nearest = np.argsort(np.mean((pred - goal) ** 2, axis=1), kind="stable")
        pick = nearest[: min(int(warm), n_s)]
        rows = np.arange(pick.size)
        logits[rows] = 0.0
        j = 0
        for i, c in enumerate(space.categories):
            logits[rows, j + given[pick, i].astype(np.int64)] = float(warm_logit)
            j += c
        cont[rows] = given[pick, space.n_categorical :]
    size = n_s if chunk is None else max(1, int(chunk))
    best_loss = np.full(n_s, np.inf)
    best_logits, best_cont = logits.copy(), cont.copy()
    disc_loss = np.full(n_s, np.inf)
    disc_cats = np.zeros((n_s, space.n_categorical))
    disc_cont = cont.copy()
    mean_hist = np.zeros(int(steps))
    least_hist = np.full(int(steps), np.inf)
    taus = [t1 * (t0 / t1) ** (1.0 - t / max(int(steps) - 1, 1)) for t in range(int(steps))]
    trace = np.zeros((int(steps), n_s, space.n_variables)) if paths else None
    for a in range(0, n_s, size):
        sl = slice(a, min(n_s, a + size))
        lg, ct = logits[sl], cont[sl]
        state = {"t": 0, "m": [np.zeros_like(lg), np.zeros_like(ct)],
                 "v": [np.zeros_like(lg), np.zeros_like(ct)]}  # fmt: skip
        for t, tau in enumerate(taus):
            z = lg + rng.gumbel(size=lg.shape)
            probs = np.empty_like(lg)
            j = 0
            for c in space.categories:
                probs[:, j : j + c] = gumbel_softmax(z[:, j : j + c], tau)
                j += c
            inputs = space._inputs(probs, ct)
            out, cache = net.forward(inputs, keep=True)
            gap = out.astype(float) - goal_n
            loss = np.mean(gap * gap, axis=1)
            dy = ((2.0 / d) * gap).astype(net.dtype)
            dx = net.backward(cache, dy, inputs=True)[2].astype(float)
            g_cont = dx[:, space.n_inputs - n_c :]
            if n_c and penalty:
                over = np.abs(ct - mu) - half
                loss = loss + penalty * np.sum(np.maximum(over, 0.0), axis=1)
                g_cont = g_cont + penalty * np.sign(ct - mu) * (over > 0.0)
            # through the softmax of each variable: dl_j = s_j (ds_j - Σ_k s_k ds_k) / τ
            dp = space._probability_gradient(dx)
            g_log = np.empty_like(lg)
            j = 0
            for c in space.categories:
                s, g = probs[:, j : j + c], dp[:, j : j + c]
                g_log[:, j : j + c] = s * (g - np.sum(s * g, axis=1, keepdims=True)) / tau
                j += c
            better = loss < best_loss[sl]
            if np.any(better):
                rows = np.flatnonzero(better) + a
                best_loss[rows] = loss[better]
                best_logits[rows] = lg[better]
                best_cont[rows] = ct[better]
            if discrete:
                cats = space._argmax(lg)
                pred = net(space.encode(np.column_stack([cats, ct]))).astype(float)
                dl = np.mean((pred - goal) ** 2, axis=1)
                if n_c and penalty:
                    dl += penalty * np.sum(np.maximum(np.abs(ct - mu) - half, 0.0), axis=1)
                better = dl < disc_loss[sl]
                if np.any(better):
                    rows = np.flatnonzero(better) + a
                    disc_loss[rows] = dl[better]
                    disc_cats[rows] = cats[better]
                    disc_cont[rows] = ct[better]
            mean_hist[t] += float(np.sum(loss))
            least_hist[t] = min(least_hist[t], float(loss.min()))
            if paths:
                trace[t, sl, : space.n_categorical] = _expected(space, probs)
                trace[t, sl, space.n_categorical :] = ct
            _adam([lg, ct], [g_log, g_cont], state, float(learning_rate))
            if n_c:
                np.clip(ct, lo, hi, out=ct)
        logits[sl], cont[sl] = lg, ct
    # candidates: the best and the last iterate of each start, discretized (and the best
    # discrete design of each start)
    cats = [space._argmax(best_logits), space._argmax(logits)]
    conts = [best_cont, cont]
    if discrete:
        cats.append(disc_cats)
        conts.append(disc_cont)
    cats = np.vstack(cats)
    conts = _rounded(np.vstack(conts), space, grid)
    cand = np.column_stack([cats, conts]) if n_c else cats
    pred = net(space.encode(cand)).astype(float)
    loss = np.mean((pred - goal) ** 2, axis=1)
    order = np.argsort(loss, kind="stable")
    keys = cand if equivalent is None else np.asarray(equivalent(cand), dtype=float)
    if n_c and grid is None:
        keys = keys.copy()
        scale = tolerance * (hi - lo)
        keys[:, space.n_categorical :] = np.round(keys[:, space.n_categorical :] / scale)
    # the best member of each class: the first of its keys in the order of the losses
    first = np.unique(keys[order], axis=0, return_index=True)[1]
    pool = order[np.sort(first)]
    keep = pool[: int(top)]
    history = {"temperature": taus, "mean_loss": (mean_hist / n_s).tolist(),
               "least_loss": least_hist.tolist(),
               "time_s": round(time.perf_counter() - clock, 3)}  # fmt: skip
    return Inversion(cand[keep], loss[keep], surrogate.unscale(pred[keep]),
                     np.asarray(target, dtype=float).reshape(-1), n_s, len(pool), history,
                     trace)  # fmt: skip


def _expected(space: DesignSpace, probs: np.ndarray) -> np.ndarray:
    """The relaxed categories: the probability of category 1 of a bit, the expected
    category of a variable of more."""
    out = np.empty((probs.shape[0], space.n_categorical))
    j = 0
    for i, c in enumerate(space.categories):
        out[:, i] = probs[:, j : j + c] @ np.arange(c)
        j += c
    return out
