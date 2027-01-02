"""The soft and the stiff modes of a stiffness: the strains that a material meets with a stress
parallel to them (theory.md §501).

**Modes.** A stiffness ``C`` has six strains ``e_i`` (Kelvin 1856; Mehrabadi and Cowin 1990),
orthogonal to one another and of unit norm (``e : e = 1``), which it answers with the
parallel stresses ``C : e_i = λ_i e_i``: with the components weighted as Mandel's notation does
(``√2`` on the shears), they are the eigenvectors of a symmetric 6 x 6 matrix, and the moduli
``λ_i`` its eigenvalues. Unlike the moduli along the axes they depend on no choice of axes. An
isotropic material has one mode of volume (``λ = 3 K``) and five of shear (``2 G``).

**Extremal materials.** A material whose modes are some very soft and the others stiff is
*extremal* (Milton and Cherkaev 1995), named by the number of its soft modes: unimode, bimode,
trimode, quadramode and pentamode (five: it bears a single stress, as a fluid does the
pressure). A mode is soft here when its modulus is below a threshold times the largest one.

**Energies.** Under a stress ``σ`` the mode ``i`` stores ``(σ : e_i)² / 2 λ_i``: its share of
the energy (:meth:`ElasticModes.shares`) says which mode makes the material compliant under a
load. :meth:`ElasticModes.ratios` compares another stiffness with this one, mode by mode: an
estimate with the truth, say.

Modes of equal moduli are defined together only (any rotation among them gives others); those
given are the nearest to the volume change, the stretches along the axes and the shears of
their planes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from morphogen.homogenization.directional import (
    _PAIRS2,
    _PAIRS3,
    NOTATIONS,
    _tensor4_to_mandel,
    _weights,
)

#: The names of the extremal materials, by the number of their soft modes
EXTREMAL = ("nullmode", "unimode", "bimode", "trimode", "quadramode", "pentamode", "soft")
#: The modulus below which a mode is soft, relative to the largest
SOFT = 0.05
#: The relative gap below which two moduli are equal
DEGENERATE = 1e-6


def _references(size: int) -> np.ndarray:
    """The strains from which the modes of equal moduli are chosen (Mandel components)."""
    if size == 3:
        rows = [(1, 1, 0), (1, -1, 0), (0, 0, 1)]
    else:
        rows = [(1, 1, 1, 0, 0, 0), (-1, -1, 2, 0, 0, 0), (1, -1, 0, 0, 0, 0),
                (0, 0, 0, 1, 0, 0), (0, 0, 0, 0, 1, 0), (0, 0, 0, 0, 0, 1)]  # fmt: skip
    r = np.array(rows, dtype=float)
    return r / np.linalg.norm(r, axis=1)[:, None]


def _mandel(source, notation: str) -> np.ndarray:
    """The stiffness of a source as a symmetric matrix of Mandel components."""
    for name in ("stiffness", "tensor"):
        if isinstance(source, dict) and name in source:
            source = source[name]
        elif not isinstance(source, np.ndarray) and hasattr(source, name):
            source = getattr(source, name)
    c = np.asarray(source, dtype=float)
    if c.shape == (3, 3, 3, 3):
        c = _tensor4_to_mandel(c)
    elif c.shape in ((6, 6), (3, 3)):
        if notation not in NOTATIONS:
            raise ValueError(f"notation: one of {NOTATIONS}")
        if notation == "voigt":
            w = _weights(len(c))
            c = w[:, None] * c * w[None, :]
    else:
        raise ValueError(
            f"modes: a stiffness of 6 x 6 (3 x 3 in a plane) or 3 x 3 x 3 x 3, got {c.shape}"
        )
    if not np.all(np.isfinite(c)):
        raise ValueError("modes: finite values")
    return 0.5 * (c + c.T)


@dataclass(frozen=True)
class ElasticModes:
    """The modes of a stiffness (see the module), from the softest to the stiffest: their
    ``moduli`` and their strains as ``vectors`` (rows, in Mandel's notation: 11 22 33 √2·23
    √2·31 √2·12, or 11 22 √2·12 in a plane)."""

    moduli: np.ndarray
    vectors: np.ndarray

    def __len__(self) -> int:
        return len(self.moduli)

    @property
    def dimension(self) -> int:
        return 3 if len(self.moduli) == 6 else 2

    @property
    def strains(self) -> np.ndarray:
        """The strains of the modes as symmetric tensors of unit norm (modes x d x d)."""
        d = self.dimension
        out = np.zeros((len(self), d, d))
        w = _weights(len(self))
        for k, (i, j) in enumerate(_PAIRS3 if d == 3 else _PAIRS2):
            out[:, i, j] = out[:, j, i] = self.vectors[:, k] / w[k]
        return out

    @property
    def principal(self) -> np.ndarray:
        """The principal strains of each mode, the largest first (modes x d)."""
        return np.linalg.eigvalsh(self.strains)[:, ::-1]

    @property
    def volumetric(self) -> np.ndarray:
        """The share of each mode that is a change of volume (of area in a plane): 1 for an
        equal strain in every direction, 0 for a shear."""
        return np.trace(self.strains, axis1=1, axis2=2) ** 2 / self.dimension

    def soft(self, threshold: float = SOFT) -> np.ndarray:
        """Which modes are soft: moduli below ``threshold`` times the largest."""
        return self.moduli < float(threshold) * self.moduli[-1]

    def extremal(self, threshold: float = SOFT) -> str:
        """The name of the material by its number of soft modes (:data:`EXTREMAL`)."""
        return EXTREMAL[int(self.soft(threshold).sum())]

    @property
    def contrast(self) -> float:
        """The modulus of the stiffest mode over that of the softest."""
        low = float(self.moduli[0])
        return float(self.moduli[-1]) / low if low > 0 else float("inf")

    def character(self, k: int) -> str:
        """What the mode ``k`` is: ``volume``, ``shear`` (two opposite principal strains),
        ``stretch`` (one strain and its even contraction across), or ``mixed``."""
        share = float(self.volumetric[k])
        if share > 0.95:
            return "volume"
        if share > 0.05:
            return "mixed"
        if self.dimension == 2:
            return "shear"
        p = self.principal[k]
        if abs(p[1]) < 0.1:
            return "shear"
        return "stretch" if min(abs(p[1] - p[0]), abs(p[1] - p[2])) < 0.2 else "mixed"

    def _components(self, tensor) -> np.ndarray:
        """The Mandel components of a symmetric tensor, or of the true (not engineering)
        components in the Voigt order."""
        t = np.asarray(tensor, dtype=float)
        d, w = self.dimension, _weights(len(self))
        if t.shape == (d, d):
            t = np.array([t[i, j] for i, j in (_PAIRS3 if d == 3 else _PAIRS2)])
        if t.shape != (len(self),):
            raise ValueError("a symmetric tensor, or its components in the Voigt order")
        return w * t

    def shares(self, stress) -> np.ndarray:
        """The share of each mode in the elastic energy under a ``stress`` (a symmetric
        tensor, or its components 11 22 33 23 31 12)."""
        s = self.vectors @ self._components(stress)
        top = self.moduli[-1]
        floor = 1e-12 * top
        if np.any((np.abs(s) > 1e-9 * np.abs(s).max()) & (self.moduli <= floor)):
            raise ValueError("shares: a mode of no stiffness does not bear this stress")
        w = np.where(self.moduli > floor, s**2 / np.maximum(self.moduli, floor), 0.0)
        return w / w.sum()

    def ratios(self, stiffness, *, notation: str = "voigt") -> np.ndarray:
        """Another stiffness over this one along each mode, ``e_i : C' : e_i / λ_i`` (infinite
        along a mode of no stiffness that the other resists)."""
        other = _mandel(stiffness, notation)
        if len(other) != len(self):
            raise ValueError("ratios: a stiffness of the same dimension")
        values = np.einsum("ki,ij,kj->k", self.vectors, other, self.vectors)
        with np.errstate(divide="ignore", invalid="ignore"):
            return values / self.moduli

    def summary(self, threshold: float = SOFT) -> dict:
        """The moduli, the kind of each mode and its volume share, the contrast and the name of
        the material."""
        return {
            "moduli": [float(v) for v in self.moduli],
            "characters": [self.character(k) for k in range(len(self))],
            "volumetric": [float(v) for v in self.volumetric],
            "strains": self.strains.tolist(),
            "contrast": self.contrast,
            "soft_modes": int(self.soft(threshold).sum()),
            "extremal": self.extremal(threshold),
        }


def elastic_modes(source, *, notation: str = "voigt") -> ElasticModes:
    """The modes of a stiffness (see the module): 6 x 6 in morphoGen's Voigt order with
    engineering shears (3 x 3 in a plane), or in Mandel's ``notation``; the 3 x 3 x 3 x 3
    tensor; or a result that holds one (its ``stiffness`` or ``tensor``). A mode may have no
    stiffness (a mechanism)."""
    c = _mandel(source, notation)
    values, vectors = np.linalg.eigh(c)
    top = float(np.abs(values).max())
    if not top > 0 or values[0] < -1e-8 * top:
        raise ValueError("modes: a stiffness without a negative modulus (a stable material)")
    values = np.maximum(values, 0.0)
    rows, k = np.empty_like(vectors), 0
    while k < len(values):
        last = k + 1
        while last < len(values) and values[last] - values[last - 1] <= DEGENERATE * top:
            last += 1
        rows[k:last] = _chosen(vectors[:, k:last])
        k = last
    return ElasticModes(values, rows)


def _chosen(basis) -> np.ndarray:
    """An orthonormal basis (rows) of the space of ``basis`` (columns): its directions nearest
    to the reference strains, the nearest first, then in the order of these."""
    project = basis @ basis.T
    out = []
    left = project @ _references(len(basis)).T  # the projections of the references
    for _ in range(basis.shape[1]):
        size = np.linalg.norm(left, axis=0)
        best = int(np.argmax(size > size.max() - 1e-6))
        v = left[:, best] / size[best]
        out.append(v)
        left = left - v[:, None] * (v @ left)[None]
    return np.array(out)


__all__ = ["DEGENERATE", "EXTREMAL", "SOFT", "ElasticModes", "elastic_modes"]
