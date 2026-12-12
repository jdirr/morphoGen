"""The materials of the layers of shells and of the plies of panels, in their own axes.

A layer is orthotropic in its axes (1 along the fibres, 2 across them in the plane of the
layer, 3 through its thickness: :class:`Orthotropic`, nine engineering constants), or of
any anisotropy (:class:`Anisotropic`: a 6 x 6 stiffness, such as the effective stiffness
of an architected cell that :func:`~morphogen.homogenization.apparent.homogenize`
computes). Stiffness matrices use the Voigt order ``(11, 22, 33, 23, 31, 12)`` with
engineering shear strains, as everywhere in morphoGen. Each material gives

* its stiffness ``C`` (:meth:`Orthotropic.stiffness`) and its expansion (a strain per
  unit change of temperature, Voigt);
* the reduced stiffness ``Q`` of plane stress (``σ33 = σ23 = σ31 = 0``, in the order 11,
  22, 12) and the transverse shear ``G`` relating ``(τ13, τ23)`` to ``(γ13, γ23)`` (the
  inverse of the block of the compliance), those of the plies of a laminated plate.

:func:`material` turns other descriptions into one of these: a morphoGen
:class:`~morphogen.homogenization.materials.Material` (isotropic, or a crystal with its
stiffness), a 6 x 6 array, or any object with the attributes of a ply (``E1``, ``E2``,
``G12``, ``nu12``, ``G13``, ``G23``: transversely isotropic about its fibres, ``ν23 = E2 /
(2 G23) - 1``).

:func:`bond` turns stiffness matrices by rotations (Bond's matrices): a material whose
axes are the columns of ``R`` (in the axes of the structure) has the stiffness ``M C Mᵀ``
there, ``M`` the matrix of the rotation of the stresses in Voigt's notation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Anisotropic", "Layer", "Orthotropic", "bond", "material", "plane_rotation"]

#: The index pairs of the Voigt components (11, 22, 33, 23, 31, 12)
VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))
#: The Voigt components of plane stress (11, 22, 12) and the others (33, 23, 31)
_PLANE = [0, 1, 5]
_OUT = [2, 3, 4]


def bond(rotation) -> np.ndarray:
    """The matrices ``M`` (Voigt, ``(..., 6, 6)``) that turn stresses from the axes of a
    material to those of the structure, the axes of the material the columns of each
    ``rotation`` (``(..., 3, 3)``): ``σ = M σ'``; the stiffness turns as ``C = M C' Mᵀ``."""
    r = np.asarray(rotation, dtype=float)
    out = np.empty((*r.shape[:-2], 6, 6))
    for a, (i, j) in enumerate(VOIGT):
        for b, (k, l) in enumerate(VOIGT):
            value = r[..., i, k] * r[..., j, l]
            if k != l:
                value = value + r[..., i, l] * r[..., j, k]
            out[..., a, b] = value
    return out


def _check_stiffness(c: np.ndarray, name: str) -> np.ndarray:
    c = np.asarray(c, dtype=float)
    if c.shape != (6, 6) or not np.all(np.isfinite(c)):
        raise ValueError(f"{name}: a finite 6 x 6 stiffness (Voigt 11, 22, 33, 23, 31, 12)")
    c = 0.5 * (c + c.T)
    if np.linalg.eigvalsh(c).min() <= 1e-12 * np.abs(c).max():
        raise ValueError(f"{name}: the stiffness must be positive definite")
    return c


class _Base:
    """What every material of a layer gives: its stiffness, expansion and density."""

    density: float
    name: str

    def stiffness(self) -> np.ndarray:  # pragma: no cover - overridden
        raise NotImplementedError

    def expansion_vector(self) -> np.ndarray:  # pragma: no cover - overridden
        raise NotImplementedError

    def compliance(self) -> np.ndarray:
        """The 6 x 6 compliance (Voigt, engineering shears)."""
        return np.linalg.inv(self.stiffness())

    def reduced(self) -> np.ndarray:
        """The reduced stiffness of plane stress ``Q`` (3 x 3, the order 11, 22, 12):
        ``σ33 = σ23 = σ31 = 0`` condensed out of the stiffness."""
        c = self.stiffness()
        cpp = c[np.ix_(_PLANE, _PLANE)]
        cpn = c[np.ix_(_PLANE, _OUT)]
        cnn = c[np.ix_(_OUT, _OUT)]
        q = cpp - cpn @ np.linalg.solve(cnn, cpn.T)
        return 0.5 * (q + q.T)

    def shear(self) -> np.ndarray:
        """The transverse shear stiffness ``[[G13, G1323], [G1323, G23]]`` relating
        ``(τ13, τ23)`` to ``(γ13, γ23)``: the inverse of the block of the compliance."""
        s = self.compliance()
        block = np.array([[s[4, 4], s[4, 3]], [s[3, 4], s[3, 3]]])
        return np.linalg.inv(block)

    def plane_expansion(self) -> np.ndarray:
        """The expansion of plane stress ``(α11, α22, α12)`` (engineering shear)."""
        return self.expansion_vector()[_PLANE]

    def young_reference(self) -> float:
        """The largest Young's modulus of the material along its axes (the scale of the
        penalties of the supports of a shell)."""
        s = self.compliance()
        return float(1.0 / np.min(np.diag(s)[:3]))


@dataclass(frozen=True)
class Orthotropic(_Base):
    """An orthotropic material in its axes (1 along the fibres, 2 across them in the
    plane of the layer, 3 through its thickness): Young's moduli ``E1``, ``E2``, ``E3``,
    shear moduli ``G12``, ``G13``, ``G23``, Poisson's ratios ``nu12``, ``nu13``, ``nu23``
    (``ν_ij = -ε_j / ε_i`` under a stress along ``i``), its ``density`` and its thermal
    expansion along its axes ``expansion`` (one value or three)."""

    E1: float
    E2: float
    E3: float
    G12: float
    G13: float
    G23: float
    nu12: float
    nu13: float
    nu23: float
    density: float = 0.0
    expansion: tuple = (0.0, 0.0, 0.0)
    name: str = "orthotropic"

    def __post_init__(self) -> None:
        for key in ("E1", "E2", "E3", "G12", "G13", "G23"):
            value = float(getattr(self, key))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{self.name}: {key} must be positive")
            object.__setattr__(self, key, value)
        for key in ("nu12", "nu13", "nu23", "density"):
            object.__setattr__(self, key, float(getattr(self, key)))
        if self.density < 0.0:
            raise ValueError(f"{self.name}: density must not be negative")
        alpha = np.broadcast_to(np.asarray(self.expansion, dtype=float), (3,))
        object.__setattr__(self, "expansion", tuple(float(v) for v in alpha))
        _check_stiffness(np.linalg.inv(self._compliance()), self.name)

    @classmethod
    def isotropic(cls, young: float, poisson: float, *, density: float = 0.0,
                  expansion: float = 0.0, name: str = "isotropic") -> Orthotropic:  # fmt: skip
        """An isotropic material of Young's modulus ``young`` and Poisson's ratio
        ``poisson``."""
        g = young / (2.0 * (1.0 + poisson))
        return cls(young, young, young, g, g, g, poisson, poisson, poisson, density,
                   (expansion,) * 3, name)  # fmt: skip

    @classmethod
    def transversely_isotropic(cls, E1: float, E2: float, G12: float, nu12: float, *,
                               nu23: float | None = None, G23: float | None = None,
                               density: float = 0.0, expansion=(0.0, 0.0),
                               name: str = "transversely isotropic") -> Orthotropic:  # fmt: skip
        """A material transversely isotropic about its axis 1 (a unidirectional composite):
        ``E3 = E2``, ``G13 = G12``, ``ν13 = ν12``, and ``G23 = E2 / (2 (1 + ν23))`` from
        ``nu23`` or the reverse from ``G23``. ``expansion``: along and across the fibres."""
        if (nu23 is None) == (G23 is None):
            raise ValueError("transversely_isotropic: nu23 or G23, one of them")
        if G23 is None:
            G23 = E2 / (2.0 * (1.0 + float(nu23)))
        else:
            nu23 = E2 / (2.0 * float(G23)) - 1.0
        a1, a2 = (float(v) for v in np.broadcast_to(np.asarray(expansion, dtype=float), (2,)))
        return cls(E1, E2, E2, G12, G12, G23, nu12, nu12, nu23, density, (a1, a2, a2), name)

    def _compliance(self) -> np.ndarray:
        s = np.zeros((6, 6))
        s[0, 0], s[1, 1], s[2, 2] = 1.0 / self.E1, 1.0 / self.E2, 1.0 / self.E3
        s[0, 1] = s[1, 0] = -self.nu12 / self.E1
        s[0, 2] = s[2, 0] = -self.nu13 / self.E1
        s[1, 2] = s[2, 1] = -self.nu23 / self.E2
        s[3, 3], s[4, 4], s[5, 5] = 1.0 / self.G23, 1.0 / self.G13, 1.0 / self.G12
        return s

    def compliance(self) -> np.ndarray:
        return self._compliance()

    def stiffness(self) -> np.ndarray:
        c = np.linalg.inv(self._compliance())
        return 0.5 * (c + c.T)

    def expansion_vector(self) -> np.ndarray:
        return np.array([*self.expansion, 0.0, 0.0, 0.0])

    def young_reference(self) -> float:
        return max(self.E1, self.E2, self.E3)


@dataclass(frozen=True, eq=False)
class Anisotropic(_Base):
    """A material of any anisotropy: its 6 x 6 ``matrix`` of stiffness in its own axes
    (Voigt 11, 22, 33, 23, 31, 12, engineering shears), its ``density`` and its expansion
    (``expansion``: one value, three along its axes, or six Voigt components). The
    effective stiffness of a periodic cell (``homogenize(...)["tensor"]``) is one."""

    matrix: np.ndarray = field(repr=False)
    density: float = 0.0
    expansion: tuple = (0.0,) * 6
    name: str = "anisotropic"

    def __post_init__(self) -> None:
        object.__setattr__(self, "matrix", _check_stiffness(self.matrix, self.name))
        object.__setattr__(self, "density", float(self.density))
        alpha = np.asarray(self.expansion, dtype=float).reshape(-1)
        if alpha.size == 1:
            alpha = np.array([alpha[0]] * 3 + [0.0] * 3)
        elif alpha.size == 3:
            alpha = np.concatenate([alpha, np.zeros(3)])
        elif alpha.size != 6:
            raise ValueError(f"{self.name}: expansion of one, three or six components")
        object.__setattr__(self, "expansion", tuple(float(v) for v in alpha))

    def stiffness(self) -> np.ndarray:
        return np.array(self.matrix, dtype=float)

    def expansion_vector(self) -> np.ndarray:
        return np.asarray(self.expansion, dtype=float)


def material(value) -> _Base:
    """A material of a layer from what describes it (see the module): an
    :class:`Orthotropic` or :class:`Anisotropic` as it is, a morphoGen ``Material``, a 6 x 6
    stiffness, or an object with the attributes of a ply (``E1``, ``E2``, ``G12``,
    ``nu12``, ``G13``, ``G23``, optionally ``density``, ``alpha1`` and ``alpha2``)."""
    if isinstance(value, _Base):
        return value
    if all(hasattr(value, key) for key in ("E1", "E2", "G12", "nu12", "G13", "G23")):
        e2, g23 = float(value.E2), float(value.G23)
        nu23 = min(max(e2 / (2.0 * g23) - 1.0, -0.99), 0.99)
        alpha = (float(getattr(value, "alpha1", 0.0)), float(getattr(value, "alpha2", 0.0)))
        return Orthotropic(float(value.E1), e2, e2, float(value.G12), float(value.G13),
                           g23, float(value.nu12), float(value.nu12), nu23,
                           float(getattr(value, "density", 0.0) or 0.0),
                           (alpha[0], alpha[1], alpha[1]),
                           str(getattr(value, "name", "ply")))  # fmt: skip
    if hasattr(value, "young") or hasattr(value, "stiffness"):  # a morphoGen Material
        density = float(getattr(value, "density", None) or 0.0)
        stiffness = getattr(value, "stiffness", None)
        expansion = getattr(value, "expansion", None)
        if stiffness is not None and not callable(stiffness):
            alpha = 0.0 if expansion is None else expansion
            alpha = np.asarray(alpha, dtype=float)
            if alpha.shape == (3, 3):
                alpha = np.array([alpha[0, 0], alpha[1, 1], alpha[2, 2], 2 * alpha[1, 2],
                                  2 * alpha[2, 0], 2 * alpha[0, 1]])  # fmt: skip
            return Anisotropic(np.asarray(stiffness, dtype=float), density,
                               tuple(np.atleast_1d(alpha)))  # fmt: skip
        young, poisson = getattr(value, "young", None), getattr(value, "poisson", None)
        if young is None or poisson is None:
            raise ValueError("material: an elastic material (young and poisson, or stiffness)")
        alpha = float(np.mean(np.atleast_1d(0.0 if expansion is None else expansion)))
        return Orthotropic.isotropic(float(young), float(poisson), density=density,
                                     expansion=alpha)  # fmt: skip
    array = np.asarray(value, dtype=float)
    if array.shape == (6, 6):
        return Anisotropic(array)
    raise ValueError("material: an Orthotropic or Anisotropic material, a morphoGen Material, "
                     "a 6 x 6 stiffness or a ply (E1, E2, G12, nu12, G13, G23)")  # fmt: skip


@dataclass(frozen=True, eq=False)
class Layer:
    """A layer of a shell or a ply of a laminated plate: its ``material`` (anything
    :func:`material` takes), its ``thickness`` and the ``angle`` (degrees) of its axis 1
    from the reference direction of the structure, about the normal: numbers, functions
    of the points or fields (:mod:`morphogen.shells.paths`), so that both may vary over
    the panel or the shell (tow-steered plies, tows sheared or spread)."""

    material: object
    thickness: object = 1.0
    angle: object = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "material", material(self.material))
        for key in ("thickness", "angle"):
            value = getattr(self, key)
            if not callable(value):
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError(f"Layer: a finite {key}")
                object.__setattr__(self, key, value)
        if not callable(self.thickness) and not self.thickness > 0.0:
            raise ValueError("Layer: a positive thickness")


def plane_rotation(angle) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The transformations, for plies turned by ``angle`` (degrees, any shape) about the
    normal, of the stresses ``(11, 22, 12)`` (``σ = T σ'``), of the engineering strains
    (``ε = T_ε ε'``) and of the transverse shear vectors (``τ = R τ'``): arrays ``(..., 3,
    3)``, ``(..., 3, 3)`` and ``(..., 2, 2)``."""
    t = np.radians(np.asarray(angle, dtype=float))
    c, s = np.cos(t), np.sin(t)
    stress = np.stack([np.stack([c * c, s * s, -2 * s * c], -1),
                       np.stack([s * s, c * c, 2 * s * c], -1),
                       np.stack([s * c, -s * c, c * c - s * s], -1)], -2)  # fmt: skip
    strain = np.stack([np.stack([c * c, s * s, -s * c], -1),
                       np.stack([s * s, c * c, s * c], -1),
                       np.stack([2 * s * c, -2 * s * c, c * c - s * s], -1)], -2)  # fmt: skip
    vector = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    return stress, strain, vector
