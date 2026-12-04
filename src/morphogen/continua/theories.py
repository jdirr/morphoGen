"""The kinematics of generalized continua: the degrees of freedom of a material point, the
strain measures of each theory and their linear maps from the primary gradients.

A point carries the displacement ``u`` and ``n_g`` generalized degrees of freedom ``φ``
(none for the Cauchy continuum). The *primary gradients* of a point are ``∇u``, ``φ`` and
``∇φ``; the strain measures of every theory are linear in them, ``M = T G``
(:meth:`Theory.operator`), so that a quadratic energy ``½ M · D · M`` of the measures (the
moduli ``D`` of :mod:`morphogen.continua.elasticity`) is the quadratic form ``½ G · (Tᵀ D
T) · G`` of the primary gradients, the only one the finite elements need.

The theories, with the notation of Forest (2006, tables 2.1 to 2.3) and Eringen (1999):

``cauchy``
    no generalized degree of freedom; the strain ``ε = {u ⊗ ∇}``.
``cosserat`` (micropolar; Cosserat 1909, Eringen 1966)
    the microrotation ``Φ`` (three components; ``Φ₃`` in plane strain); the deformation
    ``e = u ⊗ ∇ + ε · Φ`` (``e_ij = u_i,j + ε_ijk Φ_k``, not symmetric) and the curvature
    ``κ = Φ ⊗ ∇`` (``κ_ij = Φ_i,j``).
``microstretch`` (Eringen 1990)
    the microrotation and a microdilatation ``ξ``: the deformation and curvature of the
    Cosserat continuum, ``ξ`` and its gradient ``∇ξ``.
``microstrain`` (Forest & Sievert 2006)
    a symmetric microdeformation ``χ`` (six components, the Voigt order 11, 22, 33, 23,
    31, 12; three in plane strain): the strain ``ε``, the relative strain ``e = ε - χ``
    and the gradient ``K = χ ⊗ ∇`` (``K_ijk = χ_ij,k``).
``micromorphic`` (Eringen & Suhubi 1964, Mindlin 1964)
    the full microdeformation ``χ`` (nine components, row by row; four in plane strain):
    ``ε``, the relative deformation ``e = u ⊗ ∇ - χ`` and ``K = χ ⊗ ∇``.
``scalar`` (Forest 2009, the micromorphic approach)
    one scalar micromorphic variable ``χ``: the strain, ``χ`` and ``∇χ`` (the micromorphic
    slip of :mod:`morphogen.continua.plasticity`).
``second_gradient`` (Mindlin 1964, form II; Toupin 1962)
    the strain and its gradient ``K = ε ⊗ ∇`` (``K_ijk = ε_ij,k``). The finite elements
    relax the gradient: a symmetric field ``ψ`` stands for the strain (the degrees of
    freedom of the microstrain continuum), ``K = ψ ⊗ ∇``, and ``ψ = ε`` is enforced by a
    penalty on ``e = ε - ψ`` (the micromorphic approach of Forest 2009) or by Lagrange
    multipliers (:mod:`morphogen.continua.problem`).

``piezoelectric`` and ``flexoelectric`` (:func:`electric_theory`; Tagantsev 1986, Maranganti,
    Sharma & Sharma 2006)
    the Cauchy and second gradient theories with the electric potential ``V`` as one more
    generalized degree of freedom, and its gradient ``∇V = -E`` as one more measure,
    conjugate to the electric displacement ``D`` (:mod:`morphogen.continua.electric`).

Every measure is written in space with its full tensor components (``e`` 9, ``K`` 27...);
in plane strain (``dimension=2``) the displacement lies in the plane, the generalized
degrees of freedom are those that plane strain allows (:attr:`Theory.plane`) and nothing
depends on ``z``: the measures are those of space with these fields, the others zero.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

#: The permutation (Levi-Civita) symbol ε_ijk
LEVI_CIVITA = np.zeros((3, 3, 3))
for _i, _j, _k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    LEVI_CIVITA[_i, _j, _k] = 1.0
    LEVI_CIVITA[_i, _k, _j] = -1.0
#: The Voigt pairs of the six components of a symmetric tensor (11, 22, 33, 23, 31, 12)
VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))


def symmetric(voigt: np.ndarray) -> np.ndarray:
    """The symmetric tensors (..., 3, 3) of six components in the Voigt order (tensor
    components, not engineering shears)."""
    voigt = np.asarray(voigt, dtype=float)
    out = np.zeros((*voigt.shape[:-1], 3, 3))
    for k, (i, j) in enumerate(VOIGT):
        out[..., i, j] = voigt[..., k]
        out[..., j, i] = voigt[..., k]
    return out


def _sym(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + np.swapaxes(a, -1, -2))


def _cauchy(grad_u, phi, grad_phi):
    return {"strain": _sym(grad_u)}


def _cosserat(grad_u, phi, grad_phi):
    rot = phi[..., :3]
    e = grad_u + np.einsum("ijk,...k->...ij", LEVI_CIVITA, rot)
    return {"deformation": e, "curvature": grad_phi[..., :3, :]}


def _microstretch(grad_u, phi, grad_phi):
    out = _cosserat(grad_u, phi, grad_phi)
    out["microdilatation"] = phi[..., 3:4]
    out["microdilatation gradient"] = grad_phi[..., 3, :]
    return out


def _microstrain(grad_u, phi, grad_phi):
    eps = _sym(grad_u)
    chi = symmetric(phi[..., :6])
    k = np.zeros((*grad_phi.shape[:-2], 3, 3, 3))
    for a, (i, j) in enumerate(VOIGT):
        k[..., i, j, :] = grad_phi[..., a, :]
        k[..., j, i, :] = grad_phi[..., a, :]
    return {"strain": eps, "relative strain": eps - chi, "microstrain gradient": k}


def _micromorphic(grad_u, phi, grad_phi):
    chi = phi[..., :9].reshape(*phi.shape[:-1], 3, 3)
    k = grad_phi[..., :9, :].reshape(*grad_phi.shape[:-2], 3, 3, 3)
    return {"strain": _sym(grad_u), "relative deformation": grad_u - chi,
            "microdeformation gradient": k}  # fmt: skip


def _scalar(grad_u, phi, grad_phi):
    return {"strain": _sym(grad_u), "micromorphic variable": phi[..., :1],
            "micromorphic gradient": grad_phi[..., 0, :]}  # fmt: skip


def _second_gradient(grad_u, phi, grad_phi):
    out = _microstrain(grad_u, phi, grad_phi)
    return {"strain": out["strain"], "relative strain": out["relative strain"],
            "strain gradient": out["microstrain gradient"]}  # fmt: skip


@dataclass(frozen=True)
class Theory:
    """A kinematic theory (see the module): its generalized degrees of freedom in space
    (``dofs``) and those of plane strain (``plane``, indices into ``dofs``), the blocks of
    its measures (names and shapes, in space) and of their conjugate stresses."""

    name: str
    dofs: tuple[str, ...]
    plane: tuple[int, ...]
    blocks: tuple[tuple[str, tuple[int, ...]], ...]
    stresses: tuple[str, ...]
    _measures: Callable = field(repr=False, compare=False)

    def n_g(self, dimension: int = 3) -> int:
        """The generalized degrees of freedom of a point."""
        return len(self.dofs) if dimension == 3 else len(self.plane)

    def dof_names(self, dimension: int = 3) -> tuple[str, ...]:
        return self.dofs if dimension == 3 else tuple(self.dofs[k] for k in self.plane)

    def n_primary(self, dimension: int = 3) -> int:
        """The size of the primary gradients ``(∇u, φ, ∇φ)`` of a point."""
        d = dimension
        return d * d + (1 + d) * self.n_g(d)

    @property
    def n_measures(self) -> int:
        return int(sum(np.prod(shape) for _, shape in self.blocks))

    def slices(self) -> dict[str, slice]:
        """The slices of the blocks in a vector of measures (or of stresses)."""
        out, start = {}, 0
        for name, shape in self.blocks:
            size = int(np.prod(shape))
            out[name] = slice(start, start + size)
            start += size
        return out

    def unpack(self, values: np.ndarray, names=None) -> dict[str, np.ndarray]:
        """The blocks ``(..., *shape)`` of vectors of measures or stresses (..., n), named
        after the measures or, with ``names``, after other names (the stresses)."""
        values = np.asarray(values)
        labels = names or [name for name, _ in self.blocks]
        slices = self.slices()
        return {
            label: values[..., slices[name]].reshape(*values.shape[:-1], *shape)
            for label, (name, shape) in zip(labels, self.blocks, strict=True)
        }

    def split(self, primary: np.ndarray, dimension: int = 3):
        """``∇u`` (..., 3, 3), ``φ`` (..., n_g) and ``∇φ`` (..., n_g, 3) in space of
        primary gradients (..., n_primary) of a point of space or of plane strain."""
        primary = np.asarray(primary, dtype=float)
        lead = primary.shape[:-1]
        d = dimension
        g = self.n_g(d)
        if primary.shape[-1] != self.n_primary(d):
            raise ValueError(f"{self.name}: {self.n_primary(d)} primary gradients in "
                             f"dimension {d}, got {primary.shape[-1]}")  # fmt: skip
        n3 = len(self.dofs)
        grad_u = np.zeros((*lead, 3, 3))
        grad_u[..., :d, :d] = primary[..., : d * d].reshape(*lead, d, d)
        phi = np.zeros((*lead, n3))
        grad_phi = np.zeros((*lead, n3, 3))
        kept = list(range(n3)) if d == 3 else list(self.plane)
        phi[..., kept] = primary[..., d * d : d * d + g]
        grad_phi[..., kept, :d] = primary[..., d * d + g :].reshape(*lead, g, d)
        return grad_u, phi, grad_phi

    def measures(self, primary: np.ndarray, dimension: int = 3) -> np.ndarray:
        """The measures (..., n_measures) of primary gradients (..., n_primary)."""
        blocks = self._measures(*self.split(primary, dimension))
        lead = np.asarray(primary).shape[:-1]
        return np.concatenate([blocks[name].reshape(*lead, -1) for name, _ in self.blocks],
                              axis=-1)  # fmt: skip

    def operator(self, dimension: int = 3) -> np.ndarray:
        """The matrix ``T`` (n_measures x n_primary) of ``M = T G``."""
        eye = np.eye(self.n_primary(dimension))
        return self.measures(eye, dimension).T

    def primary(self, grad_u=None, phi=None, grad_phi=None, dimension: int = 3) -> np.ndarray:
        """The vector of primary gradients of a point from ``∇u`` (d x d), ``φ`` and
        ``∇φ`` (n_g x d) of its dimension (missing: zero)."""
        d = dimension
        g = self.n_g(d)
        out = np.zeros(self.n_primary(d))
        if grad_u is not None:
            out[: d * d] = np.asarray(grad_u, dtype=float)[:d, :d].ravel()
        if phi is not None and g:
            out[d * d : d * d + g] = np.asarray(phi, dtype=float).ravel()
        if grad_phi is not None and g:
            out[d * d + g :] = np.asarray(grad_phi, dtype=float).reshape(g, d).ravel()
        return out


_E = (("deformation", (3, 3)), ("curvature", (3, 3)))
THEORIES: dict[str, Theory] = {
    "cauchy": Theory("cauchy", (), (), (("strain", (3, 3)),), ("stress",), _cauchy),
    "cosserat": Theory("cosserat", ("Phi1", "Phi2", "Phi3"), (2,), _E,
                       ("stress", "couple stress"), _cosserat),
    "microstretch": Theory("microstretch", ("Phi1", "Phi2", "Phi3", "xi"), (2, 3),
                           (*_E, ("microdilatation", (1,)), ("microdilatation gradient", (3,))),
                           ("stress", "couple stress", "microstretch stress",
                            "microstretch vector"), _microstretch),
    "microstrain": Theory("microstrain", ("chi11", "chi22", "chi33", "chi23", "chi31", "chi12"),
                          (0, 1, 5), (("strain", (3, 3)), ("relative strain", (3, 3)),
                                      ("microstrain gradient", (3, 3, 3))),
                          ("stress", "relative stress", "double stress"), _microstrain),
    "micromorphic": Theory("micromorphic", tuple(f"chi{i}{j}" for i in (1, 2, 3)
                                                 for j in (1, 2, 3)), (0, 1, 3, 4),
                           (("strain", (3, 3)), ("relative deformation", (3, 3)),
                            ("microdeformation gradient", (3, 3, 3))),
                           ("stress", "relative stress", "double stress"), _micromorphic),
    "scalar": Theory("scalar", ("chi",), (0,), (("strain", (3, 3)), ("micromorphic variable", (1,)),
                                                ("micromorphic gradient", (3,))),
                     ("stress", "generalized stress", "generalized stress vector"), _scalar),
    "second_gradient": Theory("second_gradient", ("psi11", "psi22", "psi33", "psi23", "psi31",
                                                  "psi12"), (0, 1, 5),
                              (("strain", (3, 3)), ("relative strain", (3, 3)),
                               ("strain gradient", (3, 3, 3))),
                              ("stress", "relative stress", "double stress"), _second_gradient),
}  # fmt: skip


def theory(name) -> Theory:
    """The theory of a name (or a :class:`Theory`, returned as it is)."""
    if isinstance(name, Theory):
        return name
    key = str(name).lower().replace("-", "_").replace(" ", "_")
    aliases = {"micropolar": "cosserat", "classical": "cauchy", "strain_gradient":
               "second_gradient", "gradient": "second_gradient"}  # fmt: skip
    key = aliases.get(key, key)
    if key not in THEORIES:
        raise ValueError(f"unknown theory {name!r}: one of {sorted(THEORIES)}")
    return THEORIES[key]


def _with_potential(measures: Callable, index: int) -> Callable:
    def out(grad_u, phi, grad_phi):
        blocks = measures(grad_u, phi, grad_phi)
        blocks["potential gradient"] = grad_phi[..., index, :]
        return blocks

    return out


def electric_theory(base, name: str | None = None) -> Theory:
    """The electromechanical counterpart of a theory: its degrees of freedom and the
    electric potential ``V`` (the last generalized degree of freedom, in space and in plane
    strain), its measures and ``∇V = -E`` (``potential gradient``), whose conjugate stress
    is the electric displacement ``D``."""
    b = theory(base)
    n3 = len(b.dofs)
    return Theory(name or f"{b.name}_electric", (*b.dofs, "V"), (*b.plane, n3),
                  (*b.blocks, ("potential gradient", (3,))),
                  (*b.stresses, "electric displacement"),
                  _with_potential(b._measures, n3))  # fmt: skip


THEORIES["piezoelectric"] = electric_theory("cauchy", "piezoelectric")
THEORIES["flexoelectric"] = electric_theory("second_gradient", "flexoelectric")


__all__ = ["LEVI_CIVITA", "THEORIES", "VOIGT", "Theory", "electric_theory", "symmetric", "theory"]
