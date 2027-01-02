"""The stiffness of a porous architecture for any solid, from one solution or two.

Effective stiffnesses are computed for a solid of a Young's modulus and a Poisson's ratio. The
modulus is a factor. The ratio is not, but what it changes is known, exactly in the plane and
between two close bounds in space: the same solutions serve every solid of a library.

**In the plane** (Cherkaev, Lurie & Milton 1992). Let ``E'`` and ``ν'`` be the constants of the
solid in its plane: its own in plane stress, ``E/(1-ν²)`` and ``ν/(1-ν)`` in plane strain. The
stresses of a porous medium under given mean stresses do not depend on them, and its compliance
moves with that of the solid::

    S*(E', ν'₁) = S*(E', ν'₀) + (ν'₁ - ν'₀)/E' J,    J = [[0, -1, 0], [-1, 0, 0], [0, 0, 2]]

(Voigt order 11, 22, 12, engineering shears). The Young's moduli of the cell, along any
direction, do not depend on the ratio of its solid; its own ratios and its shear moduli do. Several
solids obey the same law when their compliances all move by the same ``t J``: a mixture of two
depends on two numbers and a factor, not on four, as the interfaces of Dundurs (1969).
:func:`change_solid` does it. :func:`prism_stiffness` adds the third direction: the whole 6 x 6
stiffness of a prismatic porous cell (a honeycomb, an extruded section) from that of its plane and
from its conductivity.

**In space** there is no such law, but two solutions, for the ratios ``ν₀ < ν₁``, leave little
room (:class:`AnySolid`). Let ``r = G/K``, ``g(r) = G S*`` and ``p`` the pressures in the solid.
``g`` is analytic outside the negative axis and the imaginary part of its quadratic forms has the
sign of that of ``r``: what the solid dissipates. Such functions (of Stieltjes, or of Pick) are
held by their values and slopes at a few points, the slope being the mean of the products of the
pressures, which each solution gives (Milton 1981; the multipoint approximants of Padé):

* the rational function with these two values and two slopes is **above** ``g`` for every ``r > 0``:
  a bound from below of the stiffness, and the estimate taken;
* that with the two values and the slope at ``ν₀`` is below ``g`` between them, and for ``ν < ν₀``:
  a bound from above. Beyond ``ν₁``, it is the tangent of ``C*/G``, concave in ``K/G`` (the energy
  at a given mean strain is the least of functions linear in ``K`` and ``G``: Hill 1963).

They hold in the order of the quadratic forms, for the exact fields; on voxels, to what the mesh
changes. From ``ν = 0`` and 0.4, the estimate is within 0.3 % between them and 0.7 % at 0.45 on a
gyroid, a Schwarz surface and random pores. Without the pressures (stiffnesses that were measured,
or come from another program), the chord of ``g``, which is concave, and that of ``C*/G`` bound the
stiffness from above and from below between the two ratios; the first is the estimate, within 2 % on
the same cells.

* Cherkaev, A. V., Lurie, K. A., Milton, G. W. (1992). Invariant properties of the stress in plane
  elasticity and equivalence classes of composites. Proc. R. Soc. Lond. A 438, 519-529.
* Thorpe, M. F., Jasiuk, I. (1992). New results in the theory of elasticity for two-dimensional
  composites. Proc. R. Soc. Lond. A 438, 531-544.
* Dundurs, J. (1969). Discussion: Edge-bonded dissimilar orthogonal elastic wedges under normal and
  shear loading. J. Appl. Mech. 36, 650-652.
* Milton, G. W. (1981). Bounds on the complex permittivity of a two-component composite material.
  J. Appl. Phys. 52, 5286-5293.
* Hill, R. (1963). Elastic properties of reinforced solids: some theoretical principles. J. Mech.
  Phys. Solids 11, 357-372.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from morphogen.homogenization.materials import Material

__all__ = ["AnySolid", "any_solid", "change_solid", "plane_constants", "prism_stiffness"]

PLANES = ("stress", "strain")
#: What a change of the lateral contraction of the solid, ``ν'/E'``, adds to the compliances of the
#: plane (Voigt order 11, 22, 12, engineering shears)
SHIFT = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
#: The relative difference between the changes of the solids of a cell above which they are refused
SAME = 1e-9


def _isotropic(solid) -> tuple[np.ndarray, np.ndarray]:
    """The Young's moduli and the Poisson's ratios of a solid: a material, or the two (numbers or
    arrays)."""
    if isinstance(solid, Material):
        if solid.young is None or solid.stiffness is not None:
            raise ValueError("solid: an isotropic material with its Young's modulus and its "
                             "Poisson's ratio")  # fmt: skip
        solid = solid.young, solid.poisson
    try:
        young, poisson = solid
    except (TypeError, ValueError):
        raise ValueError("solid: a material, or its Young's modulus and its Poisson's "
                         "ratio") from None  # fmt: skip
    young, poisson = np.asarray(young, dtype=float), np.asarray(poisson, dtype=float)
    if not np.all(young > 0):
        raise ValueError("solid: a positive Young's modulus")
    return young, poisson


def plane_constants(young, poisson, plane: str = "stress") -> tuple[np.ndarray, np.ndarray]:
    """The Young's modulus and the Poisson's ratio that an isotropic solid shows in its plane:
    its own in plane ``"stress"``, ``E/(1-ν²)`` and ``ν/(1-ν)`` in plane ``"strain"``."""
    if plane not in PLANES:
        raise ValueError("plane: 'stress' or 'strain'")
    young, poisson = np.asarray(young, dtype=float), np.asarray(poisson, dtype=float)
    if not np.all((poisson > -1.0) & (poisson <= 0.5)):
        raise ValueError("poisson: in (-1, 0.5]")
    if plane == "stress":
        return young, poisson
    return young / (1.0 - poisson**2), poisson / (1.0 - poisson)


def _inverse(matrices) -> np.ndarray:
    out = np.linalg.inv(matrices)
    return 0.5 * (out + np.swapaxes(out, -1, -2))


def change_solid(stiffness, solid, new, *, plane: str = "stress") -> np.ndarray:
    """The stiffness of plane cells made of a ``new`` solid, from that computed with a ``solid``:
    exact (see the module).

    ``stiffness``: one (3 x 3, Voigt order 11, 22, 12, engineering shears) or a stack of them.
    ``solid`` and ``new``: a :class:`~morphogen.homogenization.Material`, or a pair ``(young,
    poisson)``, numbers or arrays; the shape of the arrays of ``new`` broadcasts with that of the
    stack: moduli of shape ``(m, 1)`` against ``n`` cells give ``(m, n, 3, 3)``. ``plane``: that of
    both, ``"stress"`` or ``"strain"``; a pair ``(plane, plane)`` also goes from one to the other.

    The cells must be porous, with voids that carry nothing. For a cell of several solids, both
    are lists, one solid per phase, whose compliances must all move by the same amount
    (:func:`plane_constants`: the same ratios of ``E'``, the same changes of ``ν'/E'``)."""
    c = np.asarray(stiffness, dtype=float)
    if c.shape[-2:] != (3, 3):
        raise ValueError("stiffness: 3 x 3, Voigt order 11, 22, 12")
    before, after = (plane, plane) if isinstance(plane, str) else plane
    olds, news = _phases(solid), _phases(new)
    if len(olds) != len(news):
        raise ValueError("new: one solid for each of the cells")
    factor = change = None
    for old, other in zip(olds, news, strict=True):
        young0, nu0 = plane_constants(*_isotropic(old), before)
        young1, nu1 = plane_constants(*_isotropic(other), after)
        own = young1 / young0, nu1 / young1 - nu0 / young0 * (young0 / young1)
        if factor is None:
            factor, change = own
        elif (np.any(np.abs(own[0] - factor) > SAME * factor)
              or np.any(np.abs(own[1] - change) > SAME * (1.0 + np.abs(own[1] * young1))
                        / young1)):  # fmt: skip
            raise ValueError("new: the compliances of the solids of a cell must all change by one "
                             "factor and one shift of ν'/E' (see plane_constants)")  # fmt: skip
    factor, change = np.asarray(factor)[..., None, None], np.asarray(change)[..., None, None]
    return _inverse(_inverse(c) / factor + change * SHIFT)


def _phases(solid) -> list:
    """The solids of the phases: one, or a list of materials or of pairs."""
    if isinstance(solid, Material):
        return [solid]
    solid = list(solid)
    if all(isinstance(s, Material) or (isinstance(s, (tuple, list)) and len(s) == 2)
           for s in solid):  # fmt: skip
        return solid
    return [tuple(solid)]


def prism_stiffness(stiffness, conductivity, fraction, solid, *, plane: str = "strain"):
    """The whole stiffness (6 x 6, Voigt order 11, 22, 33, 23, 31, 12, engineering shears) of
    prismatic porous cells of one ``solid``, invariant along 3, from that of their plane.

    ``stiffness``: in their plane (3 x 3, or a stack), of cells of this ``solid`` in plane
    ``plane``; ``conductivity``: their conductivity (2 x 2, over that of the solid: the antiplane
    shear obeys the same equation); ``fraction``: that of the solid. Exact: under a tension along 3
    the solid is in a uniform uniaxial state, which gives ``1/(f E)`` and ``-ν/(f E)``, and a
    stress along 3 appears in plane strain from the lateral contraction alone."""
    young, poisson = _isotropic(solid)
    in_plane = change_solid(stiffness, solid, solid, plane=(plane, "strain"))
    k = np.asarray(conductivity, dtype=float)
    fraction = np.asarray(fraction, dtype=float)
    if k.shape[-2:] != (2, 2) or not np.all((fraction > 0) & (fraction <= 1)):
        raise ValueError("conductivity: 2 x 2, over that of the solid; fraction: in (0, 1]")
    shape = np.broadcast_shapes(in_plane.shape[:-2], k.shape[:-2], fraction.shape, young.shape)
    along = np.broadcast_to(1.0 / (fraction * young), shape)
    s, out = np.zeros((*shape, 6, 6)), np.zeros((*shape, 6, 6))
    s[..., :, :][..., [[0], [1], [5]], [0, 1, 5]] = _inverse(in_plane)
    for i in (0, 1):
        for j in (0, 1):  # the free contraction along 3, that plane strain forbids
            s[..., i, j] += poisson**2 * along
        s[..., i, 2] = s[..., 2, i] = -poisson * along
    s[..., 2, 2] = along
    own = np.ix_([0, 1, 2, 5], [0, 1, 2, 5])
    out[(..., *own)] = _inverse(s[(..., *own)])
    shear = (0.5 * young / (1.0 + poisson))[..., None, None] * k
    out[..., 4, 4], out[..., 3, 3] = shear[..., 0, 0], shear[..., 1, 1]
    out[..., 3, 4] = out[..., 4, 3] = shear[..., 0, 1]
    return out


#: What is added to the slopes, over their mean, and taken away at the end: a solid without pores
#: has no pressure in shear (any positive value keeps the bounds)
_LIFT = 1e-3
#: The least eigenvalue of a remainder that is trusted, over the slope of the chord: under it, the
#: tolerance of the solver
_FLOOR = 1e-4


def _moduli(young, poisson) -> tuple[np.ndarray, np.ndarray]:
    """The shear modulus and the bulk modulus."""
    return 0.5 * young / (1.0 + poisson), young / (3.0 * (1.0 - 2.0 * poisson))


@dataclass(frozen=True)
class AnySolid:
    """The stiffness of a porous architecture for any isotropic solid, from those for two of them
    (:func:`any_solid` computes them; see the module).

    ``poisson``: the two ratios, increasing; ``stiffness``: the two stiffnesses (2 x 6 x 6, Voigt
    order 11, 22, 33, 23, 31, 12, engineering shears) for solids of Young's modulus 1;
    ``pressures`` (optional): the means over the cell of the products of the pressures in the unit
    strains, ``<p_i p_j>`` (2 x 6 x 6; ``p``: a third of the trace of the stress, zero in the
    voids); ``fraction``: that of the solid."""

    poisson: tuple[float, float]
    stiffness: np.ndarray
    pressures: np.ndarray | None = None
    fraction: float | None = None

    def __post_init__(self):
        nu = np.asarray(self.poisson, dtype=float)
        if nu.shape != (2,) or not -1.0 < nu[0] < nu[1] < 0.5:
            raise ValueError("poisson: two increasing ratios in (-1, 0.5)")
        object.__setattr__(self, "poisson", (float(nu[0]), float(nu[1])))
        for name in ("stiffness", "pressures"):
            value = getattr(self, name)
            if value is None:
                continue
            value = np.asarray(value, dtype=float)
            if value.shape != (2, 6, 6) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name}: two finite matrices, 6 x 6")
            object.__setattr__(self, name, 0.5 * (value + value.transpose(0, 2, 1)))
        if self.stiffness is None or np.linalg.eigvalsh(self.stiffness).min() <= 0:
            raise ValueError("stiffness: positive definite, of an architecture that holds in every "
                             "direction")  # fmt: skip

    def _solids(self, young, poisson):
        """The shear moduli and the ratios ``G/K`` of the solids, and the two of the solutions with
        ``g``, ``C*/G``, and the slopes of both."""
        given = young if poisson is None else (young, poisson)
        young, poisson = np.broadcast_arrays(*_isotropic(given))
        low, high = self.poisson
        if not np.all((poisson > -1.0) & (poisson < 0.5)):
            raise ValueError("poisson: in (-1, 0.5)")
        if self.pressures is None and np.any((poisson < low - 1e-12) | (poisson > high + 1e-12)):
            raise ValueError(f"poisson: between {low:g} and {high:g}, those of the two solutions "
                             "(the pressures are needed beyond)")  # fmt: skip
        shear, bulk = _moduli(young, poisson)
        own = np.asarray(_moduli(1.0, np.asarray(self.poisson)))[:, :, None, None]
        g, h = own[0] * _inverse(self.stiffness), self.stiffness / own[0]
        slopes = None
        if self.pressures is not None:
            slopes = g @ self.pressures @ g / own[0] ** 2, self.pressures / own[1] ** 2
        return (shear[..., None, None], (shear / bulk)[..., None, None],
                (own[0] / own[1])[:, 0, 0], g, h, slopes)  # fmt: skip

    def of(self, young, poisson=None) -> np.ndarray:
        """The stiffness (6 x 6) for a solid: a :class:`~morphogen.homogenization.Material`, or its
        ``young`` modulus and its ``poisson`` ratio, numbers or arrays (a stack). With the
        pressures, it is also a bound from below."""
        return self.bounds(young, poisson)[0 if self.pressures is not None else 1]

    def bounds(self, young, poisson=None) -> tuple[np.ndarray, np.ndarray]:
        """The stiffnesses between which that for a solid is, in the order of the quadratic forms
        (the solids as in :meth:`of`)."""
        shear, r, (r0, r1), g, h, slopes = self._solids(young, poisson)
        d, t = r0 - r1, (r - r1) / (r0 - r1)
        if slopes is None:
            s = (1 / r - 1 / r1) / (1 / r0 - 1 / r1)
            return shear * (s * h[0] + (1 - s) * h[1]), shear * _inverse(t * g[0] + (1 - t) * g[1])
        lift = _LIFT * np.trace(slopes[0], axis1=1, axis2=2).mean() / 6.0 * np.eye(6)
        chord = (g[0] - g[1]) / d + lift
        root = np.linalg.cholesky(chord)
        back = np.linalg.inv(root)  # the axes in which the chord is the identity
        s0, s1 = (back @ (s + lift) @ back.T for s in slopes[0])
        one, inner = np.eye(6), _inverse(s1)
        first, second = one - inner, s0 - inner
        values, axes = np.linalg.eigh(first + (t - 1) * second)
        rest = first @ axes  # the remainder, kept over the tolerance of the solver
        rest = (rest / np.maximum(values, _FLOOR)[..., None, :]) @ np.swapaxes(rest, -1, -2)
        high = g[1] + (r - r1) * (root @ _inverse(inner + t * rest) @ root.T - lift)
        inside = t >= 0
        part = np.where(inside, (1 - t) * one + t * _inverse(s0), one)
        low = g[0] - (r0 - r) * (root @ _inverse(part) @ root.T - lift)
        beyond = h[1] + (1 / r - 1 / r1) * slopes[1][1]
        upper = np.where(inside, _inverse(np.where(inside, low, g[1])), beyond)
        return shear * _inverse(high), shear * upper

    def gap(self, poisson) -> np.ndarray:
        """The largest relative difference between the two bounds, over all the strains, for solids
        of ratios ``poisson``."""
        low, high = self.bounds(1.0, poisson)
        root = np.linalg.inv(np.linalg.cholesky(low))
        return np.linalg.eigvalsh(root @ high @ np.swapaxes(root, -1, -2))[..., -1] - 1.0


def any_solid(image, *, poisson=(0.0, 0.4), phase: int = 1, tol: float = 1e-6,
              maxiter: int = 5000) -> AnySolid:  # fmt: skip
    """The stiffness of a periodic porous architecture for any solid, from its solutions for two
    ``poisson`` ratios by the FFT solver (:class:`~morphogen.homogenization.FFTElasticProblem`, of
    relative tolerance ``tol``), six strains each, with the pressures that give the slopes.

    ``image``: a :class:`~morphogen.image.VoxelImage`, or an array of cubic voxels; its ``phase`` is
    the solid, and all the others voids. Keep the ratios under some 0.45: a nearly incompressible
    solid takes many more iterations, and finer voxels."""
    from morphogen.homogenization.fft import FFTElasticProblem
    from morphogen.image import VoxelImage

    if not isinstance(image, VoxelImage):
        image = VoxelImage(np.asarray(image).astype(np.uint8), periodic=True)
    solid = np.asarray(image.data) == phase
    if not solid.any():
        raise ValueError(f"image: no voxel of phase {phase}")
    image = VoxelImage(solid.astype(np.uint8), spacing=image.spacing, origin=image.origin,
                       periodic=True)  # fmt: skip
    materials = {} if solid.all() else {0: Material(void=True)}
    stiffness, pressures = np.empty((2, 6, 6)), np.empty((2, 6, 6))
    for k, nu in enumerate(poisson):
        materials[1] = Material(young=1.0, poisson=float(nu))
        problem = FFTElasticProblem(image, materials, tol=tol, maxiter=maxiter)
        stiffness[k], pressures[k] = problem.pressure_products()
    return AnySolid(tuple(poisson), stiffness, pressures, float(solid.mean()))
