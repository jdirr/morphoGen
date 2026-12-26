"""Cracked plies: the stiffness that a laminate loses by the cracks of its plies and by the
delaminations that start from them, the energy that a new crack releases, and the growth of
the cracks under load and cycles.

The plies whose fibres lie across the load crack first, from one interface to the next and
along their fibres, at a spacing that closes up as the load or the cycles go on; the cracks
turn into delaminations at the interfaces that stop them. The ply discount of
:meth:`~morphogen.laminates.clt.Laminate.last_ply_failure` takes such a ply out at once;
here it is taken out by the density of its cracks.

**The stiffness.** A symmetric laminate under membrane loads, its *blocks* the runs of the
same ply at the same angle (:func:`blocks`), some of them cracked at a density ``ρ`` (cracks
per unit length across the fibres, evenly spaced, those of the two halves of the laminate
facing each other), the interfaces of these blocks open over a share ``δ`` of their area,
from the cracks. In the sound laminate the block transmits through the planes of the cracks
the uniform tractions ``τ = (σ₂₂, σ₁₂)`` of the lamination theory, and its interfaces
transmit nothing: the cracks add the fields of these tractions, reversed, on their faces,
whose mean opening and sliding are ``C τ`` (:func:`opening_compliance`). By the reciprocal
theorem (as Lundmark & Varna 2005) the membrane compliance of the laminate (``ε = a N``) and
its thermal strains are then

    ``a = a₀ + Σ ρ t Bᵀ C B``,  ``e = e₀ + Σ ρ t Bᵀ C τᵀ``,

``t`` the thickness of the plies of the block, ``τ = B N + τᵀ ΔT``. ``C(ρ, δ)`` is solved on
half the space between two cracks and half the thickness (half a turn about the normal at a
crack, or midway between two, brings the plate on itself), in the generalized plane strain
of plies at any angle (three displacements, functions of the section), by finite elements
of high degree graded toward the tips. That is exact for the geometry where one block is
cracked; several cracked blocks add up, each as if the others were sound.

**The energy.** At a given load, forming cracks midway between those of a block (``ρ`` to
``2ρ``), the share delaminated kept, releases per unit area of new crack
(:meth:`CrackedLaminate.release_rate`)

    ``G = ½ τ · [2 C(2ρ, δ) − C(ρ, δ)] τ``,

the release rate of Nairn (1989) and of Eq. 5 of Chiachío et al. (2014), here with the shear
of the block and its thermal stresses.

**The growth** (:class:`CrackGrowth`). Under a load that rises, the cracks double where ``G``
reaches the toughness of the ply; under cycles, their density follows a law of Paris,
``dρ/dn = A ΔG^α`` (Eq. 6 of Chiachío et al. 2014, ``ΔG = G(max) − G(min)``), here a
quadrature over the density. ``A``, ``α`` and the toughness are fitted to tests
(:func:`fit_growth`): the stiffness of a given density is predicted, its history is not
without them.

*Limits.* Cracks through the whole width and evenly spaced, delaminations of one length from
every crack and over the whole width; faces free, not in contact (a load that would close
the cracks finds them open); no curvature (membrane loads of symmetric laminates). Units are
those of the plies.

Chiachío, J., Chiachío, M., Saxena, A., Sankararaman, S., Rus, G., Goebel, K. (2014), Int. J.
Fatigue 70, 361; Lundmark, P., Varna, J. (2005), Int. J. Damage Mech. 14, 235; Nairn, J. A.
(1989), J. Compos. Mater. 23, 1106.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from morphogen.laminates.clt import Laminate, _constants
from morphogen.laminates.delamination import ply_stiffness
from morphogen.laminates.plies import Ply, _rotation

__all__ = [
    "Block",
    "CrackGrowth",
    "CrackedLaminate",
    "GrowthFit",
    "blocks",
    "fit_growth",
    "opening_compliance",
]

#: The strains (11, 22, 33, 23, 13, 12) of the derivatives along x and along z of the
#: displacements of a section (x, z), those along y vanishing
_PX = np.zeros((6, 3))
_PX[0, 0] = _PX[4, 2] = _PX[5, 1] = 1.0
_PZ = np.zeros((6, 3))
_PZ[2, 2] = _PZ[3, 1] = _PZ[4, 0] = 1.0


@dataclass(frozen=True)
class Block:
    """A run of the same ``ply`` at the same ``angle`` in a symmetric laminate, from
    ``bottom`` to ``top`` above its mid-plane (``bottom`` 0: the middle block, and
    otherwise its mirror image lies below)."""

    ply: Ply
    angle: float
    bottom: float
    top: float

    @property
    def central(self) -> bool:
        """Whether it lies across the mid-plane."""
        return self.bottom == 0.0

    @property
    def total(self) -> float:
        """The thickness of its plies in the laminate, both halves together."""
        return 2.0 * (self.top - self.bottom)


def blocks(laminate: Laminate) -> tuple[Block, ...]:
    """The blocks of a symmetric ``laminate`` from its face to its mid-plane, in the order
    of its code: ``[0/90₂]s`` has the block 0 at 0° and the block 1 (or -1) at 90°."""
    layers, z = laminate.layers, laminate.z
    n = len(layers)
    for k in range(n // 2):
        low, high = layers[k], layers[n - 1 - k]
        if low.ply != high.ply or not math.isclose(low.angle, high.angle, abs_tol=1e-9):
            raise ValueError("the cracks of plies need a laminate symmetric about its middle")
    out: list[Block] = []
    for k in range((n + 1) // 2):  # the lower half, from the face to the mid-plane
        layer = layers[k]
        low, high = -float(z[k + 1]), -float(z[k])
        if 2 * k + 1 >= n:  # the innermost ply, up to the mid-plane or across it
            low = 0.0
        if out and out[-1].ply == layer.ply and abs(out[-1].angle - layer.angle) < 1e-9:
            out[-1] = Block(layer.ply, layer.angle, low, out[-1].top)
        else:
            out.append(Block(layer.ply, layer.angle, low, high))
    if abs(out[-1].bottom) <= 1e-9 * laminate.thickness:
        last = out[-1]
        out[-1] = Block(last.ply, last.angle, 0.0, last.top)
    return tuple(out)


# -- the cell between two cracks ---------------------------------------------------------------


def _reference(degree: int):
    """The matrices of an element of length 1 of the given degree on its Gauss–Lobatto
    points: the mass ``∫ N N``, the mixed ``∫ N' N``, the stiffness ``∫ N' N'``, the loads
    ``∫ N`` and the points (0 to 1)."""
    from numpy.polynomial import legendre as leg

    inner = np.sort(np.real(leg.legroots(leg.legder(np.eye(degree + 1)[degree]))))
    points = np.concatenate([[-1.0], inner, [1.0]])
    x, w = leg.leggauss(degree + 1)  # exact for the products
    basis = np.linalg.inv(leg.legvander(points, degree))  # columns: the shape functions
    n = leg.legvander(x, degree) @ basis
    dn = np.column_stack([leg.legval(x, leg.legder(c)) for c in basis.T])
    return ((n.T * w) @ n / 2.0, (dn.T * w) @ n, 2.0 * (dn.T * w) @ dn, w @ n / 2.0,
            (points + 1.0) / 2.0)  # fmt: skip


def _graded(length: float, first: float, growth: float, ends: str) -> np.ndarray:
    """The ends of the elements of a segment 0 to ``length``: sizes from about ``first``
    growing by ``growth`` away from its left end (``"l"``), its right end (``"r"``) or both
    (``"b"``)."""
    if ends == "b":
        half = _graded(length / 2.0, first, growth, "l")
        return np.concatenate([half, length - half[-2::-1]])
    first = min(first, length)
    count = max(1, math.ceil(math.log1p(length * (growth - 1.0) / first) / math.log(growth)))
    sizes = growth ** np.arange(count)
    x = np.concatenate([[0.0], np.cumsum(sizes)]) * (length / sizes.sum())
    x[-1] = length
    return length - x[::-1] if ends == "r" else x


def opening_compliance(laminate: Laminate, block: int = -1, density: float = 0.0,
                       delamination: float = 0.0, *, degree: int = 5, finest: float = 2e-3,
                       growth: float = 4.0) -> np.ndarray:  # fmt: skip
    """The mean opening and sliding ``C`` (2 x 2) of the cracks of a ``block`` of a
    symmetric ``laminate`` under unit tractions ``(σ₂₂, σ₁₂)`` on their faces (in the axes of
    its ply), the resultants of the laminate held: the cracks at a ``density`` (positive, in
    the inverse of the unit of length of the plies), the interfaces of the block open over the
    share ``delamination`` of their area, by equal lengths on both sides of each crack.

    The elements have the ``degree`` given, ``finest`` times the half-thickness of the
    laminate at the tips, growing by ``growth`` from one to the next."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu

    stack = blocks(laminate)
    index = range(len(stack))[block]
    cracked = stack[index]
    if len(stack) < 2:
        raise ValueError("a block that is the whole laminate breaks it when it cracks")
    if not (density > 0.0 and math.isfinite(density)):
        raise ValueError("a density of cracks, positive")
    if not 0.0 <= delamination < 1.0:
        raise ValueError("the share of the interfaces that is open, from 0 to less than 1")
    half = 0.5 / density  # from midway between two cracks (x = 0) to a crack
    length = delamination * half
    size = finest * laminate.thickness / 2.0
    # the section: x across the fibres of the cracked block (they lie along y), z upwards from
    # the mid-plane; the same elements along x in every block
    if length > 0.0:
        tip = min(size, 0.25 * length, 0.25 * (half - length))
        left = _graded(half - length, tip, growth, "r")
        xs = np.concatenate([left, half - length + _graded(length, tip, growth, "b")[1:]])
    else:
        xs = _graded(half, min(size, 0.25 * half), growth, "r")
    reference = _reference(degree)
    load, points = reference[3:]
    lines = np.append((xs[:-1, None] + np.diff(xs)[:, None] * points[:-1]).ravel(), half)
    closed = lines <= half - length + 1e-9 * half  # up to the tip of the delamination
    everywhere = np.ones(len(lines), dtype=bool)

    grids, entries, strained = [], [], []
    count, unit = 0, 0.0  # the nodes; the stiffness of a strain along y, the rest held
    for k, item in enumerate(stack):  # from the face to the mid-plane
        height = item.top - item.bottom
        # the tips lie on the interfaces of the cracked block: at its top, at its bottom where
        # it is not the middle block, and on the other side of both
        low = k == index - 1 or (k == index and not cracked.central)
        high = k in (index, index + 1)
        ends = "b" if low and high else ("l" if low else "r")
        first = min(size, 0.25 * height) if low or high else height
        zs = _graded(height, first, growth, ends)
        ids = count + np.arange(((len(zs) - 1) * degree + 1) * len(lines))
        ids = ids.reshape(-1, len(lines))
        count += ids.size
        grids.append(ids)
        # turned by a right angle less that of the cracked block, whose fibres then lie along y
        c = ply_stiffness(item.ply, item.angle - cracked.angle + 90.0)
        dofs, matrices, forces = _elements(ids, np.diff(xs), np.diff(zs), c, reference, degree)
        entries.append((np.repeat(dofs, dofs.shape[1], axis=1).ravel(),
                        np.tile(dofs, (1, dofs.shape[1])).ravel(), matrices.ravel()))  # fmt: skip
        strained.append((dofs, forces))
        unit += c[1, 1] * half * height
        if k == index:
            face = np.zeros(len(ids))  # the integrals of the shape functions over the crack
            for j, h in enumerate(np.diff(zs)):
                face[j * degree : (j + 1) * degree + 1] += h * load

    # the unknown of each displacement of each node: the nodes shared across the interfaces;
    # those of the blocks across the crack, which move as a whole in the plane; none midway
    # between the cracks (in the plane) and on the mid-plane (the deflection)
    same = np.arange(count)
    for k in range(1, len(stack)):
        shared = closed if index in (k, k - 1) else everywhere
        same[grids[k][-1, shared]] = grids[k - 1][0, shared]
    number = 3 * same[:, None] + np.arange(3)
    bridge = np.concatenate([g[:, -1] for k, g in enumerate(grids) if k != index])
    whole = np.isin(same, same[bridge])
    number[whole, 0], number[whole, 1] = 3 * count, 3 * count + 1
    number[np.concatenate([g[:, 0] for g in grids]), :2] = -1
    number[grids[-1][0], 2] = -1
    used = np.unique(number[number >= 0])
    number = np.where(number >= 0, np.searchsorted(used, number), -1).ravel()
    n = len(used)

    i, j, v = (np.concatenate(a) for a in zip(*entries, strict=True))
    i, j = number[i], number[j]
    kept = (i >= 0) & (j >= 0)
    matrix = coo_matrix((v[kept], (i[kept], j[kept])), shape=(n, n)).tocsc()
    loads = np.zeros((n, 3))  # the tractions 22 and 12 on the crack, the strain along y
    faces = grids[index][:, -1]
    for axis in (0, 1):
        at = number[3 * faces + axis]
        np.add.at(loads[:, axis], at, -face)
        loads[n - 2 + axis, axis] += face.sum()  # held by the blocks across the crack
    for dofs, forces in strained:
        at = number[dofs]
        np.add.at(loads[:, 2], at[at >= 0], -forces[at >= 0])
    solved = splu(matrix, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
    work = loads.T @ solved.solve(loads)
    # the strain along y is free: it takes no resultant
    c = work[:2, :2] + np.outer(work[:2, 2], work[:2, 2]) / (unit - work[2, 2])
    # x is minus the axis 2 of the ply, whose shear changes sign with it
    return np.array([[1.0, -1.0], [-1.0, 1.0]]) * (c + c.T) / face.sum()


def _elements(ids, hx, hz, c, reference, degree):
    """The elements of a block of nodes ``ids`` (rows upwards) and sizes ``hx``, ``hz``, of
    stiffness ``c``: their unknowns, their matrices and the forces of a unit strain along y."""
    mass, mixed, stiff, load, _ = reference
    step = np.arange(degree + 1)
    rows = (degree * np.arange(len(hz)))[:, None] + step
    cols = (degree * np.arange(len(hx)))[:, None] + step
    nodes = ids[rows[:, None, :, None], cols[None, :, None, :]].reshape(-1, (degree + 1) ** 2)
    dofs = (3 * nodes[:, :, None] + np.arange(3)).reshape(len(nodes), -1)
    ratio = np.repeat(hz, len(hx)) / np.tile(hx, len(hz))
    # the shape functions are products, along z first: N(z) N(x)
    kxx = np.kron(np.kron(mass, stiff), _PX.T @ c @ _PX)
    kzz = np.kron(np.kron(stiff, mass), _PZ.T @ c @ _PZ)
    kxz = np.kron(np.kron(mixed.T, mixed), _PX.T @ c @ _PZ)
    ratio = ratio[:, None, None]
    matrices = ratio * kxx + kzz / ratio + kxz + kxz.T
    slope = mixed.sum(axis=1)  # the integrals of N'
    fx = np.kron(np.kron(load, slope), _PX.T @ c[:, 1])
    fz = np.kron(np.kron(slope, load), _PZ.T @ c[:, 1])
    forces = np.repeat(hz, len(hx))[:, None] * fx + np.tile(hx, len(hz))[:, None] * fz
    return dofs, matrices, forces


# -- the laminate ------------------------------------------------------------------------------


class CrackedLaminate:
    """A symmetric ``laminate`` with cracks in some of its blocks (see the module):
    ``cracks`` the density by block (its number in :func:`blocks`, negative ones from the
    mid-plane: ``{-1: 0.4}``), ``delaminations`` the share of the interfaces of those blocks
    that is open, by block (none by default); ``options``: those of
    :func:`opening_compliance` (``degree``, ``finest``, ``growth``).

    ``a`` is its membrane compliance and ``A`` its stiffness."""

    def __init__(self, laminate: Laminate, cracks: Mapping[int, float],
                 delaminations: Mapping[int, float] | None = None, **options) -> None:  # fmt: skip
        self.laminate = laminate
        self.blocks = blocks(laminate)
        count = len(self.blocks)

        def numbered(given):
            out = {}
            for key, value in dict(given or {}).items():
                if not -count <= key < count:
                    raise ValueError(f"block {key} of a laminate of {count} blocks")
                out[key % count] = float(value)
            return out

        self.cracks = numbered(cracks)
        self.delaminations = numbered(delaminations)
        if any(rho < 0.0 for rho in self.cracks.values()):
            raise ValueError("a density of cracks, positive or zero")
        if any(d > 0.0 and not self.cracks.get(k) for k, d in self.delaminations.items()):
            raise ValueError("the delaminations start from cracks: a block without any")
        self._options = options
        self._sound = laminate.compliance[:3, :3]
        self._transfer = {k: _transfer(laminate, self.blocks[k]) for k in self.cracks}
        self.openings = {
            k: opening_compliance(laminate, k, rho, self.delaminations.get(k, 0.0), **options)
            for k, rho in self.cracks.items() if rho > 0.0
        }  # fmt: skip

    @cached_property
    def a(self) -> np.ndarray:
        out = self._sound.copy()
        for k, c in self.openings.items():
            b, _ = self._transfer[k]
            out += self.cracks[k] * self.blocks[k].total * b.T @ c @ b
        return out

    @cached_property
    def A(self) -> np.ndarray:
        return np.linalg.inv(self.a)

    @cached_property
    def thermal_strains(self) -> np.ndarray:
        """The membrane strains of a unit change of temperature."""
        out = self._sound @ self.laminate.thermal_resultants[:3]
        for k, c in self.openings.items():
            b, thermal = self._transfer[k]
            out = out + self.cracks[k] * self.blocks[k].total * b.T @ c @ thermal
        return out

    def membrane(self) -> dict[str, float]:
        """Its moduli as those of :meth:`~morphogen.laminates.clt.Laminate.membrane`:
        ``Ex``, ``Ey``, ``Gxy``, ``nuxy``, ``nuyx``."""
        return _constants(self.a, self.laminate.thickness)

    def strains(self, N, temperature: float = 0.0) -> np.ndarray:
        """The membrane strains under the resultants ``N`` (``Nx``, ``Ny``, ``Nxy``) and a
        change of ``temperature``."""
        return self.a @ np.asarray(N, dtype=float) + self.thermal_strains * float(temperature)

    def release_rate(self, block: int, N, temperature: float = 0.0) -> float:
        """The energy released per unit area of new crack when cracks form midway between
        those of a ``block`` under the resultants ``N`` and a change of ``temperature`` (from
        that of the cure, for the stresses it leaves), the delaminated share kept; where the
        block has no crack, that of cracks far apart."""
        k = range(len(self.blocks))[block]
        rho, share = self.cracks.get(k, 0.0), self.delaminations.get(k, 0.0)
        c = opening_compliance
        if rho > 0.0:
            gain = 2.0 * c(self.laminate, k, 2.0 * rho, share, **self._options)
            gain = gain - self.openings[k]
        else:
            far = FAR / self.blocks[k].total
            gain = c(self.laminate, k, far, **self._options)
        return float(_released(gain, _transfer(self.laminate, self.blocks[k]), N, temperature))


#: The density of cracks, times the thickness of their block, below which they are far apart:
#: their fields no longer meet
FAR = 0.02


def _transfer(laminate: Laminate, block: Block) -> tuple[np.ndarray, np.ndarray]:
    """The stresses ``(σ₂₂, σ₁₂)`` of a block of the sound laminate, in the axes of its ply:
    under unit resultants (2 x 3) and under a unit change of temperature (2)."""
    q = _rotation(block.angle)[0] @ block.ply.Qbar(block.angle)
    a = laminate.compliance[:3, :3]
    free = a @ laminate.thermal_resultants[:3] - block.ply.alpha_bar(block.angle)
    return (q @ a)[1:], (q @ free)[1:]


def _released(gain, transfer, N, temperature):
    """``½ τ · gain τ``, the cracks that the stress 22 would close shut."""
    b, thermal = transfer
    tau = np.asarray(N, dtype=float) @ b.T + float(temperature) * thermal
    tau = np.stack([np.maximum(tau[..., 0], 0.0), tau[..., 1]], axis=-1)
    return 0.5 * np.einsum("...i,...ij,...j->...", tau, gain, tau)


# -- the growth --------------------------------------------------------------------------------


class CrackGrowth:
    """The growth of the cracks of one ``block`` of a symmetric ``laminate`` (see the
    module), ``delamination`` the share of its interfaces open at each density (a number, or
    a function of the density), ``temperature`` the change since the cure for the stresses it
    leaves.

    The compliances of the cracks are solved once, at ``points`` densities from
    ``FAR / t`` (``t`` the thickness of the block; below, the cracks are far apart) to ``densest``
    (``8 / t`` by default), and interpolated between them; ``options``: those of
    :func:`opening_compliance`."""

    def __init__(self, laminate: Laminate, block: int = -1,
                 delamination: float | Callable[[float], float] = 0.0, *,
                 temperature: float = 0.0, densest: float | None = None, points: int = 17,
                 **options) -> None:  # fmt: skip
        self.laminate = laminate
        self.block = blocks(laminate)[block]
        self.temperature = float(temperature)
        self.delamination = delamination
        thickness = self.block.total
        self.sparsest = FAR / thickness
        self.densest = 8.0 / thickness if densest is None else float(densest)
        if self.densest <= self.sparsest:
            raise ValueError(f"the largest density of cracks, above {self.sparsest:g}")
        self._transfer = _transfer(laminate, self.block)
        k = range(len(blocks(laminate)))[block]
        low, high = math.log(self.sparsest), math.log(self.densest)
        step = (high - low) / (points - 1)

        def table(factor, count):
            """The compliances at ``factor`` times the densities, at the share open there."""
            from scipy.interpolate import CubicSpline

            x, values = low + step * np.arange(count), []
            for rho in np.exp(x):
                c = opening_compliance(laminate, k, factor * rho, self._share(rho), **options)
                # the logarithms of the diagonal and the coupling relative to it: smooth
                d = np.sqrt(np.diag(c))
                values.append([*(2.0 * np.log(d)), c[0, 1] / (d[0] * d[1])])
            return CubicSpline(x, np.array(values), axis=0)

        if callable(delamination):
            self._table, self._doubled = table(1.0, points), table(2.0, points)
        else:  # the same share at twice the density: the same table, longer
            self._table = table(1.0, points + math.ceil(math.log(2.0) / step))
            self._doubled = None

    def _share(self, density: float) -> float:
        given = self.delamination
        return float(given(density) if callable(given) else given)

    def _opening(self, density, doubled: bool = False) -> np.ndarray:
        """The compliance of the cracks at these densities, or at twice them, the share open at
        them kept."""
        rho = np.asarray(density, dtype=float)
        if np.any(rho < 0.0) or np.any(rho > self.densest * (1.0 + 1e-9)):
            raise ValueError(f"densities of cracks from 0 to {self.densest:g} (densest)")
        table = self._table
        if doubled and self._doubled is None:
            rho = 2.0 * rho
        elif doubled:
            table = self._doubled
        value = table(np.log(np.maximum(rho, self.sparsest)))
        d = np.exp(0.5 * value[..., :2])
        out = d[..., :, None] * d[..., None, :]
        out[..., 0, 1] *= value[..., 2]
        out[..., 1, 0] *= value[..., 2]
        return out

    def compliance(self, density) -> np.ndarray:
        """The membrane compliance (... x 3 x 3) of the laminate at these densities."""
        rho = np.asarray(density, dtype=float)
        b, _ = self._transfer
        c = self._opening(rho)
        added = b.T @ c @ b * (rho * self.block.total)[..., None, None]
        return self.laminate.compliance[:3, :3] + added

    def modulus(self, density) -> np.ndarray:
        """The modulus ``Ex`` at these densities over that of the sound laminate."""
        return self.laminate.compliance[0, 0] / self.compliance(density)[..., 0, 0]

    def release_rate(self, density, N) -> np.ndarray:
        """The energy released per unit area of new crack at these densities under the
        resultants ``N`` (see :meth:`CrackedLaminate.release_rate`)."""
        gain = 2.0 * self._opening(density, doubled=True) - self._opening(density)
        return _released(gain, self._transfer, N, self.temperature)

    def under_load(self, N, toughness: float) -> float:
        """The density of the cracks once the laminate has borne the resultants ``N``: that
        at which one more crack releases the ``toughness`` (0 where the first does not)."""
        from scipy.optimize import brentq

        def excess(x):
            return float(self.release_rate(math.exp(x), N)) - toughness

        low, high = math.log(self.sparsest), math.log(self.densest)
        if excess(low) <= 0.0:
            return 0.0
        if excess(high) > 0.0:
            raise ValueError(f"more cracks than the densest computed, {self.densest:g}")
        return math.exp(brentq(excess, low, high, xtol=1e-12))

    def cycles(self, density, N, ratio: float, coefficient: float, exponent: float,
               initial: float = 0.0) -> np.ndarray:  # fmt: skip
        """The cycles from the ``initial`` density to these, between the resultants ``ratio *
        N`` and ``N``, by the law of Paris ``dρ/dn = coefficient * ΔG^exponent``."""
        grid, count = self._history(N, ratio, exponent, initial)
        rho = np.asarray(density, dtype=float)
        if np.any(rho < initial) or np.any(rho > grid[-1]):
            raise ValueError(f"densities from the initial one to {grid[-1]:g} (densest)")
        return np.interp(rho, grid, count) / coefficient

    def under_cycles(self, cycles, N, ratio: float, coefficient: float, exponent: float,
                     initial: float = 0.0) -> np.ndarray:  # fmt: skip
        """The density of the cracks after these ``cycles`` (see :meth:`cycles`), at most
        the densest computed."""
        grid, count = self._history(N, ratio, exponent, initial)
        return np.interp(np.asarray(cycles, dtype=float) * coefficient, count, grid)

    def _history(self, N, ratio, exponent, initial):
        """Densities from ``initial`` to the densest, and ``∫ dρ / ΔG^exponent`` to them."""
        return _accumulate(*self._swing(N, ratio, initial), exponent)

    def _swing(self, N, ratio, initial, number: int = 1500):
        """Densities from ``initial`` to the densest, and between them (four Gauss points) the
        ``ΔG`` of the cycles."""
        if not -1.0 <= ratio < 1.0:
            raise ValueError("the ratio of the least load to the largest, from -1 to less than 1")
        if not 0.0 <= initial < self.densest:
            raise ValueError(f"an initial density from 0 to less than {self.densest:g}")
        # even steps up to a crack per thickness of the block, then even in the logarithm
        s = np.arcsinh(np.array([initial, self.densest]) * self.block.total)
        grid = np.sinh(np.linspace(*s, number + 1)) / self.block.total
        grid[0], grid[-1] = initial, self.densest
        at = grid[:-1, None] + np.diff(grid)[:, None] * (_GAUSS[0] + 1.0) / 2.0
        n = np.asarray(N, dtype=float)
        swing = self.release_rate(at, n) - self.release_rate(at, ratio * n)
        if np.any(swing <= 0.0):
            raise ValueError("a cycle that releases no energy from the cracks")
        return grid, swing


#: The points and the weights of Gauss of the quadrature over the density
_GAUSS = np.polynomial.legendre.leggauss(4)


def _accumulate(grid, swing, exponent):
    parts = np.diff(grid) * (swing**-exponent @ _GAUSS[1]) / 2.0
    return grid, np.concatenate([[0.0], np.cumsum(parts)])


@dataclass(frozen=True)
class GrowthFit:
    """The law of growth fitted to tests: its ``coefficient`` and ``exponent``, the
    ``errors`` of the densities it gives back (those of the law less those measured, test by
    test) and their root mean square ``rms``."""

    coefficient: float
    exponent: float
    errors: tuple[np.ndarray, ...]
    rms: float


def fit_growth(tests, *, exponent: float | None = None,
               bounds: tuple[float, float] = (0.0, 20.0)) -> GrowthFit:  # fmt: skip
    """The law of Paris ``dρ/dn = A ΔG^α`` fitted to the densities measured in ``tests`` by
    least squares on the densities, each test of the same weight: mappings of ``growth`` (its
    :class:`CrackGrowth`), ``N`` (the largest resultants), ``ratio``, ``cycles``,
    ``density`` and, where the test does not start sound, ``initial`` (the cycles then
    counted from that density). ``exponent`` holds ``α``, otherwise sought within
    ``bounds``: tests at one load level say little of it."""
    from scipy.optimize import minimize_scalar

    tests = [dict(test) for test in tests]
    if not tests:
        raise ValueError("one test at least")
    for test in tests:
        test["swing"] = test["growth"]._swing(test["N"], test["ratio"], test.get("initial", 0.0))
        for key in ("cycles", "density"):
            test[key] = np.asarray(test[key], dtype=float)

    def misfit(alpha):
        """The best coefficient at this exponent, and the errors it leaves."""
        runs = []
        for test in tests:
            grid, count = _accumulate(*test["swing"], alpha)
            runs.append((grid, count, test["cycles"], test["density"]))

        def errors(log_a):
            return [np.interp(math.exp(log_a) * n, count, grid) - rho
                    for grid, count, n, rho in runs]  # fmt: skip

        def total(log_a):
            return sum(float(np.mean(e**2)) for e in errors(log_a))

        # from where half the densest measured would take half the longest test, both ways
        guess = np.median([math.log(np.interp(0.5 * rho.max(), grid, count) / (0.5 * n.max()))
                           for grid, count, n, rho in runs])  # fmt: skip
        scan = guess + np.linspace(-6.0, 6.0, 49)
        best = int(np.argmin([total(s) for s in scan]))
        low, high = scan[max(best - 1, 0)], scan[min(best + 1, 48)]
        found = minimize_scalar(total, bounds=(low, high), method="bounded",
                                options={"xatol": 1e-10})  # fmt: skip
        return found.fun, found.x, errors(found.x)

    if exponent is None:
        scan = np.linspace(*bounds, 21)
        values = [misfit(alpha)[0] for alpha in scan]
        best = int(np.argmin(values))
        near = (scan[max(best - 1, 0)], scan[min(best + 1, 20)])
        exponent = float(minimize_scalar(lambda alpha: misfit(alpha)[0], bounds=near,
                                         method="bounded", options={"xatol": 1e-6}).x)  # fmt: skip
    value, log_a, errors = misfit(exponent)
    return GrowthFit(math.exp(log_a), float(exponent), tuple(errors),
                     math.sqrt(value / len(tests)))  # fmt: skip
