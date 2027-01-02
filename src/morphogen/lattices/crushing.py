"""Honeycombs of thin walls crushed between two plates, through the buckling of their walls
and their contact: finite arrays of cells, their sides free or held.

A specimen is a mesh of :class:`~morphogen.shells.solid_shells.SolidShells` between the planes
``z = 0`` and ``z = h``, hyperelastic, pressed by two rigid plates that close at a slow,
constant rate. :func:`folded_array` makes that of a stacked Miura honeycomb
(:mod:`morphogen.models.miura`); :class:`WallCrushing` takes any other mesh of walls.

* **Plates.** They push the nodes that reach them and never pull. ``plates="rough"``: the
  nodes that start on a plate do not slide on it; ``"smooth"``: they slide freely. Coulomb's
  friction lies between the two.
* **Sides.** ``held`` holds the sides of the array along ``x``, ``y`` or both, as a stiff frame
  does: the mean displacement normal to the side is zero for each group of nodes given (the
  joints on the side of the array, at each level of the mesh), their turning free.
* **Contact.** The walls touch one another without friction
  (:class:`~morphogen.contact.thin_walls.WallContact`).
* **Imperfection.** Real walls are not flat, and the walls of a perfect mesh stay flat past
  their buckling: each place of the walls is moved along their normal by a random distance,
  Gaussian, of standard deviation ``imperfection`` times their thickness.

**How the path is followed.** The walls buckle one after the other, each time with a snap
that no static path crosses. The walls are given the slight viscosity of a Kelvin-Voigt
solid: over an increment ``d`` of the closure ``h(1 - e)``, the positions are a minimum of ::

    W(x) + W_contact(x) + (η / 2 d) ∫ (E - E_n) : C_0 : (E - E_n) dV

(``E_n`` the strains at the start of the increment, ``C_0`` the elasticity at rest). ``η``
(``viscosity``) is the relaxation time of the walls times the rate of closure: the limit of
slow crushing is ``η -> 0``, and the energy dissipated is reported at every increment. An
increment is accepted only at a minimum (the matrix of the last iteration positive definite,
by the signs of its pivots) and the next one is no longer than the snap under way allows,
from the lowest eigenvalue of that matrix (docs/theory.md, §518).

    from morphogen.lattices.crushing import folded_array
    from morphogen.models import MiuraOrigami

    model = MiuraOrigami(facet_angle=49.1, fold_angle=60.0, thickness=0.03125)
    array = folded_array(model, (2, 2, 2), held="y")
    curve = array.crush(0.3)
    curve.stress, curve.peak()
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from morphogen._sparse import SymmetricFactors
from morphogen.contact.thin_walls import WallContact
from morphogen.mesh.folded import WallMesh, folded_walls
from morphogen.models.miura import MiuraOrigami
from morphogen.shells.solid_shells import SolidShells
from morphogen.stopping import checkpoint

log = logging.getLogger(__name__)

#: How the nodes that start on a plate are held along it
PLATES = ("rough", "smooth")
#: The iterations of an increment, beyond which it is cut, and the error at which they stop
#: (the largest unbalanced force over the largest internal one)
_ITERATIONS, _TOLERANCE = 10, 1e-5
#: The increments that stay below the last one refused
_CAUTIOUS = 3


@dataclass
class _Found:
    """The minimum of an increment: the positions, the enhanced parameters and the strains;
    the energy of the walls and of the contacts, and that dissipated; the force of the upper
    plate; the area that touches; the iterations; the negative eigenvalues of the matrix, and
    its lowest mode over the elastic norm."""

    x: np.ndarray
    q: np.ndarray
    strains: np.ndarray
    energy: float
    dissipated: float
    force: float
    touches: float
    iterations: int
    negative: int
    lowest: float


@dataclass
class CrushingCurve:
    """The path of a crushing: at each increment the nominal ``strain`` (the closure over the
    height, positive in compression), the nominal ``stress`` (the force of the plates over the
    section at rest), the strain ``energy`` and the energy ``dissipated`` by the viscosity of
    the walls since the start, per unit volume of the array, and the area of wall that
    ``touches`` another, over that of the walls. ``positions``: those of the nodes at the
    strains asked; ``complete``: whether the last strain is the one asked; ``iterations``,
    those of Newton's method, refused increments included; ``seconds``."""

    strain: np.ndarray
    stress: np.ndarray
    energy: np.ndarray
    dissipated: np.ndarray
    touches: np.ndarray
    positions: dict[float, np.ndarray] = field(default_factory=dict)
    complete: bool = True
    iterations: int = 0
    refused: int = 0
    seconds: float = 0.0

    def peak(self, drop: float = 0.02) -> tuple[float, float]:
        """The strain and the stress of the first peak: the first maximum from which the
        stress falls by the fraction ``drop`` before it rises above it (NaN if none)."""
        top = 0
        for k in range(1, len(self.stress)):
            if self.stress[k] >= self.stress[top]:
                top = k
            elif self.stress[k] <= (1.0 - drop) * self.stress[top]:
                return float(self.strain[top]), float(self.stress[top])
        return math.nan, math.nan

    def at(self, strain) -> np.ndarray | float:
        """The stress at a ``strain`` of the path (interpolated; NaN beyond its end)."""
        e, s = np.r_[0.0, self.strain], np.r_[0.0, self.stress]
        out = np.interp(np.asarray(strain, dtype=float), e, s, right=math.nan)
        return float(out) if np.ndim(strain) == 0 else out

    def mean(self, low: float, high: float) -> float:
        """The mean stress between two strains of the path (a plateau)."""
        if not 0.0 <= low < high <= self.strain[-1] * (1.0 + 1e-9):
            raise ValueError(f"mean: two strains of the path, up to {self.strain[-1]:.4g}")
        e, s = np.r_[0.0, self.strain], np.r_[0.0, self.stress]
        inside = (e > low) & (e < high)
        grid = np.r_[low, e[inside], high]
        return float(np.trapezoid(np.interp(grid, e, s), grid) / (high - low))

    def rows(self) -> list[dict[str, float]]:
        """The curve as rows, for a table."""
        names = ("strain", "stress", "energy", "dissipated", "touches")
        return [dict(zip(names, map(float, row), strict=True))
                for row in zip(*(getattr(self, n) for n in names), strict=True)]  # fmt: skip


class WallCrushing:
    """A specimen of thin walls between two plates (see the module).

    ``nodes`` and ``elements`` (solid shells, m x 8) at rest between ``z = 0`` and its highest
    node; ``thickness`` of the walls, for their contact; ``material``: a hyperelastic
    :class:`~morphogen.homogenization.materials.Material`; ``section``: the area that the
    force is divided by. ``held``: pairs of some nodes and an axis (0 or 1), the mean
    displacement of these nodes along it held at zero. ``plates``: one of :data:`PLATES`;
    ``contact``: whether the walls see one another. Smooth plates leave the specimen free to
    slide and to turn as a whole: the axes that nothing holds are held at the node nearest to
    its centre, and its turning at another."""

    def __init__(self, nodes, elements, thickness: float, material, *, section: float,
                 held=(), plates: str = "rough", contact: bool = True) -> None:  # fmt: skip
        if plates not in PLATES:
            raise ValueError(f"plates: one of {PLATES}, got {plates!r}")
        self.shells = SolidShells(nodes, elements, material)
        x = self.shells.nodes
        self.thickness, self.section, self.plates = float(thickness), float(section), plates
        self.height = float(x[:, 2].max())
        if not abs(float(x[:, 2].min())) <= 1e-9 * self.height:
            raise ValueError("WallCrushing: the specimen stands on the plane z = 0")
        bulk, shear = material.moduli()
        self.young = 9.0 * bulk * shear / (3.0 * bulk + shear)
        self.ends = [np.flatnonzero(x[:, 2] <= 1e-9 * self.height),
                     np.flatnonzero(x[:, 2] >= (1.0 - 1e-9) * self.height)]  # fmt: skip
        share = np.repeat(self.shells.volumes / 8.0, 8)
        self._mass = np.repeat(
            np.bincount(self.shells.elements.ravel(), share, minlength=len(x)), 3
        )
        self._area = self._mass[::3] / self.thickness  # of wall, about, of each node
        self.contact = (
            WallContact(x, self.shells.elements, self.thickness, self.young / self.thickness)
            if contact else None
        )  # fmt: skip
        self.held = [(np.asarray(n, dtype=np.int64), int(axis)) for n, axis in held]
        if any(axis not in (0, 1) for _, axis in self.held):
            raise ValueError("held: the axes 0 and 1, along the plates")
        if plates == "smooth":
            self.held += self._rigid(x)
        self._basis = self._displacements(plates == "rough")
        self._ramp = 0.005 * self.thickness  # of the pressure of the plates
        self._pressing = 50.0 * self.young / self.thickness * self._area  # its stiffness
        self.walls: WallMesh | None = None

    def _rigid(self, x):
        """What smooth plates and sides leave to hold: two translations and a rotation."""
        free = [axis for axis in (0, 1) if all(a != axis for _, a in self.held)]
        centre = int(np.argmin(np.linalg.norm(x - x.mean(axis=0), axis=1)))
        out = [(np.array([centre]), axis) for axis in free]
        if len(free) == 2:
            away = x - x[centre]
            level = np.abs(away[:, 2]) <= 1e-9 * self.height
            far = int(np.argmax(np.linalg.norm(away[:, :2], axis=1) * level))
            out.append((np.array([far]), int(np.argmin(np.abs(away[far, :2])))))
        return out

    def _displacements(self, rough: bool) -> sp.csc_matrix:
        """The displacements allowed: the matrix from the unknowns to those of the nodes."""
        size = self.shells.nodes.size
        rows, columns, values, gone = [], [], [], []
        for nodes, axis in self.held:  # the last of them follows from the others
            dofs = 3 * nodes + axis
            rows += [int(dofs[-1])] * (len(dofs) - 1)
            columns += dofs[:-1].tolist()
            values += [-1.0] * (len(dofs) - 1)
            gone.append(int(dofs[-1]))
        if rough:
            gone += [int(3 * k + axis) for end in self.ends for k in end for axis in (0, 1)]
        keep = np.setdiff1d(np.arange(size), gone)
        basis = sp.csc_matrix((np.ones(len(keep)), (keep, keep)), shape=(size, size))
        basis = basis + sp.csc_matrix((values, (rows, columns)), shape=(size, size))
        return sp.csc_matrix(basis)[:, keep]

    # -- small strains -----------------------------------------------------------------------

    def modulus(self) -> float:
        """The modulus at small strains: the stress of the array per unit closure, its ends
        on the plates, glued along their normal."""
        u, forces = self._pressed()
        return float(u @ forces) / (self.section * self.height)

    def _pressed(self) -> tuple[np.ndarray, np.ndarray]:
        """The displacements of the nodes under a unit closure at small strains, and the
        forces that hold them (those of the plates, at the ends)."""
        stiffness = self.shells.evaluate(*self.shells.rest()).stiffness
        imposed = np.zeros(self.shells.nodes.size)
        imposed[3 * self.ends[1] + 2] = -self.height
        ends = np.concatenate([3 * e + 2 for e in self.ends])
        rows = sp.csr_matrix(self._basis)
        inner = np.setdiff1d(np.arange(rows.shape[1]), rows[ends].tocoo().col)
        basis = sp.csc_matrix(self._basis)[:, inner]
        matrix = sp.csc_matrix(basis.T @ stiffness @ basis)
        load = basis.T @ (stiffness @ imposed)
        u = imposed - basis @ SymmetricFactors(matrix).solve(load)
        return u, stiffness @ u

    def _first(self, x, d: float, viscosity: float) -> np.ndarray:
        """The first guess of the path, a closure ``d``: that of small strains, the ends into
        the plates by what gives the forces of the viscous walls."""
        u, forces = self._unit
        guess = x + d * u.reshape(-1, 3)
        k = self._pressing
        for sign, end in zip((1.0, -1.0), self.ends, strict=True):
            push = np.maximum(sign * forces[3 * end + 2], 0.0) * (d + viscosity) / k[end]
            far = push > 0.5 * self._ramp
            depth = np.where(far, push + 0.5 * self._ramp, np.sqrt(2.0 * self._ramp * push))
            guess[end, 2] -= sign * depth
        return guess

    # -- the forces of the plates and of the walls -------------------------------------------

    def _plates(self, x, top: float):
        """The energy, the forces, the stiffness (diagonal) of the two plates, and the force
        of the upper one: a pressure from nothing over a ramp of ``t / 200``, fifty times as
        stiff as the walls across their thickness."""
        ramp, k = self._ramp, self._pressing
        forces, stiffness = np.zeros(x.size), np.zeros(x.size)
        energy = upper = 0.0
        for sign, place in ((1.0, 0.0), (-1.0, top)):
            g = np.maximum(-sign * (x[:, 2] - place), 0.0)
            far = g > ramp
            energy += float(np.where(far, k * (0.5 * g * (g - ramp) + ramp**2 / 6.0),
                                     k * g**3 / (6.0 * ramp)).sum())  # fmt: skip
            force = np.where(far, k * (g - 0.5 * ramp), 0.5 * k * g * g / ramp)
            forces[2::3] -= sign * force
            stiffness[2::3] += np.where(far, k, k * g / ramp)
            upper = float(force.sum())
        return energy, forces, stiffness, upper

    def _increment(self, x, q, top: float, damping: float, since) -> _Found | None:
        """The minimum of the energy of an increment from the start ``(x, q)``, or None where
        Newton's method does not find one."""
        basis, predicted = self._basis, None
        factors = condensed = None
        for k in range(_ITERATIONS):
            self._count += 1
            state = self.shells.evaluate(x, q, predicted=predicted, damping=damping, since=since)
            if state is None:
                return None
            energy, forces, stiffness, upper = self._plates(x, top)
            matrix, touches = state.stiffness + sp.diags(stiffness), 0.0
            if self.contact is not None:
                walls = self.contact.evaluate(x)
                energy, forces, touches = energy + walls.energy, forces + walls.forces, walls.area
                if walls.stiffness is not None:
                    matrix = matrix + walls.stiffness
            left = basis.T @ (state.residual + forces)
            error = float(np.abs(left).max()) / max(float(np.abs(state.forces).max()), 1e-300)
            if k and error <= _TOLERANCE:
                return _Found(
                    x,
                    q,
                    state.strains,
                    energy + state.energy,
                    2.0 * state.viscous,
                    upper,
                    touches,
                    k,
                    factors.negative,
                    self._lowest(factors, condensed),
                )
            if not error < 1e6:
                return None
            condensed = sp.csc_matrix(basis.T @ matrix @ basis)
            try:
                factors = SymmetricFactors(condensed)
                solver = self._downhill(condensed) if factors.negative else factors
            except RuntimeError:  # a singular matrix
                return None
            if solver is None:
                return None
            du = -(basis @ solver.solve(left))
            if not (np.all(np.isfinite(du)) and np.abs(du).max() < 0.5 * self.height):
                return None
            dq, predicted = self.shells.advance(du)
            x, q = x + du.reshape(-1, 3), q + dq
        return None

    def _downhill(self, matrix) -> SymmetricFactors | None:
        """The factors of an indefinite matrix shifted by the masses of the nodes until it is
        positive, so that the iteration goes down the energy; the shift is kept for the next
        ones, smaller."""
        least = 1e-2 * self.young / self.height**2
        shift = max(least, 0.3 * self._shift)
        while shift < 1e12 * least:
            try:
                factors = SymmetricFactors(matrix + shift * self._weight)
                if not factors.negative:
                    self._shift = shift
                    return factors
            except RuntimeError:
                pass
            shift *= 8.0
        return None

    def _lowest(self, factors, matrix) -> float:
        """The least ratio of ``v . K v`` to the elastic norm of ``v``, from the lowest mode
        of the matrix (inverse iteration on two vectors, kept from one call to the next)."""
        v = self._modes
        for _ in range(5):
            v = np.stack([factors.solve(self._weight @ c) for c in v.T], axis=1)
            v = v @ np.linalg.inv(np.linalg.cholesky(v.T @ (self._weight @ v)).T)
        values, turn = np.linalg.eigh(v.T @ (matrix @ v))
        self._modes = v @ turn
        return float(values[0]) / self.shells.elastic_norm(self._basis @ self._modes[:, 0])

    # -- the path ----------------------------------------------------------------------------

    def crush(self, strain: float, *, step: float = 0.01, viscosity: float = 1e-3, keep=(),
              time_limit: float | None = None, progress=None) -> CrushingCurve:  # fmt: skip
        """Close the plates to the nominal ``strain`` (between 0 and 1), by increments of
        ``step`` at most. ``viscosity``: ``η`` (see the module); ``keep``: strains whose
        positions are kept (the increment that ends at or just beyond each); ``time_limit``:
        seconds after which the path stops where it is (``complete`` false, as where the
        increments become too small); ``progress``: a function called with the strain, the
        stress and the seconds after each increment."""
        if not 0.0 < strain < 1.0:
            raise ValueError("crush: a nominal strain between 0 and 1")
        if not (0.0 < step <= 1.0 and viscosity > 0.0):
            raise ValueError("crush: a positive step and a positive viscosity")
        started = time.monotonic()
        x, q = self.shells.rest()
        since = np.zeros((self.shells.n_elements, 8, 6))
        self._count, self._shift, self._unit = 0, 0.0, self._pressed()
        self._weight = sp.csc_matrix(self._basis.T @ sp.diags(self._mass) @ self._basis)
        self._modes = np.random.default_rng(1).normal(size=(self._basis.shape[1], 2))
        volume, area = self.section * self.height, float(self._area.sum())
        wanted = sorted(float(v) for v in keep)
        rows: list[tuple] = []
        out = CrushingCurve(*(np.zeros(0) for _ in range(5)))
        now, d, before = 0.0, min(step, strain), None
        limit, cautious, dissipated = math.inf, 0, 0.0
        while now < strain * (1.0 - 1e-12):
            checkpoint()
            late = time_limit is not None and time.monotonic() - started > time_limit
            if late or d < 1e-5 * step:
                log.warning("crushing stopped at the strain %.4g of %.4g (%s)", now, strain,
                            "time limit" if late else "increments too small")  # fmt: skip
                out.complete = False
                break
            d = min(d, strain - now)
            if before is None:
                guess = self._first(x, d, viscosity)
            else:
                guess = x + (x - before[0]) * (d / before[1])
            top = self.height * (1.0 - now - d)
            found = self._increment(guess, q, top, viscosity / d, since)
            if found is not None and self.contact is not None and not found.negative:
                found = None if self.contact.crossed(x, found.x) else found
            if found is None:
                out.refused, limit, cautious = out.refused + 1, 0.7 * d, _CAUTIOUS
                d *= 0.35
                continue
            rate = found.lowest - viscosity / d  # that of the walls alone: below 0, a snap
            slow = 0.6 * viscosity / max(-rate, 1e-30)  # as long as the snap allows
            if found.negative:  # a saddle
                out.refused += 1
                d = float(np.clip(slow, 0.15 * d, 0.6 * d))
                continue
            before = (x, d)
            x, q, since = found.x, found.q, found.strains
            now += d
            dissipated += found.dissipated
            stress = found.force / self.section
            rows.append((now, stress, found.energy / volume, dissipated / volume,
                         found.touches / area))  # fmt: skip
            while wanted and now >= wanted[0] * (1.0 - 1e-9):
                out.positions[wanted.pop(0)] = x.copy()
            if progress is not None:
                progress(now, stress, time.monotonic() - started)
            d = min(step, 1.6 * d) if found.iterations <= 5 else d
            d = 0.7 * d if found.iterations > 7 else d
            d = min(d, slow) if rate < 0.0 else d
            if cautious:
                d, cautious = min(d, limit), cautious - 1
        if rows:
            out.strain, out.stress, out.energy, out.dissipated, out.touches = np.array(rows).T
        out.iterations, out.seconds = self._count, time.monotonic() - started
        return out


def noisy_walls(walls: WallMesh, amplitude: float, seed=0) -> np.ndarray:
    """The nodes of a mesh of walls that are not flat: each pair of nodes that face each
    other across a wall moved along the line that joins them by a Gaussian distance of
    standard deviation ``amplitude`` (the thickness unchanged); the ends of the array, on the
    plates, stay flat."""
    shells = walls.shells
    pairs = np.unique(
        np.sort(np.concatenate([shells[:, [i, i + 4]] for i in range(4)]), axis=1), axis=0
    )
    x = walls.nodes
    across = x[pairs[:, 1]] - x[pairs[:, 0]]
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    move = np.random.default_rng(seed).normal(size=len(pairs))[:, None] * amplitude * across
    out, count = np.zeros_like(x), np.zeros(len(x))
    for side in (0, 1):
        np.add.at(out, pairs[:, side], move)
        np.add.at(count, pairs[:, side], 1.0)
    out /= np.maximum(count, 1.0)[:, None]
    low, high = x[:, 2].min(), x[:, 2].max()
    out[(x[:, 2] <= low + 1e-9 * (high - low)) | (x[:, 2] >= high - 1e-9 * (high - low))] = 0.0
    return x + out


def folded_array(
    model: MiuraOrigami,
    cells=(2, 2, 2),
    *,
    held: str = "",
    plates: str = "rough",
    material=None,
    divisions: tuple[int, int] = (10, 8),
    grading: float = 1.5,
    imperfection: float = 0.01,
    seed=0,
    contact: bool = True,
) -> WallCrushing:
    """A finite array of ``cells`` (along ``x``, ``y`` and ``z`` of the pattern) of the Miura
    honeycomb ``model`` between two plates normal to ``z``, the axis of its tubes.

    ``held``: the sides held, ``""``, ``"x"``, ``"y"`` or ``"xy"``: along ``y`` the two rows of
    joints that end the array, along ``x`` the joints that stand furthest out at the creases.
    ``material``: hyperelastic (by default the neo-Hookean solid of Young's modulus 1 and
    Poisson's ratio 0.475: the stresses are then fractions of ``E``). ``divisions``: the
    elements along a wall and along half a period of ``z`` (:func:`~morphogen.mesh.folded.
    folded_walls`): coarser ones raise the peaks, 6 and 5 by a seventh to a third; those next to
    a joint stay longer than the walls are thick (docs/theory.md, §517 and §518).
    ``imperfection``, ``seed``: see
    :func:`noisy_walls`, in thicknesses. The array comes with its mesh (``walls``)."""
    from morphogen.homogenization.materials import Material

    if set(held) - {"x", "y"}:
        raise ValueError(f"held: '', 'x', 'y' or 'xy', got {held!r}")
    if imperfection < 0.0:
        raise ValueError("imperfection: zero or more, in thicknesses of the walls")
    nx, ny, nz = (int(v) for v in np.broadcast_to(np.asarray(cells, dtype=int), (3,)))
    walls = folded_walls(model, (nx, ny, nz), divisions=divisions, grading=grading, array=True)
    fold = model.fold
    if material is None:
        material = Material(young=1.0, poisson=0.475, hyperelasticity={"model": "neo_hookean"})
    levels = walls.nodes[walls.joint_nodes(walls.columns()[0])[:, 0], 2]
    crease = np.rint(levels / fold.half_depth).astype(int)
    at_crease = np.abs(levels - crease * fold.half_depth) <= 1e-9 * fold.half_depth
    sides = []
    for p, q in walls.columns():
        joint = walls.joint_nodes((p, q))
        if "y" in held and q - p in (-1, 2 * ny - 1):
            sides += [(nodes, 1) for nodes in joint]
        if "x" in held and p + q in (0, 2 * nx):  # furthest out: at the even or odd creases
            odd = 0 if p + q == 0 else 1
            sides += [(joint[k], 0) for k in np.flatnonzero(at_crease & (crease % 2 == odd))]
    nodes = noisy_walls(walls, imperfection * walls.thickness, seed)
    section = 4.0 * nx * ny * fold.half_length * fold.height
    out = WallCrushing(nodes, walls.shells, walls.thickness, material, section=section,
                       held=sides, plates=plates, contact=contact)  # fmt: skip
    out.walls = walls
    return out
