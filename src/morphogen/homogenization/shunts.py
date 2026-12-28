"""Piezoelectric patches wired to a circuit: the shunted cells of vibration energy harvesting and
damping.

A piezoelectric phase with electrodes turns part of the elastic energy of a wave into charge. In
its nodes the electric potential ``phi`` joins the displacement, with the law of
:mod:`morphogen.homogenization.coupled`,

    sigma = C eps + e^T grad phi,      D = e eps - kappa grad phi,

the metal around it an equipotential or grounded. Each pair of electrodes
(:class:`Electrodes`: one potential ``V`` for the live ones, zero for the others) is closed by
a circuit of admittance ``Y(omega)`` (:class:`Shunt`: a resistance, an inductance, a capacitance).
The charge ``Q`` that the patch puts on its electrode flows through it, ``i omega Q = -Y V``, so
that the degrees of freedom ``(u, phi, V)`` of the cell have the symmetric matrix

    [K_uu* - omega^2 M     K_uphi                    ]
    [K_phiu               -K_phiphi - Y / (i omega)  ],

the admittance on the diagonal of ``V`` alone. A cell so wired is one more element of a row
(:class:`PiezoCell`): its Bloch waves by
:func:`~morphogen.homogenization.attenuation.bloch_attenuation`, the shares of the power of a wave
by :func:`~morphogen.homogenization.rows.row_scattering`, with that of the load resistances,
``|V|^2 / 2R``, counted apart: the power harvested. An inductance and the capacitance of the
patch make a resonator, tuned at ``omega = 1 / sqrt(L C)`` (:func:`tuned_inductance`), without the
mass of a mechanical one.

The faces that end the cell must be free of piezoelectric phases; the potential is that of
quasi-static fields (waves much longer than light: any vibration)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla

from morphogen.homogenization.condensed import (
    CondensedCell,
    LoadedCell,
    LoadedCondensedCell,
    cell_mesh,
)

SIDES = tuple(sign + name for name in "xyz" for sign in "+-")
CONNECTIONS = ("parallel", "series")
#: What is held still where a capacitance is computed: the whole cell or its two end faces
HELD = ("cell", "ends")


@dataclass(frozen=True)
class Shunt:
    """The circuit between the two electrodes of a patch: a load ``resistance``, an
    ``inductance`` (whose wire has the ``inductor_resistance``, in series with it) and a
    ``capacitance`` (negative: a synthetic one, which softens the patch), those not given left
    out, in ``"parallel"`` or in ``"series"``. A resistance of zero in parallel is a short
    circuit; no element at all, an open one."""

    resistance: float | None = None
    inductance: float | None = None
    capacitance: float | None = None
    connection: str = "parallel"
    inductor_resistance: float = 0.0

    def __post_init__(self) -> None:
        if self.connection not in CONNECTIONS:
            raise ValueError(f"shunt: connection: among {', '.join(CONNECTIONS)}")
        for name in ("resistance", "inductance"):
            value = getattr(self, name)
            if value is not None and not (np.isfinite(value) and value >= 0.0):
                raise ValueError(f"shunt: {name}: non-negative, got {value!r}")
        if self.capacitance is not None and not np.isfinite(self.capacitance):
            raise ValueError(f"shunt: capacitance: finite, got {self.capacitance!r}")
        if not (np.isfinite(self.inductor_resistance) and self.inductor_resistance >= 0.0):
            raise ValueError("shunt: inductor_resistance: non-negative")
        if self.inductance is None and self.inductor_resistance:
            raise ValueError("shunt: inductor_resistance: that of an inductance, not given")

    def _branches(self, omega: float) -> list[complex]:
        """The impedances of the elements given: the load, the inductor, the capacitor."""
        z: list[complex] = []
        if self.resistance is not None:
            z.append(complex(self.resistance))
        if self.inductance is not None:
            z.append(self.inductor_resistance + 1j * omega * self.inductance)
        if self.capacitance is not None:
            c = self.capacitance
            z.append(1.0 / (1j * omega * c) if c else complex(np.inf))
        return z

    def admittance(self, omega: float) -> complex:
        """The admittance at the angular frequency ``omega`` (infinite: a short circuit)."""
        z = self._branches(omega)
        if not z:
            return 0.0j
        if self.connection == "series":
            total = sum(z)
            return 0.0j if np.isinf(total) else (complex(np.inf) if total == 0 else 1.0 / total)
        if any(v == 0 for v in z):
            return complex(np.inf)
        return sum((0.0j if np.isinf(v) else 1.0 / v) for v in z)

    def harvested(self, omega: float, voltage: complex) -> float:
        """The mean power in the load resistance under the ``voltage`` (its amplitude)."""
        if not self.resistance:
            return 0.0
        if self.connection == "parallel":
            return 0.5 * abs(voltage) ** 2 / self.resistance
        return 0.5 * self.resistance * abs(self.admittance(omega) * voltage) ** 2


@dataclass(frozen=True)
class Electrodes:
    """A pair of electrodes of a cell: the ``live`` parts, wired together (one potential), and
    the ``ground``. Each is a list of parts: ``(phase, side)``, the nodes of a piezoelectric
    phase on its plane furthest along ``side`` (``"+z"``, ``"-x"``...), or a function of the
    positions (n x 3) that tells which nodes of the piezoelectric phases it holds. A bimorph
    whose metal core is grounded, its patches of phases 1 (above) and 2 (below), has ``live =
    [(1, "+z"), (2, "-z")]`` and ``ground = [(1, "-z"), (2, "+z")]``."""

    live: tuple
    ground: tuple

    def __post_init__(self) -> None:
        for name in ("live", "ground"):
            value = getattr(self, name)
            if callable(value) or (len(value) == 2 and isinstance(value[1], str)):
                value = (value,)
            parts = []
            for part in value:
                if not callable(part):
                    if len(part) != 2 or part[1] not in SIDES:
                        raise ValueError(f"electrodes: {name}: parts (phase, side), the side among "
                                         f"{', '.join(SIDES)}, got {part!r}")  # fmt: skip
                    part = (int(part[0]), str(part[1]))
                parts.append(part)
            if not parts:
                raise ValueError(f"electrodes: {name}: at least one part")
            object.__setattr__(self, name, tuple(parts))


def _pairs(electrodes) -> tuple[Electrodes, ...]:
    if isinstance(electrodes, Electrodes):
        return (electrodes,)
    pairs = tuple(electrodes)
    if not pairs or not all(isinstance(e, Electrodes) for e in pairs):
        raise TypeError("electrodes: an Electrodes, or a list of them")
    return pairs


def _reference_gradients(order: int, bary: np.ndarray) -> np.ndarray:
    """The derivatives of the shapes of a tetrahedron along the three edges from its first
    corner (points x shapes x 3) at barycentric points."""
    from morphogen.mesh.tetra import TET_EDGES

    slopes = np.vstack([-np.ones(3), np.eye(3)])
    if order == 1:
        return np.broadcast_to(slopes, (len(bary), 4, 3))
    out = np.empty((len(bary), 10, 3))
    for i in range(4):
        out[:, i] = (4.0 * bary[:, i, None] - 1.0) * slopes[i]
    for k, (i, j) in enumerate(TET_EDGES):
        out[:, 4 + k] = 4.0 * (bary[:, i, None] * slopes[j] + bary[:, j, None] * slopes[i])
    return out


class PiezoCell(CondensedCell):
    """A cell condensed on its two faces whose piezoelectric phases have ``electrodes`` (one
    pair or several): its potentials are condensed with its interior but for those of the
    electrodes, which :meth:`close` ties to their circuits. ``dielectric_losses`` (``{phase:
    tan delta}``): the permittivity of a phase times ``1 - i tan delta``."""

    def __init__(self, mesh, materials, axis: int = 0, *, electrodes, dielectric_losses=None,
                 what: str = "a piezoelectric cell", **options):  # fmt: skip
        super().__init__(mesh, materials, axis, what=what, **options)
        self.electrodes = _pairs(electrodes)
        m = self.mesh
        active = [p for p in np.unique(m.phase) if self._piezoelectric(int(p))]
        if not active:
            raise ValueError(f"{what}: electrodes: no phase has piezoelectric coefficients "
                             "(coupling: {piezoelectric: ...})")  # fmt: skip
        for p in active:
            if materials[int(p)].permittivity is None:
                raise ValueError(f"{what}: give the permittivity of the piezoelectric phase {p}")
        self._active = np.flatnonzero(np.isin(m.phase, active))
        on_ends = np.unique(m.elements[self._active])
        x = m.nodes[on_ends, self.axis]
        tol = m.tolerance()
        if np.any(x <= m.lower[self.axis] + tol) or np.any(x >= m.upper[self.axis] - tol):
            raise ValueError(f"{what}: a piezoelectric phase reaches an end face of the cell: end "
                             "the cell in another phase")  # fmt: skip
        self._potentials(dielectric_losses or {})

    def _piezoelectric(self, phase: int) -> bool:
        coupling = self.materials[phase].coupling
        return coupling is not None and getattr(coupling, "piezoelectric", None) is not None

    def _nodes_of(self, parts) -> np.ndarray:
        """The nodes of the piezoelectric phases on the parts of an electrode."""
        m = self.mesh
        found = []
        for part in parts:
            if callable(part):
                nodes = np.unique(m.elements[self._active])
                nodes = nodes[np.asarray(part(m.nodes[nodes]), dtype=bool)]
            else:
                phase, side = part
                inside = self._active[m.phase[self._active] == phase]
                if inside.size == 0:
                    raise ValueError(f"{self.what}: electrodes: the phase {phase} is not a "
                                     "piezoelectric phase of the cell")  # fmt: skip
                nodes = np.unique(m.elements[inside])
                x = m.nodes[nodes, "xyz".index(side[1])]
                level = x.max() if side[0] == "+" else x.min()
                nodes = nodes[np.abs(x - level) <= m.tolerance()]
            if nodes.size == 0:
                raise ValueError(f"{self.what}: electrodes: no node on {part!r}")
            found.append(nodes)
        return np.unique(np.concatenate(found))

    def _potentials(self, losses: dict) -> None:
        """The matrices of the potentials (free ones, then one per pair of electrodes) and
        their coupling with the displacements."""
        from morphogen.homogenization.bloch import _STRAINS
        from morphogen.homogenization.coupled import coupled_law
        from morphogen.homogenization.fe import GAUSS

        m, chosen = self.mesh, self._active
        elements = m.elements[chosen]
        points, weights = GAUSS[m.order]
        slopes = _reference_gradients(m.order, np.asarray(points, dtype=float))
        jac = np.einsum("eni,qnj->eqij", m.nodes[elements], slopes)
        det = np.linalg.det(jac)
        gradients = np.einsum("qnj,eqji->eqni", slopes, np.linalg.inv(jac))
        volume = np.abs(det) * np.asarray(weights, dtype=float) / 6.0
        phases = m.phase[chosen]
        e, kappa = np.zeros((len(chosen), 3, 6)), np.zeros((len(chosen), 3, 3), dtype=complex)
        cells = None if m.orientations is None else m.cell
        for p in np.unique(phases):
            tangent = float(losses.get(int(p), 0.0))
            if not (np.isfinite(tangent) and tangent >= 0.0):
                raise ValueError(f"{self.what}: dielectric losses: non-negative, got {tangent!r}")
            sel = np.flatnonzero(phases == p)
            grains = np.zeros(sel.size, int) if cells is None else np.asarray(cells)[chosen[sel]]
            for grain in np.unique(grains):
                euler = None if cells is None else m.orientations[grain]
                law, _ = coupled_law(self.materials[int(p)], "piezoelectric", euler)
                e[sel[grains == grain]] = law[6:9, :6]
                kappa[sel[grains == grain]] = -law[6:9, 6:9] * (1.0 - 1j * tangent)
        strains = np.einsum("eqni,ivc->eqvnc", gradients, _STRAINS)
        size = elements.shape[1]
        strains = strains.reshape(*strains.shape[:3], 3 * size)
        k_pu = np.einsum("eq,eqai,eiv,eqvb->eab", volume, gradients, e, strains, optimize=True)
        k_pp = np.einsum("eq,eqai,eij,eqbj->eab", volume, gradients, kappa, gradients,
                         optimize=True)  # fmt: skip
        n = m.n_nodes
        rows = np.repeat(elements, 3 * size, axis=1).ravel()
        cols = np.tile((3 * elements[:, :, None] + np.arange(3)).reshape(len(chosen), -1),
                       (1, size)).ravel()  # fmt: skip
        coupling = sp.csr_matrix((k_pu.ravel(), (rows, cols)), shape=(n, 3 * n))
        rows = np.repeat(elements, size, axis=1).ravel()
        cols = np.tile(elements, (1, size)).ravel()
        dielectric = sp.csr_matrix((k_pp.ravel(), (rows, cols)), shape=(n, n))
        # the nodes of the potentials: grounded, of an electrode, or free
        count = len(self.electrodes)
        t = self.t_nodes.tocsr()
        carried = np.asarray(np.abs(t[np.unique(elements)]).sum(axis=0)).ravel() > 0.0
        role = np.where(carried, 0, -1)  # -1: no potential, 0: free, k + 1: electrode, -2: ground
        for k, pair in enumerate(self.electrodes):
            live = np.asarray(np.abs(t[self._nodes_of(pair.live)]).sum(axis=0)).ravel() > 0.0
            ground = np.asarray(np.abs(t[self._nodes_of(pair.ground)]).sum(axis=0)).ravel() > 0.0
            if np.any(live & (ground | (role == -2))) or np.any(role[live] > 0):
                raise ValueError(f"{self.what}: electrodes: a live electrode touches another one")
            if np.any(role[ground] > 0):
                raise ValueError(f"{self.what}: electrodes: a ground touches a live electrode")
            role[live], role[ground] = k + 1, -2
        free = np.flatnonzero(role == 0)
        place = np.full(role.size, -1)
        place[free] = np.arange(free.size)
        for k in range(count):
            place[role == k + 1] = free.size + k
        known = np.flatnonzero(place >= 0)
        select = sp.csr_matrix((np.ones(known.size), (known, place[known])),
                               shape=(role.size, free.size + count))  # fmt: skip
        whole = (t.T @ dielectric @ t).tocoo()
        joined = sp.csr_matrix((np.ones(whole.nnz), (whole.row, whole.col)), shape=whole.shape)
        _, body = csgraph.connected_components(joined, directed=False)
        if np.setdiff1d(body[carried], body[role == -2]).size:
            raise ValueError(f"{self.what}: electrodes: a piezoelectric body without a ground")
        reduce = (t @ select).tocsr()
        coupling = (reduce.T @ coupling @ self._t).tocsr()
        dielectric = (reduce.T @ dielectric @ reduce).tocsr()
        # potentials in a unit that makes the two matrices comparable
        stiff = float(np.abs(self.problem.table.matrices).max())
        self._unit = float(np.sqrt(stiff / np.abs(kappa).max()))
        if not np.any(dielectric.data.imag):
            dielectric = dielectric.real
        self._coupling, self._dielectric = coupling * self._unit, dielectric * self._unit**2
        base = self.mass.shape[0]
        self._free_potentials = base + np.arange(free.size)
        self._live = base + free.size + np.arange(count)
        self.inner = np.concatenate([self.inner, self._free_potentials])

    def dynamic(self, omega: float) -> sp.csr_matrix:
        mechanical = super().dynamic(omega)
        return sp.bmat([[mechanical, self._coupling.T], [self._coupling, -self._dielectric]],
                       format="csr")  # fmt: skip

    def condense(self, omega: float) -> np.ndarray:
        """The matrix of the two faces and of the potentials of the electrodes (in volts), as
        in open circuit."""
        ends = np.concatenate([self.lefts, self.rights, self._live])
        reduced = self._condense(omega, ends)
        n = 2 * self.n_face
        reduced[n:] /= self._unit
        reduced[:, n:] /= self._unit
        return reduced

    def close(self, reduced: np.ndarray, omega: float, shunts) -> tuple[np.ndarray, np.ndarray]:
        """The electrodes of the matrix of :meth:`condense` tied to their ``shunts`` (one per
        pair, None: open): the matrix of the two faces, and that which gives the voltages from
        their displacements."""
        n = 2 * self.n_face
        admittance = np.array([0.0 if s is None else s.admittance(omega) for s in shunts])
        voltages = np.zeros((len(admittance), n), dtype=complex)
        on = np.flatnonzero(~np.isinf(admittance))
        if on.size == 0:
            return reduced[:n, :n], voltages
        at = n + on
        own = reduced[np.ix_(at, at)] - np.diag(admittance[on] / (1j * omega))
        voltages[on] = -np.linalg.solve(own, reduced[at][:, :n])
        return reduced[:n, :n] + reduced[:n][:, at] @ voltages[on], voltages

    def blocks(self, omega: float, shunts=None):
        """``D_LL, D_LR, D_RL, D_RR`` at ``omega``, the electrodes on their ``shunts``."""
        return self.split(self.close(self.condense(omega), omega, self.shunts_of(shunts))[0])

    def shunts_of(self, shunts) -> tuple:
        """The circuits of the pairs of electrodes, from one for all or one per pair."""
        count = len(self.electrodes)
        if shunts is None or isinstance(shunts, Shunt):
            return (shunts,) * count
        shunts = tuple(shunts)
        if len(shunts) != count or not all(s is None or isinstance(s, Shunt) for s in shunts):
            raise ValueError(f"{self.what}: shunts: one Shunt (or None) per pair of electrodes "
                             f"({count})")  # fmt: skip
        return shunts

    def capacitances(self, held: str = "cell") -> np.ndarray:
        """The capacitance matrix of the electrodes, the whole ``cell`` held still (clamped) or
        its two ``ends`` only, the rest at its static equilibrium."""
        if held not in HELD:
            raise ValueError(f"{self.what}: held: among {', '.join(HELD)}, got {held!r}")
        if held == "ends":
            return -np.real(self.condense(0.0)[2 * self.n_face :, 2 * self.n_face :])
        size = self._dielectric.shape[0]
        live = np.arange(size - len(self.electrodes), size)
        free = np.arange(size - len(self.electrodes))
        k = self._dielectric.tocsr()
        c = k[live][:, live].toarray()
        if free.size:
            inside = spla.splu(k[free][:, free].tocsc())
            c = c - k[live][:, free] @ inside.solve(k[free][:, live].toarray())
        return np.real(c) / self._unit**2


def wired_cell(mesh, materials, axis: int, electrodes, shunts, *, dielectric_losses=None,
               what: str, **options) -> tuple[CondensedCell, tuple]:  # fmt: skip
    """A condensed cell, a :class:`PiezoCell` if it has ``electrodes``, and what its ``blocks``
    take after the frequency: its shunts, checked, or nothing. A loaded cell brings its own
    materials."""
    if isinstance(mesh, LoadedCell):
        if electrodes is not None:
            raise ValueError(f"{what}: electrodes: cells in their natural state")
        if options.pop("dtemp", 0.0) or options.pop("integration", "full") != "full":
            raise ValueError(f"{what}: the temperature and the integration of a loaded cell are "
                             "those of its loading path")  # fmt: skip
        return LoadedCondensedCell(mesh, axis, what=what, **options), ()
    if electrodes is None:
        if shunts is not None or dielectric_losses:
            raise ValueError(f"{what}: shunts and dielectric losses need electrodes")
        return CondensedCell(mesh, materials, axis, what=what, **options), ()
    cell = PiezoCell(mesh, materials, axis, electrodes=electrodes, what=what,
                     dielectric_losses=dielectric_losses, **options)  # fmt: skip
    return cell, (cell.shunts_of(shunts),)


def patched_beam(length: float, thickness: float, patch: float, patch_thickness: float, *,
                 width: float, both: bool = True, elements: int = 12):  # fmt: skip
    """A cell of a beam along x with a piezoelectric patch in its middle, on its upper face or on
    ``both``: its mesh (10-node tetrahedra, graded towards the ends of the patches) and the
    :class:`Electrodes` that wire the patches in parallel, the outer faces live, the inner ones
    grounded. The phases: 0 the beam, of the ``length`` and ``thickness`` of a cell, 1 the upper
    patch and 2 the lower one, of the length ``patch`` and of the thickness ``patch_thickness``,
    both poled along z; all of the same ``width`` along y. ``elements``: along the patch."""
    from morphogen.homogenization.bloch import voxel_tet_mesh
    from morphogen.image import VoxelImage
    from morphogen.mesh.tetra import TetMesh

    values = {"length": length, "thickness": thickness, "patch": patch,
              "patch_thickness": patch_thickness, "width": width}  # fmt: skip
    for name, value in values.items():
        if not (np.isfinite(value) and value > 0.0):
            raise ValueError(f"patched_beam: {name}: positive, got {value!r}")
    if not patch < length:
        raise ValueError("patched_beam: patch: shorter than the cell")
    n = int(elements)
    if n < 2:
        raise ValueError("patched_beam: elements: at least 2 along the patch")
    side = 0.5 * (length - patch)
    beside = max(2, min(n, int(np.ceil(n * side / patch))))
    ends = np.linspace(0.0, side, beside + 1)
    middle = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n + 1))
    xs = np.concatenate([ends[:-1], side + patch * middle, length - ends[::-1][1:]])
    below = patch_thickness if both else 0.0
    zs = below + np.array([0.0, 0.5 * thickness, thickness, thickness + patch_thickness])
    zs = np.append(0.0, zs) if both else zs
    data = np.full((xs.size - 1, 1, zs.size - 1), 3, np.uint8)
    data[:, :, int(both) : int(both) + 2] = 0
    data[beside:-beside, :, -1] = 1
    if both:
        data[beside:-beside, :, 0] = 2
    size = np.array([length, width, zs[-1]])
    image = VoxelImage(data, tuple(size / np.array(data.shape)), periodic=True)
    mesh = voxel_tet_mesh(image, [0, 1, 2] if both else [0, 1])
    nodes = mesh.nodes.copy()
    nodes[:, 0] = np.interp(nodes[:, 0], np.linspace(0.0, length, xs.size), xs)
    nodes[:, 2] = np.interp(nodes[:, 2], np.linspace(0.0, zs[-1], zs.size), zs)
    mesh = TetMesh(nodes, mesh.elements, mesh.phase, mesh.lower, mesh.upper, periodic=True)
    live, ground = [(1, "+z")], [(1, "-z")]
    if both:
        live.append((2, "-z"))
        ground.append((2, "+z"))
    return mesh.quadratic(), Electrodes(live=tuple(live), ground=tuple(ground))


def patch_capacitance(sample, materials, electrodes, *, axis: int = 0, free=(), order=None,
                      phases=None, held: str = "cell") -> np.ndarray:  # fmt: skip
    """The capacitances of the ``electrodes`` of a cell (farads if its lengths are in metres and
    its permittivities in F/m; a cell periodic across the row: per period): one value per pair,
    wired apart from each other. ``held``: what does not move, the whole ``"cell"`` (the clamped
    capacitance) or its two ``"ends"``. A patch bonded to a beam still thins and bends it, which
    adds to its charge: tune an inductance (:func:`tuned_inductance`) with the capacitance of
    the second kind."""
    cell = PiezoCell(cell_mesh(sample, order, phases, "patch_capacitance"), materials, axis,
                     free=free, electrodes=electrodes, what="patch_capacitance")  # fmt: skip
    return np.diag(cell.capacitances(held)).copy()


def tuned_inductance(capacitance, omega) -> np.ndarray | float:
    """The inductance that resonates with a ``capacitance`` at the angular frequency ``omega``:
    ``1 / (omega^2 C)`` (that of a patch: :func:`patch_capacitance`)."""
    value = 1.0 / (np.asarray(omega, dtype=float) ** 2 * np.asarray(capacitance, dtype=float))
    return float(value) if np.ndim(value) == 0 else value
