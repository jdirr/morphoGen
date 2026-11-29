"""Periodic plates: the stiffness of a plate whose structure is periodic in its plane, by the
finite elements of its cell through its whole thickness (Kirchhoff–Love homogenization).

A plate normal to ``z``, periodic along ``x`` and ``y``, its cell ``Y = ω × (z0, z1)``
through its whole thickness ``h``: under the membrane strains ``E`` and the curvatures ``K``
of its reference plane ``z = zr`` (its middle, unless given), the displacement is

    u_a = (E_ab + (z - zr) K_ab) x_b + w_a,   u_3 = -1/2 K_ab x_a x_b + w_3,

the fluctuation ``w`` periodic along ``x`` and ``y``, the faces ``z0`` and ``z1`` free. The
strain of the first part is ``E + (z - zr) K`` in the plane and nothing across it: the
strain of Kirchhoff and Love. The resultants per unit area of the plate,

    N_ab = h <s_ab>,   M_ab = h <(z - zr) s_ab>

(``<.>`` the mean over the cell, the pores included), follow the generalized strains
linearly,

    [N]   [A    B] [E]
    [M] = [B^T  D] [K],

in the notation of laminates (components 11, 22, 12 and the engineering shears ``2 E12``,
``2 K12``): the stiffness of the plate, symmetric and positive, its energy per unit area
``1/2 (E.A.E + 2 E.B.K + K.D.K)``. ``B`` couples the stretching and the bending: zero for a
cell symmetric about its reference plane, symmetric for a laminate, any 3 x 3 matrix for
other cells. A change of temperature ``dT`` adds the thermal resultants ``dT (N^T, M^T)``;
a free plate stretches and bends by ``-dT [[A, B], [B^T, D]]^-1 (N^T, M^T)`` — the
curvature of a bimetallic strip (Timoshenko). The swelling of phases that absorb a species
(moisture, a solvent) does the same per unit content: the curvatures of hygromorphs.

**Method.** The loads of the six unit generalized strains are those of their displacements
(quadratic, interpolated exactly by 10-node tetrahedra), the fluctuations periodic along
``x`` and ``y`` (:func:`~morphogen.homogenization.fe.periodic_map` with ``axes=(0, 1)``),
the faces along ``z`` left free. With ``u_i`` the displacement of the generalized strain
``i``, the stiffness is ``u_i.K.u_j / |w|`` and the thermal resultants ``-u_i.f / |w|``,
``K`` the stiffness of the mesh, ``f`` the forces of a unit change of temperature and
``|w|`` the area of the cell (the thermal resultants as Levin's formula has them, without
another solution). A plate of homogeneous layers, a laminate, has a fluctuation along ``z``
only, quadratic in each layer: on a mesh whose faces follow the layers the 10-node
tetrahedra give the stiffness of the classical theory of laminates (``A = sum Q_k h_k``,
``B`` and ``D`` the moments of the reduced stiffnesses ``Q_k`` of the layers) to round-off.

References: D. Caillerie, Math. Methods Appl. Sci. 6 (1984) 159; R. V. Kohn, M. Vogelius,
Int. J. Solids Struct. 20 (1984) 333; T. Lewinski, J. J. Telega, Plates, Laminates and
Shells: Asymptotic Analysis and Homogenization (2000); A. Lebee, K. Sab, Int. J. Solids
Struct. 48 (2011) 2878; S. Timoshenko, J. Opt. Soc. Am. 11 (1925) 233.
"""

from __future__ import annotations

import time

import numpy as np

from morphogen.homogenization.fe import (
    GAUSS,
    FEElasticProblem,
    FEThermalProblem,
    _thermal_forces,
    periodic_map,
)
from morphogen.homogenization.materials import Material, material_table
from morphogen.mesh.tetra import TetMesh

__all__ = [
    "CONDUCTANCE_ENTRIES",
    "GENERALIZED",
    "LAMINATE",
    "PlateConduction",
    "PlateProblem",
    "conductance_entries",
    "plate_cell",
    "plate_conductance",
    "plate_displacements",
    "plate_entries",
    "plate_entry_names",
    "plate_permeance",
    "plate_stiffness",
]

#: the generalized strains of a plate: membrane strains and curvatures (engineering shears)
GENERALIZED = ("E11", "E22", "E12", "K11", "K22", "K12")


def plate_displacements(nodes, lower, upper, reference: float | None = None) -> np.ndarray:
    """The displacements of the six unit generalized strains of a plate normal to ``z``
    (:data:`GENERALIZED`: ``E11``, ``E22``, ``2 E12``, ``K11``, ``K22``, ``2 K12``) at
    ``nodes``, the in-plane coordinates from the centre of the box ``lower``-``upper`` and
    ``z`` from the reference plane (its middle by default): ``(6, n, 3)``."""
    nodes = np.asarray(nodes, dtype=float).reshape(-1, 3)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    zr = 0.5 * (lower[2] + upper[2]) if reference is None else float(reference)
    x = nodes[:, 0] - 0.5 * (lower[0] + upper[0])
    y = nodes[:, 1] - 0.5 * (lower[1] + upper[1])
    z = nodes[:, 2] - zr
    out = np.zeros((6, len(nodes), 3))
    out[0, :, 0] = x
    out[1, :, 1] = y
    out[2, :, 0], out[2, :, 1] = 0.5 * y, 0.5 * x
    out[3, :, 0], out[3, :, 2] = z * x, -0.5 * x * x
    out[4, :, 1], out[4, :, 2] = z * y, -0.5 * y * y
    out[5, :, 0], out[5, :, 1], out[5, :, 2] = 0.5 * z * y, 0.5 * z * x, -0.5 * x * y
    return out


class PlateProblem(FEElasticProblem):
    """The cell of a plate normal to ``z`` on a tetrahedral mesh of its box: periodic along
    ``x`` and ``y``, free on its faces along ``z`` (see the module). The void phases and the
    parts of the box left out of the mesh are holes or the empty cells of a core."""

    def __init__(self, mesh: TetMesh, materials: dict[int, Material], *,
                 reference: float | None = None, solver: str = "auto", tol: float = 1e-8,
                 maxiter: int | None = None, regularization: float = 1e-12,
                 integration: str = "full") -> None:  # fmt: skip
        if not isinstance(mesh, TetMesh):
            raise TypeError("the cell of a plate is a TetMesh (see morphogen.mesh.conforming)")
        if mesh.whole:
            raise ValueError("whole periodic cells are periodic along the three axes: mesh "
                             "the cell of the plate in its box (cells='box')")  # fmt: skip
        super().__init__(mesh, materials, "periodic", solver=solver, tol=tol, maxiter=maxiter,
                         regularization=regularization, integration=integration)  # fmt: skip
        self.lower = np.asarray(mesh.lower, dtype=float)
        self.upper = np.asarray(mesh.upper, dtype=float)
        size = self.upper - self.lower
        self.thickness = float(size[2])
        self.area = float(size[0] * size[1])
        middle = 0.5 * (self.lower[2] + self.upper[2])
        self.reference = middle if reference is None else float(reference)
        self._displacements = None

    def unit_displacements(self) -> np.ndarray:
        """The displacements of the six unit generalized strains, ``(3 n, 6)`` (the
        columns in the order of :data:`GENERALIZED`)."""
        if self._displacements is None:
            k = self._stiffness()
            columns, self.infos = [], []
            lifts = plate_displacements(self.mesh.nodes, self.lower, self.upper, self.reference)
            for lift in lifts:
                u = lift.ravel()
                w, info = self._solve(("plate",), -(k @ u))
                columns.append(u + w)
                self.infos.append(info)
            self._displacements = np.stack(columns, axis=1)
        return self._displacements

    def stiffness(self) -> np.ndarray:
        """The stiffness ``[[A, B], [B^T, D]]`` of the plate (6 x 6)."""
        if self.empty:
            return np.zeros((6, 6))
        u = self.unit_displacements()
        abd = u.T @ (self._stiffness() @ u) / self.area
        return 0.5 * (abd + abd.T)

    def _resultants(self, table) -> np.ndarray | None:
        """The resultants of the plate held flat (6) under the eigenstrains of a material
        table (those of its unit change), or None without any."""
        if self.empty or table.eigen is None or not np.any(table.eigen):
            return None
        m = self.mesh
        gp, gw = GAUSS[m.order]
        forces, _ = _thermal_forces(m.nodes, m.elements, m.order, np.ascontiguousarray(table.mat),
                                    table.matrices, table.eigen, gp, gw)  # fmt: skip
        return -(self.unit_displacements().T @ forces) / self.area

    def thermal_resultants(self) -> np.ndarray | None:
        """The resultants ``(N^T, M^T)`` of a unit change of temperature of the plate held
        flat (6), or None when no phase expands."""
        return None if self.empty else self._resultants(self.table)

    def swelling_resultants(self, materials: dict[int, Material]) -> np.ndarray | None:
        """The resultants of a unit content of an absorbed species, the plate held flat (6),
        each material swelling by its ``swelling``; None when none swells."""
        if self.empty or not any(m.swelling is not None for m in materials.values()):
            return None
        from morphogen.homogenization.poroelastic import swelling_materials

        m = self.mesh
        table = material_table(m.phase, swelling_materials(materials), self.physics,
                               grains=m.cell, orientations=m.orientations)  # fmt: skip
        return self._resultants(table)


class PlateConduction(FEThermalProblem):
    """The cell of a plate normal to ``z`` for a transport phenomenon (heat, or ``physics``
    any other of :data:`~morphogen.homogenization.materials.TRANSPORT`), periodic along
    ``x`` and ``y``: its faces along ``z`` insulated under the gradients of its plane (its
    sheet conductance), or at the potentials 0 and 1 across it, the fluctuation zero on them
    (its conductance across). The phases that do not conduct are left out as pores."""

    def __init__(self, mesh: TetMesh, materials: dict[int, Material], *,
                 physics: str = "thermal", solver: str = "auto", tol: float = 1e-8,
                 maxiter: int | None = None, regularization: float = 1e-12) -> None:  # fmt: skip
        if not isinstance(mesh, TetMesh):
            raise TypeError("the cell of a plate is a TetMesh (see morphogen.mesh.conforming)")
        if mesh.whole:
            raise ValueError("whole periodic cells are periodic along the three axes: mesh "
                             "the cell of the plate in its box (cells='box')")  # fmt: skip
        super().__init__(mesh, materials, "periodic", solver=solver, tol=tol, maxiter=maxiter,
                         regularization=regularization, physics=physics)  # fmt: skip
        self.lower = np.asarray(mesh.lower, dtype=float)
        self.upper = np.asarray(mesh.upper, dtype=float)
        size = self.upper - self.lower
        self.thickness = float(size[2])
        self.area = float(size[0] * size[1])

    def _reduction(self, key):
        if key[0] != "plate_across":
            return super()._reduction(key)
        t, masters, _ = periodic_map(self.mesh, (0, 1))
        faces = np.union1d(self.mesh.face_nodes(2, 0), self.mesh.face_nodes(2, 1))
        keep = np.flatnonzero(~np.isin(masters, faces))  # (the potentials of the faces held)
        return t[:, keep].tocsr(), masters[keep]

    def _reduce(self, key, k, t, rep):
        if key[0] == "plate_across":
            return self._regularized((t.T @ k @ t).tocsr())
        return super()._reduce(key, k, t, rep)

    def sheet(self) -> np.ndarray:
        """The sheet conductance (2 x 2): the potential's gradients along ``x`` and ``y`` to
        the flux through a unit width of the plate, its faces insulated."""
        if self.empty:
            return np.zeros((2, 2))
        k = self._stiffness()
        x = self.mesh.nodes - 0.5 * (self.lower + self.upper)
        columns = []
        for axis in (0, 1):
            lift = x[:, axis].copy()
            w, _ = self._solve(("plate",), -(k @ lift))
            columns.append(lift + w)
        u = np.stack(columns, axis=1)
        sheet = u.T @ (k @ u) / self.area
        return 0.5 * (sheet + sheet.T)

    def across(self) -> float:
        """The conductance across per unit area: the flux of a unit difference of potential
        between the faces of the plate."""
        if self.empty:
            return 0.0
        k = self._stiffness()
        lift = (self.mesh.nodes[:, 2] - self.lower[2]) / self.thickness
        w, _ = self._solve(("plate_across",), -(k @ lift))
        u = lift + w
        return float(u @ (k @ u) / self.area)


def plate_conductance(mesh: TetMesh, materials: dict[int, Material], *,
                      physics: str = "thermal", solver: str = "auto", tol: float = 1e-8,
                      maxiter: int | None = None) -> dict:  # fmt: skip
    """The conductance of a plate periodic in its plane from the mesh of its cell through its
    whole thickness (normal to ``z``; heat, or ``physics`` another transport phenomenon,
    with the coefficients of the materials for it).

    Returns ``sheet`` (2 x 2: its sheet conductance, faces insulated: a conductivity times
    a length), ``in_plane`` (its mean conductivity along its plane, ``sheet / h``),
    ``across`` (its conductance across per unit area, faces at given potentials: a
    conductivity over a length), ``conductivity_across`` (``across h``), ``resistance``
    (``1 / across``), ``thickness``, ``area`` and ``physics``. Layers have the sheet
    conductance ``sum k_i h_i`` and the resistance ``sum h_i / k_i``; rods through the
    plate, as thermal vias, the conductivity across of their volume fractions."""
    start = time.perf_counter()
    problem = PlateConduction(mesh, materials, physics=physics, solver=solver, tol=tol,
                              maxiter=maxiter)  # fmt: skip
    sheet, across = problem.sheet(), problem.across()
    h = problem.thickness
    return {"sheet": sheet, "in_plane": sheet / h, "across": across,
            "conductivity_across": across * h,
            "resistance": 1.0 / across if across > 0 else float("inf"),
            "thickness": h, "area": problem.area, "physics": problem.physics,
            "seconds": time.perf_counter() - start}  # fmt: skip


def conductance_entries(result: dict) -> dict[str, float]:
    """The scalar entries of the conductance of a plate (:func:`plate_conductance`):
    ``K11, K12, K22`` (its sheet conductance), ``k11, k12, k22`` (its conductivity along its
    plane), ``G`` (its conductance across per unit area), ``k33`` (its conductivity across)
    and ``R`` (its resistance across)."""
    out: dict[str, float] = {}
    for name, key in (("K", "sheet"), ("k", "in_plane")):
        m = np.asarray(result[key], dtype=float)
        out.update({f"{name}{i + 1}{j + 1}": float(m[i, j]) for i in range(2) for j in range(i, 2)})
    for name, key in (("G", "across"), ("k33", "conductivity_across"), ("R", "resistance"),
                      ("thickness", "thickness")):  # fmt: skip
        out[name] = float(result[key])
    return out


#: the entries of the conductance of a plate
CONDUCTANCE_ENTRIES = ("K11", "K12", "K22", "k11", "k12", "k22", "G", "k33", "R", "thickness")


def _ladder(length: float, first: float, ratio: float, cap: float = np.inf) -> np.ndarray:
    """The thicknesses of layers filling ``length``, from ``first``, each ``ratio`` times
    the one before up to ``cap`` (a last one thinner than half the one before merged into
    it), scaled to fill ``length`` exactly."""
    steps: list[float] = []
    while sum(steps) < length * (1.0 - 1e-12):
        steps.append(min(first * ratio ** len(steps), cap))
    out = np.asarray(steps)
    if len(out) > 1 and out[-1] < 0.5 * out[-2]:
        out = np.concatenate([out[:-2], [out[-2] + out[-1]]])
    return out * (length / out.sum())


def _hole_sizes(plane, voids) -> tuple[float, float]:
    """The median length of the sides of the triangles at the edges of the holes (the
    void phases ``voids``), and of those of the triangles in them."""
    lin = plane.linear()
    tri = np.asarray(lin.elements)
    void = np.isin(lin.phase, voids)
    sides = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(tri)), 3)
    keys, inverse, counts = np.unique(sides, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    voids_on = np.bincount(inverse, weights=void[owner].astype(float), minlength=len(keys))
    edge = (counts == 2) & (voids_on == 1.0)  # a void triangle on one side, a solid on the other
    length = np.linalg.norm(lin.nodes[keys[:, 0]] - lin.nodes[keys[:, 1]], axis=1)
    inside = np.isin(inverse, np.flatnonzero(voids_on > 0))
    within = float(np.median(length[np.unique(inverse[inside & void[owner]])]))
    return (float(np.median(length[edge])) if edge.any() else within), within


def plate_permeance(plane, thickness: float, materials: dict[int, Material], *,
                    fluid: float | None = None, step: float | None = None,
                    ratio: float = 1.5, viscosity: float = 1.0, solver: str = "auto",
                    tol: float = 1e-8) -> dict:  # fmt: skip
    """The permeance of a plate with holes through it (a sieve, a filter, a membrane, a
    perforated panel): the flux of a fluid of viscosity ``viscosity`` through a unit area
    of the plate for a unit difference of pressure across it, ``P = Q / (A dp)``.

    The plate of the mesh of its plane (``plane``: a
    :class:`~morphogen.mesh.triangles.TriMesh`, its holes its void phases, of the
    ``materials``) and ``thickness`` thick lies between two layers of fluid ``fluid`` thick
    (by default half the longest side of the cell), stacked periodically along ``z``: the Stokes
    flow of a unit force along ``z`` (:func:`~morphogen.homogenization.mesh_flow.
    mesh_permeability`) gives the permeability ``k33`` of the stack, whose period
    ``H = thickness + 2 fluid`` loses its pressure across the plate alone once the fluid has
    room to converge toward the holes and spread from them: ``P = k33 / (viscosity H)``.
    The flow is singular at the edges of the holes, where the faces of the plate meet their
    walls: the layers of elements are ``step`` thick at the faces (by default the length of
    the sides of the triangles at the edges of the holes), each ``ratio`` times thicker
    than the one before away from them, across the plate up to the size of the triangles
    in the holes, and across the fluid.

    Returns ``permeance``, the ``tensor`` and ``k33`` of the stack, its ``period``,
    ``fluid``, ``thickness``, ``open_area`` (the fraction of the plane in the holes), the
    ``layers`` of elements (``plate``, ``fluid``: on each side) and the ``unknowns`` of the
    flow. A single hole of radius ``r`` in a thin plate passes
    ``Q = dp r^3 / (3 viscosity)`` (Sampson); a hole through a thicker one adds the
    resistance of its tube (Dagan, Weinbaum and Pfeffer)."""
    from morphogen.homogenization.mesh_flow import mesh_permeability
    from morphogen.mesh.triangles import TriMesh

    if not isinstance(plane, TriMesh):
        raise TypeError("plate_permeance: the mesh of the plane of the plate (TriMesh)")
    voids = [int(p) for p in np.unique(plane.phase) if materials[int(p)].void]
    if not voids:
        raise ValueError("plate_permeance: the plate has no holes (no void phase in its plane)")
    t = float(thickness)
    side = float(np.max(np.asarray(plane.upper) - np.asarray(plane.lower)))
    f = 0.5 * side if fluid is None else float(fluid)
    if not (t > 0.0 and f > 0.0):
        raise ValueError("plate_permeance: a positive thickness and layers of fluid")
    if not ratio >= 1.0:
        raise ValueError("plate_permeance: a ratio of the layers of at least 1")
    at_edges, within = _hole_sizes(plane, voids)
    first = at_edges if step is None else float(step)
    if not first > 0.0:
        raise ValueError("plate_permeance: a positive step")
    half = _ladder(0.5 * t, first, ratio, cap=max(within, first))
    across = np.concatenate([half, half[::-1]])  # (finer toward both faces)
    out = _ladder(f, first, ratio)  # (finer toward the plate)
    heights = np.concatenate([[0.0], np.cumsum(np.concatenate([out[::-1], across, out]))])
    fluid_phase = voids[0]
    phases = [fluid_phase] * len(out) + [None] * len(across) + [fluid_phase] * len(out)
    cell = plate_cell(plane, heights, phases)
    flow = mesh_permeability(cell, materials, viscosity=viscosity, solver=solver, tol=tol)
    period = float(heights[-1])
    k33 = float(flow["tensor"][2, 2])
    open_area = float(sum(plane.phase_fractions().get(p, 0.0) for p in voids))
    return {"permeance": k33 / (viscosity * period), "k33": k33, "tensor": flow["tensor"],
            "period": period, "fluid": f, "thickness": t, "open_area": open_area,
            "layers": {"plate": len(across), "fluid": len(out)}, "step": first,
            "unknowns": flow.get("unknowns"), "seconds": flow.get("time_s")}  # fmt: skip


def plate_cell(plane, heights, phases=None, orientations=None) -> TetMesh:
    """The cell of a plate stacked over a mesh of its plane (a
    :class:`~morphogen.mesh.triangles.TriMesh`): the prisms over its triangles between the
    increasing levels ``heights`` along ``z`` (:meth:`~morphogen.mesh.triangles.TriMesh.
    extruded`), each layer of the phases of the plane or of one phase, ``phases[k]`` that of
    the layer ``k`` (None: those of the plane) — the skins of a sandwich over the cells of
    its core, the layers of a laminate, a plate with holes through it, a layer of a pattern
    on another. ``orientations``: those of the crystals of each layer (its plies), None
    (those of the grains of the plane), an angle about ``z`` in degrees (Bunge's angles
    ``(angle, 0, 0)``: a ply whose fibres are its first axis, turned by ``angle``) or three
    Bunge angles (``(90 + angle, 90, 0)``: a tow whose fibres are its third axis, such as
    those of :func:`~morphogen.homogenization.unidirectional.composite_cylinders`). Ten-node
    tetrahedra over six-node triangles, curved over their curved edges; the faces of all
    the layers follow each other, so that their interfaces are those of the elements."""
    from morphogen.mesh.triangles import TriMesh

    if not isinstance(plane, TriMesh):
        raise TypeError("plate_cell: a mesh of the plane (TriMesh)")
    lin = plane.linear()
    mesh = lin.extruded(heights=heights)
    layers = len(np.asarray(heights).reshape(-1)) - 1
    phase = mesh.phase.copy()
    if phases is not None:
        phases = list(phases)
        if len(phases) != layers:
            raise ValueError(f"phases: one per layer ({layers}), got {len(phases)}")
        per = 3 * lin.n_elements  # (the elements of the layers one after the other)
        for k, value in enumerate(phases):
            if value is not None:
                phase[k * per : (k + 1) * per] = int(value)
    cell, euler = mesh.cell, mesh.orientations
    if orientations is not None:
        orientations = list(orientations)
        if len(orientations) != layers:
            raise ValueError(f"orientations: one per layer ({layers}), got {len(orientations)}")
        per = 3 * lin.n_elements
        angles = [] if euler is None else [tuple(map(float, e)) for e in euler]
        if cell is None:  # the layers without orientations: the axes of the box
            cell, angles = np.zeros(len(phase), dtype=np.int64), [(0.0, 0.0, 0.0)]
        cell = cell.copy()
        for k, value in enumerate(orientations):
            if value is None:
                continue
            e = np.atleast_1d(np.asarray(value, dtype=float))
            if e.size == 1:
                e = np.array([e[0], 0.0, 0.0])
            if e.size != 3:
                raise ValueError("orientations: an angle about z, or three Bunge angles")
            cell[k * per : (k + 1) * per] = len(angles)
            angles.append(tuple(map(float, e)))
        euler = np.asarray(angles, dtype=float)
    meta = {
        **mesh.metadata,
        "plate_cell": {
            "heights": [float(h) for h in np.asarray(heights).reshape(-1)],
            "phases": None if phases is None else [None if v is None else int(v) for v in phases],
        },
    }
    mesh = TetMesh(mesh.nodes, mesh.elements, phase, mesh.lower, mesh.upper,
                   periodic=mesh.periodic, metadata=meta, cell=cell,
                   orientations=euler)  # fmt: skip
    if plane.order == 1:
        return mesh
    mesh = mesh.quadratic()
    return plane._curved_layer(mesh, lin.n_nodes) if plane.curved else mesh


def _constants(compliance: np.ndarray, h: float) -> dict:
    """The engineering moduli of a block of the compliance of a plate, membrane (``h``) or
    bending (``h^3 / 12``): those of the homogeneous plate of the same stiffness."""
    c = np.asarray(compliance, dtype=float)
    return {"E1": 1.0 / (h * c[0, 0]), "E2": 1.0 / (h * c[1, 1]), "G12": 1.0 / (h * c[2, 2]),
            "nu12": -c[0, 1] / c[0, 0], "nu21": -c[0, 1] / c[1, 1]}  # fmt: skip


def plate_stiffness(mesh: TetMesh, materials: dict[int, Material], *,
                    reference: float | None = None, solver: str = "auto", tol: float = 1e-8,
                    maxiter: int | None = None, integration: str = "full") -> dict:  # fmt: skip
    """The stiffness of a plate periodic in its plane from the mesh of its cell through its
    whole thickness (normal to ``z``; see the module).

    Returns ``A``, ``B`` and ``D`` (3 x 3, the notation of laminates: 11, 22, 12 with the
    engineering shears), ``tensor`` (the 6 x 6 ``[[A, B], [B^T, D]]``), its ``compliance``,
    ``membrane`` and ``bending`` (the moduli ``E1``, ``E2``, ``G12``, ``nu12``, ``nu21`` of
    the homogeneous plate of the thickness ``h`` with the same membrane compliance, the
    curvatures free, or the same bending compliance, the membrane strains free),
    ``thickness``, ``reference`` (the ``z`` of the reference plane) and ``area`` (of the
    cell); when a phase expands, ``thermal_resultants`` (``N^T``, ``M^T`` of a unit change of
    temperature, the plate held flat), and the ``thermal_strains`` and
    ``thermal_curvatures`` of the free plate per unit change of temperature; when a phase
    swells (``Material(swelling=...)``), the same of a unit content of an absorbed species,
    ``swelling_resultants``, ``swelling_strains`` and ``swelling_curvatures`` (hygromorphs:
    moisture, a solvent), the unit solutions shared."""
    start = time.perf_counter()
    problem = PlateProblem(mesh, materials, reference=reference, solver=solver, tol=tol,
                           maxiter=maxiter, integration=integration)  # fmt: skip
    abd = problem.stiffness()
    h = problem.thickness
    out = {"A": abd[:3, :3].copy(), "B": abd[:3, 3:].copy(), "D": abd[3:, 3:].copy(),
           "tensor": abd, "thickness": h, "reference": problem.reference,
           "area": problem.area, "generalized": GENERALIZED}  # fmt: skip
    if problem.empty:
        return out
    compliance = np.linalg.inv(abd)
    out["compliance"] = compliance
    out["membrane"] = _constants(compliance[:3, :3], h)
    out["bending"] = _constants(compliance[3:, 3:], h**3 / 12.0)
    thermal = problem.thermal_resultants()
    if thermal is not None:
        free = -compliance @ thermal
        out["thermal_resultants"] = thermal
        out["thermal_strains"], out["thermal_curvatures"] = free[:3], free[3:]
    swelling = problem.swelling_resultants(materials)
    if swelling is not None:
        free = -compliance @ swelling
        out["swelling_resultants"] = swelling
        out["swelling_strains"], out["swelling_curvatures"] = free[:3], free[3:]
    out["unknowns"] = int(problem.unit_displacements().shape[0])
    out["seconds"] = time.perf_counter() - start
    return out


#: the indices of the components of a plate in the notation of laminates
LAMINATE = ("1", "2", "6")


def plate_entry_names(thermal: bool = False, swelling: bool = False) -> tuple[str, ...]:
    """The names of the scalar entries of :func:`plate_entries`: those of the stiffness and
    of the moduli, and those of a change of temperature (``thermal``) and of a unit content
    of an absorbed species (``swelling``) when the phases expand or swell."""
    out = [f"{m}{LAMINATE[i]}{LAMINATE[j]}" for m in "AD" for i in range(3) for j in range(i, 3)]
    out += [f"B{a}{b}" for a in LAMINATE for b in LAMINATE]
    out += [f"{part}_{k}" for part in ("membrane", "bending")
            for k in ("E1", "E2", "G12", "nu12", "nu21")]  # fmt: skip
    swells = ("swelling_N", "swelling_M", "swelling_beta", "swelling_kappa")
    for wanted, prefixes in ((thermal, ("NT", "MT", "alpha", "kappa")), (swelling, swells)):
        if wanted:
            out += [f"{p}{c}" for p in prefixes for c in LAMINATE]
    return (*out, "thickness", "reference")


def plate_entries(result: dict) -> dict[str, float]:
    """The scalar entries of the stiffness of a plate (:func:`plate_stiffness`) by their
    names in the notation of laminates: ``A11, A12, A16, A22, A26, A66``, the nine of ``B``
    (``B16``: the membrane force ``N11`` of a unit twist ``2 K12``), those of ``D``, the
    moduli ``membrane_E1``... and ``bending_E1``..., and with a phase that expands
    ``NT1``... and ``MT1``... (the thermal resultants), ``alpha1``... (the membrane strains
    of the free plate) and ``kappa1``... (its curvatures) per unit change of temperature,
    and with a phase that swells ``swelling_N1``..., ``swelling_M1``..., ``swelling_beta1``...
    and ``swelling_kappa1``... per unit content."""
    out: dict[str, float] = {}
    for name in ("A", "D"):
        m = np.asarray(result[name], dtype=float)
        out.update({f"{name}{LAMINATE[i]}{LAMINATE[j]}": float(m[i, j])
                    for i in range(3) for j in range(i, 3)})  # fmt: skip
    b = np.asarray(result["B"], dtype=float)
    out.update({f"B{LAMINATE[i]}{LAMINATE[j]}": float(b[i, j]) for i in range(3) for j in range(3)})
    for part in ("membrane", "bending"):
        out.update({f"{part}_{k}": float(v) for k, v in result.get(part, {}).items()})
    for key, prefix in (("thermal_resultants", ("NT", "MT")), ("thermal_strains", ("alpha",)),
                        ("thermal_curvatures", ("kappa",)),
                        ("swelling_resultants", ("swelling_N", "swelling_M")),
                        ("swelling_strains", ("swelling_beta",)),
                        ("swelling_curvatures", ("swelling_kappa",))):  # fmt: skip
        if key in result:
            values = np.asarray(result[key], dtype=float).reshape(-1, 3)
            for row, name in zip(values, prefix, strict=True):
                out.update({f"{name}{c}": float(v) for c, v in zip(LAMINATE, row, strict=True)})
    for key in ("thickness", "reference"):
        out[key] = float(result[key])
    return out
