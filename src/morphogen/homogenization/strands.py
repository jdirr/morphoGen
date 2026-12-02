"""Homogenization of strands: a cell of a strand, periodic along its axis, under the
macroscopic strains of a beam (Saadat & Durville 2023), its wires beams of deformable
sections (:mod:`morphogen.beams.elements`) in contact and friction
(:mod:`morphogen.beams.contact`).

*The cell.* The wires of a strand (:class:`~morphogen.models.strand.StrandGeometry`, its
lay lengths periodic over the cell) between the two faces of a cell of length ``L``: each a
fibre of quadratic elements along its helix, its directors the unit normal toward the axis
and the binormal. The end of a wire at the face ``z = L`` is the start of another wire of
its layer (or of itself) translated by ``L``: the joints of the cell.

*Macroscopic strains.* The strand deforms as a beam: an axial strain ``ε`` and the
curvatures ``k = (κ1, κ2, τ)`` about the axes ``x``, ``y`` and ``z`` (``τ`` the twist), uniform
along it, carry each section of its axis onto the next by a screw motion; over the cell,
``x ↦ R x + d`` with ``R = exp(L [k]×)`` and ``d = (1 + ε) ∫₀ᴸ exp(s [k]×) e3 ds`` (the
axis of the strand deformed into a helix, a circle or a straight line). The periodic
conditions tie the end of each wire to the start of the next by that motion: ``x_end = R
x_start + d`` and ``g_end = R g_start`` for the directors, exact at finite strains; the
fluctuations of the wires are periodic. Soft springs hold the rigid motions of the cell
that the conditions leave free.

*Resultants.* The axial force ``N`` and the moments ``M = (M1, M2, M3)`` are the virtual
work of the forces that the ends of the wires transmit through the conditions, per unit
length: ``N = (1 / L) Σ f · ∂u_end / ∂ε``, ``M_i = (1 / L) Σ f · ∂u_end / ∂k_i``; elastic,
they are the derivatives of the energy of the cell per unit length.

*Analytical models.* :func:`thin_rod_strand` gives the linear stiffness of a strand from
the thin-rod theory of its helical wires (Costello 1990): the strain of a wire ``ξ = ε
cos²β + r τ sin β cos β + (Δr / r) sin² β`` (``β`` its lay angle, ``r`` the radius of its
helix, ``Δr`` the contraction of the layers below by Poisson's effect), the changes of the
curvature ``sin² β / r`` and of the torsion ``sin β cos β / r`` of its helix, its tension
``E A ξ``, its moments ``E I Δκ`` and ``G J Δτ``, and the force and the torque on the strand
``F = Σ (T cos β + N' sin β)``, ``M = Σ (T r sin β - N' r cos β + H cos β + G' sin β)``
with Love's shear force ``N' = H κ - G' τ``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from morphogen.beams.assembly import Assembly, Constraints, solve
from morphogen.beams.contact import IDENTITY, Contact, ContactSettings
from morphogen.beams.elements import Fibre, Material
from morphogen.models.strand import StrandGeometry, solve_strand

#: The names of the macroscopic strains and of their resultants
STRAINS = ("axial", "bending_1", "bending_2", "twist")
RESULTANTS = ("force", "moment_1", "moment_2", "torque")


def _skew(k):
    return np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])


def screw(strain, length: float) -> tuple[np.ndarray, np.ndarray]:
    """The screw motion ``(R, d)`` of a cell of ``length`` under the macroscopic strains
    ``(ε, κ1, κ2, τ)`` (see the module)."""
    eps, k1, k2, tau = (float(v) for v in strain)
    k = np.array([k1, k2, tau])
    w = float(np.linalg.norm(k))
    e3 = np.array([0.0, 0.0, 1.0])
    if w * length < 1e-12:
        return np.eye(3), (1.0 + eps) * length * e3
    n = k / w
    a = w * length
    kx = _skew(n)
    versine = 2.0 * math.sin(0.5 * a) ** 2  # 1 - cos a, exact for small angles
    rot = np.eye(3) + math.sin(a) * kx + versine * (kx @ kx)
    par = float(n @ e3)
    integral = (length * par * n + (math.sin(a) / w) * (e3 - par * n)
                + (versine / w) * np.cross(n, e3))  # fmt: skip
    return rot, (1.0 + eps) * integral


@dataclass
class StrandCell:
    """The cell of a strand (see the module): its geometry, the material of each layer
    (one for all, or one per layer), the number of elements per lay length of each wire,
    the contact settings, and its fibres, joints and constraints once built."""

    geometry: StrandGeometry
    materials: Material | list[Material]
    elements_per_lay: int = 24
    contact: ContactSettings = field(default_factory=ContactSettings)
    spring: float = 1e-6

    def __post_init__(self) -> None:
        if self.geometry.length is None:
            raise ValueError("a cell of a strand: its geometry must be periodic (a length)")
        layers = self.geometry.layers
        mats = self.materials
        self._materials = list(mats) if isinstance(mats, (list, tuple)) else [mats] * len(layers)
        if len(self._materials) != len(layers):
            raise ValueError("materials: one, or one per layer")
        self.length = float(self.geometry.length)
        self.wires = self.geometry.wires()
        self.fibres = [self._fibre(w) for w in self.wires]
        self.assembly = Assembly(self.fibres)
        self.joints = self._joints()
        self.strain = np.zeros(4)
        self.u = np.zeros(self.assembly.n_dofs)
        images = [IDENTITY, screw(self.strain, self.length)]
        self.state = Contact(self.assembly, self.contact, images, self.joints)
        self.previous = None
        self.history: list[dict] = []

    # -- construction ------------------------------------------------------------------------

    def _fibre(self, wire) -> Fibre:
        lay = abs(2.0 * math.pi * wire.c) if math.isfinite(wire.c) else math.inf
        h = min(lay / self.elements_per_lay if math.isfinite(lay) else math.inf,
                8.0 * wire.radius)  # fmt: skip
        h = min(h, self.length)
        m = max(1, math.ceil(self.length * wire.stretch / h))
        z = np.linspace(0.0, self.length, 2 * m + 1)
        pos, t, n = wire.frames(z)
        return Fibre(pos, n, np.cross(t, n), wire.radius, self._materials[wire.layer],
                     name=f"layer {wire.layer} wire {wire.rank}")  # fmt: skip

    def _joints(self) -> list[tuple[int, int]]:
        """The pairs (i, j): the end of wire i is the start of wire j translated by L."""
        starts = np.array([f.nodes[0] for f in self.fibres])
        out = []
        for i, f in enumerate(self.fibres):
            target = f.nodes[-1] - np.array([0.0, 0.0, self.length])
            d = np.linalg.norm(starts - target, axis=1)
            j = int(np.argmin(d))
            if d[j] > 1e-6 * max(1.0, self.length):
                raise ValueError(f"the end of wire {i} meets no wire: the cell is not periodic")
            out.append((i, j))
        return out

    def constraints(self, strain) -> Constraints:
        """The periodic conditions of the macroscopic ``strain`` and the springs of the
        rigid motions."""
        rot, d = screw(strain, self.length)
        asm = self.assembly
        q0 = asm.initial()
        c = Constraints()
        for i, j in self.joints:
            end = asm.node(i, -1)
            start = asm.node(j, 0)
            for f in range(3):
                xs = q0[start, f]
                xe = q0[end, f]
                const = rot @ xs + (d if f == 0 else 0.0) - xe
                for a in range(3):
                    masters = [9 * start + 3 * f + b for b in range(3)]
                    c.slaves[9 * end + 3 * f + a] = (masters, list(rot[a]), float(const[a]))
        # the motions that cost no energy: the translations of the cell, and for each layer
        # (which slides along and turns about the axis on the layers below, without friction)
        # the axial and the tangential motions of the start of its first wire; the spin of a
        # straight wire about itself
        # the centroid of the first section stays on the axis of the strand (the averaging
        # condition: the strains are those of the axis through the centroids)
        areas = np.array([f.area for f in self.fibres])
        starts = [asm.node(w, 0) for w in range(len(self.fibres))]
        for a in range(3):
            c.linear.append(([9 * n + a for n in starts], list(areas / areas.sum())))
        # the motions that cost (almost) no energy: each layer slides along the axis and turns
        # about it on the layers below (without friction), a straight wire spins about itself;
        # their means over the first section stay zero (the slides of bending, which vary
        # around the strand, stay free)
        for layer in sorted({w.layer for w in self.wires}):
            members = [w for w, wire in enumerate(self.wires) if wire.layer == layer]
            if self.wires[members[0]].R > 0.0:
                axial, turn = [], []
                for w in members:
                    node = asm.node(w, 0)
                    x = q0[node, 0]
                    t = np.array([-x[1], x[0], 0.0]) / np.hypot(x[0], x[1])
                    axial.append(([9 * node + 2], [1.0]))
                    turn.append(([9 * node + a for a in range(3)], list(t)))
                c.linear.append(([d for dofs, _ in axial for d in dofs],
                                 [v for _, coefs in axial for v in coefs]))  # fmt: skip
                c.linear.append(([d for dofs, _ in turn for d in dofs],
                                 [v for _, coefs in turn for v in coefs]))  # fmt: skip
            else:
                for w in members:
                    node = asm.node(w, 0)
                    g1 = q0[node, 1]
                    t = np.cross([0.0, 0.0, 1.0], g1)
                    t /= np.linalg.norm(t)
                    c.linear.append(([9 * node + 3 + a for a in range(3)], list(t)))
        return c

    def _scale(self) -> float:
        return (
            max(m.young for m in self._materials) * max(f.area for f in self.fibres) / self.length
        )

    # -- loading -------------------------------------------------------------------------------

    def step(self, strain, fixed_points: int = 4, tolerance: float = 1e-7) -> dict:
        """Brings the cell to the macroscopic ``strain`` ``(ε, κ1, κ2, τ)`` in one step: the
        contact determined again until its elements stop changing (a fixed point), the
        penalty adapted; the resultants, the contact and the state of the wires."""
        strain = np.asarray(strain, dtype=float)
        cons = self.constraints(strain)
        before = [IDENTITY, screw(self.strain, self.length)]
        self.state.images = [IDENTITY, screw(strain, self.length)]
        q0 = self.assembly.initial()
        u = self.u.copy()
        # the slaves follow the new conditions before the first detection
        t, b, free = cons.maps(self.assembly.n_dofs)
        start = (q0.ravel() + self.u).reshape(-1, 3, 3)
        u = t @ u[free] + b
        sol = None
        newton = 0
        rounds = 0
        for _ in range(fixed_points):
            rounds += 1
            q = (q0.ravel() + u).reshape(-1, 3, 3)
            self.state.detect(q, self.previous, start, before)
            sol = solve(self.assembly, cons, u0=u, extra=lambda uu, tg: self.state.forces(
                (q0.ravel() + uu).reshape(-1, 3, 3), tg), tolerance=tolerance)  # fmt: skip
            newton += sol.iterations
            moved = float(np.max(np.abs(sol.u - u))) if len(u) else 0.0
            increment = float(np.max(np.abs(sol.u - self.u))) if len(u) else 0.0
            u = sol.u
            worst = self.state.adapt(sol.q)
            if worst <= 1.5 and (
                moved <= 1e-3 * increment or moved <= 1e-9 * max(f.radius for f in self.fibres)
            ):
                break
        self.u = u
        self.strain = strain
        self.previous = self.state.store(sol.q)
        out = self.resultants(sol, cons, strain)
        out["contact"] = self.state.summary(sol.q)
        out["converged"] = bool(sol.converged)
        out["iterations"] = {"fixed_point": rounds, "newton": newton}
        out["strain"] = strain.tolist()
        self.history.append(out)
        return out

    def resultants(self, sol, cons, strain) -> dict:
        """The axial force and the moments per unit length (see the module): the work of the
        forces at the ends of the wires, and that of the contacts across the faces (the
        images of the wires move with the strains)."""
        h = 1e-7
        dofs = np.fromiter(cons.slaves.keys(), dtype=np.int64)
        power, x, grad = self.state.image_gradient(sol.q)
        out = {}
        for k, name in enumerate(RESULTANTS):
            e = np.array(strain, dtype=float)
            e[k] += h
            plus = self._slave_constants(e, sol.u)
            ip = [IDENTITY, screw(e, self.length)]
            e[k] -= 2 * h
            minus = self._slave_constants(e, sol.u)
            im = [IDENTITY, screw(e, self.length)]
            work = float(sol.forces[dofs] @ ((plus - minus) / (2 * h)))
            for g in np.unique(power):
                sel = power == g
                rp, dp = self.state._power(int(g), ip)
                rm, dm = self.state._power(int(g), im)
                moved = (x[sel] @ (rp - rm).T + (dp - dm)) / (2 * h)
                work += float(np.sum(grad[sel] * moved))
            out[name] = work / self.length
        return out

    def _slave_constants(self, strain, u=None) -> np.ndarray:
        """The displacements of the slaves under ``strain`` with the masters at ``u``."""
        cons = self.constraints(strain)
        u = np.zeros(self.assembly.n_dofs) if u is None else u
        out = []
        for _, (masters, coefs, const) in cons.slaves.items():
            out.append(float(np.dot(coefs, u[masters])) + const)
        return np.array(out)

    def tension(self, strain: float, steps: int = 4, twist: float = 0.0) -> list[dict]:
        """An axial strain (and a twist) in ``steps``."""
        out = []
        for s in np.linspace(0.0, 1.0, steps + 1)[1:]:
            out.append(self.step([s * strain, 0.0, 0.0, s * twist]))
        return out

    def tangent(self, h: float = 1e-6, strains=(0, 1, 2, 3)) -> np.ndarray:
        """The tangent stiffness ``∂(N, M1, M2, M3) / ∂(ε, κ1, κ2, τ)`` of the strand at its
        last state (Saadat & Durville 2023, eq. 63): the resultants of the equilibria of the
        cell under small changes of its strains (``h``, the curvatures ``h`` over the outer
        radius), its contact elements and their slips held, by central differences; the
        frictionless contacts give the tangent of the elastic potential (symmetric), those
        that rub the mean of loading and unloading. Only the columns of ``strains`` (indices
        into ``(ε, κ1, κ2, τ)``) are computed, the others left zero."""
        radius = max(self.geometry.outer_radius, 1e-300)
        steps = h * np.array([1.0, 1.0 / radius, 1.0 / radius, 1.0 / radius])
        q0 = self.assembly.initial().ravel()
        contact = self.state
        held = (contact.images, contact.elements.rot.copy(), contact.elements.shift.copy())
        out = np.zeros((4, 4))
        try:
            for k in strains:
                sides = []
                for sign in (1.0, -1.0):
                    e = self.strain.copy()
                    e[k] += sign * steps[k]
                    contact.move_images([IDENTITY, screw(e, self.length)])
                    cons = self.constraints(e)
                    sol = solve(
                        self.assembly,
                        cons,
                        u0=self.u,
                        extra=lambda uu, tg: contact.forces((q0 + uu).reshape(-1, 3, 3), tg),
                        tolerance=1e-11,
                        max_iterations=8,
                    )
                    res = self.resultants(sol, cons, e)
                    sides.append(np.array([res[name] for name in RESULTANTS]))
                out[:, k] = (sides[0] - sides[1]) / (2.0 * steps[k])
        finally:
            contact.images = held[0]
            contact.elements.rot, contact.elements.shift = held[1], held[2]
        return out

    def stiffness(self, strain: float = 1e-4) -> np.ndarray:
        """The linear stiffness of the strand in tension and torsion, ``[[N/ε, N/τ], [M/ε,
        M/τ]]``: the tangent (:meth:`tangent`) once a small tension ``strain`` has closed its
        contacts."""
        self.step([strain, 0.0, 0.0, 0.0])
        k = self.tangent(strains=(0, 3))
        return k[np.ix_([0, 3], [0, 3])]


def thin_rod_strand(geometry: StrandGeometry, materials) -> np.ndarray:
    """The linear stiffness ``[[k_εε, k_ετ], [k_τε, k_ττ]]`` of a strand (force and torque
    against axial strain and twist) from the thin-rod theory of its helical wires (see the
    module): the core a straight rod, each layer of helical rods whose helix contracts with
    the layers below by Poisson's effect."""
    layers = geometry.layers
    mats = list(materials) if isinstance(materials, (list, tuple)) else [materials] * len(layers)
    k = np.zeros((2, 2))
    for col, (eps, tau) in enumerate(((1.0, 0.0), (0.0, 1.0))):
        force = torque = 0.0
        shrink = 0.0  # the radial displacement of the envelope of the layers below
        for layer, mat in zip(layers, mats, strict=True):
            e, nu = mat.young, mat.poisson
            g = e / (2.0 * (1.0 + nu))
            rw = layer.radius
            area, inertia, polar = math.pi * rw**2, math.pi * rw**4 / 4, math.pi * rw**4 / 2
            r = layer.helix_radius
            if r == 0.0 or not math.isfinite(layer.lay_length):
                force += e * area * eps
                torque += g * polar * tau
                shrink = -nu * rw * eps
                continue
            beta = math.atan(r / abs(layer.pitch)) * (1.0 if layer.pitch > 0 else -1.0)
            sb, cb = math.sin(beta), math.cos(beta)
            # the strain of the wire and its own contraction move the helix
            xi = eps * cb * cb + r * tau * sb * cb
            for _ in range(20):
                dr = shrink - nu * rw * xi
                xi = eps * cb * cb + r * tau * sb * cb + (dr / r) * sb * sb
            dr = shrink - nu * rw * xi
            dbeta = sb * cb * (dr / r - eps) + r * tau * cb * cb
            dkappa = 2.0 * sb * cb * dbeta / r - sb * sb * dr / r**2
            dtorsion = math.cos(2.0 * beta) * dbeta / r - sb * cb * dr / r**2
            kappa, torsion = sb * sb / r, sb * cb / r
            tension = e * area * xi
            bend = e * inertia * dkappa
            twist = g * polar * dtorsion
            shear = twist * kappa - bend * torsion
            n = layer.wires
            force += n * (tension * cb + shear * sb)
            torque += n * (tension * r * sb - shear * r * cb + twist * cb + bend * sb)
            shrink = dr - nu * rw * xi  # the envelope of the layer moves with its wires
        k[0, col] = force
        k[1, col] = torque
    return k


def bending_bounds(geometry: StrandGeometry, materials) -> tuple[float, float]:
    """Papailiou's bounds of the bending stiffness of a strand (1997): its wires that slide,
    each bent about its own axis, ``E I_min = Σ E I_w cos β``, and its wires that stick, the
    strand bent as one section, ``E I_max = E I_min + Σ n E A_w R² cos³ β / 2`` (``n`` the
    wires of a layer, ``R`` the radius of their helices)."""
    layers = geometry.layers
    mats = list(materials) if isinstance(materials, (list, tuple)) else [materials] * len(layers)
    least = most = 0.0
    for layer, mat in zip(layers, mats, strict=True):
        rw, r = layer.radius, float(layer.helix_radius or 0.0)
        beta = math.atan(r / abs(layer.pitch)) if math.isfinite(layer.pitch) else 0.0
        own = layer.wires * mat.young * math.pi * rw**4 / 4.0 * math.cos(beta)
        least += own
        most += own + 0.5 * layer.wires * mat.young * math.pi * rw**2 * r**2 * math.cos(beta) ** 3
    return least, most


@dataclass
class StrandMechanics:
    """The mechanics of the cell of a strand (:func:`strand_mechanics`): the cell, its
    tangent stiffness ``∂(N, M1, M2, M3) / ∂(ε, κ1, κ2, τ)`` once stretched, the stiffness of
    the thin-rod theory (tension and torsion), Papailiou's bounds of the bending stiffness,
    the state after the tension, and the steps of the bending (curvature, resultants,
    elements of contact pressing and sliding)."""

    cell: StrandCell
    tangent: np.ndarray
    thin_rods: np.ndarray
    bounds: tuple[float, float]
    tension: dict
    curve: list[dict] = field(default_factory=list)

    def entries(self) -> dict[str, float]:
        """The scalar results, by name."""
        k, rods = self.tangent, self.thin_rods
        contact = self.tension["contact"]
        out = {
            "cell_length": float(self.cell.length),
            "wires": float(len(self.cell.fibres)),
            "axial_stiffness": float(k[0, 0]),
            "axial_torsion": float(k[0, 3]),
            "torsion_axial": float(k[3, 0]),
            "torsional_stiffness": float(k[3, 3]),
            "bending_stiffness_1": float(k[1, 1]),
            "bending_stiffness_2": float(k[2, 2]),
            "thin_rod_axial_stiffness": float(rods[0, 0]),
            "thin_rod_axial_torsion": float(rods[0, 1]),
            "thin_rod_torsion_axial": float(rods[1, 0]),
            "thin_rod_torsional_stiffness": float(rods[1, 1]),
            "bending_least": float(self.bounds[0]),
            "bending_most": float(self.bounds[1]),
            "tension_force": float(self.tension["force"]),
            "tension_torque": float(self.tension["torque"]),
            "contact_elements": float(contact["elements"]),
            "contact_pressing": float(contact.get("active", 0)),
            "contact_penetration": float(contact["penetration"]),
        }
        if self.curve:
            first, last = self.curve[1], self.curve[-1]
            before = self.curve[-2]
            out["bending_initial"] = first["moment_1"] / first["curvature"] if first[
                "curvature"] else float("nan")  # fmt: skip
            step = last["curvature"] - before["curvature"]
            out["bending_final"] = ((last["moment_1"] - before["moment_1"]) / step
                                    if step else float("nan"))  # fmt: skip
            out["bending_moment_at_end"] = float(last["moment_1"])
            out["sliding_at_end"] = float(last["sliding"])
        return out


def strand_mechanics(
    layers,
    materials,
    *,
    length: float | None = None,
    friction: float = 0.0,
    tension: float = 1e-4,
    elements_per_lay: int = 24,
    contact_stiffness: float = 1.0,
    curvature: float | None = None,
    steps: int = 10,
    cycle: bool = False,
    progress=None,
) -> StrandMechanics:
    """The mechanics of a strand of ``layers`` (as :class:`~morphogen.models.strand.Strand`,
    or a solved :class:`~morphogen.models.strand.StrandGeometry`), its wires of
    ``materials`` (one :class:`~morphogen.beams.elements.Material`, or one per layer), in
    the cell of ``length`` (default: the shortest periodic one): stretched by the axial
    strain ``tension`` (which presses the wires on one another), its tangent stiffness
    (:meth:`StrandCell.tangent`) against the thin-rod theory and Papailiou's bounds; with a
    ``curvature``, bent about x under that tension in ``steps`` steps (and, ``cycle``, back
    to the opposite curvature and up again: the hysteresis of the slips). ``progress(f,
    text)`` follows the steps."""
    from morphogen.models.strand import cell_length

    if isinstance(layers, StrandGeometry):
        layers = [layer.to_dict() for layer in layers.layers]
    if length is None:
        length = cell_length(layers, 1e-9)
    if not 0.0 <= friction:
        raise ValueError("friction: 0 or more")
    if not 0.0 < tension < 0.1:
        raise ValueError("tension: an axial strain between 0 and 0.1")
    report = progress or (lambda f, text: None)
    cell = strand_cell(layers, materials, length, elements_per_lay=int(elements_per_lay),
                       contact=ContactSettings(friction=float(friction),
                                               stiffness=float(contact_stiffness)))  # fmt: skip
    report(0.05, f"tension ({len(cell.fibres)} wires, {cell.assembly.n_dofs} unknowns)")
    stretched = cell.step([tension, 0.0, 0.0, 0.0])
    report(0.2, "tangent stiffness")
    k = cell.tangent()
    rods = thin_rod_strand(cell.geometry, materials)
    bounds = bending_bounds(cell.geometry, materials)
    curve: list[dict] = []
    if curvature is not None and curvature != 0.0:
        if not 1 <= int(steps) <= 200:
            raise ValueError("steps: from 1 to 200")
        path = list(np.linspace(0.0, curvature, int(steps) + 1)[1:])
        if cycle:
            path += list(np.linspace(curvature, -curvature, 2 * int(steps) + 1)[1:])
            path += list(np.linspace(-curvature, curvature, 2 * int(steps) + 1)[1:])
        curve.append(_bending_row(0.0, stretched))
        for n, kappa in enumerate(path):
            report(0.3 + 0.7 * n / len(path), f"bending: curvature {kappa:.4g}")
            curve.append(_bending_row(float(kappa), cell.step([tension, kappa, 0.0, 0.0])))
    return StrandMechanics(cell, k, rods, bounds, stretched, curve)


def _bending_row(kappa: float, out: dict) -> dict:
    contact = out["contact"]
    return {"curvature": kappa, "moment_1": out["moment_1"], "moment_2": out["moment_2"],
            "force": out["force"], "torque": out["torque"],
            "pressing": contact.get("active", 0), "sliding": contact.get("sliding", 0),
            "converged": bool(out["converged"])}  # fmt: skip


def strand_cell(layers, materials, length: float | None = None, **kwargs) -> StrandCell:
    """A cell of the strand of ``layers`` (as :class:`~morphogen.models.strand.Strand`), of
    ``length`` (default: the shortest periodic one,
    :func:`~morphogen.models.strand.cell_length`)."""
    from morphogen.models.strand import cell_length

    if length is None:
        length = cell_length(layers, 1e-9)
    geometry = solve_strand(layers, length)
    return StrandCell(geometry, materials, **kwargs)
