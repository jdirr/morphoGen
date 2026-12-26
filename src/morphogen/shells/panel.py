"""Rectangular panels of plates whose stiffness and thickness vary over them: their static
response, their buckling from the state before it, their vibrations and their paths of
large deflection, by the method of Ritz.

A :class:`Panel` is a rectangle ``a × b`` (its corner at the origin) of a plate whose
stiffness is a field (:mod:`morphogen.shells.fields`: a graded architecture, plies of
variable angle and thickness, the homogenized plate of one cell). Its fields — the
displacements ``u1``, ``u2`` in its plane, the deflection ``w`` and, with the transverse
shear of Reissner and Mindlin, the rotations ``θ1``, ``θ2`` — are sums of products of
Legendre polynomials of ``x`` and ``y`` times the powers of ``x``, ``a - x``, ``y`` and
``b - y`` that hold the conditions of its edges, as for the panels of
:mod:`~morphogen.homogenization.panels`; their energies are integrated by Gauss and
Legendre on intervals split where the field of the plate has kinks.

**The edges.** Out of the plane, each edge (``x = 0``, ``y = 0``, ``x = a``, ``y = b``, in
that order) is simply supported (``S``), clamped (``C``) or free (``F``): ``edges``. In the
plane, each has its own condition (``inplane``): free (``F``), its normal displacement held
(``N``), its tangential one held (``T``), both held (``H``), kept straight (``S``: the
normal displacement uniform along the edge, free to move as a whole: an unknown more),
displaced (``D``: the normal displacement prescribed, the edges brought together by the
``shortening``) or displaced and held tangentially (``L``).

**The loads**, proportional to a factor ``λ`` (:class:`Loads`): the shortening of the
panel along ``x`` and ``y``; uniform membrane ``resultants`` ``(N11, N22, N12)`` applied
along the edges that move freely in the plane; changes of temperature and of content
(the resultants of the plate held flat, which vary with it); a pressure (uniform or a
function of the points); point forces normal to the panel.

* :meth:`Panel.static`: the linear response, its fields and resultants
  (:class:`PanelState`).
* :meth:`Panel.buckling`: the state before buckling under the loads, its membrane forces
  ``N(x, y)`` — not uniform when the stiffness varies, nor when the edges hold the plate
  — and the geometric stiffness ``∫ ∇w · N ∇w`` they give; the load factors of ``(K + λ
  K_G) φ = 0`` and their modes (:class:`PanelBuckling`).
* :meth:`Panel.frequencies`: its natural frequencies, under the loads or not.
* :meth:`Panel.path`: the path of large deflection (von Kármán: the membrane strains ``e
  + ½ ∇w ⊗ ∇w`` with an initial deflection ``w0``, stress-free, that breaks the
  symmetry), followed by the arc-length method (:mod:`morphogen.shells.continuation`)
  through its limit points (:class:`PanelPath`).

References: W. Ritz, J. reine angew. Math. 135 (1909) 1; Z. Gürdal, R. Olmedo, AIAA J.
31 (1993) 751; R. M. J. Groh, P. M. Weaver, Compos. Struct. 107 (2014) 482; K. Marguerre,
Luftfahrtforschung 14 (1937) 121; V. Oliveri, P. M. Weaver, Int. J. Mech. Sci. 334 (2027)
112324.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import eigh, null_space

from morphogen.homogenization.panels import (
    _basis,
    _condensed,
    _converged,
    _edges,
    _lowest,
    _orders,
    _soft,
    _tensile,
)
from morphogen.shells.continuation import ContinuationPath, arc_length
from morphogen.shells.fields import PlateField, plate_field
from morphogen.shells.paths import evaluate

__all__ = ["INPLANE", "Loads", "Panel", "PanelBuckling", "PanelPath", "PanelState"]

#: The conditions of the edges in the plane of a panel
INPLANE = {
    "F": "free",
    "N": "normal displacement held",
    "T": "tangential displacement held",
    "H": "held",
    "S": "kept straight, free to move",
    "D": "displaced (the shortening)",
    "L": "displaced, tangential displacement held",
}
_NORMAL_HELD = "NHSDL"  # (the normal displacement zero, uniform or prescribed)
_TANGENT_HELD = "THL"
_STRAIGHT = "S"
_DISPLACED = "DL"


@dataclass(frozen=True)
class Loads:
    """The loads of a panel, all proportional to its load factor: the ``shortening``
    ``(Δx, Δy)`` of its displaced edges (positive when they come together), uniform
    membrane ``resultants`` ``(N11, N22, N12)`` (positive in tension) applied along the
    edges where the plate moves freely, the changes of ``temperature`` and of
    ``content``, a ``pressure`` along ``z`` (a number or a function of ``(x, y)``) and
    point ``forces`` along ``z`` (``(x, y, F)`` each)."""

    shortening: tuple = (0.0, 0.0)
    resultants: tuple | None = None
    temperature: float = 0.0
    content: float = 0.0
    pressure: object = 0.0
    forces: tuple = ()

    def __post_init__(self) -> None:
        delta = np.broadcast_to(np.asarray(self.shortening, dtype=float), (2,))
        object.__setattr__(self, "shortening", (float(delta[0]), float(delta[1])))
        if self.resultants is not None:
            n = np.asarray(self.resultants, dtype=float).reshape(-1)
            if n.size != 3:
                raise ValueError("Loads: resultants (N11, N22, N12)")
            object.__setattr__(self, "resultants", tuple(float(v) for v in n))
        forces = tuple(tuple(float(v) for v in f) for f in self.forces)
        if any(len(f) != 3 for f in forces):
            raise ValueError("Loads: forces (x, y, F) each")
        object.__setattr__(self, "forces", forces)
        object.__setattr__(self, "temperature", float(self.temperature))
        object.__setattr__(self, "content", float(self.content))

    def empty(self) -> bool:
        return (not any(self.shortening) and not (self.resultants and any(self.resultants))
                and self.temperature == 0.0 and self.content == 0.0
                and not callable(self.pressure) and float(self.pressure) == 0.0
                and not self.forces)  # fmt: skip


def _loads(loads, keywords: dict) -> Loads:
    if loads is None:
        return Loads(**keywords)
    if keywords:
        raise ValueError("the loads: a Loads, or its entries as keywords, not both")
    if isinstance(loads, Loads):
        return loads
    return Loads(**dict(loads))


class _FieldBasis:
    """The functions of one field of a panel: the products of the ``nx`` functions
    ``ξ^p (1 - ξ)^q P_k(2ξ - 1)`` along ``x`` and the ``ny`` along ``y`` (``powers``), then
    the ``extras``: shapes ``1 - ξ`` or ``ξ`` along one axis, uniform along the other (the
    normal displacements of straight edges); its ``lift``: the prescribed part per unit
    load factor, ``Σ value × shape``."""

    def __init__(self, orders, powers_x, powers_y, a, b, extras=(), lift=()) -> None:
        self.nx, self.ny = orders
        self.px, self.py, self.a, self.b = powers_x, powers_y, a, b
        self.extras = tuple(extras)  # ((axis, end), ...)
        self.lifts = tuple(lift)  # ((axis, end, value), ...)
        self.count = self.nx * self.ny + len(self.extras)

    @staticmethod
    def _shape(end: int, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (1.0 - xi, -np.ones_like(xi)) if end == 0 else (xi.copy(), np.ones_like(xi))

    def functions(self, x, y, kinds=("v", "x", "y")) -> dict:
        """The functions (and derivatives ``x``, ``y``, ``xx``, ``yy``, ``xy``) at the
        points ``(x, y)``: ``{kind: (count, points)}``."""
        x, y = np.asarray(x, dtype=float).reshape(-1), np.asarray(y, dtype=float).reshape(-1)
        a, b = self.a, self.b
        fx = _basis(self.nx, self.px, x / a)
        fy = _basis(self.ny, self.py, y / b)
        dx = (fx[0], fx[1] / a, fx[2] / a**2)
        dy = (fy[0], fy[1] / b, fy[2] / b**2)
        orders = {"v": (0, 0), "x": (1, 0), "y": (0, 1), "xx": (2, 0), "yy": (0, 2), "xy": (1, 1)}
        out = {}
        for kind in kinds:
            ox, oy = orders[kind]
            main = np.einsum("ip,jp->jip", dx[ox], dy[oy]).reshape(self.nx * self.ny, -1)
            rows = [main]
            for axis, end in self.extras:
                coordinate, length = (x, a) if axis == 0 else (y, b)
                value, slope = self._shape(end, coordinate / length)
                along, across = (ox, oy) if axis == 0 else (oy, ox)
                if across > 0 or along > 1:
                    rows.append(np.zeros((1, x.size)))
                else:
                    rows.append((value if along == 0 else slope / length)[None, :])
            out[kind] = np.concatenate(rows, axis=0) if len(rows) > 1 else main
        return out

    def lift(self, x, y, kinds=("v", "x", "y")) -> dict:
        """The prescribed part of the field per unit load factor at the points."""
        x, y = np.asarray(x, dtype=float).reshape(-1), np.asarray(y, dtype=float).reshape(-1)
        out = {kind: np.zeros(x.size) for kind in kinds}
        for axis, end, value in self.lifts:
            coordinate, length = (x, self.a) if axis == 0 else (y, self.b)
            shape, slope = self._shape(end, coordinate / length)
            for kind in kinds:
                if kind == "v":
                    out[kind] += value * shape
                elif kind == ("x" if axis == 0 else "y"):
                    out[kind] += value * slope / length
        return out


@dataclass
class PanelState:
    """A state of a panel: the ``coefficients`` of its fields, the load ``factor`` and
    whether its strains are those of large deflections (``nonlinear``)."""

    panel: Panel = field(repr=False)
    coefficients: np.ndarray = field(repr=False)
    factor: float = 1.0
    nonlinear: bool = False
    #: the functions, loads and imperfection of the analysis that gave the state
    context: dict = field(default_factory=dict, repr=False)

    def fields(self, x, y) -> dict:
        """The fields at the points ``(x, y)``: ``u1``, ``u2``, ``w`` and, with the
        transverse shear, ``t1``, ``t2`` (the rotations)."""
        return self.panel._fields_at(self.coefficients, self.factor, x, y, self.context)

    def grid(self, count: int = 41) -> tuple[np.ndarray, np.ndarray, dict]:
        """The fields on a grid of ``count x count`` points: ``x``, ``y`` and the fields
        (each ``len(y) x len(x)``)."""
        x = np.linspace(0.0, self.panel.a, int(count))
        y = np.linspace(0.0, self.panel.b, int(count))
        xx, yy = np.meshgrid(x, y)
        values = self.fields(xx.ravel(), yy.ravel())
        return x, y, {k: v.reshape(len(y), len(x)) for k, v in values.items()}

    def resultants(self, x, y) -> dict:
        """The resultants at the points ``(x, y)``: the membrane forces ``N`` (``(n, 3)``:
        N11, N22, N12), the moments ``M`` (``(n, 3)``) and, with the transverse shear, the
        shear forces ``Q`` (``(n, 2)``)."""
        return self.panel._resultants_at(self.coefficients, self.factor, x, y, self.nonlinear,
                                         self.context)  # fmt: skip

    @property
    def centre(self) -> float:
        """The deflection at the centre of the panel."""
        return float(self.fields([0.5 * self.panel.a], [0.5 * self.panel.b])["w"][0])

    @property
    def deflection(self) -> float:
        """The largest magnitude of the deflection (on a grid of 41 x 41 points)."""
        return float(np.abs(self.grid(41)[2]["w"]).max())


@dataclass
class PanelBuckling:
    """The buckling of a panel: its load ``factors`` (increasing; the loads times them
    buckle it), its modes (``modes``: the coefficient vectors, columns; ``shapes``: the
    deflection of each on a grid, its largest magnitude one, at ``x`` and ``y``), the
    state before buckling under the loads (``prebuckling``, at the factor one) and the
    ``panel`` whose functions the modes are of (the panel's own, or one of more
    polynomials that the loads and the modes asked needed)."""

    factors: np.ndarray
    modes: np.ndarray = field(repr=False)
    shapes: np.ndarray = field(repr=False)
    x: np.ndarray = field(repr=False)
    y: np.ndarray = field(repr=False)
    prebuckling: PanelState = field(repr=False)
    panel: Panel | None = field(default=None, repr=False)


@dataclass
class PanelPath:
    """The path of a panel under growing loads: its load ``factors``, its ``states``, the
    deflection at its ``centre``, the ``shortening`` of each point (the factor times that
    of the loads), the compressive ``force`` that its displaced edges carry along ``x``
    and ``y`` (``(points, 2)``, NaN where nothing is displaced), the iterations of each
    step and why it stopped (``reason``, see :class:`~morphogen.shells.continuation.
    ContinuationPath`)."""

    factors: np.ndarray
    states: list = field(repr=False)
    centre: np.ndarray
    shortening: np.ndarray
    force: np.ndarray
    iterations: list
    reason: str

    def probe(self, x: float, y: float, name: str = "w") -> np.ndarray:
        """A field (``u1``, ``u2``, ``w``...) at the point ``(x, y)`` along the path."""
        return np.array([float(s.fields([x], [y])[name][0]) for s in self.states])


class Panel:
    """A rectangular panel ``a × b`` (``size``) of a plate (``plate``: a
    :class:`~morphogen.shells.fields.PlateField`, a dict of :func:`~morphogen.
    homogenization.plates.plate_stiffness`, a function of the points or a list of
    :class:`~morphogen.shells.materials.Layer`) whose edges are ``edges`` out of the plane
    and ``inplane`` in it (see the module); ``order`` Legendre polynomials of each field
    along each edge, a number for both or a pair (along x, along y), by default as many as
    the half-waves of the modes need (:func:`~morphogen.homogenization.panels.
    panel_orders`, of the stiffness of the plate at 8 x 8 points of the panel: the most
    half-waves); ``points`` Gauss points per interval of the quadrature (by default the
    order along the edge plus 6), the intervals split at the ``breaks`` of the field (and
    at ``breaks``: ``{"x": [...], "y": [...]}``); ``shear``: the transverse shear of
    Reissner and Mindlin, if the plate gives it.

    By default (``order`` None) the orders follow the loads and the modes asked too:
    :meth:`buckling`, :meth:`frequencies` and :meth:`path` take the membrane forces of the
    state before buckling at the same 8 x 8 points, and where they buckle modes of more
    half-waves than the panel's orders hold (a compression with a tension across it), they
    solve a panel of the same plate, edges and quadrature with as many polynomials as those
    need (:func:`~morphogen.homogenization.panels.panel_orders` of each point, the most
    half-waves where the plate is nearly the most critical); where those forces have a
    tension, or more than one mode is asked, with more along an edge until more change none
    of the load factors (or the squared frequencies) asked by more than 5 x 10⁻⁵. That panel
    is kept for the loads that need it, and their states and modes are its own
    (``prebuckling.panel``, ``states[k].panel``). :meth:`static` keeps the panel's own
    orders."""

    def __init__(self, plate, size, edges: str = "SSSS", inplane: str = "FFFF", *,
                 order=None, points: int | None = None, shear: bool = True,
                 breaks=None) -> None:  # fmt: skip
        ab = np.asarray(size, dtype=float).reshape(-1)
        if ab.size != 2 or not np.all(ab > 0.0) or not np.all(np.isfinite(ab)):
            raise ValueError("size: the edges a and b of the panel, positive")
        self.a, self.b = float(ab[0]), float(ab[1])
        self.plate: PlateField = plate_field(plate)
        self.edges = _edges(edges)
        text = str(inplane).upper()
        if len(text) != 4 or any(c not in INPLANE for c in text):
            raise ValueError("inplane: four letters among " + ", ".join(INPLANE)
                             + ", those of the edges x = 0, y = 0, x = a and y = b")  # fmt: skip
        self.inplane = text
        self.shear = bool(shear) and self.plate.has("shear_stiffness")
        self.orders = self._orders(order)
        # (the orders that follow the loads: the arguments of a panel of more polynomials,
        # and those panels)
        self._follows = order is None
        self._arguments = {"inplane": text, "points": points, "shear": shear, "breaks": breaks}
        self._grown: dict = {}
        # the quadrature
        counts = [int(points) if points is not None else n + 6 for n in self.orders]
        splits = {k: set(v) for k, v in dict(self.plate.breaks).items()}
        for k, v in dict(breaks or {}).items():
            splits.setdefault(k, set()).update(float(t) for t in v)
        gx, wx = self._axis_rule(self.a, sorted(splits.get("x", ())), counts[0])
        gy, wy = self._axis_rule(self.b, sorted(splits.get("y", ())), counts[1])
        xx, yy = np.meshgrid(gx, gy)  # (y major, x minor)
        self.qx, self.qy = xx.ravel(), yy.ravel()
        self.weights = np.outer(wy, wx).ravel()
        self.data = self.plate.at(self.qx, self.qy)
        self.bases = self._bases()
        self.names = list(self.bases)
        self.sizes = {k: v.count for k, v in self.bases.items()}
        self.offsets, total = {}, 0
        for name in self.names:
            self.offsets[name] = total
            total += self.sizes[name]
        self.dofs = total
        self.atoms = self._atoms()
        kinds = {}
        for name, kind in self.atoms:
            kinds.setdefault(name, ["v"])
            if kind not in kinds[name]:
                kinds[name].append(kind)
        if "x" not in kinds["w"]:
            kinds["w"] += ["x", "y"]
        self.phi = {name: self.bases[name].functions(self.qx, self.qy, tuple(kinds[name]))
                    for name in self.names}  # fmt: skip
        self.lifts = {name: self.bases[name].lift(self.qx, self.qy) for name in ("u1", "u2")}
        self._c = self._constitutive()
        self._t0 = self._linear_map()
        self._rigid_inplane, self._rigid_out = self._rigid_modes()

    # -- construction ----------------------------------------------------------------------

    def _samples(self) -> tuple[np.ndarray, np.ndarray]:
        """The 8 x 8 points of the panel at which its default orders are taken."""
        u = (np.arange(8) + 0.5) / 8.0
        xx, yy = np.meshgrid(u * self.a, u * self.b)
        return xx.ravel(), yy.ravel()

    def _orders(self, order, forces=None, modes: int = 1,
                vibrations: bool = False) -> tuple[int, int]:  # fmt: skip
        """The polynomials along x and along y: those of ``order``, or as many as the
        half-waves of the modes of the plate need where it has the most of them (of 8 x 8
        points of the panel; the more with the rotations of the shear, or where it couples
        its membrane and its bending), those of the modes that the membrane ``forces`` at
        those points buckle, and those of the ``modes`` asked (of its buckling or of its
        ``vibrations``)."""
        if order is not None:
            return _orders(None, self.a, self.b, self.edges, order, False)
        x, y = self._samples()
        tensor = np.asarray(self.plate.at(x, y)["tensor"], dtype=float)
        top = np.abs(tensor).max(axis=(1, 2))
        coupled = bool(np.any(np.abs(tensor[:, :3, 3:]).max(axis=(1, 2)) > 1e-10 * top))
        return _orders(tensor, self.a, self.b, self.edges, None, self.shear or coupled, forces,
                       modes, vibrations)  # fmt: skip

    def _following(self, loads: Loads, kind: str = "buckling", modes: int = 1) -> Panel:
        """The panel that the ``loads`` and the ``modes`` asked need: this one, or, if its
        orders are its defaults, one of the same plate, edges and quadrature with more
        polynomials (kept for the loads that need it): the half-waves of the modes that the
        membrane forces of the state before buckling buckle, and where they have a tension,
        more than one mode is asked or the plate is soft in shear at the scale of the panel
        (:func:`~morphogen.homogenization.panels._soft`), the orders from which more
        polynomials along either edge change none of the ``modes`` lowest eigenvalues of the
        ``kind`` (``"buckling"``: the load factors; ``"frequencies"``: the squared
        frequencies) by more than 5 x 10⁻⁵ (:func:`~morphogen.homogenization.panels.
        _converged`)."""
        if not self._follows:
            return self
        forces = None
        if not loads.empty():
            x, y = self._samples()
            forces = self._static(loads).resultants(x, y)["N"]
        orders = self._orders(None, forces, modes, kind == "frequencies")
        orders = (max(orders[0], self.orders[0]), max(orders[1], self.orders[1]))
        soft = False
        if self.shear:  # (a plate soft in shear at the scale of the panel: a sandwich)
            data = self.plate.at(*self._samples())
            soft = _soft(data["tensor"], data.get("shear_stiffness"), self.a, self.b, self.edges)
        if int(modes) <= 1 and not _tensile(forces) and not soft:
            return self._panel_of(orders)

        def eigenvalues(orders):
            return self._panel_of(orders)._eigenvalues(loads, kind, modes)

        try:
            values = eigenvalues(orders)
        except ValueError:  # (nothing buckles the panel, or nothing holds it: the rule alone)
            return self._panel_of(orders)
        if not np.isfinite(_lowest(values)):
            return self._panel_of(orders)
        return self._panel_of(_converged(eigenvalues, orders, values))

    def _eigenvalues(self, loads: Loads, kind: str, modes: int) -> np.ndarray:
        """The ``modes`` lowest eigenvalues of the panel under the ``loads``: its load
        factors (``kind`` ``"buckling"``; NaN where no more buckle) or its squared
        frequencies."""
        if kind == "buckling":
            k, g, _ = self._condensed(self._static(loads))
            n = k.shape[0]
            count = min(int(modes), n)
            mu = eigh(-g, k, eigvals_only=True, subset_by_index=(n - count, n - 1))[::-1]
            if mu[0] <= 0.0:
                raise ValueError("buckling: nothing compresses the panel (no mode buckles)")
            return np.where(mu > 0.0, 1.0 / np.where(mu > 0.0, mu, 1.0), np.nan)
        k = self.stiffness()
        if not loads.empty():
            k = k + self.geometric(self._static(loads))
        m = self.mass()
        z = np.eye(self.dofs)
        if self._rigid_inplane.shape[1]:
            z = null_space(self._rigid_inplane.T @ m)
        k, m = z.T @ k @ z, z.T @ m @ z
        return eigh(0.5 * (k + k.T), 0.5 * (m + m.T), eigvals_only=True,
                    subset_by_index=(0, min(int(modes), k.shape[0]) - 1))  # fmt: skip

    def _panel_of(self, orders: tuple[int, int]) -> Panel:
        """This panel, or one of the same plate, edges and quadrature of other ``orders``
        (kept)."""
        if tuple(orders) == tuple(self.orders):
            return self
        panel = self._grown.get(orders)
        if panel is None:
            arguments = dict(self._arguments)
            if arguments["points"] is not None:
                arguments["points"] = max(int(arguments["points"]), max(orders) + 6)
            panel = Panel(self.plate, (self.a, self.b), self.edges, order=orders, **arguments)
            self._grown[orders] = panel
        return panel

    @staticmethod
    def _axis_rule(length: float, cuts, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Gauss and Legendre points and weights on ``[0, length]``, split at ``cuts``."""
        nodes = [0.0] + [c for c in cuts if 1e-12 * length < c < length * (1 - 1e-12)] + [length]
        gauss, weight = legendre.leggauss(int(count))
        points, weights = [], []
        for lo, hi in itertools.pairwise(nodes):
            points.append(lo + 0.5 * (hi - lo) * (gauss + 1.0))
            weights.append(0.5 * (hi - lo) * weight)
        return np.concatenate(points), np.concatenate(weights)

    def _out_powers(self, name: str) -> tuple[tuple[int, int], tuple[int, int]]:
        """The powers of the boundary factors of ``w``, ``t1``, ``t2`` (as for the panels
        of :mod:`~morphogen.homogenization.panels`)."""
        left, bottom, right, top = self.edges

        def power(edge: str, normal: bool) -> int:
            if name == "w":
                return 0 if edge == "F" else (2 if edge == "C" and not self.shear else 1)
            return 1 if (edge == "C" or (edge == "S" and not normal)) else 0

        nx, ny = name != "t2", name != "t1"
        return ((power(left, nx), power(right, nx)), (power(bottom, ny), power(top, ny)))

    def _inplane_basis(self, name: str, delta: tuple[float, float]) -> _FieldBasis:
        """The functions of ``u1`` (``name``) or ``u2``: the conditions of the edges normal
        to them and along them, the unknowns of the straight edges, the lift of the
        displaced ones (per unit ``delta``, the shortening along x and y)."""
        axis = 0 if name == "u1" else 1
        codes = self.inplane
        normal = (codes[0], codes[2]) if axis == 0 else (codes[1], codes[3])
        tangent = (codes[1], codes[3]) if axis == 0 else (codes[0], codes[2])
        pn = tuple(1 if c in _NORMAL_HELD else 0 for c in normal)
        pt = tuple(1 if c in _TANGENT_HELD else 0 for c in tangent)
        extras = [(axis, end) for end, c in enumerate(normal) if c in _STRAIGHT]
        displaced = [end for end, c in enumerate(normal) if c in _DISPLACED]
        shortening = float(delta[axis])
        if (extras or (displaced and shortening != 0.0)) and any(pt):
            raise ValueError("inplane: an edge kept straight or displaced needs the edges across "
                             "it free to slide along it (not T, H or L)")  # fmt: skip
        if shortening != 0.0 and not displaced:
            raise ValueError("the shortening along " + "xy"[axis] + ": displaced edges (D or L) "
                             "normal to it")  # fmt: skip
        lift = []
        if len(displaced) == 2:
            lift = [(axis, 0, 0.5 * shortening), (axis, 1, -0.5 * shortening)]
        elif displaced == [0]:
            lift = [(axis, 0, shortening)]
        elif displaced == [1]:
            lift = [(axis, 1, -shortening)]
        powers = (pn, pt) if axis == 0 else (pt, pn)
        return _FieldBasis(self.orders, powers[0], powers[1], self.a, self.b, extras, lift)

    def _bases(self, delta=(0.0, 0.0)) -> dict:
        out = {"u1": self._inplane_basis("u1", delta), "u2": self._inplane_basis("u2", delta)}
        names = ["w"] + (["t1", "t2"] if self.shear else [])
        for name in names:
            px, py = self._out_powers(name)
            out[name] = _FieldBasis(self.orders, px, py, self.a, self.b)
        return out

    def _atoms(self) -> list[tuple[str, str]]:
        atoms = [("u1", "x"), ("u1", "y"), ("u2", "x"), ("u2", "y"), ("w", "x"), ("w", "y")]
        if self.shear:
            atoms += [("t1", "v"), ("t1", "x"), ("t1", "y"), ("t2", "v"), ("t2", "x"), ("t2", "y")]
        else:
            atoms += [("w", "xx"), ("w", "yy"), ("w", "xy")]
        return atoms

    def _linear_map(self) -> np.ndarray:
        """The generalized strains (``e11, e22, γ12, κ11, κ22, κ12`` and with the shear
        ``γ13, γ23``) of the atoms (the derivatives of the fields)."""
        index = {atom: k for k, atom in enumerate(self.atoms)}
        t = np.zeros((8 if self.shear else 6, len(self.atoms)))
        t[0, index["u1", "x"]] = t[1, index["u2", "y"]] = 1.0
        t[2, index["u1", "y"]] = t[2, index["u2", "x"]] = 1.0
        if self.shear:
            t[3, index["t1", "x"]] = t[4, index["t2", "y"]] = 1.0
            t[5, index["t1", "y"]] = t[5, index["t2", "x"]] = 1.0
            t[6, index["w", "x"]] = t[6, index["t1", "v"]] = 1.0
            t[7, index["w", "y"]] = t[7, index["t2", "v"]] = 1.0
        else:
            t[3, index["w", "xx"]] = t[4, index["w", "yy"]] = -1.0
            t[5, index["w", "xy"]] = -2.0
        return t

    def _constitutive(self) -> np.ndarray:
        """The stiffness of the generalized strains at the points ``(points, m, m)``."""
        abd = self.data["tensor"]
        if not self.shear:
            return abd
        c = np.zeros((abd.shape[0], 8, 8))
        c[:, :6, :6] = abd
        c[:, 6:, 6:] = self.data["shear_stiffness"]
        return c

    def _rigid_modes(self) -> tuple[np.ndarray, np.ndarray]:
        """The rigid motions that the conditions of the edges let the panel make, in the
        plane and out of it: coefficient vectors (columns, orthonormal)."""
        xc, yc = self.qx - 0.5 * self.a, self.qy - 0.5 * self.b
        zero, one = np.zeros_like(xc), np.ones_like(xc)
        inplane = [{"u1": one, "u2": zero}, {"u1": zero, "u2": one}, {"u1": -yc, "u2": xc}]
        out = [{"w": one}, {"w": xc, "t1": -one}, {"w": yc, "t2": -one}]
        found = []
        for group in (inplane, out):
            vectors = []
            for motion in group:
                vector = np.zeros(self.dofs)
                ok = True
                for name, values in motion.items():
                    if name not in self.bases:
                        continue
                    phi = self.phi[name]["v"]
                    c, *_ = np.linalg.lstsq(phi.T, values, rcond=None)
                    if np.linalg.norm(phi.T @ c - values) > 1e-8 * max(np.linalg.norm(values), 1.0):
                        ok = False
                        break
                    start = self.offsets[name]
                    vector[start : start + self.sizes[name]] = c
                if ok:
                    vectors.append(vector)
            if vectors:
                q, _ = np.linalg.qr(np.array(vectors).T)
                found.append(q)
            else:
                found.append(np.zeros((self.dofs, 0)))
        return found[0], found[1]

    # -- the fields at points ----------------------------------------------------------------

    def _block(self, name: str) -> slice:
        start = self.offsets[name]
        return slice(start, start + self.sizes[name])

    def _atom_values(self, c: np.ndarray) -> np.ndarray:
        """The atoms (the derivatives of the fields) at the points of the quadrature."""
        return np.array(
            [self.phi[name][kind].T @ c[self._block(name)] for name, kind in self.atoms]
        )

    def _lift_strains(self) -> np.ndarray:
        """The generalized strains of the prescribed displacements per unit load factor."""
        e = np.zeros((self._t0.shape[0], self.qx.size))
        e[0] = self.lifts["u1"]["x"]
        e[1] = self.lifts["u2"]["y"]
        return e

    def _eigen_resultants(self, loads: Loads) -> np.ndarray:
        """The resultants of the plate held flat per unit load factor (temperature and
        content) at the points ``(m, points)``."""
        out = np.zeros((self._t0.shape[0], self.qx.size))
        for change, key, what in ((loads.temperature, "thermal_resultants", "expands"),
                                  (loads.content, "swelling_resultants", "swells")):  # fmt: skip
            if change != 0.0:
                if key not in self.data:
                    raise ValueError(f"the loads: no ply or phase of the plate {what}")
                out[:6] += change * self.data[key].T
        return out

    def _context(self) -> dict:
        """The functions, the loads and the imperfection of the current analysis."""
        return {"bases": self.bases, "loads": getattr(self, "_current_loads", None),
                "w0": getattr(self, "_w0", None)}  # fmt: skip

    def _fields_at(self, c, factor, x, y, context=None) -> dict:
        x, y = np.asarray(x, dtype=float).reshape(-1), np.asarray(y, dtype=float).reshape(-1)
        bases = (context or {}).get("bases", self.bases)
        out = {}
        for name in self.names:
            values = bases[name].functions(x, y, ("v",))["v"]
            out[name] = values.T @ c[self._block(name)]
            if name in self.lifts:
                out[name] = out[name] + factor * bases[name].lift(x, y, ("v",))["v"]
        return out

    def _resultants_at(self, c, factor, x, y, nonlinear: bool, context=None) -> dict:
        x, y = np.asarray(x, dtype=float).reshape(-1), np.asarray(y, dtype=float).reshape(-1)
        context = context or self._context()
        bases = context.get("bases", self.bases)
        data = self.plate.at(x, y)
        cmat = data["tensor"]
        values = {}
        for name, kind in self.atoms:
            phi = bases[name].functions(x, y, (kind,))[kind]
            values[name, kind] = phi.T @ c[self._block(name)]
            if name in self.lifts and kind in ("x", "y"):
                values[name, kind] = values[name, kind] + factor * bases[name].lift(x, y)[kind]
        atoms = np.array([values[a] for a in self.atoms])
        e = self._t0 @ atoms
        if nonlinear:
            wx, wy = values["w", "x"], values["w", "y"]
            w0x, w0y = self._imperfection_at(x, y, context.get("w0"))
            e[0] += 0.5 * wx**2 + w0x * wx
            e[1] += 0.5 * wy**2 + w0y * wy
            e[2] += wx * wy + w0x * wy + wx * w0y
        stresses = np.einsum("nij,jn->ni", cmat, e[:6])
        loads = context.get("loads")
        changes = (0.0, 0.0) if loads is None else (loads.temperature, loads.content)
        for change, key in zip(changes, ("thermal_resultants", "swelling_resultants"), strict=True):
            if change != 0.0 and key in data:
                stresses = stresses + factor * change * data[key]
        out = {"N": stresses[:, :3], "M": stresses[:, 3:]}
        if self.shear:
            out["Q"] = np.einsum("nij,jn->ni", data["shear_stiffness"], e[6:])
        return out

    def _imperfection_at(self, x, y, w0=None) -> tuple[np.ndarray, np.ndarray]:
        if w0 is None:
            return np.zeros(np.size(x)), np.zeros(np.size(x))
        kind, value = w0
        if kind == "coefficients":
            f = self.bases["w"].functions(x, y, ("x", "y"))
            return f["x"].T @ value, f["y"].T @ value
        h = 1e-6 * max(self.a, self.b)
        gx = (evaluate(value, x + h, y) - evaluate(value, x - h, y)) / (2 * h)
        gy = (evaluate(value, x, y + h) - evaluate(value, x, y - h)) / (2 * h)
        return gx, gy

    # -- the matrices --------------------------------------------------------------------------

    def _assemble(self, p: np.ndarray) -> np.ndarray:
        """``Σ_q w_q Σ_αβ P_αβ(q) φ_α φ_β`` of the point matrices ``p`` (atoms x atoms x
        points) of the atoms."""
        k = np.zeros((self.dofs, self.dofs))
        w = self.weights
        scale = np.abs(p).max() if p.size else 0.0
        for i, (ni, ki) in enumerate(self.atoms):
            fi = self.phi[ni][ki]
            for j, (nj, kj) in enumerate(self.atoms):
                if j < i:
                    continue
                pij = p[i, j]
                if not np.any(np.abs(pij) > 1e-300 + 1e-15 * scale):
                    continue
                block = (fi * (w * pij)) @ self.phi[nj][kj].T
                k[self._block(ni), self._block(nj)] += block
                if j != i:
                    k[self._block(nj), self._block(ni)] += block.T
        return 0.5 * (k + k.T)

    def _vector(self, g: np.ndarray) -> np.ndarray:
        """``Σ_q w_q Σ_α g_α(q) φ_α`` of the values ``g`` (atoms x points)."""
        out = np.zeros(self.dofs)
        for i, (name, kind) in enumerate(self.atoms):
            if np.any(g[i]):
                out[self._block(name)] += self.phi[name][kind] @ (self.weights * g[i])
        return out

    def _tangent_map(self, atoms: np.ndarray | None, nonlinear: bool) -> np.ndarray:
        """The derivative of the generalized strains by the atoms at each point
        ``(points, m, atoms)``: the linear map, and the slopes of the deflection (with the
        imperfection) in the membrane strains of large deflections."""
        nq = self.qx.size
        t = np.broadcast_to(self._t0, (nq, *self._t0.shape)).copy()
        if nonlinear:
            ix = self.atoms.index(("w", "x"))
            iy = self.atoms.index(("w", "y"))
            sx = atoms[ix] + self._w0x
            sy = atoms[iy] + self._w0y
            t[:, 0, ix] += sx
            t[:, 1, iy] += sy
            t[:, 2, ix] += sy
            t[:, 2, iy] += sx
        return t

    def _geometric_points(self, stresses: np.ndarray) -> np.ndarray:
        """The point matrices of ``∫ ∇w · N ∇w`` of the membrane forces ``stresses[:3]``."""
        p = np.zeros((len(self.atoms), len(self.atoms), self.qx.size))
        ix = self.atoms.index(("w", "x"))
        iy = self.atoms.index(("w", "y"))
        p[ix, ix] = stresses[0]
        p[iy, iy] = stresses[1]
        p[ix, iy] = p[iy, ix] = stresses[2]
        return p

    def _stiffness_points(self, t: np.ndarray) -> np.ndarray:
        return np.einsum("nma,nmk,nkb->abn", t, self._c, t, optimize=True)

    def stiffness(self) -> np.ndarray:
        """The linear stiffness matrix of the panel (its unknowns: the coefficients of
        ``u1``, ``u2``, ``w`` and, with the shear, ``t1``, ``t2``)."""
        return self._assemble(self._stiffness_points(self._tangent_map(None, False)))

    def mass(self) -> np.ndarray:
        """The mass matrix (the ``mass_moments`` of the plate: its mass, the first moment
        and the rotary inertia of its mass)."""
        if "mass_moments" not in self.data:
            raise ValueError("the vibrations of a panel: the mass of its plate (densities)")
        m, first, inertia = self.data["mass_moments"].T
        w = self.weights
        v = {name: self.phi[name]["v"] for name in self.names}
        if self.shear:
            rot = {"1": ("t1", v["t1"], 1.0), "2": ("t2", v["t2"], 1.0)}
        else:
            rot = {"1": ("w", self.phi["w"]["x"], -1.0), "2": ("w", self.phi["w"]["y"], -1.0)}
        out = np.zeros((self.dofs, self.dofs))

        def add(a, fa, b, fb, coefficient):
            block = (fa * (w * coefficient)) @ fb.T
            out[self._block(a), self._block(b)] += block

        for name in ("u1", "u2", "w"):
            add(name, v[name], name, v[name], m)
        for axis, (name, f, sign) in rot.items():
            add(name, f, name, f, inertia)
            u = "u" + axis
            add(u, v[u], name, f, sign * first)
            add(name, f, u, v[u], sign * first)
        return 0.5 * (out + out.T)

    def _external(self, loads: Loads) -> np.ndarray:
        """The external forces per unit load factor: the pressure, the point forces and
        the resultants along the free edges."""
        f = np.zeros(self.dofs)
        pressure = loads.pressure
        if callable(pressure) or float(pressure) != 0.0:
            p = evaluate(pressure, self.qx, self.qy)
            f[self._block("w")] += self.phi["w"]["v"] @ (self.weights * p)
        for x, y, force in loads.forces:
            if not (0.0 <= x <= self.a and 0.0 <= y <= self.b):
                raise ValueError("the loads: a point force outside the panel")
            f[self._block("w")] += force * self.bases["w"].functions([x], [y], ("v",))["v"][:, 0]
        if loads.resultants is not None and any(loads.resultants):
            n11, n22, n12 = loads.resultants
            gy, wy = self._axis_rule(self.b, (), self.orders[1] + 4)
            gx, wx = self._axis_rule(self.a, (), self.orders[0] + 4)
            edges = ((np.zeros_like(gy), gy, wy, (-1.0, 0.0)),
                     (gx, np.zeros_like(gx), wx, (0.0, -1.0)),
                     (np.full_like(gy, self.a), gy, wy, (1.0, 0.0)),
                     (gx, np.full_like(gx, self.b), wx, (0.0, 1.0)))  # fmt: skip
            for x, y, w, (nx, ny) in edges:
                traction = (n11 * nx + n12 * ny, n12 * nx + n22 * ny)
                for name, t in zip(("u1", "u2"), traction, strict=True):
                    if t != 0.0:
                        values = self.bases[name].functions(x, y, ("v",))["v"]
                        f[self._block(name)] += t * (values @ w)
        return f

    # -- the analyses --------------------------------------------------------------------------

    def _prepare(self, loads: Loads, nonlinear: bool = False, imperfection=None) -> None:
        """The functions of the loads: the lifts of the shortening, the eigen-resultants,
        the external forces and the imperfection."""
        self.bases = self._bases(loads.shortening)
        self.lifts = {name: self.bases[name].lift(self.qx, self.qy) for name in ("u1", "u2")}
        self._current_loads = loads
        self._elift = self._lift_strains()
        self._eigen = self._eigen_resultants(loads)
        self._fext = self._external(loads)
        self._w0 = imperfection
        if imperfection is None:
            self._w0x = self._w0y = np.zeros(self.qx.size)
        else:
            self._w0x, self._w0y = self._imperfection_at(self.qx, self.qy, imperfection)

    def _reduction(self) -> np.ndarray:
        """A basis of the unknowns without the rigid motions in the plane that the edges
        let the panel make (the loads must then balance in its plane)."""
        if self._rigid_out.shape[1]:
            raise ValueError("the panel: supports that hold it out of its plane (a clamped edge, "
                             "or two simply supported)")  # fmt: skip
        if self._rigid_inplane.shape[1] == 0:
            return np.eye(self.dofs)
        return null_space(self._rigid_inplane.T)

    def _state(self, c, factor, nonlinear: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The atoms, the generalized strains and the resultants at the points."""
        atoms = self._atom_values(c)
        e = self._t0 @ atoms + factor * self._elift
        if nonlinear:
            ix = self.atoms.index(("w", "x"))
            iy = self.atoms.index(("w", "y"))
            wx, wy = atoms[ix], atoms[iy]
            e[0] += 0.5 * wx**2 + self._w0x * wx
            e[1] += 0.5 * wy**2 + self._w0y * wy
            e[2] += wx * wy + self._w0x * wy + wx * self._w0y
        s = np.einsum("nij,jn->in", self._c, e) + factor * self._eigen
        return atoms, e, s

    def static(self, loads: Loads | None = None, **keywords) -> PanelState:
        """The linear response of the panel to the ``loads`` (a :class:`Loads` or its
        entries as keywords) at the load factor one (on the panel's own orders)."""
        return self._static(_loads(loads, keywords))

    def _static(self, loads: Loads) -> PanelState:
        self._prepare(loads)
        z = self._reduction()
        k = self.stiffness()
        rhs = self._fext - self._vector(np.einsum("nma,mn->an", self._tangent_map(None, False),
                                                  np.einsum("nij,jn->in", self._c, self._elift)
                                                  + self._eigen))  # fmt: skip
        kz = z.T @ k @ z
        c = z @ np.linalg.solve(0.5 * (kz + kz.T), z.T @ rhs)
        return PanelState(self, c, 1.0, False, self._context())

    def geometric(self, state: PanelState) -> np.ndarray:
        """The geometric stiffness ``∫ ∇w · N ∇w`` of the membrane forces of a state."""
        _, _, s = self._state(state.coefficients, state.factor, False)
        return self._assemble(self._geometric_points(s))

    def buckling(self, loads: Loads | None = None, *, modes: int = 4, grid: int = 41,
                 **keywords) -> PanelBuckling:  # fmt: skip
        """The linear buckling of the panel under the ``loads``: the state before buckling
        (:meth:`static`), its membrane forces at every point, and the lowest ``modes``
        load factors of ``(K + λ K_G) φ = 0`` with their modes."""
        loads = _loads(loads, keywords)
        return self._following(loads, "buckling", modes)._buckling(loads, modes, grid)

    def _condensed(self, pre: PanelState):
        """The buckling of the panel from the state ``pre`` condensed onto its deflection
        (:func:`~morphogen.homogenization.panels._condensed`: its geometric stiffness holds
        the deflection alone), its rigid motions in the plane left out."""
        self._reduction()  # (a panel held out of its plane)
        return _condensed(self.stiffness(), self.geometric(pre), self._block("w"),
                          self._rigid_inplane)  # fmt: skip

    def _buckling(self, loads: Loads, modes: int, grid: int) -> PanelBuckling:
        pre = self._static(loads)
        k, g, expand = self._condensed(pre)
        mu, vectors = eigh(-g, k)
        floor = 1e-10 * max(float(np.abs(mu).max()), 1e-300)
        keep = np.flatnonzero(mu > floor)[::-1][: int(modes)]
        if keep.size == 0:
            raise ValueError("buckling: nothing compresses the panel (no mode buckles)")
        factors = np.full(int(modes), np.nan)
        factors[: keep.size] = 1.0 / mu[keep]
        vectors = expand(vectors[:, keep])
        shapes, x, y = self._shapes(vectors, grid)
        for k_, s in enumerate(shapes):  # (each mode its largest deflection positive)
            sign = 1.0 if s.ravel()[np.argmax(np.abs(s))] >= 0.0 else -1.0
            vectors[:, k_] *= sign
            shapes[k_] = s * sign
        return PanelBuckling(factors, vectors, shapes, x, y, pre, self)

    def _shapes(self, vectors: np.ndarray, count: int):
        x = np.linspace(0.0, self.a, int(count))
        y = np.linspace(0.0, self.b, int(count))
        xx, yy = np.meshgrid(x, y)
        values = self.bases["w"].functions(xx.ravel(), yy.ravel(), ("v",))["v"]
        out = []
        for v in vectors.T:
            f = (values.T @ v[self._block("w")]).reshape(len(y), len(x))
            top = np.abs(f).max()
            out.append(f / top if top > 0.0 else f)
        return np.array(out), x, y

    def frequencies(self, loads: Loads | None = None, *, modes: int = 6, grid: int = 41,
                    **keywords) -> PanelBuckling:  # fmt: skip
        """The lowest ``modes`` natural angular frequencies of the panel (in ``factors``)
        and their modes, prestressed by the ``loads`` (their state before buckling) or
        not. The rigid motions in its plane that its edges allow are left out; a panel free
        to move out of its plane has those among them (zero frequencies)."""
        loads = _loads(loads, keywords)
        return self._following(loads, "frequencies", modes)._frequencies(loads, modes, grid)

    def _frequencies(self, loads: Loads, modes: int, grid: int) -> PanelBuckling:
        pre = None if loads.empty() else self._static(loads)
        k = self.stiffness()
        if pre is not None:
            k = k + self.geometric(pre)
        m = self.mass()
        z = np.eye(self.dofs)
        if self._rigid_inplane.shape[1]:  # (its rigid motions in its plane left out)
            z = null_space(self._rigid_inplane.T @ m)
        k, m = z.T @ k @ z, z.T @ m @ z
        count = min(int(modes), k.shape[0])
        values, vectors = eigh(0.5 * (k + k.T), 0.5 * (m + m.T), subset_by_index=(0, count - 1))
        vectors = z @ vectors
        shapes, x, y = self._shapes(vectors, grid)
        return PanelBuckling(np.sqrt(np.clip(values, 0.0, None)), vectors, shapes, x, y, pre,
                             self)  # fmt: skip

    def _system(self, z: np.ndarray):
        """The residual, the tangent and the reference loads of the path in the reduced
        unknowns."""

        def system(y, factor):
            c = z @ y
            atoms, _e, s = self._state(c, factor, True)
            t = self._tangent_map(atoms, True)
            g = self._vector(np.einsum("nma,mn->an", t, s))
            r = z.T @ (g - factor * self._fext)
            p = self._stiffness_points(t) + self._geometric_points(s)
            k = z.T @ self._assemble(p) @ z
            ds = np.einsum("nij,jn->in", self._c, self._elift) + self._eigen
            q = z.T @ (self._fext - self._vector(np.einsum("nma,mn->an", t, ds)))
            return r, 0.5 * (k + k.T), q

        return system

    def path(self, loads: Loads | None = None, *, until: float = 1.0, increment: float = 0.05,
             imperfection=None, steps: int = 200, stop=None, tol: float = 1e-8,
             iterations: int = 15, max_length: float | None = None, growth: float = 2.0,
             **keywords) -> PanelPath:  # fmt: skip
        """The path of large deflection of the panel (von Kármán) under the ``loads``,
        their factor from zero to ``until``, by the arc-length method: ``increment`` the
        factor of the first step; ``imperfection``: the initial deflection ``w0``, a
        function of the points, the coefficients of ``w`` or of all the unknowns (as those of
        a buckling mode, ``buckling.modes[:, k]``, of this panel or of one of more
        polynomials that it solved, ``buckling.panel``), or a number, the amplitude of the
        first buckling mode under the same loads (its largest deflection); ``stop(state)``:
        stop after the first state where it is true; ``steps``, ``tol``, ``iterations``,
        ``max_length``, ``growth``: those of :func:`~morphogen.shells.continuation.
        arc_length`."""
        loads = _loads(loads, keywords)
        panel = self._following(loads, "buckling")
        if imperfection is not None and not callable(imperfection) and np.ndim(imperfection):
            # (coefficients: those of the panel whose functions they are of)
            size = np.asarray(imperfection).size
            for candidate in (panel, self, *self._grown.values()):
                if size in (candidate.dofs, candidate.sizes["w"]):
                    panel = candidate
                    break
        if panel is not self:
            return panel.path(loads, until=until, increment=increment,
                              imperfection=imperfection, steps=steps, stop=stop, tol=tol,
                              iterations=iterations, max_length=max_length,
                              growth=growth)  # fmt: skip
        w0 = None
        if imperfection is not None:
            if callable(imperfection):
                w0 = ("function", imperfection)
            elif np.ndim(imperfection) == 0:
                if float(imperfection) != 0.0:
                    vector = self.buckling(loads, modes=1).modes[:, 0]
                    scale = float(imperfection) / max(self._w_peak(vector), 1e-300)
                    w0 = ("coefficients", scale * vector[self._block("w")])
            else:
                vector = np.asarray(imperfection, dtype=float).reshape(-1)
                if vector.size == self.dofs:
                    vector = vector[self._block("w")]
                if vector.size != self.sizes["w"]:
                    raise ValueError("imperfection: the coefficients of w (or of all the unknowns)")
                w0 = ("coefficients", vector)
        self._prepare(loads, True, w0)
        z = self._reduction()
        system = self._system(z)

        def stopping(y, factor):
            state = PanelState(self, z @ y, factor, True, self._context())
            return bool(stop(state)) if stop is not None else False

        result: ContinuationPath = arc_length(system, np.zeros(z.shape[1]), 0.0,
                                              increment=increment, steps=steps, until=until,
                                              stop=stopping if stop is not None else None,
                                              tol=tol, iterations=iterations, max_length=max_length,
                                              growth=growth)  # fmt: skip
        context = self._context()
        states = [PanelState(self, z @ y, float(f), True, context)
                  for y, f in zip(result.states, result.factors, strict=True)]  # fmt: skip
        centre = np.array([s.centre for s in states])
        delta = np.asarray(loads.shortening)
        forces = np.full((len(states), 2), np.nan)
        for k_, s in enumerate(states):
            _, _, stress = self._state(s.coefficients, s.factor, True)
            for axis in (0, 1):
                if delta[axis] != 0.0:
                    lift = self._elift[axis]
                    forces[k_, axis] = float(self.weights @ (lift * stress[axis])) / delta[axis]
        return PanelPath(result.factors, states, centre, np.outer(result.factors, delta), forces,
                         result.iterations, result.reason)  # fmt: skip

    def _w_peak(self, vector: np.ndarray) -> float:
        """The largest magnitude of the deflection of a vector of unknowns (on a grid)."""
        shapes = self._raw_deflection(vector, 41)
        return float(np.abs(shapes).max())

    def _raw_deflection(self, vector: np.ndarray, count: int) -> np.ndarray:
        x = np.linspace(0.0, self.a, int(count))
        y = np.linspace(0.0, self.b, int(count))
        xx, yy = np.meshgrid(x, y)
        values = self.bases["w"].functions(xx.ravel(), yy.ravel(), ("v",))["v"]
        return values.T @ vector[self._block("w")]
