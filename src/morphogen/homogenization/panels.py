"""Rectangular panels of homogenized plates: their buckling, their vibrations and their
deflection under a pressure.

The homogenized plate of a periodic cell (:func:`~morphogen.homogenization.plates.
plate_stiffness`: its stiffness ``[[A, B], [B^T, D]]``, its transverse shear ``F``, its mass
and its thermal resultants) carries the panels cut from it: a rectangle ``a × b`` whose
edges ``x = 0``, ``y = 0``, ``x = a`` and ``y = b`` — in that order in ``edges`` — are each
simply supported (``S``: the deflection and the rotation along the edge zero), clamped
(``C``: the deflection and both rotations zero) or free (``F``). Its fields — the deflection
``w``; with the transverse shear its rotations ``θ1``, ``θ2`` (Reissner and Mindlin; without,
Kirchhoff and Love's ``θ = -∇w``); and for an unsymmetric plate (its coupling ``B`` or the
first moment of its mass) its displacements in its plane ``u1``, ``u2`` — are sums of
products of Legendre polynomials of ``x`` and of ``y`` times the powers of ``x``, ``a - x``,
``y`` and ``b - y`` that hold the conditions of its edges (the method of Ritz; the conditions
of its free edges and the moments of its simply supported ones natural). The energy of the
plate — its generalized strains ``e = (u1,1, u2,2, u1,2 + u2,1)``, ``κ = (θ1,1, θ2,2, θ1,2 +
θ2,1)`` and ``γ = ∇w + θ``, those of :func:`~morphogen.homogenization.plates.plate_waves`
— gives its stiffness ``K``; uniform membrane forces ``N`` its geometric stiffness ``∫ ∇w ·
N ∇w``; its mass, the first moment and the rotary inertia of its mass its matrix of mass.

* :func:`panel_buckling`: the load factors of ``(K + λ K_G) φ = 0`` under the membrane forces,
  or a change of temperature or of content of the panel held in its plane by its edges.
* :func:`panel_frequencies`: its natural angular frequencies, prestressed or not.
* :func:`panel_deflection`: its deflection under a uniform pressure.

The prestress is uniform: the forces given, applied along the edges that move freely in
the plane, or those of the plate held in its plane under a change of temperature or of
content (``held="plane"``: its supported edges hold it in its plane); the bending that the
thermal moments of an unsymmetric plate would cause before it buckles is left out.

References: S. P. Timoshenko, J. M. Gere, Theory of Elastic Stability (1961); S. P.
Timoshenko, S. Woinowsky-Krieger, Theory of Plates and Shells (1959); A. W. Leissa,
Vibration of Plates, NASA SP-160 (1969); J. N. Reddy, Mechanics of Laminated Composite
Plates and Shells (2004).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import eigh, null_space

from morphogen.settings import without_blas_threads

__all__ = [
    "EDGES",
    "PanelDeflection",
    "PanelModes",
    "panel_buckling",
    "panel_deflection",
    "panel_entries",
    "panel_entry_names",
    "panel_frequencies",
    "panel_result",
    "supports",
]

#: The conditions of the edges of a panel: simply supported, clamped, free
EDGES = {"S": "simply supported", "C": "clamped", "F": "free"}


@dataclass
class PanelModes:
    """The modes of a rectangular panel: their ``values`` (load factors or angular
    frequencies, increasing) and the deflection of each on a grid of its surface
    (``shapes``: modes x len(y) x len(x), its largest magnitude one), at ``x`` and ``y``."""

    values: np.ndarray
    shapes: np.ndarray
    x: np.ndarray
    y: np.ndarray


@dataclass
class PanelDeflection:
    """The deflection of a rectangular panel under a uniform pressure: its ``field`` on a
    grid of its surface (len(y) x len(x), at ``x`` and ``y``), its largest magnitude
    ``max`` and its value at the ``centre``."""

    field: np.ndarray
    x: np.ndarray
    y: np.ndarray
    max: float
    centre: float


def supports(edges) -> bool:
    """Whether the edges of a panel hold it against its rigid motions: a clamped edge, or
    two simply supported."""
    text = _edges(edges)
    return "C" in text or text.count("S") >= 2


def panel_entry_names(modes: int = 3, frequencies: bool = False) -> tuple[str, ...]:
    """The names of the scalar entries of a panel of a plate in the runs
    (:func:`panel_entries`): its ``modes`` lowest load factors (``buckling``,
    ``buckling2``...), with the densities as many angular frequencies (``omega1``...), and
    its largest deflection per unit pressure (``deflection``)."""
    names = ["buckling", *(f"buckling{i}" for i in range(2, int(modes) + 1))]
    if frequencies:
        names += [f"omega{i}" for i in range(1, int(modes) + 1)]
    return (*names, "deflection")


def panel_entries(result: dict) -> dict[str, float]:
    """The scalar entries of a panel of a plate (the result of the property
    ``plate_panel`` of :func:`~morphogen.homogenization.apparent.homogenize`, of
    :func:`panel_result`), by the names of :func:`panel_entry_names`."""
    out = {("buckling" if i == 0 else f"buckling{i + 1}"): float(v)
           for i, v in enumerate(result["buckling"])}  # fmt: skip
    out.update({f"omega{i + 1}": float(v) for i, v in enumerate(result.get("omega", ()))})
    out["deflection"] = float(result["deflection"])
    return out


def panel_result(stiffness: dict, size, edges: str = "SSSS", *, forces=None,
                 temperature: float | None = None, content: float | None = None, held=None,
                 modes: int = 3, order: int = 10) -> dict:  # fmt: skip
    """A rectangular panel of the homogenized plate (the property ``plate_panel`` of the
    runs): the ``modes`` lowest load factors of its buckling under the membrane ``forces``
    (by default a unit compression N11, none under a change of ``temperature`` or of
    ``content`` of the panel ``held`` in its plane), with the mass of the plate its
    ``modes`` lowest angular frequencies (``omega``), and its largest deflection under a
    unit pressure (``deflection``)."""
    changed = bool(temperature) or bool(content)
    if forces is None:
        forces = [0.0, 0.0, 0.0] if changed else [-1.0, 0.0, 0.0]
    buckling = panel_buckling(stiffness, size, edges, forces, temperature=temperature,
                              content=content, held=held, modes=modes, order=order)  # fmt: skip
    deflection = panel_deflection(stiffness, size, edges, 1.0, order=order)
    out = {"size": [float(v) for v in np.asarray(size, dtype=float).reshape(-1)],
           "edges": _edges(edges), "buckling": buckling.values,
           "deflection": deflection.max}  # fmt: skip
    if stiffness.get("mass_moments") is not None:
        out["omega"] = panel_frequencies(stiffness, size, edges, modes=modes, order=order).values
    return out


def _edges(edges) -> str:
    """The four conditions of the edges x = 0, y = 0, x = a, y = b."""
    text = str(edges).upper()
    if len(text) != 4 or any(c not in EDGES for c in text):
        raise ValueError("edges: four letters among S, C and F, those of the edges x = 0, "
                         "y = 0, x = a and y = b (SSSS: simply supported)")  # fmt: skip
    return text


def _basis(count: int, powers: tuple[int, int], xi: np.ndarray) -> tuple[np.ndarray, ...]:
    """The values and the first and second derivatives along ``ξ`` (on [0, 1]) of the
    ``count`` functions ``ξ^p (1 - ξ)^q P_k(2ξ - 1)`` (``(p, q) = powers``)."""
    p, q = powers
    t = 2.0 * xi - 1.0
    eye = np.eye(count)
    values = np.array([legendre.legval(t, c) for c in eye])
    first = np.array([legendre.legval(t, legendre.legder(c, 1)) for c in eye]) * 2.0
    second = np.array([legendre.legval(t, legendre.legder(c, 2)) for c in eye]) * 4.0
    g = xi**p * (1.0 - xi) ** q

    def term(power, order):  # (the derivatives of ξ^p and of (1 - ξ)^q)
        if order == 0:
            return power
        if order == 1:
            return 0.0 if power == 0 else power
        return 0.0 if power < 2 else power * (power - 1)

    dg = (term(p, 1) * xi ** max(p - 1, 0) * (1.0 - xi) ** q
          - term(q, 1) * xi**p * (1.0 - xi) ** max(q - 1, 0))  # fmt: skip
    d2g = (term(p, 2) * xi ** max(p - 2, 0) * (1.0 - xi) ** q
           - 2.0 * term(p, 1) * term(q, 1) * xi ** max(p - 1, 0) * (1.0 - xi) ** max(q - 1, 0)
           + term(q, 2) * xi**p * (1.0 - xi) ** max(q - 2, 0))  # fmt: skip
    return values * g, first * g + values * dg, second * g + 2.0 * first * dg + values * d2g


class _Panel:
    """The Ritz space of a rectangular panel of a homogenized plate: its fields, their
    functions at the points of the quadrature, and the matrices of its energies."""

    def __init__(self, stiffness: dict, size, edges, *, order: int, shear: bool,
                 held: bool = False) -> None:  # fmt: skip
        edges_ab = np.asarray(size, dtype=float).reshape(-1)
        if edges_ab.size != 2 or not np.all(edges_ab > 0.0) or not np.all(np.isfinite(edges_ab)):
            raise ValueError("size: the edges a and b of the panel, positive")
        a, b = float(edges_ab[0]), float(edges_ab[1])
        if int(order) < 2:
            raise ValueError("order: two polynomials at least along each edge")
        self.a, self.b, self.n = a, b, int(order)
        self.edges = _edges(edges)
        abd = np.asarray(stiffness["tensor"], dtype=float)
        self.shear = bool(shear) and stiffness.get("shear_stiffness") is not None
        c = abd
        if self.shear:
            c = np.zeros((8, 8))
            c[:6, :6] = abd
            c[6:, 6:] = np.asarray(stiffness["shear_stiffness"], dtype=float)
        self.c = c
        moments = stiffness.get("mass_moments")
        self.moments = None if moments is None else np.asarray(moments, dtype=float)
        coupled = np.abs(abd[:3, 3:]).max() > 1e-10 * np.abs(abd).max()
        if self.moments is not None:  # (the first moment of its mass couples its waves too)
            m, first, inertia = self.moments
            coupled |= abs(first) > 1e-10 * np.sqrt(abs(m * inertia))
        self.inplane = bool(coupled)
        self.held = bool(held)
        if self.held and "F" in self.edges:
            raise ValueError("held: a panel held in its plane by all its edges (S or C)")
        # the quadrature: Gauss and Legendre, exact for the products of the functions
        gauss_x, weight_x = legendre.leggauss(self.n + 6)
        xi, wx = 0.5 * (gauss_x + 1.0), 0.5 * weight_x
        self.points = xi
        self.weights = np.outer(wx, wx).ravel() * a * b  # (y major, x minor)
        self.fields = self._fields()
        self.sizes = {name: f["value"].shape[0] for name, f in self.fields.items()}
        offsets, total = {}, 0
        for name in self.fields:
            offsets[name] = total
            total += self.sizes[name]
        self.offsets, self.dofs = offsets, total

    def _powers(self, field: str) -> tuple[tuple[int, int], tuple[int, int]]:
        """The powers of the boundary factors of a field along x and along y."""
        left, bottom, right, top = self.edges

        def power(edge: str, normal: bool) -> int:
            # the deflection: S or C (Kirchhoff's clamped: its slope too); the rotations:
            # the normal one on a clamped edge, the tangential one on S and C; the
            # displacements of the plane on the supported edges of a panel held there
            if field == "w":
                return 0 if edge == "F" else (2 if edge == "C" and not self.shear else 1)
            if field in ("t1", "t2"):
                return 1 if (edge == "C" or (edge == "S" and not normal)) else 0
            return 1 if (self.held and edge != "F") else 0

        # (θ1 is the normal rotation on the edges x = const, θ2 on y = const)
        nx = field != "t2"  # the rotation normal to the edges x = 0 and x = a: θ1
        ny = field != "t1"
        return ((power(left, nx), power(right, nx)), (power(bottom, ny), power(top, ny)))

    def _fields(self) -> dict:
        names = ["w"]
        if self.shear:
            names += ["t1", "t2"]
        if self.inplane:
            names = ["u1", "u2", *names]
        n, xi = self.n, self.points
        out = {}
        for name in names:
            (px, qx), (py, qy) = self._powers(name)
            fx, dfx, d2fx = _basis(n, (px, qx), xi)
            fy, dfy, d2fy = _basis(n, (py, qy), xi)
            a, b = self.a, self.b

            def tensor(gx, gy):  # (functions i + n j at the points p_y n_g + p_x)
                return np.einsum("ip,jq->jiqp", gx, gy).reshape(n * n, -1)

            out[name] = {"value": tensor(fx, fy), "x": tensor(dfx / a, fy),
                         "y": tensor(fx, dfy / b), "xx": tensor(d2fx / a**2, fy),
                         "yy": tensor(fx, d2fy / b**2),
                         "xy": tensor(dfx / a, dfy / b)}  # fmt: skip
        return out

    def _block(self, name: str, rows: np.ndarray) -> np.ndarray:
        """``rows`` of a field placed among all the unknowns."""
        out = np.zeros((self.dofs, rows.shape[1]))
        start = self.offsets[name]
        out[start : start + self.sizes[name]] = rows
        return out

    def _strains(self) -> list[np.ndarray]:
        """The generalized strains of the functions at the points of the quadrature."""
        f, zero = self.fields, np.zeros((self.dofs, self.weights.size))
        strains = [zero.copy() for _ in range(8 if self.shear else 6)]
        if self.inplane:
            strains[0] = self._block("u1", f["u1"]["x"])
            strains[1] = self._block("u2", f["u2"]["y"])
            strains[2] = self._block("u1", f["u1"]["y"]) + self._block("u2", f["u2"]["x"])
        if self.shear:
            strains[3] = self._block("t1", f["t1"]["x"])
            strains[4] = self._block("t2", f["t2"]["y"])
            strains[5] = self._block("t1", f["t1"]["y"]) + self._block("t2", f["t2"]["x"])
            strains[6] = self._block("w", f["w"]["x"]) + self._block("t1", f["t1"]["value"])
            strains[7] = self._block("w", f["w"]["y"]) + self._block("t2", f["t2"]["value"])
        else:
            strains[3] = -self._block("w", f["w"]["xx"])
            strains[4] = -self._block("w", f["w"]["yy"])
            strains[5] = -2.0 * self._block("w", f["w"]["xy"])
        return strains

    def stiffness(self) -> np.ndarray:
        strains, w = self._strains(), self.weights
        out = np.zeros((self.dofs, self.dofs))
        for i, ei in enumerate(strains):
            for j, ej in enumerate(strains):
                if self.c[i, j] != 0.0 and ei.any() and ej.any():
                    out += self.c[i, j] * (ei * w) @ ej.T
        return 0.5 * (out + out.T)

    def geometric(self, forces) -> np.ndarray:
        """``∫ ∇w · N ∇w`` of the membrane forces ``(N11, N22, N12)``."""
        n11, n22, n12 = (float(v) for v in forces)
        wx = self._block("w", self.fields["w"]["x"])
        wy = self._block("w", self.fields["w"]["y"])
        w = self.weights
        out = n11 * (wx * w) @ wx.T + n22 * (wy * w) @ wy.T + n12 * ((wx * w) @ wy.T
                                                                     + (wy * w) @ wx.T)  # fmt: skip
        return 0.5 * (out + out.T)

    def mass(self) -> np.ndarray:
        if self.moments is None:
            raise ValueError("the vibrations of a panel: the mass of its plate (plate_stiffness "
                             "with the densities of its phases)")  # fmt: skip
        m, first, inertia = (float(v) for v in self.moments)
        f, w = self.fields, self.weights

        def product(p, q):
            return (p * w) @ q.T

        values = {name: self._block(name, f[name]["value"]) for name in f}
        out = m * product(values["w"], values["w"])
        if self.shear:
            out += inertia * (product(values["t1"], values["t1"])
                              + product(values["t2"], values["t2"]))  # fmt: skip
            rotations = (values["t1"], values["t2"])
        else:
            wx = self._block("w", f["w"]["x"])
            wy = self._block("w", f["w"]["y"])
            out += inertia * (product(wx, wx) + product(wy, wy))
            rotations = (-wx, -wy)
        if self.inplane:
            for name, rotation in zip(("u1", "u2"), rotations, strict=True):
                out += m * product(values[name], values[name])
                out += first * (product(values[name], rotation) + product(rotation, values[name]))
        return 0.5 * (out + out.T)

    def load(self, pressure: float) -> np.ndarray:
        """The forces of a uniform pressure on the deflection."""
        return self._block("w", self.fields["w"]["value"]) @ self.weights * float(pressure)

    def rigid(self) -> np.ndarray:
        """The rigid motions of the panel in its plane (unknowns x 3: its translations along
        x and y, its rotation about z), those of a panel free in its plane: polynomials of
        the first degree, ``1`` and ``(-y, x)``, in the functions of ``u1`` and ``u2`` (the
        Legendre polynomials P0 and P1, ``x = a (P0 + P1) / 2``)."""
        out = np.zeros((self.dofs, 3))
        n, u1, u2 = self.n, self.offsets["u1"], self.offsets["u2"]
        out[u1, 0] = out[u2, 1] = 1.0  # (the function i + n j: P_i(x) P_j(y))
        out[u2, 2] = out[u2 + 1, 2] = 0.5 * self.a
        out[u1, 2] = out[u1 + n, 2] = -0.5 * self.b
        return out

    def free(self, mass: np.ndarray | None = None) -> np.ndarray:
        """A basis of the unknowns without the rigid motions of a panel free in its plane
        (its translations and its rotation in its plane, which neither its stiffness nor its
        geometric stiffness nor a pressure see), or the identity: orthogonal to them for the
        ``mass``, so that the modes of its vibrations are those of the panel, or simply."""
        if not self.inplane or self.held:
            return np.eye(self.dofs)
        rigid = self.rigid()
        return null_space((rigid.T @ mass) if mass is not None else rigid.T)

    def supported(self) -> bool:
        """Whether the supports of the panel hold it against its rigid motions."""
        return "C" in self.edges or self.edges.count("S") >= 2

    def grid(self, count: int = 41) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The deflections of the functions on a grid of the panel (its points x and y)."""
        xi = np.linspace(0.0, 1.0, int(count))
        (px, qx), (py, qy) = self._powers("w")
        fx, _, _ = _basis(self.n, (px, qx), xi)
        fy, _, _ = _basis(self.n, (py, qy), xi)
        values = np.einsum("ip,jq->jiqp", fx, fy).reshape(self.n * self.n, -1)
        return self._block("w", values), xi * self.a, xi * self.b


def _loading(stiffness: dict, resultants, temperature, content, held):
    """The uniform membrane forces of the prestress of a panel and whether it is held."""
    from morphogen.homogenization.plate_buckling import _homogenized_forces, _prestress_loading

    if held not in (None, "plane"):
        raise ValueError("held: 'plane' (the panel held in its plane by its edges) or None")
    loading = _prestress_loading(resultants, temperature, content, held)
    if loading is None:
        return None, held is not None
    sums = _homogenized_forces(stiffness, *loading)
    return sums[:3], held is not None


def _shapes(panel: _Panel, vectors: np.ndarray, count: int):
    values, x, y = panel.grid(count)
    shapes = []
    for v in vectors.T:
        field = (values.T @ v).reshape(len(y), len(x))
        top = np.abs(field).max()
        shapes.append(field / top if top > 0.0 else field)
    return np.array(shapes), x, y


@without_blas_threads
def panel_buckling(stiffness: dict, size, edges: str = "SSSS", resultants=None, *,
                   temperature: float | None = None, content: float | None = None,
                   held=None, modes: int = 4, order: int = 10, shear: bool = True,
                   grid: int = 41) -> PanelModes:  # fmt: skip
    """The linear buckling of a rectangular panel ``a × b`` (``size``) of the homogenized
    plate (``stiffness``: :func:`~morphogen.homogenization.plates.plate_stiffness`, with its
    transverse shear for ``shear``) whose edges are ``edges`` (see the module): the lowest
    ``modes`` load factors of the uniform membrane ``resultants`` (N11, N22, N12; negative in
    compression), or of the changes of ``temperature`` and of ``content`` of the panel held
    in its plane by its edges (``held="plane"``; its ``thermal_resultants`` and
    ``swelling_resultants``: the factors are then the critical changes over those given),
    and their shapes. ``order`` Legendre polynomials along each edge for each field (more
    for the higher modes and the long panels). Simply supported on all its edges, a plate
    without coupling buckles as its waves of :func:`~morphogen.homogenization.
    plate_buckling.homogenized_buckling` at ``(mπ/a, nπ/b)``."""
    forces, holds = _loading(stiffness, resultants, temperature, content, held)
    if forces is None:
        raise ValueError("panel_buckling: membrane forces, or a change of temperature or of "
                         "content of the panel held in its plane")  # fmt: skip
    panel = _Panel(stiffness, size, edges, order=order, shear=shear, held=holds)
    if not panel.supported():
        raise ValueError("panel_buckling: supports that hold the panel (a clamped edge, or "
                         "two simply supported)")  # fmt: skip
    z = panel.free()
    k = z.T @ panel.stiffness() @ z
    g = z.T @ panel.geometric(forces) @ z
    mu, vectors = eigh(-g, 0.5 * (k + k.T))
    floor = 1e-10 * max(float(np.abs(mu).max()), 1e-300)
    keep = np.flatnonzero(mu > floor)[::-1][: int(modes)]
    if keep.size == 0:
        raise ValueError("panel_buckling: nothing compresses the panel (no mode buckles)")
    factors = np.full(int(modes), np.nan)
    factors[: keep.size] = 1.0 / mu[keep]
    shapes, x, y = _shapes(panel, z @ vectors[:, keep], grid)
    return PanelModes(factors, shapes, x, y)


@without_blas_threads
def panel_frequencies(stiffness: dict, size, edges: str = "SSSS", *, modes: int = 6,
                      order: int = 10, shear: bool = True, resultants=None,
                      temperature: float | None = None, content: float | None = None,
                      held=None, grid: int = 41) -> PanelModes:  # fmt: skip
    """The lowest ``modes`` natural angular frequencies of a rectangular panel of the
    homogenized plate (as for :func:`panel_buckling`; its ``mass_moments`` needed: the
    densities of its phases) and their shapes, prestressed by uniform membrane
    ``resultants`` or by changes of ``temperature`` and of ``content`` of the panel held in
    its plane, or not: compressed, its frequencies fall, to vanish at its buckling. A free
    panel has its rigid motions among them (zero frequencies). In the units of the plate,
    ``ω² = stress / (density × length²)``."""
    forces, holds = _loading(stiffness, resultants, temperature, content, held)
    panel = _Panel(stiffness, size, edges, order=order, shear=shear, held=holds)
    m = panel.mass()
    z = panel.free(m)
    k = panel.stiffness()
    if forces is not None:
        k = k + panel.geometric(forces)
    k, m = z.T @ k @ z, z.T @ m @ z
    count = min(int(modes), k.shape[0])
    values, vectors = eigh(0.5 * (k + k.T), 0.5 * (m + m.T), subset_by_index=(0, count - 1))
    omega = np.sqrt(np.clip(values, 0.0, None))
    shapes, x, y = _shapes(panel, z @ vectors, grid)
    return PanelModes(omega, shapes, x, y)


@without_blas_threads
def panel_deflection(stiffness: dict, size, edges: str = "SSSS", pressure: float = 1.0, *,
                     order: int = 10, shear: bool = True,
                     grid: int = 41) -> PanelDeflection:  # fmt: skip
    """The deflection of a rectangular panel of the homogenized plate (as for
    :func:`panel_buckling`) under a uniform ``pressure`` (a force per unit area along
    ``z``), the edges free to move in its plane: the field on a grid, its largest magnitude
    and its value at the centre (Timoshenko and Woinowsky-Krieger's ``α q a⁴ / D``: 0.00406
    simply supported, 0.00126 clamped, for a square of Kirchhoff and Love, ν = 0.3)."""
    panel = _Panel(stiffness, size, edges, order=order, shear=shear)
    if not panel.supported():
        raise ValueError("panel_deflection: supports that hold the panel (a clamped edge, or "
                         "two simply supported)")  # fmt: skip
    z = panel.free()
    k = z.T @ panel.stiffness() @ z
    coefficients = z @ np.linalg.solve(0.5 * (k + k.T), z.T @ panel.load(pressure))
    values, x, y = panel.grid(grid)
    field = (values.T @ coefficients).reshape(len(y), len(x))
    middle = np.zeros(1) + 0.5
    (px, qx), (py, qy) = panel._powers("w")
    centre_values = np.einsum("ip,jq->jiqp", _basis(panel.n, (px, qx), middle)[0],
                              _basis(panel.n, (py, qy), middle)[0]).reshape(-1)  # fmt: skip
    centre = float(panel._block("w", centre_values[:, None])[:, 0] @ coefficients)
    return PanelDeflection(field, x, y, float(np.abs(field).max()), centre)
