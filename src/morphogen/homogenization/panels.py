"""Rectangular panels of homogenized plates: their buckling, their vibrations, their
deflection under a pressure and their collapse by yield lines.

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
of its free edges and the moments of its simply supported ones natural), as many along each
edge as the half-waves of its modes need (:func:`panel_orders`: more along the length of a
long panel). The energy of the plate — its generalized strains ``e = (u1,1, u2,2, u1,2 +
u2,1)``, ``κ = (θ1,1, θ2,2, θ1,2 + θ2,1)`` and ``γ = ∇w + θ``, those of
:func:`~morphogen.homogenization.plates.plate_waves` — gives its stiffness ``K``; uniform
membrane forces ``N`` its geometric stiffness ``∫ ∇w · N ∇w``; its mass, the first moment
and the rotary inertia of its mass its matrix of mass.

* :func:`panel_buckling`: the load factors of ``(K + λ K_G) φ = 0`` under the membrane forces,
  or a change of temperature or of content of the panel held in its plane by its edges.
* :func:`panel_frequencies`: its natural angular frequencies, prestressed or not.
* :func:`panel_deflection`: its deflection under a uniform pressure.
* :func:`panel_collapse`: its collapse under a uniform pressure by yield lines, the plastic
  moments of its plate those of the lines along every direction (Johansen's mechanisms,
  with circular fans of lines at its corners).

The prestress is uniform: the forces given, applied along the edges that move freely in
the plane, or those of the plate held in its plane under a change of temperature or of
content (``held="plane"``: its supported edges hold it in its plane); the bending that the
thermal moments of an unsymmetric plate would cause before it buckles is left out.

References: S. P. Timoshenko, J. M. Gere, Theory of Elastic Stability (1961); S. P.
Timoshenko, S. Woinowsky-Krieger, Theory of Plates and Shells (1959); A. W. Leissa,
Vibration of Plates, NASA SP-160 (1969); J. N. Reddy, Mechanics of Laminated Composite
Plates and Shells (2004); K. W. Johansen, Yield-line Theory (1962); L. L. Jones, R. H.
Wood, Yield-line Analysis of Slabs (1967); E. N. Fox, Phil. Trans. R. Soc. Lond. A 277
(1974) 121.
"""

from __future__ import annotations

import itertools
import math
import os
import warnings
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import cho_factor, cho_solve, eigh, null_space
from scipy.optimize import minimize

from morphogen.settings import without_blas_threads

__all__ = [
    "EDGES",
    "PanelCollapse",
    "PanelDeflection",
    "PanelModes",
    "panel_buckling",
    "panel_collapse",
    "panel_deflection",
    "panel_entries",
    "panel_entry_names",
    "panel_frequencies",
    "panel_orders",
    "panel_result",
    "supports",
]

#: The conditions of the edges of a panel: simply supported, clamped, free
EDGES = {"S": "simply supported", "C": "clamped", "F": "free"}
#: The folder of the package (its frames left out of the place of a warning)
_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class PanelModes:
    """The modes of a rectangular panel: their ``values`` (load factors or angular
    frequencies, increasing) and the deflection of each on a grid of its surface
    (``shapes``: modes x len(y) x len(x), its largest magnitude one), at ``x`` and ``y``;
    ``orders``: the Legendre polynomials along x and along y of its fields."""

    values: np.ndarray
    shapes: np.ndarray
    x: np.ndarray
    y: np.ndarray
    orders: tuple | None = None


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
                 modes: int = 3, order=None) -> dict:  # fmt: skip
    """A rectangular panel of the homogenized plate (the property ``plate_panel`` of the
    runs): the ``modes`` lowest load factors of its buckling under the membrane ``forces``
    (by default a unit compression N11, none under a change of ``temperature`` or of
    ``content`` of the panel ``held`` in its plane), with the mass of the plate its
    ``modes`` lowest angular frequencies (``omega``), and its largest deflection under a
    unit pressure (``deflection``); ``order``: the polynomials along its edges
    (:func:`panel_orders`)."""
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


def _size(size) -> tuple[float, float]:
    """The edges a and b of a panel."""
    lengths = np.asarray(size, dtype=float).reshape(-1)
    if lengths.size != 2 or not np.all(lengths > 0.0) or not np.all(np.isfinite(lengths)):
        raise ValueError("size: the edges a and b of the panel, positive")
    return float(lengths[0]), float(lengths[1])


#: The default numbers of Legendre polynomials along an edge of a panel (:func:`panel_orders`):
#: so many per half-wave of its modes along the edge, so many more (the deflection alone; with
#: the rotations of the transverse shear or the displacements of the plane of a coupled plate
#: too), at least the first, at most the last
_PER_HALF_WAVE, _ADDED, _ADDED_FIELDS, _LEAST, _MOST = 2.0, 2.0, 4.0, 10, 60


def _across(first: str, second: str) -> float:
    """The half-waves along an edge of a long panel's critical mode, over those between
    simply supported edges across it (``first`` and ``second``): its half-wavelength shorter
    between clamped edges (Timoshenko and Gere's 0.66 b of a long clamped isotropic plate;
    1.51 to 1.53 times as many, and 1.25 to 1.27 with one clamped and the other simply
    supported, for ``(D12 + 2 D66) / sqrt(D11 D22)`` from 0.4 to 2.3)."""
    pair = {first, second}
    if pair == {"C"}:
        return 1.53
    if pair == {"C", "S"}:
        return 1.28
    return 1.0


def _bending(tensor) -> np.ndarray:
    """The bending stiffnesses ``D - Bᵀ A⁻¹ B`` of the plates of stiffness ``tensor``
    (``[[A, B], [Bᵀ, D]]``, one or several) free in their plane (``(k, 3, 3)``)."""
    t = np.asarray(tensor, dtype=float).reshape(-1, 6, 6)
    d = t[:, 3:, 3:]
    try:
        d = d - np.transpose(t[:, :3, 3:], (0, 2, 1)) @ np.linalg.solve(t[:, :3, :3],
                                                                        t[:, :3, 3:])  # fmt: skip
    except np.linalg.LinAlgError:  # (a membrane that holds nothing: the bending alone)
        pass
    return d


def _half_waves(tensor, a: float, b: float, edges: str) -> tuple[float, float]:
    """The half-waves along x and along y of the modes of a panel ``a × b`` (``edges``) of
    the plate of stiffness ``tensor`` (``[[A, B], [Bᵀ, D]]``; several: those of most
    half-waves): ``f (a/b)(D22/D11)^(1/4)`` along x and ``f (b/a)(D11/D22)^(1/4)`` along y,
    ``D`` that of the plate free in its plane (``D - Bᵀ A⁻¹ B``), ``f`` of the edges
    across (:func:`_across`)."""
    d = _bending(tensor)
    d11, d22 = d[:, 0, 0], d[:, 1, 1]
    good = np.isfinite(d11) & np.isfinite(d22) & (d11 > 0.0) & (d22 > 0.0)
    ratio = (np.where(good, d22, 1.0) / np.where(good, d11, 1.0)) ** 0.25
    along_x = _across(edges[1], edges[3]) * a / b * float(ratio.max())
    along_y = _across(edges[0], edges[2]) * b / a / float(ratio.min())
    return along_x, along_y


#: The ratios of the wavenumber of a plane wave along an edge to the one across it over
#: which its least load factor is sought (:func:`_load_waves`)
_RATIOS = np.geomspace(1e-2, 1e2, 2001)


def _load_waves(tensor, forces, a: float, b: float, edges: str) -> tuple[float, float]:
    """The half-waves along x and along y of the modes that the membrane ``forces`` (``N11,
    N22, N12``, compressions negative; a row for each plate of ``tensor``, or one for all)
    buckle on a panel ``a × b`` (``edges``): the plane waves of the plate free in its plane
    (``D - Bᵀ A⁻¹ B``, with its ``D16`` and ``D26``, inclined either way) of one half-wave
    across the panel (the wavenumber ``f π/b`` across x, ``f`` of the edges across:
    :func:`_across`), their wavenumber along it that of their least load factor
    ``(D11 α⁴ + 4 D16 α³β + 2 (D12 + 2 D66) α²β² + 4 D26 αβ³ + D22 β⁴) / -(N11 α² + 2 N12
    αβ + N22 β²)``, exactly Whitney's half-waves without ``N12``, ``D16`` and ``D26``
    between simply supported edges; of several plates, the most half-waves of those whose
    least factor is within twice the least of all; none (0) along an edge where nothing
    compresses them."""
    d = _bending(tensor)
    count = d.shape[0]
    n = np.broadcast_to(np.asarray(forces, dtype=float).reshape(-1, 3), (count, 3))

    def column(values):
        return np.asarray(values)[:, None, None]

    d11, d22, d16, d26 = (column(d[:, i, j]) for i, j in ((0, 0), (1, 1), (0, 2), (1, 2)))
    d3 = column(d[:, 0, 1] + 2.0 * d[:, 2, 2])
    n11, n22, n12 = (column(n[:, i]) for i in range(3))
    out = []
    for along, length, width, cross in ((0, a, b, _across(edges[1], edges[3])),
                                        (1, b, a, _across(edges[0], edges[2]))):  # fmt: skip
        q = cross * np.pi / width
        r = (_RATIOS * q)[None, :, None]  # (along the edge)
        s = np.array([q, -q])[None, None, :]  # (across it, either inclination)
        kx, ky = (r, s) if along == 0 else (s, r)
        energy = (d11 * kx**4 + 4.0 * d16 * kx**3 * ky + 2.0 * d3 * kx**2 * ky**2
                  + 4.0 * d26 * kx * ky**3 + d22 * ky**4)  # fmt: skip
        work = -(n11 * kx**2 + 2.0 * n12 * kx * ky + n22 * ky**2)
        good = (work > 0.0) & (energy > 0.0)
        factor = np.where(good, energy / np.where(good, work, 1.0), np.inf).reshape(count, -1)
        best = factor.argmin(axis=1)
        least = factor[np.arange(count), best]
        buckles = np.isfinite(least)
        if not buckles.any():
            out.append(0.0)
            continue
        waves = _RATIOS[best // 2] * q * length / np.pi
        near = buckles & (least <= 2.0 * least[buckles].min())
        out.append(float(waves[near].max()))
    return out[0], out[1]


def _shift(first: str, second: str) -> float:
    """The quarter-waves that clamped edges ``first`` and ``second`` add to the half-waves
    of a mode between them, a beam's (``(n + c) π`` its wavenumber times the span, ``c`` 0
    between simply supported or free edges, 0.25 with one clamped, 0.5 with both)."""
    return 0.25 * (first == "C") + 0.25 * (second == "C")


def _mode_waves(tensor, a: float, b: float, edges: str, forces, modes: int,
                vibrations: bool) -> tuple[float, float]:  # fmt: skip
    """The most half-waves along x and along y of the ``modes`` lowest modes ``sin(mπx/a)
    sin(nπy/b)`` of a panel (their wavenumbers ``(m + c) π/a`` and ``(n + c) π/b`` with
    the shifts of clamped edges, :func:`_shift`) of the plate free in its plane (the mean
    of several), without ``D16``, ``D26`` and ``N12``: those of their buckling under the
    membrane ``forces``, or of their vibrations (``vibrations``) prestressed by them or not,
    up to 30 half-waves each way; none (0, 0) where nothing buckles them."""
    d = _bending(tensor).mean(axis=0)
    d11, d22, d3 = d[0, 0], d[1, 1], d[0, 1] + 2.0 * d[2, 2]
    n11, n22 = 0.0, 0.0
    if forces is not None:
        n11, n22 = (float(v) for v in np.asarray(forces, dtype=float).reshape(-1, 3).mean(0)[:2])
    m, n = np.meshgrid(np.arange(1, 31), np.arange(1, 31), indexing="ij")
    alpha = (m + _shift(edges[0], edges[2])) * np.pi / a
    beta = (n + _shift(edges[1], edges[3])) * np.pi / b
    energy = d11 * alpha**4 + 2.0 * d3 * alpha**2 * beta**2 + d22 * beta**4
    if vibrations:
        value = energy + n11 * alpha**2 + n22 * beta**2  # (the squared frequency, times ρ)
        value = np.where(value > 0.0, value, np.inf)
    else:
        work = -(n11 * alpha**2 + n22 * beta**2)
        value = np.where(work > 0.0, energy / np.where(work > 0.0, work, 1.0), np.inf)
    order = np.argsort(value, axis=None)[: int(modes)]
    order = order[np.isfinite(value.ravel()[order])]
    if order.size == 0:
        return 0.0, 0.0
    return float(m.ravel()[order].max()), float(n.ravel()[order].max())


def _orders(tensor, a: float, b: float, edges: str, order, fields: bool, forces=None,
            modes: int = 1, vibrations: bool = False) -> tuple[int, int]:  # fmt: skip
    """The polynomials along x and y of a panel (see :func:`panel_orders`; ``fields``: the
    rotations of the transverse shear or the displacements of the plane among its fields;
    ``forces``: the membrane forces of its load, or None; ``modes``: the modes asked, of
    its buckling or of its ``vibrations``)."""
    if order is None:
        added = _ADDED_FIELDS if fields else _ADDED
        along = _half_waves(tensor, a, b, edges)
        if forces is not None:
            loaded = _load_waves(tensor, forces, a, b, edges)
            along = (max(along[0], loaded[0]), max(along[1], loaded[1]))
        if int(modes) > 1:
            asked = _mode_waves(tensor, a, b, edges, forces, modes, vibrations)
            along = (max(along[0], asked[0]), max(along[1], asked[1]))
        counts = []
        for axis, waves in zip("xy", along, strict=True):
            count = max(_LEAST, math.ceil(_PER_HALF_WAVE * waves + added - 1e-9))
            if count > _MOST:
                warnings.warn(f"the panel: {waves:.3g} half-waves along {axis} would take {count} "
                              f"polynomials, {_MOST} taken (give the order)", RuntimeWarning,
                              skip_file_prefixes=(_PACKAGE,))  # fmt: skip
                count = _MOST
            counts.append(count)
        return counts[0], counts[1]
    pair = np.asarray(order).reshape(-1)
    if pair.size == 1:
        pair = np.repeat(pair, 2)
    if pair.size != 2 or not all(float(v) == int(v) >= 2 for v in pair):
        raise ValueError("order: two polynomials at least along each edge (a number, or a "
                         "pair: along x and along y)")  # fmt: skip
    return int(pair[0]), int(pair[1])


#: The relative change of the eigenvalues asked of a panel (its load factors, or its
#: squared frequencies) under which its default orders are converged where more than one is
#: asked or its load has a tension: the polynomials along either edge grown (:func:`_grown`)
#: change none of them more (both edges together, 10⁻⁴ at most)
_CONVERGED = 5e-5
#: The tension, over the largest membrane force, from which a load has one (its orders then
#: checked: :func:`_converged`)
_TENSION = 1e-3


#: The softening by the transverse shear (:func:`_soft`) from which the default orders of a
#: panel are checked: its rule, of the half-waves of the bending alone, misses the short
#: waves of a core soft in shear
_SOFT = 0.02


def _soft(tensor, shear, a: float, b: float, edges: str) -> bool:
    """Whether the transverse shear softens the plate (``tensor``; ``shear``: its shear
    stiffness ``F``, or None) at the scale of its panel: the bending stiffness of the plane
    wave of the half-waves of the rule (:func:`_half_waves`, one half-wave across), ``D11
    α⁴ + 2 (D12 + 2 D66) α²β² + D22 β⁴``, over its shear stiffness ``k · F k`` (the ratio
    of a Kirchhoff and Love's factor to that of Reissner and Mindlin, less one) above
    :data:`_SOFT` at a point of the plate (a sandwich over foam: 1 to 6)."""
    if shear is None:
        return False
    d = _bending(tensor)
    f = np.asarray(shear, dtype=float).reshape(-1, 2, 2)
    along_x, along_y = _half_waves(tensor, a, b, edges)
    if along_x >= along_y:  # (the waves along x, one half-wave across)
        alpha, beta = max(along_x, 1.0) * np.pi / a, _across(edges[1], edges[3]) * np.pi / b
    else:
        alpha, beta = _across(edges[0], edges[2]) * np.pi / a, max(along_y, 1.0) * np.pi / b
    k = np.array([alpha, beta])
    bending = (d[:, 0, 0] * alpha**4 + 2.0 * (d[:, 0, 1] + 2.0 * d[:, 2, 2]) * alpha**2 * beta**2
               + d[:, 1, 1] * beta**4)  # fmt: skip
    sheared = np.einsum("i,kij,j->k", k, f, k)
    good = np.isfinite(bending) & (sheared > 0.0)
    return bool(np.any(bending[good] > _SOFT * sheared[good]))


def _tensile(forces) -> bool:
    """Whether the membrane forces ``(N11, N22, N12)`` (one row or several) have a tension:
    a larger principal force above :data:`_TENSION` times the largest of them (a load under
    which the default orders of a panel are checked)."""
    if forces is None:
        return False
    n = np.asarray(forces, dtype=float).reshape(-1, 3)
    top = np.abs(n).max(axis=1)
    largest = 0.5 * (n[:, 0] + n[:, 1]) + np.hypot(0.5 * (n[:, 0] - n[:, 1]), n[:, 2])
    return bool(np.any((top > 0.0) & (largest > _TENSION * top)))


def _grown(count: int) -> int:
    """The polynomials along an edge that the convergence of a panel tries after ``count``:
    a quarter more, four at least, 60 at most."""
    return min(_MOST, count + max(4, math.ceil(0.25 * count)))


def _change(new, old) -> float:
    """The largest relative change from the eigenvalues ``old`` to ``new`` (in order, those
    of both above zero and finite: the zero frequencies of rigid motions left out)."""
    new = np.atleast_1d(np.asarray(new, dtype=float))
    old = np.atleast_1d(np.asarray(old, dtype=float))
    count = min(new.size, old.size)
    new, old = new[:count], old[:count]
    finite = np.isfinite(new) & np.isfinite(old)
    if not finite.any():
        return 0.0
    good = finite & (old > 1e-9 * np.abs(old[finite]).max())
    if not good.any():
        return 0.0
    return float(np.max(np.abs(1.0 - new[good] / old[good])))


def _converged(eigenvalues, orders: tuple[int, int], values) -> tuple[int, int]:
    """The orders from which the polynomials grown along either edge (:func:`_grown`) change
    none of the eigenvalues ``eigenvalues(orders)`` of a panel (``values`` at ``orders``)
    by more than :data:`_CONVERGED`, relatively (:func:`_change`): each edge grown in turn,
    and those that change them more grown, until none does or they hold 60 polynomials (a
    warning where they still change them more)."""
    changed = {0: 0.0, 1: 0.0}
    while True:
        trials, changes = {}, {}
        for axis in (0, 1):
            grown = (_grown(orders[0]), orders[1]) if axis == 0 else (orders[0], _grown(orders[1]))
            if grown == orders:
                continue
            trials[axis] = (grown, eigenvalues(grown))
            changes[axis] = _change(trials[axis][1], values)
        need = [axis for axis, change in changes.items() if change > _CONVERGED]
        if not need:
            for axis in (0, 1):
                if axis not in trials and changed[axis] > _CONVERGED:
                    warnings.warn(f"the panel: {_MOST} polynomials along {'xy'[axis]} change "
                                  f"its eigenvalues by {changed[axis]:.1e} still (give the "
                                  "order)", RuntimeWarning,
                                  skip_file_prefixes=(_PACKAGE,))  # fmt: skip
            return orders
        for axis in need:
            changed[axis] = changes[axis]
        if len(need) == 1:
            orders, values = trials[need[0]]
        else:
            orders = (trials[0][0][0], trials[1][0][1])
            values = eigenvalues(orders)


def _couples(stiffness: dict) -> bool:
    """Whether the bending of a plate moves its plane: its coupling ``B``, or the first
    moment of its mass (that of its vibrations)."""
    abd = np.asarray(stiffness["tensor"], dtype=float)
    coupled = bool(np.abs(abd[:3, 3:]).max() > 1e-10 * np.abs(abd).max())
    moments = stiffness.get("mass_moments")
    if moments is not None:
        m, first, inertia = (float(v) for v in np.asarray(moments, dtype=float))
        coupled |= abs(first) > 1e-10 * np.sqrt(abs(m * inertia))
    return coupled


def panel_orders(stiffness: dict, size, edges: str = "SSSS", order=None, *,
                 shear: bool = True, resultants=None, temperature: float | None = None,
                 content: float | None = None, held=None, modes: int = 1,
                 vibrations: bool = False) -> tuple[int, int]:  # fmt: skip
    """The numbers of Legendre polynomials along x and along y of each field of a panel ``a
    × b`` (``size``) of the homogenized plate (``stiffness``, with its transverse shear for
    ``shear``) whose edges are ``edges``: those of ``order`` (a number for both, or a pair)
    or, by default (None), as many as the half-waves of its modes need. A mode of one
    half-wave across the panel has about ``m = f (a/b)(D22/D11)^(1/4)`` half-waves along x
    (those of its buckling under a compression along x, exactly so between simply supported
    edges ``y = 0`` and ``b``, ``f = 1``; ``f = 1.28`` with one of them clamped and the other
    simply supported, ``1.53`` with both clamped), ``D`` the bending stiffness of the plate
    free in its plane (``D - Bᵀ A⁻¹ B``). Under a load (the membrane forces ``resultants``,
    or a change of ``temperature`` or of ``content`` of the panel ``held`` in its plane, as
    for :func:`panel_buckling`), ``m`` is the larger of that and of the half-waves of the
    modes that the load buckles (:func:`_load_waves`: more under a compression with a
    tension across it, whose half-waves are shorter). Along x, ``2 m + 2`` polynomials,
    rounded up, for the deflection alone (Kirchhoff and Love's plate, not coupled) and ``2
    m + 4`` with the rotations of the transverse shear or the displacements of the plane of
    a coupled plate (their polynomials of a lower degree at the edges), at least 10 and at
    most 60 (a warning beyond); along y alike (``b/a``, ``D11/D22``, the edges ``x = 0``
    and ``a``). The critical load factor so comes within about 10⁻⁴ of that of the
    converged order (theory notes §132). A square panel keeps 10 along both edges up to
    four half-waves of the deflection alone (``D22/D11`` from 1/256 to 256 between simply
    supported edges), three of the other fields (1/81 to 81). With ``modes`` asked (of its
    buckling, or of its ``vibrations``), ``m`` and ``n`` are also the most half-waves of the
    ``modes`` lowest modes ``sin(mπx/a) sin(nπy/b)`` (:func:`_mode_waves`). These are the
    orders the defaults of :func:`panel_buckling` and :func:`panel_frequencies` start from:
    where more than one mode is asked or the load has a tension, they take more polynomials
    until more change none of the eigenvalues asked by more than 5 x 10⁻⁵ (their
    ``orders``)."""
    a, b = _size(size)
    fields = (bool(shear) and stiffness.get("shear_stiffness") is not None) or _couples(stiffness)
    forces, _ = _loading(stiffness, resultants, temperature, content, held)
    return _orders(stiffness["tensor"], a, b, _edges(edges), order, fields, forces, modes,
                   vibrations)  # fmt: skip


def _basis(count: int, powers: tuple[int, int], xi: np.ndarray) -> tuple[np.ndarray, ...]:
    """The values and the first and second derivatives along ``ξ`` (on [0, 1]) of the
    ``count`` functions ``ξ^p (1 - ξ)^q P_k(2ξ - 1)`` (``(p, q) = powers``)."""
    p, q = powers
    t = 2.0 * np.asarray(xi, dtype=float) - 1.0
    # the Legendre polynomials and their derivatives by their recurrences: (k + 1) P_k+1 =
    # (2k + 1) t P_k - k P_k-1, P'_k+1 = P'_k-1 + (2k + 1) P_k, P''_k+1 = P''_k-1 + (2k + 1) P'_k
    values, first, second = (np.zeros((int(count), t.size)) for _ in range(3))
    values[0] = 1.0
    if count > 1:
        values[1], first[1] = t, 1.0
    for k in range(1, int(count) - 1):
        values[k + 1] = ((2 * k + 1) * t * values[k] - k * values[k - 1]) / (k + 1)
        first[k + 1] = first[k - 1] + (2 * k + 1) * values[k]
        second[k + 1] = second[k - 1] + (2 * k + 1) * first[k]
    first, second = 2.0 * first, 4.0 * second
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
    """The Ritz space of a rectangular panel of a homogenized plate: its fields, the
    factors along x and along y of their functions at the points of the quadrature, and the
    matrices of its energies (sums of Kronecker products of integrals along x and along y:
    the plate is the same over the panel)."""

    def __init__(self, stiffness: dict, size, edges, *, order, shear: bool,
                 held: bool = False, forces=None, modes: int = 1,
                 vibrations: bool = False) -> None:  # fmt: skip
        a, b = _size(size)
        self.edges = _edges(edges)
        self.a, self.b = a, b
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
        # (the first moment of its mass couples its waves too)
        self.inplane = _couples(stiffness)
        self.nx, self.ny = _orders(abd, a, b, self.edges, order, self.shear or self.inplane,
                                   forces, modes, vibrations)  # fmt: skip
        self.held = bool(held)
        if self.held and "F" in self.edges:
            raise ValueError("held: a panel held in its plane by all its edges (S or C)")
        # the quadrature: Gauss and Legendre along each edge, exact for the products of
        # the functions along it
        gauss_x, weight_x = legendre.leggauss(self.nx + 6)
        gauss_y, weight_y = legendre.leggauss(self.ny + 6)
        self.points = (0.5 * (gauss_x + 1.0), 0.5 * (gauss_y + 1.0))
        self.lines = (0.5 * weight_x * a, 0.5 * weight_y * b)  # (the weights along x, y)
        self.fields = self._fields()
        self.sizes = {name: self.nx * self.ny for name in self.fields}
        self._products: dict = {}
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
        nx, ny = self.nx, self.ny
        xi, eta = self.points
        out = {}
        for name in names:
            (px, qx), (py, qy) = self._powers(name)
            fx, dfx, d2fx = _basis(nx, (px, qx), xi)
            fy, dfy, d2fy = _basis(ny, (py, qy), eta)
            a, b = self.a, self.b
            # (the function i + nx j of the field: the ith along x times the jth along y)
            out[name] = {"value": (fx, fy), "x": (dfx / a, fy), "y": (fx, dfy / b),
                         "xx": (d2fx / a**2, fy), "yy": (fx, d2fy / b**2),
                         "xy": (dfx / a, dfy / b)}  # fmt: skip
        return out

    def _product(self, first: tuple[str, str], second: tuple[str, str]) -> np.ndarray:
        """``∫ f g`` of the functions ``f`` of a field and kind (``("w", "xx")``: its second
        derivatives along x) and ``g`` of another: the Kronecker product of the integrals
        along y and along x (kept)."""
        key = (first, second)
        if key not in self._products:
            (fx, fy), (gx, gy) = self.fields[first[0]][first[1]], self.fields[second[0]][second[1]]
            wx, wy = self.lines
            self._products[key] = np.kron((fy * wy) @ gy.T, (fx * wx) @ gx.T)
        return self._products[key]

    def _block(self, name: str, rows: np.ndarray) -> np.ndarray:
        """``rows`` of a field placed among all the unknowns."""
        out = np.zeros((self.dofs, rows.shape[1]))
        start = self.offsets[name]
        out[start : start + self.sizes[name]] = rows
        return out

    def _slice(self, name: str) -> slice:
        start = self.offsets[name]
        return slice(start, start + self.sizes[name])

    def _strains(self) -> list[list]:
        """The generalized strains of the functions: for each, the fields it takes, the
        kind of their functions and its factor (``(field, kind, factor)``)."""
        strains: list[list] = [[] for _ in range(8 if self.shear else 6)]
        if self.inplane:
            strains[0] = [("u1", "x", 1.0)]
            strains[1] = [("u2", "y", 1.0)]
            strains[2] = [("u1", "y", 1.0), ("u2", "x", 1.0)]
        if self.shear:
            strains[3] = [("t1", "x", 1.0)]
            strains[4] = [("t2", "y", 1.0)]
            strains[5] = [("t1", "y", 1.0), ("t2", "x", 1.0)]
            strains[6] = [("w", "x", 1.0), ("t1", "value", 1.0)]
            strains[7] = [("w", "y", 1.0), ("t2", "value", 1.0)]
        else:
            strains[3] = [("w", "xx", -1.0)]
            strains[4] = [("w", "yy", -1.0)]
            strains[5] = [("w", "xy", -2.0)]
        return strains

    def stiffness(self) -> np.ndarray:
        """``∫ e · C e`` of the generalized strains, assembled field by field."""
        strains = self._strains()
        out = np.zeros((self.dofs, self.dofs))
        for i, ei in enumerate(strains):
            for j, ej in enumerate(strains):
                if self.c[i, j] == 0.0 or not ei or not ej:
                    continue
                for name_i, kind_i, factor_i in ei:
                    for name_j, kind_j, factor_j in ej:
                        out[self._slice(name_i), self._slice(name_j)] += (
                            self.c[i, j] * factor_i * factor_j
                            * self._product((name_i, kind_i), (name_j, kind_j)))  # fmt: skip
        return 0.5 * (out + out.T)

    def geometric(self, forces) -> np.ndarray:
        """``∫ ∇w · N ∇w`` of the membrane forces ``(N11, N22, N12)``."""
        n11, n22, n12 = (float(v) for v in forces)
        p = self._product
        x, y = ("w", "x"), ("w", "y")
        out = np.zeros((self.dofs, self.dofs))
        out[self._slice("w"), self._slice("w")] = (
            n11 * p(x, x) + n22 * p(y, y) + n12 * (p(x, y) + p(y, x)))  # fmt: skip
        return 0.5 * (out + out.T)

    def mass(self) -> np.ndarray:
        if self.moments is None:
            raise ValueError("the vibrations of a panel: the mass of its plate (plate_stiffness "
                             "with the densities of its phases)")  # fmt: skip
        m, first, inertia = (float(v) for v in self.moments)
        out = np.zeros((self.dofs, self.dofs))
        p = self._product

        def add(name, other, block):  # (the block of the fields name, other)
            out[self._slice(name), self._slice(other)] += block

        add("w", "w", m * p(("w", "value"), ("w", "value")))
        if self.shear:
            add("t1", "t1", inertia * p(("t1", "value"), ("t1", "value")))
            add("t2", "t2", inertia * p(("t2", "value"), ("t2", "value")))
            rotations = ((("t1", "value"), 1.0), (("t2", "value"), 1.0))
        else:
            add("w", "w", inertia * (p(("w", "x"), ("w", "x")) + p(("w", "y"), ("w", "y"))))
            rotations = ((("w", "x"), -1.0), (("w", "y"), -1.0))  # (θ = -∇w)
        if self.inplane:
            for name, (rotation, sign) in zip(("u1", "u2"), rotations, strict=True):
                value = (name, "value")
                add(name, name, m * p(value, value))
                add(name, rotation[0], sign * first * p(value, rotation))
                add(rotation[0], name, sign * first * p(rotation, value))
        return 0.5 * (out + out.T)

    def load(self, pressure: float) -> np.ndarray:
        """The forces of a uniform pressure on the deflection."""
        (fx, fy), (wx, wy) = self.fields["w"]["value"], self.lines
        out = np.zeros(self.dofs)
        out[self._slice("w")] = np.kron(fy @ wy, fx @ wx) * float(pressure)
        return out

    def rigid(self) -> np.ndarray:
        """The rigid motions of the panel in its plane (unknowns x 3: its translations along
        x and y, its rotation about z), those of a panel free in its plane: polynomials of
        the first degree, ``1`` and ``(-y, x)``, in the functions of ``u1`` and ``u2`` (the
        Legendre polynomials P0 and P1, ``x = a (P0 + P1) / 2``)."""
        out = np.zeros((self.dofs, 3))
        nx, u1, u2 = self.nx, self.offsets["u1"], self.offsets["u2"]
        out[u1, 0] = out[u2, 1] = 1.0  # (the function i + nx j: P_i(x) P_j(y))
        out[u2, 2] = out[u2 + 1, 2] = 0.5 * self.a
        out[u1, 2] = out[u1 + nx, 2] = -0.5 * self.b
        return out

    def free(self, mass: np.ndarray | None = None) -> np.ndarray | None:
        """A basis of the unknowns without the rigid motions of a panel free in its plane
        (its translations and its rotation in its plane, which neither its stiffness nor its
        geometric stiffness nor a pressure see), or None (all the unknowns): orthogonal to
        them for the ``mass``, so that the modes of its vibrations are those of the panel, or
        simply."""
        if not self.inplane or self.held:
            return None
        rigid = self.rigid()
        return null_space((rigid.T @ mass) if mass is not None else rigid.T)

    def supported(self) -> bool:
        """Whether the supports of the panel hold it against its rigid motions."""
        return "C" in self.edges or self.edges.count("S") >= 2

    def grid(self, count: int = 41) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The deflections of the functions on a grid of the panel (its points x and y)."""
        xi = np.linspace(0.0, 1.0, int(count))
        (px, qx), (py, qy) = self._powers("w")
        fx, _, _ = _basis(self.nx, (px, qx), xi)
        fy, _, _ = _basis(self.ny, (py, qy), xi)
        values = np.einsum("ip,jq->jiqp", fx, fy).reshape(self.nx * self.ny, -1)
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


def _condensed(k: np.ndarray, g: np.ndarray, w: slice, rigid: np.ndarray | None = None):
    """The buckling ``(K + λ K_G) φ = 0`` of a panel condensed onto its deflection ``w``
    (the slice of its unknowns): ``K_ww - K_wr K_rr⁻¹ K_rw`` (the Schur complement of the
    other fields, the rotations of the shear and the displacements of the plane), and
    ``K_G ww``, exactly, as the geometric stiffness holds the deflection alone; the rigid
    motions ``rigid`` (columns over all the unknowns, those of the plane of a panel free
    there) left out of the other fields; and the map ``expand`` of the deflections of modes
    to all their unknowns (``φ_r = -K_rr⁻¹ K_rw φ_w``)."""
    n = k.shape[0]
    rest = np.r_[0 : w.start, w.stop : n]
    gw = g[w, w]
    if rest.size == 0:

        def expand(vectors):
            return vectors

        return 0.5 * (k + k.T), 0.5 * (gw + gw.T), expand
    krr, krw = k[np.ix_(rest, rest)], k[rest, w]
    basis = None
    if rigid is not None and rigid.shape[1]:
        basis = null_space(np.asarray(rigid)[rest].T)
        krr, krw = basis.T @ krr @ basis, basis.T @ krw
    solved = cho_solve(cho_factor(0.5 * (krr + krr.T)), krw)
    back = -solved if basis is None else -(basis @ solved)
    kc = k[w, w] - krw.T @ solved

    def expand(vectors):  # (the unknowns of the modes of deflections ``vectors``)
        out = np.zeros((n, vectors.shape[1]))
        out[w], out[rest] = vectors, back @ vectors
        return out

    return 0.5 * (kc + kc.T), 0.5 * (gw + gw.T), expand


def _reduced(z: np.ndarray | None, matrix: np.ndarray) -> np.ndarray:
    """``zᵀ M z`` on the basis ``z`` of :meth:`_Panel.free` (None: ``M``)."""
    return matrix if z is None else z.T @ matrix @ z


def _expanded(z: np.ndarray | None, vectors: np.ndarray) -> np.ndarray:
    """The unknowns of the vectors on the basis ``z`` of :meth:`_Panel.free`."""
    return vectors if z is None else z @ vectors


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
                   held=None, modes: int = 4, order=None, shear: bool = True,
                   grid: int = 41) -> PanelModes:  # fmt: skip
    """The linear buckling of a rectangular panel ``a × b`` (``size``) of the homogenized
    plate (``stiffness``: :func:`~morphogen.homogenization.plates.plate_stiffness`, with its
    transverse shear for ``shear``) whose edges are ``edges`` (see the module): the lowest
    ``modes`` load factors of the uniform membrane ``resultants`` (N11, N22, N12; negative in
    compression), or of the changes of ``temperature`` and of ``content`` of the panel held
    in its plane by its edges (``held="plane"``; its ``thermal_resultants`` and
    ``swelling_resultants``: the factors are then the critical changes over those given),
    and their shapes. ``order``: the Legendre polynomials of each field along each edge, a
    number for both or a pair (along x, along y), by default as many as the half-waves of
    the modes of a long or wide panel, of the modes of its load and of the ``modes`` asked
    need (:func:`panel_orders`), checked where more than one is asked or the load has a
    tension (more polynomials until they change no factor asked by more than 5 x 10⁻⁵; the
    ``orders`` of the result). Simply supported
    on all its edges, a plate without coupling buckles as its waves of
    :func:`~morphogen.homogenization.plate_buckling.homogenized_buckling` at ``(mπ/a,
    nπ/b)``."""
    forces, holds = _loading(stiffness, resultants, temperature, content, held)
    if forces is None:
        raise ValueError("panel_buckling: membrane forces, or a change of temperature or of "
                         "content of the panel held in its plane")  # fmt: skip

    def solve(orders, least: bool = False):
        panel = _Panel(stiffness, size, edges, order=orders, shear=shear, held=holds,
                       forces=forces, modes=modes)  # fmt: skip
        if not panel.supported():
            raise ValueError("panel_buckling: supports that hold the panel (a clamped edge, "
                             "or two simply supported)")  # fmt: skip
        rigid = panel.rigid() if panel.inplane and not panel.held else None
        k, g, expand = _condensed(panel.stiffness(), panel.geometric(forces), panel._slice("w"),
                                  rigid)  # fmt: skip
        if least:  # (the factors alone: the largest μ)
            n = k.shape[0]
            count = min(int(modes), n)
            mu = eigh(-g, k, eigvals_only=True, subset_by_index=(n - count, n - 1))[::-1]
            return np.where(mu > 0.0, 1.0 / np.where(mu > 0.0, mu, 1.0), np.nan)
        mu, vectors = eigh(-g, k)
        floor = 1e-10 * max(float(np.abs(mu).max()), 1e-300)
        keep = np.flatnonzero(mu > floor)[::-1][: int(modes)]
        if keep.size == 0:
            raise ValueError("panel_buckling: nothing compresses the panel (no mode buckles)")
        factors = np.full(int(modes), np.nan)
        factors[: keep.size] = 1.0 / mu[keep]
        return panel, expand(vectors[:, keep]), factors

    panel, vectors, factors = solve(order)
    soft = shear and _soft(stiffness["tensor"], stiffness.get("shear_stiffness"), panel.a,
                           panel.b, panel.edges)  # fmt: skip
    if order is None and (int(modes) > 1 or _tensile(forces) or soft):
        start = (panel.nx, panel.ny)
        orders = _converged(lambda o: solve(o, True), start, factors)
        if orders != start:
            panel, vectors, factors = solve(orders)
    shapes, x, y = _shapes(panel, vectors, grid)
    return PanelModes(factors, shapes, x, y, (panel.nx, panel.ny))


@without_blas_threads
def panel_frequencies(stiffness: dict, size, edges: str = "SSSS", *, modes: int = 6,
                      order=None, shear: bool = True, resultants=None,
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

    def solve(orders, least: bool = False):
        panel = _Panel(stiffness, size, edges, order=orders, shear=shear, held=holds,
                       forces=forces, modes=modes, vibrations=True)  # fmt: skip
        m = panel.mass()
        z = panel.free(m)
        k = panel.stiffness()
        if forces is not None:
            k = k + panel.geometric(forces)
        k, m = _reduced(z, k), _reduced(z, m)
        count = min(int(modes), k.shape[0])
        if least:  # (the squared frequencies alone)
            return eigh(0.5 * (k + k.T), 0.5 * (m + m.T), eigvals_only=True,
                        subset_by_index=(0, count - 1))  # fmt: skip
        values, vectors = eigh(0.5 * (k + k.T), 0.5 * (m + m.T), subset_by_index=(0, count - 1))
        return panel, _expanded(z, vectors), values

    panel, vectors, values = solve(order)
    soft = shear and _soft(stiffness["tensor"], stiffness.get("shear_stiffness"), panel.a,
                           panel.b, panel.edges)  # fmt: skip
    if (order is None and (int(modes) > 1 or _tensile(forces) or soft)
            and np.isfinite(_lowest(values))):  # fmt: skip
        start = (panel.nx, panel.ny)
        orders = _converged(lambda o: solve(o, True), start, values)
        if orders != start:
            panel, vectors, values = solve(orders)
    shapes, x, y = _shapes(panel, vectors, grid)
    return PanelModes(np.sqrt(np.clip(values, 0.0, None)), shapes, x, y, (panel.nx, panel.ny))


def _lowest(values) -> float:
    """The least of the eigenvalues above zero (squared frequencies; NaN if none)."""
    values = np.asarray(values, dtype=float)
    positive = values[values > 1e-9 * max(float(np.abs(values).max()), 1e-300)]
    return float(positive[0]) if positive.size else float("nan")


@without_blas_threads
def panel_deflection(stiffness: dict, size, edges: str = "SSSS", pressure: float = 1.0, *,
                     order=None, shear: bool = True,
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
    k = _reduced(z, panel.stiffness())
    load = panel.load(pressure)
    coefficients = _expanded(z, np.linalg.solve(0.5 * (k + k.T),
                                                load if z is None else z.T @ load))  # fmt: skip
    values, x, y = panel.grid(grid)
    field = (values.T @ coefficients).reshape(len(y), len(x))
    middle = np.zeros(1) + 0.5
    (px, qx), (py, qy) = panel._powers("w")
    centre_values = np.einsum("ip,jq->jiqp", _basis(panel.nx, (px, qx), middle)[0],
                              _basis(panel.ny, (py, qy), middle)[0]).reshape(-1)  # fmt: skip
    centre = float(panel._block("w", centre_values[:, None])[:, 0] @ coefficients)
    return PanelDeflection(field, x, y, float(np.abs(field).max()), centre)


@dataclass
class PanelCollapse:
    """The collapse of a rectangular panel by yield lines (:func:`panel_collapse`): its
    collapse ``pressure`` — the least, over the mechanisms, of the pressure whose work equals
    the dissipation of their yield lines: an upper bound of its limit load — the
    ``rotations`` of its segments about the edges x = 0, y = 0, x = a and y = b (the slopes
    of the mechanism of unit largest deflection; NaN for a free edge), its yield ``lines``
    (lines x 2 x 2: their ends; ``signs``: +1 those of the span, -1 those in hogging, along
    the clamped edges and the arcs of the fans), its ``fans`` (fans x 5: the apex x and y,
    the radius and the angles to x of the ends of the arc, seen from the apex) and its
    deflection (``field``: len(y) x len(x), at ``x`` and ``y``, its largest one)."""

    pressure: float
    rotations: np.ndarray
    lines: np.ndarray
    signs: np.ndarray
    fans: np.ndarray
    field: np.ndarray
    x: np.ndarray
    y: np.ndarray


#: The inward normals of the edges x = 0, y = 0, x = a and y = b
_INWARD = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
#: The corners of a panel: the edges that meet there (the inward normal of the second along
#: the first, a quarter turn from that of the first) and the corner in fractions of a and b
_CORNERS = ((0, 1, (0.0, 0.0)), (1, 2, (1.0, 0.0)), (2, 3, (1.0, 1.0)), (3, 0, (0.0, 1.0)))
#: Gauss and Legendre's points and weights on [0, 1]: the integrals along the fans
_POINTS, _WEIGHTS = legendre.leggauss(12)
_POINTS, _WEIGHTS = 0.5 * (_POINTS + 1.0), 0.5 * _WEIGHTS


class _Moment:
    """The plastic moment per unit length of the yield lines as a function of the angle of
    their normal to x (period π): a number, or a function (of an angle, or of an array of
    them); checked positive (or zero, with ``zero``) at 64 angles."""

    def __init__(self, value, name: str, zero: bool = False) -> None:
        self.function, self.vectorized, self.constant = None, False, float("nan")
        if callable(value):
            self.function = value
            probe = np.array([0.3, 1.9])
            try:
                many = np.asarray(value(probe), dtype=float)
                alone = np.array([float(value(t)) for t in probe])
                self.vectorized = many.shape == probe.shape and np.allclose(many, alone,
                                                                            rtol=1e-12)  # fmt: skip
            except (TypeError, ValueError):
                self.vectorized = False
        else:
            try:
                self.constant = float(value)
            except (TypeError, ValueError):
                self.constant = float("nan")
        samples = self.many(np.linspace(0.0, np.pi, 64, endpoint=False))
        least = samples.min() if np.all(np.isfinite(samples)) else -1.0
        if least < 0.0 or (least == 0.0 and not zero):
            kind = "zero or positive" if zero else "positive"
            raise ValueError(
                f"{name}: the plastic moment per unit length of the yield lines, "
                f"{kind}: a number, or a function of the angle of their normal to x"
            )

    def __call__(self, theta: float) -> float:
        return self.constant if self.function is None else float(self.function(theta))

    def many(self, thetas: np.ndarray) -> np.ndarray:
        if self.function is None:
            return np.full(np.shape(thetas), self.constant)
        if self.vectorized:
            return np.asarray(self.function(thetas), dtype=float)
        return np.array([float(self.function(t)) for t in np.ravel(thetas)]).reshape(
            np.shape(thetas)
        )


def _clip(polygon: list, gx: float, gy: float, c: float) -> list:
    """The part of a convex polygon (its vertices, counterclockwise) where ``gx x + gy y +
    c <= 0`` (Sutherland and Hodgman's clipping by a half-plane)."""
    out = []
    count = len(polygon)
    for i in range(count):
        px, py = polygon[i]
        qx, qy = polygon[(i + 1) % count]
        fp = gx * px + gy * py + c
        fq = gx * qx + gy * qy + c
        if fp <= 0.0:
            out.append((px, py))
        if (fp < 0.0 < fq) or (fq < 0.0 < fp):
            t = fp / (fp - fq)
            out.append((px + t * (qx - px), py + t * (qy - py)))
    return out


def _roof(rotations, a: float, b: float, supported) -> tuple[dict, dict]:
    """The segments of a mechanism: the plane of each supported edge ``s``, ``w = θ_s d_s``
    (``d_s`` the distance to the edge; ``(gx, gy, c)``: ``w = gx x + gy y + c``), the
    deflection the least of them, and the region of each (a convex polygon of the panel
    where its plane is the least)."""
    offsets = (0.0, 0.0, a, b)
    planes = {s: (rotations[s] * _INWARD[s][0], rotations[s] * _INWARD[s][1],
                  rotations[s] * offsets[s]) for s in supported}  # fmt: skip
    corners = [(0.0, 0.0), (a, 0.0), (a, b), (0.0, b)]
    regions = {}
    for s, (gx, gy, c) in planes.items():
        polygon = corners
        for t, (hx, hy, d) in planes.items():
            if t != s and polygon:
                polygon = _clip(polygon, gx - hx, gy - hy, c - d)
        regions[s] = polygon
    return planes, regions


def _logistic(x: float) -> float:
    return 0.5 * (1.0 + math.tanh(0.5 * x))


class _Lines:
    """The mechanisms of yield lines of a rectangular panel ``a × b``, its edges ``text``,
    the moments ``span`` of its lines in sagging and ``hinge`` in hogging (:class:`_Moment`):
    Johansen's roof — the planes of the rigid segments that rotate about its supported edges,
    the deflection the least of them — and, with ``fans``, a circular fan at each corner
    between two supported edges. Their unknowns: the logarithms of the rotations of the
    segments (that of the first supported edge fixed), and of each fan the place of its
    apex along the line of the roof from the corner and its radius (logistic)."""

    def __init__(self, a: float, b: float, text: str, span, hinge, fans: bool) -> None:
        self.a, self.b, self.span, self.hinge = a, b, span, hinge
        self.supported = [s for s in range(4) if text[s] != "F"]
        self.clamped = {s for s in self.supported if text[s] == "C"}
        self.corners = ([k for k, (e1, e2, _) in enumerate(_CORNERS)
                         if text[e1] != "F" and text[e2] != "F"] if fans else [])  # fmt: skip
        self.unit = 2.0 / min(a, b)
        self.free = len(self.supported) - 1  # (the unknowns of the roof)

    def rotations(self, x) -> list[float]:
        out = [float("nan")] * 4
        out[self.supported[0]] = self.unit
        for k, s in enumerate(self.supported[1:]):
            out[s] = self.unit * math.exp(float(x[k]))
        return out

    def roof(self, rotations, lines: list | None = None) -> tuple[float, float, float]:
        """The dissipation of the lines of the roof, the work of a unit pressure on its
        deflection and its largest deflection; its lines appended to ``lines`` (their ends,
        their sign and the planes on either side, the second None along a clamped edge)."""
        a, b = self.a, self.b
        planes, regions = _roof(rotations, a, b, self.supported)
        tol = 1e-9 * max(rotations[s] for s in self.supported) * max(a, b)
        dissipation = work = top = 0.0
        for s, polygon in regions.items():
            gx, gy, c = planes[s]
            count = len(polygon)
            twice = sx = sy = 0.0  # (twice its area, and the moments of its centroid)
            for i in range(count):
                (px, py), (qx, qy) = polygon[i], polygon[(i + 1) % count]
                cross = px * qy - qx * py
                twice += cross
                sx += (px + qx) * cross
                sy += (py + qy) * cross
                top = max(top, gx * px + gy * py + c)
            if twice > 0.0:  # its area times the deflection of its centroid
                work += 0.5 * twice * (gx * sx / (3.0 * twice) + gy * sy / (3.0 * twice) + c)
            for i in range(count):  # the lines between its plane and the next ones
                (px, py), (qx, qy) = polygon[i], polygon[(i + 1) % count]
                for t, (hx, hy, d) in planes.items():
                    if t <= s:
                        continue
                    jx, jy, jc = hx - gx, hy - gy, d - c
                    if abs(jx * px + jy * py + jc) > tol or abs(jx * qx + jy * qy + jc) > tol:
                        continue
                    length = math.hypot(qx - px, qy - py)
                    if length > 0.0:  # the jump of the slope across it, along its normal
                        angle = math.atan2(jy, jx) % math.pi
                        dissipation += self.span(angle) * math.hypot(jx, jy) * length
                        if lines is not None:
                            lines.append([(px, py), (qx, qy), 1, s, t])
        ends = (((0.0, 0.0), (0.0, b)), ((0.0, 0.0), (a, 0.0)), ((a, 0.0), (a, b)),
                ((0.0, b), (a, b)))  # fmt: skip
        for s in self.clamped:  # the hinges along the clamped edges
            length, angle = (b, 0.0) if s % 2 == 0 else (a, 0.5 * math.pi)
            dissipation += self.hinge(angle) * rotations[s] * length
            if lines is not None:
                lines.append([*ends[s], -1, s, None])
        return dissipation, work, top

    def fan(self, corner: int, rotations, x1: float, x2: float) -> dict:
        """The fan at a ``corner``: its apex ``P`` on the line of the roof from the corner,
        at the fraction ``logistic(x1)`` of its length (to the first other plane below it,
        or the boundary of the panel); its radius ``R`` between the distance from the apex
        to the farther edge and to the corner (the fraction ``logistic(x2)``). Its cone ``w
        = w_P (1 - r / R)`` replaces the roof over the sector of its arc between the edges
        (at ``A`` on the first, ``B`` on the second), the corner within the arc still; the
        lines ``PA`` and ``PB`` join it to the planes of the edges. The changes of the
        dissipation and of the work, and its geometry."""
        a, b = self.a, self.b
        e1, e2, (fx, fy) = _CORNERS[corner]
        cx, cy = fx * a, fy * b
        (n1x, n1y), (n2x, n2y) = _INWARD[e1], _INWARD[e2]
        t1, t2 = rotations[e1], rotations[e2]
        norm = math.hypot(t1, t2)
        dx, dy = (t2 * n1x + t1 * n2x) / norm, (t2 * n1y + t1 * n2y) / norm  # (the line)
        reach = []  # its length: to the boundary of the panel, or to a lower plane
        for value, low, high in ((dx, -cx, a - cx), (dy, -cy, b - cy)):
            if value > 0.0:
                reach.append(high / value)
            elif value < 0.0:
                reach.append(low / value)
        offsets = (0.0, 0.0, a, b)
        for t in self.supported:
            if t in (e1, e2):
                continue
            gx, gy = rotations[t] * _INWARD[t][0], rotations[t] * _INWARD[t][1]
            rate = (gx - t1 * n1x) * dx + (gy - t1 * n1y) * dy
            if rate < 0.0:  # (the plane of the edge t, above it at the corner, falls below)
                reach.append((gx * cx + gy * cy + rotations[t] * offsets[t]) / -rate)
        s = min(reach) * _logistic(x1)
        u, v = s * t2 / norm, s * t1 / norm  # (the distances of the apex to the edges)
        near = max(u, v)
        r = near + (s - near) * _logistic(x2)
        h1, h2 = math.sqrt(max(r * r - u * u, 0.0)), math.sqrt(max(r * r - v * v, 0.0))
        wp = t1 * u  # (= t2 v: the deflection of the roof at the apex)
        alpha = math.atan2(n1y, n1x)  # (the turn of the frame of the corner)
        lo, hi = sorted((math.atan2(-h1, -u), math.atan2(-v, -h2)))
        theta = alpha + lo + (hi - lo) * _POINTS  # (the radii of the fan, to x)
        fan = wp * (hi - lo) * float(_WEIGHTS @ (self.span.many(theta + 0.5 * math.pi)
                                                 + self.hinge.many(theta)))  # fmt: skip
        dissipation = (fan + self.span(math.atan2(-u, h1) + alpha) * t1 * h1
                       + self.span(math.atan2(-h2, v) + alpha) * t2 * h2
                       - self.span(math.atan2(t2, -t1) + alpha) * norm * s)  # fmt: skip
        if e1 in self.clamped:  # (the hinges between the corner and the arc left out)
            dissipation -= self.hinge(alpha) * t1 * (v - h1)
        if e2 in self.clamped:
            dissipation -= self.hinge(alpha + 0.5 * math.pi) * t2 * (u - h2)
        work = (wp * r * r * (hi - lo) - t1 * u * u * (v - h1) - t2 * v * v * (u - h2)) / 6.0
        return {"dissipation": dissipation, "work": work, "corner": (cx, cy),
                "apex": (cx + u * n1x + v * n2x, cy + u * n1y + v * n2y), "radius": r,
                "deflection": wp, "A": (cx + (v - h1) * n2x, cy + (v - h1) * n2y),
                "B": (cx + (u - h2) * n1x, cy + (u - h2) * n1y),
                "angles": (alpha + lo, alpha + hi), "edges": (e1, e2)}  # fmt: skip

    def pressure(self, x) -> float:
        """The pressure of the mechanism of the unknowns ``x``: its dissipation over the work
        of a unit pressure."""
        if not np.all(np.abs(x) < 50.0):
            return float("inf")
        rotations = self.rotations(x)
        dissipation, work, _ = self.roof(rotations)
        for k, corner in enumerate(self.corners):
            if len(x) > self.free:
                change = self.fan(corner, rotations, x[self.free + 2 * k],
                                  x[self.free + 2 * k + 1])  # fmt: skip
                dissipation += change["dissipation"]
                work += change["work"]
        return dissipation / work if work > 0.0 else float("inf")


def _minimize(function, starts, *, gradient: bool = False) -> tuple[float, np.ndarray]:
    """The least of ``function`` from the three best of ``starts`` (relative to the least
    of them): by the simplex of Nelder and Mead, or with ``gradient`` by BFGS (its gradient
    by finite differences: the fans, many unknowns) and then the simplex (adaptive) from the
    best; the best of them."""
    values = [function(x) for x in starts]
    reference = float(min(values))

    def scaled(x) -> float:
        return function(x) / reference

    found = []
    with np.errstate(invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # (its steps beyond the mechanisms)
        for k in np.argsort(values)[:3]:
            if gradient:
                run = minimize(scaled, starts[k], method="BFGS",
                               options={"gtol": 1e-12, "maxiter": 2000})  # fmt: skip
            else:
                run = minimize(scaled, starts[k], method="Nelder-Mead",
                               options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 20000,
                                        "maxfev": 20000})  # fmt: skip
            found.append((float(run.fun), tuple(run.x)))
        if gradient:  # (the simplex polishes the best, where a kink stops BFGS)
            run = minimize(scaled, np.array(min(found)[1]), method="Nelder-Mead",
                           options={"xatol": 1e-10, "fatol": 1e-14, "maxfev": 4000,
                                    "adaptive": True})  # fmt: skip
            found.append((float(run.fun), tuple(run.x)))
    value, best = min(found)
    return value * reference, np.array(best)


def panel_collapse(moment, size, edges: str = "SSSS", *, hogging=None, corners: str = "fans",
                   grid: int = 41) -> PanelCollapse:  # fmt: skip
    """The collapse of a rectangular panel ``a × b`` (``size``) of a plate whose yield lines
    carry the plastic ``moment`` per unit length — a number (an isotropic plate), or a
    function of the angle ``θ`` of their normal ``(cos θ, sin θ)`` to x (an orthotropic
    plate: Johansen's ``m_x cos² θ + m_y sin² θ``; a periodic plate: its
    :class:`~morphogen.homogenization.plate_collapse.YieldLineMoments`) — under a uniform
    pressure, its edges ``edges`` (see the module; its lines in hogging, along its clamped
    edges and the arcs of the fans, carry the moment ``hogging``, by default ``moment``),
    by yield lines: the rigid segments of Johansen's mechanisms rotate about its supported
    edges, the deflection the least of their planes (the roof of the pyramids, of the
    ridges along x or y and, with free edges, of the lines that reach them); with
    ``corners="fans"`` (the default) a circular fan of yield lines at each corner between
    two supported edges replaces the roof there, its apex on the line of the roof from the
    corner, the corner within its arc of hogging not moving (``"roof"``: the roof alone).
    The pressure is the least, over the rotations of the segments and the fans, of the
    dissipation of the lines over the work of a unit pressure: 24 m / a² for a simply
    supported square (fans or not: exact for Johansen's square criterion, its corners held
    down), 43.32 m / a² for a clamped square with fans, 48 m / a² without (Fox's exact
    solution 42.85 m / a²). An upper bound of the limit load; the corners free to lift, the
    mechanisms whose corners rise are left out. In the units of the moments over those of
    the lengths squared; ``grid`` points along each edge for the deflection."""
    lengths = np.asarray(size, dtype=float).reshape(-1)
    if lengths.size != 2 or not np.all(lengths > 0.0) or not np.all(np.isfinite(lengths)):
        raise ValueError("size: the edges a and b of the panel, positive")
    a, b = float(lengths[0]), float(lengths[1])
    text = _edges(edges)
    if not supports(text):
        raise ValueError("panel_collapse: supports that hold the panel (a clamped edge, or "
                         "two simply supported)")  # fmt: skip
    if corners not in ("fans", "roof"):
        raise ValueError("corners: 'fans' (circular fans of yield lines at the corners) or "
                         "'roof' (Johansen's roof alone)")  # fmt: skip
    span = _Moment(moment, "moment")
    hinge = span if hogging is None else _Moment(hogging, "hogging", zero=True)
    mechanism = _Lines(a, b, text, span, hinge, corners == "fans")
    free = mechanism.free
    best, value = np.zeros(free), mechanism.pressure(np.zeros(free))
    if free:  # a coarse grid of the rotations, then Nelder and Mead's simplex from the best
        axis = np.linspace(-3.0, 3.0, 13 if free < 3 else 9)
        starts = np.stack(np.meshgrid(*[axis] * free, indexing="ij"), -1).reshape(-1, free)
        value, best = _minimize(mechanism.pressure, starts)
    if mechanism.corners:  # the fans, from a few of their shapes, the roof with them
        count = len(mechanism.corners)
        starts = [np.concatenate([best, np.tile(shape, count)])
                  for shape in ((1.4, -0.85), (0.0, 0.0), (2.9, -2.2))]  # fmt: skip
        fanned, found = _minimize(mechanism.pressure, starts, gradient=True)
        if fanned < value * (1.0 - 1e-12):  # (fans that lower it beyond the rounding)
            value, best = fanned, found
    rotations = mechanism.rotations(best)
    lines: list = []
    dissipation, work, top = mechanism.roof(rotations, lines)
    fans = []
    if len(best) > free:
        for k, corner in enumerate(mechanism.corners):
            fan = mechanism.fan(corner, rotations, best[free + 2 * k], best[free + 2 * k + 1])
            dissipation += fan["dissipation"]
            work += fan["work"]
            fans.append(fan)
            _cut(lines, fan)
    shortest = 1e-6 * max(a, b)  # (the lines of the rounding of the optimum left out)
    lines = [line for line in lines if math.dist(line[0], line[1]) > shortest]
    planes, _ = _roof(rotations, a, b, mechanism.supported)
    x, y = np.linspace(0.0, a, int(grid)), np.linspace(0.0, b, int(grid))
    xx, yy = np.meshgrid(x, y)
    field = np.min([gx * xx + gy * yy + c for gx, gy, c in planes.values()], axis=0)
    for fan in fans:
        _cone(field, xx, yy, fan)
    return PanelCollapse(
        pressure=dissipation / work,
        rotations=np.array(rotations) / top,
        lines=np.array([line[:2] for line in lines], dtype=float).reshape(-1, 2, 2),
        signs=np.array([line[2] for line in lines], dtype=int),
        fans=np.array([[*f["apex"], f["radius"], *f["angles"]] for f in fans]).reshape(-1, 5),
        field=field / top,
        x=x,
        y=y,
    )


def _cut(lines: list, fan: dict) -> None:
    """The lines of the roof at the corner of a ``fan``: its line from the corner starting
    at the apex, the hinges of its edges at the ends of the arc; the lines that join the
    apex to them, and the arc (in hogging, as chords)."""
    corner, apex = fan["corner"], fan["apex"]
    e1, e2 = fan["edges"]
    for line in lines:
        for end in (0, 1):
            if math.dist(line[end], corner) > 1e-12 * (1.0 + math.hypot(*corner)):
                continue
            if line[2] == 1 and {line[3], line[4]} == {e1, e2}:
                line[end] = apex
            elif line[2] == -1 and line[3] == e1:
                line[end] = fan["A"]
            elif line[2] == -1 and line[3] == e2:
                line[end] = fan["B"]
    lines.append([apex, fan["A"], 1, e1, None])
    lines.append([apex, fan["B"], 1, e2, None])
    start, end = fan["angles"]
    angles = np.linspace(start, end, 13)
    arc = [(apex[0] + fan["radius"] * math.cos(t), apex[1] + fan["radius"] * math.sin(t))
           for t in angles]  # fmt: skip
    lines.extend([p, q, -1, None, None] for p, q in itertools.pairwise(arc))


def _cone(field: np.ndarray, xx: np.ndarray, yy: np.ndarray, fan: dict) -> None:
    """The deflection within the quadrilateral of the corner of a ``fan`` (its corner, the
    ends of its arc and its apex): its cone within the arc, zero beyond."""
    points = [fan["corner"], fan["A"], fan["apex"], fan["B"]]
    inside = np.ones(xx.shape, dtype=bool)
    sides = []
    for (px, py), (qx, qy) in zip(points, points[1:] + points[:1], strict=True):
        sides.append((qx - px) * (yy - py) - (qy - py) * (xx - px))
    orientation = np.sign(sum(np.sign(s).sum() for s in sides)) or 1.0
    for side in sides:
        inside &= side * orientation >= -1e-12 * (1.0 + np.abs(side).max())
    r = np.hypot(xx - fan["apex"][0], yy - fan["apex"][1])
    cone = np.clip(fan["deflection"] * (1.0 - r / fan["radius"]), 0.0, None)
    field[inside] = cone[inside]
