"""Staggered composites: the tension-shear chain of nacre and of the mineralized collagen
fibril.

Stiff tablets or platelets staggered in rows and bonded by thin layers of a compliant
matrix carry a tensile load along their length by the shear of the matrix between the
rows: the tension-shear chain. Nacre is made of polygonal aragonite tablets about 5 to 8 um
wide and 0.5 um thick held together by 20 to 30 nm of organic layers, arranged in columns
in gastropods such as the abalone (columnar nacre) and more at random in bivalves such as
mussels and oysters (sheet nacre) (Espinosa et al. 2009, section 2.2); Barthelat, Yin and
Buehler (2016) give tablets 0.2 to 1 um thick and 5 to 10 um wide, interfaces 20 to 40 nm
thick, and shells at least 95 % mineral by volume. In the mineralized collagen fibril, collagen
molecules about 300 nm long and 1.5 nm thick are staggered by the D-period of 67 nm, which
leaves gap zones of about 40 nm and overlap zones of about 27 nm along the fibril; mineral
crystals of about 28 x 1.4 nm fill the gap zones (Buehler et al. 2008, sections 3.2 and
3.6.2, Fig. 44 after Landis et al.). The mineral platelets themselves form a staggered array
in the collagen, the model of Jäger and Fratzl (Fratzl and Weinkamer 2007, section 5.3).

The model is the arrangement of Abid, Mirkhalaf and Barthelat (2018): rows of tablets of
mean length ``L`` along x (the load) and thickness ``t``, stacked along y with matrix
interfaces of thickness ``t_i`` between them (``phi = t / (t + t_i)``), a matrix end gap
``g`` between the tablets of a row, a plane lattice extruded along z. The nodes of row
``j`` lie at ``x_i = d_j + i P + Delta x_i`` (their Eq. 19; ``P = L + g`` the pitch,
``d_j`` the offset of the row); the cell of a node spans from the midpoint of the node and
the previous one to the midpoint of the node and the next, ``(x_{i+1} - x_{i-1}) / 2`` long
(their Eq. 20), and the tablet is the cell less half the gap at each end. Arrangements:

* ``running_bond``: offsets 0 and ``P / 2`` on alternate rows (``kappa = 1/2``);
* ``columnar``: offsets 0 and ``(1 - kappa) P``: the tablet ends align in columns;
* ``stepped``: each row shifted by ``kappa P`` from the previous one, the staircase of the
  Hodge-Petruska array of collagen for ``kappa = 0.2`` and ``g = 0.12 P``;
* ``sheet``: offsets uniform at random, independent from row to row.

``disorder`` is ``Delta rho / rho_bar``: the nodes move by Gaussian displacements of
standard deviation ``sqrt(2) Delta rho t`` (Abid et al., Eq. 22), so that the aspect ratios
of the tablets spread by ``Delta rho``; the two nodes that bound a tablet shorter than its
end gaps are drawn again (the truncation). In 3D (``dimension: 3``) the lines of tablets,
``tablet_width`` wide along z, lie on a rectangular lattice of the section, each with its
own offset (the running bond and the columnar arrangement on a checkerboard, the steps
along y and z). A periodic box holds whole tablets along each line and whole periods of
the arrangement across them, the lattice stretched to fit it, the tablets of the first row
from its lower face and the nodes from a random origin along x; a box that is not periodic
is a window cut from a larger arrangement.

The model differs from ``nacre``, which stacks layers of tablets whose cells tile each
layer (Voronoi polygons, or bricks each over four): here the tablets form the tension-shear
chain along one axis, in the arrangements and with the positional disorder of Abid et al.,
and each periodic realization gives its shear-lag modulus, a network of one degree of
freedom per tablet and a spring per overlap (their discrete model):
:meth:`StaggeredStructure.shear_lag`, elastic, and :meth:`StaggeredStructure.tension`,
beyond the yield of the interfaces (their law of Fig. 2b, :class:`InterfaceLaw`: the peak
stress and the ductility ratio ``r``). Closed forms: the exact volume fraction ``phi (1 -
g / P)``; the modulus of rigid tablets bonded by interfaces in shear, ``E = [phi^2 / (1 -
phi)] kappa (1 - kappa) rho^2 G`` and ``E / E0 = 4 kappa (1 - kappa)``, ``sigma_y /
sigma_0 = 2 kappa`` (Abid et al., Eqs. 8 and 9), and their forms with end gaps; the
criterion of localization and the ductility ratio of the two-row cell (Eqs. 10 and 17,
:func:`spreads`, :func:`ductility_ratio`); the modulus of platelets of finite stiffness
of Jäger and Fratzl (Fratzl and Weinkamer 2007, Eq. 5), generalized to ``kappa`` and to
end gaps: :func:`tension_shear_modulus`.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

import numpy as np

from morphogen import stopping
from morphogen._utils import check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.planar import pixel_centres
from morphogen.seeding import SeedLike, make_rng

ARRANGEMENTS = ("running_bond", "columnar", "stepped", "sheet")
MATRIX, TABLETS, FILLER = 0, 1, 2
#: The overlap ratio of each arrangement when it is not given (Abid et al. 2018 for the
#: columnar nacre; the D-stagger of collagen, a fifth of the pitch, for the steps)
DEFAULT_OVERLAP = {"running_bond": 0.5, "columnar": 0.25, "stepped": 0.2}
#: Points per query (bounds the memory of large grids)
_CHUNK = 1 << 17
#: Rounds of redraws of the nodes that bound the tablets too short, at most
_REDRAWS = 200


# ----------------------------------------------------------------------------------
# Closed forms


def overlap_lengths(kappa: float, pitch: float, gap: float = 0.0) -> tuple[float, float]:
    """The overlaps of a tablet with the row above in a regular arrangement: ``kappa P -
    g`` and ``(1 - kappa) P - g`` (``P``: the pitch, ``g``: the end gap; ``kappa P`` and
    ``(1 - kappa) P`` without gaps, Abid et al. 2018, Fig. 2a)."""
    return kappa * pitch - gap, (1.0 - kappa) * pitch - gap


def shear_lag_modulus(pitch: float, thickness: float, interface: float, *, gap: float = 0.0,
                      kappa: float = 0.5, arrangement: str = "running_bond",
                      width: float | None = None, side_interface: float | None = None,
                      shear_modulus: float = 1.0) -> float:  # fmt: skip
    """The modulus along the tablets of rigid tablets bonded by interfaces in shear (shear
    modulus ``G``), the network of :meth:`StaggeredStructure.shear_lag` for a regular
    arrangement. A tablet of the pitch ``P`` overlaps the row above by ``l1 = kappa P - g``
    and ``l2 = (1 - kappa) P - g``, and per unit width

    * ``running_bond``, ``columnar``: the two overlaps in series, ``E = G P l1 l2 / (t_i (t
      + t_i)(l1 + l2))``; without gaps, ``[phi^2 / (1 - phi)] kappa (1 - kappa) rho^2 G``
      (Abid et al. 2018, Eq. 8, ``rho = P / t``, ``phi = t / (t + t_i)``);
    * ``stepped``: the rows cannot slide on each other (the shifts of a periodic staircase
      add up to nothing), ``E = G P [kappa (1 - kappa) P - g (1 - 2 kappa (1 - kappa))] /
      (t_i (t + t_i))``, the same as above without gaps;
    * ``sheet``: the mean over row offsets uniform at random of the modulus of each pair of
      rows, ``E = G (P - 2 g)^2 / (6 t_i (t + t_i))`` (2/3 of the running bond without
      gaps), the limit of many rows.

    In 3D the lines of tablets ``width`` wide along z also shear the matrix
    ``side_interface`` thick between them (by default ``t_i``) over their faces ``t`` high:
    ``E`` times ``(w / t_i + t / t_s) / (w + t_s)`` instead of ``1 / t_i``."""
    t, ti, g, p = float(thickness), float(interface), float(gap), float(pitch)
    h = t + ti
    if arrangement == "sheet":
        m = max(p - 2.0 * g, 0.0)
        pair = m * m / 6.0
    elif arrangement == "stepped":
        pair = p * (kappa * (1.0 - kappa) * p - g * (1.0 - 2.0 * kappa * (1.0 - kappa)))
    elif arrangement in ("running_bond", "columnar"):
        l1, l2 = overlap_lengths(kappa, p, g)
        pair = p * l1 * l2 / (l1 + l2) if l1 > 0 and l2 > 0 else 0.0
    else:
        raise ValueError(f"arrangement: one of {list(ARRANGEMENTS)}")
    if width is None:
        return float(shear_modulus * pair / (ti * h))
    ts = ti if side_interface is None else float(side_interface)
    w = float(width)
    return float(shear_modulus * pair * (w / ti + t / ts) / (h * (w + ts)))


def strength_ratio(kappa: float, pitch: float = 1.0, gap: float = 0.0) -> float:
    """The first yield strength over that of the running bond, ``sigma_y / sigma_0 = 2
    kappa`` (Abid et al. 2018, Eq. 9): the short overlap yields first; with end gaps,
    ``(kappa P - g) / (P / 2 - g)``."""
    return (kappa * pitch - gap) / (0.5 * pitch - gap)


def tension_shear_modulus(platelet_young: float, matrix_young: float, matrix_shear: float, *,
                          pitch: float, thickness: float, interface: float, gap: float = 0.0,
                          kappa: float = 0.5) -> dict[str, float]:  # fmt: skip
    """The tension-shear model of Jäger and Fratzl (Fratzl and Weinkamer 2007, Eqs. 4 and
    5): platelets of modulus ``E_P`` whose stress rises linearly from their ends, bonded by
    a matrix (``E_M``, ``G_M``) uniformly sheared along each overlap, ``E_C = (1 - phi) E_M
    + phi E_P / k``. Their Eq. 5 is ``k = 1 + (4 / rho^2)((1 - phi) / phi)(E_P / G_M)``
    (``rho = L / D``, ``phi = D / (D + d)``, overlaps of half a platelet); with the overlaps
    ``kappa L`` and ``(1 - kappa) L`` the same steps give the factor ``1 / (kappa (1 -
    kappa))`` in place of 4, so that ``phi E_P / k`` tends to Abid's Eq. 8 for rigid
    platelets. With end gaps ``g`` (pitch ``P``), each platelet carries its peak force over
    the gap of the rows next to it and the shear-lag modulus is that of
    :func:`shear_lag_modulus`: ``k = 1 + 2 g / P + phi E_P / E_s``. Returns ``k``, the
    modulus ``E_C`` (``modulus``) and ``E_s`` (``shear_lag``) of the two-row arrangements
    (running bond, columnar)."""
    t, ti = float(thickness), float(interface)
    phi = t / (t + ti)
    e_s = shear_lag_modulus(pitch, t, ti, gap=gap, kappa=kappa, arrangement="columnar",
                            shear_modulus=matrix_shear)  # fmt: skip
    k = 1.0 + 2.0 * gap / pitch + (phi * platelet_young / e_s if e_s > 0 else math.inf)
    return {
        "k": k,
        "modulus": (1.0 - phi) * matrix_young + phi * platelet_young / k,
        "shear_lag": e_s,
        "phi": phi,
        "rho": (pitch - gap) / t,
    }


# ----------------------------------------------------------------------------------
# The interfaces beyond their elastic limit (Abid et al. 2018, Fig. 2b)


@dataclass(frozen=True)
class InterfaceLaw:
    """The shear law of the interfaces of Abid et al. (2018, Fig. 2b): elastic of modulus
    ``G`` up to ``tau_y``, then hardening, ``tau = tau_y + H gamma_p`` with ``gamma_p = gamma -
    tau / G`` (the apparent slope ``H / (1 + H / G)``), until the plastic strain
    ``gamma_s`` (``softening_strain``), then softening linearly to zero at the total strain
    ``gamma_u`` (``ultimate_strain``); unloading and reloading at the slope ``G`` below the
    largest strain reached. ``H gamma_s / tau_y`` alone sets the spreading of the plastic
    strains (their Eqs. 10 and 17)."""

    shear_modulus: float
    yield_stress: float
    hardening: float
    softening_strain: float
    ultimate_strain: float

    def __post_init__(self) -> None:
        check_positive(self.shear_modulus, "shear_modulus")
        check_positive(self.yield_stress, "yield_stress")
        check_positive(self.hardening, "hardening", allow_zero=True)
        check_positive(self.softening_strain, "softening_strain", allow_zero=True)
        if not self.ultimate_strain > self.softening_onset:
            raise ValueError("ultimate_strain: beyond the onset of softening")

    @property
    def peak_stress(self) -> float:
        """``tau_s = tau_y + H gamma_s``, at the onset of softening."""
        return self.yield_stress + self.hardening * self.softening_strain

    @property
    def softening_onset(self) -> float:
        """The total strain at the onset of softening, ``gamma_s + tau_s / G``."""
        return self.softening_strain + self.peak_stress / self.shear_modulus

    @property
    def hardening_ratio(self) -> float:
        """``H gamma_s / tau_y``."""
        return self.hardening * self.softening_strain / self.yield_stress

    def envelope(self, strain) -> tuple[np.ndarray, np.ndarray]:
        """The stress and the slope along the monotonic curve, at strains of either sign."""
        x = np.asarray(strain, dtype=float)
        g, sign = np.abs(x), np.sign(x)
        G, ty, H = self.shear_modulus, self.yield_stress, self.hardening
        gy, gs, gu = ty / G, self.softening_onset, self.ultimate_strain
        soft = self.peak_stress / (gu - gs)
        falling = np.maximum(self.peak_stress - soft * (g - gs), 0.0)
        tau = np.where(g <= gy, G * g, np.where(g <= gs, (ty + H * g) / (1.0 + H / G), falling))
        slope = np.where(
            g <= gy, G, np.where(g <= gs, H / (1.0 + H / G), np.where(g < gu, -soft, 0.0))
        )
        return sign * tau, slope

    def plastic_strain(self, largest) -> np.ndarray:
        """The plastic strain ``gamma - tau / G`` left by the largest strain reached."""
        g = np.abs(np.asarray(largest, dtype=float))
        tau, _ = self.envelope(g)
        return np.maximum(g - tau / self.shear_modulus, 0.0)


def spreads(kappa: float, hardening_ratio: float) -> bool:
    """The criterion of Abid et al. (2018, Eq. 10): the long overlap yields too (the
    deformation spreads, mode 2) if ``H gamma_s / tau_y > (1 - 2 kappa) / kappa``; otherwise
    it localizes in the short overlap (mode 1)."""
    return hardening_ratio > (1.0 - 2.0 * kappa) / kappa


def ductility_ratio(kappa: float, hardening_ratio: float) -> float:
    """The ratio ``r`` of the largest plastic strain of the two-row cell to that of the
    running bond, at the onset of localization (Abid et al. 2018, Eq. 17): 1/2 in mode 1,
    ``(1 / 2){1 + [kappa / (1 - kappa)][1 - ((1 - 2 kappa) / kappa) tau_y / (H gamma_s)]}``
    in mode 2 (1 at ``kappa = 1/2``)."""
    if not spreads(kappa, hardening_ratio):
        return 0.5
    spread = 1.0 - (1.0 - 2.0 * kappa) / kappa / hardening_ratio
    return 0.5 * (1.0 + kappa / (1.0 - kappa) * spread)


# ----------------------------------------------------------------------------------
# Arrangements


def line_offsets(arrangement: str, kappa: float | None, n_y: int, n_z: int,
                 rng: np.random.Generator) -> np.ndarray:  # fmt: skip
    """The offsets of the lines of tablets in pitches, an array (n_y, n_z): 0 and 1/2 on a
    checkerboard (running bond), 0 and ``1 - kappa`` (columnar), ``(j + k) kappa``
    (stepped), uniform at random (sheet; in 2D, ``n_z = 1``)."""
    j = np.arange(n_y)[:, None]
    k = np.arange(n_z)[None, :]
    if arrangement == "sheet":
        return rng.random((n_y, n_z))
    parity = ((j + k) % 2).astype(float)
    if arrangement == "running_bond":
        return 0.5 * parity
    if arrangement == "columnar":
        return (1.0 - float(kappa)) * parity
    if arrangement == "stepped":
        return np.mod((j + k) * float(kappa), 1.0)
    raise ValueError(f"arrangement: one of {list(ARRANGEMENTS)}")


def _cell_lengths(x: np.ndarray, period: float | None) -> np.ndarray:
    """The lengths ``(x_{i+1} - x_{i-1}) / 2`` of the cells of rows of nodes (rows of
    ``x``): every node of a periodic row (``x_{i+n} = x_i + period``), the inner nodes of a
    row that is not."""
    if period is None:
        return 0.5 * (x[:, 2:] - x[:, :-2])
    nxt = np.concatenate([x[:, 1:], x[:, :1] + period], axis=1)
    prev = np.concatenate([x[:, -1:] - period, x[:, :-1]], axis=1)
    return 0.5 * (nxt - prev)


def perturb_nodes(nodes: np.ndarray, sigma: float, gap: float, period: float | None,
                  rng: np.random.Generator) -> tuple[np.ndarray, int]:  # fmt: skip
    """Nodes moved by Gaussian displacements of standard deviation ``sigma``, truncated:
    the two nodes that bound a tablet no longer than its end gap (its cell no longer than
    twice the gap; longer than zero without gaps) are drawn again until there is none.
    Returns the nodes and the number of draws made again."""
    if sigma <= 0:
        return nodes.copy(), 0
    dx = rng.normal(0.0, sigma, nodes.shape)
    redrawn = 0
    n = nodes.shape[1]
    for _ in range(_REDRAWS):
        cells = _cell_lengths(nodes + dx, period)
        bad = cells - gap <= gap
        if not bad.any():
            return nodes + dx, redrawn
        rows, cols = np.nonzero(bad)
        if period is None:  # the cell of the inner node c + 1, bounded by nodes c and c + 2
            left, right = cols, cols + 2
        else:
            left, right = (cols - 1) % n, (cols + 1) % n
        mask = np.zeros(nodes.shape, dtype=bool)
        mask[rows, left] = True
        mask[rows, right] = True
        count = int(mask.sum())
        dx[mask] = rng.normal(0.0, sigma, count)
        redrawn += count
    raise ValueError(
        "disorder: too large for the end gaps (tablets shorter than their gaps keep being "
        "drawn); a smaller disorder or smaller gaps"
    )


def _count(target: float, step: int, least: int = 2) -> int:
    """The multiple of ``step`` (at least ``least``) closest in ratio to ``target``."""
    lo = step * max(1, math.floor(target / step))
    hi = step * max(1, math.ceil(target / step))
    best = min({lo, hi}, key=lambda n: (abs(math.log(max(target, 1e-300) / n)), n))
    while best < least:
        best += step
    return int(best)


def _denominator(kappa: float) -> int:
    """The least number of rows over which shifts of ``kappa`` pitch add up to whole
    pitches."""
    for n in range(1, 1001):
        if abs(n * kappa - round(n * kappa)) < 1e-6:
            return n
    raise ValueError(
        f"stepped: no number of rows (up to 1000) repeats a shift of {kappa} pitch in a "
        "periodic box; a rational overlap (0.2, 0.25, 1/3...) or a box that is not periodic"
    )


# ----------------------------------------------------------------------------------
# Realizations


def _held(first: np.ndarray, second: np.ndarray, n: int) -> np.ndarray:
    """The tablets held in the networks: the first of each connected cluster (its
    translation is free)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    graph = sp.csr_matrix((np.ones(len(first)), (first, second)), shape=(n, n))
    _, comp = connected_components(graph, directed=False)
    held = np.zeros(n, dtype=bool)
    held[np.unique(comp, return_index=True)[1]] = True
    return held


@dataclass(frozen=True)
class NetworkSolution:
    """The shear-lag network of a realization under a unit macroscopic strain along x
    (:meth:`StaggeredStructure.shear_lag`)."""

    #: The apparent modulus along x (units of the shear modulus of the interfaces)
    modulus: float
    #: The modulus of the regular running bond of the same dimensions (E0 of Abid et al.)
    reference: float
    #: The fluctuations of the displacements of the tablets (one per tablet)
    displacements: np.ndarray
    #: The shear strains of the springs (one per overlap)
    shear_strains: np.ndarray
    #: The springs: the two tablets, the overlap, the stiffness and the distance between
    #: the reference points of the tablets along x
    first: np.ndarray
    second: np.ndarray
    overlaps: np.ndarray
    stiffness: np.ndarray
    lever: np.ndarray

    @property
    def ratio(self) -> float:
        """``E / E0``."""
        return self.modulus / self.reference


@dataclass(frozen=True)
class TensionCurve:
    """The network of a realization stretched along x beyond the elastic limit of its
    interfaces (:meth:`StaggeredStructure.tension`)."""

    #: The macroscopic strains and stresses of the converged steps
    strain: np.ndarray
    stress: np.ndarray
    #: The stress at which the first interface yields
    first_yield: float
    #: The largest stress and its step
    peak_stress: float
    peak_step: int
    #: The mean plastic strain of the interfaces over gamma_s at the peak (r, Abid et al.
    #: 2018, Eq. 26), and their plastic strains there
    ductility: float
    plastic_strains: np.ndarray
    #: Whether the run ended without a failure of the iterations (False: a snap-back)
    completed: bool


@register_kind
class StaggeredStructure(Microstructure):
    """Lines of tablets along x on a lattice of the section (y; y and z in 3D): line ``l =
    j n_z + k`` has its band ``[y0 + j h + t_i / 2, y0 + j h + t_i / 2 + t]`` (and ``[z0 + k
    h_z + t_s / 2, ... + w]`` in 3D), its nodes ``nodes[l]`` along x and its tablets the
    cells between the midpoints of consecutive nodes less half the gap at each end. A
    periodic box holds whole lines and ``n`` tablets per line (``x_{i+n} = x_i + L_x``); in a
    window the first and last nodes of a line only bound the cells of the others."""

    kind = "staggered_composite"
    pointwise = True

    def __init__(self, domain, nodes, nominal, lines, base, pitch, thickness, interface, gap,
                 period, fill, dimension=2, width=None, side_interface=None, kappa=None,
                 arrangement="running_bond", **kwargs):  # fmt: skip
        super().__init__(domain, **kwargs)
        self.nodes = np.asarray(nodes, dtype=float).reshape(int(np.prod(lines)), -1)
        self.nominal = np.asarray(nominal, dtype=float).reshape(-1)
        self.lines = (int(lines[0]), int(lines[1]))
        self.base = np.asarray(base, dtype=float).reshape(2)
        self.pitch = float(pitch)
        self.thickness = float(thickness)
        self.interface = float(interface)
        self.gap = float(gap)
        self.period = None if period is None else float(period)
        self.fill = bool(fill)
        self.dimension = int(dimension)
        self.width = None if width is None else float(width)
        self.side_interface = None if side_interface is None else float(side_interface)
        self.kappa = None if kappa is None else float(kappa)
        self.arrangement = str(arrangement)

    # -- the lattice -----------------------------------------------------------------------

    @property
    def n_lines(self) -> int:
        return self.lines[0] * self.lines[1]

    @property
    def n_cells(self) -> int:
        """Tablets per line."""
        n = self.nodes.shape[1]
        return n if self.period is not None else n - 2

    @property
    def n_tablets(self) -> int:
        return self.n_lines * self.n_cells

    @property
    def row_period(self) -> float:
        """The period ``h = t + t_i`` of the rows along y."""
        return self.thickness + self.interface

    @property
    def line_period(self) -> float | None:
        """The period ``w + t_s`` of the lines along z (3D)."""
        if self.dimension == 2:
            return None
        return self.width + self.side_interface

    @property
    def n_gaps(self) -> int:
        """End gaps per line (each the label of its filler)."""
        return self.n_cells if self.period is not None else self.n_cells + 1

    @cached_property
    def _cells(self) -> tuple[np.ndarray, np.ndarray]:
        """The bounds of the cells of each line (n_lines, n_cells): from the midpoint of a
        node and the previous one to the midpoint of the node and the next."""
        x = self.nodes
        if self.period is None:
            return 0.5 * (x[:, :-2] + x[:, 1:-1]), 0.5 * (x[:, 1:-1] + x[:, 2:])
        prev = np.concatenate([x[:, -1:] - self.period, x[:, :-1]], axis=1)
        nxt = np.concatenate([x[:, 1:], x[:, :1] + self.period], axis=1)
        return 0.5 * (prev + x), 0.5 * (x + nxt)

    @property
    def tablets(self) -> tuple[np.ndarray, np.ndarray]:
        """The ends ``a``, ``b`` of the tablets of each line (n_lines, n_cells)."""
        lo, hi = self._cells
        return lo + 0.5 * self.gap, hi - 0.5 * self.gap

    @cached_property
    def _keys(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Sorted keys of the starts of the cells of all the lines (line ``l`` from ``l
        BIG``), the origins of the lines and BIG."""
        lo, hi = self._cells
        origin = lo[:, 0].copy()
        span = float(np.max(hi[:, -1] - origin)) if self.period is None else self.period
        big = 4.0 * span + 1.0
        keys = (np.arange(self.n_lines)[:, None] * big + (lo - origin[:, None])).ravel()
        return keys, origin, big

    def _cell_of(self, line: np.ndarray, x: np.ndarray):
        """The cell of the lines ``line`` (-1: none) that holds the abscissae ``x``: its index
        in the line (-1 when none) and the abscissa in the frame of its line."""
        keys, origin, big = self._keys
        n = self.n_cells
        ok = line >= 0
        ln = np.where(ok, line, 0)
        rel = x - origin[ln]
        if self.period is not None:
            rel = np.mod(rel, self.period)
            rel = np.where(rel >= self.period, 0.0, rel)
        idx = np.searchsorted(keys, ln * big + rel, side="right") - 1
        cell = idx - ln * n
        _, hi = self._cells
        inside = ok & (cell >= 0) & (cell < n) & (rel >= 0)
        cell = np.where(inside, cell, 0)
        if self.period is None:
            inside &= origin[ln] + rel < hi[ln, cell]
        return np.where(inside, cell, -1), origin[ln] + rel

    def _line_of(self, y: np.ndarray, z: np.ndarray, dj: int = 0, dk: int = 0):
        """The line ``dj``, ``dk`` lines away from that of the points (-1: none), and the
        signed distances inside its band along y and z (positive in the band; along z,
        infinite in 2D)."""
        ny, nz = self.lines
        h = self.row_period
        jj = np.floor((y - self.base[0]) / h).astype(np.int64) + dj
        lo_y = self.base[0] + jj * h + 0.5 * self.interface
        dy = np.minimum(y - lo_y, lo_y + self.thickness - y)
        if self.dimension == 2:
            kk = np.zeros_like(jj)
            dz = np.full(len(y), np.inf)
        else:
            hz = self.line_period
            kk = np.floor((z - self.base[1]) / hz).astype(np.int64) + dk
            lo = self.base[1] + kk * hz + 0.5 * self.side_interface
            dz = np.minimum(z - lo, lo + self.width - z)
        if self.period is not None:  # (periodic along every axis)
            line = np.mod(jj, ny) * nz + np.mod(kk, nz)
        else:
            ok = (jj >= 0) & (jj < ny) & (kk >= 0) & (kk < nz)
            line = np.where(ok, jj * nz + kk, -1)
        return line, dy, dz

    # -- point classification ---------------------------------------------------------------

    def _wrap(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        return self.domain.wrap(pts) if self.domain.periodic else pts

    def _classify(self, points):
        """The phase, the label and, inside the bands, the signed distance along x inside
        the tablet of each point (positive in it)."""
        pts = self._wrap(points)
        line, dy, dz = self._line_of(pts[:, 1], pts[:, 2])
        cell, xl = self._cell_of(line, pts[:, 0])
        band = (line >= 0) & (cell >= 0) & (dy > 0) & (dz > 0)
        a, b = self.tablets
        ln, cl = np.where(band, line, 0), np.where(band, cell, 0)
        dx = np.minimum(xl - a[ln, cl], b[ln, cl] - xl)
        tablet = band & (dx > 0)
        phase = np.full(len(pts), MATRIX, dtype=np.uint8)
        phase[tablet] = TABLETS
        label = np.full(len(pts), self.n_tablets, dtype=np.int64)
        label[tablet] = (ln * self.n_cells + cl)[tablet]
        if self.fill:
            filler = band & ~tablet
            phase[filler] = FILLER
            # the gap at the start of the cell, or at its end (the start of the next one)
            right = xl > 0.5 * (a[ln, cl] + b[ln, cl])
            g = cl + right
            if self.period is not None:
                g = np.mod(g, self.n_cells)
            label[filler] = (self.n_tablets + 1 + ln * self.n_gaps + g)[filler]
        return phase, label, dx, band

    def phases(self, points) -> np.ndarray:
        """The phase of each point: 0 the matrix, 1 the tablets, 2 the filled gaps."""
        return self._classify(points)[0]

    def contains(self, points) -> np.ndarray:
        """Whether points lie in the tablets (phase 1)."""
        return self.phases(points) == TABLETS

    # -- implicit functions -------------------------------------------------------------------

    def _reach_rows(self, reach: float) -> tuple[int, int]:
        """The lines on each side of that of a point among which its nearest tablet lies,
        within ``reach`` (a point is at most ``sqrt((g/2)^2 + (t_i/2)^2 (+ (t_s/2)^2))`` from
        the tablet of its own cell)."""
        far = (0.5 * self.gap) ** 2 + (0.5 * self.interface) ** 2
        if self.dimension == 3:
            far += (0.5 * self.side_interface) ** 2
        r = min(float(reach), math.sqrt(far))
        ky = math.ceil(r / self.row_period) + 1
        kz = 0 if self.dimension == 2 else math.ceil(r / self.line_period) + 1
        return ky, kz

    def tablet_distance(self, points, reach: float = np.inf) -> np.ndarray:
        """The signed distance to the tablets, negative in them: exact within ``reach`` of
        them, at least ``reach`` beyond. In a tablet, its distance to the faces (and to the
        ends when there are gaps: without gaps the tablets of a line touch); outside, the
        least distance to the tablets of the cells over the point in the lines around it."""
        pts = self._wrap(points)
        n = len(pts)
        out = np.empty(n)
        ky, kz = self._reach_rows(reach)
        a, b = self.tablets
        for start in range(0, n, _CHUNK):
            p = pts[start : start + _CHUNK]
            best = np.full(len(p), np.inf)
            inner = np.full(len(p), -np.inf)
            for dj in range(-ky, ky + 1):
                for dk in range(-kz, kz + 1):
                    line, dy, dz = self._line_of(p[:, 1], p[:, 2], dj, dk)
                    cell, xl = self._cell_of(line, p[:, 0])
                    ok = (line >= 0) & (cell >= 0)
                    ln, cl = np.where(ok, line, 0), np.where(ok, cell, 0)
                    dx = np.minimum(xl - a[ln, cl], b[ln, cl] - xl)
                    if self.gap <= 0:
                        dx = np.where(ok, np.inf, dx)
                    outside = np.sqrt(np.maximum(-dx, 0.0) ** 2 + np.maximum(-dy, 0.0) ** 2
                                      + np.maximum(-dz, 0.0) ** 2)  # fmt: skip
                    best = np.where(ok, np.minimum(best, outside), best)
                    if dj == 0 and dk == 0:
                        inside = ok & (dx > 0) & (dy > 0) & (dz > 0)
                        inner = np.where(inside, np.minimum(np.minimum(dx, dy), dz), inner)
            far = max(float(np.max(self.domain.lengths)), float(reach) if np.isfinite(reach)
                      else 0.0)  # fmt: skip
            best = np.where(np.isfinite(best), best, far)
            out[start : start + _CHUNK] = np.where(inner > 0, -inner, best)
        return out

    def implicit_phases(self) -> list[int]:
        return [MATRIX, TABLETS, FILLER] if self.fill else [MATRIX, TABLETS]

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the phases. Without filler, the signed distance to the
        tablets (:meth:`tablet_distance`) and its opposite. With it, the bands of the lines
        (tablets and fillers) are continuous: the matrix ``-s`` (``s`` the signed distance
        to the band of the line of the point), the tablets ``max(s, -d)`` and the fillers
        ``max(s, d)`` (``d`` the signed distance along x inside the tablet of its cell)."""
        if not self.fill:
            phi = self.tablet_distance(points, reach)
            return {MATRIX: -phi, TABLETS: phi}
        pts = self._wrap(points)
        line, dy, dz = self._line_of(pts[:, 1], pts[:, 2])
        cell, xl = self._cell_of(line, pts[:, 0])
        ok = (line >= 0) & (cell >= 0)
        a, b = self.tablets
        ln, cl = np.where(ok, line, 0), np.where(ok, cell, 0)
        dx = np.where(ok, np.minimum(xl - a[ln, cl], b[ln, cl] - xl), -np.inf)
        inside = (dy > 0) & (dz > 0)
        s = np.where(inside, -np.minimum(dy, dz),
                     np.sqrt(np.maximum(-dy, 0.0) ** 2 + np.maximum(-dz, 0.0) ** 2))  # fmt: skip
        s = np.where(ok, s, float(np.max(self.domain.lengths)))  # beyond the lines: matrix
        return {MATRIX: -s, TABLETS: np.maximum(s, -dx), FILLER: np.maximum(s, dx)}

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The implicit function of the tablets (the signed distance to them)."""
        return self.phase_level_sets_at(points, reach)[TABLETS]

    # -- discretization ------------------------------------------------------------------

    def _field(self, grid: Grid, fn):
        """``fn`` of the voxel centres of a grid: on the pixels of the plane x-y, extruded
        along z, in 2D."""
        if self.dimension == 2:
            pts2, shape = pixel_centres(grid, (0, 1))
            pts = np.column_stack([pts2, np.full(len(pts2), grid.domain.lower[2])])
            plane = fn(pts).reshape(shape)
            return np.ascontiguousarray(np.broadcast_to(plane[:, :, None], grid.shape))
        nx, ny, nz = grid.shape
        out = None
        step = max(1, _CHUNK // max(1, nx * ny))
        for k0 in range(0, nz, step):
            k1 = min(nz, k0 + step)
            val = fn(grid.center_points(k0, k1)).reshape(nx, ny, k1 - k0)
            if out is None:
                out = np.empty(grid.shape, dtype=val.dtype)
            out[:, :, k0:k1] = val
        return out

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._field(grid, self.phases)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._field(fine, self.phases) == TABLETS).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    @property
    def has_labels(self) -> bool:
        return True

    @property
    def n_labels(self) -> int:
        return self.n_tablets + 1 + (self.n_lines * self.n_gaps if self.fill else 0)

    @property
    def cell_phases(self) -> np.ndarray:
        """The phase of each label: the tablets (line by line), the matrix, the fillers of
        the end gaps."""
        out = [np.full(self.n_tablets, TABLETS), [MATRIX]]
        if self.fill:
            out.append(np.full(self.n_lines * self.n_gaps, FILLER))
        return np.concatenate(out).astype(np.uint8)

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the labels: each tablet (``l n + i``, the tablet ``i`` of line ``l``), the
        matrix (``n_tablets``) and the filler of each end gap."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)

        def fn(points):
            return self._classify(points)[1].astype(np.int32)

        data = self._field(grid, fn)
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        from morphogen.models.implicit import band_of

        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        reach = band_of(grid) + 0.5 * self.gap

        def fn(points):
            return self.phase_level_sets_at(points, reach)[phase].astype(np.float32)

        data = self._field(grid, fn)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The implicit function of the tablets on a grid."""
        return self.phase_level_set(TABLETS, shape, voxel_size=voxel_size, grid=grid)

    # -- exact measures and statistics -------------------------------------------------------

    def _section_fraction(self) -> float:
        """The fraction of the section in the bands of the lines."""
        f = self.thickness / self.row_period
        if self.dimension == 3:
            f *= self.width / self.line_period
        return f

    def volume_fraction(self) -> float:
        """The volume fraction of the tablets of a periodic box (exact: the tablets of a
        line take its length less one gap per tablet, ``phi (1 - g / P)``)."""
        if self.period is None:
            raise ValueError("volume_fraction: exact for a periodic box")
        return self._section_fraction() * (1.0 - self.n_cells * self.gap / self.period)

    def filler_fraction(self) -> float:
        """The volume fraction of the end gaps of a periodic box (exact, ``phi g / P``)."""
        if self.period is None:
            raise ValueError("filler_fraction: exact for a periodic box")
        return self._section_fraction() * self.n_cells * self.gap / self.period

    def tablet_lengths(self) -> np.ndarray:
        """The lengths of the tablets (n_lines, n_cells)."""
        a, b = self.tablets
        return b - a

    def aspect_ratios(self) -> np.ndarray:
        """The aspect ratios ``rho`` of the tablets, their length over their thickness
        (Abid et al. 2018, Eq. 20, less the end gap)."""
        return self.tablet_lengths() / self.thickness

    def overlap_ratios(self) -> np.ndarray:
        """The overlap ratio ``kappa`` of each tablet with the line above it along y: the
        overlap with the tablet of that line on the side of the short nominal overlap (the
        left one at ``kappa = 1/2``), signed (negative when the disorder parts them), plus the
        end gap, over the length of its cell. Abid et al. (2018, Eq. 21) write it as a
        difference of nodes over twice the length of the cell; for the regular arrangement
        their expression gives ``kappa / 2`` on the rows of offset zero. (n_lines, n_cells);
        NaN for the lines without a line above (the top of a window)."""
        ny, nz = self.lines
        n = self.n_cells
        a, b = self.tablets
        lo, hi = self._cells
        out = np.full((self.n_lines, n), np.nan)
        p = self.pitch
        i = np.arange(n)
        for line in range(self.n_lines):
            j, k = divmod(line, nz)
            if self.period is None and j + 1 >= ny:
                continue
            up = ((j + 1) % ny) * nz + k
            # the nominal cell m of the line above starts at the fraction frac of cell i
            delta = (self.nominal[up] - self.nominal[line]) / p
            frac = delta - math.floor(delta)
            m = i - math.floor(delta)
            if frac <= 0.5 + 1e-9:  # the short side is the cell before it
                m = m - 1
            if self.period is not None:
                shift, mm = np.divmod(m, n)
                ua, ub = a[up, mm] + shift * self.period, b[up, mm] + shift * self.period
            else:
                ok = (m >= 0) & (m < n)
                mm = np.clip(m, 0, n - 1)
                ua = np.where(ok, a[up, mm], np.nan)
                ub = np.where(ok, b[up, mm], np.nan)
            signed = np.minimum(b[line], ub) - np.maximum(a[line], ua)
            out[line] = (signed + self.gap) / (hi[line] - lo[line])
        return out

    def statistics(self) -> dict[str, float]:
        """The mean and the standard deviation of the aspect ratios and of the overlap
        ratios of the tablets (Abid et al. 2018, Eqs. 20 to 22)."""
        rho = self.aspect_ratios()
        kap = self.overlap_ratios()
        kap = kap[np.isfinite(kap)]
        return {
            "mean_aspect_ratio": float(rho.mean()),
            "std_aspect_ratio": float(rho.std()),
            "mean_overlap": float(kap.mean()),
            "std_overlap": float(kap.std()),
        }

    # -- the shear-lag network ------------------------------------------------------------------

    def springs(self) -> dict[str, np.ndarray]:
        """The overlaps of the tablets of neighbouring lines, a spring each (Abid et al.
        2018, section 3: one degree of freedom per tablet): the two tablets, the overlap, the
        width and the thickness of the matrix it shears, and the distance along x from the
        middle of the first tablet to that of the second (in the image across the period it
        overlaps)."""
        if self.period is None:
            raise ValueError("springs: the network of a periodic box")
        ny, nz = self.lines
        n = self.n_cells
        a, b = self.tablets
        mid = 0.5 * (a + b)
        period = self.period
        directions = [(1, 0, 1.0 if self.dimension == 2 else self.width, self.interface)]
        if self.dimension == 3:
            directions.append((0, 1, self.thickness, self.side_interface))
        firsts, seconds, overlaps, widths, gaps, levers = [], [], [], [], [], []
        lines = np.arange(self.n_lines)
        j, k = np.divmod(lines, nz)
        for dj, dk, width, thick in directions:
            up = ((j + dj) % ny) * nz + (k + dk) % nz
            # the tablets of the line above and their images across the period, sorted
            shift = np.array([-1.0, 0.0, 1.0])
            ua = (a[up][:, None, :] + shift[None, :, None] * period).reshape(self.n_lines, -1)
            ub = (b[up][:, None, :] + shift[None, :, None] * period).reshape(self.n_lines, -1)
            big = 8.0 * period + 1.0
            base = lines[:, None] * big - a[:, :1]  # keys of each line from its first tablet
            keys = (ub + base).ravel()
            start = np.searchsorted(keys, (a + base).ravel(), side="right")
            owner = np.repeat(lines, n)
            ai, bi = a.ravel(), b.ravel()
            tab = np.arange(self.n_lines * n)
            for c in range(3 * n):
                pos = start + c
                ok = pos < (owner + 1) * 3 * n
                if not ok.any():
                    break
                pos = np.where(ok, pos, 0)
                sa, sb = ua.ravel()[pos], ub.ravel()[pos]
                ok &= sa < bi
                if not ok.any():
                    break
                lap = np.minimum(bi, sb) - np.maximum(ai, sa)
                ok &= lap > 0
                local = pos - owner * 3 * n
                img, m = np.divmod(local, n)
                other = up[owner] * n + m
                ok &= other != tab
                firsts.append(tab[ok])
                seconds.append(other[ok])
                overlaps.append(lap[ok])
                widths.append(np.full(int(ok.sum()), width))
                gaps.append(np.full(int(ok.sum()), thick))
                levers.append((mid.ravel()[other] + (img - 1) * period - mid.ravel())[ok])
        cat = np.concatenate
        return {
            "first": cat(firsts).astype(np.int64),
            "second": cat(seconds).astype(np.int64),
            "overlap": cat(overlaps),
            "width": cat(widths),
            "thickness": cat(gaps),
            "lever": cat(levers),
        }

    def reference_modulus(self, shear_modulus: float = 1.0) -> float:
        """``E0``: the modulus of the regular running bond of the same dimensions (pitch,
        thickness, interfaces, gaps, width), by which Abid et al. (2018) normalize."""
        return shear_lag_modulus(self.pitch, self.thickness, self.interface, gap=self.gap,
                                 kappa=0.5, width=self.width,
                                 side_interface=self.side_interface,
                                 shear_modulus=shear_modulus)  # fmt: skip

    def shear_lag(self, shear_modulus: float = 1.0) -> NetworkSolution:
        """The elastic network of Abid et al. (2018, section 3) on the realization: one
        axial displacement per rigid tablet, a spring per overlap of stiffness ``G l w /
        t_i`` (``l`` the overlap, ``w`` the width it shears, 1 per unit width in 2D), under a
        unit macroscopic strain along x with periodic fluctuations; the sparse system is
        solved with one tablet held in each connected cluster. The modulus is twice the
        energy per unit volume (per unit width in 2D)."""
        import scipy.sparse as sp
        from scipy.sparse.linalg import spsolve

        s = self.springs()
        n = self.n_tablets
        k = shear_modulus * s["overlap"] * s["width"] / s["thickness"]
        i, j, lever = s["first"], s["second"], s["lever"]
        rows = np.concatenate([i, j, i, j])
        cols = np.concatenate([i, j, j, i])
        vals = np.concatenate([k, k, -k, -k])
        stiff = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
        force = np.bincount(i, k * lever, minlength=n) - np.bincount(j, k * lever, minlength=n)
        free = np.flatnonzero(~_held(i, j, n))
        w = np.zeros(n)
        if len(free):
            w[free] = spsolve(stiff[free][:, free].tocsc(), force[free])
        jump = lever + w[j] - w[i]
        energy = 0.5 * float(np.sum(k * jump * jump))
        volume = float(self.period * self.domain.lengths[1])
        if self.dimension == 3:
            volume *= float(self.domain.lengths[2])
        return NetworkSolution(
            modulus=2.0 * energy / volume,
            reference=self.reference_modulus(shear_modulus),
            displacements=w,
            shear_strains=jump / s["thickness"],
            first=i,
            second=j,
            overlaps=s["overlap"],
            stiffness=k,
            lever=lever,
        )

    def tension(self, law: InterfaceLaw, *, steps: int = 400, max_strain: float | None = None,
                tol: float = 1e-9, max_iterations: int = 40) -> TensionCurve:  # fmt: skip
        """The network of Abid et al. (2018, section 3) beyond the elastic limit: each spring
        follows the shear law ``law`` (:class:`InterfaceLaw`, its force the stress times the
        area of its overlap), the macroscopic strain along x grows by steps (displacement
        control: the first step to the first yield, then ``steps`` steps up to
        ``max_strain``, each halved when Newton's iterations fail or an interface strains by
        more than 5 % of ``gamma_u - gamma_y``, and grown back after a success) and Newton's
        iterations balance the tablets at each step. The run stops when the stress has
        fallen below half its peak, at ``max_strain`` (by default 1.5 times the strain at
        which the most strained interface of the elastic solution would reach
        ``gamma_u``), or when the iterations fail at a step 4096 times shorter (the
        snap-back of a localization, where the runs of Abid et al. stop too; ``completed``
        is then False). Returns the curve, the first yield, the peak and, at the peak, the
        mean plastic strain of the interfaces over ``gamma_s`` (their ratio ``r``, Eq.
        26)."""
        import scipy.sparse as sp
        from scipy.sparse.linalg import spsolve

        elastic = self.shear_lag(law.shear_modulus)
        n = self.n_tablets
        i, j, lever = elastic.first, elastic.second, elastic.lever
        s = self.springs()
        area = s["overlap"] * s["width"]
        thick = s["thickness"]
        volume = float(self.period * self.domain.lengths[1])
        if self.dimension == 3:
            volume *= float(self.domain.lengths[2])
        free = np.flatnonzero(~_held(i, j, n))  # one tablet held in each cluster
        unit = np.abs(elastic.shear_strains)  # under a unit macroscopic strain
        first = law.yield_stress / law.shear_modulus / float(np.max(unit))
        top = 1.5 * law.ultimate_strain / float(np.max(unit))
        top = top if max_strain is None else float(max_strain)
        nominal = (top - first) / int(steps)
        # the largest change of the strain of an interface over a step
        stride = 0.05 * (law.ultimate_strain - law.yield_stress / law.shear_modulus)
        rows = np.concatenate([i, j, i, j])
        cols = np.concatenate([i, j, j, i])

        def evaluate(eps_new, w_new, largest):
            gamma = (eps_new * lever + w_new[j] - w_new[i]) / thick
            tau, slope = law.envelope(gamma)
            back = np.abs(gamma) < largest  # unloading below the largest strain
            if back.any():
                top_tau = law.envelope(largest[back])[0]
                shift = law.shear_modulus * (largest[back] - np.abs(gamma[back]))
                tau[back] = np.sign(gamma[back]) * (top_tau - shift)
                slope[back] = law.shear_modulus
            force = tau * area
            residual = np.bincount(j, force, minlength=n) - np.bincount(i, force, minlength=n)
            return gamma, tau, slope, force, residual[free]

        def balance(eps_new, w_new, largest):
            """Newton's iterations at the macroscopic strain ``eps_new`` from ``w_new``."""
            gamma, tau, slope, force, residual = evaluate(eps_new, w_new, largest)
            for _ in range(int(max_iterations)):
                scale = float(np.max(np.abs(force))) + 1e-300
                norm = float(np.max(np.abs(residual)))
                if norm <= tol * scale:
                    return w_new, gamma, tau
                k = slope * area / thick
                stiff = sp.csr_matrix((np.concatenate([k, k, -k, -k]), (rows, cols)), shape=(n, n))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # (a singular tangent: the step is cut)
                    try:
                        step = spsolve(stiff[free][:, free].tocsc(), -residual)
                    except RuntimeError:
                        return None
                if not np.all(np.isfinite(step)):
                    return None
                w_new = w_new.copy()
                w_new[free] += step
                gamma, tau, slope, force, residual = evaluate(eps_new, w_new, largest)
            return None

        # the first yield, elastic; then steps cut by half when the iterations fail or an
        # interface strains too much, and grown back after a success
        largest = np.zeros(len(i))
        w = elastic.displacements * first
        eps = first
        gamma = (eps * lever + w[j] - w[i]) / thick
        tau = law.envelope(gamma)[0]
        largest = np.abs(gamma)
        strains = [0.0, eps]
        stresses = [0.0, float(np.sum(tau * area * lever)) / volume]
        peak, peak_step, peak_plastic = stresses[1], 1, np.zeros(len(i))
        d_eps, completed = nominal, True
        while eps < top * (1 - 1e-12):
            stopping.step(eps / top, f"strain {eps:.3g} of {top:.3g}")
            trial = min(d_eps, top - eps)
            found = balance(eps + trial, w, largest)
            if found is None or np.max(np.abs(found[1] - gamma)) > stride:
                d_eps = 0.5 * trial
                if d_eps < nominal / 4096:
                    completed = False
                    break
                continue
            w, gamma, tau = found
            eps += trial
            d_eps = min(nominal, 2.0 * trial)
            largest = np.maximum(largest, np.abs(gamma))
            sigma = float(np.sum(tau * area * lever)) / volume
            strains.append(eps)
            stresses.append(sigma)
            if sigma > peak:
                peak, peak_step = sigma, len(stresses) - 1
                peak_plastic = law.plastic_strain(largest)
            if sigma < 0.5 * peak:
                break
        return TensionCurve(
            strain=np.array(strains),
            stress=np.array(stresses),
            first_yield=elastic.modulus * first,
            peak_stress=peak,
            peak_step=peak_step,
            ductility=float(np.mean(peak_plastic) / law.softening_strain),
            plastic_strains=peak_plastic,
            completed=completed,
        )

    # -- description ---------------------------------------------------------------------

    def summary(self) -> dict:
        out = {"n_tablets": self.n_tablets, "n_lines": self.n_lines,
               "tablets_per_line": self.n_cells}  # fmt: skip
        if self.period is not None:
            out["volume_fraction"] = self.volume_fraction()
        return out

    def _geometry(self) -> dict:
        return {
            "nodes": self.nodes.tolist(),
            "nominal": self.nominal.tolist(),
            "lines": list(self.lines),
            "base": self.base.tolist(),
            "pitch": self.pitch,
            "thickness": self.thickness,
            "interface": self.interface,
            "gap": self.gap,
            "period": self.period,
            "fill": self.fill,
            "dimension": self.dimension,
            "width": self.width,
            "side_interface": self.side_interface,
            "kappa": self.kappa,
            "arrangement": self.arrangement,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["nodes"], g["nominal"], g["lines"], g["base"], g["pitch"],
                   g["thickness"], g["interface"], g["gap"], g["period"], g["fill"],
                   g["dimension"], g["width"], g["side_interface"], g["kappa"],
                   g["arrangement"], **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class StaggeredComposite(Model):
    """Staggered tablets or platelets in a thin compliant matrix: the tension-shear chain
    of nacre and of the mineralized collagen fibril, in the arrangements and with the
    positional disorder of Abid, Mirkhalaf and Barthelat (2018).

    Tablets of mean length ``tablet_length`` along x and ``tablet_thickness`` in rows along
    y, ``interface_thickness`` of matrix between the rows and ``end_gap`` between the
    tablets of a row, arranged as a ``running_bond``, ``columnar``, ``stepped`` or
    ``sheet`` stack (``overlap``: the ratio ``kappa``), the nodes moved at random by
    ``disorder`` (``Delta rho / rho_bar``); a plane lattice extruded along z, or (``dimension:
    3``) lines of tablets ``tablet_width`` wide on a lattice of the section.
    """

    name = "staggered_composite"
    family = "Bio-inspired structures"
    phases: ClassVar[dict[int, str]] = {MATRIX: "matrix", TABLETS: "tablets",
                                        FILLER: "gap filler"}  # fmt: skip
    count_label = "tablets"

    tablet_length: float = param(
        1.0, doc="Mean length L of the tablets along x, the load axis", unit="length"
    )
    tablet_thickness: float = param(0.1, doc="Thickness t of the tablets along y", unit="length")
    interface_thickness: float = param(
        0.02, doc="Thickness t_i of the matrix between the rows of tablets", unit="length"
    )
    end_gap: float | None = param(
        None, doc="Length g of the matrix between the ends of consecutive tablets of a row "
        "(default: the interface thickness)", unit="length",
    )  # fmt: skip
    arrangement: str = param(
        "running_bond", doc="running_bond, columnar, stepped or sheet (Abid et al. 2018)",
        kind="str",
    )  # fmt: skip
    overlap: float | None = param(
        None, doc="Overlap ratio kappa, from 0 to 1/2: columnar (default 0.25), stepped "
        "(default 0.2); the running bond is 1/2, the sheet takes uniform offsets",
        kind="fraction",
    )  # fmt: skip
    disorder: float = param(
        0.0, doc="Delta rho / rho_bar: the standard deviation of the aspect ratios of the "
        "tablets over their mean (Gaussian nodes, Abid et al. Eqs. 19 to 22)", kind="fraction",
    )  # fmt: skip
    fill_gaps: bool = param(
        False, doc="Fill the end gaps with a phase 2 (the mineral of the gap zones of "
        "collagen)", kind="bool",
    )  # fmt: skip
    dimension: int = param(
        2, doc="2: a plane lattice extruded along z; 3: lines of tablets of finite width",
        kind="int",
    )  # fmt: skip
    tablet_width: float | None = param(
        None, doc="3D: width of the tablets along z (default: their thickness)", unit="length"
    )

    def _validate(self) -> None:
        check_positive(self.tablet_length, "tablet_length")
        check_positive(self.tablet_thickness, "tablet_thickness")
        check_positive(self.interface_thickness, "interface_thickness")
        if self.end_gap is not None:
            check_positive(self.end_gap, "end_gap", allow_zero=True)
        if self.arrangement not in ARRANGEMENTS:
            raise ValueError(f"arrangement: one of {list(ARRANGEMENTS)}")
        if self.overlap is not None:
            if self.arrangement == "sheet":
                raise ValueError("overlap: the sheet arrangement takes uniform offsets")
            if self.arrangement == "running_bond" and self.overlap != 0.5:
                raise ValueError("overlap: 1/2 in a running bond (columnar for the others)")
            if not 0.0 < self.overlap <= 0.5:
                raise ValueError("overlap: between 0 and 1/2")
        if not 0.0 <= self.disorder <= 0.5:
            raise ValueError("disorder: from 0 to 0.5")
        if self.dimension not in (2, 3):
            raise ValueError("dimension: 2 or 3")
        if self.tablet_width is not None:
            check_positive(self.tablet_width, "tablet_width")
        if not self.gap_length < self.tablet_length:
            raise ValueError("end_gap: shorter than the tablets")
        kappa = self.kappa
        if kappa is not None and not kappa * self.pitch > self.gap_length:
            raise ValueError(
                "end_gap: longer than the short overlap kappa P, the tablets of neighbouring "
                "rows would not overlap on that side"
            )

    # -- dimensions --------------------------------------------------------------------------

    @property
    def kappa(self) -> float | None:
        """The overlap ratio of the arrangement (None for the sheet)."""
        if self.arrangement == "sheet":
            return None
        return DEFAULT_OVERLAP[self.arrangement] if self.overlap is None else float(self.overlap)

    @property
    def gap_length(self) -> float:
        return self.interface_thickness if self.end_gap is None else float(self.end_gap)

    @property
    def pitch(self) -> float:
        """The pitch ``P = L + g`` of the tablets of a row."""
        return self.tablet_length + self.gap_length

    @property
    def row_period(self) -> float:
        return self.tablet_thickness + self.interface_thickness

    @property
    def width(self) -> float | None:
        if self.dimension == 2:
            return None
        return self.tablet_thickness if self.tablet_width is None else float(self.tablet_width)

    def active_phases(self) -> dict[int, str]:
        out = {MATRIX: self.phases[MATRIX], TABLETS: self.phases[TABLETS]}
        if self.fill_gaps:
            out[FILLER] = self.phases[FILLER]
        return out

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return not self.fill_gaps

    def _step(self) -> int:
        """The lines of a period of the arrangement across them."""
        if self.arrangement in ("running_bond", "columnar"):
            return 2
        if self.arrangement == "stepped":
            return _denominator(self.kappa)
        return 1

    def layout(self, domain: Domain) -> dict:
        """The arrangement of a periodic box: whole tablets along x (the pitch, the tablets
        and the gaps stretched by ``scale_x``), whole periods of the arrangement across the
        lines (an even number of rows for the running bond and the columnar stack, a number
        of rows that repeats the steps; the thicknesses stretched by ``scale_y``, and by
        ``scale_z`` along z in 3D)."""
        lx, ly, lz = (float(v) for v in domain.lengths)
        step = self._step()
        n_x = max(1, round(lx / self.pitch))
        n_y = _count(ly / self.row_period, step)
        sx, sy = lx / (n_x * self.pitch), ly / (n_y * self.row_period)
        out = {
            "n_x": n_x, "n_y": n_y, "n_z": 1, "scale_x": sx, "scale_y": sy, "scale_z": 1.0,
            "pitch": self.pitch * sx, "gap": self.gap_length * sx,
            "thickness": self.tablet_thickness * sy, "interface": self.interface_thickness * sy,
            "width": None, "side_interface": None,
        }  # fmt: skip
        if self.dimension == 3:
            hz = self.width + self.interface_thickness
            n_z = _count(lz / hz, step)
            sz = lz / (n_z * hz)
            out.update(n_z=n_z, scale_z=sz, width=self.width * sz,
                       side_interface=self.interface_thickness * sz)  # fmt: skip
        return out

    # -- generation ----------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> StaggeredStructure:
        rng, seed_info = make_rng(seed)
        lower = domain.lower
        metadata: dict = {}
        if domain.periodic:
            lay = self.layout(domain)
            n_y, n_z, n_x = lay["n_y"], lay["n_z"], lay["n_x"]
            pitch, gap = lay["pitch"], lay["gap"]
            t, ti = lay["thickness"], lay["interface"]
            width, side = lay["width"], lay["side_interface"]
            period = n_x * pitch
            offsets = line_offsets(self.arrangement, self.kappa, n_y, n_z, rng).ravel()
            origin = float(lower[0] + rng.random() * pitch)
            nominal = origin + offsets * pitch
            nodes = nominal[:, None] + np.arange(n_x)[None, :] * pitch
            # the tablets of the first line from the lower faces of the box (on the faces
            # of the voxels when the thicknesses are whole numbers of voxels)
            base = [float(lower[1] - 0.5 * ti), float(lower[2] - 0.5 * (side or 0.0))]
            metadata["scale"] = {k: lay[f"scale_{k}"] for k in "xyz"}
        else:
            pitch, gap, period = self.pitch, self.gap_length, None
            t, ti = self.tablet_thickness, self.interface_thickness
            width = self.width
            side = None if width is None else self.interface_thickness
            # the lines within the farthest distance of a point to a tablet, around the box
            reach = math.sqrt((0.5 * gap) ** 2 + 2.0 * (0.5 * ti) ** 2)
            h = t + ti
            margin = math.ceil(reach / h) + 2
            y0 = float(lower[1] - margin * h - rng.random() * h)
            n_y = math.ceil((domain.upper[1] + margin * h - y0) / h)
            if self.dimension == 3:
                hz = width + side
                mz = math.ceil(reach / hz) + 2
                z0 = float(lower[2] - mz * hz - rng.random() * hz)
                n_z = math.ceil((domain.upper[2] + mz * hz - z0) / hz)
            else:
                z0, n_z = float(lower[2]), 1
            # the nodes over the window and three pitches beyond (offsets below a pitch)
            origin = float(lower[0] + rng.random() * pitch)
            i0 = math.floor((lower[0] - 3.0 * pitch - origin) / pitch) - 1
            i1 = math.ceil((domain.upper[0] + 3.0 * pitch - origin) / pitch) + 1
            offsets = line_offsets(self.arrangement, self.kappa, n_y, n_z, rng).ravel()
            nominal = origin + (offsets + i0) * pitch
            nodes = nominal[:, None] + np.arange(i1 - i0 + 1)[None, :] * pitch
            base = [y0, z0]
        sigma = math.sqrt(2.0) * self.disorder * (pitch - gap)
        nodes, redrawn = perturb_nodes(nodes, sigma, gap, period, rng)
        if self.disorder > 0:
            metadata["redrawn"] = redrawn
        return StaggeredStructure(
            domain, nodes, nominal, (n_y, n_z), base, pitch, t, ti, gap, period,
            self.fill_gaps, self.dimension, width, side, self.kappa, self.arrangement,
            model=self, seed=seed_info, metadata=metadata,
        )  # fmt: skip

    def regular_cell(self, tablets: int = 1) -> StaggeredStructure:
        """The smallest periodic box of the regular arrangement (without its disorder):
        ``tablets`` per line and the lines of one period of the arrangement (two rows for
        the running bond and the columnar stack, the rows that repeat the steps), the first
        cell of the first line from x = 0 and its tablet from ``g / 2``, the first row from
        y = 0 (and z = 0 in 3D): the faces of the tablets lie on those of the voxels when
        the dimensions are whole numbers of voxels. In 2D the box is one row period deep
        along z."""
        if self.arrangement == "sheet":
            raise ValueError("regular_cell: the sheet has random offsets (generate a box)")
        if int(tablets) < 1:
            raise ValueError("tablets: at least one per line")
        step = self._step()
        n_y = step
        n_z = step if self.dimension == 3 else 1
        p, h = self.pitch, self.row_period
        offsets = line_offsets(self.arrangement, self.kappa, n_y, n_z,
                               np.random.default_rng(0)).ravel()  # fmt: skip
        nominal = 0.5 * p + offsets * p
        nodes = nominal[:, None] + np.arange(int(tablets))[None, :] * p
        width = self.width
        side = None if width is None else self.interface_thickness
        lz = h if width is None else n_z * (width + side)
        domain = Domain(size=(int(tablets) * p, n_y * h, lz))
        base = [-0.5 * self.interface_thickness, -0.5 * (side or 0.0)]
        return StaggeredStructure(
            domain, nodes, nominal, (n_y, n_z), base, p, self.tablet_thickness,
            self.interface_thickness, self.gap_length, int(tablets) * p, self.fill_gaps,
            self.dimension, width, side, self.kappa, self.arrangement, model=self,
        )  # fmt: skip

    # -- theory --------------------------------------------------------------------------

    def expected_count(self, domain: Domain) -> float:
        """Mean number of tablets in the domain."""
        count = float(domain.lengths[0] * domain.lengths[1] / (self.pitch * self.row_period))
        if self.dimension == 3:
            count *= float(domain.lengths[2] / (self.width + self.interface_thickness))
        return count

    def _dimensions(self, domain: Domain | None) -> dict:
        if domain is not None and domain.periodic:
            return self.layout(domain)
        width = self.width
        return {"pitch": self.pitch, "gap": self.gap_length, "thickness": self.tablet_thickness,
                "interface": self.interface_thickness, "width": width,
                "side_interface": None if width is None else self.interface_thickness}  # fmt: skip

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The fractions (exact in a periodic box, of the stretched dimensions of a periodic
        ``domain``): the layers ``phi = t / (t + t_i)`` (times ``w / (w + t_i)`` in 3D), the
        tablets ``phi (1 - g / P)``, the fillers ``phi g / P``; the mean aspect ratio ``L /
        t`` (exact: the tablets of a periodic line take its length less the gaps, whatever
        the disorder), the overlap ratio (1/4 on average for the sheet) and the overlaps of
        the regular arrangement; the moduli of rigid tablets bonded by interfaces in shear,
        per unit shear modulus (:func:`shear_lag_modulus`), that of the running bond ``E0``
        and their ratio (``4 kappa (1 - kappa)`` without gaps, Abid et al. 2018, Eq. 8; the
        mean of ``4 kappa (1 - kappa)`` over uniform offsets, 2/3, for the sheet), and the
        ratio of the first yield strengths ``2 kappa`` (Eq. 9)."""
        d = self._dimensions(domain)
        p, g, t, ti = d["pitch"], d["gap"], d["thickness"], d["interface"]
        w, ts = d["width"], d["side_interface"]
        phi = t / (t + ti)
        section = phi if w is None else phi * w / (w + ts)
        tablets, filler = section * (1.0 - g / p), section * g / p
        out = {
            "layer_fraction": phi,
            "volume_fraction": tablets,
            "matrix_fraction": 1.0 - tablets - (filler if self.fill_gaps else 0.0),
            "aspect_ratio": (p - g) / t,
            "pitch": p,
        }
        if self.fill_gaps:
            out["filler_fraction"] = filler
        kw = {"gap": g, "width": w, "side_interface": ts}
        e0 = shear_lag_modulus(p, t, ti, kappa=0.5, **kw)
        kappa = self.kappa
        if kappa is None:
            e = shear_lag_modulus(p, t, ti, arrangement="sheet", **kw)
            out["overlap"] = 0.25
        else:
            e = shear_lag_modulus(p, t, ti, kappa=kappa, arrangement=self.arrangement, **kw)
            l1, l2 = overlap_lengths(kappa, p, g)
            out.update(overlap=kappa, short_overlap=l1, long_overlap=l2,
                       strength_ratio=strength_ratio(kappa, p, g))  # fmt: skip
        out.update(shear_lag_modulus=e, reference_modulus=e0, modulus_ratio=e / e0)
        return out

    def tension_shear(self, platelet_young: float, matrix_young: float, matrix_shear: float,
                      domain: Domain | None = None) -> dict[str, float]:  # fmt: skip
        """The modulus of platelets of finite stiffness by the tension-shear model of Jäger
        and Fratzl generalized to ``kappa`` and to end gaps (:func:`tension_shear_modulus`;
        the two-row arrangements, the running bond and the columnar stack)."""
        if self.arrangement not in ("running_bond", "columnar") or self.dimension != 2:
            raise ValueError("tension_shear: the running bond and the columnar stack, in 2D")
        d = self._dimensions(domain)
        return tension_shear_modulus(platelet_young, matrix_young, matrix_shear,
                                     pitch=d["pitch"], thickness=d["thickness"],
                                     interface=d["interface"], gap=d["gap"],
                                     kappa=self.kappa)  # fmt: skip
