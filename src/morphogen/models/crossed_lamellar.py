"""Crossed-lamellar structures: the alternating laths of mollusc shells.

The crossed-lamellar structure makes most of the shells of gastropods and bivalves, more
than 90 % of the species of molluscs (Li et al. 2017). It is aragonite with very little
organic matter, about 1 wt% in the conch *Strombus gigas* against about 5 wt% in nacre
(Meyers et al. 2008), and its work of fracture in flexure is about ten times that of nacre
(Li et al. 2017, after Kuhn-Spearing et al. 1996). Its hierarchy (Li et al. 2017, Fig. 1b
and Table 1; Meyers et al. 2008, Fig. 69):

* macrolayers stacked through the thickness of the shell, three in the conch, arranged
  0/90/0: the first-order lamellae of the middle layer turned by 90 degrees from those of
  the inner and outer layers;
* in each macrolayer, first-order lamellae: slabs normal to the surface of the shell, 5 to
  60 um thick in the conch, of uneven thickness and with curved boundaries;
* in each first-order lamella, second-order lamellae: long laths stacked in parallel, 5 to
  30 um thick in the conch;
* in each lath, third-order lamellae: single crystals of aragonite along the lath, 60 to
  130 nm thick, each wrapped in its organic envelope.

The laths of neighbouring first-order lamellae dip in opposite directions, at about 45
degrees to the surface in the conch (the second-order lamellar interfaces at 45 degrees
that deflect the channel cracks, Meyers et al. 2008), so that they cross almost at right
angles (Li et al. 2017); in the platelet-like structures of bivalves they cross at about
120 degrees (*Saxidomus purpuratus*, Li et al. 2017; Chen et al. 2012).

**Geometry.** ``axis`` is the normal of the shell; the axes ``u`` and ``v`` of its plane are
the two others, in increasing order. The macrolayers (``layers``: the direction of their
first-order lamellae, 0 along ``u`` or 90 along ``v``) fill the box along the axis from its
lower face, in the proportions ``layer_fractions`` (equal by default). The first-order
lamellae of a macrolayer whose lamellae run along ``e`` are slabs normal to ``n = z x e``
(``z`` the axis), of thicknesses drawn from ``lamella_thickness``: a stationary renewal
sequence along ``n`` in a box that is not periodic; in a periodic box an even number of
lamellae fills the box, the excess of each thickness over the smallest allowed scaled by a
common factor. With ``irregularity``, each boundary moves along ``n`` by a smooth function
of the height, three harmonics of the period ``wavelength`` (the thickness of the
macrolayer by default, rounded to divide it) with random amplitudes and phases, by at most
``irregularity / 2`` times the thinner of its two lamellae: every lamella keeps at least
``1 - irregularity`` of its thickness at every height, and its mean over the height.

In the lamella ``j`` the laths run along ``a_j = cos(dip) e + s_j sin(dip) z``, the sign
``s_j = +1`` or ``-1`` alternating from one lamella to the next (the first at random): the
laths of neighbouring lamellae cross at ``2 dip``. With ``lath_thickness``, the laths are
resolved as slabs normal to ``b_j = -s_j sin(dip) e + cos(dip) z`` (across the laths in the
plane of the lamella), of thicknesses drawn along ``b_j`` for each lamella. In a periodic
box their sequence repeats over the box along ``e``, whose length projects on ``b_j`` as
``sin(dip) L_e``; a single macrolayer through a periodic box takes the dip closest to
``dip`` at which the laths repeat along the axis too, over four mean laths at least
(``tan(dip) = p H / (q L_e)`` for integers ``p`` and ``q``, the dip of the realization: a
box of height ``L_e tan(dip)`` keeps it).

``interface_thickness`` of organic matter (phase 0) lies between the first-order lamellae,
centred on their boundaries and measured along ``n``, and ``lath_interface`` between the
laths (along ``b_j``); the thicknesses are drawn above them (by rejection). Phase 1 is the
mineral of the lamellae whose laths dip by ``+dip`` (``s_j = +1``), phase 2 that of the
others. Each lath is a label (each first-order lamella if the laths are not resolved), its
organic halves included; :attr:`CrossedLamellarStructure.orientations` holds the Bunge
angles of their frames (``n``, ``b_j``, ``a_j``): the axis 3 of a material along the laths,
the axis 1 across the first-order lamella, the frames that ``homogenize(image, materials,
grains=labels, orientations=...)`` takes.

**Closed forms.** The volume fractions of a realization are exact
(:meth:`CrossedLamellarStructure.phase_fractions`; in a box that is not periodic, irregular
lamellae to a quadrature along the axis). A stack of homogeneous layers with planar
interfaces normal to ``m`` carries uniform fields in each layer, so that its stiffness is
exact (Backus 1962): in axes whose third is ``m``, with ``N`` the components 33, 23, 31
(the stresses continuous across the layers), ``T`` the components 11, 22, 12 (the strains
continuous along them) and ``<.>`` the means over the layers,

    C_NN = <C_NN^-1>^-1,   C_NT = C_NN <C_NN^-1 C_NT>,
    C_TT = <C_TT - C_TN C_NN^-1 C_NT> + <C_TN C_NN^-1> C_NN <C_NN^-1 C_NT>

(:func:`laminate_stiffness`). The crossed-lamellar structure is a laminate of laminates:
in each lamella, the laths and their organic matter (normal ``b_j``); in each macrolayer,
the lamellae of the two families and their organic matter (normal ``n``); the macrolayers
(normal ``z``). :meth:`CrossedLamellarStructure.laminate_stiffness` applies the three in
turn with the fractions of the realization. The laminate of the first-order lamellae of a
macrolayer is exact when they are homogeneous (laths without organic matter between
them); the two others hold when each level is much finer than the next, the laths than the
lamellae and the lamellae than the macrolayers. The laths themselves may be the composite
cylinders of their third-order crystals and organic envelopes (Hashin and Rosen 1964,
:func:`morphogen.homogenization.unidirectional.composite_cylinders`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from morphogen.distributions import Distribution
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.laminate import _size_biased
from morphogen.models.planar import plane_axes
from morphogen.orientations import matrix_to_euler
from morphogen.seeding import SeedLike, make_rng

ORGANIC, PLUS, MINUS = 0, 1, 2
#: Harmonics of the undulation of the boundaries of the first-order lamellae
HARMONICS = 3
#: Mean laths in a period of their sequence, at least, in a single periodic macrolayer
LATHS_PER_PERIOD = 4
#: Points per query (bounds the memory of large grids)
_CHUNK = 1 << 18
#: Consecutive draws below the smallest thickness allowed before giving up
_MAX_REJECTIONS = 1000
#: Gauss points along the axis of the fractions of irregular lamellae (box not periodic)
_GAUSS = np.polynomial.legendre.leggauss(8)
_PANELS = 512


# ----------------------------------------------------------------------------------------
# Laminates


def _axes_with_normal(normal) -> np.ndarray:
    """Orthonormal axes (rows) whose third is along ``normal``."""
    m = np.asarray(normal, dtype=float).reshape(3)
    m = m / np.linalg.norm(m)
    helper = np.array([1.0, 0.0, 0.0]) if abs(m[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t = np.cross(helper, m)
    t /= np.linalg.norm(t)
    return np.array([t, np.cross(m, t), m])


def _in_axes(stiffness, rows) -> np.ndarray:
    """Stiffnesses (..., 6, 6, Voigt, engineering shears) in the axes ``rows`` (the new axes
    in the old ones)."""
    from morphogen.homogenization.materials import tensor4_to_voigt, voigt_to_tensor4

    t = voigt_to_tensor4(np.asarray(stiffness, dtype=float))
    r = np.asarray(rows, dtype=float)
    out = tensor4_to_voigt(np.einsum("ip,jq,kr,ls,...pqrs->...ijkl", r, r, r, r, t,
                                     optimize=True))  # fmt: skip
    return 0.5 * (out + np.swapaxes(out, -1, -2))


def laminate_stiffness(stiffnesses, fractions, normal) -> np.ndarray:
    """The stiffness (6 x 6, Voigt, engineering shears) of a stack of homogeneous layers of
    ``stiffnesses`` (in the axes of the sample) in the proportions ``fractions``, their
    interfaces normal to ``normal``: exact for planar interfaces (Backus 1962, see the
    module), whatever the order and the thicknesses of the layers."""
    from morphogen.homogenization.unidirectional import _averages

    c = np.asarray(stiffnesses, dtype=float).reshape(-1, 6, 6)
    w = np.asarray(fractions, dtype=float).ravel()
    if len(w) != len(c):
        raise ValueError("laminate_stiffness: one fraction per layer")
    rows = _axes_with_normal(normal)
    layered = _averages(_in_axes(c, rows), w, [2, 3, 4], [0, 1, 5], "laminate_stiffness")
    return _in_axes(layered["layers"], rows.T)


def lath_frame(direction: float, dip: float, sign: int, axis: int = 2) -> np.ndarray:
    """The frame (rows ``n``, ``b``, ``a``, right-handed) of the laths of a lamella: ``a``
    along the laths, ``n`` across the first-order lamella, ``b`` across the laths in its
    plane; ``direction`` (0 or 90 degrees) that of the lamella in the plane of the shell,
    ``dip`` (degrees) the angle of the laths with that plane, ``sign`` its sign."""
    z = np.eye(3)[int(axis)]
    u, v = plane_axes(int(axis))
    e = np.eye(3)[u] if _direction(direction) == 0 else np.eye(3)[v]
    n = np.cross(z, e)
    c, s = math.cos(math.radians(dip)), math.sin(math.radians(dip))
    a = c * e + sign * s * z
    b = -sign * s * e + c * z
    return np.array([n, b, a])


def _direction(angle: float) -> int:
    """0 or 90: a direction of first-order lamellae (degrees, modulo 180)."""
    d = float(angle) % 180.0
    for target in (0, 90, 180):
        if abs(d - target) < 1e-9:
            return target % 180
    raise ValueError(f"layers: directions of 0 or 90 degrees (modulo 180), got {angle!r}")


def _stack_stiffness(lath, organic, axis: int, specs) -> dict:
    """The laminate of laminates of :meth:`CrossedLamellarStructure.laminate_stiffness`:
    ``specs`` holds, for each macrolayer, its direction, dip, weight along the axis, and
    the fractions of its first-order organic matter, of the lamellae of each sign (+1, -1,
    the organic matter between their laths included) and of the organic matter between the
    laths in the lamellae of each sign."""
    c_org = None if organic is None else np.asarray(organic.matrix("elastic"), dtype=float)
    layers, lamellae = [], {}
    for k, spec in enumerate(specs):
        parts, weights = [], []
        for sign in (1, -1):
            frame = lath_frame(spec["direction"], spec["dip"], sign, axis)
            c = np.asarray(lath.matrix("elastic", matrix_to_euler(frame[None])[0]), dtype=float)
            g = spec["lath_organic"][sign]
            if g > 0:
                if c_org is None:
                    raise ValueError("laminate_stiffness: the organic matter between the laths "
                                     "needs its material (organic)")  # fmt: skip
                c = laminate_stiffness([c, c_org], [1.0 - g, g], frame[1])
            lamellae[(k, sign)] = c
            parts.append(c)
            weights.append(spec["lamellae"][sign])
        if spec["organic"] > 0:
            if c_org is None:
                raise ValueError("laminate_stiffness: the organic matter between the lamellae "
                                 "needs its material (organic)")  # fmt: skip
            parts.append(c_org)
            weights.append(spec["organic"])
        normal = lath_frame(spec["direction"], spec["dip"], 1, axis)[0]
        layers.append(laminate_stiffness(parts, weights, normal))
    shell = laminate_stiffness(layers, [s["weight"] for s in specs], np.eye(3)[int(axis)])
    return {"shell": shell, "layers": layers, "lamellae": lamellae}


# ----------------------------------------------------------------------------------------
# Sequences of thicknesses


def _draws(dist: Distribution, rng, least: float, n: int = 1) -> np.ndarray:
    """``n`` thicknesses of ``dist`` at least ``least`` (rejection)."""
    out = np.empty(n)
    for i in range(n):
        for _ in range(_MAX_REJECTIONS):
            x = float(dist.sample(rng, 1)[0])
            if x >= least:
                out[i] = x
                break
        else:
            raise ValueError(
                f"thicknesses: the distribution rarely exceeds {least:g}, the thickness of the "
                "organic matter they hold (with the irregularity)"
            )
    return out


def _periodic_sequence(dist: Distribution, rng, length: float, least: float, even: bool):
    """Thicknesses that fill ``length`` exactly: draws whose total is the closest to it (an
    even number of them with ``even``), the excess of each over ``least`` scaled by a common
    factor."""
    t = list(_draws(dist, rng, least, 2 if even else 1))
    while sum(t) < length:
        t.extend(_draws(dist, rng, least, 2 if even else 1))
    step = 2 if even else 1
    sums = np.cumsum(t)
    hi = len(t)
    lo = hi - step
    n = hi
    if lo >= step and abs(sums[lo - 1] - length) <= abs(sums[hi - 1] - length):
        n = lo
    t = np.asarray(t[:n])
    room = length - n * least
    if room <= 0.0:
        raise ValueError(
            f"the box ({length:g} long) is too small for {n} thicknesses of at least {least:g}"
        )
    excess = t.sum() - n * least
    if not excess > 0.0:  # all at the least: equal thicknesses
        return np.full(n, length / n)
    return least + (t - least) * room / excess


def _renewal(dist: Distribution, rng, lower: float, upper: float, least: float) -> np.ndarray:
    """Boundaries of a stationary sequence of thicknesses over ``[lower, upper]``, with one
    whole thickness beyond each end: the first boundary and the second below ``lower``, the
    last two above ``upper``."""
    for _ in range(_MAX_REJECTIONS):
        first = _size_biased(dist, rng)
        if first >= least:
            break
    else:
        raise ValueError(f"thicknesses: the distribution rarely exceeds {least:g}")
    start = lower - first * (1.0 - rng.random())
    cuts = [start - float(_draws(dist, rng, least)[0]), start, start + first]
    while cuts[-2] <= upper:
        cuts.append(cuts[-1] + float(_draws(dist, rng, least)[0]))
    return np.asarray(cuts)


def _organic_cdf(cuts: np.ndarray, h: float, q: np.ndarray) -> np.ndarray:
    """``G(q)``: the length of the organic matter of thickness ``h`` centred on ``cuts``
    below ``q``."""
    x = np.asarray(q, dtype=float)[..., None] - (cuts - 0.5 * h)
    return np.clip(x, 0.0, h).sum(axis=-1)


def _organic_cdf2(cuts: np.ndarray, h: float, q) -> np.ndarray:
    """The primitive of :func:`_organic_cdf`."""
    x = np.asarray(q, dtype=float)[..., None] - (cuts - 0.5 * h)
    inside = 0.5 * np.clip(x, 0.0, h) ** 2
    beyond = h * np.clip(x - h, 0.0, None)
    return (inside + beyond).sum(axis=-1)


# ----------------------------------------------------------------------------------------
# Realizations


@dataclass
class _Layer:
    """A macrolayer: its lamellae run along the axis ``ae`` of the box (``e``), their
    boundaries ``cuts`` along the axis ``an`` (``n``), the lamella ``j`` between ``cuts[j]``
    and ``cuts[j + 1]`` (``period`` along ``n`` in a periodic box: ``cuts[-1] = cuts[0] +
    period``), its laths of sign ``sign (-1)^j``; ``amplitudes``, ``coefficients`` and
    ``phases`` the undulations of the boundaries (one row per boundary), of angular
    frequency ``omega`` (the harmonics ``h omega``); ``laths[j]`` the boundaries of the laths
    of the lamella ``j`` along ``b_j`` (``lath_period`` in a periodic box)."""

    direction: int
    z0: float
    z1: float
    dip: float
    sign: int
    cuts: np.ndarray
    period: float | None
    amplitudes: np.ndarray
    coefficients: np.ndarray
    phases: np.ndarray
    omega: float
    laths: list | None
    lath_period: float | None
    #: the axes of the box along ``e`` and ``n``, and the sorted boundaries of the laths of
    #: all the lamellae (set by the structure)
    ae: int = field(default=0, init=False)
    an: int = field(default=1, init=False)
    key: float = field(default=0.0, init=False)
    flat: np.ndarray | None = field(default=None, init=False)
    flat_starts: np.ndarray | None = field(default=None, init=False)

    def to_dict(self) -> dict:
        return {
            "direction": self.direction,
            "z0": self.z0,
            "z1": self.z1,
            "dip": self.dip,
            "sign": self.sign,
            "cuts": self.cuts.tolist(),
            "period": self.period,
            "amplitudes": self.amplitudes.tolist(),
            "coefficients": self.coefficients.tolist(),
            "phases": self.phases.tolist(),
            "omega": self.omega,
            "laths": None if self.laths is None else [q.tolist() for q in self.laths],
            "lath_period": self.lath_period,
        }

    @classmethod
    def from_dict(cls, d: dict) -> _Layer:
        n = len(d["cuts"])
        flat = np.zeros((n, HARMONICS))
        coefficients = np.asarray(d.get("coefficients", flat), dtype=float).reshape(n, -1)
        phases = np.asarray(d.get("phases", flat), dtype=float).reshape(n, -1)
        laths = d.get("laths")
        return cls(
            direction=_direction(d["direction"]),
            z0=float(d["z0"]),
            z1=float(d["z1"]),
            dip=float(d["dip"]),
            sign=1 if int(d["sign"]) > 0 else -1,
            cuts=np.asarray(d["cuts"], dtype=float),
            period=None if d.get("period") is None else float(d["period"]),
            amplitudes=np.asarray(d.get("amplitudes", np.zeros(n)), dtype=float),
            coefficients=coefficients,
            phases=phases,
            omega=float(d.get("omega", 0.0)),
            laths=None if laths is None else [np.asarray(q, dtype=float) for q in laths],
            lath_period=None if d.get("lath_period") is None else float(d["lath_period"]),
        )

    @property
    def n_lamellae(self) -> int:
        return len(self.cuts) - 1

    @property
    def irregular(self) -> bool:
        return bool(np.any(self.amplitudes > 0.0))

    def shift(self, i: np.ndarray, z: np.ndarray) -> np.ndarray:
        """The displacements along ``n`` of the boundaries ``i`` at the heights ``z``
        (from the lower face of the layer)."""
        if not self.irregular:
            return np.zeros(len(z))
        h = np.arange(1, HARMONICS + 1)
        waves = np.sin(self.omega * z[:, None] * h + self.phases[i])
        return self.amplitudes[i] * np.sum(self.coefficients[i] * waves, axis=1)

    def slope(self) -> float:
        """A bound of the slope of the boundaries along the axis."""
        if not self.irregular:
            return 0.0
        return float(self.amplitudes.max() * self.omega * HARMONICS)


@register_kind
class CrossedLamellarStructure(Microstructure):
    """Macrolayers of first-order lamellae along ``axis`` (:class:`CrossedLamellar`):
    ``layers`` (mappings of :class:`_Layer`), ``interface`` the organic matter between the
    lamellae and ``lath_interface`` between the laths.

    Labels: the laths of each lamella of each layer, in this order (the lamellae when the
    laths are not resolved); ``orientations`` holds the Bunge angles (degrees) of their
    frames (:func:`lath_frame`), ``lath_directions`` the axes of their laths,
    ``label_layers`` their layers and ``label_signs`` the signs of their dips."""

    kind = "crossed_lamellar"
    pointwise = True
    has_labels = True

    def __init__(self, domain, axis, layers, interface=0.0, lath_interface=0.0, **kwargs):
        super().__init__(domain, **kwargs)
        self.axis = int(axis)
        self.layers = [x if isinstance(x, _Layer) else _Layer.from_dict(x) for x in layers]
        self.interface = float(interface)
        self.lath_interface = float(lath_interface)
        self._setup()

    def _setup(self) -> None:
        d = self.domain
        u, v = plane_axes(self.axis)
        self._heights = np.array([layer.z0 for layer in self.layers] + [self.layers[-1].z1])
        self._resolved = self.layers[0].laths is not None
        offsets, frames, layer_of, signs = [0], [], [], []
        self._lath_starts = []
        for k, layer in enumerate(self.layers):
            layer.ae, layer.an = (u, v) if layer.direction == 0 else (v, u)
            nl = layer.n_lamellae
            if self._resolved:
                # the boundaries of the laths of all the lamellae in one sorted array, those
                # of the lamella j shifted by j key (searched at q + j key)
                counts = np.array([len(q) - 1 for q in layer.laths], dtype=np.int64)
                self._lath_starts.append(np.concatenate([[0], np.cumsum(counts)]))
                lamella = np.repeat(np.arange(nl), counts)
                flat = np.concatenate(layer.laths)
                layer.key = 4.0 * (float(np.max(np.abs(flat))) + 1.0)
                layer.flat = flat + np.repeat(np.arange(nl), counts + 1) * layer.key
                layer.flat_starts = np.concatenate([[0], np.cumsum(counts + 1)])[:-1]
            else:
                lamella = np.arange(nl)
            s = layer.sign * (1 - 2 * (lamella % 2))
            plus = lath_frame(layer.direction, layer.dip, 1, self.axis)
            minus = lath_frame(layer.direction, layer.dip, -1, self.axis)
            frames.append(np.where((s > 0)[:, None, None], plus, minus))
            layer_of.append(np.full(len(s), k))
            signs.append(s)
            offsets.append(offsets[-1] + len(s))
        self._offsets = np.asarray(offsets)
        self.n_labels = int(offsets[-1])
        rows = np.concatenate(frames) if frames else np.zeros((0, 3, 3))
        self.orientations = matrix_to_euler(rows) if self.n_labels else np.zeros((0, 3))
        self.lath_directions = rows[:, 2, :]
        self.label_layers = np.concatenate(layer_of).astype(np.int32)
        self.label_signs = np.concatenate(signs).astype(np.int8)
        self.lipschitz = math.sqrt(1.0 + max(layer.slope() for layer in self.layers) ** 2)
        self._lower = np.asarray(d.lower, dtype=float)
        self._lengths = np.asarray(d.lengths, dtype=float)

    # -- point queries ---------------------------------------------------------------------

    def _locate(self, points) -> dict:
        """For each point: its ``layer``, ``lamella``, ``sign``, the distance ``d1`` along
        ``n`` to the nearer boundary of its lamella, its ``lath`` and the distance ``d2``
        along ``b`` to the nearer boundary of its lath (inf without laths), its ``label``."""
        p = np.array(points, dtype=float).reshape(-1, 3)
        if self.domain.periodic:
            p = self._lower + np.mod(p - self._lower, self._lengths)
        n = len(p)
        layer = np.searchsorted(self._heights, p[:, self.axis], side="right") - 1
        out = {
            "layer": np.clip(layer, 0, len(self.layers) - 1),
            "lamella": np.zeros(n, dtype=np.int64),
            "sign": np.zeros(n, dtype=np.int8),
            "d1": np.zeros(n),
            "lath": np.full(n, -1, dtype=np.int64),
            "d2": np.full(n, np.inf),
            "label": np.zeros(n, dtype=np.int64),
        }
        for k in range(len(self.layers)):
            sel = np.nonzero(out["layer"] == k)[0]
            if sel.size:
                self._locate_in(k, p[sel], sel, out)
        return out

    def _locate_in(self, k: int, p: np.ndarray, sel: np.ndarray, out: dict) -> None:
        layer = self.layers[k]
        cuts, period = layer.cuts, layer.period
        nl = layer.n_lamellae
        r = p[:, layer.an].copy()
        z = p[:, self.axis] - layer.z0
        if period is not None:
            r = cuts[0] + np.mod(r - cuts[0], period)
        j = np.clip(np.searchsorted(cuts, r, side="right") - 1, 0, nl - 1)
        lo = cuts[j] + layer.shift(j, z)
        hi = cuts[j + 1] + layer.shift(j + 1, z)
        if layer.irregular:
            down, up = r < lo, r >= hi
            j[down] -= 1
            j[up] += 1
            if period is not None:
                r[down & (j < 0)] += period
                r[up & (j >= nl)] -= period
                j = np.mod(j, nl)
            moved = down | up
            j = np.clip(j, 0, nl - 1)
            lo[moved] = cuts[j[moved]] + layer.shift(j[moved], z[moved])
            hi[moved] = cuts[j[moved] + 1] + layer.shift(j[moved] + 1, z[moved])
        sign = layer.sign * (1 - 2 * (j % 2))
        out["lamella"][sel] = j
        out["sign"][sel] = sign
        out["d1"][sel] = np.maximum(np.minimum(r - lo, hi - r), 0.0)
        if not self._resolved:
            out["label"][sel] = self._offsets[k] + j
            return
        phi = math.radians(layer.dip)
        te = p[:, layer.ae] - self._lower[layer.ae]
        q = -sign * math.sin(phi) * te + math.cos(phi) * z
        first = layer.flat[layer.flat_starts[j]] - j * layer.key
        if layer.lath_period is not None:
            q = first + np.mod(q - first, layer.lath_period)
        idx = np.searchsorted(layer.flat, q + j * layer.key, side="right") - 1
        starts = self._lath_starts[k]
        count = starts[j + 1] - starts[j]
        m = np.clip(idx - layer.flat_starts[j], 0, count - 1)
        below = layer.flat[layer.flat_starts[j] + m] - j * layer.key
        above = layer.flat[layer.flat_starts[j] + m + 1] - j * layer.key
        out["lath"][sel] = m
        out["d2"][sel] = np.maximum(np.minimum(q - below, above - q), 0.0)
        out["label"][sel] = self._offsets[k] + starts[j] + m

    def _phase_of(self, loc: dict) -> np.ndarray:
        organic = np.zeros(len(loc["d1"]), dtype=bool)
        if self.interface > 0.0:
            organic |= loc["d1"] < 0.5 * self.interface
        if self.lath_interface > 0.0:
            organic |= loc["d2"] < 0.5 * self.lath_interface
        mineral = np.where(loc["sign"] > 0, PLUS, MINUS).astype(np.uint8)
        return np.where(organic, np.uint8(ORGANIC), mineral)

    def phases_at(self, points) -> np.ndarray:
        """The phases of points (uint8)."""
        return self._phase_of(self._locate(points))

    @property
    def label_phases(self) -> np.ndarray:
        """The phase of each label: that of its sign (the organic matter around it aside)."""
        return np.where(self.label_signs > 0, PLUS, MINUS).astype(np.uint8)

    def labels_at(self, points) -> np.ndarray:
        """The labels of points (their laths, or their lamellae)."""
        return self._locate(points)["label"]

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == PLUS

    def implicit_phases(self) -> list[int]:
        if self.interface > 0.0 or self.lath_interface > 0.0:
            return [ORGANIC, PLUS, MINUS]
        return [PLUS, MINUS]

    def _functions(self, loc: dict) -> dict[int, np.ndarray]:
        """The implicit functions of the phases (negative inside): distances along ``n``
        to the organic matter between the lamellae and along ``b`` to that between the
        laths; across the boundary of a lamella, the distance to the lamellae of the other
        sign (a bound of the distance below)."""
        h1, h2 = self.interface, self.lath_interface
        d1, d2 = loc["d1"], loc["d2"]
        own = -(d1 - 0.5 * h1) if h1 > 0.0 else -d1
        organic = d1 - 0.5 * h1 if h1 > 0.0 else np.full(len(d1), np.inf)
        if h2 > 0.0:
            own = np.maximum(own, -(d2 - 0.5 * h2))
            organic = np.minimum(organic, d2 - 0.5 * h2)
        other = d1 + 0.5 * h1
        plus = loc["sign"] > 0
        out = {PLUS: np.where(plus, own, other), MINUS: np.where(plus, other, own)}
        if h1 > 0.0 or h2 > 0.0:
            out[ORGANIC] = organic
        return out

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the phases at points (see :meth:`_functions`), clipped
        to ``[-reach, reach]``."""
        values = self._functions(self._locate(points))
        return {k: np.clip(f, -reach, reach) for k, f in values.items()}

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The implicit function of phase 1 (the lamellae of laths dipping by ``+dip``)."""
        return self.phase_level_sets_at(points, reach)[PLUS]

    # -- grids -----------------------------------------------------------------------------

    def _on_grid(self, grid: Grid, what: str, phase: int | None = None) -> np.ndarray:
        """``phase``, ``label`` or the ``function`` of a phase at the centres of a grid."""
        shape = tuple(int(s) for s in grid.shape)
        centres = [grid.centers(a) for a in range(3)]
        n = int(np.prod(shape))
        dtype = {"phase": np.uint8, "label": np.int32, "function": np.float32}[what]
        out = np.empty(n, dtype=dtype)
        for start in range(0, n, _CHUNK):
            stop = min(n, start + _CHUNK)
            i, j, k = np.unravel_index(np.arange(start, stop), shape)
            loc = self._locate(np.column_stack([centres[0][i], centres[1][j], centres[2][k]]))
            if what == "phase":
                out[start:stop] = self._phase_of(loc)
            elif what == "label":
                out[start:stop] = loc["label"]
            else:
                out[start:stop] = self._functions(loc)[phase]
        return out.reshape(shape)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._on_grid(grid, "phase")
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(int(n) * ss for n in grid.shape))
        ph = (self._on_grid(fine, "phase") == PLUS).astype(np.float32)
        nx, ny, nz = (int(n) for n in grid.shape)
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the labels (int32): the laths, or the lamellae."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._on_grid(grid, "label")
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The function of a phase at the centres of the voxels of a grid (see
        :meth:`phase_level_sets_at`)."""
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._on_grid(grid, "function", phase)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The function of phase 1 on a grid."""
        return self.phase_level_set(PLUS, shape, voxel_size=voxel_size, grid=grid)

    # -- exact measures --------------------------------------------------------------------

    def _volumes(self, k: int) -> dict:
        """The volumes of the layer ``k`` in the box: its organic matter between the
        lamellae (``organic``), its lamellae of each sign without it (``lamellae``, the
        organic matter between their laths included) and that organic matter
        (``lath_organic``)."""
        layer = self.layers[k]
        h1, h2 = self.interface, self.lath_interface
        lo, hi = self._lower[layer.an], self._lower[layer.an] + self._lengths[layer.an]
        le = float(self._lengths[layer.ae])
        height = layer.z1 - layer.z0
        phi = math.radians(layer.dip)
        alpha_abs, beta = math.sin(phi), math.cos(phi)
        organic = 0.0
        cores = {1: 0.0, -1: 0.0}
        laths = {1: 0.0, -1: 0.0}
        periodic = layer.period is not None
        if not periodic and layer.irregular:
            x, w = _GAUSS
            edges = np.linspace(0.0, height, _PANELS + 1)
            mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
            zq = (mid[:, None] + half[:, None] * x[None, :]).ravel()
            wq = (half[:, None] * w[None, :]).ravel()
        for j in range(layer.n_lamellae):
            sign = layer.sign * (1 - 2 * (j % 2))
            alpha = -sign * alpha_abs
            q_cuts = None if layer.laths is None else layer.laths[j]
            if periodic:
                width = layer.cuts[j + 1] - layer.cuts[j]
                core = (width - h1) * le * height
                organic += h1 * le * height
                cores[sign] += core
                if q_cuts is not None and h2 > 0.0:
                    laths[sign] += core * (len(q_cuts) - 1) * h2 / layer.lath_period
                continue
            if not layer.irregular:
                a, b = layer.cuts[j], layer.cuts[j + 1]
                extent = max(0.0, min(b, hi) - max(a, lo))
                width = max(0.0, min(b - 0.5 * h1, hi) - max(a + 0.5 * h1, lo))
                organic += (extent - width) * le * height
                cores[sign] += width * le * height
                if q_cuts is not None and h2 > 0.0 and width > 0.0:
                    g2 = _organic_cdf2(
                        q_cuts,
                        h2,
                        np.array([alpha * le + beta * height, alpha * le, beta * height, 0.0]),
                    )
                    laths[sign] += width * (g2[0] - g2[1] - g2[2] + g2[3]) / (alpha * beta)
                continue
            jj = np.full(len(zq), j)
            a = layer.cuts[j] + layer.shift(jj, zq)
            b = layer.cuts[j + 1] + layer.shift(jj + 1, zq)
            extent = np.clip(np.minimum(b, hi) - np.maximum(a, lo), 0.0, None)
            width = np.clip(np.minimum(b - 0.5 * h1, hi) - np.maximum(a + 0.5 * h1, lo), 0.0,
                            None)  # fmt: skip
            organic += float(np.sum(wq * (extent - width))) * le
            cores[sign] += float(np.sum(wq * width)) * le
            if q_cuts is not None and h2 > 0.0:
                g = (_organic_cdf(q_cuts, h2, alpha * le + beta * zq)
                     - _organic_cdf(q_cuts, h2, beta * zq)) / alpha  # fmt: skip
                laths[sign] += float(np.sum(wq * width * g))
        return {
            "organic": organic,
            "lamellae": cores,
            "lath_organic": laths,
            "volume": float(np.prod(self._lengths)) * height / self._lengths[self.axis],
        }

    def phase_fractions(self) -> dict[int, float]:
        """Volume fractions of the phases, exact (in a box that is not periodic, irregular
        lamellae to a Gauss quadrature along the axis)."""
        total = float(np.prod(self._lengths))
        out = {ORGANIC: 0.0, PLUS: 0.0, MINUS: 0.0}
        for k in range(len(self.layers)):
            v = self._volumes(k)
            out[ORGANIC] += v["organic"] + v["lath_organic"][1] + v["lath_organic"][-1]
            out[PLUS] += v["lamellae"][1] - v["lath_organic"][1]
            out[MINUS] += v["lamellae"][-1] - v["lath_organic"][-1]
        return {p: float(out[p] / total) for p in self.implicit_phases()}

    def laminate_stiffness(self, lath, organic=None) -> dict:
        """The stiffness of the realization as a laminate of laminates (see the module):
        ``lath`` the material of the laths (:class:`~morphogen.homogenization.Material`, its
        axis 3 along them, its axis 1 across the first-order lamella), ``organic`` that of
        the organic matter; the fractions of the realization. ``shell``: the stiffness (6 x
        6, Voigt) of the whole; ``layers``: that of each macrolayer; ``lamellae``: that of
        the lamellae of each layer and sign, ``(k, s)``."""
        specs = []
        for k, layer in enumerate(self.layers):
            v = self._volumes(k)
            specs.append({
                "direction": layer.direction,
                "dip": layer.dip,
                "weight": layer.z1 - layer.z0,
                "organic": v["organic"] / v["volume"],
                "lamellae": {s: v["lamellae"][s] / v["volume"] for s in (1, -1)},
                "lath_organic": {s: v["lath_organic"][s] / v["lamellae"][s]
                                 if v["lamellae"][s] > 0.0 else 0.0 for s in (1, -1)},
            })  # fmt: skip
        return _stack_stiffness(lath, organic, self.axis, specs)

    def statistics(self) -> dict:
        """The realization layer by layer: ``direction``, ``dip``, the number of lamellae
        that meet the box, the mean and coefficient of variation of their thicknesses (along
        ``n``, without the undulation), the fraction of the lamellae of laths dipping by
        ``+dip`` (``plus_fraction``, by volume) and, with the laths, their number, mean and
        coefficient of variation; ``crossing_angle``: the angles at which the laths of
        neighbouring lamellae cross (degrees)."""
        layers = []
        for k, layer in enumerate(self.layers):
            lo = self._lower[layer.an]
            hi = lo + self._lengths[layer.an]
            t = np.diff(layer.cuts)
            keep = np.ones(len(t), dtype=bool)
            if layer.period is None:
                keep = (layer.cuts[1:] > lo) & (layer.cuts[:-1] < hi)
            v = self._volumes(k)
            mineral = v["lamellae"][1] + v["lamellae"][-1]
            entry = {
                "direction": layer.direction,
                "dip": layer.dip,
                "n_lamellae": int(keep.sum()),
                "thickness_mean": float(t[keep].mean()),
                "thickness_cv": float(t[keep].std() / t[keep].mean()),
                "plus_fraction": float(v["lamellae"][1] / mineral) if mineral > 0 else 0.5,
            }
            if layer.laths is not None:
                lt = np.concatenate([np.diff(q) for q, ok in zip(layer.laths, keep, strict=True)
                                     if ok])  # fmt: skip
                entry.update({"n_laths": len(lt), "lath_thickness_mean": float(lt.mean()),
                              "lath_thickness_cv": float(lt.std() / lt.mean())})  # fmt: skip
            layers.append(entry)
        angles = sorted({round(_crossing(x.dip), 9) for x in self.layers})
        return {"layers": layers, "crossing_angle": angles[0] if len(angles) == 1 else angles}

    # -- description -----------------------------------------------------------------------

    def summary(self) -> dict:
        out = {
            "n_layers": len(self.layers),
            "n_lamellae": int(sum(x["n_lamellae"] for x in self.statistics()["layers"])),
            "n_labels": self.n_labels,
        }
        return out

    def _geometry(self) -> dict:
        return {
            "axis": self.axis,
            "interface": self.interface,
            "lath_interface": self.lath_interface,
            "layers": [layer.to_dict() for layer in self.layers],
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(
            domain,
            geometry["axis"],
            geometry["layers"],
            geometry.get("interface", 0.0),
            geometry.get("lath_interface", 0.0),
            **kwargs,
        )


def _crossing(dip: float) -> float:
    """The acute angle (degrees) between the laths of neighbouring lamellae."""
    angle = 2.0 * float(dip)
    return angle if angle <= 90.0 else 180.0 - angle


# ----------------------------------------------------------------------------------------
# Model


@register
@dataclass(frozen=True)
class CrossedLamellar(Model):
    """Crossed-lamellar structure of mollusc shells: macrolayers of first-order lamellae
    whose laths dip in opposite directions from one lamella to the next (the conch,
    Li et al. 2017; Meyers et al. 2008)."""

    name = "crossed_lamellar"
    family = "Bio-inspired structures"
    phases: ClassVar[dict[int, str]] = {ORGANIC: "organic matrix", PLUS: "laths dipping +",
                                        MINUS: "laths dipping -"}  # fmt: skip
    count_label = "lamellae"
    has_level_set: ClassVar[bool] = False

    lamella_thickness: Distribution = param(
        doc="Thickness of the first-order lamellae (across them, in the plane of the shell)",
        kind="distribution",
        unit="length",
    )
    layers: tuple[float, ...] = param(
        (0.0, 90.0, 0.0),
        doc="Direction of the first-order lamellae of each macrolayer, from the lower face "
        "up (degrees from the first axis of the plane of the shell: 0 or 90)",
        kind="floats",
    )
    layer_fractions: tuple[float, ...] | None = param(
        None,
        doc="Thicknesses of the macrolayers, as fractions of the box along the axis (equal "
        "by default)",
        kind="floats",
    )
    dip: float = param(
        45.0,
        doc="Angle of the laths with the plane of the shell, in the plane of their lamella "
        "(between 0 and 90); its sign alternates from one first-order lamella to the next",
        unit="deg",
    )
    lath_thickness: Distribution | None = param(
        None,
        doc="Thickness of the second-order lamellae (the laths, across them in the plane of "
        "their lamella); none: the laths are not resolved",
        kind="distribution",
        unit="length",
    )
    interface_thickness: float = param(
        0.0, doc="Organic matter between the first-order lamellae (phase 0)", unit="length"
    )
    lath_interface: float = param(
        0.0, doc="Organic matter between the laths (phase 0)", unit="length"
    )
    irregularity: float = param(
        0.0,
        doc="Undulation of the boundaries of the first-order lamellae along the axis, as a "
        "fraction of the thinner of their two lamellae (below 1)",
        kind="fraction",
    )
    wavelength: float | None = param(
        None,
        doc="Period of the undulation along the axis (default: the thickness of the macrolayer)",
        unit="length",
    )
    axis: int = param(2, doc="Normal of the shell (0: x, 1: y, 2: z)", kind="int")

    def _validate(self) -> None:
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if not self.layers:
            raise ValueError("layers: the direction of the lamellae of at least one macrolayer")
        object.__setattr__(self, "layers", tuple(float(_direction(x)) for x in self.layers))
        if self.layer_fractions is not None:
            if len(self.layer_fractions) != len(self.layers):
                raise ValueError("layer_fractions: one fraction per macrolayer")
            if not all(f > 0.0 for f in self.layer_fractions):
                raise ValueError("layer_fractions: positive fractions")
        if not 0.0 < self.dip < 90.0:
            raise ValueError(f"dip: between 0 and 90 degrees, got {self.dip!r}")
        if self.interface_thickness < 0.0 or self.lath_interface < 0.0:
            raise ValueError("interface_thickness, lath_interface: nonnegative thicknesses")
        if self.lath_interface > 0.0 and self.lath_thickness is None:
            raise ValueError("lath_interface: the laths need their thickness (lath_thickness)")
        if not 0.0 <= self.irregularity < 1.0:
            raise ValueError(f"irregularity: in [0, 1), got {self.irregularity!r}")
        if self.wavelength is not None and not self.wavelength > 0.0:
            raise ValueError("wavelength: a positive period")
        least = self._least_lamella()
        if self.lamella_thickness.upper() < least:
            raise ValueError(
                "lamella_thickness: thinner than the organic matter between the lamellae "
                f"allows ({least:g}, with the irregularity)"
            )
        if self.lath_thickness is not None and self.lath_thickness.upper() < self.lath_interface:
            raise ValueError("lath_thickness: thinner than the organic matter between the laths")

    def _least_lamella(self) -> float:
        return self.interface_thickness / (1.0 - self.irregularity)

    @property
    def layer_shares(self) -> np.ndarray:
        """The shares of the macrolayers in the thickness of the box (``layer_fractions``
        normalized; equal by default)."""
        f = np.ones(len(self.layers)) if self.layer_fractions is None else np.array(
            self.layer_fractions, dtype=float)  # fmt: skip
        return f / f.sum()

    def active_phases(self) -> dict[int, str]:
        out = {PLUS: self.phases[PLUS], MINUS: self.phases[MINUS]}
        if self.interface_thickness > 0.0 or self.lath_interface > 0.0:
            out = {ORGANIC: self.phases[ORGANIC], **out}
        return out

    @property
    def crossing_angle(self) -> float:
        """The acute angle (degrees) at which the laths of neighbouring lamellae cross."""
        return _crossing(self.dip)

    def _undulations(self, rng, cuts: np.ndarray, period: float | None) -> tuple:
        """Amplitudes, coefficients and phases of the undulations of the boundaries."""
        n = len(cuts)
        if not self.irregularity > 0.0:
            return np.zeros(n), np.zeros((n, HARMONICS)), np.zeros((n, HARMONICS))
        t = np.diff(cuts)
        if period is not None:  # the boundary 0 is the boundary n - 1 of the next period
            before, after = np.concatenate([[t[-1]], t]), np.concatenate([t, [t[0]]])
        else:
            before = np.concatenate([[t[0]], t])
            after = np.concatenate([t, [t[-1]]])
        amplitudes = 0.5 * self.irregularity * np.minimum(before, after)
        weights = rng.random((n, HARMONICS)) / np.arange(1, HARMONICS + 1)
        coefficients = weights / weights.sum(axis=1, keepdims=True)
        phases = rng.random((n, HARMONICS)) * 2.0 * math.pi
        if period is not None:
            amplitudes[-1], coefficients[-1], phases[-1] = (amplitudes[0], coefficients[0],
                                                            phases[0])  # fmt: skip
        return amplitudes, coefficients, phases

    def _dip_of_single_layer(self, length_e: float, height: float) -> tuple[float, float]:
        """The dip closest to :attr:`dip` at which the laths of a single macrolayer repeat
        along the axis of a periodic box too, and the period of their sequence along
        ``b``: ``tan(dip) = p H / (q L_e)``, the period ``sin(dip) L_e / p`` holding
        :data:`LATHS_PER_PERIOD` mean laths at least (``p = q = 1`` in a smaller box)."""
        mean = self.lath_thickness.mean()
        target = math.radians(self.dip)
        angle = math.atan2(height, length_e)
        best = ((abs(angle - target), 1), angle, math.sin(angle) * length_e)
        for p in range(1, int(length_e / mean) + 1):
            for q in range(1, int(height / mean) + 1):
                angle = math.atan2(p * height, q * length_e)
                period = math.sin(angle) * length_e / p
                key = (abs(angle - target), p)
                if period >= LATHS_PER_PERIOD * mean and key < best[0]:
                    best = (key, angle, period)
        return math.degrees(best[1]), best[2]

    def generate(self, domain: Domain, seed: SeedLike = None) -> CrossedLamellarStructure:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        a = self.axis
        u, v = plane_axes(a)
        lower = np.asarray(domain.lower, dtype=float)
        lengths = np.asarray(domain.lengths, dtype=float)
        periodic = bool(domain.periodic)
        heights = lower[a] + lengths[a] * np.concatenate([[0.0], np.cumsum(self.layer_shares)])
        heights[-1] = lower[a] + lengths[a]
        least = self._least_lamella()
        layers = []
        for k, direction in enumerate(self.layers):
            direction = _direction(direction)
            ae, an = (u, v) if direction == 0 else (v, u)
            z0, z1 = float(heights[k]), float(heights[k + 1])
            height = z1 - z0
            if periodic:
                t = _periodic_sequence(self.lamella_thickness, rng, lengths[an], least, True)
                start = lower[an] + rng.random() * lengths[an]
                cuts = start + np.concatenate([[0.0], np.cumsum(t)])
                cuts[-1] = start + lengths[an]
                period = float(lengths[an])
            else:
                cuts = _renewal(self.lamella_thickness, rng, lower[an], lower[an] + lengths[an],
                                least)  # fmt: skip
                period = None
            sign = 1 if rng.random() < 0.5 else -1
            amplitudes, coefficients, phases = self._undulations(rng, cuts, period)
            wave = height if self.wavelength is None else float(self.wavelength)
            omega = 2.0 * math.pi * max(1, round(height / wave)) / height
            dip = float(self.dip)
            laths, lath_period = None, None
            if self.lath_thickness is not None:
                le = float(lengths[ae])
                phi = math.radians(dip)
                if periodic:
                    lath_period = math.sin(phi) * le
                    if len(self.layers) == 1:
                        dip, lath_period = self._dip_of_single_layer(le, height)
                laths = []
                for j in range(len(cuts) - 1):
                    s = sign * (1 - 2 * (j % 2))
                    if periodic:
                        lt = _periodic_sequence(self.lath_thickness, rng, lath_period,
                                                self.lath_interface, False)  # fmt: skip
                        q0 = rng.random() * lath_period
                        q = q0 + np.concatenate([[0.0], np.cumsum(lt)])
                        q[-1] = q0 + lath_period
                    else:
                        # q = -s sin(dip) t_e + cos(dip) z over the face of the layer
                        sp, cp = math.sin(math.radians(dip)), math.cos(math.radians(dip))
                        q_lo = min(0.0, -s * sp * le)
                        q_hi = max(0.0, -s * sp * le) + cp * height
                        q = _renewal(self.lath_thickness, rng, q_lo, q_hi, self.lath_interface)
                    laths.append(q)
            layers.append(_Layer(direction, z0, z1, dip, sign, cuts, period, amplitudes,
                                 coefficients, phases, omega, laths, lath_period))  # fmt: skip
        return CrossedLamellarStructure(
            domain,
            a,
            layers,
            self.interface_thickness,
            self.lath_interface,
            model=self,
            seed=seed_info,
        )

    def expected_count(self, domain: Domain) -> float:
        """Mean number of first-order lamellae across the box, over the macrolayers."""
        u, v = plane_axes(self.axis)
        across = [domain.lengths[v] if _direction(d) == 0 else domain.lengths[u]
                  for d in self.layers]  # fmt: skip
        return float(sum(across)) / self.lamella_thickness.mean()

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """Expected fractions (the lamellae of the two signs equally), the crossing angle of
        the laths and the number of first-order lamellae per unit length across them (the
        thicknesses drawn above the organic matter they hold: the means of the
        distributions, nearly)."""
        f1 = self.interface_thickness / self.lamella_thickness.mean()
        f2 = 0.0
        if self.lath_thickness is not None:
            f2 = self.lath_interface / self.lath_thickness.mean()
        organic = f1 + (1.0 - f1) * f2
        return {
            "volume_fraction": 0.5 * (1.0 - organic),
            "organic_fraction": organic,
            "crossing_angle": self.crossing_angle,
            "lamella_density": 1.0 / self.lamella_thickness.mean(),
        }

    def laminate_stiffness(self, lath, organic=None) -> dict:
        """The expected stiffness as a laminate of laminates (see the module): the
        fractions of :meth:`theory`, the lamellae of the two signs equally;
        :meth:`CrossedLamellarStructure.laminate_stiffness` for its arguments and keys."""
        f1 = self.interface_thickness / self.lamella_thickness.mean()
        f2 = 0.0
        if self.lath_thickness is not None:
            f2 = self.lath_interface / self.lath_thickness.mean()
        specs = [{
            "direction": _direction(d),
            "dip": self.dip,
            "weight": float(w),
            "organic": f1,
            "lamellae": {1: 0.5 * (1.0 - f1), -1: 0.5 * (1.0 - f1)},
            "lath_organic": {1: f2, -1: f2},
        } for d, w in zip(self.layers, self.layer_shares, strict=True)]  # fmt: skip
        return _stack_stiffness(lath, organic, self.axis, specs)
