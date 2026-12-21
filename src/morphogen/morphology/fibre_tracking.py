"""Fibres tracked through a volume image, slice by slice, into chains of measured fibres
(Czabaj, Riccio & Whitacre 2014; Emerson et al. 2017): the centre line of each fibre, a
realization of them for the solvers, and the parameters of the model ``long_fibers`` (§95)
identified from them.

**The sections.** The image is cut by the planes of its voxels normal to ``axis`` (the
nominal direction of the fibres). The fibres are a phase of a phase image, or the voxels
of a grey image above a threshold (Otsu's by default). In each plane the 8-connected
sections, those that touch split by the watershed of their distance map
(:func:`morphogen.analysis.stereology.separate_sections`), give their centroids and areas.
Sections of fewer than ``min_pixels`` pixels are left out.

**The links.** Slice after slice, every fibre still open predicts its centre from its own
motion (its shift per slice over its last observations, up to five). Sections are linked
to fibres by the distance between their centroid and that prediction: the pairs closer
than ``max_shift`` (times the square root of the slices since the fibre was last seen) are
candidates, the cost of a pair the distance plus ``max_shift`` for every slice skipped, so
that continuing a fibre beats reviving one that paused. Of the one-to-one sets of the most
links, the one of least total cost is taken (Munkres' algorithm, as Czabaj et al. 2014 do;
``assignment="greedy"`` takes the pairs in the order of their costs). A section that holds
the predicted centres of two fibres or more, of at least 1.4 times the typical section
(the median of all the sections of the image), is fibres touching that the watershed left
as one: its pixels are shared among them, each to the nearest prediction. The centroids of
the sections of a grey image are those of its grey levels above the median of the matrix's
(the voxels below the threshold), over each section grown by a pixel, so that the partial
volumes of its edge count; its area is the sum of their fill, from 0 at that median to 1
at the median of the fibres' grey levels. A section linked to a fibre that is more than
1.4 times the typical section is one merged with a neighbour's that no prediction split:
its centroid is not the fibre's, so the centre line bridges it as a missed slice. A fibre
without a section stays open for ``max_gap`` slices, then ends; a section left over starts
a fibre. A fibre never branches, and has at most one section per slice: the centroids in
the order of the slices are its centre line, bridged straight across the slices it missed.

**A periodic cell.** :meth:`FibreTracks.periodic` makes the fibres a cell periodic along
the three axes of the image's box, for the periodic solvers: the sections cut by the frame
put back whole (the centre of a disc of the fibre's radius whose part inside has their
area), the fibres whose mean centre lies in the box kept (each once), the drift of each
fibre over the height taken off so that it closes on itself, and the overlaps on the torus
removed by the steps of ``long_fibers``.

**What they give.** :meth:`FibreTracks.structure` makes the fibres a realization of
morphoGen (:class:`~morphogen.models.union.PrimitiveUnion`), chains of spherocylinders
along their centre lines smoothed along the axis, of the equivalent radius of their
sections corrected for their tilt (a fibre tilted by ``t`` cuts a plane in an ellipse of
area ``pi r^2 / cos t``): it can be voxelized, meshed and homogenized as any other.
:meth:`FibreTracks.identify` measures the parameters of ``long_fibers``: the fraction and
radii of the fibres; the RMS angle of their smoothed centre lines to the axis (the
``misalignment``); the length ``l`` over which a fibre's displacement from its mean position
decorrelates along the axis, from ``rho(dz) = exp(-dz^2 / 2 l^2)`` (the ``waviness_length``);
and the distance ``l_t`` over which two fibres' displacements decorrelate across it, from
``rho(d) = exp(-d^2 / 2 l_t^2)`` (the ``transverse_correlation``).

Typical use::

    from morphogen.morphology.fibre_tracking import track_fibres

    tracks = track_fibres(scan, axis=2)          # a grey image: Otsu's threshold
    tracks.count, tracks.centreline(0)
    micro = tracks.structure()                   # the measured fibres, for the solvers
    found = tracks.identify()                    # misalignment, l, l_t, and a model
    found["model"].generate(domain, seed=1)      # more of the same, periodic
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, spatial

from morphogen.image import VoxelImage

#: The share of the median area of a slice above which a section may hold several fibres
MERGED_AREA = 1.4
#: The observations of a fibre over which its motion is taken to predict its centre
MEMORY = 5
_PLANE = np.ones((3, 3), dtype=bool)


@dataclass
class FibreTracks:
    """Fibres tracked through the slices normal to ``axis``: for each observation (a section
    of a fibre in a slice) its ``fibre``, its ``slice`` index and the ``centre`` (n x 2, in
    the axes of the plane, the other two in increasing order, physical) and ``area`` of its
    section; the ``spacing``, ``origin`` and ``shape`` of the image; the number of slices each
    fibre skipped (``gaps``); whether each section touches the frame of its slice
    (``cut``; merged sections included), and whether it was merged with a neighbour's and
    left whole (``merged``: more than 1.4 times the typical section of the image; its
    centroid is not the fibre's, and the centre line passes it by)."""

    axis: int
    fibre: np.ndarray
    slice: np.ndarray
    centre: np.ndarray
    area: np.ndarray
    spacing: tuple[float, float, float]
    origin: tuple[float, float, float]
    shape: tuple[int, int, int]
    gaps: np.ndarray = field(repr=False)
    cut: np.ndarray = field(repr=False, default=None)
    merged: np.ndarray = field(repr=False, default=None)

    def __post_init__(self) -> None:
        if self.cut is None:
            self.cut = np.zeros(len(self.fibre), dtype=bool)
        if self.merged is None:
            self.merged = np.zeros(len(self.fibre), dtype=bool)

    @property
    def count(self) -> int:
        return int(self.fibre.max()) + 1 if len(self.fibre) else 0

    @property
    def plane_axes(self) -> tuple[int, int]:
        return tuple(a for a in range(3) if a != self.axis)

    def _of(self, i: int, *, clean: bool = False) -> np.ndarray:
        idx = np.nonzero(self.fibre == i)[0]
        idx = idx[np.argsort(self.slice[idx])]
        if clean:
            kept = idx[~self.merged[idx]]
            if len(kept) >= 2 or (len(kept) and len(idx) == 1):
                return kept
        return idx

    def slices_of(self, i: int) -> np.ndarray:
        """The slices in which fibre ``i`` was seen."""
        return self.slice[self._of(i)]

    def whole(self) -> np.ndarray:
        """Whether each fibre stays clear of the frame: its centre line at least its
        equivalent radius (the median of its sections') and a pixel from the sides of the
        slices everywhere (a section merged with others that reach the frame does not
        count against it)."""
        u, v = self.plane_axes
        lo = np.array([self.origin[u], self.origin[v]])
        hi = lo + np.array([self.shape[u] * self.spacing[u], self.shape[v] * self.spacing[v]])
        pixel = max(self.spacing[u], self.spacing[v])
        out = np.zeros(self.count, dtype=bool)
        for i in range(self.count):
            idx = self._of(i, clean=True)
            reach = math.sqrt(float(np.median(self.area[idx])) / math.pi) + pixel
            c = self.centre[idx]
            out[i] = bool(np.all(c - lo >= reach) and np.all(hi - c >= reach))
        return out

    def span(self) -> np.ndarray:
        """The slices each fibre spans, its first to its last (gaps included)."""
        lo = np.full(self.count, np.iinfo(np.int64).max)
        hi = np.full(self.count, -1)
        np.minimum.at(lo, self.fibre, self.slice)
        np.maximum.at(hi, self.fibre, self.slice)
        return hi - lo + 1

    def _height(self, k) -> np.ndarray:
        a = self.axis
        return self.origin[a] + (np.asarray(k, float) + 0.5) * self.spacing[a]

    def centreline(self, i: int, *, smoothing: float = 0.0) -> np.ndarray:
        """The centre line of fibre ``i`` (m x 3, physical, one point per slice from its
        first to its last, those it missed interpolated), smoothed along the axis by a
        Gaussian of ``smoothing`` (a length; about its trend from end to end, mirrored at
        its ends)."""
        every = self._of(i)
        idx = self._of(i, clean=True)
        k = self.slice[idx]
        ks = np.arange(self.slice[every[0]], self.slice[every[-1]] + 1)
        c = np.stack([np.interp(ks, k, self.centre[idx, j]) for j in range(2)], axis=1)
        if smoothing > 0.0 and len(ks) > 1:
            s = float(smoothing) / self.spacing[self.axis]
            # about the line's own trend from end to end, so that the mirrored ends of a
            # tilted line do not fold
            trend = c[0] + np.outer(np.arange(len(ks)) / (len(ks) - 1), c[-1] - c[0])
            c = trend + ndimage.gaussian_filter1d(c - trend, s, axis=0, mode="mirror",
                                                  truncate=4.0)  # fmt: skip
        out = np.empty((len(ks), 3))
        out[:, self.axis] = self._height(ks)
        u, v = self.plane_axes
        out[:, u], out[:, v] = c[:, 0], c[:, 1]
        return out

    def radii(self) -> np.ndarray:
        """The equivalent radius of each fibre, ``sqrt(A cos t / pi)`` for the median area
        ``A`` of its sections (those clear of the frame, if any) and its mean tilt ``t`` to
        the axis."""
        out = np.zeros(self.count)
        for i in range(self.count):
            idx = self._of(i, clean=True)
            inside = idx[~self.cut[idx]]
            idx = inside if len(inside) else idx
            line = self.centreline(i)
            if len(line) > 1:
                d = np.diff(line, axis=0)
                cos = float(np.mean(np.abs(d[:, self.axis]) / np.linalg.norm(d, axis=1)))
            else:
                cos = 1.0
            out[i] = math.sqrt(float(np.median(self.area[idx])) * cos / math.pi)
        return out

    def angles(self, *, smoothing: float | None = None, min_slices: int = 2) -> np.ndarray:
        """The angles (degrees) to the axis of the segments joining the points of the
        centre lines smoothed by ``smoothing`` (by default the median radius of the fibres),
        of the fibres spanning at least ``min_slices`` slices."""
        s = self._smoothing(smoothing)
        out = []
        for i in np.nonzero(self.span() >= max(2, int(min_slices)))[0]:
            d = np.diff(self.centreline(int(i), smoothing=s), axis=0)
            out.append(np.degrees(np.arccos(np.abs(d[:, self.axis]) / np.linalg.norm(d, axis=1))))
        return np.concatenate(out) if out else np.zeros(0)

    def _smoothing(self, smoothing) -> float:
        if smoothing is not None:
            return float(smoothing)
        return float(np.median(np.sqrt(self.area / math.pi))) if len(self.area) else 0.0

    def structure(self, *, radius=None, smoothing: float | None = None,
                  min_slices: int = 2):  # fmt: skip
        """The fibres as a realization (:class:`~morphogen.models.union.PrimitiveUnion`) in
        the box of the image, not periodic: chains of spherocylinders through the points of
        their centre lines smoothed by ``smoothing`` (by default their median radius), of
        their own radii (:meth:`radii`) or ``radius``, for the fibres spanning at least
        ``min_slices`` slices."""
        from morphogen.domain import Domain
        from morphogen.models.union import PrimitiveUnion
        from morphogen.primitives import Segments

        s = self._smoothing(smoothing)
        radii = self.radii() if radius is None else np.full(self.count, float(radius))
        start, end, r = [], [], []
        for i in np.nonzero(self.span() >= max(2, int(min_slices)))[0]:
            line = self.centreline(int(i), smoothing=s)
            start.append(line[:-1])
            end.append(line[1:])
            r.append(np.full(len(line) - 1, radii[i]))
        size = np.asarray(self.shape, float) * np.asarray(self.spacing, float)
        domain = Domain(tuple(size), tuple(self.origin), periodic=False)
        if not start:
            return PrimitiveUnion(domain)
        segments = Segments(np.concatenate(start), np.concatenate(end), np.concatenate(r))
        micro = PrimitiveUnion(domain, segments=segments)
        micro.metadata["summary"] = {"fibres": len(start)}
        return micro

    def identify(self, *, smoothing: float | None = None, min_fraction: float = 0.8,
                 calibrate: bool = True, seed: int = 0) -> dict:  # fmt: skip
        """The parameters of ``long_fibers`` measured on the fibres that span at least
        ``min_fraction`` of the slices and stay clear of the frame (:meth:`whole`):

        * ``volume_fraction``: the area of all the sections over that of the slices;
        * ``radius`` and ``radius_sd``: the mean and spread of their :meth:`radii`;
        * ``waviness_length`` ``l``: the correlation along the axis of their displacements
          from their mean positions on their raw centre lines (``along``: lags and
          correlations), fitted by the Gaussian ``exp(-dz^2 / 2 l^2)`` of a stationary
          displacement from which the mean over the same slices was taken;
        * ``transverse_correlation`` ``l_t``: the correlations of the displacements of the
          pairs of fibres against the distance of their mean positions (``across``),
          fitted by ``exp(-d^2 / 2 l_t^2)``;
        * ``misalignment_smoothed``: the RMS angle (degrees) to the axis of their centre
          lines smoothed by ``smoothing`` (by default the median radius of the sections);
          ``misalignment``: the parameter of the model whose realization in a periodic box
          of the image's size, measured the same way on its exact centre lines, gives that
          angle (with ``calibrate``; drawn from ``seed``), or that angle itself;
        * ``mean_tilt``: the angle (degrees) of the mean direction of the fibres to the axis
          (the mean of their local slopes: their shifts over the slices they share), taken
          off before the rest is measured: the angles and the
          displacements are those about the mean direction, as Emerson et al. (2017) turn
          their scans onto it;
        * ``fibres``: the fibres used; ``model``: a :class:`~morphogen.models.long_fibers.
          LongFibers` of these values (monodisperse at the mean radius)."""
        from morphogen.models.long_fibers import LongFibers

        n_slices = self.shape[self.axis]
        keep = np.nonzero((self.span() >= max(4, int(min_fraction * n_slices)))
                          & self.whole())[0]  # fmt: skip
        if len(keep) < 2:
            raise ValueError("identify: fewer than two whole fibres span the slices")
        s = self._smoothing(smoothing)
        h = self.spacing[self.axis]
        u, v = self.plane_axes
        plane = self.spacing[u] * self.spacing[v] * self.shape[u] * self.shape[v]
        fraction = float(np.sum(self.area)) / (plane * n_slices)
        radii = self.radii()[keep]
        lines = {int(i): self.centreline(int(i)) for i in keep}
        first = max(self._height_index(line[0]) for line in lines.values())
        last = min(self._height_index(line[-1]) for line in lines.values())
        if last - first < 3:
            raise ValueError("identify: the fibres share fewer than four slices")
        raw = np.asarray([line[first - self._height_index(line[0]) :
                               last - self._height_index(line[0]) + 1][:, [u, v]]
                          for line in lines.values()])  # fmt: skip
        # the mean direction of the fibres brought onto the axis (a shear of the plane along
        # it, a rotation to second order in the tilt): the mean of their local slopes, their
        # shift from the first shared slice to the last over the height between
        z = (np.arange(raw.shape[1]) - 0.5 * (raw.shape[1] - 1)) * h
        tilt = np.mean(raw[:, -1] - raw[:, 0], axis=0) / (z[-1] - z[0])
        raw = raw - z[None, :, None] * tilt[None, None, :]
        stats = _waviness(raw, h)
        angles = []
        for i in keep:
            dd = np.diff(self.centreline(int(i), smoothing=s), axis=0)
            dd[:, [u, v]] -= tilt * np.abs(dd[:, [self.axis]])
            angles.append(np.arccos(np.abs(dd[:, self.axis]) / np.linalg.norm(dd, axis=1)))
        smoothed = math.degrees(float(np.sqrt(np.mean(np.concatenate(angles) ** 2))))
        out = {
            "fibres": len(keep),
            "volume_fraction": fraction,
            "radius": float(radii.mean()),
            "radius_sd": float(radii.std()),
            "misalignment": smoothed,
            "misalignment_smoothed": smoothed,
            "mean_tilt": math.degrees(math.atan(float(np.hypot(*tilt)))),
            "waviness_length": stats["waviness_length"],
            "transverse_correlation": stats["transverse_correlation"],
            "along": stats["along"],
            "across": stats["across"],
        }
        params = {"radius": out["radius"], "volume_fraction": min(fraction, 0.8),
                  "axis": self.axis, "misalignment": min(smoothed, 30.0)}  # fmt: skip
        for key in ("waviness_length", "transverse_correlation"):
            if math.isfinite(out[key]):
                params[key] = out[key]
        if calibrate and smoothed > 0.0:
            probe = LongFibers(**params)
            heights = self.origin[self.axis] + (np.arange(n_slices) + 0.5) * h
            size = np.asarray(self.shape, float) * np.asarray(self.spacing, float)
            from morphogen.domain import Domain

            micro = probe.generate(Domain(tuple(size), tuple(self.origin), periodic=True), seed)
            exact = model_centrelines(micro, heights)
            if s > 0.0:
                exact = ndimage.gaussian_filter1d(exact, s / h, axis=1, mode="wrap", truncate=4.0)
            d = np.diff(exact, axis=1)
            measured = math.degrees(math.sqrt(float(np.mean(np.arctan(np.hypot(d[..., 0], d[..., 1])
                                                                      / h) ** 2))))  # fmt: skip
            if measured > 0.0:
                params["misalignment"] = min(smoothed * smoothed / measured, 30.0)
                out["misalignment"] = smoothed * smoothed / measured
        out["model"] = LongFibers(**params)
        return out

    def periodic(self, *, radius=None, smoothing: float | None = None,
                 min_fraction: float = 0.9, min_gap: float = 0.0, stride: int | None = None,
                 max_steps: int = 4000):  # fmt: skip
        """The fibres made a cell periodic along the three axes of the image's box, as a
        realization of closed chains (:class:`~morphogen.models.union.PrimitiveUnion`) for
        the periodic solvers (see the module):

        * the fibres that span at least ``min_fraction`` of the slices, held at their ends
          over the slices they miss, of their own radii (:meth:`radii`; the median of the
          others for a fibre whose every section is cut by the frame) or ``radius``;
        * a section cut by a side of the frame has its centre moved to that of a disc of
          the fibre's radius whose part inside the frame has the section's area;
        * the fibres whose mean centre lies in the box are kept, whole, the others left
          out: each fibre counts once, and the expected volume fraction is that of the
          region (a fibre of a periodic image seen on both sides is kept on one);
        * the centre lines smoothed by ``smoothing`` (by default the median radius) and
          taken every ``stride`` slices (by default about a radius);
        * two fibres whose lines wrapped on the torus of the plane stay within half a
          radius of each other are one, seen on both sides: the one of larger sections is
          kept;
        * each fibre closes on itself across the faces normal to the axis: its drift
          from its first slice to the slice after its last, extrapolated, is taken off in
          proportion to the height (the angle it adds is in the summary);
        * the overlaps left on the torus (fibres of opposite sides that meet, the drifts)
          removed by the steps of ``long_fibers`` (smoothed pushes in the planes) down to
          ``min_gap``; a fibre that cannot be freed is dropped, the deepest first.

        The summary gives the fibres kept, left ``outside``, merged as ``duplicates`` and
        ``dropped``, the volume fraction of the chains, their RMS and largest angles, the
        RMS angle of the drifts taken off, the steps and the largest overlap left."""
        from morphogen.domain import Domain
        from morphogen.kernels.long_fibres import chain_overlaps, relax_chains
        from morphogen.models.long_fibers import chain_volumes, segment_angles
        from morphogen.models.union import PrimitiveUnion
        from morphogen.primitives import Segments

        a = self.axis
        u, v = self.plane_axes
        n = self.shape[a]
        h = self.spacing[a]
        lo = np.array([self.origin[u], self.origin[v]])
        box = np.array([self.shape[u] * self.spacing[u], self.shape[v] * self.spacing[v]])
        period = n * h
        keep = np.nonzero(self.span() >= max(2, int(min_fraction * n)))[0]
        if radius is None:
            radii_all = self.radii()
            clear = np.zeros(self.count, dtype=bool)
            clear[self.fibre[~self.cut]] = True
            typical = float(np.median(radii_all[clear] if clear.any() else radii_all))
            radii_all[~clear] = typical  # always cut: the radius of the others
        else:
            radii_all = np.full(self.count, float(radius))
        s = self._smoothing(smoothing)
        lines, radii, weight = [], [], []
        for i in keep:
            idx = self._of(int(i), clean=True)
            r = float(radii_all[i])
            c = self.centre[idx] - lo
            for q, j in enumerate(idx):
                if self.cut[j]:
                    c[q] = _uncut(c[q], float(self.area[j]), r, box)
            k = self.slice[idx]
            ks = np.arange(n)
            line = np.stack([np.interp(ks, k, c[:, t]) for t in range(2)], axis=1)
            if s > 0.0:
                line = ndimage.gaussian_filter1d(line, s / h, axis=0, mode="nearest", truncate=4.0)
            lines.append(line)
            radii.append(r)
            weight.append(float(np.median(self.area[idx])))
        if not lines:
            raise ValueError("periodic: no fibre spans the slices")
        lines, radii, weight = np.asarray(lines), np.asarray(radii), np.asarray(weight)
        # the fibres whose mean centre lies in the box: each counts whole, once
        mean = lines.mean(axis=1)
        inside = np.all((mean >= 0.0) & (mean < box), axis=1)
        outside = int(np.sum(~inside))
        lines, radii, weight = lines[inside], radii[inside], weight[inside]
        if not len(lines):
            raise ValueError("periodic: no fibre has its centre in the box")
        # one fibre seen on both sides of the torus: keep the one of larger sections
        order = np.argsort(-weight)
        chosen: list[int] = []
        for i in order:
            dup = False
            for j in chosen:
                d = lines[i] - lines[j]
                d -= box * np.round(d / box)
                if np.median(np.linalg.norm(d, axis=1)) < 0.5 * min(radii[i], radii[j]):
                    dup = True
                    break
            if not dup:
                chosen.append(int(i))
        chosen.sort()
        lines, radii = lines[chosen], radii[chosen]
        # each fibre closes on itself: its drift taken off in proportion to the height
        ext = 2.0 * lines[:, -1] - lines[:, -2] if n > 1 else lines[:, -1]
        drift = ext - lines[:, 0]
        lines = lines - drift[:, None, :] * (np.arange(n) / n)[None, :, None]
        closure = math.degrees(math.atan(float(np.sqrt(np.mean(np.sum(drift**2, axis=1))))
                                         / period))  # fmt: skip
        stride = max(1, round(float(np.median(radii)) / h)) if stride is None else int(stride)
        m = n // stride
        if m < 3:
            raise ValueError("periodic: fewer than three nodes along the fibres")
        nodes = lines[:, : m * stride : stride]
        nodes = np.ascontiguousarray(nodes - box * np.floor(nodes[:, :1] / box))  # whole fibres
        hn = period / m
        gap = float(min_gap) + 1e-6 * float(radii.mean())
        dropped = 0
        steps = 0
        while True:
            span = int((2.0 * float(radii.max()) + gap) / hn) + 1
            taken, largest = relax_chains(nodes, radii, gap, box, hn, span,
                                          1e-7 * float(radii.min()), int(max_steps), 2,
                                          0.25 * float(radii.min()))  # fmt: skip
            steps += int(taken)
            if largest <= 1e-7 * float(radii.min()) or len(radii) <= 1:
                break
            push = np.zeros(nodes.shape)
            chain_overlaps(nodes, radii, gap, box, hn, span, push)
            worst = int(np.argmax(np.max(np.linalg.norm(push, axis=2), axis=1)))
            nodes = np.ascontiguousarray(np.delete(nodes, worst, axis=0))
            radii = np.delete(radii, worst)
            dropped += 1
        closed = np.concatenate([nodes, nodes[:, :1]], axis=1)
        coords = np.empty((len(nodes), m + 1, 3))
        coords[..., a] = self.origin[a] + np.arange(m + 1) * hn
        coords[..., u] = lo[0] + closed[..., 0]
        coords[..., v] = lo[1] + closed[..., 1]
        start = coords[:, :-1].reshape(-1, 3)
        end = coords[:, 1:].reshape(-1, 3)
        size = np.zeros(3)
        size[a], size[u], size[v] = period, box[0], box[1]
        origin = np.asarray(self.origin, float)
        shift = -size * np.floor((0.5 * (start + end) - origin) / size)
        segments = Segments(start + shift, end + shift, np.repeat(radii, m), round_caps=True)
        domain = Domain(tuple(size), tuple(origin), periodic=True)
        micro = PrimitiveUnion(domain, segments=segments)
        angles = segment_angles(nodes, hn)
        micro.metadata["summary"] = {
            "fibres": len(radii),
            "dropped": dropped,
            "duplicates": len(inside) - outside - len(chosen),
            "outside": outside,
            "volume_fraction": float(np.sum(chain_volumes(nodes, hn, radii)))
            / float(np.prod(size)),
            "misalignment_rms": math.degrees(math.sqrt(float(np.mean(angles**2)))),
            "misalignment_max": math.degrees(float(angles.max())),
            "closure_rms": closure,
            "relaxation_steps": steps,
            "largest_overlap": float(largest),
        }
        return micro

    def _height_index(self, point) -> int:
        a = self.axis
        return round((float(point[a]) - self.origin[a]) / self.spacing[a] - 0.5)


def _uncut(c: np.ndarray, area: float, r: float, box: np.ndarray) -> np.ndarray:
    """The centre of a disc of radius ``r`` cut by the nearest side of the frame ``[0,
    box]``, whose part inside has the area ``area`` (its centroid ``c`` moved along the
    normal of that side; the area of the part of a disc of centre ``x`` inside the
    half-plane ``x >= 0`` is ``r^2 acos(-x/r) + x sqrt(r^2 - x^2)``)."""
    from scipy.optimize import brentq

    gaps = np.array([c[0], box[0] - c[0], c[1], box[1] - c[1]])
    side = int(np.argmin(gaps))
    full = math.pi * r * r
    if area >= full:
        return c

    def inside(x):
        x = min(max(x, -r), r)
        return r * r * math.acos(-x / r) + x * math.sqrt(max(r * r - x * x, 0.0)) - area

    x = brentq(inside, -r, r, xtol=1e-10)
    out = np.array(c, float)
    if side == 0:
        out[0] = x
    elif side == 1:
        out[0] = box[0] - x
    elif side == 2:
        out[1] = x
    else:
        out[1] = box[1] - x
    return out


def _windowed_gaussian(n: int, h: float, ell: float) -> np.ndarray:
    """The expected correlation at the lags ``0 .. n // 2 - 1`` (slices of ``h``) of a
    stationary displacement of Gaussian covariance ``exp(-dz^2 / 2 l^2)`` from which its
    mean over the ``n`` slices was taken, averaged over the positions."""
    z = np.arange(n) * h
    c = np.exp(-((z[:, None] - z[None, :]) ** 2) / (2.0 * ell * ell))
    x = c - c.mean(axis=0, keepdims=True) - c.mean(axis=1, keepdims=True) + c.mean()
    lags = np.arange(n // 2)
    out = np.array([np.mean(np.diagonal(x, j)) for j in lags])
    return out / out[0]


def _waviness(raw: np.ndarray, h: float) -> dict:
    """The correlations of the displacements of fibres (fibres x slices x 2) from their
    mean positions along the axis and across it, and their Gaussian lengths."""
    from scipy.optimize import minimize_scalar

    w = raw - raw.mean(axis=1, keepdims=True)
    mean = raw.mean(axis=1)
    n = w.shape[1]
    lags = np.arange(n // 2)
    c0 = float(np.mean(np.sum(w * w, axis=2)))
    along = np.array([np.mean(np.sum(w[:, : n - j] * w[:, j:], axis=2)) / c0 for j in lags])
    span = n * h
    res = minimize_scalar(
        lambda x: float(np.sum((_windowed_gaussian(n, h, math.exp(x)) - along) ** 2)),
        bounds=(math.log(0.5 * h), math.log(10.0 * span)), method="bounded",
        options={"xatol": 1e-5},
    )  # fmt: skip
    ell = math.exp(float(res.x))
    norms = np.sqrt(np.sum(w * w, axis=(1, 2)))
    flat = w.reshape(len(w), -1)
    corr = (flat @ flat.T) / np.outer(norms, norms)
    iu = np.triu_indices(len(w), 1)
    d = spatial.distance.pdist(mean)
    r = corr[iu]
    far = float(d.max()) if len(d) else 1.0
    res_t = minimize_scalar(
        lambda x: float(np.sum((np.exp(-(d * d) / (2.0 * math.exp(2.0 * x))) - r) ** 2)),
        bounds=(math.log(1e-3 * far), math.log(10.0 * far)), method="bounded",
        options={"xatol": 1e-5},
    )  # fmt: skip
    ell_t = math.exp(float(res_t.x))
    edges = np.linspace(0.0, far, 13)
    which = np.digitize(d, edges) - 1
    centres, means = [0.0], [1.0]
    for b in range(12):
        sel = which == b
        if sel.sum():
            centres.append(float(d[sel].mean()))
            means.append(float(r[sel].mean()))
    return {"waviness_length": ell, "transverse_correlation": ell_t, "along": (lags * h, along),
            "across": (np.asarray(centres), np.asarray(means))}  # fmt: skip


def model_centrelines(micro, heights) -> np.ndarray:
    """The exact centre lines of the fibres of a realization of ``long_fibers`` at the
    ``heights`` along its axis (fibres x heights x 2, the transverse coordinates unwrapped
    along each fibre): its chains of segments, interpolated."""
    model = getattr(micro, "model", None)
    axis = int(getattr(model, "axis", 2))
    n = int(micro.metadata["summary"]["fibres"])
    seg = micro.segments
    if not n:
        return np.zeros((0, len(heights), 2))
    m = len(seg) // n
    uv = [a for a in range(3) if a != axis]
    start = seg.start.reshape(n, m, 3)
    vec = (seg.end - seg.start).reshape(n, m, 3)
    period = float(np.sum(vec[0, :, axis]))
    out = np.empty((n, len(heights), 2))
    for f in range(n):
        nodes = start[f, 0] + np.concatenate([np.zeros((1, 3)), np.cumsum(vec[f], axis=0)])
        z = nodes[:, axis]
        q = z[0] + np.mod(np.asarray(heights, float) - z[0], period)
        out[f, :, 0] = np.interp(q, z, nodes[:, uv[0]])
        out[f, :, 1] = np.interp(q, z, nodes[:, uv[1]])
    return out


ASSIGNMENTS = ("optimal", "greedy")


def _assign(pairs: list, assignment: str) -> list[tuple[int, int]]:
    """The links of one slice from the candidate pairs ``(cost, fibre, section)``: the
    one-to-one set of least total cost (Munkres' algorithm, as Czabaj et al. 2014 link
    theirs), or the pairs taken in the order of their costs (``greedy``)."""
    if not pairs:
        return []
    if assignment == "greedy":
        out, used_f, used_s = [], set(), set()
        for _, i, j in sorted(pairs):
            if i not in used_f and j not in used_s:
                used_f.add(i)
                used_s.add(j)
                out.append((i, j))
        return out
    from scipy.optimize import linear_sum_assignment

    fibres = sorted({i for _, i, _ in pairs})
    sections = sorted({j for _, _, j in pairs})
    rf = {f: r for r, f in enumerate(fibres)}
    cs = {x: c for c, x in enumerate(sections)}
    costs = np.array([c for c, _, _ in pairs])
    # a pair left out costs more than any set of the pairs given, so that as many links as
    # possible are made, the cheapest such set
    big = 2.0 * float(costs.sum()) + 1.0
    matrix = np.full((len(fibres), len(sections)), big)
    for c, i, j in pairs:
        matrix[rf[i], cs[j]] = min(matrix[rf[i], cs[j]], c)
    rows, cols = linear_sum_assignment(matrix)
    return [(fibres[r], sections[c]) for r, c in zip(rows, cols, strict=True) if matrix[r, c] < big]


def _sections(mask: np.ndarray, h, separate: bool, prominence) -> np.ndarray:
    """Labels of the sections of each slice (first axis), split or not."""
    if separate:
        from morphogen.analysis.stereology import separate_sections

        return separate_sections(mask, h, prominence)
    out = np.zeros(mask.shape, dtype=np.int32)
    count = 0
    for k in range(mask.shape[0]):
        lab, m = ndimage.label(mask[k], structure=_PLANE)
        out[k] = np.where(lab > 0, lab + count, 0)
        count += m
    return out


def track_fibres(image, *, axis: int = 2, phase: int | None = None,
                 threshold: float | None = None, denoise: float = 0.0, separate: bool = True,
                 prominence: float | None = None, min_pixels: int = 4,
                 max_shift: float | None = None, max_gap: int = 2,
                 assignment: str = "optimal") -> FibreTracks:  # fmt: skip
    """The fibres of a volume image tracked through its slices normal to ``axis`` (see the
    module): ``phase`` of a phase image, or a grey image above ``threshold`` (Otsu's by
    default) once smoothed by a Gaussian of ``denoise`` (a length; none by default);
    touching sections split unless ``separate`` is false (``prominence`` of the
    watershed's maxima, default half a pixel); sections of at least ``min_pixels``
    pixels; links within ``max_shift`` (physical, by default half the equivalent radius
    of the typical section) of the predictions, the set of least total cost (or the pairs
    in the order of their costs, ``assignment="greedy"``); fibres open for ``max_gap``
    slices without a section."""
    if assignment not in ASSIGNMENTS:
        raise ValueError(f"track_fibres: assignment one of {ASSIGNMENTS}, got {assignment!r}")
    if isinstance(image, VoxelImage):
        data = np.asarray(image.data)
        spacing = np.asarray(image.spacing, float)
        origin = np.asarray(image.origin, float)
    else:
        data = np.asarray(image)
        spacing, origin = np.ones(3), np.zeros(3)
    if data.ndim != 3:
        raise ValueError(f"track_fibres: a 3D image, got shape {data.shape}")
    axis = int(axis)
    if phase is not None:
        mask = data == phase
    else:
        if denoise > 0.0:
            data = ndimage.gaussian_filter(data.astype(np.float32), float(denoise) / spacing,
                                           mode="nearest", truncate=4.0)  # fmt: skip
        if threshold is None:
            from morphogen.morphology.segmentation import otsu

            threshold = otsu(data.ravel())
        mask = data > threshold
    mask = np.ascontiguousarray(np.moveaxis(mask, axis, 0))
    if phase is None:  # the grey levels above the matrix's weigh the centroids
        below, above = data[data <= threshold], data[data > threshold]
        floor = float(np.median(below)) if below.size else float(np.min(data))
        level = float(np.median(above)) if above.size else float(np.max(data))
        fill = np.clip((data - floor) / max(level - floor, 1e-300), 0.0, 1.0)
        weight = np.ascontiguousarray(np.moveaxis(fill, axis, 0))
    else:
        weight = mask.astype(np.float32)
    plane = [a for a in range(3) if a != axis]
    h = spacing[plane]
    o = origin[plane]
    labels = _sections(mask, h, separate, prominence)
    n_slices = mask.shape[0]

    # the sections of each slice: centroids and areas
    per_slice = []
    for k in range(n_slices):
        lab = labels[k]
        ids = np.unique(lab[lab > 0])
        if not len(ids):
            per_slice.append((np.zeros((0, 2)), np.zeros(0), ids, lab, np.zeros(0, bool)))
            continue
        counts = ndimage.sum_labels(np.ones_like(lab), lab, ids)
        if phase is None:  # each section grown by a pixel: its edge's partial volumes
            grown = np.where(lab > 0, lab, ndimage.maximum_filter(lab, size=3))
            cen = np.array(ndimage.center_of_mass(weight[k], grown, ids)).reshape(-1, 2)
            filled = ndimage.sum_labels(weight[k], grown, ids)
        else:
            cen = np.array(ndimage.center_of_mass(weight[k], lab, ids)).reshape(-1, 2)
            filled = counts
        frame = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        cut = np.isin(ids, frame)
        big = counts >= int(min_pixels)
        per_slice.append(
            ((cen[big] + 0.5) * h + o, filled[big] * h[0] * h[1], ids[big], lab, cut[big])
        )
    areas = np.concatenate([p[1] for p in per_slice]) if per_slice else np.zeros(0)
    if not len(areas):
        raise ValueError("track_fibres: no section in the image")
    typical = float(np.median(areas))  # the section of one fibre
    if max_shift is None:
        max_shift = 0.5 * math.sqrt(typical / math.pi)
    max_shift = float(max_shift)

    obs_fibre, obs_slice, obs_centre, obs_area, obs_cut, obs_merged = [], [], [], [], [], []
    history: list[list[tuple[int, np.ndarray]]] = []  # per fibre: (slice, centre)
    last_seen: list[int] = []
    gaps: list[int] = []

    def predict(f: int, k: int) -> np.ndarray:
        hist = history[f][-MEMORY:]
        if len(hist) < 2:
            return hist[-1][1]
        (k0, c0), (k1, c1) = hist[0], hist[-1]
        return c1 + (c1 - c0) / (k1 - k0) * (k - k1)

    def observe(f: int, k: int, c: np.ndarray, a: float, edge: bool) -> None:
        if last_seen[f] >= 0 and k - last_seen[f] > 1:
            gaps[f] += k - last_seen[f] - 1
        merged = a > MERGED_AREA * typical  # with a neighbour, and left whole
        if not merged or not history[f]:
            history[f].append((k, c))
        last_seen[f] = k
        obs_merged.append(merged)
        obs_fibre.append(f)
        obs_slice.append(k)
        obs_centre.append(c)
        obs_area.append(a)
        obs_cut.append(edge)

    def start(k: int, c: np.ndarray, a: float, edge: bool) -> None:
        history.append([])
        last_seen.append(-1)
        gaps.append(0)
        observe(len(history) - 1, k, c, a, edge)

    for k in range(n_slices):
        cen, area, ids, lab, cut = per_slice[k]
        open_f = [f for f in range(len(history)) if k - last_seen[f] <= max_gap + 1]
        free = np.ones(len(cen), dtype=bool)
        done = set()
        if open_f and len(cen):
            pred = np.array([predict(f, k) for f in open_f])
            # sections holding the predictions of several fibres: split among them
            px = np.floor((pred - o) / h).astype(int)
            inside = np.all((px >= 0) & (px < np.asarray(lab.shape)), axis=1)
            hit = np.zeros(len(open_f), dtype=np.int64)
            hit[inside] = lab[px[inside, 0], px[inside, 1]]
            index = {int(s): j for j, s in enumerate(ids)}
            for s in np.unique(hit[hit > 0]):
                j = index.get(int(s))
                fs = np.nonzero(hit == s)[0]
                if j is None or len(fs) < 2:
                    continue
                if area[j] < MERGED_AREA * typical:
                    continue
                pix = np.argwhere(lab == s)
                pts = (pix + 0.5) * h + o
                owner = np.argmin(spatial.distance.cdist(pts, pred[fs]), axis=1)
                edge = (
                    (pix[:, 0] == 0)
                    | (pix[:, 1] == 0)
                    | (pix[:, 0] == lab.shape[0] - 1)
                    | (pix[:, 1] == lab.shape[1] - 1)
                )
                for q, fi in enumerate(fs):
                    part = pts[owner == q]
                    if len(part) >= int(min_pixels):
                        observe(open_f[fi], k, part.mean(axis=0), len(part) * h[0] * h[1],
                                bool(np.any(edge[owner == q])))  # fmt: skip
                        done.add(fi)
                free[j] = False
            todo = [i for i in range(len(open_f)) if i not in done]
            if todo and free.any():
                cand = np.nonzero(free)[0]
                tree = spatial.cKDTree(cen[cand])
                pairs = []
                for i in todo:
                    f = open_f[i]
                    skipped = k - last_seen[f] - 1
                    reach = max_shift * math.sqrt(skipped + 1)
                    for j in tree.query_ball_point(pred[i], reach):
                        dist = float(np.linalg.norm(cen[cand[j]] - pred[i]))
                        pairs.append((dist + max_shift * skipped, i, int(cand[j])))
                for i, j in _assign(pairs, assignment):
                    observe(open_f[i], k, cen[j], float(area[j]), bool(cut[j]))
                    free[j] = False
        for j in np.nonzero(free)[0]:
            start(k, cen[j], float(area[j]), bool(cut[j]))

    return FibreTracks(
        axis=axis,
        fibre=np.asarray(obs_fibre, dtype=np.int64),
        slice=np.asarray(obs_slice, dtype=np.int64),
        centre=np.asarray(obs_centre, dtype=float).reshape(-1, 2),
        area=np.asarray(obs_area, dtype=float),
        spacing=tuple(float(x) for x in spacing),
        origin=tuple(float(x) for x in origin),
        shape=tuple(int(n) for n in data.shape),
        gaps=np.asarray(gaps, dtype=np.int64),
        cut=np.asarray(obs_cut, dtype=bool),
        merged=np.asarray(obs_merged, dtype=bool),
    )


__all__ = ["MERGED_AREA", "FibreTracks", "model_centrelines", "track_fibres"]
