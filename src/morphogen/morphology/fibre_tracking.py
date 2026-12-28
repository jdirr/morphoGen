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

**The templates.** With ``detect="templates"`` the fibres of each slice are the peaks of its
match with the section of a fibre against its surround instead, and touching ones stay apart.
The section is a disc, or, for fibres at more than some 36 degrees to the axis, the ellipse
that a cylinder of their direction leaves in the slice (a disc fits near each end of a long
one, and finds the fibre twice). The directions are read from the shifts of the image from
slice to slice; several, as those of a laminate, have a template each.

**The links.** Slice after slice, every fibre still open predicts its centre from its own
motion (its shift per slice over its last observations, up to five). Sections are linked
to fibres by the distance between their centroid and that prediction: the pairs closer
than ``max_shift`` (times the square root of the slices since the fibre was last seen) are
candidates. A fibre seen once has no motion yet: its next section is looked for within
``first_shift``, by default the radius of a fibre. The centres of two fibres are at least
a diameter apart, so that up to a shift of a radius from one slice to the next the nearest
section is the fibre's own: fibres at 45 degrees to the axis from two voxels across, at 60
degrees from 3.5. The cost of a pair is the distance plus ``max_shift`` for every slice
skipped, so that continuing a fibre beats reviving one that paused. Of the one-to-one sets
of the most links, the one of least total cost is taken (Munkres' algorithm, as Czabaj et
al. 2014 do; ``assignment="greedy"`` takes the pairs in the order of their costs). A section
that holds the predicted centres of two fibres or more, of at least 1.4 times the typical section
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

**The sections cut by the frame.** The centroid of a section that the sides of the image
cut is that of its part in the image: 0.42 radius off the centre of an upright fibre that a
side cuts in half, more off that of a tilted one. Once the fibres are linked, the centre of
such a section is moved to that of the whole one: the section of a cylinder of the fibre's
radius and mean direction (an ellipse) whose part in the frame has the centroid measured
(:func:`whole_centres`; a fibre of fewer than five sections is taken upright). The radius is
that of the sections of the fibre clear of the frame, or the median of the other fibres' for
one that never is. A centre may lie out of the image. The centroids measured stay in
``FibreTracks.centroid``.

**A periodic cell.** :meth:`FibreTracks.periodic` makes the fibres a cell periodic along
the three axes of the image's box, for the periodic solvers: the fibres whose mean centre
lies in the box kept (each once), the drift of each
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
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import fft, ndimage, spatial

from morphogen.image import VoxelImage

#: The share of the median area of a slice above which a section may hold several fibres
MERGED_AREA = 1.4
#: The observations of a fibre over which its motion is taken to predict its centre, and the
#: least that give its direction
MEMORY = 5
_PLANE = np.ones((3, 3), dtype=bool)


@dataclass
class FibreTracks:
    """Fibres tracked through the slices normal to ``axis``: for each observation (a section
    of a fibre in a slice) its ``fibre``, its ``slice`` index, the ``centre`` of the fibre
    (n x 2, in the axes of the plane, the other two in increasing order, physical) and the
    ``area`` of its section in the image; the ``spacing``, ``origin`` and ``shape`` of the
    image; the number of slices each fibre skipped (``gaps``); whether each section touches
    the frame of its slice (``cut``; merged sections included), and whether it was merged
    with a neighbour's and left whole (``merged``: more than 1.4 times the typical section
    of the image; its centroid is not the fibre's, and the centre line passes it by); the
    broken tracks joined (``stitches``); the ``centroid`` of the part of each section in the
    image, which is its centre but for the sections cut by the frame (:meth:`uncut`)."""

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
    stitches: int = 0
    centroid: np.ndarray = field(repr=False, default=None)

    def __post_init__(self) -> None:
        if self.centroid is None:
            self.centroid = np.array(self.centre, dtype=float)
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
        ``A`` of its sections clear of the frame and its mean tilt ``t`` to the axis; the
        median radius of the others for a fibre whose every section the frame cuts (if
        they all are, that of the parts in the image)."""
        out = np.zeros(self.count)
        clear = np.zeros(self.count, dtype=bool)
        for i in range(self.count):
            idx = self._of(i, clean=True)
            inside = idx[~self.cut[idx]]
            clear[i] = len(inside) > 0
            idx = inside if len(inside) else idx
            line = self.centreline(i)
            if len(line) > 1:
                d = np.diff(line, axis=0)
                cos = float(np.mean(np.abs(d[:, self.axis]) / np.linalg.norm(d, axis=1)))
            else:
                cos = 1.0
            out[i] = math.sqrt(float(np.median(self.area[idx])) * cos / math.pi)
        if clear.any():
            out[~clear] = float(np.median(out[clear]))
        return out

    def uncut(self) -> FibreTracks:
        """The same tracks, the centres of the sections cut by the frame moved from the
        centroids of their parts in the image to those of the whole sections
        (:func:`whole_centres`), each that of a cylinder of the fibre's radius
        (:meth:`radii`) along its mean direction, fitted on its sections clear of the frame
        when it has five or more, else on all; a fibre of fewer than five sections, whose
        direction is not known, is taken upright. Sections merged with a neighbour's are
        left as they are. :func:`track_fibres` returns its tracks so."""
        centre = np.array(self.centroid, dtype=float)
        out = replace(self, centre=centre)
        rows = np.flatnonzero(self.cut & ~self.merged)
        if not len(rows):
            return out
        slope = np.zeros((self.count, 2))
        for i in np.unique(self.fibre[rows]):
            idx = self._of(int(i), clean=True)
            inside = idx[~self.cut[idx]]
            idx = inside if len(inside) >= MEMORY else idx
            if len(idx) >= MEMORY:
                z = self._height(self.slice[idx])
                z = z - z.mean()
                slope[i] = z @ (centre[idx] - centre[idx].mean(axis=0)) / (z @ z)
        axes = list(self.plane_axes)
        origin = np.asarray(self.origin, float)[axes]
        box = np.asarray(self.shape, float)[axes] * np.asarray(self.spacing, float)[axes]
        of = self.fibre[rows]
        centre[rows] = origin + whole_centres(centre[rows] - origin, out.radii()[of],
                                              slope[of], box)  # fmt: skip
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
          over the slices they miss, of their own radii (:meth:`radii`) or ``radius``;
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
        radii_all = self.radii() if radius is None else np.full(self.count, float(radius))
        s = self._smoothing(smoothing)
        lines, radii, weight = [], [], []
        for i in keep:
            idx = self._of(int(i), clean=True)
            r = float(radii_all[i])
            c = self.centre[idx] - lo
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


#: The heights and weights of Gauss and Legendre at which :func:`_framed` cuts the sections
_STRIPS = np.polynomial.legendre.leggauss(24)


def _framed(x: np.ndarray, r: np.ndarray, slope: np.ndarray,
            box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The area and the centroid of the parts in the frame ``[0, box]`` of the sections, by the
    plane, of cylinders of radii ``r`` and directions ``(slope, 1)`` through ``x``: the
    ellipses ``|d|^2 - (d . slope)^2 / (1 + |slope|^2) <= r^2``, cut in strips along the first
    axis at the 24 heights of Gauss and Legendre between the sides normal to the second."""
    node, weight = _STRIPS
    t = 1.0 + np.sum(slope * slope, axis=1)
    a, b = 1.0 - slope[:, 0] ** 2 / t, -slope[:, 0] * slope[:, 1] / t
    top = r * np.sqrt(a * t)  # the half height; the determinant of the form is 1 / t
    lo = np.arcsin(np.clip(-x[:, 1] / top, -1.0, 1.0))
    hi = np.arcsin(np.clip((box[1] - x[:, 1]) / top, -1.0, 1.0))
    angle = 0.5 * (hi + lo)[:, None] + 0.5 * (hi - lo)[:, None] * node
    v = top[:, None] * np.sin(angle)
    w = (0.5 * (hi - lo) * top)[:, None] * weight * np.cos(angle)
    middle = x[:, :1] - (b / a)[:, None] * v
    half = (r / np.sqrt(a))[:, None] * np.cos(angle)
    left, right = np.clip(middle - half, 0.0, box[0]), np.clip(middle + half, 0.0, box[0])
    area = np.sum(w * (right - left), axis=1)
    first = np.sum(w * 0.5 * (right**2 - left**2), axis=1)
    second = np.sum(w * (right - left) * (x[:, 1:] + v), axis=1)
    return area, np.stack([first, second], axis=1) / np.maximum(area, 1e-300)[:, None]


def whole_centres(centroid, radius, slope, box, *, tol: float = 1e-4) -> np.ndarray:
    """The centres (n x 2) of the sections of fibres that a frame ``[0, box]`` cuts, from the
    ``centroid`` (n x 2) of their parts inside: those of the ellipses in which cylinders of
    ``radius`` (n) and direction ``(slope, 1)`` (n x 2, the shift in the plane per unit of
    height) cut the plane, whose parts in the frame have these centroids. One side or two are
    alike; a section clear of the frame keeps its centroid, and a centre may lie outside. By
    Newton's method, to ``tol`` radii. Where the frame is narrower than a section, its centroid
    says nothing of its centre that way, and is kept, as it is where no section fits it."""
    g = np.array(centroid, dtype=float).reshape(-1, 2)
    r = np.broadcast_to(np.asarray(radius, dtype=float), len(g))
    s = np.broadcast_to(np.asarray(slope, dtype=float), g.shape)
    box = np.asarray(box, dtype=float)
    x = g.copy()
    todo = np.flatnonzero(r > 0.0)
    for _ in range(40):
        if not len(todo):
            break
        y, ry, sy = x[todo], r[todo], s[todo]
        step = 1e-3 * ry
        at = _framed(y, ry, sy, box)[1]
        jac = np.empty((len(y), 2, 2))
        for a in range(2):
            z = y.copy()
            z[:, a] += step
            jac[:, :, a] = (_framed(z, ry, sy, box)[1] - at) / step[:, None]
        # by its pseudo-inverse: a direction along which the centroid does not follow the centre
        # (the section covers the frame) is left out, whatever the rounding makes of the other
        u, d, vt = np.linalg.svd(jac)
        d = np.divide(1.0, d, out=np.zeros_like(d), where=d > 1e-3)
        move = np.einsum("nji,nj,nkj,nk->ni", vt, d, u, at - g[todo])
        size = np.linalg.norm(move, axis=1)
        move *= np.minimum(1.0, 0.3 * ry / np.maximum(size, 1e-300))[:, None]
        for _ in range(20):  # a step that takes the section out of the frame: halved
            out = _framed(y - move, ry, sy, box)[0] <= 1e-9 * ry * ry
            if not out.any():
                break
            move[out] *= 0.5
        x[todo] = y - move
        todo = todo[size > tol * ry]
    if len(todo):  # not settled: kept if the centroid is met, within a hundredth of a radius
        off = np.linalg.norm(_framed(x[todo], r[todo], s[todo], box)[1] - g[todo], axis=1)
        lost = todo[~(off <= 0.01 * r[todo])]
        x[lost] = g[lost]
    return x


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
    theirs; each cluster of competing pairs alone), or the pairs taken in the order of their
    costs (``greedy``)."""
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
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    fibres = sorted({i for _, i, _ in pairs})
    sections = sorted({j for _, _, j in pairs})
    rf = {f: r for r, f in enumerate(fibres)}
    cs = {x: c for c, x in enumerate(sections)}
    nf = len(fibres)
    a = np.array([rf[i] for _, i, _ in pairs])
    b = np.array([cs[j] for _, _, j in pairs]) + nf
    # the pairs that compete, cluster by cluster (Creveling et al. 2019): each solved alone
    graph = coo_matrix((np.ones(len(pairs)), (a, b)), shape=(nf + len(sections),) * 2)
    _, comp = connected_components(graph, directed=False)
    out = []
    by = {}
    for q, (c, i, j) in enumerate(pairs):
        by.setdefault(int(comp[a[q]]), []).append((c, i, j))
    for group in by.values():
        if len(group) == 1:
            out.append((group[0][1], group[0][2]))
            continue
        gf = sorted({i for _, i, _ in group})
        gs = sorted({j for _, _, j in group})
        rf2 = {f: r for r, f in enumerate(gf)}
        cs2 = {x: c for c, x in enumerate(gs)}
        # a pair left out costs more than any set of the pairs given, so that as many links
        # as possible are made, the cheapest such set
        big = 2.0 * sum(c for c, _, _ in group) + 1.0
        matrix = np.full((len(gf), len(gs)), big)
        for c, i, j in group:
            matrix[rf2[i], cs2[j]] = min(matrix[rf2[i], cs2[j]], c)
        rows, cols = linear_sum_assignment(matrix)
        out += [(gf[r], gs[c]) for r, c in zip(rows, cols, strict=True) if matrix[r, c] < big]
    return out


def _stitch(fibre: np.ndarray, slices: np.ndarray, centre: np.ndarray, merged: np.ndarray,
            gaps: np.ndarray, n_slices: int, max_shift: float, max_slices: int,
            assignment: str, min_length: int) -> tuple[np.ndarray, np.ndarray, int]:  # fmt: skip
    """Broken tracks joined (Creveling, Whitacre & Czabaj 2019, sec. 2.2.4): a fibre that
    ends before the last slice to one that starts after it, at most ``max_slices`` later,
    both seen in at least ``min_length`` slices (shorter tracks are mostly false
    detections, which Emerson et al. 2017 drop), where the motion of each, carried across
    the gap, meets the other within ``max_shift``. Of the one-to-one sets of the most
    stitches, the one of least total distance. The fibres renumbered in the order of their
    first observations; their gaps; the stitches made."""
    count = int(fibre.max()) + 1 if len(fibre) else 0
    if count < 2 or max_slices < 0:
        return fibre, gaps, 0
    order = np.lexsort((slices, fibre))
    bounds = np.searchsorted(fibre[order], np.arange(count + 1))
    first = np.zeros(count, dtype=np.int64)
    last = np.zeros(count, dtype=np.int64)
    head_k = np.zeros(count)
    tail_k = np.zeros(count)
    head = np.zeros((count, 2))
    tail = np.zeros((count, 2))
    v_head = np.zeros((count, 2))
    v_tail = np.zeros((count, 2))
    for f in range(count):
        idx = order[bounds[f] : bounds[f + 1]]
        first[f], last[f] = slices[idx[0]], slices[idx[-1]]
        clean = idx[~merged[idx]]
        clean = clean if len(clean) else idx
        a, b = clean[:MEMORY], clean[-MEMORY:]
        head_k[f], tail_k[f] = slices[a[0]], slices[b[-1]]
        head[f], tail[f] = centre[a[0]], centre[b[-1]]
        if len(a) >= 2:
            v_head[f] = (centre[a[-1]] - centre[a[0]]) / (slices[a[-1]] - slices[a[0]])
        if len(b) >= 2:
            v_tail[f] = (centre[b[-1]] - centre[b[0]]) / (slices[b[-1]] - slices[b[0]])
    seen = np.bincount(fibre, minlength=count)
    ends = np.nonzero((last < n_slices - 1) & (seen >= min_length))[0]
    starts = np.nonzero((first > 0) & (seen >= min_length))[0]
    if not len(ends) or not len(starts):
        return fibre, gaps, 0
    tree = spatial.cKDTree(head[starts])
    pairs = []
    for i, a in enumerate(ends):
        reach = max_shift + float(np.linalg.norm(v_tail[a])) * (max_slices + 1)
        for j in tree.query_ball_point(tail[a], reach):
            b = int(starts[j])
            gap = int(first[b] - last[a] - 1)
            if b == a or gap < 0 or gap > max_slices:
                continue
            dz = head_k[b] - tail_k[a]
            miss = 0.5 * (float(np.linalg.norm(tail[a] + v_tail[a] * dz - head[b]))
                          + float(np.linalg.norm(head[b] - v_head[b] * dz - tail[a])))  # fmt: skip
            if miss <= max_shift:
                pairs.append((miss, i, j))
    links = _assign(pairs, assignment)
    if not links:
        return fibre, gaps, 0
    nxt = np.full(count, -1, dtype=np.int64)
    has_prev = np.zeros(count, dtype=bool)
    for i, j in links:
        nxt[ends[i]] = starts[j]
        has_prev[starts[j]] = True
    new = np.full(count, -1, dtype=np.int64)
    new_gaps = []
    label = 0
    for f in np.argsort(first, kind="stable"):
        if has_prev[f]:
            continue
        g, total = int(f), 0
        while g >= 0:
            new[g] = label
            total += int(gaps[g])
            if nxt[g] >= 0:
                total += int(first[nxt[g]] - last[g] - 1)
            g = int(nxt[g])
        new_gaps.append(total)
        label += 1
    return new[fibre], np.asarray(new_gaps, dtype=np.int64), len(links)


DETECTIONS = ("sections", "templates")
#: The reach (in radii) of the pixels whose fill makes the area of a template's fibre
AREA_REACH = 1.5
SCORES = ("contrast", "likelihood")


def _root(slope) -> np.ndarray:
    """The map of the plane that turns the sections of fibres of direction ``(slope, 1)`` into
    discs of their radius: pressed along ``slope`` by the cosine of the tilt."""
    t = math.hypot(*slope)
    if t == 0.0:
        return np.eye(2)
    e = np.asarray(slope, dtype=float) / t
    return np.eye(2) - (1.0 - 1.0 / math.hypot(1.0, t)) * np.outer(e, e)


def _disc(r: float, sub: int = 8, slope=(0.0, 0.0)) -> np.ndarray:
    """The share of each pixel covered by the section of a fibre of radius ``r`` (pixels) and
    direction ``(slope, 1)``, a disc for an upright one, at the centre of a square of odd
    side."""
    n = math.ceil(r * math.hypot(1.0, *slope) + 0.5)
    g = (np.arange(-n, n + 1)[:, None] + (np.arange(sub) + 0.5)[None] / sub - 0.5).ravel()
    along = (g[:, None] * slope[0] + g[None, :] * slope[1]) ** 2 / (1.0 + math.hypot(*slope) ** 2)
    inside = (g[:, None] ** 2 + g[None, :] ** 2) - along <= r * r
    return inside.reshape(2 * n + 1, sub, 2 * n + 1, sub).mean(axis=(1, 3))


def _two_gaussians(x: np.ndarray, iters: int = 200) -> tuple[np.ndarray, ...]:
    """The weights, means and variances of two Gaussians fitted to the grey levels ``x``
    by expectation maximization, from Otsu's split (the second is the brighter)."""
    from morphogen.morphology.segmentation import otsu

    x = np.asarray(x, float).ravel()
    t = otsu(x)
    lo, hi = x[x <= t], x[x > t]
    if not lo.size or not hi.size:
        raise ValueError("track_fibres: the grey levels hold one phase")
    w = np.array([lo.size, hi.size], float) / x.size
    mu = np.array([lo.mean(), hi.mean()])
    eps = 1e-12 * float(x.var()) + 1e-300
    var = np.array([lo.var(), hi.var()]) + eps
    old = -np.inf
    for _ in range(iters):
        lp = (np.log(w)[None] - 0.5 * np.log(2.0 * np.pi * var)[None]
              - 0.5 * (x[:, None] - mu[None]) ** 2 / var[None])  # fmt: skip
        top = lp.max(axis=1, keepdims=True)
        lse = top[:, 0] + np.log(np.exp(lp - top).sum(axis=1))
        g = np.exp(lp - lse[:, None])
        n = g.sum(axis=0)
        w = n / x.size
        mu = (g * x[:, None]).sum(axis=0) / n
        var = (g * (x[:, None] - mu[None]) ** 2).sum(axis=0) / n + eps
        if lse.mean() - old < 1e-9:
            break
        old = lse.mean()
    return w, mu, var


def _scores(block: np.ndarray, r: float, score: str, model, slope=(0.0, 0.0)) -> np.ndarray:
    """The match of a fibre's template of radius ``r`` (pixels) and direction ``(slope, 1)`` at
    each pixel of the slices of ``block`` (slices first): ``contrast``, the fill against the
    section of the fibre minus its surround (the scale-normalized Laplacian of a Gaussian of
    width ``r / sqrt 2``, stretched as the section is, ``0.74`` at the centre of a lone one);
    ``likelihood``, the sum over the section of ``log P(F | c) / P(F)`` (Whitacre et al. 2016;
    Creveling et al. 2019, eq. 1)."""
    if score == "contrast" and any(slope):
        s = r / math.sqrt(2.0)
        pad = math.ceil(4.0 * s * math.hypot(1.0, *slope))
        wide = np.pad(block, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
        size = [fft.next_fast_len(n, real=True) for n in wide.shape[1:]]
        y = 2.0 * np.pi * np.fft.fftfreq(size[0])[:, None]
        x = 2.0 * np.pi * np.fft.rfftfreq(size[1])[None]
        q = s * s * (y * y + x * x + (y * slope[0] + x * slope[1]) ** 2)
        out = fft.irfft2(fft.rfft2(wide, s=size) * (q * np.exp(-0.5 * q)), s=size)
        return out[:, pad : pad + block.shape[1], pad : pad + block.shape[2]]
    if score == "contrast":
        s = r / math.sqrt(2.0)
        lap = ndimage.gaussian_filter(block, (0, s, s), order=(0, 2, 0), mode="nearest")
        lap += ndimage.gaussian_filter(block, (0, s, s), order=(0, 0, 2), mode="nearest")
        return -s * s * lap
    from scipy import signal

    w, mu, var = model
    lf = -0.5 * np.log(2.0 * np.pi * var[1]) - 0.5 * (block - mu[1]) ** 2 / var[1]
    lm = -0.5 * np.log(2.0 * np.pi * var[0]) - 0.5 * (block - mu[0]) ** 2 / var[0]
    a, b = np.log(w[1]) + lf, np.log(w[0]) + lm
    top = np.maximum(a, b)
    post = np.exp(a - top - np.log(np.exp(a - top) + np.exp(b - top)))
    llr = np.log(np.maximum(post, 1e-4) / w[1])
    return signal.fftconvolve(llr, _disc(r, slope=slope)[None], mode="same", axes=(1, 2))


#: The slopes (tilts of 22 to 71 degrees) tried for the directions of fibres that templates
#: find, the least that makes a section longer than a disc by enough to matter, the angle
#: (degrees) within which directions are one, and the least share of the fibres of one
_SLOPES = np.tan(np.radians([22.0, 40.0, 50.0, 58.0, 65.0, 71.0]))
_OBLIQUE, _SPREAD, _SHARE = 36.0, 14.0, 0.1
#: The least share of the area of its template that the section of a fibre fills: upright, oblique
#: (one that the frame cuts: as upright, for a sliver says little of where its centre is)
_LEAST = (0.5, 0.4)


def _directions(fill, r: float, score: str, model, min_score: float, aspect: float,
                grey=None) -> np.ndarray:  # fmt: skip
    """The directions of the fibres of a stack of fills (slices first), as slopes (n x 2, the
    shift in the plane per unit of height; ``aspect`` the size of a pixel over the distance of
    the slices): the shifts by which the score, over two radii about each of its peaks on up to
    twelve slices, is found again on the slices next to it, gathered in clusters. A zero for
    those within ``_OBLIQUE`` of the axis, whose sections are nearly discs."""
    upright = np.zeros((1, 2))
    if len(fill) < 2:
        return upright
    way = np.radians(np.arange(0.0, 360.0, 15.0))
    way = np.stack([np.cos(way), np.sin(way)], axis=1)
    moves = np.concatenate([upright, (_SLOPES[:, None, None] * way).reshape(-1, 2)])
    u = np.linspace(-2.0, 2.0, 9) * r
    y, x = (v.ravel() for v in np.meshgrid(u, u, indexing="ij"))
    y, x = y[np.hypot(y, x) <= 2.0 * r], x[np.hypot(y, x) <= 2.0 * r]
    size = 2 * math.ceil(r) + 1
    votes = np.zeros(len(moves))
    for k in np.unique(np.linspace(0, len(fill) - 1, min(12, len(fill))).astype(int)):
        first, last = max(k - 1, 0), min(k + 2, len(fill))
        sc = _scores(np.asarray((fill if grey is None else grey)[first:last], dtype=float),
                     r, score, model)  # fmt: skip
        here = sc[k - first]
        c = np.argwhere((here == ndimage.maximum_filter(here, size=size)) & (here > min_score))
        c = c[:: max(1, len(c) // 100)]
        if not len(c):
            continue
        p = np.stack([c[:, :1] + y, c[:, 1:] + x])
        ref = ndimage.map_coordinates(here, p, order=1, mode="nearest")
        miss = np.zeros((len(moves), len(c)))
        for q in range(len(sc)):
            step = (q + first - k) / aspect
            for j in range(len(moves) if step else 0):
                v = ndimage.map_coordinates(sc[q], p + step * moves[j][:, None, None], order=1,
                                            mode="nearest")  # fmt: skip
                miss[j] += np.sum((v - ref) ** 2, axis=1)
        votes += np.bincount(np.argmin(miss, axis=0), minlength=len(moves))
    tilt = np.degrees(np.arctan(np.linalg.norm(moves, axis=1)))
    total, out = votes.sum(), []
    straight = votes[tilt < _OBLIQUE].sum()
    votes[tilt < _OBLIQUE] = 0.0
    e = np.column_stack([moves, np.ones(len(moves))])
    e /= np.linalg.norm(e, axis=1)[:, None]
    near = e @ e.T > math.cos(math.radians(_SPREAD))
    while votes.sum() > 0.0:
        i = int(np.argmax(near @ votes))
        if near[i] @ votes < _SHARE * total:
            break
        mean = (near[i] * votes) @ e
        turned = mean * [-1.0, -1.0, 1.0]  # leaning the other way, of the same section
        if not any(turned @ [*q, 1.0] > np.linalg.norm(turned) * math.hypot(1.0, *q)
                   * math.cos(math.radians(_SPREAD)) for q in out):  # fmt: skip
            out.append(mean[:2] / mean[2])
        votes[e @ mean > np.linalg.norm(mean) * math.cos(math.radians(1.5 * _SPREAD))] = 0.0
    if not out or straight >= _SHARE * total:
        out.append(np.zeros(2))
    return np.array(out)


def _template_radius(fill: np.ndarray, aspect: float = 1.0) -> tuple[float, np.ndarray]:
    """The radius (pixels, at most 40) of the fibres of a stack of fills (slices first), on
    up to eight slices: first that of the template of the strongest mean contrast at its
    peaks (small where the fibres touch, their surround bright), then twice the radius of
    the fibres that number and fill the inner part of the slices, ``sqrt(phi A / (pi N))``,
    each counted for the length of its section, ``1 / cos`` of its tilt; and the directions of
    the fibres (:func:`_directions`)."""
    take = fill[np.linspace(0, len(fill) - 1, min(8, len(fill))).astype(int)]
    slopes = np.zeros((1, 2))
    side = min(take.shape[1:])
    best, r = -np.inf, 1.0
    for x in np.geomspace(1.0, max(1.5, min(side / 6.0, 40.0)), 40):
        sc = _scores(take, float(x), "contrast", None)
        size = 2 * math.ceil(x) + 1  # the peaks of a square (separable, fast) about them
        mx = ndimage.maximum_filter(sc, size=(1, size, size), mode="nearest")
        peaks = sc[(sc == mx) & (sc > 0.0)]
        value = float(peaks.mean()) if peaks.size else -np.inf
        if value > best:
            best, r = value, float(x)
    for _ in range(2):
        m = math.ceil(2.0 * r)
        inner = take[:, m:-m, m:-m] if min(take.shape[1:]) > 4 * m else take
        slopes = _directions(fill, r, "contrast", None, 0.1, aspect)
        long = np.sqrt(1.0 + np.sum(slopes**2, axis=1))
        found = _detect(take, r, "contrast", None, 0.1, np.ones(2), np.zeros(2), slopes=slopes)
        n = sum(float(np.sum(long[of[np.all(
            (c - 0.5 >= m) & (c - 0.5 < np.asarray(take.shape[1:]) - m), axis=1)]]))
            for c, _, of, *_ in found)  # fmt: skip
        if not n:
            break
        phi = float(np.clip(inner, 0.0, 1.0).mean())
        r = math.sqrt(phi * inner[0].size / (math.pi * n / len(take)))
    return r, slopes


def _crossed(c: np.ndarray, reach: float, slope: np.ndarray, shape) -> np.ndarray:
    """Which sections of centres ``c`` (pixels) and directions ``(slope, 1)`` cross the frame of
    a slice of ``shape`` within ``reach`` across the fibre."""
    half = reach * np.sqrt(1.0 + slope**2)  # the half sides of the box about each
    return np.any((c < half - 0.5) | (c > np.array(shape) - 0.5 - half), axis=1)


def _refine(f: np.ndarray, c: np.ndarray, of: np.ndarray, roots: list, slopes: np.ndarray,
            r: float, reach: float, wide: float, passes: int,
            measured: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """The peaks ``c`` of a slice's fill ``f`` (or, ``measured``, the centroids found from
    them) moved ``passes`` times to the centroid of the fill (positive) over the pixels within
    ``reach`` nearer to them than to any other peak; the sum of the fill over those within
    ``wide`` (their areas, pixels) and the pixels of the frame within ``r`` (the part of the
    template inside). The distance to a peak is that across its fibre: once ``roots[of]``
    (:func:`_root`) has turned its section into a disc. The pixels of an oblique section
    (``slopes[of]``) that the frame cuts are those about the centre of the whole section: about
    the centroid of its part they would hold more of the matrix, whose noise draws the centroid
    inwards."""
    ny, nx = f.shape
    c = np.asarray(c, float).reshape(-1, 2)
    m = len(c)
    area = np.zeros(m)
    if not m:
        return c, area, np.zeros(0)
    grid = np.stack(np.mgrid[0:ny, 0:nx], axis=-1).reshape(-1, 2).astype(float)
    values = f.ravel()
    kinds = np.unique(of)
    bent = np.any(slopes[of] != 0.0, axis=1)

    def middle(c):
        """The centres of the whole sections of centroids ``c``, out of the frame maybe."""
        side = np.flatnonzero(bent & _crossed(c, reach, slopes[of], f.shape))
        c = c.copy()
        if len(side):
            c[side] = whole_centres(c[side] + 0.5, r, slopes[of[side]], (ny, nx)) - 0.5
        return c

    about = middle(c) if measured else c
    for _ in range(passes):
        dist, owner = np.full(len(grid), np.inf), np.full(len(grid), m)
        for j in kinds:
            mine = np.flatnonzero(of == j)
            d, o = spatial.cKDTree(about[mine] @ roots[j]).query(
                grid @ roots[j], distance_upper_bound=wide)  # fmt: skip
            nearer = d < dist
            dist[nearer], owner[nearer] = d[nearer], mine[o[nearer]]
        own = owner < m  # within reach of a peak, its nearest
        o, d, v = owner[own], dist[own], values[own]
        area = np.bincount(o, weights=v, minlength=m)
        near = d <= reach
        pos = np.clip(v[near], 0.0, None)
        total = np.bincount(o[near], weights=pos, minlength=m)
        ys = np.bincount(o[near], weights=pos * grid[own][near, 0], minlength=m)
        xs = np.bincount(o[near], weights=pos * grid[own][near, 1], minlength=m)
        moved = total > 0.0
        c = c.copy()
        c[moved] = np.stack([ys[moved], xs[moved]], axis=1) / total[moved, None]
        about = middle(c)
    # the pixels of the frame within r of each peak
    inside = np.zeros(m)
    for j in kinds:
        mine = of == j
        k = math.ceil(r * np.linalg.norm(np.linalg.inv(roots[j]), 2)) + 1
        off = np.stack(np.mgrid[-k : k + 1, -k : k + 1], axis=-1).reshape(-1, 2)
        base = np.floor(c[mine]).astype(int)
        pix = base[:, None, :] + off[None]
        within = np.sum(((pix - c[mine][:, None, :]) @ roots[j]) ** 2, axis=2) <= r * r
        framed = (pix[..., 0] >= 0) & (pix[..., 0] < ny) & (pix[..., 1] >= 0) & (pix[..., 1] < nx)
        inside[mine] = np.sum(within & framed, axis=1)
    return c, area, inside


def _highest(c: np.ndarray, of: np.ndarray, height: np.ndarray, roots: list,
             r: float) -> np.ndarray:  # fmt: skip
    """Of the peaks ``c`` of the scores of several directions (``of``), those to keep: from
    the highest down, each one no nearer than ``r``, across its own fibre or across the other,
    to a peak of another direction kept before it."""
    keep = np.ones(len(c), dtype=bool)
    rank = np.empty(len(c), dtype=int)
    order = np.argsort(-height, kind="stable")
    rank[order] = np.arange(len(c))
    lower = [[] for _ in c]
    for j, root in enumerate(roots):
        mine = np.flatnonzero(of == j)
        if len(mine) in (0, len(c)):
            continue
        p = c @ root
        near = spatial.cKDTree(p).query_ball_point(p[mine], r)
        for a, others in zip(mine, near, strict=True):
            for b in others:
                if of[b] != j:
                    first, second = (a, b) if rank[a] < rank[b] else (b, a)
                    lower[first].append(second)
    for i in order:
        if keep[i]:
            keep[lower[i]] = False
    return np.flatnonzero(keep)


def _detect(fill: np.ndarray, r: float, score: str, model, min_score: float,
            h: np.ndarray, o: np.ndarray, chunk: int = 32, grey=None,
            slopes=((0.0, 0.0),)) -> list:  # fmt: skip
    """The fibres found in each slice of a stack of fills (slices first) by templates of
    radius ``r`` (pixels) and of the directions ``(slopes, 1)``: the peaks of their scores
    above ``min_score``, at least ``r`` apart, those of the direction that scores highest where
    several find the same fibre (:func:`_highest`). Each is moved twice to the centroid of the
    fill (positive) over the pixels within ``1.2 r`` that are nearer to it than to any other
    peak. Its area is the sum of the fill over those within ``1.5 r``; it is kept if that is at
    least half the template within the frame (0.4 for an oblique one clear of the frame,
    ``_LEAST``), and cut if the reach of ``1.2 r`` crosses the frame. Distances are those across
    the fibre, so that the section of an oblique one, an ellipse, is as a disc. The third item
    of each slice is the rank of the direction of each fibre."""
    slopes = np.asarray(slopes, dtype=float).reshape(-1, 2)
    roots = [_root(q) for q in slopes]
    least = np.array([_LEAST[int(any(q))] for q in slopes])

    def share(c, of):
        return np.where(_crossed(c, r, slopes[of], fill.shape[1:]), _LEAST[0], least[of])

    feet = [_disc(r, sub=1, slope=q) > 0 for q in slopes]
    whole = math.pi * r * r * np.sqrt(1.0 + np.sum(slopes**2, axis=1))
    reach = 1.2 * r
    wide = AREA_REACH * r
    out = []
    for k0 in range(0, len(fill), chunk):
        block = np.asarray(fill[k0 : k0 + chunk], dtype=float)
        scored = block if grey is None else np.asarray(grey[k0 : k0 + chunk], dtype=float)
        peaks = [[] for _ in block]
        for j, foot in enumerate(feet):
            sc = _scores(scored, r, score, model, tuple(slopes[j]))
            mx = ndimage.maximum_filter(sc, footprint=foot[None], mode="constant", cval=-np.inf)
            cand = (sc == mx) & (sc > min_score)
            for q in range(len(block)):
                lab, m = ndimage.label(cand[q], structure=_PLANE)
                at = np.arange(1, m + 1)
                c = np.array(ndimage.center_of_mass(cand[q], lab, at)).reshape(-1, 2)
                height = np.asarray(ndimage.maximum(sc[q], lab, at), dtype=float).reshape(-1)
                peaks[q].append((c, np.full(m, j), height))
        for q in range(len(block)):
            c, of, height = (np.concatenate(v) for v in zip(*peaks[q], strict=True))
            if len(slopes) > 1:
                first = _highest(c, of, height, roots, r)
                c, of = c[first], of[first]
            f = block[q]
            c, area, inside = _refine(f, c, of, roots, slopes, r, reach, wide, passes=2)
            keep = area >= share(c, of) * np.minimum(inside, whole[of])
            if not keep.all():  # the cells of the peaks dropped given back
                c, of = c[keep], of[keep]
                c, area, inside = _refine(f, c, of, roots, slopes, r, reach, wide, passes=1,
                                          measured=True)  # fmt: skip
                keep = area >= share(c, of) * np.minimum(inside, whole[of])
            c, area, of = c[keep], area[keep], of[keep]
            cut = _crossed(c, reach, slopes[of], fill.shape[1:])
            out.append(((c + 0.5) * h + o, area * h[0] * h[1], of, None, cut))
    return out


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
                 max_shift: float | None = None, first_shift: float | None = None,
                 max_gap: int = 2,
                 assignment: str = "optimal", stitch: float | None = None,
                 detect: str = "sections", radius: float | None = None,
                 score: str = "contrast",
                 min_score: float | None = None) -> FibreTracks:  # fmt: skip
    """The fibres of a volume image tracked through its slices normal to ``axis`` (see the
    module): ``phase`` of a phase image, or a grey image above ``threshold`` (Otsu's by
    default) once smoothed by a Gaussian of ``denoise`` (a length; none by default);
    touching sections split unless ``separate`` is false (``prominence`` of the
    watershed's maxima, default half a pixel); sections of at least ``min_pixels``
    pixels; links within ``max_shift`` (physical, by default half the equivalent radius
    of the typical section) of the predictions, or within ``first_shift`` of the only section
    of a fibre seen once, whose motion is unknown (by default the equivalent radius, or
    ``max_shift`` when it is given), the set of least total cost (or the pairs
    in the order of their costs, ``assignment="greedy"``); fibres open for ``max_gap``
    slices without a section; broken tracks, each a diameter long at least, stitched across
    at most ``stitch`` along the axis (physical, by default two diameters of the typical
    section; 0 for none) where their motions meet within ``max_shift``. The sections cut by
    the frame are put back whole at the end (:meth:`FibreTracks.uncut`).

    ``detect="templates"`` finds the fibres of each slice by templates of a section of
    ``radius`` (physical; by default the radius whose template matches best) instead of
    the threshold's sections: ``score="contrast"`` (the fibre's fill minus its surround), or
    ``"likelihood"`` (Creveling et al.'s); peaks above ``min_score`` (0.1 of the fill, or 0
    for the likelihood). The section is a disc, or the ellipse of the direction of oblique
    fibres."""
    if assignment not in ASSIGNMENTS:
        raise ValueError(f"track_fibres: assignment one of {ASSIGNMENTS}, got {assignment!r}")
    if detect not in DETECTIONS:
        raise ValueError(f"track_fibres: detect one of {DETECTIONS}, got {detect!r}")
    if score not in SCORES:
        raise ValueError(f"track_fibres: score one of {SCORES}, got {score!r}")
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
    plane = [a for a in range(3) if a != axis]
    h = spacing[plane]
    o = origin[plane]
    if phase is None:
        if denoise > 0.0:
            data = ndimage.gaussian_filter(data.astype(np.float32), float(denoise) / spacing,
                                           mode="nearest", truncate=4.0)  # fmt: skip
        # a large image: its levels from every few voxels
        step = max(1, math.ceil((data.size / 2e7) ** (1.0 / 3.0)))
        sample = data[::step, ::step, ::step].ravel() if step > 1 else data.ravel()
        if threshold is None:
            from morphogen.morphology.segmentation import otsu

            threshold = otsu(sample)
        below, above = sample[sample <= threshold], sample[sample > threshold]
        floor = float(np.median(below)) if below.size else float(np.min(sample))
        level = float(np.median(above)) if above.size else float(np.max(sample))
        # the grey levels above the matrix's weigh the centroids: the fill
        unclipped = np.moveaxis(data, axis, 0).astype(np.float32)
        unclipped -= np.float32(floor)
        unclipped *= np.float32(1.0 / (level - floor) if level > floor else 1.0)
    else:
        unclipped = np.ascontiguousarray(np.moveaxis(data == phase, axis, 0), dtype=np.float32)
    n_slices = unclipped.shape[0]
    if detect == "sections":
        if phase is None:
            mask = np.ascontiguousarray(np.moveaxis(data > threshold, axis, 0))
            weight = np.clip(unclipped, 0.0, 1.0)
        else:
            mask, weight = unclipped > 0.5, unclipped
    if detect == "templates":
        aspect = float(np.sqrt(h[0] * h[1]) / spacing[axis])
        if radius is None:
            r_px, slopes = _template_radius(unclipped, aspect)
        else:
            r_px = float(radius) / float(np.sqrt(h[0] * h[1]))
        if score == "likelihood":
            grey = np.moveaxis(np.asarray(data, float), axis, 0)
            step = max(1, round((grey.size / 2e6) ** (1.0 / 3.0)))
            model = _two_gaussians(grey[::step, ::step, ::step])
            lowest = 0.0 if min_score is None else float(min_score)
        else:
            model, grey = None, None
            lowest = 0.1 if min_score is None else float(min_score)
        if radius is not None or score == "likelihood":
            slopes = _directions(unclipped, r_px, score, model, lowest, aspect, grey)
        per_slice = _detect(unclipped, r_px, score, model, lowest, h, o, grey=grey,
                            slopes=slopes)  # fmt: skip
    else:
        labels = _sections(mask, h, separate, prominence)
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
    if first_shift is None:
        first_shift = math.sqrt(typical / math.pi) if max_shift is None else max_shift
    if max_shift is None:
        max_shift = 0.5 * math.sqrt(typical / math.pi)
    max_shift, first_shift = float(max_shift), float(first_shift)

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
        # with a neighbour, and left whole (a template's peak is one fibre)
        merged = detect == "sections" and a > MERGED_AREA * typical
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
            shape = lab.shape if lab is not None else (0, 0)  # templates: none to share
            inside = np.all((px >= 0) & (px < np.asarray(shape)), axis=1)
            hit = np.zeros(len(open_f), dtype=np.int64)
            if lab is not None:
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
                    step = max_shift if len(history[f]) > 1 else first_shift
                    reach = step * math.sqrt(skipped + 1)
                    for j in tree.query_ball_point(pred[i], reach):
                        dist = float(np.linalg.norm(cen[cand[j]] - pred[i]))
                        pairs.append((dist + max_shift * skipped, i, int(cand[j])))
                for i, j in _assign(pairs, assignment):
                    observe(open_f[i], k, cen[j], float(area[j]), bool(cut[j]))
                    free[j] = False
        for j in np.nonzero(free)[0]:
            start(k, cen[j], float(area[j]), bool(cut[j]))

    fibre = np.asarray(obs_fibre, dtype=np.int64)
    sl = np.asarray(obs_slice, dtype=np.int64)
    centres = np.asarray(obs_centre, dtype=float).reshape(-1, 2)
    merged_obs = np.asarray(obs_merged, dtype=bool)
    gaps_arr = np.asarray(gaps, dtype=np.int64)
    if stitch is None:
        stitch = 4.0 * math.sqrt(typical / math.pi)
    stitched = 0
    if stitch > 0.0:
        most = int(float(stitch) / spacing[axis])
        shortest = max(3, round(2.0 * math.sqrt(typical / math.pi) / spacing[axis]))
        fibre, gaps_arr, stitched = _stitch(fibre, sl, centres, merged_obs, gaps_arr,
                                            n_slices, max_shift, most, assignment,
                                            shortest)  # fmt: skip
    tracks = FibreTracks(
        axis=axis,
        fibre=fibre,
        slice=sl,
        centre=centres,
        area=np.asarray(obs_area, dtype=float),
        spacing=tuple(float(x) for x in spacing),
        origin=tuple(float(x) for x in origin),
        shape=tuple(int(n) for n in data.shape),
        gaps=gaps_arr,
        cut=np.asarray(obs_cut, dtype=bool),
        merged=merged_obs,
        stitches=stitched,
    )
    return tracks.uncut()


__all__ = ["MERGED_AREA", "FibreTracks", "model_centrelines", "track_fibres", "whole_centres"]
