"""The strains of a specimen layer by layer as it is crushed: how much each layer shortens and
widens, whether the layers act together, and whether the specimen crushes or folds (theory notes,
§521).

*The layers.* :func:`layer_strains` cuts the specimen in layers across its axis and follows the
nodes of each (of an explicit run, of a path of nonlinear struts, of a digital image correlation).
In each layer the displacements are fitted by their best affine field. The strain of the layer along
its axis is that of the segment between the centres of its two faces, its sideways strain the mean
of the two principal strains of its plane: neither sees a layer that only turns or slides. Two
angles are kept apart: the *turn* of the segment from the axis of the specimen, and the *tilt* of
the plane of the layer. :meth:`LayerStrains.of_sizes` starts from widths and heights measured on
pictures instead.

*The ratio of each layer.* ``ν_j = -ε_t / ε_a``, the sideways strain over the shortening: negative
for a layer that narrows as it is crushed (Song et al. 2027, with their sign). It is a secant, from
the first state, and a layer that has hardly shortened has none (``least``). Its mean over the
layers and along the plateau, and its dispersion between the layers
(:meth:`LayerStrains.plateau`), tell whether the layers narrow together.

*Crushing or folding.* Three numbers that need no ratio:

* the *participation* ``(Σ Δh_j)² / (n Σ Δh_j²)`` of the layers in the shortening: one when all
  shorten as much, ``1/n`` when a single one does;
* the *folded share* of the shortening: that of layers that turn without shortening, ``Σ h_j (1 -
  cos)`` over the whole; it grows towards one in a column that folds
  (:mod:`~morphogen.homogenization.column_collapse`);
* the *offset* of the middle line from the straight line between the centres of the two ends, to
  compare with the one that the hinges hold
  (:func:`~morphogen.homogenization.column_collapse.held_offset`).

*Limits.* The means of a layer hide what happens in it: a layer that is half crushed has half its
strain. The dispersion grows with the number of layers; specimens are compared with the same one,
or with one layer per cell."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: The shortening of a layer below which it has no ratio yet (:meth:`LayerStrains.ratios`)
LEAST = 0.01


@dataclass(frozen=True)
class LayerStrains:
    """The strains of the ``n`` layers of a specimen in ``m`` states (:func:`layer_strains`).

    ``shortening`` (``m``): of the specimen along its axis. ``heights`` (``n``): of the layers at
    first. ``axial`` and ``transverse`` (``m x n``): the strain of each layer along its own axis and
    the mean one across it, negative for a shorter and a narrower layer; ``principal`` (``m x n x
    2``, or 1 in the plane): the strains across it by direction, the larger first. ``turn`` and
    ``tilt`` (``m x n``, in radians): of its axis and of its plane. ``offset`` (``m``): the largest
    distance of its middle line from the straight line between its ends. The last four are None for
    sizes measured on pictures."""

    shortening: np.ndarray
    heights: np.ndarray
    axial: np.ndarray = field(repr=False)
    transverse: np.ndarray = field(repr=False)
    principal: np.ndarray | None = field(default=None, repr=False)
    turn: np.ndarray | None = field(default=None, repr=False)
    tilt: np.ndarray | None = field(default=None, repr=False)
    offset: np.ndarray | None = field(default=None, repr=False)

    @classmethod
    def of_sizes(cls, widths, heights, *, shortening=None) -> LayerStrains:
        """From the ``widths`` and the ``heights`` of the layers measured on pictures (a row for
        each picture, the first of the uncrushed specimen; a column for each layer);
        ``shortening``: that of the specimen at each (None: the sum of those of its layers)."""
        w, h = np.atleast_2d(np.asarray(widths, float)), np.atleast_2d(np.asarray(heights, float))
        if w.shape != h.shape or len(w) < 2:
            raise ValueError("layers: as many widths as heights, at two states at least")
        if not (np.all(w > 0) and np.all(h > 0)):  # (not a number: False)
            raise ValueError("layers: positive widths and heights")
        whole = h[0].sum() - h.sum(axis=1) if shortening is None else np.ravel(shortening)
        if len(whole) != len(w):
            raise ValueError("layers: a shortening for each state")
        return cls(np.asarray(whole, float), h[0], h / h[0] - 1.0, w / w[0] - 1.0)

    @property
    def n(self) -> int:
        """The number of layers."""
        return len(self.heights)

    def ratios(self, *, logarithmic: bool = False, least: float = LEAST) -> np.ndarray:
        """The ratio of each layer in each state, ``-ε_t / ε_a`` (``m x n``; not a number until the
        layer has shortened by ``least``), of the engineering strains or of the ``logarithmic`` ones
        (a layer of constant volume: 0.5 at any shortening)."""
        if not least > 0.0:
            raise ValueError("least: a positive strain")
        a, t = self.axial, self.transverse
        known = a <= -least
        if logarithmic:
            with np.errstate(divide="ignore", invalid="ignore"):
                a, t = np.log1p(a), np.log1p(t)
        return np.where(known, -t / np.where(known, a, 1.0), np.nan)

    def mean_ratio(self, *, logarithmic: bool = False, least: float = LEAST) -> np.ndarray:
        """The mean of the ratios of the layers in each state, each counting as one."""
        return _mean(self.ratios(logarithmic=logarithmic, least=least))

    def dispersion(self, *, logarithmic: bool = False, least: float = LEAST) -> np.ndarray:
        """The standard deviation between the layers of their ratios in each state."""
        nu = self.ratios(logarithmic=logarithmic, least=least)
        return np.sqrt(_mean((nu - _mean(nu)[:, None]) ** 2))

    def participation(self) -> np.ndarray:
        """The participation of the layers in the shortening in each state, between ``1/n`` and 1
        (not a number at first)."""
        d = -self.axial * self.heights
        square = (d**2).sum(axis=1)
        moved = square > (1e-9 * self.heights.sum()) ** 2
        return np.where(moved, d.sum(axis=1) ** 2 / np.where(moved, self.n * square, 1.0), np.nan)

    def folded_share(self) -> np.ndarray:
        """The share of the shortening that comes from the turns of the layers in each state (not a
        number at first)."""
        if self.turn is None:
            raise ValueError("layers: the turns are not known from sizes")
        folded = (self.heights * (1.0 + self.axial) * (1.0 - np.cos(self.turn))).sum(axis=1)
        moved = self.shortening > 1e-9 * self.heights.sum()
        return np.where(moved, folded / np.where(moved, self.shortening, 1.0), np.nan)

    def plateau(self, start: float | None = None, end: float | None = None, *,
                logarithmic: bool = False, least: float = LEAST) -> dict:  # fmt: skip
        """The means over the shortening from ``start`` to ``end``, the plateau of the force (None:
        from the first state with a ratio, to the last): of the ``"mean ratio"`` of the layers, of
        its ``"dispersion"`` between them and of their ``"participation"``; and, where they are
        known, the ``"folded share"`` and the ``"offset"`` at the end."""
        x = self.shortening
        mean = self.mean_ratio(logarithmic=logarithmic, least=least)
        spread = self.dispersion(logarithmic=logarithmic, least=least)
        known = np.isfinite(mean)
        if np.any(np.diff(x) <= 0.0) or known.sum() < 2:
            raise ValueError("plateau: a specimen that shortens from state to state, with ratios")
        low = float(x[known][0]) if start is None else float(start)
        high = float(x[-1]) if end is None else float(end)
        if not x[known][0] <= low < high <= x[-1] * (1.0 + 1e-12):
            raise ValueError(
                f"plateau: between {x[known][0]:.6g}, the first shortening with a ratio, and "
                f"{x[-1]:.6g}"
            )

        def over(values: np.ndarray) -> float:
            at = np.concatenate([[low], x[(x > low) & (x < high)], [high]])
            y = np.interp(at, x[known], values[known])
            return float(0.5 * ((y[1:] + y[:-1]) @ np.diff(at)) / (high - low))

        out = {
            "start": low,
            "end": high,
            "mean ratio": over(mean),
            "dispersion": over(spread),
            "participation": over(self.participation()),
        }
        if self.turn is not None:
            out["folded share"] = float(np.interp(high, x[known], self.folded_share()[known]))
            out["offset"] = float(np.interp(high, x, self.offset))
        return out

    def rows(self, *, logarithmic: bool = False, least: float = LEAST) -> list[dict]:
        """A table: a row for each layer of each state, with its strains, its ratio and its
        angles."""
        nu = self.ratios(logarithmic=logarithmic, least=least)
        out = []
        for i, short in enumerate(self.shortening):
            for j in range(self.n):
                row = {
                    "shortening": float(short),
                    "layer": j + 1,
                    "axial strain": float(self.axial[i, j]),
                    "transverse strain": float(self.transverse[i, j]),
                    "ratio": float(nu[i, j]),
                }
                if self.turn is not None:
                    row["turn"] = float(self.turn[i, j])
                    row["tilt"] = float(self.tilt[i, j])
                out.append(row)
        return out


def _mean(values: np.ndarray) -> np.ndarray:
    """The mean of each row without its entries that are not numbers."""
    known = np.isfinite(values)
    count = known.sum(axis=1)
    total = np.where(known, values, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _affine(x: np.ndarray, u: np.ndarray, w: np.ndarray, at: np.ndarray):
    """The affine field closest to the displacements ``u`` (``states x nodes x d``) of the nodes of
    the coordinates ``x`` (``nodes x p``) and the weights ``w``: its values at ``at`` and its
    gradients (``states x d x p``). A direction along which the nodes do not spread has no
    gradient."""
    share = w / w.sum()
    centre = share @ x
    r = x - centre
    size = math.sqrt(share @ (r**2).sum(axis=1)) or 1.0
    root = np.sqrt(share)[:, None]
    fit = np.linalg.pinv(root * r / size, rcond=1e-6) * root.T / size  # p x nodes
    mean = np.einsum("n,snc->sc", share, u)
    grad = np.einsum("an,snc->sca", fit, u - mean[:, None])
    return mean + np.einsum("sca,a->sc", grad, at - centre), grad


def layer_strains(nodes, displacements, *, layers=5, axis: int = -1, weights=None,
                  band: float = 0.25) -> LayerStrains:  # fmt: skip
    """The strains layer by layer of a specimen whose ``nodes`` (``N x 3``, or ``N x 2`` in the
    plane) have the ``displacements`` (``m x N x 3``, or ``N x 3`` for one state).

    ``layers``: their number, of one height, or the positions of their faces along the ``axis``
    (from below; without the end rings of a tube, for instance). ``weights`` (``N`` or ``m x N``):
    those of the nodes, such as their shares of the volume; zero for those of deleted elements.
    ``band``: the centre of a face is read on the nodes at less than this share of a layer from
    it."""
    x, u = np.asarray(nodes, dtype=float), np.asarray(displacements, dtype=float)
    if u.ndim == 2:
        u = u[None]
    if x.ndim != 2 or x.shape[1] not in (2, 3) or u.ndim != 3 or u.shape[1:] != x.shape:
        raise ValueError("layers: a displacement for each node, in two or three dimensions")
    d = x.shape[1]
    if not -d <= axis < d:
        raise ValueError(f"axis: one of the {d} of the nodes")
    if not 0.0 < band <= 0.5:
        raise ValueError("band: a share of a layer, at most one half")
    axis %= d
    across = [k for k in range(d) if k != axis]
    z = x[:, axis]
    if np.ndim(layers) == 0:
        if int(layers) != layers or layers < 1:
            raise ValueError("layers: a positive number of them, or their faces")
        faces = np.linspace(z.min(), z.max(), int(layers) + 1)
    else:
        faces = np.asarray(layers, dtype=float)
    heights = np.diff(faces)
    if len(faces) < 2 or not np.all(heights > 0.0):
        raise ValueError("layers: increasing positions of their faces")
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape not in ((len(x),), u.shape[:2]) or not np.all(w >= 0.0):
        raise ValueError("weights: one that is not negative for each node")
    every = np.broadcast_to(w, u.shape[:2])
    # the states with the same weights are fitted together
    groups = np.unique(every, axis=0, return_inverse=True)[1].ravel() if w.ndim == 2 else None
    groups = np.zeros(len(u), dtype=int) if groups is None else groups

    m, n = len(u), len(heights)
    eps = 1e-9 * float(heights.sum())
    centres = np.full((m, n + 1, d), np.nan)  # the displacements of the centres of the faces
    planes = np.full((m, n, d, d), np.nan)  # the gradients in the layers
    inside = (z >= faces[0] - eps) & (z <= faces[-1] + eps)
    for group in np.unique(groups):
        states = np.flatnonzero(groups == group)
        here = every[states[0]]
        held = inside & (here > 0.0)
        if not held.any():
            continue
        middle = (here[held] / here[held].sum()) @ x[held]
        for k, face in enumerate(faces):
            reach = band * np.array([heights[max(k - 1, 0)], heights[min(k, n - 1)]])
            near = held & (z >= face - reach[0] - eps) & (z <= face + reach[1] + eps)
            if not near.any():
                if group == groups[0]:
                    raise ValueError(f"layers: no node near the face at {face:.6g}: a larger band")
                continue
            # the slope along the axis changes from a layer to the next
            above = z[near] - face
            spread = np.column_stack([x[near][:, across], np.minimum(above, 0.0),
                                      np.maximum(above, 0.0)])  # fmt: skip
            at = np.concatenate([middle[across], [0.0, 0.0]])
            centres[states, k] = _affine(spread, u[states][:, near], here[near], at)[0]
        for j in range(n):
            part = held & (z >= faces[j] - eps) & (z <= faces[j + 1] + eps)
            if part.any():
                planes[states, j] = _affine(x[part], u[states][:, part], here[part], middle)[1]

    axes = np.eye(d)
    segment = np.diff(centres, axis=1) + heights[:, None] * axes[axis]
    length = np.linalg.norm(segment, axis=2)
    pair = (planes + axes)[..., across]  # the images of the directions across
    square = np.nan_to_num(np.einsum("sjca,sjcb->sjab", pair, pair))
    stretch = np.sqrt(np.maximum(np.linalg.eigvalsh(square), 0.0))
    stretch[np.isnan(pair).any(axis=(2, 3))] = np.nan
    if d == 3:
        sign = 1.0 if (across[0] + 1) % 3 == across[1] else -1.0
        normal = sign * np.cross(pair[..., 0], pair[..., 1])
    else:
        normal = np.stack([-pair[..., 1, 0], pair[..., 0, 0]], axis=-1)
        normal = normal if axis == 1 else -normal
    with np.errstate(invalid="ignore", divide="ignore"):
        turn = np.arccos(np.clip(segment[..., axis] / length, -1.0, 1.0))
        slope = np.linalg.norm(normal[..., across], axis=-1)
        tilt = np.arctan2(slope, normal[..., axis])
    line = centres + faces[:, None] * axes[axis]
    chord = line[:, -1] - line[:, 0]
    chord = chord / np.linalg.norm(chord, axis=1)[:, None]
    from_end = line - line[:, :1]
    beside = from_end - np.einsum("skc,sc->sk", from_end, chord)[..., None] * chord[:, None]
    return LayerStrains(
        shortening=centres[:, 0, axis] - centres[:, -1, axis],
        heights=heights,
        axial=length / heights - 1.0,
        transverse=stretch.mean(axis=2) - 1.0,
        principal=stretch[..., ::-1] - 1.0,
        turn=turn,
        tilt=tilt,
        offset=np.linalg.norm(beside, axis=2).max(axis=1),
    )
