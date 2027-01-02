"""Stayed lattices: rows of columns with cross-arms whose ends are tied by thin diagonal stays,
printed as flat walls (theory.md §495).

A slender column buckles in one arc, a **C mode**, at Euler's load. Cross-arms at its middle and
stays from its ends to theirs, the rigging of a mast, hold its middle: when it bows, the stays of
one side stretch. Beyond a certain stiffness of the stays it buckles in two half waves instead, the
cross-arm turning with its middle: a **double S mode**, whose load the stays no longer raise (Hafez,
Temple & Ellis 1979; Zschernack, Wadee & Völlmecke 2016). Ou et al. (2024) print such cells side by
side as flat walls: a few per cent of polymer more, more than four times the load.

:class:`StayedLattice` draws the lattice in the plane x y, its columns along y, its walls of a
given depth along z. ``columns`` by ``rows`` cells, each with a column of ``height`` and a cross-arm
of ``width`` that cross at their middles, rigidly, and four stays between their ends; the cells of a
row share the ends of their cross-arms, those of a file the ends of their columns. Its
:meth:`~StayedLattice.frame` is a :class:`~morphogen.lattices.buckling.StrutFrame` of flat struts,
for :func:`~morphogen.lattices.buckling.linear_buckling` and
:class:`~morphogen.lattices.nonlinear.NonlinearFrame`; :func:`platens` holds its ends between two
plates and :func:`press` follows it to its peak and beyond.

**What governs.** Stays at 45 degrees shorten by half the strain of the columns, and they are the
thinnest walls: the lowest linear mode of a stayed lattice is often that of its stays alone, at a
load that the lattice passes without harm, for its stays on the other side still pull. The load
that it bears is the peak of its path in large rotations (:func:`press`).

**Imperfections.** Ou et al. print some cells with a shape of their own: a C mode of amplitude
``A`` and a double S mode of amplitude ``B`` (:meth:`StayedLattice.shape`): with ``s`` the abscissa
along the column, of length ``l``, and along the cross-arm, of length ``b``,

    C: u_x = A sin(π s / l),    S: u_x = B sin(2 π s / l) and u_y = -B (b / l) sin(2 π s / b),

the two lines still at right angles where they cross.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from morphogen.lattices.buckling import Level, StrutFrame
from morphogen.lattices.conditions import displacement, fixed
from morphogen.lattices.nonlinear import FramePath, NonlinearFrame

__all__ = [
    "ENDS",
    "KINDS",
    "PressedFrame",
    "StayedLattice",
    "platens",
    "press",
    "wavy",
    "wavy_shape",
]

#: The families of the struts of a stayed lattice, in the order of their numbers (the ``kinds``
#: of the metadata of its frame)
KINDS = ("column", "arm", "stay")
#: The ends of the columns against the platens: free to turn in the plane, or held
ENDS = ("pinned", "clamped")


@dataclass(frozen=True)
class StayedLattice:
    """A stayed lattice (see the module; by default that of Panjalipoursangari et al. 2026 with
    stays over half its depth, in mm): ``columns`` by ``rows`` cells of ``width`` by ``height``,
    the ``thickness`` of the columns and of the cross-arms (``arm``: another for these) and the
    ``depth`` of both, the thickness ``stay`` of the stays and their depth ``stay_depth`` (0: no
    stays; several strands, one above the other: the sum of their depths), and the radius of the
    ``fillet`` at each crossing, which counts in the volume alone."""

    columns: int = 5
    rows: int = 3
    width: float = 20.0
    height: float = 20.0
    thickness: float = 0.8
    depth: float = 8.0
    stay: float = 0.4
    stay_depth: float = 4.0
    arm: float | None = None
    fillet: float = 0.0

    def __post_init__(self):
        if int(self.columns) < 1 or int(self.rows) < 1:
            raise ValueError("stayed lattice: at least one column and one row")
        for name in ("width", "height", "thickness", "depth", "stay"):
            if not getattr(self, name) > 0:
                raise ValueError(f"stayed lattice: a positive {name}")
        if not 0.0 <= self.stay_depth <= self.depth:
            raise ValueError("stayed lattice: stay_depth from 0 (no stays) to the depth")
        if self.arm is not None and not self.arm > 0:
            raise ValueError("stayed lattice: a positive thickness of the cross-arms (arm)")
        if self.fillet < 0:
            raise ValueError("stayed lattice: a fillet of radius 0 or more")

    @property
    def arm_thickness(self) -> float:
        return self.thickness if self.arm is None else float(self.arm)

    @property
    def size(self) -> tuple[float, float]:
        """The distances between the outer axes: across, and along the columns."""
        return self.columns * self.width, self.rows * self.height

    def volume(self) -> float:
        """The volume of the walls: the columns and the cross-arms between their axes, what two
        share at a crossing counted once, the fillets of the crossings and the stays."""
        across, along = self.size
        cells = self.columns * self.rows
        t, a = self.thickness, self.arm_thickness
        walls = self.columns * along * t + self.rows * across * a - cells * t * a
        walls += cells * (4.0 - math.pi) * self.fillet**2
        stays = 4 * cells * 0.5 * math.hypot(self.width, self.height) * self.stay
        return walls * self.depth + stays * self.stay_depth

    def frame(self, young: float, poisson: float = 0.35, density: float = 1.0) -> StrutFrame:
        """The frame of the lattice, its nodes the ends and the crossings of its columns and
        cross-arms, its struts flat, their depth along z; its ``metadata``: the ``kinds`` of
        its struts (:data:`KINDS`), the ``cells`` that hold them, its ``bottom`` and ``top``
        nodes and the lattice (``stayed``)."""
        nx, ny = int(self.columns), int(self.rows)
        w, h = self.width, self.height
        ends = (nx, ny + 1)  # the ends of the columns (i, j): x = (i + 1/2) w, y = j h
        tips = (nx + 1, ny)  # those of the cross-arms: x = i w, y = (j + 1/2) h
        i, j = np.indices(ends).reshape(2, -1)
        column_ends = np.column_stack([(i + 0.5) * w, j * h])
        i, j = np.indices(tips).reshape(2, -1)
        arm_tips = np.column_stack([i * w, (j + 0.5) * h])
        i, j = np.indices((nx, ny)).reshape(2, -1)
        centres = np.column_stack([(i + 0.5) * w, (j + 0.5) * h])
        points = np.vstack([column_ends, arm_tips, centres])
        cell = np.arange(nx * ny)
        below = i * ends[1] + j
        above = below + 1
        left = len(column_ends) + i * tips[1] + j
        right = len(column_ends) + (i + 1) * tips[1] + j
        centre = len(column_ends) + len(arm_tips) + cell
        pairs = [(below, centre, 0), (centre, above, 0), (left, centre, 1), (centre, right, 1)]
        if self.stay_depth > 0:
            pairs += [(a, b, 2) for a in (below, above) for b in (left, right)]
        struts = np.vstack([np.column_stack([a, b]) for a, b, _ in pairs])
        kinds = np.repeat([k for *_, k in pairs], len(cell))
        sides = np.array([[self.thickness, self.depth], [self.arm_thickness, self.depth],
                          [self.stay, self.stay_depth]])  # fmt: skip
        bottom = np.flatnonzero(points[:, 1] == 0.0)
        top = np.flatnonzero(points[: len(column_ends), 1] == ny * h)
        return StrutFrame(
            np.column_stack([points, np.zeros(len(points))]), struts, None, young, poisson, density,
            levels=[Level.whole(len(struts), bottom, top)], cell=w,
            metadata={"axis": "y", "source": "stayed lattice", "kinds": kinds,
                      "cells": np.tile(cell, len(pairs)), "bottom": bottom, "top": top,
                      "stayed": self},
            flats=sides[kinds],
        )  # fmt: skip

    def shape(self, points, c: float = 0.0, s: float = 0.0, cells=None) -> np.ndarray:
        """The translations (n x 3) of ``points`` of the lattice (n x 3: the nodes of its
        beams) that give its cells the C mode of amplitude ``c`` and the double S mode of
        amplitude ``s`` (see the module); ``cells``: those alone, as pairs (column, row) from 0
        at the bottom left (by default all). The stays stay straight."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        w, h = self.width, self.height
        out = np.zeros_like(p)
        whole = [(i, j) for i in range(self.columns) for j in range(self.rows)]
        for i, j in whole if cells is None else cells:
            if not (0 <= i < self.columns and 0 <= j < self.rows):
                raise ValueError(f"cells: no cell ({i}, {j})")
            x, y = p[:, 0] / w - i, p[:, 1] / h - j  # from 0 to 1 over the cell
            inside = (x > -1e-9) & (x < 1 + 1e-9) & (y > -1e-9) & (y < 1 + 1e-9)
            column = inside & (np.abs(x - 0.5) < 1e-9)
            arm = inside & (np.abs(y - 0.5) < 1e-9)
            out[column, 0] = c * np.sin(np.pi * y[column]) + s * np.sin(2 * np.pi * y[column])
            out[arm, 1] = -s * w / h * np.sin(2 * np.pi * x[arm])
            # the cross-arm follows the middle of the column along itself
            out[arm, 0] = c * (1.0 - 2.0 * np.abs(x[arm] - 0.5))
        return out


def platens(frame: StrutFrame, shortening: float = 1.0, *, ends: str = "pinned") -> list:
    """The conditions of a plane lattice pressed by ``shortening`` along its columns (y) between
    two platens that do not let its ends slide: the nodes of its ``bottom`` and ``top`` (its
    metadata; else its lowest and highest ones) held across and out of the plane, the walls flat
    on the platens (no rotation about x, nor about y), the ends ``pinned`` (free to turn in the
    plane, about z) or ``clamped``."""
    if ends not in ENDS:
        raise ValueError(f"ends: one of {', '.join(ENDS)}, got {ends!r}")
    from morphogen.lattices.buckling import end_faces

    bottom, top = frame.metadata.get("bottom"), frame.metadata.get("top")
    if bottom is None or top is None:
        bottom, top = end_faces(frame.nodes, np.unique(frame.struts), "y")
    turned = ["rx", "ry", *(["rz"] if ends == "clamped" else [])]
    down = {"x": 0.0, "y": -float(shortening), "z": 0.0, **dict.fromkeys(turned, 0.0)}
    return [fixed({"nodes": [int(k) for k in bottom]}, ["x", "y", "z", *turned], "bottom"),
            displacement({"nodes": [int(k) for k in top]}, down, "top")]  # fmt: skip


@dataclass
class PressedFrame:
    """A plane lattice pressed between two platens (:func:`press`): its ``frame`` in large
    rotations, its ``path``, the ``shortening`` and the ``force`` of each step."""

    frame: NonlinearFrame
    path: FramePath
    shortening: np.ndarray
    force: np.ndarray

    @property
    def peak(self) -> float:
        """The largest force of the path."""
        return float(self.force.max())

    @property
    def at_peak(self) -> float:
        """The shortening at the largest force."""
        return float(self.shortening[int(np.argmax(self.force))])

    @property
    def stiffness(self) -> float:
        """The stiffness of the first step."""
        return float(self.force[1] / self.shortening[1])

    def force_at(self, shortening) -> np.ndarray:
        """The force at a shortening, between the steps."""
        return np.interp(shortening, self.shortening, self.force)


def press(frame: StrutFrame, shortening: float, *, ends: str = "pinned", imperfection=None,
          elements: int = 6, steps: int = 40, joints: str = "none", shear="cowper",
          rupture: float | None = None, tol: float = 1e-6, stop=None) -> PressedFrame:  # fmt: skip
    """A plane lattice of flat struts pressed by ``shortening`` between two :func:`platens`, in
    large rotations (:class:`~morphogen.lattices.nonlinear.NonlinearFrame`, ``elements`` beams per
    strut, in ``steps`` steps at first).

    ``imperfection``: the translations of the nodes of the beams (n x 3), or a function that gives
    them from their places (:meth:`StayedLattice.shape`, for one); by default, each strut bows by a
    thousandth of its length, to sides drawn from a seeded generator, and the whole by as much of
    its height: a perfect lattice would stay straight far beyond its peak. ``rupture``: the strain
    at which a strut breaks; ``stop(shortening, force)`` may end the path."""
    model = NonlinearFrame(frame, elements, joints=joints, shear=shear)
    if imperfection is None:
        moved = wavy(model)
    elif callable(imperfection):
        moved = imperfection(model.X)
    else:
        moved = imperfection
    moved = np.asarray(moved, dtype=float)
    if moved.shape != model.X.shape:
        raise ValueError(f"imperfection: {len(model.X)} translations of 3 components")
    model.imperfect([moved], float(np.abs(moved).max()))
    held, driven = model.components(platens(frame, 1.0, ends=ends))
    path = model.path(held, driven, float(shortening), steps=steps, tol=tol, rupture=rupture,
                      stop=stop)  # fmt: skip
    return PressedFrame(model, path, path.lam, path.force)


def wavy(model: NonlinearFrame, share: float = 1e-3, seed: int = 0) -> np.ndarray:
    """An imperfection of a plane frame (the translations of the nodes of its beams): a half sine
    of ``share`` of its length on each strut, in its plane, to a side drawn from a generator of
    ``seed``, and one of ``share`` of the height on the whole."""
    return wavy_shape(model.X, [model.mesh.chain(k) for k in range(model.frame.n_struts)],
                      share, seed)  # fmt: skip


def wavy_shape(x, chains, share: float = 1e-3, seed: int = 0) -> np.ndarray:
    """The translations of :func:`wavy` of the nodes ``x`` (n x 3) of struts given by the nodes
    along each (``chains``)."""
    low, high = float(x[:, 1].min()), float(x[:, 1].max())
    out = np.zeros_like(x)
    out[:, 0] = share * (high - low) * np.sin(np.pi * (x[:, 1] - low) / (high - low))
    side = np.random.default_rng(seed).choice([-1.0, 1.0], len(chains))
    for turn, chain in zip(side, chains, strict=True):
        along = x[chain[-1]] - x[chain[0]]
        length = float(np.linalg.norm(along))
        s = (x[chain] - x[chain[0]]) @ along / length**2
        normal = np.array([-along[1], along[0], 0.0]) / length
        out[chain] += turn * share * length * np.sin(np.pi * s)[:, None] * normal
    return out
