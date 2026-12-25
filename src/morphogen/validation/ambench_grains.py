"""The grains of IN625 printed with two scans, grown by the model of the melt pool
(:mod:`morphogen.models.laser_grains`) and measured by NIST.

The blocks of AMB2022-04-MaTTO (:mod:`morphogen.validation.ambench_anisotropy`) were printed at
195 W and 800 mm/s, in layers of 20 µm and tracks 100 µm apart, along X in every layer (``"X"``)
or along X and Y in turn (``"XY"``), neighbouring tracks in opposite directions. The melt pool
is that of single tracks of the same alloy, power and speed on the same type of machine
(:data:`POOL`), and the velocity of the dendrites that of ExaCA for IN625: nothing is fitted to
the grains. :func:`grown` gives the mean linear intercepts and the alignment of the ``<100>``
axes high enough above the plate for the texture to have settled, :func:`measured` those of
NIST's maps (theory notes §355).

The boundaries of the grains interlock, over some cells in the model and some points on the
maps, and the mean intercept counts each crossing: that of the model falls with its cells. The
two are thus compared after a filter that gives each point to the grain with the largest share of
its neighbourhood (:func:`smooth`, :data:`FILTER`), which makes the intercepts of the model those
of its grains, whatever the cells.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from morphogen.domain import Domain
from morphogen.io.ebsd import mean_intercepts
from morphogen.models.laser_grains import LaserGrains
from morphogen.orientations import euler_to_matrix
from morphogen.validation import ambench_anisotropy

#: The melt pool at 195 W and 800 mm/s: its width and its depth (µm; case 7 of Ghosh et al.
#: 2018, on polished sections), its length (µm) and the rate (K/s) at which the metal cools
#: from 1290 to 1000 °C (case B of AMB2018-02 on the commercial machine, by thermography; Lane
#: et al. 2020)
POOL = {"width": 133.0, "depth": 38.0, "length": 782.0, "cooling_rate": 9.35e5}
#: The angles of the tracks of the layers of each block, taken in turn, degrees
SCANS = {"X": (0.0,), "XY": (0.0, 90.0)}
#: The width of the filter of the boundaries (µm)
FILTER = 10.0


@dataclass(frozen=True)
class GrainShape:
    """The mean linear intercepts of grains along X, Y and Z (µm) after :func:`smooth`
    (``lengths``) and before it (``rough``), and the alignment of their ``<100>`` axes with X, Y
    and Z: the mean, over the volume, of the sum of the fourth powers of the cosines of the
    three axes with it, 1 for an axis along it, 0.6 at random, 0.5 for a ``<110>`` axis and 1/3
    for a ``<111>`` axis."""

    lengths: tuple[float, float, float]
    rough: tuple[float, float, float]
    alignment: tuple[float, float, float]


def smooth(labels, steps, width: float = FILTER) -> np.ndarray:
    """The labels of a map or of a volume where each point takes the grain whose share of its
    neighbourhood is the largest, by a Gaussian weight of standard deviation ``width / 2``; the
    points without a grain (negative) take one too."""
    labels = np.asarray(labels)
    sigma = [width / (2.0 * step) for step in steps]
    reach = [math.ceil(3.0 * s) for s in sigma]
    out, best = labels.copy(), np.zeros(labels.shape, dtype=np.float32)
    for grain, found in enumerate(ndimage.find_objects(labels + 1)):
        if found is None:
            continue
        box = tuple(slice(max(0, s.start - r), s.stop + r)
                    for s, r in zip(found, reach, strict=True))  # fmt: skip
        share = ndimage.gaussian_filter((labels[box] == grain).astype(np.float32), sigma,
                                        truncate=2.5, mode="nearest")  # fmt: skip
        more = share > best[box]
        out[box][more] = grain
        best[box][more] = share[more]
    return out


def alignment(rotations, weights) -> tuple[float, float, float]:
    """The alignment of the ``<100>`` axes with X, Y and Z (:class:`GrainShape`) of crystals of
    the given rotations (sample to crystal) and weights."""
    w = np.asarray(weights, dtype=float)
    return tuple(np.einsum("g,gsk->k", w / w.sum(), np.asarray(rotations) ** 4).tolist())


def grown(block: str, *, seed: int = 0, size=(320.0, 320.0, 320.0), run_in: float = 720.0,
          **changes) -> GrainShape:  # fmt: skip
    """The grains of a block (``"X"`` or ``"XY"``) by the model, in a box of ``size`` that starts
    ``run_in`` above the plate (µm; two minutes); ``changes``: other parameters of
    :class:`~morphogen.models.laser_grains.LaserGrains`."""
    model = LaserGrains(**({**POOL, "speed": 800.0, "hatch": 100.0, "layer": 20.0,
                            "angles": SCANS[block], "run_in": run_in} | changes))  # fmt: skip
    part = model.generate(Domain(size, periodic=False, unit="um"), seed)
    labels, steps = part.cell_labels, (model.cell,) * 3
    weights = np.bincount(labels[labels >= 0], minlength=len(part.orientations))
    return GrainShape(mean_intercepts(smooth(labels, steps), steps), mean_intercepts(labels, steps),
                      alignment(euler_to_matrix(part.orientations), weights))  # fmt: skip


def measured(directory, block: str) -> GrainShape:
    """The grains of a block on NIST's maps, kept in ``directory`` by
    :func:`morphogen.validation.ambench_anisotropy.fetch`, with boundaries of 10° and grains of
    10 points at least; an axis on two planes takes the mean of both."""
    paths = ambench_anisotropy.fetch(directory)
    lengths, rough = {"X": [], "Y": [], "Z": []}, {"X": [], "Y": [], "Z": []}
    for plane in ambench_anisotropy.PLANES:
        grains = ambench_anisotropy.read_map(paths[block, plane]).grains(10.0, min_size=10)
        steps = grains.step[::-1]  # rows, then columns
        for kept, labels in ((lengths, smooth(grains.labels, steps)), (rough, grains.labels)):
            for axis, value in zip(plane, mean_intercepts(labels, steps)[::-1], strict=True):
                kept[axis].append(value)
    found = ambench_anisotropy.texture(directory, block)
    return GrainShape(*(tuple(float(np.mean(v)) for v in kept.values())
                        for kept in (lengths, rough)),
                      alignment(found.rotations, found.weights))  # fmt: skip
