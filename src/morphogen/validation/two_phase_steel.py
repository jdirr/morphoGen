"""The ferrite of a 316L steel printed by laser, grown by the model of the melt pool with its two
phases (:mod:`morphogen.models.laser_grains`) and measured by Rolchigo et al. (2027).

Their calibration part was printed at 200 W and 750 mm/s, tracks 75 µm apart in layers of 50 µm
turned by 67°. On a vertical section, etching tells the metal of the last layer that solidified as
austenite, at the border of its pools, from that which solidified as ferrite, in their middle
(:data:`MEASURED`). :func:`last_layer` gives the same two numbers on sections of the model, with
the growth laws and the nuclei of the article (:data:`~morphogen.models.laser_grains.STEEL_316L`).

The authors take the melting and the cooling of each cell from a simulation of the pool, which
their dataset holds (Rolchigo, Knapp & Coleman 2026). :func:`history_section` grows the grains of
the model from that file, read by :func:`~morphogen.io.melting.read_melting_history`;
:func:`last_layer` takes the half ellipsoid of the same width, depth, length and rate of cooling
(:data:`POOL`). By the conduction of a moving beam alone (:func:`track`) the pool would be 255 µm
long instead of 590, and its grains 30 % smaller (theory notes §395 and §403).

:func:`cross_section` compares the model with one and with two phases on a horizontal section of
their part P22, printed at 350 W and 1050 mm/s (:data:`P22`): the areas of the grains and the
texture, measured by EBSD (:data:`MEASURED_P22`). The length of that pool is still the estimate of
:func:`track`, and with a pool as long as the simulation of the calibration part suggests, the
grains of one phase are larger: what this comparison tells is open until the pool is known.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from morphogen.domain import Domain
from morphogen.models.laser_grains import STEEL_316L, LaserGrains
from morphogen.orientations import euler_to_matrix

#: Kelvin at 0 °C
ZERO = 273.15
#: The liquidus of the ferrite in 316L (K; Rolchigo et al. 2027)
LIQUIDUS = 1720.46
#: 316L at its solidus: W/(m K), kg/m³ and J/(kg K), and the part of the light that it absorbs
#: (Knapp et al. 2025)
PROPERTIES = {"conductivity": 35.4, "density": 7955.0, "heat_capacity": 608.6}
ABSORPTION = 0.36
#: The pool of the calibration part (µm, K/s) in the simulation of the authors: the means over its
#: eight tracks, in the middle of the part (``read_melting_history(...).tracks()``)
POOL = {"width": 180.0, "depth": 115.0, "length": 590.0, "cooling_rate": 4.4e5}
#: Its scan: mm/s, µm, degrees
SCAN = {"speed": 750.0, "hatch": 75.0, "layer": 50.0, "rotation": 67.0, "substrate_grain": 12.5}
#: The part P22, estimated for want of its history: its depth is read on figure 7 of Knapp et al.
#: (2025), its width taken in the proportion of a section of the calibration part, 157 µm for a
#: depth of 114, its length and its rate from :func:`track`
P22 = {"width": 193.0, "depth": 140.0, "length": 426.0, "cooling_rate": 3.63e6, "speed": 1050.0,
       "hatch": 90.0, "layer": 50.0, "rotation": 67.0, "substrate_grain": 12.5}  # fmt: skip
#: The angle of the tracks of the last layer to the section, degrees
SECTION = 131.0


@dataclass(frozen=True)
class Ferrite:
    """The metal of the last layer on a vertical section: the share of its area that solidified as
    ferrite and the mean area of the grains in it (µm²)."""

    share: float
    grain: float


#: The calibration part, and the model that the authors fitted to it with two numbers, the density
#: of the nuclei and their undercooling (Rolchigo et al. 2027)
MEASURED, EXACA = Ferrite(0.68, 263.7), Ferrite(0.67, 216.8)


@dataclass(frozen=True)
class Section:
    """The grains of a horizontal section: the mean, the median and the standard deviation of
    their areas (µm²), and the texture along Y and Z: the densities of the ``<100>``, ``<110>``
    and ``<111>`` axes along each, in multiples of that of a random texture."""

    mean: float
    median: float
    deviation: float
    along_y: tuple[float, float, float]
    along_z: tuple[float, float, float]


#: P22 by EBSD, and by the authors' model with one and with two phases (their tables 5 and 6)
MEASURED_P22 = Section(129.8, 62.8, 194.9, (1.0, 0.9, 1.2), (0.6, 1.8, 0.8))
EXACA_P22 = {
    1: Section(429.6, 56.2, 1238.0, (0.88, 1.18, 0.70), (0.38, 0.55, 1.58)),
    2: Section(159.6, 84.2, 199.4, (0.90, 0.95, 1.00), (0.90, 1.00, 1.03)),
}


def track(
    power: float, speed: float, spot: float, *, ambient: float = 300.0
) -> tuple[float, float]:
    """The length (µm) of the metal above the liquidus behind a beam (W, mm/s, its diameter in µm)
    on a thick plate at ``ambient`` (K), and the median over its border of the rate (K/s) at which
    it leaves the liquidus: by conduction alone, without the latent heat nor the heat of the tracks
    before. An estimate, which made the pool of the calibration part 2.3 times too short."""
    from morphogen.laser.heat import Beam, ThermalProperties, moving_source_grid

    metal = ThermalProperties(**PROPERTIES, convection=0.0, emissivity=0.0)
    beam = Beam(power=power, speed=speed, radius=spot / 2e3, absorptivity=ABSORPTION)
    xi = np.linspace(-1.2, 0.15, 1351)
    y, z = np.linspace(0.0, 0.15, 76), np.linspace(0.0, 0.12, 31)
    field = moving_source_grid(xi, y, z, beam, 5.0, metal, ambient=ambient - ZERO, nodes=500)
    liquid = field > LIQUIDUS - ZERO
    rate = np.gradient(field, xi, axis=0) * speed
    tail = np.take_along_axis(rate, liquid.argmax(axis=0)[None], 0)[0][liquid.any(axis=0)]
    return 1e3 * float(np.ptp(xi[liquid.any(axis=(1, 2))])), float(np.median(tail))


def _patches(labels) -> np.ndarray:
    """The connected patches (by the sides of the cells) of equal labels of a section."""
    cells = np.arange(labels.size).reshape(labels.shape)
    down, right = labels[1:] == labels[:-1], labels[:, 1:] == labels[:, :-1]
    one = np.concatenate([cells[1:][down], cells[:, 1:][right]])
    other = np.concatenate([cells[:-1][down], cells[:, :-1][right]])
    links = coo_matrix((np.ones(len(one), np.int8), (one, other)), shape=(labels.size,) * 2)
    return connected_components(links, directed=False)[1].reshape(labels.shape)


def _areas(labels, ferrite, pool, cell: float, patches: bool) -> np.ndarray:
    """The areas (µm²) of the grains of ferrite in the ``pool`` of a section: each grain once, or
    as the scripts of the article count them, the connected ``patches``, once those of at most six
    of its cells of 1.25 µm have gone to their neighbours."""
    ferrite = ferrite & pool
    if patches and ferrite.any():
        found = _patches(np.where(pool, 2 * labels.astype(np.int64) + ferrite, -1))
        small = np.bincount(found.ravel())[found] * cell**2 <= 6 * 1.25**2 * (1 + 1e-9)
        near = distance_transform_edt((small & pool) | ~pool, return_distances=False,
                                      return_indices=True)  # fmt: skip
        ferrite, labels = ferrite[tuple(near)] & pool, labels[tuple(near)]
        labels = _patches(np.where(ferrite, labels, -1))
    return np.unique(labels[ferrite], return_counts=True)[1] * cell**2


def _ferrite(sections, cell: float, smallest: float, patches: bool) -> Ferrite:
    """The share of ferrite and the mean area of its grains over sections, each its labels, its
    ferrite and its pool."""
    areas = np.concatenate([_areas(*section, cell, patches) for section in sections])
    areas = areas[areas >= smallest]
    share = sum((f & p).sum() for _, f, p in sections) / sum(p.sum() for *_, p in sections)
    return Ferrite(float(share), float(areas.mean()) if len(areas) else 0.0)


def last_layer(seed: int = 0, *, size=(300.0, 60.0, 150.0), run_in: float = 50.0,
               spacing: float = 10.0, smallest: float = 0.0, patches: bool = False,
               **changes) -> Ferrite:  # fmt: skip
    """The ferrite of the last layer on the vertical sections of a box of ``size`` (µm), one every
    ``spacing``, cut as the calibration part; the mean area of the grains leaves out those under
    ``smallest`` (µm²), and ``changes`` are other parameters of
    :class:`~morphogen.models.laser_grains.LaserGrains`. ``patches`` counts the grains as the
    scripts of the article: a grain as many times as the section cuts it into patches, without
    those of at most six cells of 1.25 µm."""
    settings = {**STEEL_316L, **POOL, **SCAN, "cell": 2.5, "run_in": run_in} | changes
    layer = settings["layer"]
    for height in (layer, size[2]):  # else a sliver of one more layer ends the box
        if abs(height / settings["cell"] - round(height / settings["cell"])) > 1e-9:
            raise ValueError("last_layer: layers and a box of a whole number of cells")
    layers = math.ceil(run_in / layer) + round(size[2] / layer)
    model = LaserGrains(**settings, angles=(SECTION - (layers - 1) * settings["rotation"],))
    part = model.generate(Domain(size, periodic=False, unit="um"), seed)
    pools, cell = in_the_last_layer(part), model.cell
    planes = range(0, part.shape[1], max(1, round(spacing / cell)))
    sections = [(part.cell_labels[:, j], part.phases[:, j] == 2, pools[:, j]) for j in planes]
    return _ferrite(sections, cell, smallest, patches)


def history_section(history, seed: int = 0, *, at=None, smallest: float = 0.0,
                    patches: bool = True, **changes) -> Ferrite:  # fmt: skip
    """The ferrite of a layer grown from its melting history
    (:class:`~morphogen.io.melting.MeltingHistory`), on its sections across x at the positions
    ``at`` (µm; by default the middle of the box, the section that the article measures); the
    other parameters are those of :func:`last_layer`. The metal around is that of the runs of the
    article: grains of 12.5 µm in the plate, of 25 µm in the powder, a layer of 50 µm."""
    settings = {**STEEL_316L, "layer": SCAN["layer"], "substrate_grain": 12.5} | changes
    part = LaserGrains(**settings).grow(history, seed, powder_grain=25.0)
    pool, cell = history.melted(part.domain), history.spacing
    middle = history.origin[0] + 0.5 * (history.shape[0] - 1) * cell
    planes = [round((x - history.origin[0]) / cell) for x in ((middle,) if at is None else at)]
    if min(planes) < 0 or max(planes) >= part.shape[0]:
        raise ValueError("history_section: sections inside the box")
    sections = [(part.cell_labels[i], part.phases[i] == 2, pool[i]) for i in planes]
    return _ferrite(sections, cell, smallest, patches)


def cross_section(seed: int = 0, *, size=(300.0, 300.0), run_in: float = 500.0, phases: int = 2,
                  cone: float = 15.0, **changes) -> Section:  # fmt: skip
    """The grains of a horizontal section of ``size`` (µm) of :data:`P22`, ``run_in`` above the
    plate and under layers enough for no track to melt it again, by the model with two phases or
    with one; the densities of the texture are those in cones of half angle ``cone`` (degrees)."""
    settings = {**STEEL_316L, **P22, "cell": 4.0, "run_in": run_in, "angles": (0.0,)} | changes
    if phases == 1:
        settings["second_growth"] = ()
    model = LaserGrains(**settings)
    above = math.ceil(model.depth / model.layer) * model.layer
    part = model.generate(Domain((*size, above), periodic=False, unit="um"), seed)
    count = np.bincount(part.cell_labels[:, :, 0].ravel(), minlength=len(part.orientations))
    area = count[count > 0] * model.cell**2
    axes = euler_to_matrix(part.orientations[count > 0])  # the <100> axes in rows
    along = [_multiples(axes[:, :, k], area, cone) for k in (1, 2)]
    return Section(float(area.mean()), float(np.median(area)), float(area.std()), *along)


def _multiples(directions, weights, cone: float) -> tuple[float, float, float]:
    """The weights of the crystals that have a ``<100>``, ``<110>`` or ``<111>`` axis within
    ``cone`` degrees of a direction, given in their frames, over those of a random texture."""
    ordered = -np.sort(-np.abs(directions), axis=1)
    found, near = [], math.cos(math.radians(cone))
    for axis, number in (((1, 0, 0), 3), ((1, 1, 0), 6), ((1, 1, 1), 4)):
        held = ordered @ (np.array(axis) / np.linalg.norm(axis)) > near
        found.append(float(weights[held].sum() / weights.sum() / (number * (1.0 - near))))
    return tuple(found)


def in_the_last_layer(part) -> np.ndarray:
    """The cells of a part of :class:`~morphogen.models.laser_grains.LaserGrains` that the tracks
    of its last layer melted; the domain ends at the top of that layer."""
    model, shape = part.model, part.shape
    angle, offset = part.attributes["last_scan"]
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    x, y, z = ((np.arange(n) + 0.5) * model.cell for n in shape)
    across = c * (y[None] - y.mean()) - s * (x[:, None] - x.mean()) - offset
    across -= model.hatch * np.round(across / model.hatch)  # to the nearest track
    under = shape[2] * model.cell - z
    return (2 * across[..., None] / model.width) ** 2 + (under / model.depth) ** 2 < 1.0


__all__ = [
    "ABSORPTION",
    "EXACA",
    "EXACA_P22",
    "LIQUIDUS",
    "MEASURED",
    "MEASURED_P22",
    "P22",
    "POOL",
    "PROPERTIES",
    "SCAN",
    "SECTION",
    "Ferrite",
    "Section",
    "cross_section",
    "history_section",
    "in_the_last_layer",
    "last_layer",
    "track",
]
