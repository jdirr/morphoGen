"""The melt pools of single laser tracks on bare plates, measured by NIST for its Additive
Manufacturing Benchmarks (AM-Bench), against those of :mod:`morphogen.laser.meltpool`.

* **IN718** (:data:`IN718`, AMB2022-03): seven settings of the power, the speed and the
  diameter of the beam (its D4σ, measured) around a central one, on plates of 3.17 mm; the
  means and the standard deviations of the widths and depths of six cross-sections each,
  three tracks cut at two places, computed from the table of the record. All are keyholes.
* **IN625** (:data:`IN625`, AMB2018-02): three settings on two machines, on plates of 3.2 mm;
  the means of nine or twelve cross-sections and the lengths seen by the thermal cameras
  (Lane et al. 2020, Table 4, and the pages of the benchmark). On the testbed (``AMMT``) the
  spot was measured, 170 µm, and its tracks melted in conduction; on the commercial machine
  (``CBM``) it was "presumed to be set based on the manufacturers specifications", 100 µm
  (``measured_spot`` False), and its tracks show keyholes or a transition to them.

:func:`fetch` downloads the table of the cross-sections of the IN718 tracks (26 kB) and the
scan commands of the pads, :func:`cross_sections` reads the first; :func:`calibrate` fits the
two numbers of the model on the IN718 tracks and :func:`compare` sets the pools of any tracks
beside the measured ones.

What comes out (theory notes §370, docs/laser.md): the two numbers fitted on the seven IN718
tracks give their depths and widths within 14 % (root mean squares of 6 and 8 %). The same
numbers on the IN625 of the testbed, without any new fit, give the depths within 14 % and
the widths 8 to 29 % too large, with shallow keyholes in its cases A and B where the tracks
melted in conduction; on the commercial machine, the depths 29 to 30 % too small and the
widths within 9 %. The lengths come out short everywhere, by 14 to 28 % and by 38 to 54 %.

The same record holds two pads of tracks 110 µm apart at the central setting (:data:`PADS`,
:func:`pad_overlaps`): the depth at which two neighbours still meet, on which the lack of
fusion rests, is 87 and 86 µm on average, and 83 µm between two computed pools, though each
track of a pad runs on metal that the previous ones have heated.

These works of the US government are in the public domain in the United States; cite:

Weaver, J., Williams, M., Ricker, R. E., Deisenroth, D., Mekhontsev, S., Young, S., Lane, B.,
Levine, L. (2022). AM Bench 2022 Measurement Results Data: Optical Microscopy of Laser-scanned
Single Tracks and Pads (AMB2022-03). NIST, doi:10.18434/mds2-2718.

Lane, B., Heigel, J., Ricker, R., Zhirnov, I., Khromschenko, V., Weaver, J., Phan, T., Stoudt,
M., Mekhontsev, S., Levine, L. (2020). Measurements of melt pool geometry and cooling rates of
individual laser traces on IN625 bare plates. Integrating Materials and Manufacturing
Innovation 9, 16-30, doi:10.1007/s40192-020-00169-1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from morphogen.validation._records import fetch_files
from morphogen.validation.alsi_foam import read_xlsx

if TYPE_CHECKING:
    from morphogen.laser import heat
    from morphogen.laser.meltpool import MeltPool, MeltPoolFit

_DATA = "https://data.nist.gov/od/ds/ark:/88434/"

#: The files that :func:`fetch` knows: their address, size in bytes and SHA-256 sum.
FILES = {
    "cross_sections": (
        _DATA + "mds2-2718/AMB2022-718-SH1-MeltPool_Cross-Section_Measurement_Results.xlsx",
        25811,
        "2cfaac96aaca3dabb77b7029f842cdcc7e75c5a2cf3577d0734823246364a931",
    ),
    "pads": (
        _DATA + "mds2-2716/ScanStrategy/AMB2022-03-AMMT-718-Pad_XYPT.h5",
        406992,
        "7b7004753e150bc26632e9ce356e0440429160fa92cbff8fc8559202fdce2103",
    ),
}


@dataclass(frozen=True)
class Track:
    """A setting of the tracks: the power (W), the speed (mm/s) and the diameter of the beam
    (µm, D4σ: twice its 1/e² radius), and what was measured (µm): the width, the depth and the
    length of the pool, the standard deviations of the first two over the cross-sections (NaN
    where not given); ``measured_spot``: whether the diameter was measured on the machine."""

    alloy: str
    machine: str
    case: str
    power: float
    speed: float
    diameter: float
    width: float
    depth: float
    length: float = math.nan
    width_deviation: float = math.nan
    depth_deviation: float = math.nan
    measured_spot: bool = True

    def beam(self, absorptivity: float | None = None) -> heat.Beam:
        """The beam of the track (mm), on a melt that absorbs ``absorptivity`` (that of
        :data:`~morphogen.laser.meltpool.MELTS` by default)."""
        from morphogen.laser.meltpool import MELTS

        options = {} if absorptivity is None else {"absorptivity": absorptivity}
        return MELTS[self.alloy].beam(self.power, self.speed, self.diameter / 2e3, **options)


#: The seven settings of the IN718 tracks (AMB2022-03).
IN718 = tuple(
    Track("IN718", "AMMT", case, *setting, *means, math.nan, *deviations)
    for case, setting, means, deviations in (
        ("0", (285.0, 960.0, 67.0), (136.3, 139.7), (2.9, 1.9)),
        ("1.1", (285.0, 960.0, 49.0), (106.2, 227.2), (3.6, 3.2)),
        ("1.2", (285.0, 960.0, 82.0), (141.7, 102.4), (1.8, 1.1)),
        ("2.1", (285.0, 1200.0, 67.0), (112.9, 109.7), (1.7, 1.7)),
        ("2.2", (285.0, 800.0, 67.0), (156.1, 176.5), (4.9, 2.6)),
        ("3.1", (325.0, 960.0, 67.0), (134.3, 166.1), (2.5, 2.0)),
        ("3.2", (245.0, 960.0, 67.0), (129.4, 116.9), (1.6, 1.2)),
    )
)
#: The three settings of the IN625 tracks on each of the two machines (AMB2018-02).
IN625 = tuple(
    Track("IN625", machine, case, *setting, *means, measured_spot=machine == "AMMT")
    for machine, case, setting, means in (
        ("AMMT", "A", (137.9, 400.0, 170.0), (147.9, 42.5, 300.0)),
        ("AMMT", "B", (179.2, 800.0, 170.0), (123.5, 36.0, 359.0)),
        ("AMMT", "C", (179.2, 1200.0, 170.0), (106.0, 29.6, 370.0)),
        ("CBM", "A", (150.0, 400.0, 100.0), (171.0, 151.0, 659.0)),
        ("CBM", "B", (195.0, 800.0, 100.0), (133.0, 91.0, 780.0)),
        ("CBM", "C", (195.0, 1200.0, 100.0), (100.0, 60.0, 754.0)),
    )
)
#: The hatch of the pads (µm).
HATCH = 110.0
#: The means and standard deviations, over the cross-sections of the pads, of the depth at
#: which two neighbouring tracks meet (µm): the pads scanned along x and y.
PADS = {"X": (87.0, 11.0), "Y": (86.0, 9.0)}
#: The thickness of the plates (mm).
PLATE = {"IN718": 3.17, "IN625": 3.2}
#: The temperature of the plates and of the chamber of the IN718 tracks (°C).
AMBIENT = 23.5


def fetch(directory, names="cross_sections", *, timeout: float = 120.0) -> dict[str, Path]:
    """Download the files ``names`` of :data:`FILES` into ``directory``, each checked against
    its SHA-256 sum (those already there with the right sum are kept); their paths by name."""
    return fetch_files(FILES, names, directory, timeout=timeout, largest=1e9)


def cross_sections(path) -> dict[str, np.ndarray]:
    """The widths and the depths (µm, two columns) of the cross-sections of the single tracks
    in the table of the record, by setting (the ``case`` of :data:`IN718`)."""
    rows = next(iter(read_xlsx(path).values()))
    header = [str(v or "") for v in rows[0]]
    case, depth, width = (
        next(i for i, name in enumerate(header) if name.startswith(start))
        for start in ("Case", "Depth", "Width")
    )
    out: dict[str, list] = {}
    for row in rows[1:]:
        label = row[case]
        if isinstance(label, str) and label.startswith("Line "):
            setting = label.removeprefix("Line ").rsplit("_", 1)[0]
            out.setdefault(setting, []).append((float(row[width]), float(row[depth])))
    return {name: np.array(values) for name, values in out.items()}


def pad_overlaps(path) -> dict[str, np.ndarray]:
    """The depths (µm) at which neighbouring tracks of the pads meet, in the table of the
    record: those of the cross-sections of the X pads (its samples ``BP2``) and of the Y pads
    (``BP3``)."""
    rows = next(iter(read_xlsx(path).values()))
    column = [str(v or "") for v in rows[0]].index("Overlap Depth (µm)")
    out: dict[str, list] = {"X": [], "Y": []}
    for row in rows[1:]:
        for name, sample in (("X", "BP2"), ("Y", "BP3")):
            if str(row[0] or "").endswith(sample) and isinstance(row[column], float):
                out[name].append(row[column])
    return {name: np.array(values) for name, values in out.items()}


def calibrate(tracks=IN718, **options) -> MeltPoolFit:
    """The fit of the absorptivity of the flat melt and of the place of the front wall of the
    keyhole on ``tracks``, all of one alloy (``options`` of
    :func:`~morphogen.laser.meltpool.fit_melt_pools`)."""
    from morphogen.laser.meltpool import fit_melt_pools

    alloys = {t.alloy for t in tracks}
    if len(alloys) != 1:
        raise ValueError("calibrate: the tracks of one alloy")
    alloy = alloys.pop()
    options.setdefault("ambient", AMBIENT)
    measured = [(t.beam(), t.width / 1e3, t.depth / 1e3) for t in tracks]
    return fit_melt_pools(measured, PLATE[alloy], alloy, **options)


def pool(track: Track, *, absorptivity: float | None = None, **options) -> MeltPool:
    """The melt pool computed for a track (``options`` of
    :func:`~morphogen.laser.meltpool.melt_pool`)."""
    from morphogen.laser.meltpool import melt_pool

    options.setdefault("ambient", AMBIENT)
    beam = track.beam(absorptivity)
    return melt_pool(beam, PLATE[track.alloy], track.alloy, **options)


def compare(tracks=IN718 + IN625, *, absorptivity: float | None = None, **options) -> list[dict]:
    """For each track, its computed pool (µm) and the relative errors of its width, its depth
    and its length against the measured ones (NaN where not measured)."""
    rows = []
    for t in tracks:
        q = pool(t, absorptivity=absorptivity, **options)
        row = {"alloy": t.alloy, "machine": t.machine, "case": t.case, "regime": q.regime}
        for name in ("width", "depth", "length"):
            row[name] = 1e3 * getattr(q, name)
            row[f"{name}_error"] = row[name] / getattr(t, name) - 1.0
        rows.append(row)
    return rows
