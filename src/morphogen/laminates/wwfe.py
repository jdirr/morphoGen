"""The World-Wide Failure Exercise (WWFE-I; Soden, Hinton & Kaddour 1998; Hinton, Kaddour &
Soden 2002): its four laminae, six laminates and fourteen cases, and the failure envelopes
of morphoGen's criteria for them.

The exercise set theories of the failure of composite laminates against one another, then
against the tests of tubes under biaxial loads. Its four unidirectional laminae are in the
catalog of plies (:func:`~morphogen.laminates.plies.catalog`: ``e_glass_my750``,
``e_glass_ly556``, ``as4_3501_6``, ``t300_914c``; Soden et al. 1998, Table 1). Its six
laminates (:data:`LAMINATES`; Soden et al. 1998, §3), each balanced and symmetric:

* a unidirectional lamina 1 mm thick, of three of the materials;
* ``(90/±30)s`` of E-glass/LY556, 2 mm thick, the ±30° plies 82.8 % of it;
* the quasi-isotropic ``(90/±45/0)s`` of AS4/3501-6, 1.1 mm, eight equal plies;
* ``(±55)s``, the cross-ply ``(0/90)s`` (1.04 mm) and ``(±45)s`` of E-glass/MY750.

Its fourteen cases (:data:`CASES`; Soden et al. 1998, Table 11): biaxial failure envelopes
in the planes ``σy–σx``, ``σx–τxy`` or ``σy–τxy``, and loadings at a fixed ratio of
``σy/σx`` (the stress–strain curves). The stresses are those of the laminate, its resultants
over its thickness.

:func:`envelope` traces the envelope of a laminate in a plane: along each direction of the
plane, the load factor of its first ply failure or of its last (the plies discounted as
they fail, :meth:`~morphogen.laminates.clt.Laminate.last_ply_failure`), by any criterion
of :mod:`morphogen.laminates.failure`.

Its tests: :data:`TESTS`, the strengths by which Hinton, Kaddour & Soden (2002) ranked
the theories, and :data:`EXPERIMENTS`, every test of the envelopes that Soden, Hinton &
Kaddour (2002) tabulate. :func:`scores` predicts either.
"""

from __future__ import annotations

import math

import numpy as np

from morphogen.laminates.clt import Laminate
from morphogen.laminates.plies import catalog

#: The laminates of the exercise: their ply of the catalog and their layers, (angle in
#: degrees, thickness in mm) from the bottom (Soden et al. 1998, §3)
LAMINATES = {
    "ud_e_glass_ly556": ("e_glass_ly556", ((0.0, 1.0),)),
    "ud_t300_914c": ("t300_914c", ((0.0, 1.0),)),
    "ud_e_glass_my750": ("e_glass_my750", ((0.0, 1.0),)),
    "90_30": ("e_glass_ly556", ((90.0, 0.172), (30.0, 0.414), (-30.0, 0.414),
                                (-30.0, 0.414), (30.0, 0.414), (90.0, 0.172))),
    "quasi_isotropic": ("as4_3501_6", tuple((a, 0.1375) for a in (90.0, 45.0, -45.0, 0.0,
                                                                  0.0, -45.0, 45.0, 90.0))),
    "55": ("e_glass_my750", ((55.0, 0.25), (-55.0, 0.25), (-55.0, 0.25), (55.0, 0.25))),
    "cross_ply": ("e_glass_my750", ((0.0, 0.26), (90.0, 0.26), (90.0, 0.26), (0.0, 0.26))),
    "45": ("e_glass_my750", ((45.0, 0.25), (-45.0, 0.25), (-45.0, 0.25), (45.0, 0.25))),
}  # fmt: skip

#: The fourteen cases: their laminate and their loading, a plane of the envelope
#: (``"sy-sx"``: ``σy`` against ``σx``; ``"sx-txy"``, ``"sy-txy"``) or the ratio
#: ``(σy, σx)`` of a loading (Soden et al. 1998, Table 11; cases 7 and 10 at ``1 : 0``, the
#: hoop stress of the tubes, as the paper's §3.3 and Hinton et al. 2002, Table 1 have them,
#: where Table 11 prints ``0/1``)
CASES = {
    1: ("ud_e_glass_ly556", "sy-txy"),
    2: ("ud_t300_914c", "sx-txy"),
    3: ("ud_e_glass_my750", "sy-sx"),
    4: ("90_30", "sy-sx"),
    5: ("90_30", "sx-txy"),
    6: ("quasi_isotropic", "sy-sx"),
    7: ("quasi_isotropic", (1.0, 0.0)),
    8: ("quasi_isotropic", (2.0, 1.0)),
    9: ("55", "sy-sx"),
    10: ("55", (1.0, 0.0)),
    11: ("55", (2.0, 1.0)),
    12: ("cross_ply", (0.0, 1.0)),
    13: ("45", (1.0, 1.0)),
    14: ("45", (1.0, -1.0)),
}

#: The planes of the envelopes: the components of the stress ``(σx, σy, τxy)`` along their
#: two axes, the horizontal one first (``σy`` across, ``σx`` up, as the exercise draws the
#: envelopes of cases 4 and 6)
PLANES = {"sy-sx": (1, 0), "sx-txy": (0, 2), "sy-txy": (1, 2)}

#: The stress-free temperatures of the laminae (°C; Soden et al. 1998, Table 1), from which
#: they cool after curing; the residual stresses of a laminate cooled to ``ROOM`` follow
#: from its plies' expansions (:func:`cooling`)
STRESS_FREE = {"as4_3501_6": 177.0, "t300_914c": 120.0, "e_glass_ly556": 120.0,
               "e_glass_my750": 120.0}  # fmt: skip
#: The temperature of the tests (°C): a room temperature, assumed here (the paper gives
#: the stress-free temperatures only)
ROOM = 20.0


def cooling(name) -> float:
    """The change of temperature of a laminate of the exercise (its name in
    :data:`LAMINATES`, or a case number) from its stress-free temperature to :data:`ROOM`:
    the ``temperature`` that gives :func:`envelope` and :func:`failure_stress` its residual
    stresses (-157 °C for AS4/3501-6, -100 °C for the others)."""
    if isinstance(name, (int, np.integer)):
        name = CASES[int(name)][0]
    if name not in LAMINATES:
        raise ValueError(f"laminate: one of {', '.join(LAMINATES)}, got {name!r}")
    return ROOM - STRESS_FREE[LAMINATES[name][0]]


def laminate(name: str) -> Laminate:
    """A laminate of the exercise by its name in :data:`LAMINATES` (or by a case number)."""
    if isinstance(name, (int, np.integer)):
        name = CASES[int(name)][0]
    try:
        ply_name, layers = LAMINATES[name]
    except KeyError:
        raise ValueError(f"laminate: one of {', '.join(LAMINATES)}, got {name!r}") from None
    ply = catalog(ply_name)
    return Laminate([(ply.with_thickness(t * 1e-3), a) for a, t in layers], name=name)


def failure_stress(lam: Laminate, stress, *, stage: str = "first", criterion: str | None = None,
                   temperature: float = 0.0, **kwargs) -> float:  # fmt: skip
    """The load factor of the stress ``(σx, σy, τxy)`` of the laminate (its resultants over
    its thickness, Pa) at its first ply failure (``stage="first"``) or its last
    (``"last"``): the stress at failure is that factor times ``stress``."""
    h = float(sum(layer.ply.thickness for layer in lam.layers))
    N = np.asarray(stress, dtype=float) * h
    if stage == "first":
        return float(lam.first_ply_failure(N, temperature=temperature, criterion=criterion,
                                           **kwargs).load_factor)  # fmt: skip
    if stage == "last":
        return float(lam.last_ply_failure(N, temperature=temperature, criterion=criterion,
                                          **kwargs).load_factor)  # fmt: skip
    raise ValueError(f"stage: first or last, got {stage!r}")


def envelope(lam, plane: str = "sy-sx", directions: int = 72, *, stage: str = "first",
             criterion: str | None = None, temperature: float = 0.0,
             **kwargs) -> np.ndarray:  # fmt: skip
    """The failure envelope of a laminate (or of the name of one of :data:`LAMINATES`) in a
    plane of stresses (``"sy-sx"``, ``"sx-txy"``, ``"sy-txy"``): along ``directions``
    directions of the plane, evenly spread over the circle, the stresses at failure (Pa),
    rows ``(first axis, second axis)`` as in the plots of the exercise (``σy`` against
    ``σx``...); ``inf`` along a direction that does not fail. ``stage``: the first ply
    failure or the last; ``temperature``: the change from the stress-free temperature."""
    if not isinstance(lam, Laminate):
        lam = laminate(lam)
    try:
        first, second = PLANES[plane]
    except KeyError:
        raise ValueError(f"plane: one of {', '.join(PLANES)}, got {plane!r}") from None
    out = np.empty((int(directions), 2))
    for k, t in enumerate(np.linspace(0.0, 2.0 * math.pi, int(directions), endpoint=False)):
        unit = np.zeros(3)
        unit[first], unit[second] = math.sin(t), math.cos(t)
        f = failure_stress(lam, unit, stage=stage, criterion=criterion,
                           temperature=temperature, **kwargs)  # fmt: skip
        out[k] = (f * unit[first], f * unit[second])
    return out


#: The strengths measured in the tests of the exercise, as Hinton, Kaddour & Soden (2002)
#: print them to rank the theories (the last columns of their Tables C1 to C3): the case,
#: the ``stage`` (``"final"`` failure; ``"initial"``, the first cracks, or the weepage of
#: the unlined tubes of cases 9 to 11) and the stresses of the laminate at failure,
#: ``(σx, σy, τxy)`` in MPa. Every point of the figures of their envelopes is not printed:
#: these are the ranking cases of the exercise. Most are single tests of
#: :data:`EXPERIMENTS` (within 1 MPa), some the means of a few (cases 4, 5 and 9). Four of
#: the laminae are the strengths given to the participants: 35, -114 and 72 MPa of case 1
#: (its tests: 40, -132 to -142 and 61 MPa), -900 MPa of case 2 (-736 to -939). The
#: -349 MPa of hoop stress of case 6 is the mean of the axial compressions of its 96 mm
#: tubes; its hoop compressions failed at -404 and -329 MPa. The final 808 MPa of case 8 is
#: the last reading of the gauges; its tubes broke at 857 and 847 MPa (Soden et al. 2002)
TESTS = (
    # Table C1: the laminae (cases 1 to 3)
    (1, "final", (0.0, 35.0, 0.0)), (1, "final", (0.0, 0.0, 72.0)),
    (1, "final", (0.0, -114.0, 0.0)), (1, "final", (0.0, 18.0, 51.0)),
    (1, "final", (0.0, -44.0, 82.0)),
    (2, "final", (1500.0, 0.0, 0.0)), (2, "final", (-900.0, 0.0, 0.0)),
    (2, "final", (0.0, 0.0, 85.0)), (2, "final", (1417.0, 0.0, 68.0)),
    (2, "final", (815.0, 0.0, 113.0)), (2, "final", (-678.0, 0.0, 50.0)),
    (3, "final", (-800.0, 0.0, 0.0)), (3, "final", (1280.0, 0.0, 0.0)),
    (3, "final", (0.0, -145.0, 0.0)), (3, "final", (0.0, 40.0, 0.0)),
    (3, "final", (1138.0, -60.0, 0.0)), (3, "final", (834.0, -90.0, 0.0)),
    (3, "final", (510.0, -120.0, 0.0)),
    # Table C3: the final failure of the laminates (cases 4 to 14)
    (4, "final", (577.0, 202.0, 0.0)), (4, "final", (-195.0, 138.0, 0.0)),
    (4, "final", (-179.0, -82.0, 0.0)), (4, "final", (385.0, 351.0, 0.0)),
    (4, "final", (0.0, -114.0, 0.0)), (4, "final", (0.0, 282.0, 0.0)),
    (5, "final", (-308.0, 0.0, 138.0)), (5, "final", (308.0, 0.0, 283.0)),
    (5, "final", (0.0, 0.0, 249.0)), (5, "final", (-350.0, 0.0, 0.0)),
    (5, "final", (560.0, 0.0, 0.0)),
    (6, "final", (0.0, -349.0, 0.0)), (6, "final", (-281.0, 312.0, 0.0)),
    (6, "final", (-275.0, -301.0, 0.0)), (6, "final", (728.0, 969.0, 0.0)),
    (7, "final", (0.0, 718.0, 0.0)), (8, "final", (404.0, 808.0, 0.0)),
    (9, "final", (68.0, 0.0, 0.0)), (9, "final", (143.0, 107.0, 0.0)),
    (9, "final", (288.0, 374.0, 0.0)), (9, "final", (283.0, 939.0, 0.0)),
    (9, "final", (-150.0, 0.0, 0.0)), (9, "final", (-396.0, -792.0, 0.0)),
    (10, "final", (0.0, 594.0, 0.0)), (11, "final", (368.0, 736.0, 0.0)),
    (12, "final", (609.0, 0.0, 0.0)), (13, "final", (502.0, 502.0, 0.0)),
    (14, "final", (-95.0, 95.0, 0.0)),
    # Table C2: the initial failure (cracks; the weepage of unlined tubes, cases 9 to 11)
    (7, "initial", (0.0, 400.0, 0.0)), (8, "initial", (225.0, 450.0, 0.0)),
    (9, "initial", (133.0, 736.0, 0.0)), (9, "initial", (205.0, 615.0, 0.0)),
    (9, "initial", (92.0, 69.0, 0.0)), (10, "initial", (0.0, 386.0, 0.0)),
    (11, "initial", (140.0, 280.0, 0.0)), (12, "initial", (117.0, 0.0, 0.0)),
    (13, "initial", (50.0, 50.0, 0.0)),
)  # fmt: skip


#: The tests of the envelopes, every one that Soden, Hinton & Kaddour (2002) tabulate for
#: the cases 1 to 6 and 9 (294): the case, the stage, the stresses of the laminate at
#: failure ``(σx, σy, τxy)`` in MPa, and the table and the row of that paper (``"6a:17"``:
#: Table 6a, row 17; ``"9:5.6"``: Table 9, set 5, row 6). The stage is ``"final"``,
#: ``"leakage"`` (the weeping or the jetting of oil through the wall of an unlined ±55° tube,
#: Table 6a) or ``"initial"``: the changes of slope of the quasi-isotropic tubes, which the
#: paper marks only in its Fig. 10 (read from it here within 10 MPa, ``"Fig. 10:1"`` to
#: ``"Fig. 10:7"``). ``σx`` is along the fibres of the laminae (cases 1 to 3) or along the
#: axis of the tubes, ``σy`` across the fibres or around the tubes. As printed, except:
#:
#: * rows 1.10 to 1.14 of Table 2, printed negative, are tensions (its text and its Fig. 2);
#: * the mislabelled columns of Table 2 and of the second set of Table 9 are read by their
#:   words and figures; Table 3 is in the axes of its tubes, wound around, so its hoop
#:   stress is the ``σx`` of the lamina;
#: * the two unlined tubes of Table 6a pulled without pressure (rows 25 and 26, no type of
#:   failure printed) failed finally.
#:
#: Row 17 of Table 6a is kept as printed (605 and 0 MPa), though the figures of both papers
#: plot it at ``σx`` ≈ 60 MPa. Rows 1 to 3 and 21 of Table 3 are the strengths given to the
#: participants. The thick tubes of Table 6c give the stresses at their inner surface, and
#: the biaxial compressions of cases 4 and 6 buckled
EXPERIMENTS = (
    # case 1, Table 1
    (1, "final", (0.0, 40.0, 0.0), "1:1"), (1, "final", (0.0, 26.9, 36.0), "1:2"),
    (1, "final", (0.0, 30.7, 32.3), "1:3"), (1, "final", (0.0, 34.0, 12.8), "1:4"),
    (1, "final", (0.0, 18.0, 51.3), "1:5"), (1, "final", (0.0, -137.8, 0.0), "1:6"),
    (1, "final", (0.0, -142.0, 0.0), "1:7"), (1, "final", (0.0, -132.3, 0.0), "1:8"),
    (1, "final", (0.0, -104.6, 46.7), "1:9"), (1, "final", (0.0, -134.6, 28.9), "1:10"),
    (1, "final", (0.0, -99.4, 64.5), "1:11"), (1, "final", (0.0, -70.5, 96.6), "1:12"),
    (1, "final", (0.0, -122.0, 54.6), "1:13"), (1, "final", (0.0, -44.1, 81.9), "1:14"),
    (1, "final", (0.0, -133.3, 20.7), "1:15"), (1, "final", (0.0, 0.0, 61.2), "1:16"),
    # case 2, Table 2
    (2, "final", (1318.9, 0.0, 0.0), "2:1.1"), (2, "final", (1481.1, 0.0, 0.0), "2:1.2"),
    (2, "final", (1500.7, 0.0, 0.0), "2:1.3"), (2, "final", (1522.8, 0.0, 20.4), "2:1.4"),
    (2, "final", (1376.1, 0.0, 31.0), "2:1.5"), (2, "final", (1480.6, 0.0, 46.9), "2:1.6"),
    (2, "final", (1309.8, 0.0, 56.4), "2:1.7"), (2, "final", (1417.3, 0.0, 68.4), "2:1.8"),
    (2, "final", (1435.4, 0.0, 73.7), "2:1.9"), (2, "final", (983.4, 0.0, 122.3), "2:1.10"),
    (2, "final", (815.6, 0.0, 113.0), "2:1.11"), (2, "final", (716.2, 0.0, 107.7), "2:1.12"),
    (2, "final", (756.9, 0.0, 129.9), "2:1.13"), (2, "final", (172.2, 0.0, 57.8), "2:1.14"),
    (2, "final", (0.0, 0.0, 55.2), "2:1.15"), (2, "final", (0.0, 0.0, 63.5), "2:1.16"),
    (2, "final", (0.0, 0.0, 64.6), "2:1.17"), (2, "final", (0.0, 0.0, 66.5), "2:1.18"),
    (2, "final", (-297.8, 0.0, 104.5), "2:2.1"), (2, "final", (-469.4, 0.0, 94.6), "2:2.2"),
    (2, "final", (-790.1, 0.0, 46.7), "2:2.3"), (2, "final", (-798.7, 0.0, 37.4), "2:2.4"),
    (2, "final", (-854.8, 0.0, 0.0), "2:2.5"), (2, "final", (-939.3, 0.0, 0.0), "2:2.6"),
    (2, "final", (0.0, 0.0, 86.3), "2:3.1"), (2, "final", (0.0, 0.0, 101.3), "2:3.2"),
    (2, "final", (-126.0, 0.0, 94.7), "2:3.3"), (2, "final", (-260.3, 0.0, 85.7), "2:3.4"),
    (2, "final", (-412.4, 0.0, 82.7), "2:3.5"), (2, "final", (-559.6, 0.0, 78.6), "2:3.6"),
    (2, "final", (-678.3, 0.0, 49.6), "2:3.7"), (2, "final", (-659.9, 0.0, 27.2), "2:3.8"),
    (2, "final", (-735.6, 0.0, 0.0), "2:3.9"), (2, "final", (-835.7, 0.0, 0.0), "2:3.10"),
    # case 3, Table 3
    (3, "final", (0.0, 40.0, 0.0), "3:1"), (3, "final", (1280.0, 0.0, 0.0), "3:2"),
    (3, "final", (-800.0, 0.0, 0.0), "3:3"), (3, "final", (1170.0, 35.0, 0.0), "3:4"),
    (3, "final", (1041.0, 29.0, 0.0), "3:5"), (3, "final", (1134.0, 34.0, 0.0), "3:6"),
    (3, "final", (1086.0, 31.0, 0.0), "3:7"), (3, "final", (1181.0, 36.0, 0.0), "3:8"),
    (3, "final", (1029.0, 29.0, 0.0), "3:9"), (3, "final", (1200.0, 37.0, 0.0), "3:10"),
    (3, "final", (1124.0, 33.0, 0.0), "3:11"), (3, "final", (1249.0, -4.0, 0.0), "3:12"),
    (3, "final", (1200.0, -42.0, 0.0), "3:13"), (3, "final", (1138.0, -59.0, 0.0), "3:14"),
    (3, "final", (1115.0, -79.0, 0.0), "3:15"), (3, "final", (906.0, -67.0, 0.0), "3:16"),
    (3, "final", (834.0, -90.0, 0.0), "3:17"), (3, "final", (696.0, -109.0, 0.0), "3:18"),
    (3, "final", (510.0, -121.0, 0.0), "3:19"), (3, "final", (206.0, -136.0, 0.0), "3:20"),
    (3, "final", (0.0, -145.0, 0.0), "3:21"),
    # case 4, Table 4
    (4, "final", (292.3, 312.0, 0.0), "4:1"), (4, "final", (592.3, 157.5, 0.0), "4:2"),
    (4, "final", (730.8, 385.5, 0.0), "4:3"), (4, "final", (557.7, 269.3, 0.0), "4:4"),
    (4, "final", (720.5, 384.0, 0.0), "4:5"), (4, "final", (548.7, 405.0, 0.0), "4:6"),
    (4, "final", (-266.7, 67.5, 0.0), "4:7"), (4, "final", (-268.0, 66.0, 0.0), "4:8"),
    (4, "final", (-264.6, 36.0, 0.0), "4:9"), (4, "final", (628.2, 277.5, 0.0), "4:10"),
    (4, "final", (605.1, 222.0, 0.0), "4:11"), (4, "final", (664.1, 102.0, 0.0), "4:12"),
    (4, "final", (39.9, -107.2, 0.0), "4:13"), (4, "final", (-179.2, -82.4, 0.0), "4:14"),
    (4, "final", (223.8, -78.4, 0.0), "4:15"), (4, "final", (110.3, -91.2, 0.0), "4:16"),
    (4, "final", (-183.3, -78.4, 0.0), "4:17"), (4, "final", (-348.5, -40.0, 0.0), "4:18"),
    (4, "final", (483.7, -44.8, 0.0), "4:19"), (4, "final", (144.4, 299.0, 0.0), "4:20"),
    (4, "final", (61.6, 335.4, 0.0), "4:21"), (4, "final", (667.3, 344.1, 0.0), "4:22"),
    (4, "final", (148.8, 315.6, 0.0), "4:23"), (4, "final", (616.0, 129.6, 0.0), "4:24"),
    (4, "final", (471.0, 336.0, 0.0), "4:25"), (4, "final", (-164.2, 195.0, 0.0), "4:26"),
    (4, "final", (-195.1, 138.0, 0.0), "4:27"), (4, "final", (-115.5, 247.5, 0.0), "4:28"),
    (4, "final", (48.7, 301.5, 0.0), "4:29"), (4, "final", (633.9, 157.5, 0.0), "4:30"),
    (4, "final", (577.5, 202.5, 0.0), "4:31"), (4, "final", (385.0, 351.0, 0.0), "4:32"),
    (4, "final", (474.8, 312.0, 0.0), "4:33"), (4, "final", (577.2, 0.0, 0.0), "4:34"),
    (4, "final", (535.2, 0.0, 0.0), "4:35"), (4, "final", (531.3, 0.0, 0.0), "4:36"),
    (4, "final", (559.5, 0.0, 0.0), "4:37"), (4, "final", (605.7, 0.0, 0.0), "4:38"),
    (4, "final", (531.3, 0.0, 0.0), "4:39"), (4, "final", (559.5, 0.0, 0.0), "4:40"),
    (4, "final", (-346.5, 0.0, 0.0), "4:41"), (4, "final", (-354.2, 0.0, 0.0), "4:42"),
    (4, "final", (0.0, 291.0, 0.0), "4:43"), (4, "final", (0.0, 267.0, 0.0), "4:44"),
    (4, "final", (0.0, 289.5, 0.0), "4:45"), (4, "final", (0.0, -113.6, 0.0), "4:46"),
    (4, "final", (0.0, 312.0, 0.0), "4:47"),
    # case 5, Table 5
    (5, "final", (577.2, 0.0, 0.0), "5:1"), (5, "final", (531.3, 0.0, 0.0), "5:2"),
    (5, "final", (282.3, 0.0, 228.9), "5:3"), (5, "final", (436.3, 0.0, 140.1), "5:4"),
    (5, "final", (513.3, 0.0, 100.8), "5:5"), (5, "final", (462.0, 0.0, 173.4), "5:6"),
    (5, "final", (410.7, 0.0, 251.2), "5:7"), (5, "final", (64.2, 0.0, 199.9), "5:8"),
    (5, "final", (128.3, 0.0, 222.1), "5:9"), (5, "final", (128.3, 0.0, 248.6), "5:10"),
    (5, "final", (192.5, 0.0, 274.2), "5:11"), (5, "final", (256.7, 0.0, 284.5), "5:12"),
    (5, "final", (-346.5, 0.0, 0.0), "5:13"), (5, "final", (-354.2, 0.0, 0.0), "5:14"),
    (5, "final", (0.0, 0.0, 233.2), "5:15"), (5, "final", (320.8, 0.0, 258.9), "5:16"),
    (5, "final", (320.8, 0.0, 261.4), "5:17"), (5, "final", (38.5, 0.0, 231.5), "5:18"),
    (5, "final", (256.7, 0.0, 278.5), "5:19"), (5, "final", (102.6, 0.0, 198.2), "5:20"),
    (5, "final", (154.0, 0.0, 211.0), "5:21"), (5, "final", (205.3, 0.0, 218.7), "5:22"),
    (5, "final", (308.0, 0.0, 283.6), "5:23"), (5, "final", (359.3, 0.0, 206.7), "5:24"),
    (5, "final", (359.3, 0.0, 216.2), "5:25"), (5, "final", (410.7, 0.0, 159.8), "5:26"),
    (5, "final", (462.0, 0.0, 120.5), "5:27"), (5, "final", (513.3, 0.0, 15.4), "5:28"),
    (5, "final", (535.2, 0.0, 0.0), "5:29"), (5, "final", (-256.7, 0.0, 194.8), "5:30"),
    (5, "final", (0.0, 0.0, 265.7), "5:31"), (5, "final", (-64.2, 0.0, 271.7), "5:32"),
    (5, "final", (-154.0, 0.0, 240.9), "5:33"), (5, "final", (-308.0, 0.0, 138.4), "5:34"),
    (5, "final", (-333.7, 0.0, 75.2), "5:35"), (5, "final", (-38.5, 0.0, 238.4), "5:36"),
    (5, "final", (-102.7, 0.0, 269.1), "5:37"), (5, "final", (-154.0, 0.0, 227.3), "5:38"),
    (5, "final", (-192.5, 0.0, 223.8), "5:39"), (5, "final", (-282.3, 0.0, 162.3), "5:40"),
    (5, "final", (-308.0, 0.0, 145.2), "5:41"), (5, "final", (531.3, 0.0, 0.0), "5:42"),
    (5, "final", (559.5, 0.0, 0.0), "5:43"), (5, "final", (605.7, 0.0, 0.0), "5:44"),
    # case 6, Table 9
    (6, "final", (-305.82, 0.0, 0.0), "9:1.1"), (6, "final", (-328.4, 0.0, 0.0), "9:1.2"),
    (6, "final", (-368.43, 0.0, 0.0), "9:1.3"), (6, "final", (-393.06, 0.0, 0.0), "9:1.4"),
    (6, "final", (-281.19, 161.97, 0.0), "9:1.5"), (6, "final", (-369.45, 203.73, 0.0), "9:1.6"),
    (6, "final", (-264.77, 243.46, 0.0), "9:1.7"), (6, "final", (-281.19, 312.73, 0.0), "9:1.8"),
    (6, "final", (-213.46, 387.1, 0.0), "9:1.9"), (6, "final", (-248.35, 399.32, 0.0), "9:1.10"),
    (6, "final", (-300.69, 405.43, 0.0), "9:1.11"), (6, "final", (-232.96, 514.44, 0.0), "9:1.12"),
    (6, "final", (-87.23, 777.26, 0.0), "9:1.13"), (6, "final", (-28.73, 644.83, 0.0), "9:1.14"),
    (6, "final", (428.7, 857.4, 0.0), "9:2.1"), (6, "final", (423.5, 847.1, 0.0), "9:2.2"),
    (6, "final", (38.7, 721.9, 0.0), "9:2.3"), (6, "final", (220.0, 677.1, 0.0), "9:2.4"),
    (6, "final", (202.0, 730.5, 0.0), "9:2.5"), (6, "final", (18.1, 677.6, 0.0), "9:2.6"),
    (6, "final", (46.9, 667.0, 0.0), "9:3.1"), (6, "final", (172.2, 790.0, 0.0), "9:3.2"),
    (6, "final", (35.8, 718.0, 0.0), "9:3.3"), (6, "final", (124.8, 696.0, 0.0), "9:3.4"),
    (6, "final", (54.5, 723.0, 0.0), "9:3.5"), (6, "final", (254.0, 774.0, 0.0), "9:3.6"),
    (6, "final", (450.0, 849.0, 0.0), "9:3.7"), (6, "final", (442.0, 813.0, 0.0), "9:3.8"),
    (6, "final", (504.0, 908.0, 0.0), "9:3.9"), (6, "final", (728.0, 969.0, 0.0), "9:3.10"),
    (6, "final", (-733.0, 0.0, 0.0), "9:4.1"), (6, "final", (-537.0, 0.0, 0.0), "9:4.2"),
    (6, "final", (-640.0, 0.0, 0.0), "9:4.3"), (6, "final", (0.0, 652.0, 0.0), "9:5.1"),
    (6, "final", (0.0, 761.0, 0.0), "9:5.2"), (6, "final", (0.0, 752.0, 0.0), "9:5.3"),
    (6, "final", (0.0, -404.0, 0.0), "9:5.4"), (6, "final", (0.0, -329.0, 0.0), "9:5.5"),
    (6, "final", (-418.0, -304.0, 0.0), "9:5.6"), (6, "final", (-638.0, -190.0, 0.0), "9:5.7"),
    (6, "final", (-275.0, -301.0, 0.0), "9:5.8"), (6, "final", (-187.0, -334.0, 0.0), "9:5.9"),
    (6, "final", (-188.0, -338.0, 0.0), "9:5.10"),
    # case 6, Fig. 10
    (6, "initial", (231.0, 402.0, 0.0), "Fig. 10:1"),
    (6, "initial", (200.0, 352.0, 0.0), "Fig. 10:2"),
    (6, "initial", (172.0, 452.0, 0.0), "Fig. 10:3"),
    (6, "initial", (139.0, 412.0, 0.0), "Fig. 10:4"),
    (6, "initial", (112.0, 402.0, 0.0), "Fig. 10:5"),
    (6, "initial", (44.0, 383.0, 0.0), "Fig. 10:6"),
    (6, "initial", (36.0, 422.0, 0.0), "Fig. 10:7"),
    # case 9, Table 6a
    (9, "leakage", (92.0, 69.0, 0.0), "6a:1"), (9, "leakage", (106.0, 106.0, 0.0), "6a:2"),
    (9, "leakage", (116.0, 137.0, 0.0), "6a:3"), (9, "leakage", (103.0, 134.0, 0.0), "6a:4"),
    (9, "leakage", (124.0, 197.0, 0.0), "6a:5"), (9, "leakage", (122.0, 209.0, 0.0), "6a:6"),
    (9, "leakage", (151.0, 300.0, 0.0), "6a:7"), (9, "leakage", (135.0, 271.0, 0.0), "6a:8"),
    (9, "leakage", (151.0, 302.0, 0.0), "6a:9"), (9, "leakage", (134.0, 268.0, 0.0), "6a:10"),
    (9, "leakage", (196.0, 491.0, 0.0), "6a:11"), (9, "leakage", (205.0, 615.0, 0.0), "6a:12"),
    (9, "final", (257.0, 852.0, 0.0), "6a:13"), (9, "final", (234.0, 775.0, 0.0), "6a:14"),
    (9, "leakage", (234.0, 820.0, 0.0), "6a:15"), (9, "leakage", (133.0, 736.0, 0.0), "6a:16"),
    (9, "leakage", (0.0, 605.0, 0.0), "6a:17"), (9, "leakage", (0.0, 362.0, 0.0), "6a:18"),
    (9, "leakage", (0.0, 410.0, 0.0), "6a:19"), (9, "leakage", (-17.0, 321.0, 0.0), "6a:20"),
    (9, "leakage", (-17.0, 318.0, 0.0), "6a:21"), (9, "leakage", (-47.0, 191.0, 0.0), "6a:22"),
    (9, "leakage", (-129.0, 64.7, 0.0), "6a:23"), (9, "leakage", (-112.5, 110.7, 0.0), "6a:24"),
    (9, "final", (69.0, 0.0, 0.0), "6a:25"), (9, "final", (76.0, 0.0, 0.0), "6a:26"),
    # case 9, Table 6b
    (9, "final", (74.0, 0.0, 0.0), "6b:1"), (9, "final", (62.0, 0.0, 0.0), "6b:2"),
    (9, "final", (143.0, 107.0, 0.0), "6b:3"), (9, "final", (198.0, 198.0, 0.0), "6b:4"),
    (9, "final", (280.0, 331.0, 0.0), "6b:5"), (9, "final", (288.0, 374.0, 0.0), "6b:6"),
    (9, "final", (332.0, 525.0, 0.0), "6b:7"), (9, "final", (349.0, 599.0, 0.0), "6b:8"),
    (9, "final", (365.0, 723.0, 0.0), "6b:9"), (9, "final", (368.0, 736.0, 0.0), "6b:10"),
    (9, "final", (370.0, 741.0, 0.0), "6b:11"), (9, "final", (358.0, 717.0, 0.0), "6b:12"),
    (9, "final", (375.0, 750.0, 0.0), "6b:13"), (9, "final", (334.0, 835.0, 0.0), "6b:14"),
    (9, "final", (321.0, 803.0, 0.0), "6b:15"), (9, "final", (305.0, 914.0, 0.0), "6b:16"),
    (9, "final", (283.0, 939.0, 0.0), "6b:17"), (9, "final", (262.0, 867.0, 0.0), "6b:18"),
    (9, "final", (263.0, 921.0, 0.0), "6b:19"), (9, "final", (148.0, 817.0, 0.0), "6b:20"),
    (9, "final", (138.0, 761.0, 0.0), "6b:21"), (9, "final", (67.0, 676.0, 0.0), "6b:22"),
    (9, "final", (0.0, 516.0, 0.0), "6b:23"), (9, "final", (0.0, 594.0, 0.0), "6b:24"),
    (9, "final", (0.0, 638.0, 0.0), "6b:25"), (9, "final", (0.0, 622.0, 0.0), "6b:26"),
    (9, "final", (0.0, 544.0, 0.0), "6b:27"), (9, "final", (-27.0, 492.0, 0.0), "6b:28"),
    (9, "final", (-65.0, 256.0, 0.0), "6b:29"), (9, "final", (-115.5, 114.3, 0.0), "6b:30"),
    # case 9, Table 6c
    (9, "final", (-347.0, -680.0, 0.0), "6c:1"), (9, "final", (-365.0, -709.0, 0.0), "6c:2"),
    (9, "final", (-366.0, -715.0, 0.0), "6c:3"), (9, "final", (-409.0, -798.0, 0.0), "6c:4"),
    (9, "final", (-430.0, -836.0, 0.0), "6c:5"), (9, "final", (-417.0, -807.0, 0.0), "6c:6"),
    (9, "final", (-457.0, -888.0, 0.0), "6c:7"), (9, "final", (-152.0, 2.5, 0.0), "6c:8"),
    (9, "final", (-149.0, 2.5, 0.0), "6c:9"), (9, "final", (-195.0, -94.0, 0.0), "6c:10"),
    (9, "final", (-273.0, -269.0, 0.0), "6c:11"), (9, "final", (-267.0, -260.0, 0.0), "6c:12"),
    (9, "final", (-329.0, -403.0, 0.0), "6c:13"), (9, "final", (-320.0, -540.0, 0.0), "6c:14"),
    (9, "final", (-352.0, -520.0, 0.0), "6c:15"), (9, "final", (-406.0, -693.0, 0.0), "6c:16"),
    (9, "final", (-235.0, -557.0, 0.0), "6c:17"), (9, "final", (-249.0, -588.0, 0.0), "6c:18"),
    (9, "final", (-312.0, -769.0, 0.0), "6c:19"), (9, "final", (-282.0, -705.0, 0.0), "6c:20"),
    (9, "final", (-174.0, -476.0, 0.0), "6c:21"), (9, "final", (-186.0, -549.0, 0.0), "6c:22"),
    (9, "final", (-96.0, -384.0, 0.0), "6c:23"), (9, "final", (-57.0, -289.0, 0.0), "6c:24"),
    (9, "final", (-42.0, -276.0, 0.0), "6c:25"), (9, "final", (-53.0, -339.0, 0.0), "6c:26"),
)  # fmt: skip


def scores(criterion: str | None = None, *, cooled: bool = False, tests=None,
           **kwargs) -> list[dict]:  # fmt: skip
    """The strengths of tests predicted by a criterion, as the exercise ranked its theories:
    along the stresses of each test, the first ply failure for an ``"initial"`` failure or a
    ``"leakage"`` and the last for a ``"final"`` one, and the ratio of the predicted stress
    to the measured one (1 a perfect prediction; ``inf`` where the laminate does not fail).
    ``tests``: :data:`TESTS` (the ranking cases of the exercise, by default),
    :data:`EXPERIMENTS` (every test of its envelopes) or rows of the same form, ``(case,
    stage, (σx, σy, τxy) in MPa, ...)``. ``cooled``: with the residual stresses of the cure
    (:func:`cooling`). One dict per test, in their order: ``case``, ``stage``, ``measured``
    (MPa), ``predicted`` (MPa), ``ratio``."""
    out = []
    for case, stage, measured, *_ in TESTS if tests is None else tests:
        if stage not in ("initial", "leakage", "final"):
            raise ValueError(f"stage: initial, leakage or final, got {stage!r}")
        lam = laminate(case)
        stress = np.asarray(measured, dtype=float)
        size = float(np.linalg.norm(stress))
        factor = failure_stress(lam, stress / size * 1e6,
                                stage="last" if stage == "final" else "first",
                                criterion=criterion,
                                temperature=cooling(case) if cooled else 0.0,
                                **kwargs)  # fmt: skip
        predicted = tuple(float(v) for v in factor * stress / size)
        out.append({"case": case, "stage": stage, "measured": tuple(measured),
                    "predicted": predicted, "ratio": factor / size})  # fmt: skip
    return out
