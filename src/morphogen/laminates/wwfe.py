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
#: two axes (the first the vertical one of the exercise's plots)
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
#: these are the ranking cases of the exercise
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


def scores(criterion: str | None = None, *, cooled: bool = False, **kwargs) -> list[dict]:
    """The strengths of :data:`TESTS` predicted by a criterion, as the exercise ranked its
    theories: along the stresses of each test, the first ply failure for an ``"initial"``
    failure and the last for a ``"final"`` one, and the ratio of the predicted stress to
    the measured one (1 a perfect prediction; ``inf`` where the laminate does not fail).
    ``cooled``: with the residual stresses of the cure (:func:`cooling`). One dict per
    test: ``case``, ``stage``, ``measured`` (MPa), ``predicted`` (MPa), ``ratio``."""
    out = []
    for case, stage, measured in TESTS:
        lam = laminate(case)
        stress = np.asarray(measured, dtype=float)
        size = float(np.linalg.norm(stress))
        factor = failure_stress(lam, stress / size * 1e6,
                                stage="first" if stage == "initial" else "last",
                                criterion=criterion,
                                temperature=cooling(case) if cooled else 0.0,
                                **kwargs)  # fmt: skip
        predicted = tuple(float(v) for v in factor * stress / size)
        out.append({"case": case, "stage": stage, "measured": tuple(measured),
                    "predicted": predicted, "ratio": factor / size})  # fmt: skip
    return out
