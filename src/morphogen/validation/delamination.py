"""The tests of delamination of Camanho & Dávila (2002) against the plies as solid-like shells
and their cohesive interfaces (:mod:`morphogen.laminates.delamination`).

Camanho & Dávila (2002, NASA/TM-2002-211737, a work of the U.S. Government) simulate the
double cantilever beam of a T300/977-2 carbon–epoxy laminate tested by Morais et al.
(their Table 1: ``[0]₂₄``, 150 mm long, 20 mm wide, two arms of 1.98 mm, a precrack of 55
mm; ``E₁₁ = 150``, ``E₂₂ = E₃₃ = 11``, ``G₁₂ = G₁₃ = 6``, ``G₂₃ = 3.7`` GPa, ``ν₁₂ = ν₁₃ =
0.25``, ``ν₂₃ = 0.45``, ``G_Ic = 0.268`` kJ/m², ``T = 45`` MPa; the largest load measured
62.52 N, theirs 63.11 N), and the double cantilever beam, the end-notched flexure and the
mixed-mode bending tests of AS4/PEEK of Reeder & Crews (their Table 2: 102 mm long, 25.4 mm
wide, two arms of 1.56 mm; ``E₁₁ = 122.7``, ``E₂₂ = E₃₃ = 10.1``, ``G₁₂ = G₁₃ = 5.5``,
``G₂₃ = 3.7`` GPa, ``ν₁₂ = ν₁₃ = 0.25``, ``ν₂₃ = 0.45``, ``G_Ic = 0.969``, ``G_IIc = 1.719``
kJ/m², ``T = 80``, ``S = 100`` MPa, penalty ``10⁶`` N/mm³; their Table 3: the toughness and
the precrack of each mode ratio; their Table 4: the largest loads measured and theirs, and
those of the journal version, Camanho, Dávila & de Moura 2003, Table 3, a finer model;
their Table 5: the levers). The exponent of Benzeggagh & Kenane is fitted to their Table 3
(:func:`bk_exponent`; they give 2.284).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "AS4_PEEK",
    "CASES",
    "T300_977",
    "T300_DCB",
    "Case",
    "bk_exponent",
    "predict",
    "predict_t300",
    "table",
]


def _ply(name, e1, e2, g12, g23, nu12, thickness):
    from morphogen.laminates.plies import Ply

    return Ply.orthotropic(name, E1=e1, E2=e2, G12=g12, nu12=nu12, thickness=thickness,
                           density=1.6e-9, G23=g23)  # fmt: skip


#: AS4/PEEK (Camanho & Dávila 2002, Table 2; MPa, mm): one arm of 1.56 mm
AS4_PEEK = _ply("AS4/PEEK", 122.7e3, 10.1e3, 5.5e3, 3.7e3, 0.25, 1.56)
#: T300/977-2 (their Table 1): one arm of 1.98 mm
T300_977 = _ply("T300/977-2", 150.0e3, 11.0e3, 6.0e3, 3.7e3, 0.25, 1.98)


@dataclass(frozen=True)
class Case:
    """A test: its ``kind`` (``"dcb"``, ``"enf"``, ``"mmb"``), mode ratio ``G_II / G_T``,
    toughness at that ratio, precrack, lever (mixed-mode bending), the largest load
    measured, that of Camanho & Dávila's model (2002) and that of the journal version
    (Camanho, Dávila & de Moura 2003, their Table 3: 150 interface elements along the
    length, 4 across), in N."""

    name: str
    kind: str
    ratio: float
    toughness: float
    precrack: float
    lever: float | None
    measured: float
    their_model: float
    their_journal: float


#: The tests of AS4/PEEK (their Tables 3, 4 and 5; the levers of their numerical models)
CASES = (
    Case("DCB", "dcb", 0.0, 0.969, 32.9, None, 147.11, 153.27, 155.3),
    Case("MMB 20 %", "mmb", 0.2, 1.103, 33.7, 109.4, 108.09, 86.95, 99.9),
    Case("MMB 50 %", "mmb", 0.5, 1.131, 34.1, 44.4, 275.35, 236.60, 274.5),
    Case("MMB 80 %", "mmb", 0.8, 1.376, 31.4, 28.4, 518.66, 479.86, 502.0),
    Case("ENF", "enf", 1.0, 1.719, 39.3, None, 733.96, 695.94, 697.6),
)
#: The double cantilever beam of T300/977-2 (Morais et al.; their section on it)
T300_DCB = {"length": 150.0, "width": 20.0, "arm": 1.98, "precrack": 55.0, "toughness": 0.268,
            "strength": 45.0, "measured": 62.52, "their_model": 63.11}  # fmt: skip
HALF_SPAN, WIDTH, ARM, LENGTH = 51.0, 25.4, 1.56, 102.0


def bk_exponent(cases=CASES) -> float:
    """The exponent ``η`` of Benzeggagh & Kenane fitted to the toughness of the mixed modes
    by least squares on ``G_c = G_Ic + (G_IIc − G_Ic) (G_II/G_T)^η`` (2.284, as the paper)."""
    from scipy.optimize import minimize_scalar

    g1 = next(c.toughness for c in cases if c.ratio == 0.0)
    g2 = next(c.toughness for c in cases if c.ratio == 1.0)
    mixed = [c for c in cases if 0.0 < c.ratio < 1.0]
    r = np.array([c.ratio for c in mixed])
    g = np.array([c.toughness for c in mixed])

    def misfit(e):
        return float(((g1 + (g2 - g1) * r**e - g) ** 2).sum())

    out = minimize_scalar(misfit, bounds=(0.1, 10.0), method="bounded", options={"xatol": 1e-8})
    return float(out.x)


def predict(case: Case, *, size: float = 0.5, eta: float | None = None, steps: int = 30,
            control=None):  # fmt: skip
    """The response of one of the :data:`CASES`: its specimen (elements of ``size`` along
    the way of the delamination), the bilinear law of the paper (``eta`` fitted by default),
    followed past its peak under the control of the dissipation (the nonlinear measure of
    Verhoosel et al. 2009). The result
    (:class:`~morphogen.laminates.delamination.DelaminationResult`) and its peak, the
    largest load before the crack reaches the mid-span."""
    from morphogen.fracture.cohesive import Bilinear
    from morphogen.fracture.control import DissipationControl
    from morphogen.laminates import delamination as dl

    eta = bk_exponent() if eta is None else eta
    law = Bilinear(1e6, 80.0, 100.0, 0.969, 1.719, eta=eta)
    gc = case.toughness
    # the dissipation of Verhoosel et al. (2009), which the rotations of the arms do not blur
    control = control or DissipationControl(switch=1.0, step=2.0, max_step=0.5 * gc * WIDTH * size,
                                            iterations=12, max_steps=400,
                                            measure="nonlinear")  # fmt: skip
    common = {"width": WIDTH, "thickness": 2 * ARM, "precrack": case.precrack, "law": law,
              "size": size}  # fmt: skip
    if case.kind == "dcb":
        spec = dl.double_cantilever_beam(AS4_PEEK.with_thickness(ARM), length=LENGTH, **common)
        _, opening = dl.dcb_force(AS4_PEEK, width=WIDTH, arm=ARM, crack=case.precrack,
                                  toughness=gc)  # fmt: skip
        res = spec.run(2.5 * float(opening), steps, control=control, max_newton=40)
    elif case.kind == "enf":
        spec = dl.end_notched_flexure(AS4_PEEK, half_span=HALF_SPAN, **common)
        res = spec.run(5.0, steps, control=control, max_newton=40)
    else:
        spec = dl.mixed_mode_bending(AS4_PEEK, half_span=HALF_SPAN, lever=case.lever, **common)
        gi, gii = dl.mmb_rates(AS4_PEEK, width=WIDTH, arm=ARM, crack=case.precrack,
                               half_span=HALF_SPAN, lever=case.lever)  # fmt: skip
        res = spec.run(1.5 * math.sqrt(gc / (gi + gii)), steps, control=control, max_newton=40)
    return res, res.peak_before(HALF_SPAN - 2.0)


def table(cases=CASES, **options) -> list[dict]:
    """One row per test: the largest load predicted, that measured and that of the paper's
    model, and the errors."""
    rows = []
    for case in cases:
        _, peak = predict(case, **options)
        rows.append({"test": case.name, "ratio": case.ratio, "predicted": peak,
                     "measured": case.measured, "their_model": case.their_model,
                     "error": peak / case.measured - 1.0,
                     "their_error": case.their_model / case.measured - 1.0,
                     "journal_error": case.their_journal / case.measured - 1.0})  # fmt: skip
    return rows


def predict_t300(*, size: float = 0.5, steps: int = 30, control=None):
    """The double cantilever beam of T300/977-2 (Morais et al.; Camanho & Dávila 2002): the
    result and its largest load, against :data:`T300_DCB`."""
    from morphogen.fracture.cohesive import Bilinear
    from morphogen.fracture.control import DissipationControl
    from morphogen.laminates import delamination as dl

    d = T300_DCB
    law = Bilinear(1e6, d["strength"], d["strength"], d["toughness"], d["toughness"])
    spec = dl.double_cantilever_beam(T300_977, length=d["length"], width=d["width"],
                                     thickness=2 * d["arm"], precrack=d["precrack"], law=law,
                                     size=size)  # fmt: skip
    _, opening = dl.dcb_force(T300_977, width=d["width"], arm=d["arm"], crack=d["precrack"],
                              toughness=d["toughness"])  # fmt: skip
    control = control or DissipationControl(switch=0.5, step=1.0,
                                            max_step=0.5 * d["toughness"] * d["width"] * size,
                                            iterations=12, max_steps=400,
                                            measure="nonlinear")  # fmt: skip
    res = spec.run(2.0 * float(opening), steps, control=control, max_newton=40)
    return res, res.peak_before(d["precrack"] + 0.4 * (d["length"] - d["precrack"]))
