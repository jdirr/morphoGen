"""Confined sheets with holes of two sizes: Florijn et al. (2014, 2016) and Dal & Göktepe (2027).

A slab of silicone rubber 35 mm thick with 5 x 5 holes of 9.5 and 7.5 mm in turn, squeezed
between lateral clamps and then pressed, changes its response with the squeeze: monotonic,
falling, hysteretic, monotonic again. Florijn, Coulais and van Hecke measured it and set the
limits between these regimes; Dal and Göktepe computed thin sheets of the same holes. The case
sets the confined sheet of :mod:`morphogen.snapping` against both.

**The published numbers** are in ``FLORIJN`` (the sheet, the squeezes of the four tests and
their regimes, the three limits, the laws of the fall of the stress and of the width of the
falling branch near the first limit), in ``THICKNESS`` and ``DIFFERENCE`` (the first limit,
``ε_x`` and ``ε_y``, against the thickness of the ligaments and the difference of the diameters:
read on Figs. 8 and 9 of the accepted manuscript, to about 0.003 in ``ε_x`` and 5 % in ``ε_y``)
and in ``DAL_GOKTEPE`` (the energies of the squeeze that they give). Lengths in mm, moduli in
MPa.

**The slab in three dimensions** is in ``SOLID``: the scaled stress of the slab of 35 mm, half of
its thickness meshed, computed for this case with CalculiX 2.21 (15-node wedges on the triangles
of :meth:`~morphogen.snapping.Biholar.mesh`, the neo-Hookean law of a Poisson's ratio of 0.499,
the lateral displacement of arcs of 1.1 mm of the side holes imposed, no contact), against which
the plane models of the package are judged: the faces of the slab are free across its thickness,
its middle is not. These runs step the displacement of the press, without arc length: at 0.17 they
stop at a strain of 0.0226, where the stress has started to drop and the steps no longer converge,
which is read as the snap of the regime (iii); the path past it is not known.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..snapping import ConfinedBiholar, Response, Transitions

#: Florijn et al. (2016), sheet of ``t = 0.15`` and ``χ = 0.2``: lengths in mm, modulus in MPa;
#: the lateral strains of the tests and their regimes; the limits (i)-(ii), (ii)-(iii),
#: (iii)-(iv); ``fall``: ``ΔS = a (ε_x - ε_0)^(3/2)``, ``width``: ``ε^w = b (ε_x - ε_0)^(1/2)``
FLORIJN = {
    "pitch": 10.0, "large": 9.5, "small": 7.5, "rows": 5, "columns": 5,
    "below": 9.2, "above": 15.0,  # read on Fig. 1(a)
    "thickness": 35.0, "young": 0.22, "arc": 1.1,
    "tests": {0.0: "i", 0.158: "ii", 0.178: "iii", 0.218: "iv"},
    "limits": (0.143, 0.163, 0.180), "nose": 0.019,
    "fall": 0.117, "width": 0.128, "error": 0.0025,
}  # fmt: skip

#: the first limit against ``t`` at ``χ = 0.2``: ``(t, ε_x, ε_y)`` (Florijn et al. 2016, Fig. 8)
THICKNESS = (
    (0.025, 0.020, 0.0025), (0.05, 0.040, 0.006), (0.075, 0.062, 0.009), (0.1, 0.085, 0.0125),
    (0.125, 0.112, 0.016), (0.15, 0.143, 0.0195), (0.175, 0.177, 0.0225),
)  # fmt: skip

#: the first limit against ``χ`` at ``t = 0.15``: ``(χ, ε_x, ε_y)`` (Florijn et al. 2016, Fig. 9)
DIFFERENCE = (
    (0.125, 0.200, -0.009), (0.15, 0.175, 0.005), (0.175, 0.157, 0.014), (0.2, 0.143, 0.0195),
    (0.3, 0.113, 0.035), (0.4, 0.097, 0.049), (0.5, 0.083, 0.070), (0.6, 0.066, 0.098),
)  # fmt: skip

#: Dal & Göktepe (2027): the thin sheet squeezed by rods without friction, its plates free;
#: ``energies``: ``(pitch, ε_x)``: the energy of the squeeze (mJ per mm of thickness)
DAL_GOKTEPE = {
    "large": 9.5, "small": 7.5, "ends": 7.0, "shear": 0.073, "rod": 1.2,
    "energies": {(10.10, 0.158): 0.614},
}  # fmt: skip

#: The slab of 35 mm in three dimensions (see the module): for each ``ε_x``, ``(ε_y, S)``
SOLID = {
    0.14: ((0.0, -3.744e-4), (0.0171, 5.235e-5), (0.0181, 6.06e-5), (0.0191, 6.87e-5),
           (0.0262, 1.17e-4), (0.04, 2.55e-4)),
    0.155: ((0, -4.124e-4), (0.001, -3.762e-4), (0.002, -3.404e-4), (0.00348, -2.872e-4),
            (0.00576, -2.093e-4), (0.00912, -9.866e-5), (0.01312, 1.295e-5), (0.01712, 5.659e-5),
            (0.01812, 4.687e-5), (0.01912, 3.030e-5), (0.02064, 5.815e-6), (0.0212, -1.430e-6),
            (0.02176, -7.885e-6), (0.0226, -1.565e-5), (0.02384, -2.342e-5), (0.02576, -2.810e-5),
            (0.0286, -2.383e-5), (0.0296, -1.936e-5), (0.0306, -1.431e-5), (0.03212, -5.102e-6),
            (0.03436, 1.177e-5), (0.03772, 4.250e-5), (0.04, 6.604e-5)),
    0.17: ((0, -4.682e-4), (0.001, -4.303e-4), (0.002, -3.925e-4), (0.003, -3.547e-4),
           (0.00452, -2.983e-4), (0.00676, -2.140e-4), (0.01012, -8.889e-5), (0.01412, 5.598e-5),
           (0.01812, 1.930e-4), (0.02212, 2.910e-4), (0.02236, 2.857e-4), (0.02244, 2.794e-4),
           (0.02248, 2.690e-4), (0.0226, 2.676e-4)),
}  # fmt: skip


def florijn_sheet(plane: str = "generalized", t: float = 0.15, chi: float = 0.2,
                  **options) -> ConfinedBiholar:  # fmt: skip
    """The sheet of Florijn et al. (2016) with ligaments of ``t`` and a difference of
    diameters of ``chi`` (in pitches), its displacement held along x on arcs of its side
    holes as in their computations: ``plane`` as in :class:`~morphogen.snapping.Rubber`;
    ``options``: those of :class:`~morphogen.snapping.ConfinedBiholar`."""
    from ..snapping import Biholar, ConfinedBiholar, Rubber

    f = FLORIJN
    geometry = Biholar.of(t, chi, f["pitch"], rows=f["rows"], columns=f["columns"],
                          below=f["below"], above=f["above"])  # fmt: skip
    return ConfinedBiholar(geometry, Rubber(f["young"], plane=plane), arc=f["arc"], **options)


def dal_goktepe_sheet(pitch: float = 10.1, **options) -> ConfinedBiholar:
    """The sheet of Dal & Göktepe (2027), thin and squeezed by rods, its plates free during
    the squeeze: per mm of thickness."""
    from ..snapping import Biholar, ConfinedBiholar, Rubber

    d = DAL_GOKTEPE
    geometry = Biholar(pitch, d["large"], d["small"], below=d["ends"], above=d["ends"])
    options = {"hold": "rods", "rod": d["rod"], "plates": "free", **options}
    return ConfinedBiholar(geometry, Rubber(3.0 * d["shear"], plane="stress"), **options)


def published_regime(squeeze: float) -> str:
    """The regime that the limits of Florijn et al. (2016) give at ``ε_x = squeeze``."""
    return ("i", "ii", "iii", "iv")[int(np.searchsorted(FLORIJN["limits"], squeeze, "right"))]


def solid_regime(squeeze: float) -> str:
    """The regime of the slab in three dimensions (``SOLID``): ``"i"`` when its stress grows
    all along, ``"iii"`` when it drops without a step of the strain, ``"ii"`` otherwise."""
    strain, stress = np.array(SOLID[squeeze]).T
    slope = np.diff(stress) / np.diff(strain)
    if slope.min() > 0.0:
        return "i"
    return "iii" if slope.min() < -0.05 else "ii"


@dataclass(frozen=True)
class Comparison:
    """The computed sheet against the published one: the ``limits`` computed
    (:class:`~morphogen.snapping.Transitions`), their ``shift`` from the published ones
    (``ε_x``), and ``responses``: the computed response at each published squeeze moved by the
    ``shift`` of the first limit, with the published regime."""

    limits: Transitions
    shift: tuple[float, float]
    responses: list[tuple[str, Response]] = field(default_factory=list, repr=False)

    @property
    def agree(self) -> bool:
        """Whether every response has the published regime."""
        return all(regime == r.regime for regime, r in self.responses)

    def report(self) -> str:
        """The comparison in a few lines of text."""
        falls, turns, _ = FLORIJN["limits"]
        lines = [f"limit (i)-(ii):   {self.limits.falls:.3f} (published {falls:.3f})",
                 f"limit (ii)-(iii): {self.limits.turns:.3f} (published {turns:.3f})",
                 f"the stress falls from a vertical strain of {self.limits.strain:.4f} "
                 f"(published {FLORIJN['nose']:.3f})"]  # fmt: skip
        lines += [f"squeeze {r.squeeze:.3f}: regime ({r.regime}), published ({regime}), energy of "
                  f"a cycle {r.reading.loop:.3g} mJ/mm"
                  for regime, r in self.responses]  # fmt: skip
        return "\n".join(lines)


def compare(plane: str = "generalized", tests: bool = True, **options) -> Comparison:
    """The limits of the sheet of Florijn et al. in a plane model against theirs and, with
    ``tests``, its responses at their squeezes, moved by the shift of the first limit (a few
    minutes with the default mesh)."""
    from ..snapping import transitions

    sheet = florijn_sheet(plane, **options)
    found = transitions(sheet, 0.10, 0.165)
    falls, turns, _ = FLORIJN["limits"]
    shift = (found.falls - falls, found.turns - turns)
    responses = []
    for squeeze, regime in FLORIJN["tests"].items() if tests else ():
        at = max(0.0, squeeze + shift[0]) if squeeze else 0.0
        responses.append((regime, sheet.compress(at)))
    return Comparison(found, shift, responses)
