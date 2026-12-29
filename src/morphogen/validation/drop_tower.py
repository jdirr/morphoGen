"""Drops of a striker on soft printed lattices: the drop-tower tests of Zhai, Heye-Smith, Mao
and Arruda (2026), against which morphoGen's drop tests are set.

The specimen is a re-entrant lattice of a soft photopolymer (DM-3.0), printed in one piece
with a stiff plate on its top: eleven columns of bow-ties, ribs a ninth of their length
thick, 30 mm high and 30 mm deep. It stands on a platen whose load cell records the force
that it passes on; a guided weight falls on it at three speeds, the impact momenta ``M*`` =
10.5, 34 and 103 of the paper. The polymer relaxes from 1.5 GPa to about 1 MPa over seven
decades of time, within which the impacts fall.

What the paper gives, and what is made of it here:

* :data:`RELAXATION`: the ten terms of its relaxation modulus (Table 4), :data:`RUBBER` the
  neo-Hookean law of the relaxed solid (Table 5: ``μ0`` = 0.2 MPa, ``K0`` = 1 GPa);
* :data:`TESTS`: for each impact, the means of the dimensionless peak force ``F* = F l / (N m
  v^2)`` and impulse ``I* = I / (N m v)`` of nine tests and of the paper's explicit
  computations (Fig. 6), and what was **digitised** here on the curves of force of Figs. 3 to
  5 (one typical test for each impact): the peak and its time, and the peak of the
  computation. These readings are good to about 2 %;
* the mass and the speeds of the striker are **inferred**: the paper gives neither. The mass
  is the force of the weight at rest on the specimen at the end of the records (2.2 to
  2.5 N: 0.25 kg); the speeds are those that turn the ``F*`` of the computations into the
  peaks of their curves. The same formula on the tests gives them within 3 %
  (:func:`inferred_speed`). The peak of the force rests on ``m v^2``, which the paper fixes;
  a mass off by a fifth at the same ``m v^2`` moves it by 5 % at most;
* the drawings show 5.5 layers of cells where the text counts 6.5, and the 24.8 g of the
  specimen are a third to a half more than its ribs and plate weigh at their nominal
  thickness; the drawings and the nominal thickness are kept.

**Two readings of the solid.** The relaxed modulus of the measured series is 1.2 MPa (Table
2); that of the hyperelastic law, by the formula of the paper, 0.6 MPa. The paper does not
say which one its computations keep. ``"hyperelastic"`` (default) relaxes to the hyperelastic
law, the *shares* of the terms those of the series: 0.83 GPa at once for these deep ribs;
``"measured"`` takes the measured moduli as they are, 1.7 times as stiff at once. On the slowest
impact, the first gives a peak 23 % above that of the paper's own computation, the second
96 %: the choice rests on that comparison.

**The model** (:func:`specimen`, :func:`impact`): the ribs as beams in large rotations
(:class:`~morphogen.lattices.nonlinear.NonlinearFrame`) with the plane-strain modulus of the
polymer, whose shear relaxes and whose bulk does not, rigid where they meet (:data:`JOINT`);
the plate rigid, the feet free to slide, the striker one mass
(:func:`~morphogen.dynamics.drop_test`). The ribs do not see each other: :func:`clearance`
tells when they would touch, only in the fastest impact and after its peak; beyond, the
stroke of the model is not that of the specimen.

**What it finds** (:func:`compare`; nothing is fitted on a test). The peaks are 26, 26 and
15 % above those of the tests, and come a quarter to two fifths earlier. Their growth with
the speed is that of the tests: 2.5 and 4.7 times the slowest one, 2.5 and 5.1 measured, where
the stiffness of the lattice alone (:func:`estimate`) gives 2.9 and 7.9: the ribs buckle and
cap the force. The peaks hang on the thickness of the ribs, which the paper gives as drawn and
not as printed: they go as its power 2.2 (the slowest) to 3 (the fastest), so that 0.05 mm less
(0.30 mm for 0.35) would bring them 10, 16 and 27 % below the tests, and 0.05 mm more 68 to
76 % above. Beams that run to the points where their axes meet (``joints=0``) come within 6 %
of the tests, but for a wrong reason: they make the lattice a fifth softer than its own finite
elements.

:data:`BEST_CELLS`: the ten pixelated cells that pass on the least of a drop in a later study
of the same group (Zhai et al., Int. J. Mech. Sci. 2026), among the 1,663 of
:func:`morphogen.design.pixel_quadrants`.
"""

from __future__ import annotations

import math

import numpy as np

SOURCES = (
    "X. Zhai, K. Heye-Smith, X. Mao, E. M. Arruda (2026), Extreme Mechanics Letters 86, 102492, "
    "doi:10.1016/j.eml.2026.102492 (the tests)",
    "X. Zhai, X. Mao, E. M. Arruda (2026), International Journal of Solids and Structures 324, "
    "113659, doi:10.1016/j.ijsolstr.2025.113659 (the dimensionless numbers)",
    "X. Zhai, J. Khan, E. Bondi-Kelly, A. Rodríguez, E. M. Arruda (2026), International Journal "
    "of Mechanical Sciences, 112383, "
    "doi:10.1016/j.ijmecsci.2026.112383 (the pixelated cells)",
)
#: The terms of the relaxation modulus of the polymer DM-3.0: moduli (MPa) and times (s)
RELAXATION = (
    (350.0, 1.3e-6), (160.0, 4.4e-6), (300.0, 1.7e-5), (320.0, 1.0e-4), (250.0, 6.3e-4),
    (120.0, 3.9e-3), (7.0, 1.4e-2), (30.0, 2.9e-2), (5.5, 1.8e-1), (1.6, 1.2),
)  # fmt: skip
#: Its relaxed modulus (MPa) by its series (Table 2)
RELAXED = 1.2
#: The neo-Hookean law of the relaxed solid: its shear and bulk moduli (MPa)
RUBBER = {"shear": 0.2, "bulk": 1000.0}
#: The lattice (mm): the length of the inclined ribs (the horizontal ones are twice as long),
#: the ratio of their length to their thickness, the columns, the half layers of the drawings,
#: the depth
LATTICE = {"rib": 53.5 / 17.0, "slenderness": 9.0, "columns": 11, "levels": 11, "depth": 30.0}
#: The thickness of the ribs (mm), nominal
THICKNESS = LATTICE["rib"] / LATTICE["slenderness"]
#: The length of the rigid ends of the beams at their nodes, over the thickness: with it, the
#: frame has the stiffness of plane-strain finite elements of the whole specimen, 204 N/mm
JOINT = 0.4
#: The number of the paper that divides its forces and impulses
LAYERS = 9.5
#: The mass of the striker, inferred (kg)
STRIKER_MASS = 0.25
#: The impacts by their momentum ``M*``: the inferred speed (m/s), ``F*`` and ``I*`` of the
#: tests and of the paper's computations, the peak (N) and its time (s) digitised on a test,
#: the peak digitised on the computation
TESTS = {
    10.5: {"speed": 0.242, "force": 0.267, "impulse": 0.134, "computed_force": 0.2716,
           "computed_impulse": 0.138, "peak": 11.76, "peak_time": 4.6e-3,
           "computed_peak": 12.02},
    34.0: {"speed": 0.746, "force": 0.0710, "impulse": 0.124, "computed_force": 0.0657,
           "computed_impulse": 0.138, "peak": 28.89, "peak_time": 3.04e-3,
           "computed_peak": 27.58},
    103.0: {"speed": 2.07, "force": 0.0197, "impulse": 0.118, "computed_force": 0.0174,
            "computed_impulse": 0.135, "peak": 60.19, "peak_time": 2.49e-3,
            "computed_peak": 56.24},
}  # fmt: skip
#: The readings of the solid (see the module)
READINGS = ("hyperelastic", "measured")
#: The ten pixelated cells that pass on the least impulse and force of a drop (Int. J. Mech.
#: Sci. 2026), from the best: their quadrants, row by row from the top
BEST_CELLS = (
    "1000/1111/0001/0001", "1000/1111/0101/0001", "1000/1111/1001/0001", "1000/1100/0111/0001",
    "1100/0100/0111/0001", "1000/1111/0011/0001", "1100/0111/0101/0001", "1000/1101/0111/0001",
    "1000/1110/0111/0001", "1100/0101/0111/0001",
)  # fmt: skip


def _test(momentum: float) -> dict:
    if momentum not in TESTS:
        raise ValueError(f"momentum: one of {list(TESTS)}, got {momentum!r}")
    return TESTS[momentum]


def inferred_speed(momentum: float, *, computed: bool = True) -> float:
    """The speed (m/s) that turns the dimensionless peak force of the paper into the peak
    (N) digitised on its curves, for the inferred mass: ``v^2 = F l / (F* N m)``; from the
    computation of the paper or from its test."""
    test = _test(momentum)
    peak, star = ("computed_peak", "computed_force") if computed else ("peak", "force")
    length = 1e-3 * LATTICE["rib"]
    return math.sqrt(test[peak] * length / (test[star] * LAYERS * STRIKER_MASS))


def solid(reading: str = "hyperelastic"):
    """The relaxation of the plane-strain modulus of the polymer (MPa, s), a
    :class:`~morphogen.homogenization.harmonic.PronySeries`: that of ribs much deeper than
    thick, ``4 μ (3 K + μ) / (3 K + 4 μ)``, whose shear modulus relaxes with the terms of the
    series and whose bulk modulus does not, fitted on the same times (to 1e-4)."""
    from morphogen.homogenization.harmonic import prony_series

    if reading not in READINGS:
        raise ValueError(f"reading: one of {READINGS}, got {reading!r}")
    moduli, times = np.array(RELAXATION).T
    sudden = moduli.sum() + RELAXED
    share = moduli / sudden
    shear = RUBBER["shear"] * sudden / RELAXED if reading == "hyperelastic" else sudden / 3.0
    omega = np.logspace(-2, 8, 121)
    mu = shear * (1.0 - (share / (1.0 + 1j * omega[:, None] * times)).sum(axis=1))
    bulk = 3.0 * RUBBER["bulk"]
    return prony_series(omega, 4.0 * mu * (bulk + mu) / (bulk + 4.0 * mu), times=times)


def lattice() -> tuple[np.ndarray, np.ndarray]:
    """The nodes (mm, the load along y) and the ribs of the lattice, their axes: columns of
    bow-ties that share their inclined ribs; no rib along the plate, on top."""
    rib, columns, levels = LATTICE["rib"], LATTICE["columns"], LATTICE["levels"]
    index: dict[tuple[int, int], int] = {}

    def node(half: int, level: int) -> int:  # x in halves of a rib
        return index.setdefault((half, level), len(index))

    flat, inclined = [], set()
    for c in range(columns):
        for level in range(levels):
            # the two walls of the column, wide or narrow by turns
            wide, wide_above = (level + c) % 2 == 0, (level + 1 + c) % 2 == 0
            if wide:
                flat.append((node(3 * c, level), node(3 * c + 4, level)))
            for narrow, broad in ((1, 0), (3, 4)):
                below = 3 * c + (broad if wide else narrow)
                above = 3 * c + (broad if wide_above else narrow)
                inclined.add((node(below, level), node(above, level + 1)))
    nodes = np.array([[0.5 * h * rib, 0.5 * math.sqrt(3.0) * v * rib, 0.0] for h, v in index])
    return nodes, np.array(flat + sorted(inclined))


def specimen(reading: str = "hyperelastic", *, elements: int = 2, joints: float = JOINT,
             thickness: float | None = None):  # fmt: skip
    """The lattice as a frame in large rotations (:class:`~morphogen.lattices.nonlinear.
    NonlinearFrame`, mm and MPa), ``elements`` beams per rib. A rib of ``thickness`` ``t``
    (the nominal one by default) and depth ``W`` bends in the plane as a round one of radius
    ``t / √3`` whose modulus is multiplied by ``t W / (π r^2)``: the same stiffnesses in
    tension and in bending. The ribs are rigid over ``joints`` thicknesses from their nodes
    (0: beams to the points where their axes meet, too soft)."""
    from morphogen.lattices.buckling import StrutFrame
    from morphogen.lattices.nonlinear import NonlinearFrame

    nodes, struts = lattice()
    thickness = THICKNESS if thickness is None else float(thickness)
    radius = thickness / math.sqrt(3.0)
    young = solid(reading).instantaneous * thickness * LATTICE["depth"] / (math.pi * radius**2)
    frame = StrutFrame(nodes, struts, radius, young, 0.3, 1.0)
    if not joints:
        return NonlinearFrame(frame, elements, joints="none")
    return NonlinearFrame(frame, elements, joints="rigid", rule=float(joints) * math.sqrt(3.0))


def conditions(frame) -> tuple[dict, dict]:
    """The unknowns held and driven in a drop: a problem of the plane, the feet sliding on
    the platen without turning, the top held by the rigid plate that comes down."""
    height = frame.X[:, 1]
    fixed = {frame.dof(n, c): 0.0 for n in range(frame.n_nodes) for c in (2, 3, 4)}
    foot = np.flatnonzero(height < 1e-9)
    top = np.flatnonzero(height > height.max() - 1e-9)
    fixed.update({frame.dof(n, c): 0.0 for n in foot for c in (1, 5)})
    fixed.update({frame.dof(n, c): 0.0 for n in top for c in (0, 5)})
    return fixed, {frame.dof(n, 1): -1.0 for n in top}


def impact(momentum: float, reading: str = "hyperelastic", *, steps: int = 30,
           duration: float = 6e-3, frame=None, options: dict | None = None,
           **choices):  # fmt: skip
    """The impact of the momentum ``M*`` on the model of the specimen (mm, N, s; the masses in
    Mg), its striker and its weight, for ``duration`` (s; the peak of the force and what
    follows it at once): a :class:`~morphogen.dynamics.DropResult`. ``choices``: those of
    :func:`specimen` (or a ``frame`` of it); ``options``: those of the frame's Newton
    iterations. ``info["touch"]``: the time when ribs would first touch (:func:`clearance`),
    ``None`` if they do not. Half a minute."""
    from morphogen.dynamics.drop import Striker, drop_test

    test = _test(momentum)
    frame = specimen(reading, **choices) if frame is None else frame
    fixed, driven = conditions(frame)
    striker = Striker(1e-3 * STRIKER_MASS, 1e3 * test["speed"], 9810.0)
    result = drop_test(frame, striker, axis="y", fixed=fixed, driven=driven,
                       relaxation=solid(reading), steps=steps, duration=duration,
                       **(options or {}))  # fmt: skip
    gaps = clearance(frame, result.response.translations)
    closed = np.flatnonzero(gaps <= 0.0)
    result.info["touch"] = float(result.times[closed[0]]) if len(closed) else None
    return result


def clearance(frame, translations) -> np.ndarray:
    """The least gap (mm) between ribs that share no node, over the states of a frame: the
    distance of their axes less their thickness (pairs apart by a third of a rib at first)."""
    from morphogen.kirigami.geometry import segment_distances

    ends, x = np.asarray(frame.elements), np.asarray(frame.X)[:, :2]
    i, j = np.triu_indices(len(ends), 1)
    apart = segment_distances(x[ends[i, 0]], x[ends[i, 1]], x[ends[j, 0]], x[ends[j, 1]])[0]
    keep = apart > LATTICE["rib"] / 3.0
    i, j = i[keep], j[keep]
    thickness = float(frame.radius.min()) * math.sqrt(3.0)
    out = []
    for moved in np.asarray(translations):
        y = x + moved[:, :2]
        near = segment_distances(y[ends[i, 0]], y[ends[i, 1]], y[ends[j, 0]], y[ends[j, 1]])[0]
        out.append(near.min() - thickness)
    return np.array(out)


def estimate(momentum: float, stiffness: float, reading: str = "hyperelastic"):
    """The same impact from the stiffness (N/mm) of the specimen alone
    (:func:`~morphogen.dynamics.drop_estimate`): small strains, no buckling."""
    from morphogen.dynamics.drop import Striker, drop_estimate

    striker = Striker(1e-3 * STRIKER_MASS, 1e3 * _test(momentum)["speed"], 9810.0)
    return drop_estimate(stiffness, striker, solid(reading))


def compare(results: dict) -> list[dict]:
    """A row for each impact of ``results`` (by momentum): the peak forces (N) of the test, of
    the paper's computation and of morphoGen, and their ratio to the test."""
    rows = []
    for momentum, result in sorted(results.items()):
        test = _test(momentum)
        rows.append({
            "momentum": momentum,
            "measured": test["peak"],
            "paper": test["computed_peak"],
            "morphogen": result.peak_force,
            "paper / measured": test["computed_peak"] / test["peak"],
            "morphogen / measured": result.peak_force / test["peak"],
            "measured time": test["peak_time"],
            "morphogen time": result.peak_time,
        })  # fmt: skip
    return rows
