"""The stiffness of the joints of a lattice, fitted on its solid cell (theory.md §502).

The penalized joints of :mod:`morphogen.lattices.joints` widen the ends of the struts by one
factor, 1.5, that suits solid lattices of cubic cells of moderate density. For another cell it
can be too stiff, or much too soft once the struts are thick. :func:`fit_joints` finds the
factor of a given cell: that at which its frame of beams is as stiff as its solid, the union
of its struts voxelized and homogenized (:func:`~morphogen.lattices.validation.
solid_stiffness`). The stiffness of the frame grows with the factor from that of plain beams
(factor 1) to that of rigid ends, so that the factor is unique where the solid lies between
them; outside, it is the nearest bound, and the fit says so (``within``).

What is matched (``on``) is one scalar of the two stiffnesses, the factor being one number:

``modes``
    the mean of the logarithms of the moduli along the six modes of the solid
    (:mod:`morphogen.homogenization.elastic_modes`): every strain counts alike, the softest as
    much as the stiffest;
an engineering constant or several (``E1`` to ``E3``, ``G23``, ``G31``, ``G12``)
    the mean of the logarithms of these, for a lattice loaded in a known way.

The fitted frame then runs whole structures: :attr:`JointFit.options` holds the arguments of
:func:`~morphogen.lattices.analysis.analyze`, of the buckling and of the nonlinear frames, and a
structure of several kinds of cells takes a factor per strut
(:func:`morphogen.lattices.zones.strut_factors`); :func:`fit_kinds` fits each kind. The fit is
as good as the solid that it is made on: its voxels must resolve the thinnest struts (eight
across or more), and its stiffness is scaled to the true density of the struts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize

from morphogen.homogenization.elastic_modes import elastic_modes
from morphogen.lattices.analysis import effective_stiffness
from morphogen.lattices.buckling import RIGID_FACTOR
from morphogen.lattices.joints import END_FRACTION, PENALTY_FACTOR
from morphogen.lattices.validation import solid_stiffness

#: The least factor of a fit: ends hardly stiffer than the struts
LEAST_FACTOR = 1.0 + 1e-6
#: The engineering constants that a fit can match, with their places in the compliance
CONSTANTS = {"E1": 0, "E2": 1, "E3": 2, "G23": 3, "G31": 4, "G12": 5}


@dataclass(frozen=True)
class JointFit:
    """The joints fitted on a solid cell (:func:`fit_joints`): the ``factor`` of the radius of
    the ends, the stiffness of the ``solid`` (6 x 6) and its ``density``, those of the frame
    at the fit (``beams``), without joints (``plain``), with the usual factor (``usual``) and
    with ``rigid`` ends, what was matched (``on``), whether the solid lies ``within`` the
    frames, and the ``rule`` and ``fraction`` of the lengths of the ends."""

    factor: float
    solid: np.ndarray
    density: float
    beams: np.ndarray
    plain: np.ndarray
    usual: np.ndarray
    rigid: np.ndarray
    on: tuple
    within: bool
    rule: object = "angle"
    fraction: float = END_FRACTION

    @property
    def options(self) -> dict:
        """The joints as arguments of the analyses."""
        return {"joints": "penalized", "factor": self.factor, "rule": self.rule,
                "fraction": self.fraction}  # fmt: skip

    def errors(self) -> dict:
        """The relative difference of each frame from the solid (Frobenius norms)."""
        norm = float(np.linalg.norm(self.solid))
        return {
            name: float(np.linalg.norm(getattr(self, name) - self.solid)) / norm
            for name in ("plain", "usual", "rigid", "beams")
        }

    def table(self) -> list[dict]:
        """The engineering constants of the solid and of each frame."""
        rows = []
        for name in ("solid", "plain", "usual", "beams", "rigid"):
            s = np.linalg.inv(getattr(self, name))
            rows.append({"model": name, **{k: float(1.0 / s[i, i]) for k, i in CONSTANTS.items()}})
        return rows

    def summary(self) -> dict:
        return {
            "factor": float(self.factor),
            "density": float(self.density),
            "on": list(self.on),
            "within": bool(self.within),
            "errors": self.errors(),
            "constants": self.table(),
        }


def fit_joints(
    structure,
    material=None,
    *,
    units=None,
    on="modes",
    shape: int = 96,
    solid=None,
    shear="cowper",
    rule="angle",
    fraction: float = END_FRACTION,
    tol: float = 1e-6,
) -> JointFit:
    """The factor of the penalized joints at which the periodic cell of ``structure`` is as
    stiff as its solid (see the module): ``on`` (``"modes"``, or engineering constants), the
    solid on ``shape`` voxels along its longest edge, or given (``solid``: its stiffness, or
    the pair of its stiffness and its density)."""
    names = (on,) if isinstance(on, str) else tuple(on)
    if names != ("modes",) and (not names or set(names) - set(CONSTANTS)):
        raise ValueError(f"on: modes, or engineering constants among {', '.join(CONSTANTS)}")
    if solid is None:
        c, density = solid_stiffness(
            structure, material, units=units, shape=shape, tol=tol, corrected=True
        )
    else:
        pair = isinstance(solid, (tuple, list)) and len(solid) == 2
        c, density = solid if pair else (solid, float("nan"))
        c = np.asarray(c, dtype=float)
    modes = elastic_modes(c)
    places = [CONSTANTS[n] for n in names if n in CONSTANTS]
    if not places and not modes.moduli[0] > 0:
        raise ValueError("fit_joints: a solid without a stiffness along one of its modes")

    def frame(joints="penalized", factor=PENALTY_FACTOR):
        return effective_stiffness(
            structure, material, units=units, shear=shear, joints=joints, rule=rule,
            factor=factor, fraction=fraction,
        ).stiffness  # fmt: skip

    def gap(stiffness):
        """The mean logarithm of the frame over the solid."""
        if not places:
            return float(np.mean(np.log(modes.ratios(stiffness))))
        ours, theirs = np.linalg.inv(stiffness), np.linalg.inv(c)
        return float(np.mean([np.log(theirs[i, i] / ours[i, i]) for i in places]))

    plain, usual, rigid = frame("none"), frame(), frame("rigid")
    low, high = np.log(LEAST_FACTOR), np.log(RIGID_FACTOR)
    at_low, at_high = gap(frame(factor=LEAST_FACTOR)), gap(frame(factor=RIGID_FACTOR))
    within = at_low < 0.0 < at_high
    if within:
        x = optimize.brentq(lambda v: gap(frame(factor=float(np.exp(v)))), low, high, xtol=1e-6)
        factor = float(np.exp(x))
    else:
        factor = float(LEAST_FACTOR if at_low >= 0.0 else RIGID_FACTOR)
    return JointFit(factor, c, float(density), frame(factor=factor), plain, usual, rigid, names,
                    bool(within), rule, float(fraction))  # fmt: skip


def fit_kinds(structure, material=None, *, units=None, shape: int = 96, **options) -> list:
    """The joints fitted (:func:`fit_joints`, its ``options``) on the periodic cell of each kind
    of cells of a structure (:func:`~morphogen.lattices.zones.kind_cells`), its solid on
    ``shape`` voxels along the longest edge of one cell (twice as many where its next cell is
    its mirror image)."""
    from morphogen.lattices.zones import kind_cells

    out = []
    for cell in kind_cells(structure):
        size = cell.upper - cell.lower
        one = max(float(np.diff(e).max()) for e in cell.edges)
        n = round(int(shape) * float(size.max()) / one)
        out.append(fit_joints(cell, material, units=units, shape=n, **options))
    return out


__all__ = ["CONSTANTS", "JointFit", "fit_joints", "fit_kinds"]
