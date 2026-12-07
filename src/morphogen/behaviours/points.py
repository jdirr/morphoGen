"""The points of the solvers of :mod:`morphogen.homogenization` that follow a behaviour of
bricks (a :class:`~morphogen.homogenization.Material` with ``bricks``): the seam of the
laws of :mod:`morphogen.homogenization.laws` (a step of all the points at once, its
thermal strain taken out by the solver; in finite strains, in the logarithmic strains of
the Hencky points)."""

from __future__ import annotations

import numpy as np

from morphogen.behaviours import engine as eng
from morphogen.behaviours.bricks import (
    ArmstrongFrederick,
    Behaviour,
    BurletCailletaud,
    DruckerPrager,
    OhnoWang,
)


def _symmetric(behaviour: Behaviour) -> bool:
    """Whether the consistent tangent of the behaviour is symmetric: associated flows
    without dynamic or static recovery of their backstresses (Prager's terms only)."""
    for m in behaviour.mechanisms:
        if isinstance(m.criterion, DruckerPrager) and m.criterion.dilatancy != m.criterion.alpha:
            return False
        for k in m.kinematic:
            if isinstance(k, (OhnoWang, BurletCailletaud)):
                return False
            if isinstance(k, ArmstrongFrederick) and (k.D > 0.0 or k.M > 0.0):
                return False
    return True


class BrickLaw:
    """The law of the points of a material of bricks, in small strains: its state, the
    total strain at the start of the step and the internal variables of
    :meth:`~morphogen.behaviours.bricks.Behaviour.compile`."""

    kind = "bricks"
    thermal = False

    def __init__(self, behaviour: Behaviour):
        self.behaviour = Behaviour.from_config(behaviour)
        self.compiled = self.behaviour.compile(expansion=False)
        self.n_state = self.compiled.n_state
        self.symmetric = _symmetric(self.behaviour)
        slots = self.compiled.slots
        self._p = [slots[k][0] for k in slots if k.endswith(".p")]
        self._strains = [slots[k][0] for k in slots if k.endswith(".strain")]

    def scalar(self, h) -> np.ndarray:
        """The cumulated inelastic strain of the points: the sum of those of their
        mechanisms (the variable ``p`` of the outputs)."""
        h = np.asarray(h)
        out = np.zeros(h.shape[0])
        for i in self._p:
            out += h[:, i]
        return out

    def plastic_strain(self, h) -> np.ndarray:
        """The inelastic strain of the points, the sum of those of their mechanisms
        (tensor components)."""
        h = np.asarray(h)
        out = np.zeros((h.shape[0], 6))
        for i in self._strains:
            out += h[:, i : i + 6]
        out[:, 3:] *= 0.5
        return out

    def step(self, e_new, e_old, h_old, dt, dtemp: float = 0.0):
        """The stresses, tangents and states of the points at the end of a step from the
        strains ``e_old`` and states ``h_old`` to the strains ``e_new`` over ``dt``."""
        c = self.compiled
        strain = np.ascontiguousarray(e_new, dtype=float)
        n = strain.shape[0]
        old = np.array(h_old, dtype=float, copy=True).reshape(n, c.n_state)
        old[:, : eng.GLOBAL_STATE] = np.asarray(e_old, dtype=float)
        new = np.empty_like(old)
        stress = np.empty((n, 6))
        tangent = np.empty((n, 6, 6))
        status = np.zeros(n, dtype=np.int64)
        eng.integrate_points(c.ibr, c.ime, c.iiso, c.ikin, c.ikv, c.par, old, strain,
                             max(float(dt), 1e-300), 0.0, new, stress, tangent,
                             status)  # fmt: skip
        if status.any():
            tangent[status != 0] = np.nan
        return stress, tangent, new
