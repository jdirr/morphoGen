"""Loads and masses away from the faces that bear them (morphogen.structures.connections), on meshes
made without gmsh: each acts at its own point, a part gives way under them as with a stiff arm in
their place, and the files of the other codes name each one."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg
from scipy.spatial.transform import Rotation

from helpers import brick_part
from morphogen.structures import (
    EffectiveMaterial,
    StructuralProblem,
    buckling_factors,
    displacement,
    fixed,
    force,
    gravity,
    mass,
    natural_modes,
    pressure,
)
from morphogen.structures.buckling import _turnings, geometric_stiffness
from morphogen.structures.connections import connect
from morphogen.structures.exports import write_calculix, write_code_aster
from morphogen.structures.problem import mass_matrix

YOUNG, DENSITY = 70e3, 2.7e-9
ALUMINIUM = EffectiveMaterial.isotropic(YOUNG, 0.3, density=DENSITY)
FOOT, END = {"plane": {"z": "min"}}, {"plane": {"z": "max"}}


def test_loads_that_share_a_name_act_each_at_its_point():
    """Loads without a name, given one after the other to one problem or both at once: what each
    gives in a problem of its own."""
    column = brick_part((1.0, 1.5, 12.0), (1, 2, 6))
    near, far = (force(END, [0, 0, -10.0], at=[0.5, 0.75, 12.0 + rise]) for rise in (-3.0, 6.0))
    side = force({"plane": {"y": "max"}}, [1.0, 0, 0], at=[0.5, 4.0, 6.0])

    def alone(*loads):
        return StructuralProblem(column, ALUMINIUM, [fixed(FOOT), *loads])

    one = alone()
    for load in (near, far, side):
        np.testing.assert_allclose(one.condition_loads(load), alone(load).condition_loads(load),
                                   atol=1e-12)  # fmt: skip
    told = []
    for loads in ([near], [far], [near, far]):
        told.append(buckling_factors(one, 1, loads=loads).critical)
        exact = buckling_factors(alone(*loads), 1).critical
        assert told[-1] == pytest.approx(exact, rel=1e-7)
    assert told[1] < 0.7 * told[0]  # (the points differ enough to tell them apart)


