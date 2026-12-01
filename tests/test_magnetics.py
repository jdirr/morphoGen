"""Nonlinear magnetostatics: the saturating magnetization of soft ferromagnetic phases and
the magnetization curve of a composite (morphogen.homogenization.magnetics, theory.md
§135).

Exact references: the laws (their derivatives, their coenergies, their inverses, their
saturation); layers, whose field along them and induction across them are uniform, in
every direction from the linear regime to saturation; the linear permeability of the same
mesh at low fields; the derivative of the effective coenergy, the mean induction; the
saturation of the composite, the volume mean of those of its phases.
"""

import numpy as np
import pytest
from scipy.integrate import quad

from helpers import box_mesh
from morphogen.homogenization import Material, homogenize
from morphogen.homogenization.magnetics import (
    LAWS,
    MU0,
    Magnetization,
    entry_names,
    laminate_curve,
    magnetization_curve,
)

IRON = Magnetization(susceptibility=50.0, saturation=1.6e6, law="langevin")
RUBBER = Material(young=1e6, poisson=0.45, permeability=MU0)


def layers(order=2, n=8, below=0.375):
    return box_mesh((2, 2, n), upper=(1.0, 1.0, 1.0), order=order,
                    phase=lambda c: (c[:, 2] < below).astype(int))  # fmt: skip


def spheres(order=2, radius=0.35):
    def inside(c):
        return (np.linalg.norm(c - 0.5, axis=1) < radius).astype(int)

    return box_mesh((4, 4, 4), upper=(1.0, 1.0, 1.0), order=order, phase=inside)


@pytest.mark.parametrize("law", LAWS)
def test_the_laws_of_saturating_magnetization(law):
    """Each law: its initial susceptibility, its saturation, its derivative and its
    coenergy (finite differences and quadrature), the tangent of its induction (finite
    differences, along the field and across it) and its inverse."""
    m = Magnetization(susceptibility=1000.0, saturation=1.6e6, law=law)
    h = np.array([1e-3, 10.0, 1e3, 1e5, 1e7])
    value, slope, integral = m.magnitude(h)
    assert value[0] / h[0] == pytest.approx(1000.0, rel=1e-6)
    assert value[-1] == pytest.approx(1.6e6, rel=2e-3) and np.all(value <= 1.6e6)
    step = 1e-6 * h
    finite = (m.magnitude(h + step)[0] - m.magnitude(h - step)[0]) / (2 * step)
    assert slope == pytest.approx(finite, rel=1e-6, abs=1e-10)  # (saturated: m' tiny)
    for hh, i in zip(h[:4], integral[:4], strict=True):
        exact = quad(lambda x: float(m.magnitude(x)[0]), 0.0, hh, limit=500, epsabs=0.0,
                     epsrel=1e-13)[0]  # fmt: skip
        assert i == pytest.approx(exact, rel=1e-9)
    fields = np.array([[3e4, 1e4, -2e4], [10.0, 5.0, 0.0], [0.0, 0.0, 1e7]])
    b, tangent = m.induction(fields)
    for k, field in enumerate(fields):
        delta = 1e-6 * np.linalg.norm(field)
        finite = np.array([(m.induction(field + delta * e)[0][0]
                            - m.induction(field - delta * e)[0][0]) / (2 * delta)
                           for e in np.eye(3)]).T  # fmt: skip
        assert tangent[k] == pytest.approx(finite, rel=1e-5, abs=1e-6 * np.abs(tangent[k]).max())
        coenergy = np.array([(m.coenergy(field + delta * e) - m.coenergy(field - delta * e))[0]
                             / (2 * delta) for e in np.eye(3)])  # fmt: skip
        assert coenergy == pytest.approx(b[k], rel=1e-5, abs=1e-6 * np.abs(b[k]).max())
    norms = np.linalg.norm(b, axis=1)
    assert m.field_of(norms) == pytest.approx(np.linalg.norm(fields, axis=1), rel=1e-12)


def test_the_magnetization_curve_of_layers():
    """Layers of iron (Langevin) and of vacuum on the periodic mesh of the cell, the field
    along them, across them and oblique, over five decades from the linear regime to
    saturation: the exact laminate (the field along the layers and the induction across
    them uniform) to 1e-10, on 4-node and 10-node elements; the effective initial
    susceptibility of the series and parallel laws."""
    for order in (1, 2):
        mesh = layers(order)
        for direction in ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.0, 0.8]):
            fields = np.outer(np.geomspace(1e2, 1e7, 6), direction)
            curve = magnetization_curve(mesh, {0: RUBBER, 1: Material(magnetization=IRON)},
                                        fields)  # fmt: skip
            exact = laminate_curve([MU0, IRON], [5 / 8, 3 / 8], fields)
            assert np.abs(curve.inductions - exact).max() < 1e-10 * np.abs(exact).max()
    along = magnetization_curve(layers(), {0: RUBBER, 1: Material(magnetization=IRON)},
                                [[10.0, 0.0, 0.0]])  # fmt: skip
    assert along.susceptibility() == pytest.approx(3 / 8 * 50.0, rel=1e-6)
    across = magnetization_curve(layers(), {0: RUBBER, 1: Material(magnetization=IRON)},
                                 [[0.0, 0.0, 10.0]])  # fmt: skip
    series = 1.0 / (5 / 8 + 3 / 8 / 51.0) - 1.0
    assert across.susceptibility() == pytest.approx(series, rel=1e-6)


def test_the_magnetization_curve_of_spheres():
    """Iron spheres in an elastomer: at low fields the linear permeability of the same mesh
    (its initial permeability: the linear problems of the material), between the bounds
    of Hashin and Shtrikman; the mean induction the derivative of the effective coenergy;
    saturated at high fields, the magnetization of the composite the volume fraction of
    iron times its saturation; the curve rises and its susceptibility falls."""
    mesh = spheres()
    materials = {0: RUBBER, 1: Material(magnetization=IRON)}
    fraction = float(np.abs(mesh.volumes())[mesh.phase == 1].sum())
    linear = homogenize(mesh, materials, properties=["permeability_tensor"],
                        bcs=["periodic"])["permeability_tensor.periodic"]  # fmt: skip
    relative = np.asarray(linear["tensor"])[0, 0] / MU0
    low = magnetization_curve(mesh, materials, [[1.0, 0.0, 0.0]])
    assert low.inductions[0, 0] / MU0 == pytest.approx(relative, rel=1e-8)
    f, inner = fraction, 51.0  # (cubic symmetry: an isotropic permeability)
    lower = 1.0 + f / (1.0 / (inner - 1.0) + (1.0 - f) / 3.0)  # (Maxwell Garnett's)
    upper = inner + (1.0 - f) / (1.0 / (1.0 - inner) + f / (3.0 * inner))
    assert lower < relative < upper
    fields = np.geomspace(1e3, 3e7, 8)
    curve = magnetization_curve(mesh, materials, fields)
    h, m = curve.projected()
    assert np.all(np.diff(m) > 0) and np.all(np.diff(m / h) < 0)
    assert m[-1] == pytest.approx(fraction * IRON.saturation, rel=2e-2)
    # the derivative of the coenergy: the mean induction
    k = 3
    delta = 1e-5 * fields[k]
    pair = magnetization_curve(mesh, materials, [fields[k] - delta, fields[k] + delta])
    derivative = (pair.coenergies[1] - pair.coenergies[0]) / (2 * delta)
    assert derivative == pytest.approx(curve.inductions[k, 0], rel=1e-6)
    entries = curve.entries()
    assert tuple(entries) == entry_names(len(fields))
    assert entries["magnetization_8"] == pytest.approx(m[-1])


def test_magnetization_in_materials_and_runs(tmp_path):
    """The magnetization of a material: from its configuration and back, its initial
    permeability that of the linear problems, not with a permeability; the property
    'magnetization_curve' of homogenize and of the configurations (applied_fields), on the
    mesh of the whole cell."""
    from morphogen.config import ConfigError, load_config

    iron = Material.from_config({"young": 200e9, "poisson": 0.29, "magnetization": {
        "susceptibility": 50.0, "saturation": 1.6e6, "law": "tanh"}})  # fmt: skip
    assert iron.magnetization.law == "tanh" and iron.has("magnetic")
    assert iron.matrix("magnetic") == pytest.approx(51.0 * MU0 * np.eye(3))
    assert Material.from_config(iron.to_config()) == iron
    with pytest.raises(ValueError, match="not both"):
        Material(permeability=MU0, magnetization={"susceptibility": 1.0, "saturation": 1.0})
    with pytest.raises(ValueError, match="susceptibility"):
        Material(magnetization={"saturation": 1.0})
    with pytest.raises(ValueError, match="law"):
        Magnetization(1.0, 1.0, law="brillouin")
    mesh = layers()
    found = homogenize(mesh, {0: RUBBER, 1: iron}, properties=["magnetization_curve"],
                       bcs=["periodic"], applied_fields=[1e3, 1e6])  # fmt: skip
    out = found["magnetization_curve.periodic"]
    exact = laminate_curve([MU0, iron.magnetization], [5 / 8, 3 / 8], [[1e3, 0, 0], [1e6, 0, 0]])
    assert out["induction_2"] == pytest.approx(exact[1, 0], rel=1e-10)
    data = {"model": {"type": "random_laminate", "thickness": 0.3, "spacing": 0.5, "axis": 2},
            "domain": {"size": [1.0, 1.0, 1.6], "periodic": True}, "seed": 3,
            "mesh": {"size": 0.4, "order": 2},
            "homogenization": {"method": "fe", "boundary_conditions": ["periodic"],
                               "properties": ["magnetization_curve"],
                               "applied_fields": [1e3, 1e5],
                               "materials": {0: {"young": 1e6, "poisson": 0.45,
                                                 "permeability": MU0},
                                             1: {"young": 2e11, "poisson": 0.29,
                                                 "magnetization": {"susceptibility": 50.0,
                                                                   "saturation": 1.6e6}}}},
            "outputs": {"directory": str(tmp_path / "out"), "name": "layers"}}  # fmt: skip
    config = load_config(data, base_dir=tmp_path)
    assert config.homogenization.applied_fields == [[1e3, 0.0, 0.0], [1e5, 0.0, 0.0]]
    for fields, match in (([0.0], "not zero"), ([[1.0, 2.0]], "three components")):
        data["homogenization"]["applied_fields"] = fields
        with pytest.raises(ConfigError, match=match):
            load_config(data, base_dir=tmp_path)
    del data["homogenization"]["applied_fields"]
    with pytest.raises(ConfigError, match="applied_fields"):
        load_config(data, base_dir=tmp_path)
    data["homogenization"]["applied_fields"] = [1e3]
    data["homogenization"]["method"] = "fft"
    with pytest.raises(ConfigError, match="finite elements"):
        load_config(data, base_dir=tmp_path)
