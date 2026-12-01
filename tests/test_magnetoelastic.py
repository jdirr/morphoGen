"""Magnetoelastic coupling at finite strains: magnetorheological elastomers
(morphogen.homogenization.magnetoelastic, theory.md §136).

Exact references: the derivatives of the energy of a point (finite differences, for a
saturating ferromagnet, a linearly magnetizable phase and a rubber that is not magnetic);
layers, uniform in each layer, their jumps of traction and of normal induction zero, at
any mean gradient and field, prescribed or free; a homogeneous phase in a long rod and a
thin film, whose strains are those of their Cauchy stresses (a hydrostatic tension: no
strain without magnetization); at no field, the moduli of the linear elasticity of the
same mesh; with stiff phases, the magnetization curve of the same mesh; the derivatives
of the effective energy against the responses of the cell to nearby loads.
"""

import numpy as np
import pytest

from helpers import box_mesh
from morphogen.homogenization import Material, homogenize
from morphogen.homogenization.magnetics import MU0, magnetization_curve
from morphogen.homogenization.magnetoelastic import (
    SPECIMENS,
    TESTS,
    entry_names,
    field_stiffening,
    magnetoelastic_laminate,
    magnetoelastic_response,
    magnetostriction,
)

IRON = Material(young=2e8, poisson=0.3,
                magnetization={"susceptibility": 20.0, "saturation": 1.6e6})  # fmt: skip
RUBBER = Material(young=3e5 * 2 * 1.45, poisson=0.45, hyperelasticity={"model": "neo_hookean"})
MATERIALS = {0: RUBBER, 1: IRON}


def layers(order=2, n=8, below=0.375):
    return box_mesh((2, 2, n), upper=(1.0, 1.0, 1.0), order=order,
                    phase=lambda c: (c[:, 2] < below).astype(int))  # fmt: skip


def spheres(order=1, radius=0.35):
    def inside(c):
        return (np.linalg.norm(c - 0.5, axis=1) < radius).astype(int)

    return box_mesh((4, 4, 4), upper=(1.0, 1.0, 1.0), order=order, phase=inside)


@pytest.mark.parametrize("name", ["iron", "linear", "rubber"])
def test_the_energy_of_a_point(name):
    """The total stress and the induction, derivatives of the energy of a point, and its
    Hessian (finite differences), symmetric; the Cauchy stress symmetric, its magnetic
    part ``h⊗b - ψ* I``; nothing at the natural state."""
    from morphogen.homogenization.magnetoelastic import _phase, _respond

    linear = Material(young=1e6, poisson=0.45, permeability=3 * MU0)
    material = {"iron": IRON, "rubber": RUBBER, "linear": linear}[name]
    law = _phase(material, MU0)
    rng = np.random.default_rng(1)
    zero = _respond(law, np.zeros((1, 3, 3)), np.zeros((1, 3)), MU0)
    assert np.all(zero[1] == 0) and np.all(zero[2] == 0)
    for size in (3e3, 1e5, 2e6):
        grad = (1e-3 if name == "iron" else 0.15) * rng.standard_normal((3, 3))
        field = size * rng.standard_normal(3)
        x0 = np.concatenate([grad.ravel(), field])

        def parts(x):
            o, p, b, d = _respond(law, x[:9].reshape(1, 3, 3), x[9:][None], MU0)
            return o[0], np.concatenate([p[0], -b[0]]), d[0]

        _, first, hessian = parts(x0)
        steps = np.concatenate([np.full(9, 1e-6), np.full(3, 1e-6 * np.linalg.norm(field))])
        grad_fd, hess_fd = np.zeros(12), np.zeros((12, 12))
        for k in range(12):
            e = np.zeros(12)
            e[k] = steps[k]
            (op, gp, _), (om, gm, _) = parts(x0 + e), parts(x0 - e)
            grad_fd[k] = (op - om) / (2 * steps[k])
            hess_fd[:, k] = (gp - gm) / (2 * steps[k])
        assert first == pytest.approx(grad_fd, rel=1e-5, abs=1e-6 * np.abs(first).max())
        for rows, cols in ((slice(0, 9), slice(0, 9)), (slice(9, 12), slice(9, 12))):
            block = hessian[rows, cols]
            assert np.abs(block - hess_fd[rows, cols]).max() < 1e-6 * np.abs(block).max()
        block = hessian[:9, 9:]  # (finite differences of the large stresses: noisier)
        assert np.abs(block - hess_fd[:9, 9:]).max() < 1e-4 * np.abs(block).max()
        assert np.abs(hessian - hessian.T).max() < 1e-14 * np.abs(hessian).max()
        f = np.eye(3) + grad
        sigma = first[:9].reshape(3, 3) @ f.T / np.linalg.det(f)
        assert np.abs(sigma - sigma.T).max() < 1e-12 * np.abs(sigma).max()


def test_layers_exactly():
    """Layers of iron and rubber across the third axis, on 4-node and 10-node elements:
    the exact laminate to 1e-12 at a mean gradient and field prescribed (finite strains,
    shears, the iron near saturation), and with free components (the nominal stresses
    11, 22 and 12 zero, the induction across the layers prescribed)."""
    for order in (1, 2):
        mesh = layers(order)
        for field in ([2e4, -1e4, 3e5], [1e5, 0.0, 3e6]):
            path = magnetoelastic_response(mesh, MATERIALS, [[0.05, -0.02, 0.1, 0.03, -0.04, 0.02]],
                                           [field], tol=1e-13)  # fmt: skip
            p, b = magnetoelastic_laminate([IRON, RUBBER], [3 / 8, 5 / 8], path.gradients[0], field)
            assert np.abs(path.stresses[0] - p).max() < 1e-12 * np.abs(p).max()
            assert np.abs(path.inductions[0] - b).max() < 1e-12 * np.abs(b).max()
    free = [[np.nan, np.nan, 0.05, 0, 0, np.nan]]
    path = magnetoelastic_response(layers(1), MATERIALS, free, [[0.0, 0.0, np.nan]],
                                   inductions=[[0, 0, 0.3]], tol=1e-13)  # fmt: skip
    stress = path.stresses[0]
    assert abs(stress[0, 0]) < 1e-9 * np.abs(stress).max()
    assert path.inductions[0, 2] == pytest.approx(0.3)
    p, b = magnetoelastic_laminate([IRON, RUBBER], [3 / 8, 5 / 8], path.gradients[0],
                                   path.fields[0])  # fmt: skip
    assert np.abs(stress - p).max() < 1e-12 * np.abs(p).max()
    with pytest.raises(ValueError, match="every step"):
        magnetoelastic_response(layers(1), MATERIALS, [[0.0] * 6, [np.nan] + [0.0] * 5],
                                [[0.0] * 3, [0.0] * 3])  # fmt: skip


@pytest.mark.parametrize("specimen", SPECIMENS)
def test_the_specimens_of_a_homogeneous_phase(specimen):
    """A homogeneous phase of permeability 5 μ0 in a rod along the field and in a film
    across it: a hydrostatic tension, ``(μ - μ0) h²/2`` (rod) or ``(1/μ0 - 1/μ) b²/2``
    (film), and its change of volume ``K (J - 1)`` that of the neo-Hookean energy; the
    rubber alone does not deform; the field along each axis alike."""
    mu = 5 * MU0
    phase = Material(young=3e5 * 2 * 1.45, poisson=0.45, hyperelasticity={"model": "neo_hookean"},
                     permeability=mu)  # fmt: skip
    bulk = phase.moduli()[0]
    cube = box_mesh((2, 2, 2), upper=(1.0, 1.0, 1.0), order=1)
    applied = np.array([1e5, 3e5])
    if specimen == "rod":
        expected = 1 + (mu - MU0) * applied**2 / (2 * bulk)
    else:
        expected = 1 + 0.5 * MU0 * applied**2 * (1 - MU0 / mu) / bulk
    for axis in (0, 2):
        path = magnetostriction(cube, {0: phase}, applied, specimen=specimen, axis=axis, tol=1e-11)
        assert path.stretches == pytest.approx(np.repeat(expected[:, None] ** (1 / 3), 3, axis=1),
                                               rel=1e-12)  # fmt: skip
    path = magnetostriction(cube, {0: RUBBER}, applied, specimen=specimen, tol=1e-11)
    assert np.abs(path.stretches - 1).max() < 1e-11
    with pytest.raises(ValueError, match="specimen"):
        magnetostriction(cube, {0: phase}, applied, specimen="sphere")


def test_the_stiffening_at_no_field_and_in_fields():
    """At no field, the shear modulus of the film between the plates of a rheometer and
    Young's modulus of the rod: those of the linear elasticity of the same mesh; in
    fields, the iron spheres stiffen the shear and pull the plates; the stiffness and the
    coupling of the path are the derivatives of the responses of the cell to nearby
    loads (finite differences)."""
    mesh = spheres(1)
    elastic = {0: Material(young=RUBBER.young, poisson=0.45), 1: IRON}
    linear = homogenize(mesh, elastic, properties=["stiffness"],
                        bcs=["periodic"])["stiffness.periodic"]  # fmt: skip
    c = np.asarray(linear["tensor"])
    shear = field_stiffening(mesh, MATERIALS, [2e5, 4e5], test="shear")
    assert shear.natural == pytest.approx(c[4, 4], rel=1e-10)
    assert np.all(shear.relative > 0) and np.all(np.diff(shear.modulus) > 0)
    assert np.all(shear.path.cauchy[:, 2, 2] > 0)  # (the plates pulled together)
    tension = field_stiffening(mesh, MATERIALS, [2e5], test="tension")
    assert tension.natural == pytest.approx(1.0 / np.linalg.inv(c)[2, 2], rel=1e-9)
    assert tuple(shear.entries()) == entry_names("field_stiffening", 2)
    assert tuple(tension.entries()) == entry_names("field_stiffening", 1, "tension")
    with pytest.raises(ValueError, match="test"):
        field_stiffening(mesh, MATERIALS, [1e5], test="torsion")
    assert TESTS == ("shear", "tension")
    # the derivatives of the effective energy
    grads = np.array([[0.02, -0.01, 0.03, 0.01, 0.02, -0.01]])
    field = np.array([[1e4, -2e4, 3e5]])
    base = magnetoelastic_response(mesh, MATERIALS, grads, field, tol=1e-11)
    for c_ in (2, 4):
        step = np.zeros(6)
        step[c_] = 1e-5
        up = magnetoelastic_response(mesh, MATERIALS, grads + step, field, tol=1e-11)
        down = magnetoelastic_response(mesh, MATERIALS, grads - step, field, tol=1e-11)
        fd = (up.stresses[0] - down.stresses[0]) / 2e-5
        upper = np.array([fd[i, j] for i, j in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))])
        size = np.abs(upper).max()
        assert base.stiffness[0][:, c_] == pytest.approx(upper, rel=1e-6, abs=1e-6 * size)
        fd_b = (up.inductions[0] - down.inductions[0]) / 2e-5
        assert -base.coupling[0][c_] == pytest.approx(fd_b, rel=1e-5, abs=1e-6 * np.abs(fd_b).max())
    dh = np.array([[0.0, 0.0, 1e2]])
    up = magnetoelastic_response(mesh, MATERIALS, grads, field + dh, tol=1e-11)
    down = magnetoelastic_response(mesh, MATERIALS, grads, field - dh, tol=1e-11)
    fd_b = (up.inductions[0] - down.inductions[0]) / 2e2
    size = np.abs(fd_b).max()
    assert base.permeability[0][:, 2] == pytest.approx(fd_b, rel=1e-6, abs=1e-6 * size)


def test_weak_fields_and_stiff_phases():
    """The magnetostriction of weak fields grows as their square; phases a million
    times stiffer: the induction of the magnetization curve of the same mesh (no
    deformation)."""
    mesh = spheres(1)
    path = magnetostriction(mesh, MATERIALS, [1e3, 2e3], specimen="film", tol=1e-12)
    strain = np.log(path.stretches[:, 2])
    assert strain[1] / strain[0] == pytest.approx(4.0, rel=1e-4)
    stiff = {0: Material(young=1e13, poisson=0.3),
             1: Material(young=1e13, poisson=0.3, magnetization=IRON.magnetization)}  # fmt: skip
    curve = magnetization_curve(mesh, stiff, [[0, 0, 3e5]])
    path = magnetoelastic_response(mesh, stiff, [[0.0] * 6], [[0, 0, 3e5]], tol=1e-10)
    assert path.inductions[0, 2] == pytest.approx(curve.inductions[0, 2], rel=1e-6)


def test_the_phases_of_the_coupled_problems():
    """Voids, anisotropic permeabilities and plastic phases are refused; a phase that is
    not magnetic is vacuum; a viscoelastic one relaxed."""
    mesh = spheres(1)
    for phase, match in ((Material(void=True), "voids"),
                         (Material(young=1e6, poisson=0.3,
                                   permeability=[MU0, MU0, 2 * MU0]), "isotropic"),
                         (Material(young=1e6, poisson=0.3,
                                   plasticity={"yield": 1e4}), "elastic")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            magnetostriction(mesh, {0: RUBBER, 1: phase}, [1e5])
    with pytest.raises(ValueError, match="axis"):
        magnetostriction(mesh, MATERIALS, [1e5], axis=3)
    relaxed = Material(young=3e5 * 2 * 1.45, poisson=0.45, hyperelasticity={"model": "neo_hookean"},
                       viscoelasticity={"shear": [[0.5, 1.0]]})  # fmt: skip
    path = magnetostriction(mesh, {0: relaxed, 1: IRON}, [2e5])
    bulk, shear = relaxed.moduli()[0], 0.5 * relaxed.moduli()[1]  # (the relaxed moduli)
    softer = Material(young=9 * bulk * shear / (3 * bulk + shear),
                      poisson=(3 * bulk - 2 * shear) / (2 * (3 * bulk + shear)),
                      hyperelasticity={"model": "neo_hookean"})  # fmt: skip
    check = magnetostriction(mesh, {0: softer, 1: IRON}, [2e5])
    assert path.stretches == pytest.approx(check.stretches, rel=1e-6)
    assert np.isnan(path.energies[0]) and np.isfinite(check.energies[0])


def test_the_coupled_properties_in_runs(tmp_path):
    """The properties 'magnetostriction' and 'field_stiffening' of homogenize and of the
    configurations: the applied fields along one axis (the cell turned), the specimen,
    their entries; the fields along two axes and a specimen without magnetostriction are
    refused."""
    from morphogen.config import ConfigError, load_config

    mesh = spheres(1)
    out = homogenize(mesh, MATERIALS, properties=["magnetostriction", "field_stiffening"],
                     bcs=["periodic"], applied_fields=[[3e5, 0, 0]], specimen="film")  # fmt: skip
    along = magnetostriction(mesh, MATERIALS, [3e5], specimen="film", axis=0)
    assert out["magnetostriction.periodic"]["strain_along_1"] == pytest.approx(
        along.stretches[0, 2] - 1, rel=1e-9)  # fmt: skip
    entries = out["field_stiffening.periodic"]
    assert set(entry_names("field_stiffening", 1)) <= set(entries)
    assert set(entry_names("magnetostriction", 1)) <= set(out["magnetostriction.periodic"])
    data = {"model": {"type": "random_laminate", "thickness": 0.3, "spacing": 0.5, "axis": 2},
            "domain": {"size": [1.0, 1.0, 1.6], "periodic": True}, "seed": 3,
            "mesh": {"size": 0.4, "order": 1},
            "homogenization": {"method": "fe", "boundary_conditions": ["periodic"],
                               "properties": ["magnetostriction"], "specimen": "film",
                               "applied_fields": [[0, 0, 1e5], [0, 0, 2e5]],
                               "materials": {0: {"young": 8.7e5, "poisson": 0.45,
                                                 "hyperelasticity": {"model": "neo_hookean"}},
                                             1: {"young": 2e8, "poisson": 0.3,
                                                 "magnetization": {"susceptibility": 20.0,
                                                                   "saturation": 1.6e6}}}},
            "outputs": {"directory": str(tmp_path / "out"), "name": "layers"}}  # fmt: skip
    config = load_config(data, base_dir=tmp_path)
    assert config.homogenization.specimen == "film"
    for key, value, match in (("applied_fields", [[1e5, 1e5, 0]], "one axis"),
                              ("specimen", "sphere", "specimen")):  # fmt: skip
        bad = {**data, "homogenization": {**data["homogenization"], key: value}}
        with pytest.raises(ConfigError, match=match):
            load_config(bad, base_dir=tmp_path)
    bad = {**data, "homogenization": {**data["homogenization"], "properties": ["stiffness"]}}
    with pytest.raises(ConfigError, match="applied_fields"):
        load_config(bad, base_dir=tmp_path)
