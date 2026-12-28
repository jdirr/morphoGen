"""The dynamic density of resonant cells (morphogen.homogenization.dynamic_density): a coated
cylinder in a rigid matrix against its exact waves, antiplane and in the plane; the band gap
of the Bloch waves; the dispersion of the homogenized medium."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import jv, jvp, yv, yvp

import morphogen as mg
from morphogen.homogenization import (
    Material,
    band_structure,
    bloch_attenuation,
    dynamic_density,
    stiffness_tensor,
)
from morphogen.homogenization.fe import FEElasticProblem
from morphogen.homogenization.plates import plate_cell
from morphogen.mesh.triangles import disc_mesh
from morphogen.models.nested import CoatedStructure
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Segments

CORE, COAT, EDGE = 0.004, 0.006, 0.0155  # m: a lead core, its silicone coat, a cell of epoxy
#: Lame's moduli (Pa) and density (kg/m3) of the phases of :func:`crystal`
EPOXY, LEAD, SILICONE = (4.43e9, 1.59e9, 1180.0), (4.23e10, 1.49e10, 11600.0), (6e5, 4e4, 1300.0)


def isotropic(lame, mu, density):
    young = mu * (3 * lame + 2 * mu) / (lame + mu)
    return Material(young=young, poisson=lame / (2 * (lame + mu)), density=density)


MATERIALS = {0: isotropic(*EPOXY), 1: isotropic(*LEAD), 2: isotropic(*SILICONE)}


@pytest.fixture(scope="module")
def crystal():
    """The cell of a square lattice of coated cylinders, in curved 10-node elements."""
    box = mg.Domain(size=(EDGE,) * 3, periodic=True)
    ends = np.array([[EDGE / 2, EDGE / 2, z] for z in (-EDGE, 2 * EDGE)])
    core = PrimitiveUnion(box, segments=Segments(ends[:1], ends[1:], np.array([CORE])))
    coated = CoatedStructure(box, core, COAT - CORE, "outside", 2, 1)
    size = 0.08 * EDGE
    mesh = plate_cell(disc_mesh(coated, size=size, order=2), [0.0, size])
    mesh.periodic = True
    return mesh


def antiplane(omega, eta=0.0):
    """The exact density along the axis of the cylinders in a rigid matrix."""
    _, mu, rho = SILICONE
    mu = mu * (1 + 1j * eta)
    ks, kc = omega * np.sqrt(rho / mu), omega * np.sqrt(LEAD[2] / LEAD[1])
    a = np.array([
        [jv(0, kc * CORE), -jv(0, ks * CORE), -yv(0, ks * CORE)],
        [-LEAD[1] * kc * jv(1, kc * CORE), mu * ks * jv(1, ks * CORE), mu * ks * yv(1, ks * CORE)],
        [0, jv(0, ks * COAT), yv(0, ks * COAT)],
    ])  # fmt: skip
    x = np.linalg.solve(a, [0, 0, 1])
    slope = -ks * (x[1] * jv(1, ks * COAT) + x[2] * yv(1, ks * COAT))
    solid = EPOXY[2] * (EDGE**2 - np.pi * COAT**2)
    return (solid - 2 * np.pi * COAT * mu * slope / omega**2) / EDGE**2


def _potential(z, dz, kind, k, r, lame, mu):
    """``u_r`` and ``u_theta``, ``s_rr`` and ``s_rt`` (times cos or sin theta) of the potential
    ``z(k r)`` of order one: of a P wave (``cos``) or of an S wave (``sin``)."""
    f, f1, f2 = z(1, k * r), k * dz(1, k * r, 1), k * k * dz(1, k * r, 2)
    if kind == "p":
        u, v, du, dv, div = f1, -f / r, f2, -f1 / r + f / r**2, -k * k * f
    else:
        u, v, du, dv, div = f / r, -f1, f1 / r - f / r**2, -f2, 0.0
    return np.array([u, v, lame * div + 2 * mu * du, mu * (-u / r + dv - v / r)])


def in_plane(omega, eta=0.0):
    """The exact density across the cylinders in a rigid matrix: P and S waves of order one
    in the core and in the coat, continuous, the outer circle moving as a rigid body."""
    lame, mu = (m * (1 + 1j * eta) for m in SILICONE[:2])

    def waves(r, lame, mu, rho, kinds):
        k = {"p": omega * np.sqrt(rho / (lame + 2 * mu)), "s": omega * np.sqrt(rho / mu)}
        return np.array(
            [_potential(z, dz, q, k[q], r, lame, mu) for z, dz in kinds for q in "ps"]
        ).T

    regular, both = [(jv, jvp)], [(jv, jvp), (yv, yvp)]
    outer = waves(COAT, lame, mu, SILICONE[2], both)
    a = np.zeros((6, 6), complex)
    a[:4, :2] = waves(CORE, *LEAD, regular)
    a[:4, 2:] = -waves(CORE, lame, mu, SILICONE[2], both)
    a[4:, 2:] = outer[:2]
    a[2:4] *= 1e-9
    scale = 1 / np.abs(a).max(axis=0)
    x = np.linalg.solve(a * scale, [0, 0, 0, 0, 1, -1]) * scale
    stress = outer[2:] @ x[2:]
    solid = EPOXY[2] * (EDGE**2 - np.pi * COAT**2)
    return (solid - np.pi * COAT / omega**2 * (stress[0] - stress[1])) / EDGE**2


def test_a_coated_cylinder_in_a_rigid_matrix(crystal):
    """The density along the cylinders and across them, without and with a loss of 10 % in the
    coat, below, between and above the first resonances; the sum over the modes at the same
    frequencies."""
    omega = 2 * np.pi * np.array([100.0, 300.0, 520.0, 700.0, 950.0])
    d = dynamic_density(crystal, MATERIALS, omega)
    f = np.pi * np.array([CORE**2, COAT**2 - CORE**2]) / EDGE**2
    mean = EPOXY[2] * (1 - f.sum()) + LEAD[2] * f[0] + SILICONE[2] * f[1]
    assert d.static == pytest.approx(mean, rel=1e-5)
    exact = np.array([[antiplane(w).real, in_plane(w).real] for w in omega])
    np.testing.assert_allclose(d.density[:, 2, 2], exact[:, 0], rtol=3e-4)
    np.testing.assert_allclose(d.density[:, 0, 0], exact[:, 1], rtol=5e-3)
    np.testing.assert_allclose(d.density[:, 1, 1], exact[:, 1], rtol=5e-3)
    assert np.any(exact < 0) and np.abs(d.density[:, 0, 2]).max() < 1e-5 * mean
    np.testing.assert_allclose(d.at(omega), d.density, atol=5e-4 * mean)
    lossy = dynamic_density(crystal, MATERIALS, omega, loss_factors={2: 0.1})
    exact = np.array([[antiplane(w, 0.1), in_plane(w, 0.1)] for w in omega])
    got = np.stack([lossy.density[:, 2, 2], lossy.density[:, 0, 0]], axis=1)
    assert np.all(np.abs(got / exact - 1) < [3e-4, 5e-3])
    assert np.all(lossy.density[:, 2, 2].imag < 0)


def test_negative_density_against_the_bloch_bands(crystal):
    """The interval of negative density is the band gap of the Bloch waves of the same mesh,
    in the plane and antiplane, to 0.2 %: the epoxy is hardly deformed."""
    d = dynamic_density(crystal, MATERIALS)
    assert d.frequencies.size == 200
    for direction, waves, below in (("P", "plane", 3), ((0, 0, 1), "shear", 1)):
        ks = np.pi / EDGE * np.array([[1e-3, 0, 0], [1, 0, 0], [1, 1, 0]])
        bands = band_structure(crystal, MATERIALS, ks, bands=below + 1, waves=waves)
        ((_, low, high),) = [g for g in bands.gaps() if g[0] == below]
        first = d.gaps(direction)[0]
        assert first[0] == pytest.approx(low, rel=2e-3)
        assert first[1] == pytest.approx(high, rel=2e-3)
    np.testing.assert_allclose(d.gaps("P")[0], d.gaps("S")[0], rtol=1e-3)


def test_the_waves_of_the_homogenized_medium(crystal):
    """The wavenumbers of the effective stiffness and the dynamic density are those of the
    Bloch waves of the cell to 0.5 %, in the gap of the plane, where the antiplane waves of the
    second branch propagate."""
    omega = 2 * np.pi * np.array([600.0])
    stiffness = stiffness_tensor(FEElasticProblem(crystal, MATERIALS, "periodic"))[0]
    k = dynamic_density(crystal, MATERIALS, omega).wavenumbers(stiffness)
    bloch = bloch_attenuation(crystal, MATERIALS, omega, count=3).wavenumbers
    for mine, theirs in zip(k, bloch, strict=True):
        near = np.abs(mine[:, None] - theirs[None, :]).min(axis=1)
        assert np.all(near < 5e-3 * np.abs(mine))
    assert np.all(k[0, :2].imag < 0) and np.all(np.abs(k[0, :2].real) < 1e-6 * np.abs(k[0, :2]))
    assert k[0, 2].real > 0 and k[0, 2].imag == 0


def test_choices_plots_and_refusals():
    """A cube of voxels held by two phases, a viscoelastic one, the figure; what is refused."""
    n = 6
    data = np.zeros((n,) * 3, np.uint8)
    data[1:5, 1:5, 1:5] = 1
    data[2:4, 2:4, 2:4] = 2
    image = mg.VoxelImage(data, 1.0 / n, periodic=True)
    stiff = Material(young=1000.0, poisson=0.3, density=1.0)
    soft = Material(young=1.0, poisson=0.3, density=1.0)
    heavy = Material(young=1000.0, poisson=0.3, density=10.0)
    materials = {0: stiff, 1: soft, 2: heavy}
    d = dynamic_density(image, materials)
    ((low, high), *_) = d.gaps()
    assert 0 < low < high and d.resonances.size == 24
    np.testing.assert_allclose(d.shares[:3].sum(axis=0), d.shares[:3].sum() / 3, rtol=1e-6)
    ax = d.plot(scale=1 / (2 * np.pi))
    assert ax.get_xlim()[1] == pytest.approx(2 * high / (2 * np.pi)) and ax.patches
    relaxing = Material(young=1.0, poisson=0.3, density=1.0,
                        viscoelasticity={"shear": [[0.5, 1.0]]})  # fmt: skip
    lossy = dynamic_density(image, {**materials, 1: relaxing}, [0.5 * low, low])
    assert np.all(np.einsum("fii->f", lossy.density).imag < 0)
    lossy.plot()
    held = dynamic_density(image, materials, [low], matrix=(0, 2), order=2)
    assert held.resonances[0] > low
    with pytest.raises(ValueError, match="only the matrix"):
        dynamic_density(image, materials, matrix=(0, 1, 2))
    with pytest.raises(ValueError, match="no element"):
        dynamic_density(image, materials, matrix=5)
    with pytest.raises(ValueError, match="density"):
        dynamic_density(image, {**materials, 1: Material(young=1.0, poisson=0.3)})


def test_from_the_command_line(tmp_path, capsys):
    """``morphogen dynamic-density``: the resonances, the gaps, the table and the figure."""
    import csv
    import json

    from morphogen.cli import main

    data = np.zeros((6, 6, 1), np.uint8)
    data[1:5, 1:5] = 1
    data[2:4, 2:4] = 2
    path = tmp_path / "cell.npz"
    mg.io.save_image(mg.VoxelImage(data, 1.0 / 6, periodic=True), path)
    command = ["dynamic-density", str(path), "--material", "0=young:1e3,poisson:0.3,density:1",
               "1=young:1,poisson:0.3,density:1", "2=young:1e3,poisson:0.3,density:10"]  # fmt: skip
    table, figure = tmp_path / "density.csv", tmp_path / "density.png"
    assert main([*command, "-o", str(table), "--figure", str(figure)]) == 0
    text = capsys.readouterr().out
    assert "moves these shares of the mass" in text and "(band gaps) along z" in text
    rows = list(csv.DictReader(table.open()))
    assert len(rows) == 200 and min(float(row["rho_xx"]) for row in rows) < 0
    assert figure.stat().st_size > 1000
    assert main([*command, "--frequencies", "0.1", "--loss", "1=0.1", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["density"][0][0][0] == pytest.approx(out["mean_density"], rel=0.02)
    assert out["density_imag"][0][0][0] < 0 and out["gaps"]["x"]
