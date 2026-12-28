"""Bloch waves of cells under load, in finite strains.

Exact references: the small waves on a uniform finite strain of a neo-Hookean block (the
acoustic tensor of its tangent), the transfer matrices of Rytov for a stretched laminate of
two neo-Hookean layers (each layer with the moduli and the reference density of its own
stretch), band gaps included; the natural state against `band_structure`; the first
instability of a square array of holes against the bifurcation of the 2 x 2 cell found by
group theory (`path_bifurcation`)."""

import numpy as np
import pytest
from scipy.optimize import brentq

from helpers import box_mesh
from morphogen.homogenization import VOID, Material, band_structure
from morphogen.homogenization.attenuation import bloch_attenuation, laminate_bloch
from morphogen.homogenization.behaviours import Plasticity
from morphogen.homogenization.loaded_waves import loaded_band_structure, loaded_cell
from morphogen.homogenization.rows import row_scattering, row_transmissibility
from morphogen.image import VoxelImage

NEO = {"model": "neo_hookean"}
SOFT = Material(young=1.0, poisson=0.3, density=1.0, hyperelasticity=NEO)
HARD = Material(young=6.0, poisson=0.2, density=2.0, hyperelasticity=NEO)


def held(strain, increments=4):
    """A path to a strain of every component, those not given held at zero."""
    full = {name: 0.0 for name in ("11", "22", "33", "23", "31", "12")}
    return {"times": [0, 1], "increments": increments, "strain": {**full, **strain}}


def stretched(material, stretch):
    """A neo-Hookean material stretched along x alone, ``psi = mu/2 (J^(-2/3) I1 - 3) + K/2
    (J - 1)^2``, ``J = l``: its nominal stress along x and the moduli ``d2 psi / d F11^2``,
    ``d2 psi / d F21^2`` of its P and S waves along x."""
    mu = material.young / (2 * (1 + material.poisson))
    bulk = material.young / (3 * (1 - 2 * material.poisson))
    l = stretch
    stress = 0.5 * mu * (4 / 3 * l ** (1 / 3) - 4 / 3 * l ** (-5 / 3)) + bulk * (l - 1)
    p = 0.5 * mu * (4 / 9 * l ** (-2 / 3) + 20 / 9 * l ** (-8 / 3)) + bulk
    return stress, p, mu * l ** (-2 / 3)


def linear(p, s, density):
    """The isotropic linear material whose P and S waves have the moduli ``p`` and ``s``."""
    nu = (p - 2 * s) / (2 * (p - s))
    return Material(young=2 * s * (1 + nu), poisson=nu, density=density)


def test_waves_of_a_stretched_block():
    """A uniform finite strain: the waves along x of the reference block are plane waves of
    moduli d2 psi / dF2 on the reference density, long and short ones."""
    cell = box_mesh((2, 1, 1), upper=(0.2, 0.1, 0.1), order=2)
    k = np.array([[1e-2, 0.0, 0.0], [1.0, 0.0, 0.0]])
    r = loaded_band_structure(cell, {0: SOFT}, held({"11": -0.3}), k, bands=3)
    assert len(r) == 2 and r.stable.all() and r.instability() is None
    np.testing.assert_allclose(r.strain[1], [-0.3, 0, 0, 0, 0, 0], atol=1e-14)
    stress, p, s = stretched(SOFT, 0.7)
    assert r.stress[1, 0] == pytest.approx(stress, rel=1e-8)
    exact = np.sqrt([s, s, p])  # unit density
    np.testing.assert_allclose(r[1].frequencies / k[:, :1], [exact, exact], rtol=2e-6)
    np.testing.assert_allclose(r.squares, r.squares.clip(0))


def test_band_gaps_of_a_stretched_laminate():
    """Two neo-Hookean layers stretched by 40 % across them: the bands of each load are those
    of Rytov's transfer matrices with the stretched moduli of each layer; the load moves the
    gaps."""
    cell = box_mesh((16, 1, 1), upper=(1.0, 0.0625, 0.0625), order=2,
                    phase=lambda c: (c[:, 0] >= 0.5).astype(int))  # fmt: skip
    materials = {0: SOFT, 1: HARD}
    r = loaded_band_structure(cell, materials, held({"11": 0.4}), ("G", "X"), bands=9, points=4)
    natural = band_structure(cell, materials, ("G", "X"), bands=9, points=4)
    np.testing.assert_allclose(r[0].frequencies, natural.frequencies, atol=2e-6)
    # the same nominal stress in both layers, the mean stretch 1.4
    soft = brentq(lambda l: stretched(SOFT, l)[0] - stretched(HARD, 2.8 - l)[0], 1.4, 1.8)
    layers = [(0.5, linear(*stretched(m, l)[1:], m.density))
              for m, l in ((SOFT, soft), (HARD, 2.8 - soft))]  # fmt: skip
    k = r[1].wavevectors[1:-1, 0]  # inside the zone: every wave of a k distinct from -k
    for j, wave in enumerate(r[1].frequencies[1:-1, :6].T):
        found = [np.abs(np.angle(laminate_bloch(layers, wave, wave=kind, axis=0)
                                 .multipliers[:, 0])) for kind in "ps"]  # fmt: skip
        error = np.min([np.abs(f - k) for f in found], axis=0)  # (unit period)
        assert np.all(error < 2e-3), (j, error)
    before, after = r[0].gaps(), r[1].gaps()
    assert before and after
    # the edges of the first gap of the S waves at k = pi / L: tr T = -2
    rows = r.gaps()
    assert {row["state"] for row in rows} == {0, 1}
    assert abs(after[0][1] / before[0][1] - 1) > 0.02


def test_rows_of_loaded_cells():
    """A row of cells of the laminate stretched by 40 %: the damped waves and the motion of the
    end of five cells are those of the matrices of the stretched layers, whose losses act on
    their moduli and not on the stiffness ``S11`` that the tension adds."""
    cell = box_mesh((16, 1, 1), upper=(1.0, 0.0625, 0.0625), order=2,
                    phase=lambda c: (c[:, 0] >= 0.5).astype(int))  # fmt: skip
    materials, losses = {0: SOFT, 1: HARD}, {0: 0.1, 1: 0.03}
    natural, loaded = loaded_cell(cell, materials, held({"11": 0.4}), at=[0.0, 1.0])
    assert (natural.time, loaded.time) == (0.0, 1.0) and "time 1" in repr(loaded)
    np.testing.assert_allclose(loaded.strain, [0.4, 0, 0, 0, 0, 0], atol=1e-12)
    soft = brentq(lambda l: stretched(SOFT, l)[0] - stretched(HARD, 2.8 - l)[0], 1.4, 1.8)
    assert loaded.stress[0] == pytest.approx(stretched(SOFT, soft)[0], rel=1e-5)
    omega = np.array([0.6, 1.7, 3.1])
    for wave, which in (("p", 1), ("s", 2)):
        period = []
        for w in omega:
            matrix = np.eye(2, dtype=complex)
            for p, l in ((0, soft), (1, 2.8 - soft)):
                values, density = stretched(materials[p], l), materials[p].density
                modulus = values[which] + 1j * losses[p] * (values[which] - values[0] / l)
                k, z = w * np.sqrt(density / modulus), w * np.sqrt(density * modulus)
                matrix = np.array([[np.cos(0.5 * k), np.sin(0.5 * k) / z],
                                   [-z * np.sin(0.5 * k), np.cos(0.5 * k)]]) @ matrix  # fmt: skip
            period.append(matrix)
        waves = bloch_attenuation(loaded, None, omega, loss_factors=losses, count=6).multipliers
        for found, matrix in zip(waves, period, strict=True):
            exact = np.linalg.eigvals(matrix)
            exact = exact[np.argmin(np.abs(exact))]  # the wave that decays
            assert np.abs(found - exact).min() < 2e-3
        row = row_transmissibility(loaded, None, omega, count=5, direction=wave,
                                   loss_factors=losses)  # fmt: skip
        end = [1.0 / np.linalg.matrix_power(m, 5)[1, 1] for m in period]  # (unit determinant)
        moved = row.motion[:, -1, 0 if wave == "p" else 1]
        np.testing.assert_allclose(moved, end, atol=6e-3 * np.abs(end).max())
    # the natural state, by its tangent or by its materials; a graded row of both
    options = {"count": 2, "direction": "p", "loss_factors": losses}
    start = row_transmissibility(natural, None, omega, **options)
    same = row_transmissibility(cell, materials, omega, **options)
    np.testing.assert_allclose(start.motion, same.motion, rtol=1e-7, atol=1e-9)
    mixed = row_transmissibility([loaded, cell], [None, materials], omega, direction="p")
    assert mixed.n_cells == 2


def test_loaded_cells_reject():
    cell, omega = box_mesh((2, 1, 1), order=2), [1.0]
    state = loaded_cell(cell, {0: SOFT}, held({"11": 0.1}), losses=False)
    with pytest.raises(ValueError, match="was not kept"):
        row_transmissibility(state, None, omega, loss_factors={0: 0.1})
    with pytest.raises(ValueError, match="none for a cell in its natural state"):
        row_transmissibility(cell, None, omega)
    with pytest.raises(ValueError, match="order"):
        row_transmissibility(state, None, omega, order=1)
    with pytest.raises(ValueError, match="natural state"):
        row_scattering(state, None, omega)
    with pytest.raises(ValueError, match="those of its loading path"):
        bloch_attenuation(state, None, omega, dtemp=10.0)
    with pytest.raises(ValueError, match="not ends of the steps"):
        loaded_cell(cell, {0: SOFT}, held({"11": 0.1}), at=0.3)


def test_a_heavy_mass_on_light_springs():
    """Two rigid masses joined by a spring 1e-9 times as light, the resonance far below those of
    the elements: the three translations at k = 0 are told from the resonance ``sqrt(2 K / m)``,
    whose square is 1e-11 of that of the elements, in the natural state and in the loaded one."""
    cell = box_mesh((6, 1, 1), upper=(6.0, 1.0, 1.0), order=2,
                    phase=lambda c: np.where((c[:, 0] > 2) & (c[:, 0] < 4), 0,
                                             np.where(np.abs(c[:, 0] - 3) > 2, 0, 1)))  # fmt: skip
    materials = {0: Material(young=1.0, poisson=0.0, density=1e-9),
                 1: Material(young=1e5, poisson=0.0, density=1.0)}  # fmt: skip
    # springs of the lengths 2 and 2 between two masses 1: the relative motions along x and
    # across it, of the reduced mass 1/2
    exact = np.sqrt([1.0, 1.0, 2.0])
    k = np.zeros((1, 3))
    natural = band_structure(cell, materials, k, bands=6).frequencies[0]
    r = loaded_band_structure(cell, materials, held({"11": 1e-6}, 1), k, bands=6)
    for found in (natural, r[0].frequencies[0], r[1].frequencies[0]):
        assert found[2] < 1e-2
        np.testing.assert_allclose(found[3:], exact, rtol=0.02)
    assert r.stable.all()


def holes(n, cells, porosity=0.5):
    """A square array of circular holes, ``n`` voxels per period of 1, one voxel thick."""
    x = (np.arange(n * cells) + 0.5) / n
    d = (x % 1.0) - 0.5
    solid = d[:, None] ** 2 + d[None, :] ** 2 > porosity / np.pi
    return VoxelImage(solid.astype(np.uint8)[:, :, None], 1.0 / n, periodic=True)


def test_the_first_instability_is_the_bifurcation_of_the_doubled_cell():
    """The square array of holes under compression: the squared frequency of the wave of
    k = (pi, pi) of the primitive cell vanishes where the tangent of the 2 x 2 cell loses its
    positive definiteness in the irrep that doubles the period, on the same mesh."""
    from morphogen.homogenization import path_bifurcation

    materials = {0: VOID, 1: Material(young=1.0, poisson=0.3, density=1.0)}
    path = {"times": [0, 1], "increments": 9,
            "strain": {"22": -0.09, "33": 0, "12": 0, "23": 0, "31": 0}}  # fmt: skip
    r = loaded_band_structure(holes(12, 1), materials, path, ("X", "M", "G"), at="steps",
                              waves="plane", bands=2, points=2, order=1)  # fmt: skip
    b = path_bifurcation(holes(12, 2), path, materials=materials, cells=(2, 2, 1))
    time, wave = r.instability()
    np.testing.assert_allclose(wave, [np.pi, np.pi, 0.0])
    assert 0.5 < time < 1.0 and time == pytest.approx(b.first[0], rel=1e-5)
    first = int(np.argmin(r.stable))
    assert not r.stable[first:].any() and r.times[first] > time
    corner = r.squares[:, 2, 0]  # M
    assert corner[first] < 0 and r[first].frequencies[2, 0] == 0.0


def test_loaded_waves_reject():
    cell = box_mesh((2, 1, 1), order=1)
    plastic = Material(young=1.0, poisson=0.3, density=1.0, plasticity=Plasticity(0.01))
    for material in (plastic, Material(young=1.0, poisson=0.3, density=1.0,
                                       viscoelasticity={"shear": [[0.5, 1.0]]})):  # fmt: skip
        with pytest.raises(ValueError, match="does not follow the tangent of its loading"):
            loaded_band_structure(cell, {0: material}, held({"11": 0.1}))
    with pytest.raises(ValueError, match="density"):
        loaded_band_structure(cell, {0: Material(young=1.0, poisson=0.3)}, held({"11": 0.1}))
    with pytest.raises(ValueError, match="not ends of the steps"):
        loaded_band_structure(cell, {0: SOFT}, held({"11": 0.1}), at=[0.3])
    with pytest.raises(ValueError, match="waves: one of"):
        loaded_band_structure(cell, {0: SOFT}, held({"11": 0.1}), waves="acoustic")
    with pytest.raises(ValueError, match="in the plane of the cell"):
        loaded_band_structure(cell, {0: SOFT}, held({"23": 0.1}), waves="plane")


def test_loaded_bands_from_the_command_line(tmp_path, capsys):
    """``morphogen bands --load``: the gaps at each state, the first instability, the signed
    frequencies in the table and the map of the gaps."""
    import csv
    import json

    from morphogen import io
    from morphogen.cli import main

    image = tmp_path / "holes.npz"
    io.save_image(holes(12, 1), image)
    command = ["bands", str(image), "--material", "0=void", "1=young:1,poisson:0.3,density:1",
               "--waves", "plane", "--path", "X", "M", "--points", "2", "--bands", "3",
               "--order", "1",
               "--load", "t=0,1 n=8 E22=0,-0.08 E33=0 E12=0 E23=0 E31=0"]  # fmt: skip
    table, figure = tmp_path / "bands.csv", tmp_path / "gaps.png"
    assert main([*command, "-o", str(table), "--figure", str(figure)]) == 0
    text = capsys.readouterr().out
    assert "natural state" in text and "E22=-0.08" in text and ": unstable" in text
    assert "first instability at t = 0.7" in text and "(3.142 3.142 0)" in text
    rows = list(csv.DictReader(table.open()))
    assert len(rows) == 6 and float(rows[-1]["omega1"]) < 0 < float(rows[2]["omega1"])
    assert figure.stat().st_size > 1000
    assert main([*command, "--at", "0.5", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [state["time"] for state in out["states"]] == [0.5]
    assert out["states"][0]["stable"] and out["instability"] is None
    assert main([*command, "--plate"]) != 0
