"""Piezoelectric patches wired to circuits (morphogen.homogenization.shunts): a layer poled along
the wave against its exact one-dimensional solution, a beam with ten bimorph patches against beam
theory and published shares of harvested power (Lin et al. 2021)."""

from __future__ import annotations

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization import (
    Electrodes,
    Material,
    Shunt,
    bloch_attenuation,
    patch_capacitance,
    patched_beam,
    row_scattering,
    row_transmissibility,
    tuned_inductance,
)
from morphogen.homogenization.bloch import voxel_tet_mesh
from morphogen.homogenization.coupled import piezoelectric_ceramic, poled_ceramic

# --- a layer poled along the axis between two layers of metal ---------------------------------
METAL, DENSITY = 1.0e11, 2700.0
CERAMIC, HEAVY, E33, KAPPA = 1.2e11, 7500.0, 20.0, 1.0e-8
VOXEL = 1.0e-3
AREA, LAYER = VOXEL**2, 8 * VOXEL
CAPACITANCE = KAPPA * AREA / LAYER
OMEGA0 = 2 * np.pi * 1.0e5
RESISTANCE = 1 / (OMEGA0 * CAPACITANCE)
SWEEP = 2 * np.pi * np.array([3.0e4, 6.1e4, 9.3e4, 1.24e5, 1.9e5])
FACES = Electrodes(live=[(1, "+x")], ground=[(1, "-x")])


def _materials():
    e = np.zeros((3, 6))
    e[0, 0] = E33
    return {
        0: Material(young=METAL, poisson=0.0, density=DENSITY),
        1: Material(young=CERAMIC, poisson=0.0, density=HEAVY, permittivity=KAPPA,
                    coupling={"piezoelectric": e.tolist()}),
    }  # fmt: skip


def _stack():
    data = np.zeros((16, 1, 1), np.uint8)
    data[4:12] = 1
    return mg.VoxelImage(data, VOXEL, periodic=True)


def _bar(omega, modulus, density, length):
    k = omega * np.sqrt(density / modulus)
    s, c = np.sin(k * length), np.cos(k * length)
    return modulus * k / s * np.array([[c, -1], [-1, c]], complex)


def _exact_cell(omega, shunt, tangent=0.0):
    """The stiffness of the two faces of a cell and its voltage, by the waves of the open
    ceramic and its electric displacement ``D``: ``sigma = C^D u' - h D``, ``V = h [u] - D L /
    kappa``, the current ``i omega A D = Y V``."""
    kappa = KAPPA * (1 - 1j * tangent)
    h = E33 / kappa
    y = shunt.admittance(omega) / (1j * omega * AREA)
    gain = kappa / LAYER if np.isinf(y) else y / (1 + y * LAYER / kappa)
    d = np.array([-h, h])
    ceramic = _bar(omega, CERAMIC + E33 * h, HEAVY, LAYER) - gain * np.outer(d, d)
    volt = d * (1 - gain * LAYER / kappa)
    k = np.zeros((4, 4), complex)
    metal = _bar(omega, METAL, DENSITY, 4 * VOXEL)
    k[:2, :2] += metal
    k[1:3, 1:3] += ceramic
    k[2:, 2:] += metal
    inside = -np.linalg.solve(k[1:3, 1:3], k[1:3][:, [0, 3]])
    faces = k[np.ix_([0, 3], [0, 3])] + k[np.ix_([0, 3], [1, 2])] @ inside
    return faces, volt @ inside


def _exact_row(omega, shunts, tangent=0.0):
    """The reflected, transmitted and harvested shares, and the voltages."""
    z = 1j * omega * np.sqrt(METAL * DENSITY)
    beyond, gains, volts = [z], [], []
    for shunt in reversed(shunts):
        k, volt = _exact_cell(omega, shunt, tangent)
        gain = -k[1, 0] / (k[1, 1] + beyond[0])
        beyond.insert(0, k[0, 0] + k[0, 1] * gain)
        gains.insert(0, gain)
        volts.insert(0, volt)
    q = [2 * z / (z + beyond[0])]
    for gain in gains:
        q.append(gain * q[-1])
    power = 0.5 * omega * z.imag * AREA
    v = np.array([volt @ q[i : i + 2] for i, volt in enumerate(volts)])
    taken = [s.harvested(omega, u) / power for s, u in zip(shunts, v, strict=True)]
    return abs(q[0] - 1) ** 2, abs(q[-1]) ** 2, np.array(taken), v


def test_circuits():
    """The admittance and the power of the load of the circuits."""
    r, coil, c, w = 100.0, 0.02, 1e-6, 5000.0
    parallel = Shunt(resistance=r, inductance=coil, capacitance=c, inductor_resistance=5.0)
    y = 1 / r + 1 / (5.0 + 1j * w * coil) + 1j * w * c
    assert parallel.admittance(w) == pytest.approx(y)
    assert parallel.harvested(w, 3.0 + 4.0j) == pytest.approx(25 / (2 * r))
    series = Shunt(resistance=r, inductance=coil, capacitance=c, connection="series")
    z = r + 1j * w * coil + 1 / (1j * w * c)
    assert series.admittance(w) == pytest.approx(1 / z)
    assert series.harvested(w, 5.0) == pytest.approx(0.5 * r * 25 / abs(z) ** 2)
    assert Shunt().admittance(w) == 0 and np.isinf(Shunt(resistance=0.0).admittance(w))
    assert Shunt(resistance=0.0).harvested(w, 0.0) == 0
    assert Shunt(capacitance=0.0, connection="series").admittance(w) == 0
    assert tuned_inductance(c, 1e3) == pytest.approx(1.0)
    for wrong in ({"resistance": -1.0}, {"inductance": np.nan}, {"connection": "star"},
                  {"capacitance": np.inf}, {"inductor_resistance": 1.0}):  # fmt: skip
        with pytest.raises(ValueError, match="shunt"):
            Shunt(**wrong)


@pytest.mark.parametrize(
    "shunt",
    [
        Shunt(),
        Shunt(resistance=0.0),
        Shunt(resistance=RESISTANCE),
        Shunt(resistance=3 * RESISTANCE, inductance=tuned_inductance(CAPACITANCE, OMEGA0)),
        Shunt(resistance=0.3 * RESISTANCE, inductance=tuned_inductance(CAPACITANCE, OMEGA0),
              connection="series"),
        Shunt(resistance=2 * RESISTANCE, capacitance=-1.5 * CAPACITANCE),
    ],
    ids=["open", "short", "R", "RL parallel", "RL series", "negative C"],
)  # fmt: skip
def test_a_poled_layer_against_its_exact_waves(shunt):
    """Three cells, for each kind of circuit: the shares of the power, those harvested in each
    cell and the voltages to 1e-4; nothing else dissipates."""
    r = row_scattering(_stack(), _materials(), SWEEP, count=3, electrodes=FACES, shunts=shunt,
                       order=2)  # fmt: skip
    for i, omega in enumerate(SWEEP):
        back, through, taken, volts = _exact_row(omega, [shunt] * 3)
        assert r.reflected[i] == pytest.approx(back, abs=1e-4)
        assert r.transmitted[i] == pytest.approx(through, abs=1e-4)
        np.testing.assert_allclose(r.harvested[i], taken, atol=1e-4)
        np.testing.assert_allclose(r.voltages[i, :, 0], volts, atol=2e-4 * np.abs(volts).max())
    np.testing.assert_allclose(r.balance, 1.0, atol=1e-10)
    assert np.abs(r.dissipated).max() < 1e-10


def test_graded_and_lossy_rows():
    """Circuits that differ from cell to cell and a dielectric loss, against the exact waves; a
    cell without electrodes among the others; the figure."""
    shunts = [Shunt(resistance=RESISTANCE * x) for x in (0.5, 1.0, 2.0)]
    r = row_scattering(_stack(), _materials(), SWEEP, count=3, electrodes=FACES, shunts=shunts,
                       dielectric_losses={1: 0.05}, order=2)  # fmt: skip
    for i, omega in enumerate(SWEEP):
        back, through, taken, _ = _exact_row(omega, shunts, 0.05)
        assert r.reflected[i] == pytest.approx(back, abs=1e-4)
        np.testing.assert_allclose(r.harvested[i], taken, atol=1e-4)
        lost = 1 - back - through - taken.sum()
        assert lost > 1e-3 and r.dissipated[i].sum() == pytest.approx(lost, abs=1e-4)
    stack, plain = _stack(), mg.VoxelImage(np.zeros((4, 1, 1), np.uint8), VOXEL, periodic=True)
    mixed = row_scattering([plain, stack], _materials(), SWEEP, electrodes=[None, FACES],
                           shunts=[None, shunts[0]], order=2)  # fmt: skip
    alone = row_scattering(stack, _materials(), SWEEP, electrodes=FACES, shunts=shunts[0], order=2)
    np.testing.assert_allclose(mixed.harvested[:, 1], alone.harvested[:, 0], atol=1e-5)
    assert np.all(mixed.harvested[:, 0] == 0) and np.all(mixed.voltages[:, 0] == 0)
    labels = [t.get_text() for t in r.plot().get_legend().get_texts()]
    assert labels == ["transmitted", "harvested", "dissipated", "reflected"]


def test_shaken_rows_and_bloch_waves():
    """The Bloch waves of the shunted cell against ``2 cos kL = -(K_00 + K_11) / K_01``; the
    power harvested in a row shaken at its base is what the base gives."""
    shunt = Shunt(resistance=3 * RESISTANCE, inductance=tuned_inductance(CAPACITANCE, OMEGA0))
    mesh = voxel_tet_mesh(_stack()).quadratic()
    waves = bloch_attenuation(mesh, _materials(), SWEEP, electrodes=FACES, shunts=shunt)
    for i, omega in enumerate(SWEEP):
        k, _ = _exact_cell(omega, shunt)
        kl = np.arccos(-(k[0, 0] + k[1, 1]) / (2 * k[0, 1]))
        exact = np.exp(np.array([1j, -1j]) * kl)
        found = np.exp(-1j * waves.wavenumbers[i] * waves.period)
        gap = np.abs(found[None, :] - exact[:, None]) / np.abs(exact[:, None])
        assert np.nanmin(gap) < 1e-3
    r = row_transmissibility(_stack(), _materials(), SWEEP, count=2, electrodes=FACES,
                             shunts=shunt, order=2)  # fmt: skip
    assert np.all(r.harvested.sum(axis=1) > 0)
    assert np.abs(r.dissipated).max() < 1e-8 * r.harvested.max()


# --- the metabeam of Lin et al. (2021), of 10 bimorph patches ---------------------------------
HOST, WIDTH, PATCH, SHEET, GAP = 2e-3, 5e-3, 25e-3, 0.3e-3, 35.5e-3  # m
STEEL, RHO_S, C11, RHO_P, E31, C_EQ = 70e9, 2700.0, 60.6e9, 7500.0, -16.6, 12.5e-9
LOAD = Shunt(resistance=13e3, inductance=0.2)


def _metabeam():
    """A cell of the beam: its host (phase 0) between an upper (1) and a lower (2) patch."""
    mesh, pair = patched_beam(PATCH + GAP, HOST, PATCH, SHEET, width=WIDTH)
    assert pair == BIMORPH and mesh.order == 2
    kappa = C_EQ * SHEET / (2 * WIDTH * PATCH)
    ceramic = Material(young=C11, poisson=0.0, density=RHO_P, permittivity=kappa,
                       coupling={"piezoelectric": poled_ceramic(E31, 0, 0).tolist()})  # fmt: skip
    metal = Material(young=STEEL, poisson=0.0, density=RHO_S)
    return mesh, {0: metal, 1: ceramic, 2: ceramic}


BIMORPH = Electrodes(live=[(1, "+z"), (2, "-z")], ground=[(1, "-z"), (2, "+z")])


def _beam_theory(omega, count):
    """The harvested share of each patch by the beam theory of Euler and Bernoulli."""

    def stiffness(bending, mass, length):
        k = (omega**2 * mass / bending) ** 0.25 * np.array([1, -1, 1j, -1j])
        f = np.exp(k * np.array([0, length])[:, None])
        motion = np.array([f[0], k * f[0], f[1], k * f[1]])
        force = bending * np.array([k**3 * f[0], -(k**2) * f[0], -(k**3) * f[1], k**2 * f[1]])
        return force @ np.linalg.inv(motion)

    host, mass = STEEL * WIDTH * HOST**3 / 12, RHO_S * WIDTH * HOST
    half = HOST / 2
    clad = 2 * WIDTH / 3 * (STEEL * half**3 + C11 * ((half + SHEET) ** 3 - half**3))
    ends = stiffness(host, mass, GAP / 2)
    patch = stiffness(clad, mass + 2 * RHO_P * WIDTH * SHEET, PATCH)
    charge = WIDTH * E31 * (SHEET + HOST) * np.array([0, -1, 0, 1.0])
    gain = 1 / (C_EQ + LOAD.admittance(omega) / (1j * omega))
    k = np.zeros((8, 8), complex)
    k[:4, :4] += ends
    k[2:6, 2:6] += patch + gain * np.outer(charge, charge)
    k[4:, 4:] += ends
    out, inside = [0, 1, 6, 7], [2, 3, 4, 5]
    g = -np.linalg.solve(k[np.ix_(inside, inside)], k[np.ix_(inside, out)])
    cell = k[np.ix_(out, out)] + k[np.ix_(out, inside)] @ g
    wave = (omega**2 * mass / host) ** 0.25
    s = np.array([-1j * wave, -wave])
    right = host * np.array([s**3, -(s**2)]) @ np.linalg.inv(np.array([[1, 1], s]))
    flip = np.diag([1, -1])
    left = flip @ right @ flip
    beyond, gains = [right], []
    for _ in range(count):
        gains.insert(0, -np.linalg.solve(cell[2:, 2:] + beyond[0], cell[2:, :2]))
        beyond.insert(0, cell[:2, :2] + cell[:2, 2:] @ gains[0])
    incident = np.array([1, s[0]])
    traction = host * np.array([s[0] ** 3, -(s[0] ** 2)])
    q = [np.linalg.solve(left + beyond[0], left @ incident + traction)]
    for x in gains:
        q.append(x @ q[-1])
    volts = [gain * charge @ g @ np.concatenate(q[i : i + 2]) for i in range(count)]
    return np.array([LOAD.harvested(omega, v) for v in volts]) / (host * wave**3 * omega)


def test_the_metabeam_of_lin():
    """Ten patches with 13 kOhm and 200 mH in parallel harvest 95 % of the power of a bending
    wave at 3.1 kHz and 51 % at 5.8 kHz, half of the first in the first two patches (Lin et al.
    2021); beam theory and finite elements agree to 2 % of the incident power."""
    mesh, materials = _metabeam()
    c = patch_capacitance(mesh, materials, BIMORPH, free="z")
    assert c == pytest.approx([C_EQ], rel=1e-6)
    assert tuned_inductance(C_EQ, 2 * np.pi * 3183.1) == pytest.approx(LOAD.inductance, rel=1e-4)
    omega = 2 * np.pi * np.array([2600.0, 3060.0, 4500.0, 5820.0])
    r = row_scattering(mesh, materials, omega, count=10, incident=(0, 0, 1), free="z",
                       electrodes=BIMORPH, shunts=LOAD)  # fmt: skip
    theory = np.array([_beam_theory(w, 10) for w in omega])
    np.testing.assert_allclose(r.harvested.sum(axis=1), theory.sum(axis=1), atol=0.02)
    np.testing.assert_allclose(r.harvested[1], theory[1], atol=0.01)
    np.testing.assert_allclose(r.harvested.sum(axis=1)[[1, 3]], [0.95, 0.51], atol=0.01)
    assert r.harvested[1, :2].sum() / r.harvested[1].sum() == pytest.approx(0.5, abs=0.02)
    np.testing.assert_allclose(r.balance, 1.0, atol=1e-9)


def test_a_beam_with_patches():
    """The cell of a beam with a patch on one face: its volumes, its patch in the middle; the
    sizes that make no cell are refused."""
    mesh, pair = patched_beam(40.0, 2.0, 10.0, 0.5, width=5.0, both=False, elements=4)
    volumes = np.bincount(mesh.phase, mesh.volumes())
    np.testing.assert_allclose(volumes, [400.0, 25.0])
    np.testing.assert_allclose(mesh.upper - mesh.lower, [40.0, 5.0, 2.5])
    patch = mesh.nodes[np.unique(mesh.elements[mesh.phase == 1])]
    np.testing.assert_allclose([patch.min(axis=0), patch.max(axis=0)], [[15, 0, 2], [25, 5, 2.5]])
    assert pair == Electrodes(live=(1, "+z"), ground=(1, "-z"))
    with pytest.raises(ValueError, match="shorter than the cell"):
        patched_beam(10.0, 2.0, 10.0, 0.5, width=5.0)
    with pytest.raises(ValueError, match="thickness: positive"):
        patched_beam(10.0, 0.0, 5.0, 0.5, width=5.0)


def test_the_inductance_tuned_with_a_bonded_patch():
    """The capacitance of a layer poled along the row whose ends alone are held is that of its
    three layers in series; an inductance tuned with that of a bonded ceramic harvests the most
    at its frequency, one tuned with the clamped capacitance 25 % below."""
    # under one volt the ceramic pushes with E33 / L on its own stiffness and that of the metal
    elongation = E33 / LAYER / (CERAMIC / LAYER + METAL / (8 * VOXEL))
    exact = AREA / LAYER * (KAPPA + E33 * elongation)
    ends = patch_capacitance(_stack(), _materials(), FACES, order=2, held="ends")
    assert ends == pytest.approx([exact], rel=1e-9)
    assert patch_capacitance(_stack(), _materials(), FACES, order=2) == pytest.approx([CAPACITANCE])
    with pytest.raises(ValueError, match="held: among"):
        patch_capacitance(_stack(), _materials(), FACES, held="face")
    mesh, pair = patched_beam(PATCH + GAP, HOST, PATCH, SHEET, width=WIDTH)
    pzt = piezoelectric_ceramic("PZT-5H")
    materials = {0: Material(young=STEEL, poisson=0.33, density=RHO_S), 1: pzt, 2: pzt}
    hertz, target = np.arange(2200.0, 3700.0, 100.0), 3200.0
    peaks = []
    for held in ("ends", "cell"):
        c = patch_capacitance(mesh, materials, pair, free="yz", held=held)[0]
        shunt = Shunt(resistance=13e3, inductance=tuned_inductance(c, 2 * np.pi * target))
        r = row_scattering(mesh, materials, 2 * np.pi * hertz, count=10, incident=(0, 0, 1),
                           free="yz", electrodes=pair, shunts=shunt)  # fmt: skip
        peaks.append(hertz[r.harvested.sum(axis=1).argmax()])
    assert abs(peaks[0] - target) <= 100.0 and 2300.0 <= peaks[1] <= 2500.0


def test_refusals():
    """Electrodes that touch, a patch without a ground or at the end of the cell, circuits
    without a patch."""
    stack, materials, omega = _stack(), _materials(), [1.0e5]

    def solve(**k):
        return row_scattering(stack, k.pop("materials", materials), omega, **k)

    with pytest.raises(ValueError, match="need electrodes"):
        solve(shunts=Shunt())
    with pytest.raises(ValueError, match="need electrodes"):
        bloch_attenuation(voxel_tet_mesh(stack), materials, omega, shunts=Shunt())
    with pytest.raises(ValueError, match="touches"):
        solve(electrodes=Electrodes(live=[(1, "+x")], ground=[(1, "+x")]))
    with pytest.raises(ValueError, match="no node"):
        solve(electrodes=Electrodes(live=lambda x: x[:, 0] < 0, ground=[(1, "-x")]))
    with pytest.raises(ValueError, match="not a piezoelectric phase"):
        solve(electrodes=Electrodes(live=[(0, "+x")], ground=[(1, "-x")]))
    with pytest.raises(ValueError, match="one per cell"):
        solve(electrodes=FACES, shunts=[Shunt()] * 3)
    with pytest.raises(ValueError, match="no phase has piezoelectric"):
        solve(electrodes=FACES, materials={0: materials[0], 1: materials[0]})
    with pytest.raises(ValueError, match="end face"):
        solve(electrodes=FACES, materials={0: materials[1], 1: materials[1]})
    bare = Material(young=CERAMIC, poisson=0.0, density=HEAVY, coupling=materials[1].coupling)
    with pytest.raises(ValueError, match="permittivity"):
        solve(electrodes=FACES, materials={0: materials[0], 1: bare})
    data = np.zeros((7, 1, 1), np.uint8)
    data[1:3], data[4:6] = 1, 2
    two = mg.VoxelImage(data, VOXEL, periodic=True)
    three = {**materials, 2: materials[1]}
    with pytest.raises(ValueError, match="without a ground"):
        row_scattering(two, three, omega, electrodes=FACES)
    pairs = [FACES, Electrodes(live=(2, "-x"), ground=(2, "+x"))]
    r = row_scattering(two, three, omega, electrodes=pairs, order=2,
                       shunts=[(Shunt(resistance=RESISTANCE), None)])  # fmt: skip
    assert r.voltages.shape == (1, 1, 2) and np.all(r.voltages != 0) and r.harvested[0, 0] > 0
    with pytest.raises(ValueError, match="parts"):
        Electrodes(live=[(1, "up")], ground=[(1, "-x")])


def test_from_the_command_line(tmp_path, capsys):
    """``morphogen row`` with patches: the harvested shares are those of the library."""
    import csv

    import yaml

    from morphogen.cli import main

    path, spec, table = tmp_path / "cell.npz", tmp_path / "phases.yaml", tmp_path / "row.csv"
    mg.io.save_image(_stack(), path)
    e = np.zeros((3, 6))
    e[0, 0] = E33
    spec.write_text(yaml.safe_dump({
        0: {"young": METAL, "poisson": 0.0, "density": DENSITY},
        1: {"young": CERAMIC, "poisson": 0.0, "density": HEAVY, "permittivity": KAPPA,
            "coupling": {"piezoelectric": e.tolist()}}}))  # fmt: skip
    command = ["row", str(path), "--materials", str(spec), "--count", "3", "--frequencies",
               str(SWEEP[1]), "--live", "1:+x", "--ground", "1:-x"]  # fmt: skip
    assert main([*command, "--shunt", f"R={RESISTANCE}", "-o", str(table)]) == 0
    assert "most harvested" in capsys.readouterr().out
    (row,) = csv.DictReader(table.open())
    taken = _exact_row(SWEEP[1], [Shunt(resistance=RESISTANCE)] * 3)[2]
    assert [float(row[f"harvested_{i}"]) for i in (1, 2, 3)] == pytest.approx(taken, abs=1e-4)
    assert main([*command, "--shunt", "R=1", "series", "volts=3"]) != 0
    assert main([*command[:-2], "--shunt", "R=1"]) != 0
