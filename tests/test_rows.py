"""Waves through a finite number of cells (morphogen.homogenization.rows) and the cell
condensed on its faces (condensed): rows of layers against transfer matrices, beams against
the theories of rods and beams, the decay of a band gap, the balance of the power."""

from __future__ import annotations

import numpy as np
import pytest

from morphogen.homogenization import (
    Material,
    bloch_attenuation,
    row_scattering,
    row_transmissibility,
)
from morphogen.homogenization.attenuation import _layer_moduli
from morphogen.homogenization.bloch import voxel_tet_mesh
from morphogen.homogenization.condensed import CondensedCell, Lead, cell_mesh
from morphogen.image import VoxelImage

SOFT = Material(young=2.0, poisson=0.3, density=1.5)
STIFF = Material(young=30.0, poisson=0.25, density=4.0)
LOSSY = Material(
    young=30.0, poisson=0.25, density=4.0,
    viscoelasticity={"shear": [[0.3, 1.0]], "bulk": [[0.1, 1.0]]},
)  # fmt: skip


def layers(n=12, core=slice(3, 9)):
    """A period normal to x, the core in the middle of the soft layer."""
    phase = np.zeros((n, 1, 1), np.uint8)
    phase[core] = 1
    return VoxelImage(phase, (1.0 / n,) * 3, periodic=True)


def transfer(omega, wave, stack):
    """Rytov's matrix of ``(u, sigma)`` across ``stack`` of (thickness, material)."""
    out = np.eye(2, dtype=complex)
    for h, m in stack:
        modulus = _layer_moduli(m, omega, wave, 0.0)
        k = omega * np.sqrt(m.density / modulus)
        z = omega * np.sqrt(m.density * modulus)
        out = np.array([[np.cos(k * h), np.sin(k * h) / z],
                        [-z * np.sin(k * h), np.cos(k * h)]]) @ out  # fmt: skip
    return out


@pytest.mark.parametrize("wave", ["p", "s"])
def test_rows_of_layers_against_transfer_matrices(wave):
    """Five cells of a viscoelastic layer in a soft one: the motion of their free end over
    that of their base, the shares of the power reflected and transmitted between two
    half-spaces of the soft phase, against the product of the matrices of the layers; the
    shares, that dissipated by each cell included, sum to one."""
    omega = np.array([0.5, 1.3, 2.2, 3.1])
    stack = [(0.25, SOFT), (0.5, LOSSY), (0.25, SOFT)] * 5
    options = {"count": 5, "order": 2}
    materials = {0: SOFT, 1: LOSSY}
    shaken = row_transmissibility(layers(), materials, omega, direction=wave, **options)
    met = row_scattering(layers(), materials, omega, incident=wave, **options)
    modulus = _layer_moduli(SOFT, 1.0, wave, 0.0).real
    for i, w in enumerate(omega):
        t = transfer(w, wave, stack)
        end = t[0, 0] - t[0, 1] * t[1, 0] / t[1, 1]
        assert abs(shaken.motion[i, -1] @ shaken.direction - end) < 1e-4 * abs(end)
        z = 1j * w * np.sqrt(SOFT.density * modulus)  # sigma = -z u of a forward wave
        forward, back = t @ [1.0, -z], t @ [1.0, z]
        r, through = np.linalg.solve([[back[0], -1.0], [back[1], z]], -forward)
        assert met.reflected[i] == pytest.approx(abs(r) ** 2, abs=1e-5)
        assert met.transmitted[i] == pytest.approx(abs(through) ** 2, abs=1e-5)
        assert met.wavenumber[i] == pytest.approx(w * np.sqrt(SOFT.density / modulus), rel=1e-9)
    np.testing.assert_allclose(met.balance, 1.0, atol=1e-12)
    assert np.all(met.dissipated > 0) and np.all(shaken.dissipated > 0)
    assert met.dissipated.shape == (4, 5) and met.motion.shape == (4, 6, 3)


def test_the_decay_of_a_band_gap():
    """In the first band gap of a laminate whose cell is symmetric, the free end of a row of N
    cells moves by ``1 / cosh(kappa N L)`` of its base, with the attenuation ``kappa`` of the
    Bloch wave of the endless medium on the same mesh; nothing is dissipated and nearly all is
    reflected."""
    omega = np.array([3.4])
    materials = {0: SOFT, 1: STIFF}
    mesh = cell_mesh(layers(), 2)
    bloch = bloch_attenuation(mesh, materials, omega, count=3)
    kappa = bloch.of("P")["attenuation"][0]
    assert kappa > 0.3
    for n in (1, 4, 9):
        r = row_transmissibility(mesh, materials, omega, count=n)
        assert r.transmissibility[0, -1] == pytest.approx(1 / np.cosh(kappa * n), rel=1e-6)
        s = row_scattering(mesh, materials, omega, count=n)
        assert abs(s.dissipated.sum()) < 1e-10
        assert s.balance[0] == pytest.approx(1.0, abs=1e-10)
    assert s.reflected[0] > 0.99 and s.insertion_loss[0] > 20


def beam(length=2, sections=2):
    """A cell of a square beam of unit side along x."""
    shape = (length * sections, sections, sections)
    return VoxelImage(np.zeros(shape, np.uint8), (1.0 / sections,) * 3, periodic=True)


def test_the_waves_of_a_beam():
    """The waves of a square beam of Poisson's ratio zero, its faces free: a rod, Euler and
    Bernoulli's bending in two planes, Saint-Venant's torsion; its cells cut out of it do not
    reflect them, and the dynamic stiffness of half a beam is symmetric."""
    bar = {0: Material(young=1.0, poisson=0.0, density=1.0)}
    lead = Lead(CondensedCell(cell_mesh(beam(), 2), bar, 0, free="yz"), 0)
    omega = 0.002
    waves = lead.waves(omega)
    k = waves.forward[0][waves.propagating()].real
    bending = (12 * omega**2) ** 0.25
    torsion = omega / np.sqrt(0.5 * 0.1406 * 6)  # (G J / rho I_p)^(1/2)
    np.testing.assert_allclose(k[:2], bending, rtol=1e-3)
    np.testing.assert_allclose(k[2:], [torsion, omega], rtol=0.03)
    z = waves.impedance(1)
    assert np.abs(z - z.T).max() < 1e-4 * np.abs(z).max()
    omega = np.array([0.01, 0.2])
    for incident in ("P", (0, 0, 1), (0, 1, 0), 2):
        s = row_scattering(beam(), bar, omega, count=3, free="yz", order=2, incident=incident)
        assert np.all(s.reflected < 1e-5)
        np.testing.assert_allclose(s.transmitted, 1.0, atol=1e-5)


def test_a_cantilever_on_a_shaker():
    """A beam forty times longer than its side shaken across its axis: Euler and Bernoulli's
    ``(cos kL + cosh kL) / (1 + cos kL cosh kL)`` below and between its first resonances."""
    bar = {0: Material(young=1.0, poisson=0.0, density=1.0)}
    omega = np.array([5e-4, 1e-3, 2e-3])
    r = row_transmissibility(beam(), bar, omega, count=20, free=(1, 2), order=2,
                             direction=(0, 0, 1))  # fmt: skip
    kl = 40 * (12 * omega**2) ** 0.25
    exact = (np.cos(kl) + np.cosh(kl)) / (1 + np.cos(kl) * np.cosh(kl))
    np.testing.assert_allclose(r.motion[:, -1, 2].real, exact, rtol=2e-3)
    held = row_transmissibility(beam(), bar, omega, count=20, free=(1, 2), order=2, end="held")
    x = np.arange(21) * 2.0
    rod = np.sin(omega[:, None] * (40 - x)) / np.sin(40 * omega[:, None])
    np.testing.assert_allclose(held.motion[:, :, 0].real, rod, atol=1e-5)


def test_graded_rows_and_losses():
    """A row of cells that differ equals that of a longer cell; a loss factor dissipates like
    the complex modulus that it stands for; the end of a row met by its two leads gives the
    same transmitted share from both sides (reciprocity)."""
    n = 6
    one, two = layers(n, slice(2, 4)), layers(n, slice(1, 5))
    both = VoxelImage(np.concatenate([one.data, two.data]), (1 / n,) * 3, periodic=True)
    materials, omega = {0: SOFT, 1: STIFF}, np.array([0.7, 1.9])
    options = {"loss_factors": {1: 0.05}, "order": 2}
    apart = row_scattering([one, two], materials, omega, count=2, **options)
    whole = row_scattering(both, materials, omega, count=2, **options)
    np.testing.assert_allclose(apart.reflected, whole.reflected, rtol=1e-9)
    np.testing.assert_allclose(apart.dissipated[:, ::2] + apart.dissipated[:, 1::2],
                               whole.dissipated, rtol=1e-8)  # fmt: skip
    turned = row_scattering([two, one], materials, omega, count=2, **options)
    np.testing.assert_allclose(turned.transmitted, apart.transmitted, rtol=1e-9)
    assert not np.allclose(turned.dissipated, apart.dissipated, rtol=1e-3)
    waves = [
        bloch_attenuation(voxel_tet_mesh(one), materials, omega, count=3, loss_factors=loss)
        for loss in (None, {1: 0.05})
    ]
    assert np.all(waves[1].of("P")["attenuation"] > 1e-4)
    assert np.all(np.abs(waves[0].of("P")["attenuation"]) < 1e-6)


def test_plots_and_intervals():
    omega = np.linspace(2.0, 5.0, 25)
    materials = {0: SOFT, 1: LOSSY}
    r = row_transmissibility(layers(6, slice(2, 4)), materials, omega, count=6)
    (low, high), *_ = r.attenuated(20)
    assert 2.0 < low < high <= 5.0 and r.n_cells == 6
    assert r.decibels[np.searchsorted(omega, 0.5 * (low + high))] < -20
    assert "6 cells" in r.plot().get_ylabel()
    s = row_scattering(layers(6, slice(2, 4)), materials, omega, count=6)
    assert s.plot(scale=2.0).get_xlim() == (4.0, 10.0)


def test_rows_reject():
    image, materials = layers(4, slice(1, 3)), {0: SOFT, 1: STIFF}
    with pytest.raises(ValueError, match="end: among"):
        row_transmissibility(image, materials, 1.0, end="clamped")
    with pytest.raises(ValueError, match="count"):
        row_scattering(image, materials, 1.0, count=0)
    with pytest.raises(ValueError, match="axes across"):
        row_scattering(image, materials, 1.0, free="xy")
    with pytest.raises(ValueError, match="direction"):
        row_scattering(image, materials, 1.0, incident="Q")
    with pytest.raises(ValueError, match="waves propagate"):
        row_scattering(image, materials, 1.0, incident=7)
    with pytest.raises(ValueError, match="node for node"):
        wide = VoxelImage(np.zeros((4, 2, 1), np.uint8), (0.25,) * 3, periodic=True)
        row_scattering([image, wide], materials, 1.0)
    with pytest.raises(ValueError, match="density"):
        row_scattering(image, {0: SOFT, 1: Material(young=1.0, poisson=0.3)}, 1.0)
    with pytest.raises(ValueError, match="loss factors"):
        row_scattering(image, materials, 1.0, loss_factors={0: -0.1})
    with pytest.raises(ValueError, match="one per cell"):
        row_scattering([image, image], [materials] * 3, 1.0)


def test_rows_from_the_command_line(tmp_path, capsys):
    """``morphogen row``: the shares of the power of a wave, the end of a shaken row, a graded
    row, the errors of the options."""
    import csv
    import json

    from morphogen import io
    from morphogen.cli import main

    paths = [tmp_path / "thin.npz", tmp_path / "thick.npz"]
    for path, core in zip(paths, (slice(2, 4), slice(1, 5)), strict=True):
        io.save_image(layers(6, core), path)
    command = ["row", str(paths[0]), "--material", "0=young:2,poisson:0.3,density:1.5",
               "1=young:30,poisson:0.25,density:4", "--count", "6"]  # fmt: skip
    table, figure = tmp_path / "row.csv", tmp_path / "row.png"
    options = ["--range", "2", "5", "7", "--loss", "1=0.05"]
    assert main([*command, *options, "-o", str(table), "--figure", str(figure)]) == 0
    text = capsys.readouterr().out
    assert "6 cells along x (length 6)" in text and "least transmitted" in text
    rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(table.open())]
    assert len(rows) == 7 and figure.stat().st_size > 1000
    for row in rows:
        shares = sum(v for k, v in row.items() if k.startswith("dissipated"))
        assert row["reflected"] + row["transmitted"] + shares == pytest.approx(1.0, abs=1e-9)
    assert main([*command, "--range", "2", "5", "13", "--shaken", "--wave", "S"]) == 0
    assert "at least 20 dB less than the base from" in capsys.readouterr().out
    graded = [*command[:2], str(paths[1]), *command[2:], "--frequencies", "3", "--json"]
    assert main([*graded, "--wave", "0", "1", "0"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["cells"] == 12 and len(out["rows"]) == 1
    shaken = [*command, "--frequencies", "2.5", "--shaken", "--json"]
    load = ["--load", "t=0,1,2 n=2,2 E11=0,-0.02,-0.1 E22=0 E33=0 E12=0 E23=0 E31=0"]
    ends = []
    for options in ([], [*load, "--at", "0"], [*load, "--at", "1"], load):
        assert main([*shaken, *options]) == 0
        ends.append(json.loads(capsys.readouterr().out)["rows"][0]["ux_real"])
    assert ends[1] == pytest.approx(ends[0], rel=1e-6)
    assert abs(ends[2] / ends[0] - 1) > 1e-3 and abs(ends[3] / ends[2] - 1) > 1e-3
    for wrong, message in ((["--held", "--frequencies", "3"], "--shaken"), ([], "--range"),
                           ([*load, "--frequencies", "3"], "--load: with --shaken"),
                           (["--at", "1", "--shaken", "--frequencies", "3"], "--at"),
                           (["--range", "3", "1", "5"], "--range: LOW"),
                           (["--loss", "a=1", "--frequencies", "3"], "PHASE=FACTOR")):  # fmt: skip
        assert main([*command, *wrong]) != 0
        assert message in capsys.readouterr().err


def test_the_condensation_without_pivoting():
    """The Schur complement read from the factors is that of dense algebra; where the pivots in
    the given order would lose the digits, it is refused and the cell condensed by pivoting."""
    import scipy.sparse as sp

    from morphogen.homogenization.condensed import _eliminated

    rng = np.random.default_rng(3)
    a = sp.random(60, 60, 0.05, random_state=4, format="csr")
    a = (a + a.T + sp.diags(rng.uniform(-3.0, 3.0, 60))).tocsr()
    inner, faces = np.arange(45), np.arange(45, 60)
    d = a.toarray()
    exact = d[45:, 45:] - d[45:, :45] @ np.linalg.solve(d[:45, :45], d[:45, 45:])
    np.testing.assert_allclose(_eliminated(a, inner, faces), exact, atol=1e-9)
    bad = sp.csr_matrix(np.array([[1e-18, 1.0, 1.0], [1.0, 1.0, 0.5], [1.0, 0.5, 2.0]]))
    assert _eliminated(bad, np.arange(2), np.array([2])) is None
