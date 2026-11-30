"""The waves of periodic plates: the guided waves of laminates against the relations of
Rayleigh and Lamb, turned plies and their folding into the zone of a cell; the Bloch waves
of the cells of plates against the folded waves of a homogeneous plate and of a bilayer,
the consistent mass of curved elements; the waves of the homogenized plate (Kirchhoff and
Love, Reissner and Mindlin) against the exact waves of plates and the Bloch waves of a
perforated plate at long wavelengths; the command ``bands --plate``; the band gaps of a
plate of pillars (Bilal and Hussein 2013)."""

import dataclasses
import json

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import brentq

from helpers import box_mesh
from morphogen.homogenization.bloch import (
    MASS,
    laminate_waves,
    mass_matrix,
    plate_band_structure,
)
from morphogen.homogenization.materials import Material
from morphogen.homogenization.plates import plate_stiffness, plate_waves

STEEL = Material(young=1.0, poisson=0.25, density=1.0)


def _speeds(young: float, poisson: float, density: float) -> tuple[float, float]:
    mu = young / (2 * (1 + poisson))
    lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    return np.sqrt((lam + 2 * mu) / density), np.sqrt(mu / density)


def _cos(s: float, a: float) -> float:  # cos(sqrt(s) a), s of any sign
    return np.cos(np.sqrt(s) * a) if s >= 0 else np.cosh(np.sqrt(-s) * a)


def _sinc(s: float, a: float) -> float:  # sin(sqrt(s) a) / sqrt(s)
    if s == 0.0:
        return a
    return np.sin(np.sqrt(s) * a) / np.sqrt(s) if s > 0 else np.sinh(np.sqrt(-s) * a) / np.sqrt(-s)


def _xsin(s: float, a: float) -> float:  # sqrt(s) sin(sqrt(s) a)
    return (
        np.sqrt(s) * np.sin(np.sqrt(s) * a) if s >= 0 else -np.sqrt(-s) * np.sinh(np.sqrt(-s) * a)
    )


def _rayleigh_lamb(omega, k, h, cl, ct, symmetric) -> float:
    """The relations of Rayleigh and Lamb of a plate h thick, written without poles: the
    symmetric waves ``tan(q h/2) / tan(p h/2) = -4 k² p q / (q² - k²)²`` and the
    antisymmetric ones ``= -(q² - k²)² / (4 k² p q)``."""
    p2, q2, a = omega**2 / cl**2 - k**2, omega**2 / ct**2 - k**2, 0.5 * h
    if symmetric:
        return (q2 - k**2) ** 2 * _sinc(q2, a) * _cos(p2, a) + 4 * k**2 * _xsin(p2, a) * _cos(q2, a)
    return 4 * k**2 * _xsin(q2, a) * _cos(p2, a) + (q2 - k**2) ** 2 * _sinc(p2, a) * _cos(q2, a)


def _lamb(k: float, h: float, cl: float, ct: float, top: float) -> np.ndarray:
    """The frequencies below ``top`` of the waves of a homogeneous plate at the wavenumber
    ``k``: the roots of the relations of Rayleigh and Lamb and the shear horizontal waves
    ``ct sqrt(k² + (n pi / h)²)``."""
    grid = np.linspace(1e-9 * top, top, 20001)
    roots = [
        ct * np.sqrt(k**2 + (n * np.pi / h) ** 2) for n in range(int(top * h / np.pi / ct) + 2)
    ]
    for symmetric in (True, False):
        f = np.array([_rayleigh_lamb(o, k, h, cl, ct, symmetric) for o in grid])
        for i in np.flatnonzero(np.sign(f[:-1]) * np.sign(f[1:]) < 0):
            roots.append(brentq(_rayleigh_lamb, grid[i], grid[i + 1], xtol=1e-15 * top,
                                args=(k, h, cl, ct, symmetric)))  # fmt: skip
    roots = np.sort(roots)
    return roots[(roots > 1e-6 * top) & (roots < top)]


def test_laminate_waves_of_a_homogeneous_plate():
    """The ten lowest guided waves of a homogeneous plate along any direction: the roots of
    the relations of Rayleigh and Lamb and the shear horizontal waves to 1e-6 (the flexural
    wave of long waves, its ω² a small eigenvalue of the stiffness, to round-off times its
    conditioning, which the libraries of linear algebra of the platforms round apart), from
    long waves (the flexural wave A0 at kh = 0.1) to short ones (kh = 3.5)."""
    h = 0.5
    cl, ct = _speeds(1.0, 0.25, 1.0)
    for kh in (0.1, 0.5, 1.5, 3.5):
        k = kh / h
        omega = laminate_waves([(h, STEEL)], [[k * 0.6, k * 0.8]], modes=10)[0]
        exact = _lamb(k, h, cl, ct, 1.05 * omega[-1])[:10]
        assert omega == pytest.approx(exact, rel=1e-6)
    # the three waves of k = 0: the translations, then the cutoffs of thickness shear
    low = laminate_waves([(h, STEEL)], [[0.0, 0.0, 0.0]], modes=5)[0]
    assert low[:3] == pytest.approx(0.0, abs=1e-5)  # (ω² to round-off)
    assert low[3:] == pytest.approx([np.pi * ct / h] * 2, rel=1e-9)


def _ply() -> Material:
    """A unidirectional ply of carbon and epoxy, its fibres along its first axis (GPa,
    g/cm³)."""
    e1, e2, g12, nu12, nu23 = 181.0, 10.3, 7.17, 0.28, 0.4
    s = np.zeros((6, 6))
    s[0, 0], s[1, 1], s[2, 2] = 1 / e1, 1 / e2, 1 / e2
    s[0, 1] = s[1, 0] = s[0, 2] = s[2, 0] = -nu12 / e1
    s[1, 2] = s[2, 1] = -nu23 / e2
    s[3, 3], s[4, 4], s[5, 5] = 2 * (1 + nu23) / e2, 1 / g12, 1 / g12
    return dataclasses.replace(Material.anisotropic(np.linalg.inv(s)), density=1.6)


def test_laminate_waves_of_turned_plies():
    """A ply turned about z carries the waves of the unturned ply along the turned
    direction; a laminate and its mirror image across its middle have the same waves (the
    symmetry z -> -z), not those of their plies in another order; an isotropic layer turned
    is the same. The cross-ply [0/90] is the same along x and y once its plies swap."""
    ply = _ply()
    k = np.array([3.0, 0.0])
    turn = np.radians(30.0)
    along = np.array([[k[0] * np.cos(turn), k[0] * np.sin(turn)]])
    assert laminate_waves([(0.4, ply, 30.0)], along, modes=8) == pytest.approx(
        laminate_waves([(0.4, ply)], [k], modes=8), rel=1e-9)  # fmt: skip
    assert laminate_waves([(0.4, ply, (30.0, 0.0, 0.0))], along, modes=8) == pytest.approx(
        laminate_waves([(0.4, ply, 30.0)], along, modes=8), rel=1e-12)  # fmt: skip
    stack = [(0.2, ply, 0.0), (0.3, STEEL), (0.1, ply, 60.0)]
    mirrored = laminate_waves(stack[::-1], [k], modes=10)
    assert laminate_waves(stack, [k], modes=10) == pytest.approx(mirrored, rel=1e-9)
    other = [stack[1], stack[0], stack[2]]
    assert np.abs(laminate_waves(other, [k], modes=10) / mirrored - 1).max() > 1e-3
    cross = laminate_waves([(0.2, ply, 0.0), (0.2, ply, 90.0)], [[0.0, 3.0]], modes=10)
    swapped = laminate_waves([(0.2, ply, 90.0), (0.2, ply, 0.0)], [[3.0, 0.0]], modes=10)
    assert cross == pytest.approx(swapped, rel=1e-9)
    assert laminate_waves([(0.4, STEEL, 25.0)], [k], modes=6) == pytest.approx(
        laminate_waves([(0.4, STEEL)], [k], modes=6), rel=1e-12)  # fmt: skip


def test_laminate_waves_folded_into_a_cell():
    """Folded into the zone of a cell, the waves at a wave vector are the lowest of those
    at its translates by the reciprocal vectors: against a search over 9 x 9 translates;
    at Γ the flexural waves of the nearest translates (±2 pi / Ly) come first, twice."""
    periods = (1.0, 1.5)
    plate = [(0.3, STEEL)]
    g = 2 * np.pi / np.array(periods)
    k = np.array([0.7, 0.4])
    every = np.concatenate([laminate_waves(plate, [k + g * (a, b)], modes=12)[0]
                            for a in range(-4, 5) for b in range(-4, 5)])  # fmt: skip
    folded = laminate_waves(plate, [k], modes=12, periods=periods)[0]
    assert folded == pytest.approx(np.sort(every)[:12], rel=1e-12)
    gamma = laminate_waves(plate, [[0.0, 0.0]], modes=6, periods=periods)[0]
    assert gamma[:3] == pytest.approx(0.0, abs=1e-5)
    assert gamma[3] == pytest.approx(gamma[4], rel=1e-9)  # A0 at +-2 pi / Ly, the nearest
    assert gamma[3] == pytest.approx(laminate_waves(plate, [[0.0, g[1]]], modes=1)[0, 0])


def test_laminate_waves_rejects():
    with pytest.raises(ValueError, match="density"):
        laminate_waves([(0.5, Material(young=1.0, poisson=0.3))], [[1.0, 0.0]])
    with pytest.raises(ValueError, match="thicknesses"):
        laminate_waves([(0.0, STEEL)], [[1.0, 0.0]])
    with pytest.raises(ValueError, match="plane"):
        laminate_waves([(0.5, STEEL)], [[1.0, 0.0, 0.5]])
    with pytest.raises(ValueError, match="modes"):
        laminate_waves([(0.5, STEEL)], [[1.0, 0.0]], modes=0)
    with pytest.raises(ValueError, match="periods"):
        laminate_waves([(0.5, STEEL)], [[1.0, 0.0]], periods=(1.0, 0.0))


def _assembled(mesh, matrices) -> sp.csr_matrix:
    """The sum of element matrices (elements x 10 x 10) over the nodes of a mesh."""
    e = mesh.elements
    rows, cols = np.repeat(e, 10, axis=1).ravel(), np.tile(e, (1, 10)).ravel()
    return sp.csr_matrix((matrices.ravel(), (rows, cols)), shape=(mesh.n_nodes, mesh.n_nodes))


def test_the_mass_of_curved_elements():
    """The consistent mass of curved 10-node elements, by a rule exact for them (degree 7,
    the shapes times the Jacobian): that of a rule exact to degree 11 to round-off, the
    mass of a curved cell its density times its exact volume and its second moment about
    its middle that of its curved geometry; the mass of straight elements unchanged, the
    masses positive definite."""
    from scipy.special import roots_jacobi, roots_legendre

    from morphogen.homogenization.bloch import _p2_shapes
    from morphogen.homogenization.plates import plate_cell
    from morphogen.mesh.tetra import corner_gradients, edge_deviations, jacobian_ratios
    from test_plates import _sieve

    cell = plate_cell(_sieve(0.25), [0.0, 0.1, 0.2])
    assert cell.curved
    rho = np.where(cell.phase == 1, 2.0, 1.0)
    m = mass_matrix(cell, rho)
    # Stroud's conical product of six points, exact to degree 11
    (x1, w1), (x2, w2), (x3, w3) = roots_jacobi(6, 2, 0), roots_jacobi(6, 1, 0), roots_legendre(6)
    u, v, w = np.meshgrid(0.5 * (1 + x1), 0.5 * (1 + x2), 0.5 * (1 + x3), indexing="ij")
    weights = (w1[:, None, None] * w2[None, :, None] * w3[None, None, :]).ravel() * 6 / 64
    x, y = u.ravel(), (v * (1 - u)).ravel()
    z = (w * (1 - u) * (1 - v)).ravel()
    bary = np.column_stack([1 - x - y - z, x, y, z])
    shapes = _p2_shapes(bary)
    ratios = jacobian_ratios(corner_gradients(cell.nodes, cell.elements),
                             edge_deviations(cell.nodes, cell.elements), bary)  # fmt: skip
    volume = np.abs(cell.volumes()) / (ratios @ weights)  # (those of the straight elements)
    exact = np.einsum("e,eg,g,ga,gb->eab", rho * volume, ratios, weights, shapes, shapes)
    assert np.abs(m - _assembled(cell, exact)).max() < 1e-14 * np.abs(m).max()
    assert m.sum() == pytest.approx(float(np.sum(rho * np.abs(cell.volumes()))), rel=1e-12)
    x = cell.nodes[:, 0] - 0.5  # the second moment of the hole (radius 0.15) and its rest
    disc = np.pi * 0.15**4 / 4
    assert x @ (m @ x) == pytest.approx(0.2 * (2.0 * disc + (1 / 12 - disc)), rel=1e-6)
    straight = cell.straight()
    reference = (rho * np.abs(straight.volumes()))[:, None, None] * MASS[2][None]
    assert np.abs(mass_matrix(straight, rho) - _assembled(straight, reference)).max() < 1e-16
    assert np.linalg.eigvalsh(exact).min() > 0.0  # (each element's, then their sum)


def test_the_bloch_waves_of_a_homogeneous_plate():
    """The Bloch waves of the cell of a homogeneous plate (10-node elements, 4 x 4 x 2)
    along Γ-X-M-Γ: the guided waves of the plate folded into the zone of the cell, the
    eight lowest bands within 3 % at the corners, the flexural, shear and longitudinal
    waves of a quarter of Γ-X within 0.2 %; three zero frequencies at Γ."""
    h = 0.5
    mesh = box_mesh((4, 4, 2), upper=(1.0, 1.0, h), order=2)
    bands = plate_band_structure(mesh, {0: STEEL}, bands=8, points=4)
    assert [name for _, name in bands.labels] == ["Γ", "X", "M", "Γ"]
    folded = laminate_waves([(h, STEEL)], bands.wavevectors, modes=8, periods=(1.0, 1.0))
    assert bands.frequencies[0, :3] == pytest.approx(0.0, abs=1e-4)
    for row in (0, 4, 8):
        assert bands.frequencies[row, 3:] == pytest.approx(folded[row, 3:], rel=0.03)
    assert bands.frequencies[1, :3] == pytest.approx(folded[1, :3], rel=2e-3)
    waves = folded > 1e-3  # (the elements: upper bounds)
    assert np.all(bands.frequencies[waves] >= folded[waves] * (1 - 1e-9))


def test_the_bloch_waves_of_a_bilayer():
    """A plate of two layers of different stiffnesses, densities and Poisson's ratios
    (10-node elements whose faces follow the layers): its Bloch waves the folded waves of
    the laminate, within 1 % for the four lowest bands at X and at the middle of Γ-M, 2.5 %
    for the next two."""
    soft = Material(young=1.0, poisson=0.25, density=1.0)
    stiff = Material(young=3.0, poisson=0.35, density=2.0)
    mesh = box_mesh((4, 4, 4), upper=(1.0, 1.0, 0.4), order=2,
                    phase=lambda c: (c[:, 2] > 0.1).astype(int))  # fmt: skip
    ks = np.array([[np.pi, 0.0, 0.0], [0.5 * np.pi, 0.5 * np.pi, 0.0]])
    bands = plate_band_structure(mesh, {0: soft, 1: stiff}, ks, bands=6)
    folded = laminate_waves([(0.1, soft), (0.3, stiff)], ks, modes=6, periods=(1.0, 1.0))
    assert bands.frequencies[:, :4] == pytest.approx(folded[:, :4], rel=0.01)
    assert bands.frequencies[:, 4:] == pytest.approx(folded[:, 4:], rel=0.025)


def test_the_waves_of_the_homogenized_plate():
    """The waves of the homogenized homogeneous plate against its exact waves: with the
    shear stiffness of the bending gradient (5/6 G h) and the rotary inertia, the flexural
    wave within 0.5 % at kh = 1 and 1.1 % at kh = 2, the cutoffs of thickness shear those
    of Mindlin's plate (sqrt(10 G / rho h²), 0.66 % above the exact pi c_T / h); the plate
    of Kirchhoff and Love 10 % off at kh = 1; the shear wave of the plane exact, the
    longitudinal one within 1e-4 at kh = 0.1 (the plate's does not disperse)."""
    h = 0.5
    result = plate_stiffness(box_mesh((2, 2, 8), upper=(0.2, 0.2, h), order=2), {0: STEEL},
                             shear=True)  # fmt: skip
    _, ct = _speeds(1.0, 0.25, 1.0)
    for kh, a0 in ((0.1, 1e-4), (1.0, 5e-3), (2.0, 1.1e-2)):
        k = [[kh / h, 0.0]]
        exact = laminate_waves([(h, STEEL)], k, modes=3)[0]
        mindlin = plate_waves(result, k)[0]
        assert len(mindlin) == 5
        assert mindlin[0] == pytest.approx(exact[0], rel=a0)
        assert mindlin[1] == pytest.approx(ct * kh / h, rel=1e-9)  # SH0
    kirchhoff = plate_waves(result, [[2.0, 0.0]], shear=False)[0]
    exact = laminate_waves([(h, STEEL)], [[2.0, 0.0]], modes=3)[0]
    assert len(kirchhoff) == 3 and kirchhoff[0] / exact[0] - 1 == pytest.approx(0.105, abs=0.01)
    s0 = plate_waves(result, [[0.2, 0.0]])[0][2]
    assert s0 == pytest.approx(laminate_waves([(h, STEEL)], [[0.2, 0.0]], modes=3)[0, 2],
                               rel=1e-4)  # fmt: skip
    cutoffs = plate_waves(result, [[0.0, 0.0]])[0][3:]
    g = 1.0 / 2.5
    assert cutoffs == pytest.approx([np.sqrt(10 * g / h**2)] * 2, rel=1e-4)
    assert cutoffs[0] / (np.pi * ct / h) - 1 == pytest.approx(0.0066, abs=5e-4)
    # folded: the waves at the corners of the zone of a cell of 1 x 1
    folded = plate_waves(result, [[np.pi, 0.0, 0.0]], periods=(1.0, 1.0), bands=4)[0]
    assert folded[:2] == pytest.approx([plate_waves(result, [[np.pi, 0.0]])[0][0]] * 2)


def test_the_waves_of_an_unsymmetric_plate():
    """A bilayer about its middle: the coupling B of stretching and bending and the first
    moment of its mass couple its flexural and longitudinal waves; those of the homogenized
    plate follow the exact waves of the laminate within 2e-4 at kh = 0.1."""
    soft = Material(young=1.0, poisson=0.25, density=1.0)
    stiff = Material(young=5.0, poisson=0.3, density=3.0)
    mesh = box_mesh((2, 2, 8), upper=(0.2, 0.2, 0.4), order=2,
                    phase=lambda c: (c[:, 2] > 0.1).astype(int))  # fmt: skip
    result = plate_stiffness(mesh, {0: soft, 1: stiff}, shear=True)
    assert np.abs(result["B"]).max() > 0.01 * np.abs(result["A"]).max() * 0.4
    k = [[0.25 * np.cos(0.3), 0.25 * np.sin(0.3)]]
    exact = laminate_waves([(0.1, soft), (0.3, stiff)], k, modes=3)[0]
    assert plate_waves(result, k)[0][:3] == pytest.approx(exact, rel=2e-4)
    uncoupled = dict(result, tensor=np.block([[result["A"], 0 * result["B"]],
                                              [0 * result["B"], result["D"]]]))  # fmt: skip
    assert abs(plate_waves(uncoupled, k)[0][0] / exact[0] - 1) > 1e-2


def test_a_perforated_plate_at_long_wavelengths():
    """A plate with square holes (a quarter of its area): its Bloch waves at long
    wavelengths are those of its homogenized plate (its stiffness, its shear by the
    bending gradient, its mass and rotary inertia) along x and along the diagonal, within
    1e-4 at kL = 0.02 pi, the difference growing as (kL)²."""
    hole = lambda c: ((np.abs(c[:, 0] - 0.5) < 0.25) & (np.abs(c[:, 1] - 0.5) < 0.25)).astype(int)  # noqa: E731
    mesh = box_mesh((8, 8, 2), upper=(1.0, 1.0, 0.3), phase=hole, order=2)
    materials = {0: STEEL, 1: Material(void=True)}
    result = plate_stiffness(mesh, materials, shear=True)
    for direction in ((1.0, 0.0), (np.sqrt(0.5), np.sqrt(0.5))):
        ks = np.array([[q * np.pi * direction[0], q * np.pi * direction[1], 0.0]
                       for q in (0.02, 0.05)])  # fmt: skip
        bloch = plate_band_structure(mesh, materials, ks, bands=3).frequencies
        plate = plate_waves(result, ks)[:, :3]
        error = np.abs(bloch / plate - 1)
        assert error[0].max() < 1e-4
        assert error[1, 1:] / error[0, 1:] == pytest.approx([6.25, 6.25], rel=0.25)


def test_plate_band_structure_rejects():
    mesh = box_mesh((2, 2, 1), upper=(1.0, 1.0, 0.2), order=2)
    with pytest.raises(ValueError, match="along its plane"):
        plate_band_structure(mesh, {0: STEEL}, ("G", "Z"), bands=2, points=1)
    with pytest.raises(ValueError, match="density"):
        plate_band_structure(mesh, {0: Material(young=1.0, poisson=0.3)}, bands=2, points=1)
    with pytest.raises(ValueError, match="order"):
        plate_band_structure(mesh, {0: STEEL}, order=3)
    with pytest.raises(TypeError, match="cell of a plate"):
        plate_band_structure(np.zeros((2, 2, 2)), {0: STEEL})
    with pytest.raises(ValueError, match="mass of the plate"):
        plate_waves(plate_stiffness(mesh, {0: Material(young=1.0, poisson=0.3)}), [[1.0, 0.0]])


def test_bands_of_a_plate_from_the_command_line(tmp_path, capsys):
    """``morphogen bands --plate``: the cell of a plate (a mesh), its guided waves along
    its plane, prestressed by membrane forces (``--forces``: its flexural wave softened) or
    held and heated (``--temperature``, ``--held``); the corners out of its plane, other
    waves and a prestress without ``--plate`` refused."""
    from morphogen import cli, io

    mesh = box_mesh((3, 3, 2), upper=(1.0, 1.0, 0.4), order=1)
    path = tmp_path / "plate.vtu"
    io.write_vtu_tet(path, mesh)
    steel = ["--material", "0=young:1,poisson:0.25,density:1"]
    args = ["bands", str(path), *steel, "--plate", "--bands", "4", "--points", "2"]
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "4 bands of the elastic waves of the plate at 7 wave vectors along Γ - X - M - Γ" in text
    assert cli.main([*args, "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["waves"] == "plate" and np.shape(out["frequencies"]) == (7, 4)
    assert out["frequencies"][0][:3] == pytest.approx([0.0, 0.0, 0.0], abs=1e-4)
    assert cli.main([*args, "--path", "G", "R"]) != 0
    assert "along its plane" in capsys.readouterr().err
    assert cli.main([*args, "--waves", "acoustic"]) != 0
    assert "--waves elastic" in capsys.readouterr().err
    assert cli.main([*args, "--json", "--forces", "-1e-3", "0", "0"]) == 0
    pressed = json.loads(capsys.readouterr().out)["frequencies"]
    assert pressed[1][0] < out["frequencies"][1][0]  # (the flexural wave along Γ-X)
    hot = ["--material", "0=young:1,poisson:0.25,density:1,expansion:1e-3"]
    heated = ["bands", str(path), *hot, "--plate", "--bands", "4", "--points", "2", "--json"]
    assert cli.main([*heated, "--temperature", "0.5", "--held", "plane"]) == 0
    assert json.loads(capsys.readouterr().out)["frequencies"][1][0] < out["frequencies"][1][0]
    assert cli.main(["bands", str(path), *steel, "--forces", "-1", "0", "0"]) != 0
    assert "--plate" in capsys.readouterr().err


def _pillars(size: float, plate: int, pillar: int, trampoline: bool = False):
    """The cell of a plate of silicon of a fifth of its period thick, with a pillar 5/8 of
    the period wide and 3/5 high in its middle (Bilal and Hussein 2013), and for a
    trampoline plate holes of the width of the pillars at its corners."""
    import morphogen as mg
    from morphogen.homogenization.plates import plate_cell
    from morphogen.mesh.triangles import disc_mesh
    from morphogen.models.union import PrimitiveUnion
    from morphogen.primitives import Segments

    box = mg.Domain(size=(1.0, 1.0, 1.0), periodic=True)
    ends = np.array([[0.5, 0.5], [0.0, 0.0]]) if trampoline else np.array([[0.5, 0.5]])
    rods = PrimitiveUnion(box, segments=Segments(np.column_stack([ends, np.full(len(ends), -0.2)]),
                                                 np.column_stack([ends, np.full(len(ends), 1.2)]),
                                                 np.full(len(ends), 5 / 16)))  # fmt: skip
    plane = disc_mesh(rods, size=size, order=2)
    centres = plane.nodes[plane.elements[:, :3]].mean(axis=1)
    middle = np.hypot(*(centres - 0.5).T) < 0.4
    tops = np.where(middle, plane.phase, 0)  # the pillar: the disc of the middle
    base = np.where(middle, 1, 1 - plane.phase) if trampoline else np.ones(len(middle), int)
    heights = np.concatenate([np.linspace(0.0, 0.2, plate + 1),
                              np.linspace(0.2, 0.8, pillar + 1)[1:]])  # fmt: skip
    return plate_cell(plane, heights, [base] * plate + [tops] * pillar)


def test_the_bands_of_a_trampoline_plate_against_scikit_fem():
    """An independent Bloch solver of the cell of a plate, by scikit-fem: its quadratic
    tetrahedra, its own assembly of the stiffness and of the mass, its own Bloch-periodic
    map (each degree of freedom of an upper face tied to that of its component across the
    period, times the phase of the period) and its own eigenvalues: the bands of the
    trampoline plate of Bilal and Hussein, on the same mesh, those of plate_band_structure
    to 1e-10 (6e-13 here, beyond the translations at Γ)."""
    skfem = pytest.importorskip("skfem")
    import scipy.sparse as sp
    from scipy.sparse.linalg import LinearOperator, eigs, splu
    from skfem.helpers import ddot, dot, eye, sym_grad, trace

    lam, mu, rho = 85.502, 72.835, 2330.0e-9
    silicon = Material(young=mu * (3 * lam + 2 * mu) / (lam + mu), poisson=lam / (2 * (lam + mu)),
                       density=rho)  # fmt: skip
    cell = _pillars(0.5, 1, 1, trampoline=True).linear()  # (straight edges, in both)
    ks = np.array([[0.5 * np.pi, 0.0, 0.0], [np.pi, np.pi, 0.0], [0.0, 0.0, 0.0]])
    ours = plate_band_structure(cell, {0: Material(void=True), 1: silicon}, ks, bands=6,
                                order=2).frequencies  # fmt: skip
    solid = cell.phase == 1
    used = np.unique(cell.elements[solid])
    index = np.full(cell.n_nodes, -1)
    index[used] = np.arange(used.size)
    mesh = skfem.MeshTet(cell.nodes[used].T.copy(), index[cell.elements[solid]].T.copy())
    basis = skfem.Basis(mesh, skfem.ElementVector(skfem.ElementTetP2()), intorder=4)

    @skfem.BilinearForm
    def stiffness(u, v, w):
        e = sym_grad(u)
        return ddot(eye(lam * trace(e), 3) + 2 * mu * e, sym_grad(v))

    @skfem.BilinearForm
    def mass(u, v, w):
        return rho * dot(u, v)

    k, m = stiffness.assemble(basis).tocsr(), mass.assemble(basis).tocsr()
    component = np.zeros(basis.N, dtype=int)
    for c in range(3):
        component[basis.nodal_dofs[c]] = c
        component[basis.edge_dofs[c]] = c
    upper = np.asarray(cell.upper, dtype=float)
    shift = np.zeros((basis.N, 3))
    for axis in (0, 1):
        shift[np.abs(basis.doflocs[axis] - upper[axis]) < 1e-9, axis] = upper[axis]
    keys = [(component[d], *np.round(basis.doflocs[:, d] - shift[d], 9)) for d in range(basis.N)]
    masters = np.flatnonzero(~shift.any(axis=1))
    column = {keys[d]: i for i, d in enumerate(masters)}
    columns = np.array([column[key] for key in keys])
    sigma = -1e-6 * float(np.median(k.diagonal()) / np.median(m.diagonal()))
    for row, wave in zip(ours, ks, strict=True):
        t = sp.csr_matrix((np.exp(1j * (shift @ wave)), (np.arange(basis.N), columns)),
                          shape=(basis.N, masters.size))  # fmt: skip
        kc, mc = t.getH() @ k @ t, t.getH() @ m @ t
        lu = splu((kc - sigma * mc).tocsc())
        operator = LinearOperator(kc.shape, matvec=lu.solve, dtype=complex)
        values = eigs(kc, 10, mc, sigma=sigma, OPinv=operator, ncv=40,
                      return_eigenvectors=False)  # fmt: skip
        theirs = np.sqrt(np.clip(np.sort(values.real)[:6], 0.0, None))
        moving = row > 1e-6 * row.max()  # (beyond the translations at Γ)
        np.testing.assert_allclose(theirs[moving], row[moving], rtol=1e-10)


def test_the_band_gap_of_a_plate_of_pillars():
    """Bilal and Hussein's plate of pillars (Appl. Phys. Lett. 103, 111901, 2013): silicon
    (lambda 85.502 GPa, mu 72.835 GPa), the plate a/5 thick, pillars 5a/8 wide and 3a/5
    high: along Γ-X a gap between the third and fourth bands, 0.19 of its middle in the
    paper, 0.20 here on a coarse mesh as on finer ones, its edges within 5 % of theirs."""
    lam, mu = 85.502, 72.835
    silicon = Material(young=mu * (3 * lam + 2 * mu) / (lam + mu), poisson=lam / (2 * (lam + mu)),
                       density=2330.0e-9)  # (GPa and g/mm³... consistent units)  # fmt: skip
    bands = plate_band_structure(_pillars(0.25, 1, 3), {0: Material(void=True), 1: silicon},
                                 ("G", "X"), bands=6, points=6)  # fmt: skip
    speed = np.sqrt(silicon.young / silicon.density)
    gaps = {n: (low, high) for n, low, high in bands.gaps()}
    low, high = gaps[3]
    assert (high - low) / (0.5 * (high + low)) == pytest.approx(0.19, abs=0.02)
    # (omega a / c, c = sqrt(E / rho): within 5 % of those of 16,031 nodes)
    assert [low / speed, high / speed] == pytest.approx([0.604, 0.740], rel=0.05)


def test_the_waves_of_prestressed_plates():
    """A homogeneous plate prestressed by a membrane force N11, half that of its buckling:
    every guided wave of its laminate along x has its ω² raised by σ k² / ρ (its geometric
    stiffness that of its mass times σ k² / ρ; to 1e-6, the round-off of the small ω² of the
    flexural wave), the Bloch waves of its cell those folded into its zone within 2e-3 (1 %
    for the flexural wave folded from k - 2π/L, its wavelength the cell's); its homogenized
    plate Kirchhoff's (D k⁴ + N k²) / (m + I k²) to
    round-off; the flexural waves of all three zero at the load factors of their buckling
    (plate_buckling, laminate_buckling, homogenized_buckling: their ω² below 1e-6 of the
    unloaded one, its round-off); held in its plane and
    heated, as under the equibiaxial compression; a tension stiffens them."""
    from morphogen.homogenization.plate_buckling import (
        homogenized_buckling,
        laminate_buckling,
        plate_buckling,
    )

    e, nu, h, alpha = 1.0, 0.3, 0.2, 1e-3
    hot = Material(young=e, poisson=nu, density=1.0, expansion=alpha)
    mesh = box_mesh((6, 2, 2), upper=(1.0, 0.5, h), order=2)
    k = 0.25 * np.pi
    ks = np.array([[k, 0.0, 0.0]])
    buckles = plate_buckling(mesh, {0: hot}, [-1.0, 0, 0], ks, modes=1).factors[0, 0]
    force = -0.5 * buckles
    unloaded = laminate_waves([(h, hot)], ks, modes=6)[0]
    loaded = laminate_waves([(h, hot)], ks, modes=6, resultants=[force, 0, 0])[0]
    assert loaded**2 == pytest.approx(unloaded**2 + force / h * k**2, rel=1e-6)
    cell = plate_band_structure(mesh, {0: hot}, ks, bands=4, resultants=[force, 0, 0])
    folded = laminate_waves([(h, hot)], ks, modes=4, periods=(1.0, 0.5), resultants=[force, 0, 0])
    assert cell.frequencies[0, :3] == pytest.approx(folded[0, :3], rel=2e-3)  # (unfolded)
    assert cell.frequencies[0, 3] == pytest.approx(folded[0, 3], rel=0.01)
    at = laminate_buckling([(h, hot)], [-1.0, 0, 0], ks, modes=1)[0, 0]
    assert (
        laminate_waves([(h, hot)], ks, modes=1, resultants=[-at, 0, 0])[0, 0] < 1e-3 * unloaded[0]
    )
    flat = plate_band_structure(mesh, {0: hot}, ks, bands=1, resultants=[-buckles, 0, 0])
    assert flat.frequencies[0, 0] < 1e-3 * unloaded[0]
    stiffness = plate_stiffness(mesh, {0: hot}, shear=True)
    d, m, i = e * h**3 / (12 * (1 - nu**2)), h, h**3 / 12
    for n in (force, 0.0, -force):
        kirchhoff = plate_waves(stiffness, ks, shear=False, resultants=[n, 0, 0])[0, 0]
        assert kirchhoff == pytest.approx(np.sqrt((d * k**4 + n * k**2) / (m + i * k**2)),
                                          rel=1e-10)  # fmt: skip
    global_ = homogenized_buckling(stiffness, [-1.0, 0, 0], ks)[0]
    assert plate_waves(stiffness, ks, resultants=[-global_, 0, 0])[0, 0] < 1e-3 * unloaded[0]
    n0 = -e * alpha * h / (1 - nu)
    heated = laminate_waves([(h, hot)], ks, modes=6, temperature=1.0, held="plane")[0]
    pressed = laminate_waves([(h, hot)], ks, modes=6, resultants=[n0, n0, 0])[0]
    assert heated == pytest.approx(pressed, rel=1e-6)
    stretched = laminate_waves([(h, hot)], ks, modes=1, resultants=[-force, 0, 0])[0, 0]
    assert stretched > unloaded[0] > loaded[0]
    with pytest.raises(ValueError, match="held"):
        laminate_waves([(h, hot)], ks, held="plane")


def test_the_threads_of_the_wave_vectors_within_the_memory(tmp_path, monkeypatch):
    """The threads of the wave vectors: within the memory left under the limit of the
    cgroup of the process (containers, the jobs of clusters), below the free memory of its
    machine, half of it for factorizations that take twice their bytes each; no limit
    ("max", or a value beyond any memory) leaves the free memory of the machine."""
    from morphogen import settings
    from morphogen.homogenization import bloch

    limit, usage = tmp_path / "memory.max", tmp_path / "memory.current"
    limit.write_text("8000000000\n")
    usage.write_text("2000000000\n")
    monkeypatch.setattr(bloch, "_CGROUP_MEMORY", ((str(limit), str(usage)),))
    assert bloch._cgroup_room() == 6e9 and bloch._free_memory() <= 6e9
    limit.write_text("max\n")
    assert bloch._cgroup_room() is None
    limit.write_text("9223372036854771712\n")  # (cgroup v1: no limit)
    assert bloch._cgroup_room() is None
    monkeypatch.setattr(bloch, "_free_memory", lambda: 6e9)
    before = settings.workers()
    try:
        settings.set_num_threads(8)
        assert bloch._threads(10, 1e9) == 1  # (3 GB for factorizations of 2 GB)
        assert bloch._threads(10, 0.25e9) == 6
        assert bloch._threads(3, 0.25e9) == 3
    finally:
        settings.set_num_threads(None if before < 0 else before)


def test_the_wave_vectors_on_threads():
    """The wave vectors of the Bloch bands and of the buckling of a plate on threads (as
    many as those of the computation, here 4) and on one: the same values, to the bit."""
    from morphogen import settings
    from morphogen.homogenization.plate_buckling import plate_buckling

    mesh = box_mesh((3, 3, 2), upper=(1.0, 1.0, 0.3), order=2)
    path = ("G", "X", "M")
    before = settings.workers()
    try:
        values = []
        for threads in (1, 4):
            settings.set_num_threads(threads)
            values.append((plate_band_structure(mesh, {0: STEEL}, path, bands=4,
                                                points=2).frequencies,
                           plate_buckling(mesh, {0: STEEL}, [-1.0, 0, 0], path, modes=2,
                                          points=2).factors))  # fmt: skip
    finally:
        settings.set_num_threads(None if before < 0 else before)
    assert np.array_equal(values[0][0], values[1][0])
    assert np.array_equal(values[0][1], values[1][1], equal_nan=True)
