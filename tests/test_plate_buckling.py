"""The local buckling of periodic plates: the buckling of laminates by semi-analytical
elements against Kirchhoff's plate with the corrections of the shear and of the rotations,
the wrinkling of thin faces on a soft core against Allen's formula; the Bloch buckling of
the cells of plates against the laminates (a homogeneous plate, the wrinkling of a
sandwich); the global buckling of the homogenized plate against the exact one of a
sandwich and its shear crimping; the dimpling of the faces of a sandwich over a square
honeycomb; the buckling of plates held in their plane under a change of temperature or of
content (homogeneous plates, the wrinkling of a sandwich, a bimetal, turned plies)."""

import dataclasses
import logging

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from helpers import box_mesh
from morphogen.homogenization.materials import Material
from morphogen.homogenization.plate_buckling import (
    SMALL_STRAIN,
    homogenized_buckling,
    laminate_buckling,
    plate_buckling,
)
from morphogen.homogenization.plates import plate_cell, plate_stiffness
from morphogen.mesh.triangles import rectangle_mesh

STEEL = Material(young=1.0, poisson=0.3, density=1.0)


def test_the_buckling_of_a_homogeneous_plate():
    """A homogeneous plate under a unit compression N11: Kirchhoff's D k² less the shear of
    Mindlin's plate and the rotations of its sections, (kh)²/(5(1 - nu)) + (kh)²/12 of it,
    within 5e-5 at kh = 0.05 and 1e-3 at kh = 0.2; along any direction for a biaxial
    compression (to 1e-6: the conditioning of a thin plate, that the libraries of linear
    algebra of the platforms round apart); nothing in tension nor at k = 0."""
    h, nu = 0.1, 0.3
    d = h**3 / (12 * (1 - nu**2))
    for kh, tol in ((0.05, 5e-5), (0.2, 1e-3)):
        k = kh / h
        lam = laminate_buckling([(h, STEEL)], [-1.0, 0.0, 0.0], [[k, 0.0]], modes=1)[0, 0]
        assert lam / (d * k * k) - 1 == pytest.approx(-(kh**2) * (1 / (5 * (1 - nu)) + 1 / 12),
                                                     abs=tol)  # fmt: skip
    turned = [[0.5 * np.cos(0.4), 0.5 * np.sin(0.4)], [0.5, 0.0]]
    biaxial = laminate_buckling([(h, STEEL)], [-1.0, -1.0, 0.0], turned, modes=1)[:, 0]
    assert biaxial[0] == pytest.approx(biaxial[1], rel=1e-6)
    assert laminate_buckling([(h, STEEL)], [1.0, 0.0, 0.0], [[5.0, 0.0]])[0, 0] == np.inf
    assert laminate_buckling([(h, STEEL)], [-1.0, 0.0, 0.0], [[0.0, 0.0]])[0, 0] == np.inf


def _allen(ef: float, nuf: float, ec: float, nuc: float, t: float) -> tuple[float, float]:
    """The wrinkling load of a thin face (a plate of the thickness t) bonded to a
    half-space of an isotropic core in plane strain, the face inextensible:
    ``N = D k² + c / k``, ``c = 4 G (1 - nu) / (3 - 4 nu)``, at its minimum (Allen 1969)."""
    df = ef * t**3 / (12 * (1 - nuf**2))
    c = 2 * ec * (1 - nuc) / ((1 + nuc) * (3 - 4 * nuc))
    k = (c / (2 * df)) ** (1 / 3)
    return df * k * k + c / k, k


def test_the_wrinkling_of_faces_on_a_soft_core():
    """Faces of a unit thickness on a core 1,000 and 10,000 times softer, deep enough for
    their wrinkles to vanish across it: the lowest load along x is at Allen's wavelength
    (0.2 %), its face's share Allen's load 2.6 % and 1.4 % higher, the excess falling as
    the wavenumber times the thickness of the faces ((1e-1)^(1/3) from one to the other)."""
    excess = []
    for ratio in (1e3, 1e4):
        face = Material(young=ratio, poisson=0.3, density=1.0)
        core = Material(young=1.0, poisson=0.25, density=1.0)
        load, k_ref = _allen(ratio, 0.3, 1.0, 0.25, 1.0)
        depth = 12.0 / k_ref
        layers = [(1.0, face), (depth, core), (1.0, face)]
        found = minimize_scalar(
            lambda k, layers=layers: laminate_buckling(layers, [-1.0, 0, 0], [[k, 0.0]])[0, 0],
            bracket=(0.7 * k_ref, k_ref, 1.4 * k_ref),
            tol=1e-6,
        )
        assert found.x == pytest.approx(k_ref, rel=2e-3)
        q = [e / (1 - nu**2) for e, nu in ((ratio, 0.3), (1.0, 0.25))]
        share = q[0] / (2 * q[0] + depth * q[1])  # (of the compression: the stiffness of each)
        excess.append(found.fun * share / load - 1)
    assert excess == pytest.approx([0.026, 0.014], abs=2e-3)
    assert excess[0] / excess[1] == pytest.approx(10 ** (1 / 3), rel=0.15)


def test_the_bloch_buckling_of_a_plate_cell():
    """The cell of a homogeneous plate (10-node elements, 6 x 2 x 2): the Bloch buckling
    under a unit compression N11 is the laminate's at a quarter and at half the way to X,
    within 1.5e-3 (the elements); along Γ–X–M–Γ the global branch falls to zero at Γ,
    whose own load factors are those of the modes periodic over the cell (the folded
    flexural ones): the only local minimum, the global branch left out, Γ named once."""
    h = 0.2
    mesh = box_mesh((6, 2, 2), upper=(1.0, 0.5, h), order=2)
    ks = np.array([[0.25 * np.pi, 0.0, 0.0], [0.5 * np.pi, 0.0, 0.0]])
    cell = plate_buckling(mesh, {0: STEEL}, [-1.0, 0.0, 0.0], ks, modes=1)
    exact = laminate_buckling([(h, STEEL)], [-1.0, 0.0, 0.0], ks, modes=1)
    assert cell.factors[:, 0] == pytest.approx(exact[:, 0], rel=1.5e-3)
    path = plate_buckling(mesh, {0: STEEL}, [-1.0, 0.0, 0.0], ("G", "X", "M", "G"), points=2,
                          modes=2)  # fmt: skip
    corners = path.corners()
    assert list(corners) == ["Γ", "X", "M"] and len(path.factors) == 7
    assert path.factors[1, 0] < path.factors[2, 0]  # (the global branch rises from Γ)
    assert corners["Γ"][0] > 10 * path.factors[1, 0]
    (minimum,) = path.minima()
    assert minimum[0] == pytest.approx(corners["Γ"][0]) and not np.any(minimum[1])
    # the wave vectors of the same cell in a unit 1e9 times smaller
    (same,) = dataclasses.replace(path, wavevectors=1e-9 * path.wavevectors).minima()
    assert same[0] == minimum[0]


def test_the_wrinkling_of_a_sandwich_cell():
    """The cell of a sandwich (faces 1,000 times stiffer than its core, layers of elements
    graded toward the faces): its Bloch buckling at Allen's wavelength, twice (the faces
    wrinkle apart), is the laminate's within 1 %; along x a cell of half the wavelength
    has it at X."""
    face = Material(young=1e3, poisson=0.3, density=1.0)
    core = Material(young=1.0, poisson=0.25, density=1.0)
    _, k_ref = _allen(1e3, 0.3, 1.0, 0.25, 1.0)
    half = [0.5]
    while sum(half) < 40.0:
        half.append(1.5 * half[-1])
    depth = 2 * sum(half)
    levels = np.concatenate([np.cumsum(half), depth - np.cumsum(half)[::-1][1:]])
    heights = np.concatenate([[0.0, 0.5, 1.0], 1.0 + levels, [1.0 + depth, 1.5 + depth,
                                                               2.0 + depth]])  # fmt: skip
    layers = len(heights) - 1
    plane = rectangle_mesh((0.0, 0.0), (np.pi / k_ref, 5.0), shape=(6, 1), order=2)
    cell = plate_cell(plane, heights, [1, 1] + [0] * (layers - 4) + [1, 1])
    k = np.array([[k_ref, 0.0, 0.0]])
    wrinkles = plate_buckling(cell, {0: core, 1: face}, [-1.0, 0.0, 0.0], k, modes=2).factors
    exact = laminate_buckling([(1.0, face), (depth, core), (1.0, face)], [-1.0, 0.0, 0.0], k,
                              modes=2)  # fmt: skip
    assert wrinkles[0] == pytest.approx(exact[0], rel=0.01)
    assert wrinkles[0, 1] == pytest.approx(wrinkles[0, 0], rel=1e-6)


def test_the_global_buckling_of_the_homogenized_plate():
    """A sandwich (faces 250 times stiffer than its core): the global buckling of its
    homogenized plate, its bending and its shear (by the bending gradient, Allen's
    G d²/c) in series, is the exact one of the laminate within 1.5e-3 from kh = 0.05 to 3,
    where the plate of Kirchhoff and Love is 4 % to 150 times off; its load tends to the
    shear stiffness F (shear crimping); nothing in tension."""
    face = Material(young=50.0, poisson=0.3, density=1.0)
    core = Material(young=0.2, poisson=0.25, density=1.0)
    tf, c = 0.05, 0.8
    h = 2 * tf + c
    mesh = box_mesh((2, 2, 18), upper=(0.2, 0.2, h), order=2,
                    phase=lambda x: ((x[:, 2] < tf) | (x[:, 2] > tf + c)).astype(int))  # fmt: skip
    sandwich = plate_stiffness(mesh, {0: core, 1: face}, shear=True)
    f = sandwich["shear_stiffness"][0, 0]
    assert f == pytest.approx(0.2 / 2.5 * (tf + c) ** 2 / c, rel=2e-3)
    layers = [(tf, face), (c, core), (tf, face)]
    for kh in (0.05, 0.3, 1.0, 3.0):
        k = [[kh / h, 0.0]]
        exact = laminate_buckling(layers, [-1.0, 0.0, 0.0], k, modes=1)[0, 0]
        assert homogenized_buckling(sandwich, [-1.0, 0.0, 0.0], k)[0] == pytest.approx(
            exact, rel=1.5e-3)  # fmt: skip
        kirchhoff = homogenized_buckling(sandwich, [-1.0, 0.0, 0.0], k, shear=False)[0]
        assert kirchhoff / exact - 1 > 0.04
    assert homogenized_buckling(sandwich, [-1.0, 0.0, 0.0], [[1e3 / h, 0.0]])[0] == pytest.approx(
        f, rel=1e-6)  # fmt: skip
    assert homogenized_buckling(sandwich, [1.0, 0.0, 0.0], [[1.0, 0.0]])[0] == np.inf


def test_plate_buckling_rejects():
    mesh = box_mesh((2, 2, 1), upper=(1.0, 1.0, 0.2), order=2)
    with pytest.raises(ValueError, match="membrane forces"):
        plate_buckling(mesh, {0: STEEL}, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="N11, N22, N12"):
        plate_buckling(mesh, {0: STEEL}, [-1.0, 0.0])
    with pytest.raises(ValueError, match="along its plane"):
        plate_buckling(mesh, {0: STEEL}, [-1.0, 0.0, 0.0], ("G", "R"), points=1)
    with pytest.raises(TypeError, match="cell of a plate"):
        plate_buckling(np.zeros((2, 2, 2)), {0: STEEL}, [-1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="membrane forces only"):
        homogenized_buckling(plate_stiffness(mesh, {0: STEEL}), [-1.0, 0, 0, 1.0, 0, 0],
                             [[1.0, 0.0]])  # fmt: skip
    with pytest.raises(ValueError, match="plane"):
        laminate_buckling([(0.2, STEEL)], [-1.0, 0.0, 0.0], [[1.0, 0.0, 1.0]])


def _square_honeycomb(wall: float, divisions: int):
    """The plane of a square honeycomb of cells of 1: walls ``wall`` thick along two sides
    of the cell (phase 1), the rest empty (phase 0), on a grid of ``divisions`` squares
    across the panel."""
    from morphogen.mesh.triangles import TriMesh

    xs = np.concatenate([[0.0], np.linspace(wall, 1.0, divisions + 1)])
    n = len(xs)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    nodes = np.column_stack([gx.ravel(), gy.ravel()])
    tri, phase = [], []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            tri += [[a, b, c], [a, c, d]]
            phase += [int(i == 0 or j == 0)] * 2
    return TriMesh(nodes, np.array(tri), np.array(phase), (0.0, 0.0), (1.0, 1.0), periodic=True)


def test_the_dimpling_of_faces_over_a_square_honeycomb():
    """Faces 0.02 thick over a square honeycomb of cells of 1, its walls 0.05 thick and 0.5
    high, under a compression N11: the faces dimple into the cells, the checkerboard of the
    M point first, at a stress between those of the square plate of the span between the
    walls simply supported (4 pi² D / b² t) and clamped (10.07 pi² D / b² t), near the
    latter: the walls, thicker than the faces, hold their rotation."""
    tw, tf, core = 0.05, 0.02, 0.5
    plane = _square_honeycomb(tw, 8).quadratic()
    cell = plate_cell(plane, [0.0, tf, tf + core / 2, tf + core, 2 * tf + core], [1, None, None, 1])
    materials = {0: Material(void=True), 1: STEEL}
    stiffness = plate_stiffness(cell, materials)["tensor"]
    strains = np.linalg.solve(stiffness, [-1.0, 0, 0, 0, 0, 0])
    q = np.array([[1.0, 0.3, 0.0], [0.3, 1.0, 0.0], [0.0, 0.0, 0.35]]) / 0.91
    face = -(q @ strains[:3])[0]  # the stress of the faces away from the walls
    m = plate_buckling(cell, materials, [-1.0, 0.0, 0.0], np.array([[np.pi, np.pi, 0.0]]),
                       modes=1).factors[0, 0]  # fmt: skip
    plate = np.pi**2 * tf**2 / (12 * 0.91 * (1 - tw) ** 2)  # pi² D / (b² t)
    coefficient = m * face / plate
    assert 4.0 < coefficient < 10.07 and coefficient > 0.9 * 10.07


def test_a_run_of_the_local_buckling(tmp_path):
    """A sandwich of aluminium faces over a foam core stacked by ``mesh.plate`` (its layers
    graded toward the faces, two elements across its cell), run as configured
    (``plate_buckling`` along Γ–X, 6 points): its row has the lowest load factors at Γ and X
    and the lowest local minimum, the wrinkling of its faces, within 1 % the lowest load
    factor of the laminate of its layers at the same wave vectors (the global branch, rising
    from zero at Γ, left out); the forces without a compression, a path off the corners of the
    zone and the options without the property refused."""
    import csv

    from morphogen.config import ConfigError, load_config
    from morphogen.pipeline import run

    core = [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0]
    layers = [{"thickness": 0.5, "phase": 1}, *({"thickness": t, "phase": 0} for t in core),
              {"thickness": 0.5, "phase": 1}]  # fmt: skip
    data = {"model": {"type": "random_laminate", "thickness": 0.3, "spacing": 0.5, "axis": 2},
            "domain": {"size": [5.0, 5.0, 1.0], "periodic": True}, "seed": 3,
            "mesh": {"size": 2.5, "order": 2, "plate": layers},
            "homogenization": {"method": "fe", "boundary_conditions": ["periodic"],
                               "properties": ["plate_buckling"],
                               "buckling": {"forces": [-1.0, 0.0, 0.0], "path": ["G", "X"],
                                            "points": 6, "modes": 2},
                               "materials": {0: {"young": 0.08, "poisson": 0.3},
                                             1: {"young": 70.0, "poisson": 0.33}}},
            "outputs": {"directory": str(tmp_path / "out"), "name": "sandwich"}}  # fmt: skip
    run(load_config(data, base_dir=tmp_path))
    with open(tmp_path / "out" / "results.csv", encoding="utf-8", newline="") as stream:
        row = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v}
    entries = {k.removeprefix("plate_buckling.periodic."): v for k, v in row.items()
               if k.startswith("plate_buckling.periodic.")}  # fmt: skip
    assert set(entries) == {"G", "X", "local"}
    skin = Material(young=70.0, poisson=0.33)
    foam = Material(young=0.08, poisson=0.3)
    stack = [(0.5, skin), (20.0, foam), (0.5, skin)]
    ks = [[k, 0.0] for k in np.linspace(0.0, np.pi / 5.0, 7)[1:]]  # (those of the path)
    wrinkle = laminate_buckling(stack, [-1, 0, 0], ks, modes=1)[:, 0].min()
    assert entries["local"] == pytest.approx(wrinkle, rel=0.01)
    assert entries["local"] < min(entries["G"], entries["X"])
    data["homogenization"]["buckling"]["forces"] = [1.0, 0.0, 0.0]
    with pytest.raises(ConfigError, match="compression"):
        load_config(data, base_dir=tmp_path)
    data["homogenization"]["buckling"] = {"path": ["G", "Q"]}
    with pytest.raises(ConfigError, match="path"):
        load_config(data, base_dir=tmp_path)
    data["homogenization"]["properties"] = ["plate_stiffness"]
    with pytest.raises(ConfigError, match="plate_buckling"):
        load_config(data, base_dir=tmp_path)


def test_the_thermal_buckling_of_a_held_plate():
    """A homogeneous plate held in its plane and heated: the load factors of its cell and of
    its laminate those of the equibiaxial compression -E α h ΔT / (1 - ν) to round-off, the
    reactions of the cell that compression and its strains zero; held flat the same; its
    swelling the same as its expansion; free, nothing loads it (refused). The critical
    change of temperature of a square of side a simply supported (the global buckling of its
    homogenized plate at (π/a, π/a)): Kirchhoff's π² h² / (6 (1 + ν) α a²) to round-off, the
    laminate's below it by the shear and the rotations of the sections."""
    e, nu, alpha, h = 1.0, 0.3, 1e-3, 0.2
    hot = Material(young=e, poisson=nu, expansion=alpha)
    mesh = box_mesh((6, 2, 2), upper=(1.0, 0.5, h), order=2)
    ks = np.array([[0.25 * np.pi, 0.0, 0.0], [0.5 * np.pi, 0.0, 0.0], [0.3, 0.4, 0.0]])
    n0 = -e * alpha * h / (1 - nu)
    held = plate_buckling(mesh, {0: hot}, [0, 0, 0], ks, modes=2, temperature=1.0, held="plane")
    loaded = plate_buckling(mesh, {0: hot}, [n0, n0, 0.0], ks, modes=2)
    assert held.factors == pytest.approx(loaded.factors, rel=1e-7)
    assert held.resultants == pytest.approx([n0, n0, 0, 0, 0, 0], abs=1e-12)
    assert held.strains == pytest.approx(0.0, abs=1e-12) and held.temperature == 1.0
    flat = plate_buckling(mesh, {0: hot}, [0, 0, 0], ks, modes=2, temperature=1.0, held="flat")
    assert flat.factors == pytest.approx(held.factors, rel=1e-7)
    wet = Material(young=e, poisson=nu, swelling=alpha)
    swollen = plate_buckling(mesh, {0: wet}, [0, 0, 0], ks, modes=2, content=1.0, held="plane")
    assert swollen.factors == pytest.approx(held.factors, rel=1e-7)
    exact = laminate_buckling([(h, hot)], [0, 0, 0], ks, modes=2, temperature=1.0, held="plane")
    assert exact == pytest.approx(laminate_buckling([(h, hot)], [n0, n0, 0], ks, modes=2),
                                  rel=1e-9)  # fmt: skip
    assert held.factors[:, 0] == pytest.approx(exact[:, 0], rel=1.5e-3)
    with pytest.raises(ValueError, match="nothing loads the plate"):
        plate_buckling(mesh, {0: hot}, [0, 0, 0], ks, temperature=1.0)
    with pytest.raises(ValueError, match="nothing loads the laminate"):
        laminate_buckling([(h, hot)], [0, 0, 0], ks, temperature=1.0)
    side = 20.0
    square = [[np.pi / side, np.pi / side]]
    stiffness = plate_stiffness(mesh, {0: hot}, shear=True)
    kirchhoff = homogenized_buckling(stiffness, [0, 0, 0], square, shear=False, temperature=1.0,
                                     held="plane")[0]  # fmt: skip
    assert kirchhoff == pytest.approx(np.pi**2 * h**2 / (6 * (1 + nu) * alpha * side**2),
                                      rel=1e-10)  # fmt: skip
    kh2 = 2 * (np.pi * h / side) ** 2
    lam = laminate_buckling([(h, hot)], [0, 0, 0], square, modes=1, temperature=1.0, held="plane")
    assert lam[0, 0] / kirchhoff - 1 == pytest.approx(-kh2 * (1 / (5 * (1 - nu)) + 1 / 12),
                                                      abs=5e-5)  # fmt: skip


def test_the_thermal_wrinkling_of_a_sandwich_cell():
    """The cell of a sandwich (faces 1,000 times stiffer than its core, its expansion twice
    theirs) held in its plane and heated: the wrinkling of its faces, the laminate's within
    1 %, its membrane forces those of the laminate held (-Σ Q α t) within 1e-6."""
    face = Material(young=1e3, poisson=0.3, expansion=1e-3)
    core = Material(young=1.0, poisson=0.25, expansion=2e-3)
    _, k_ref = _allen(1e3, 0.3, 1.0, 0.25, 1.0)
    half = [0.5]
    while sum(half) < 40.0:
        half.append(1.5 * half[-1])
    depth = 2 * sum(half)
    levels = np.concatenate([np.cumsum(half), depth - np.cumsum(half)[::-1][1:]])
    heights = np.concatenate([[0.0, 0.5, 1.0], 1.0 + levels, [1.0 + depth, 1.5 + depth,
                                                               2.0 + depth]])  # fmt: skip
    layers = len(heights) - 1
    plane = rectangle_mesh((0.0, 0.0), (np.pi / k_ref, 5.0), shape=(6, 1), order=2)
    cell = plate_cell(plane, heights, [1, 1] + [0] * (layers - 4) + [1, 1])
    ks = np.array([[k_ref, 0.0, 0.0]])
    wrinkles = plate_buckling(cell, {0: core, 1: face}, [0, 0, 0], ks, modes=1, temperature=1.0,
                              held="plane")  # fmt: skip
    stack = [(1.0, face), (depth, core), (1.0, face)]
    exact = laminate_buckling(stack, [0, 0, 0], ks, modes=1, temperature=1.0, held="plane")
    assert wrinkles.factors[:, 0] == pytest.approx(exact[:, 0], rel=0.01)
    forces = -sum(t * m.young * m.expansion / (1 - m.poisson) for t, m in stack)
    assert wrinkles.resultants[:2] == pytest.approx([forces, forces], rel=1e-6)


def test_the_thermal_buckling_of_a_held_bimetal():
    """A bimetal (a layer that expands on one that does not) held in its plane, its curvature
    free (its membrane forces those of its stiffness: N = R_N - B D⁻¹ R_M), or held flat
    (its reactions R): the load factors of its cell those of its laminate within 2.5e-3 from
    a twentieth of the way to X to X, those of its homogenized plate within 1e-3 and 2 % at
    a twentieth and a quarter of the way (the global buckling of a plate that bows)."""
    hot = Material(young=1.0, poisson=0.3, expansion=1e-3)
    cold = Material(young=2.0, poisson=0.25, expansion=0.0)
    length, t = 0.4, 0.1
    mesh = box_mesh((4, 2, 8), upper=(length, 0.2, 2 * t), order=2,
                    phase=lambda x: (x[:, 2] > t).astype(int))  # fmt: skip
    materials = {0: hot, 1: cold}
    stiffness = plate_stiffness(mesh, materials, shear=True)
    abd, reference = stiffness["tensor"], stiffness["thermal_resultants"]
    curvature = -np.linalg.solve(abd[3:, 3:], reference[3:])
    ks = np.array([[f * np.pi / length, 0.0, 0.0] for f in (0.05, 0.25, 0.5, 1.0)])
    for held, forces in (("plane", reference[:3] + abd[:3, 3:] @ curvature),
                         ("flat", reference[:3])):  # fmt: skip
        cell = plate_buckling(mesh, materials, [0, 0, 0], ks, modes=1, temperature=1.0, held=held)
        assert cell.resultants[:3] == pytest.approx(forces, rel=1e-9, abs=1e-15)
        exact = laminate_buckling([(t, hot), (t, cold)], [0, 0, 0], ks, modes=1, temperature=1.0,
                                  held=held)[:, 0]  # fmt: skip
        assert cell.factors[:, 0] == pytest.approx(exact, rel=2.5e-3)
        plate = homogenized_buckling(stiffness, [0, 0, 0], ks[:2], temperature=1.0, held=held)
        assert plate[0] == pytest.approx(exact[0], rel=1e-3)  # (kh = 0.08)
        assert plate[1] == pytest.approx(exact[1], rel=0.02)  # (kh = 0.4)
    assert cell.resultants[3:5] == pytest.approx(reference[3:5], rel=1e-9)


def test_the_factors_beyond_the_small_strains(caplog):
    """The load factors whose prestress strains the cell beyond the small strains of the
    linear buckling (SMALL_STRAIN, the largest norm of its elastic strain): the free bimetal
    heated (its expansion 1e-3 per kelvin), its surface modes at about 1,180 K, strain it
    by one — flagged, and its lowest factor warned of —; held in its plane, its global
    buckling at the long waves strains it by 1.4e-3 (within them), its modes at X by a third
    (flagged, not warned of: its lowest factor is within them)."""
    hot = Material(young=1.0, poisson=0.3, expansion=1e-3)
    cold = Material(young=2.0, poisson=0.25, expansion=0.0)
    length, t = 0.4, 0.1
    mesh = box_mesh((4, 2, 8), upper=(length, 0.2, 2 * t), order=2,
                    phase=lambda x: (x[:, 2] > t).astype(int))  # fmt: skip
    ks = np.array([[f * np.pi / length, 0.0, 0.0] for f in (0.05, 1.0)])
    logger = "morphogen.homogenization.plate_buckling"
    with caplog.at_level(logging.WARNING, logger=logger):
        free = plate_buckling(mesh, {0: hot, 1: cold}, [0, 0, 0], ks, modes=1, temperature=1.0)
    assert free.factors[0, 0] * free.strain == pytest.approx(1.0, abs=0.05)
    assert not free.small().any() and "beyond the small strains" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=logger):
        held = plate_buckling(mesh, {0: hot, 1: cold}, [0, 0, 0], ks, modes=1, temperature=1.0,
                              held="plane")  # fmt: skip
    strained = held.factors[:, 0] * held.strain
    assert strained[0] == pytest.approx(1.4e-3, rel=0.05) and strained[1] > SMALL_STRAIN
    assert held.small()[:, 0].tolist() == [True, False] and "beyond" not in caplog.text


def test_the_thermal_buckling_of_turned_plies():
    """A ply of carbon and epoxy (its expansion along its fibres a fiftieth of that across
    them) held in its plane and heated: turned about z, it buckles along the turned
    direction as the ply along x; its swelling buckles it as its expansion does."""
    from test_plate_waves import _ply

    ply = dataclasses.replace(_ply(), expansion=(0.6e-6, 30e-6, 30e-6))
    turn, k = 30.0, 4.0
    along = [[k * np.cos(np.radians(turn)), k * np.sin(np.radians(turn))]]
    turned = laminate_buckling([(0.2, ply, turn)], [0, 0, 0], along, modes=3, temperature=1.0,
                               held="plane")  # fmt: skip
    straight = laminate_buckling([(0.2, ply)], [0, 0, 0], [[k, 0.0]], modes=3, temperature=1.0,
                                 held="plane")  # fmt: skip
    assert turned == pytest.approx(straight, rel=1e-9)
    wet = dataclasses.replace(ply, expansion=None, swelling=ply.expansion)
    swollen = laminate_buckling([(0.2, wet, turn)], [0, 0, 0], along, modes=3, content=1.0,
                                held="plane")  # fmt: skip
    assert swollen == pytest.approx(turned, rel=1e-9)


def test_the_thermal_buckling_rejects():
    """A change of temperature without an expansion, of content without a swelling, an
    unknown hold and the resultants of the held strains given are refused."""
    mesh = box_mesh((2, 2, 1), upper=(1.0, 1.0, 0.2), order=2)
    ks = [[1.0, 0.0, 0.0]]
    with pytest.raises(ValueError, match="expands"):
        plate_buckling(mesh, {0: STEEL}, [0, 0, 0], ks, temperature=1.0, held="plane")
    with pytest.raises(ValueError, match="swells"):
        plate_buckling(mesh, {0: STEEL}, [0, 0, 0], ks, content=1.0, held="plane")
    with pytest.raises(ValueError, match="expands"):
        laminate_buckling([(0.2, STEEL)], [0, 0, 0], ks, temperature=1.0, held="plane")
    hot = Material(young=1.0, poisson=0.3, expansion=1e-3)
    with pytest.raises(ValueError, match="held"):
        laminate_buckling([(0.2, hot)], [0, 0, 0], ks, temperature=1.0, held="edges")
    with pytest.raises(ValueError, match="reactions"):
        laminate_buckling([(0.2, hot)], [-1.0, 0, 0], ks, temperature=1.0, held="plane")
    with pytest.raises(ValueError, match="expands"):
        homogenized_buckling(plate_stiffness(mesh, {0: STEEL}), [0, 0, 0], ks, temperature=1.0,
                             held="plane")  # fmt: skip


def test_a_run_of_the_thermal_buckling(tmp_path):
    """The sandwich of the run of its local buckling, its faces of aluminium (23e-6 per
    kelvin) and its core of foam (50e-6), held in its plane and heated by 1 K: the lowest
    local minimum of its row, the critical change of temperature of the wrinkling of its
    faces, that of the laminate of its layers at the same wave vectors within 1 %; a hold
    without a change, a change without an expansion and forces along the held strains
    refused."""
    import csv

    from morphogen.config import ConfigError, load_config
    from morphogen.pipeline import run

    core = [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0]
    layers = [{"thickness": 0.5, "phase": 1}, *({"thickness": t, "phase": 0} for t in core),
              {"thickness": 0.5, "phase": 1}]  # fmt: skip
    foam = {"young": 0.08, "poisson": 0.3, "expansion": 50e-6}
    skin = {"young": 70.0, "poisson": 0.33, "expansion": 23e-6}
    data = {"model": {"type": "random_laminate", "thickness": 0.3, "spacing": 0.5, "axis": 2},
            "domain": {"size": [5.0, 5.0, 1.0], "periodic": True}, "seed": 3,
            "mesh": {"size": 2.5, "order": 2, "plate": layers},
            "homogenization": {"method": "fe", "boundary_conditions": ["periodic"],
                               "properties": ["plate_buckling"],
                               "buckling": {"temperature": 1.0, "held": "plane",
                                            "path": ["G", "X"], "points": 6, "modes": 2},
                               "materials": {0: foam, 1: skin}},
            "outputs": {"directory": str(tmp_path / "out"), "name": "heated"}}  # fmt: skip
    run(load_config(data, base_dir=tmp_path))
    with open(tmp_path / "out" / "results.csv", encoding="utf-8", newline="") as stream:
        row = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v}
    local = row["plate_buckling.periodic.local"]
    stack = [(0.5, Material(**skin)), (20.0, Material(**foam)), (0.5, Material(**skin))]
    ks = [[k, 0.0] for k in np.linspace(0.0, np.pi / 5.0, 7)[1:]]  # (those of the path)
    exact = laminate_buckling(stack, [0, 0, 0], ks, modes=1, temperature=1.0, held="plane")
    assert local == pytest.approx(exact[:, 0].min(), rel=0.01)
    options = data["homogenization"]["buckling"]
    for change, match in (({"temperature": None}, "with a change"),
                          ({"forces": [-1.0, 0.0, 0.0]}, "held strains")):  # fmt: skip
        with pytest.raises(ConfigError, match=match):
            load_config({**data, "homogenization": {**data["homogenization"],
                                                    "buckling": {**options, **change}}},
                        base_dir=tmp_path)  # fmt: skip
    cold = {
        **data["homogenization"],
        "materials": {0: {"young": 0.08, "poisson": 0.3}, 1: {"young": 70.0, "poisson": 0.33}},
    }
    with pytest.raises(ConfigError, match="no phase expands"):
        load_config({**data, "homogenization": cold}, base_dir=tmp_path)
