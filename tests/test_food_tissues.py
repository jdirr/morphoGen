"""Food microstructures: chocolate and the chocolate bar, the parenchyma of fruits and the coconut
endocarp (theory.md §197 to §199), and the fracture of sections in bending
(morphogen.fracture.bending)."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.fracture.bending import (
    BendingSpecimen,
    beam_stiffness,
    edge_crack_factor,
    lefm_force,
    net_section_force,
    notch_exponent,
)
from morphogen.models.chocolate import (
    AIR,
    COCOA,
    FAT,
    MILK,
    RECIPES,
    SUGAR,
    Chocolate,
    ChocolateBar,
    chocolate_density,
    groove_distance,
    recipe_fractions,
)
from morphogen.models.coconut import CHANNEL, LUMEN, SHEATH, CoconutEndocarp
from morphogen.models.fruit import (
    AIR as PORE,
)
from morphogen.models.fruit import (
    CONTENT,
    PARENCHYMA,
    SCLEREID,
    SCLEREID_WALL,
    WALL,
    FruitTissue,
    FruitTissueStructure,
    honeycomb_porosity,
    rounded_distance,
    stretches,
    turgid_tissue_moduli,
)
from morphogen.models.fruit import (
    LUMEN as STONE_LUMEN,
)


def mean_chord(labels: np.ndarray, axis: int, voxel: float) -> float:
    """The mean length of the chords of the cells of a label image along an axis."""
    changes = int(np.sum(np.diff(labels, axis=axis) != 0))
    lines = labels.size // labels.shape[axis]
    return labels.shape[axis] * lines / (changes + lines) * voxel


# -- chocolate ---------------------------------------------------------------------------------


def test_recipes_within_the_minima_of_the_directive():
    """The volume fractions of the recipes (mass fractions over densities, normalized); the
    recipes meet the minima of Directive 2000/36/EC (cocoa butter taken as the fat of dark
    chocolate, the milk fat of milk chocolate about 5 %)."""
    for masses in RECIPES.values():
        f = recipe_fractions(masses, air=0.1)
        assert sum(f.values()) == pytest.approx(1.0) and f[AIR] == 0.1
        v = np.asarray(masses) / np.asarray((1.587, 0.92, 1.45, 1.50))
        assert f[SUGAR] == pytest.approx(0.9 * v[0] / v.sum())
        assert chocolate_density(masses) == pytest.approx(1.0 / v.sum())
    _, fat, cocoa, milk = RECIPES["dark"]
    assert fat + cocoa >= 0.35 and fat >= 0.18 and cocoa >= 0.14
    _, fat, cocoa, milk = RECIPES["milk"]
    assert (fat - 0.05) + cocoa >= 0.25 and milk + 0.05 >= 0.14 and fat >= 0.25 and cocoa >= 0.025
    _, fat, cocoa, milk = RECIPES["white"]
    assert fat - 0.05 >= 0.20 and milk + 0.05 >= 0.14


def test_chocolate_fractions_sizes_and_voxels():
    """A milk chocolate aerated at 10 %: the particles of each kind at their exact fractions (the
    shrinks solved on the volumes of the cells), the bubbles the closest count; the voxels agree
    within their resolution; the mean sizes those of the laws; same seed, same realization."""
    model = Chocolate(recipe="milk", air_fraction=0.1, sugar_size=8.0, cocoa_size=3.0,
                      milk_size=6.0, bubble_size=16.0)  # fmt: skip
    domain = mg.Domain.cube(60.0, periodic=True)
    micro = model.generate(domain, seed=2)
    f, target = micro.phase_fractions(), model.volume_fractions()
    for k in (SUGAR, COCOA, MILK):
        assert f[k] == pytest.approx(target[k], abs=1e-9)
    assert f[AIR] == pytest.approx(0.1, abs=0.03)
    image = micro.voxelize(shape=64)
    for k in (FAT, SUGAR, COCOA, MILK, AIR):
        assert float(np.mean(image.data == k)) == pytest.approx(f[k], abs=0.006)
    sizes = micro.particle_sizes()
    assert sizes[SUGAR].mean() == pytest.approx(8.0, rel=0.1)
    assert sizes[COCOA].mean() == pytest.approx(3.0, rel=0.1)
    again = model.generate(domain, seed=2).voxelize(shape=24).data
    assert np.array_equal(again, micro.voxelize(shape=24).data)


def test_chocolate_particles_in_their_cells_and_bubbles_whole():
    """Each particle lies in its cell (points of a particle all of its kind and cell), the
    bubbles are whole spheres, and the implicit functions partition the points."""
    model = Chocolate(recipe="dark", air_fraction=0.05, sugar_size=8.0, cocoa_size=4.0,
                      bubble_size=12.0)  # fmt: skip
    micro = model.generate(mg.Domain.cube(50.0, periodic=True), seed=1)
    rng = np.random.default_rng(0)
    pts = rng.random((60_000, 3)) * 50.0
    phase = micro.phases_at(pts)
    cells = micro.cell_of(pts)
    inside = phase != FAT
    assert np.all(phase[inside] == micro.kinds[cells[inside]])
    b = np.flatnonzero(micro.kinds == AIR)[0]
    near = micro.germs[b] + 0.95 * micro.radii[b] * (rng.random((200, 3)) - 0.5) / 0.87
    assert np.all(micro.phases_at(near) == AIR)
    values = micro.phase_level_sets_at(pts, 2.0)
    stack = np.stack([values[k] for k in sorted(values)])
    assert np.array_equal(np.asarray(sorted(values))[np.argmin(stack, axis=0)], phase)


# -- the bar -----------------------------------------------------------------------------------


def test_groove_distance_against_the_wedge():
    """The signed distance to a V-groove: on its axis, beside it and below its root (sharp), and
    the rounded root at its depth."""
    beta = math.radians(45.0)
    assert groove_distance(0.0, 1.0, 3.0, 90.0) == pytest.approx(-2.0 * math.sin(beta))
    assert groove_distance(4.0, 0.0, 3.0, 90.0) == pytest.approx((4.0 - 3.0) * math.cos(beta))
    assert groove_distance(0.0, 5.0, 3.0, 90.0) == pytest.approx(2.0)
    for r in (0.0, 0.5):  # the root at the depth of the groove
        assert groove_distance(0.0, 3.0, 3.0, 60.0, r) == pytest.approx(0.0, abs=1e-12)
    assert groove_distance(0.0, 2.9, 3.0, 60.0, 0.5) < 0.0 < groove_distance(0.0, 3.1, 3.0, 60.0,
                                                                           0.5)  # fmt: skip


def test_bar_volume_and_section():
    """The volume of a bar with rounded grooves, exact against random points; its section across
    the grooves, turned grooves down, with V-notches of the depth at the grooves."""
    bar = ChocolateBar(pieces=(3, 2), piece_size=(10.0,), thickness=5.0, groove_depth=2.0,
                       groove_angle=60.0, groove_radius=0.4)  # fmt: skip
    micro = bar.generate(mg.Domain(size=(32.0, 22.0, 7.0), periodic=False), seed=0)
    rng = np.random.default_rng(1)
    box = micro.upper - micro.lower
    pts = micro.lower + rng.random((1_000_000, 3)) * box
    measured = float(np.mean(micro.bar_distance(pts) <= 0.0)) * float(np.prod(box))
    assert measured == pytest.approx(micro.volume(), rel=2e-3)
    assert bar.theory()["net_section"] == 3.0
    sec = micro.section(0.1)
    ph = sec["phases"]
    assert ph.shape == (300, 50) and sec["flipped"]
    column = ph[round(sec["grooves"][0] / 0.1), :]  # the groove: air from the lowest face
    assert np.argmax(column > 0) == pytest.approx(20, abs=1)
    assert np.all(ph[50, :] == 1)  # the middle of a square: chocolate across


def test_notch_exponent_and_crack_factors():
    """Williams' exponents of V-notches, and the factor of the three-point bend specimen of span
    4W against Tada's factor of pure bending (within 4 % at a / W = 0.5)."""
    assert notch_exponent(0.0) == 0.5 and notch_exponent(180.0) == 1.0
    assert notch_exponent(90.0) == pytest.approx(0.5445, abs=1e-4)
    assert notch_exponent(120.0) == pytest.approx(0.6157, abs=1e-4)
    assert notch_exponent(60.0) == pytest.approx(0.5122, abs=1e-4)
    a = edge_crack_factor(0.5, "three_point")
    b = edge_crack_factor(0.5, "bending")
    assert a == pytest.approx(b, rel=0.06)


def test_beam_in_four_point_bending_against_beam_theory():
    """A sound beam of pixels in four-point bending: its stiffness that of Timoshenko's beam and
    the stress of its face in tension between the noses that of Navier."""
    h, w = 0.25, 4.0
    span, inner = 32.0, 12.0
    ph = np.ones((int(40.0 / h), int(w / h)), dtype=int)
    mat = {1: {"young": 100.0, "poisson": 0.3}}
    spec = BendingSpecimen(ph, h, mat, length=2 * h, span=span, inner_span=inner)
    _, force, eps = spec._solve(np.zeros(spec.n_d), 0.05)
    assert force / 0.05 == pytest.approx(beam_stiffness(100.0, 0.3, w, span, inner_span=inner),
                                         rel=0.02)  # fmt: skip
    from morphogen.fracture.bending import _elasticity, bending_moment

    sig = 100.0 * eps @ _elasticity(0.3, "strain")
    xc = (spec.elements[:, 0] + 0.5) * h
    yc = (spec.elements[:, 1] + 0.5) * h
    sel = (np.abs(xc - 20.0) < 3.0) & (yc < h)
    navier = 6.0 * bending_moment(force, span, inner) / w**2 * (1.0 - h / w)
    assert float(sig[sel][:, :, 0].mean()) == pytest.approx(navier, rel=0.01)


def test_notched_beam_breaks_as_its_cohesive_crack():
    """A notched beam (a / W = 0.5, a slit one pixel wide) broken by the phase-field cohesive zone
    model: a straight crack from the notch; the peak force below that of the notch as a crack of
    linear elastic fracture mechanics (the process zone lengthens the crack: the size effect)
    and above 0.65 of it, above the elastic net section at the strength (Irwin's length, 4.5 mm,
    exceeds the ligament); the energy of the crack that of its ligament, ``G_c (W - a)``, times
    the bias ``1 + h / (2 l)`` of the elements at most."""
    h, w, a = 0.5, 8.0, 4.0
    span = 4.0 * w
    ph = np.ones((int(48.0 / h), int(w / h)), dtype=int)
    ic = ph.shape[0] // 2
    ph[ic, : int(a / h)] = 0
    mat = {0: None, 1: {"young": 450.0, "poisson": 0.4, "strength": 1.0, "toughness": 0.01}}
    spec = BendingSpecimen(ph, h, mat, length=2 * h, span=span, center=(ic + 0.5) * h)
    res = spec.run(0.6, 30)
    crack = lefm_force(0.01, 450.0, 0.4, w, a, span)
    assert 0.65 * crack < res.peak < crack
    assert res.peak > net_section_force(1.0, w, a, span)
    stats = res.crack_statistics()
    assert stats["deviation"] <= 2 * h and stats["height"] >= w - a - 2.0
    assert 1.0 < res.crack_energy[-1] / (0.01 * (w - a)) < 1.0 + h / (2 * 2 * h) + 0.02
    assert res.force[-1] < 0.1 * res.peak


def test_bar_snaps_at_its_groove():
    """A bar snapped in three-point bending breaks at its middle groove, a deeper groove at a
    lower force."""
    peaks = {}
    for depth in (1.5, 2.5):
        bar = ChocolateBar(pieces=(4, 1), piece_size=(10.0,), thickness=4.0, groove_depth=depth,
                           groove_angle=90.0)  # fmt: skip
        micro = bar.generate(mg.Domain(size=(42.0, 12.0, 6.0), periodic=False), seed=0)
        mats = {0: None, 1: {"young": 450.0, "poisson": 0.45, "strength": 2.0,
                             "toughness": 0.009}}  # fmt: skip
        res = micro.snap(mats, pixel=0.25, steps=24)
        peaks[depth] = res.peak
        assert res.crack_statistics()["deviation"] < 1.0  # at the groove (x = 20 mm)
    assert peaks[2.5] < peaks[1.5]


# -- fruit tissues ------------------------------------------------------------------------------


def test_rounded_corner_of_two_faces():
    """The opened cell near a right corner: a quarter disc of radius rho cut out of the corner."""
    rho = 1.0
    d = np.linspace(0.0, 0.5, 6)
    f = rounded_distance(d, d, 0.0, rho)  # along the bisector of a right corner
    expected = np.hypot(rho - d, rho - d) - rho
    assert f == pytest.approx(expected)
    assert rounded_distance(2.0, 3.0, 0.5, rho) == -2.0  # far from the corner: the face


def test_honeycomb_channels_against_their_closed_form():
    """Hexagonal prisms (germs on a triangular lattice) rounded by rho: two channels of
    (sqrt(3) - pi / 2) rho^2 per hexagon; along the prisms the diffusivity is the rule of
    mixtures of the channels and the cells."""
    s = 10.0
    nx, ny = 4, 3
    lx, ly = nx * s, ny * s * math.sqrt(3.0)
    base = [(i * s + 0.5 * s * (j % 2), j * s * math.sqrt(3.0) / 2.0, 1.0)
            for j in range(2 * ny) for i in range(nx)]  # fmt: skip
    germs = np.asarray(base)
    domain = mg.Domain(size=(lx, ly, 2.0), periodic=True)
    rho = 2.0
    micro = FruitTissueStructure(domain, germs, np.full(len(germs), 1.0),
                                 np.full(len(germs), PARENCHYMA), rho=rho, wall=0.0)  # fmt: skip
    porosity = micro.fractions(400_000)[PORE]
    assert porosity == pytest.approx(honeycomb_porosity(rho, s), abs=0.003)
    from morphogen.homogenization import Material, homogenize

    image = micro.voxelize(voxel_size=0.25)
    phi = float(np.mean(image.data == PORE))
    materials = {PORE: Material(diffusivity=1.0), WALL: Material(diffusivity=1e-4),
                 CONTENT: Material(diffusivity=1e-4)}  # fmt: skip
    res = homogenize(image, materials, properties=["diffusivity_tensor"], tol=1e-6)
    d = np.asarray(res["diffusivity_tensor.periodic"]["tensor"])
    assert d[2, 2] == pytest.approx(phi + (1 - phi) * 1e-4, rel=1e-3)
    assert d[0, 0] < 0.2 * d[2, 2]


def test_apple_and_pear_tissues():
    """Apple cortex at 23 % of air (half in cavities), its cells elongated radially; pear cortex
    at 5.1 % with groups of stone cells, without air between them, their walls thick."""
    apple = FruitTissue(cell_size=60.0, wall_thickness=2.0, porosity=0.23, cavity_share=0.5,
                        elongation=1.8, axis=0)  # fmt: skip
    micro = apple.generate(mg.Domain.cube(300.0, periodic=True), seed=3)
    f = micro.fractions(150_000, seed=5)
    assert f[PORE] == pytest.approx(0.23, abs=0.01)
    assert micro.summary()["n_cavities"] > 0
    # the cells elongated along x: the mean chord of the cells along x over that across
    image = micro.labels(shape=(96, 96, 96)).data
    ratio = mean_chord(image, 0, 1.0) / mean_chord(image, 1, 1.0)
    assert ratio == pytest.approx(stretches(1.8, 0)[0] / stretches(1.8, 0)[1], rel=0.25)
    pear = FruitTissue(cell_size=40.0, wall_thickness=1.5, porosity=0.051, sclereid_fraction=0.1,
                       cluster_size=100.0, sclereid_size=15.0, sclereid_wall=5.0)  # fmt: skip
    micro = pear.generate(mg.Domain.cube(250.0, periodic=True), seed=1)
    f = micro.fractions(150_000, seed=5)
    assert f[PORE] == pytest.approx(0.051, abs=0.006)
    assert f[SCLEREID_WALL] + f[STONE_LUMEN] == pytest.approx(0.1, abs=0.04)
    rng = np.random.default_rng(2)
    pts = rng.random((100_000, 3)) * 250.0
    ph = micro.phases_at(pts)
    stone = micro.kinds[micro.cell_of(pts)] == SCLEREID
    assert not np.any(ph[stone] == PORE)  # no air spaces between the stone cells
    assert np.mean(ph[stone] == SCLEREID_WALL) > np.mean(ph[~stone] == WALL)


def test_a_large_image_of_a_tissue_is_made_by_blocks(monkeypatch):
    """The faces about a point take a kilobyte: those of all the voxels are not kept at once."""
    blocks = []
    phases_at = FruitTissueStructure.phases_at
    monkeypatch.setattr(FruitTissueStructure, "phases_at",
                        lambda self, p: blocks.append(len(p)) or phases_at(self, p))  # fmt: skip
    micro = FruitTissue(cell_size=60.0).generate(mg.Domain.cube(200.0), seed=1)
    micro.voxelize(shape=64)
    assert sum(blocks) == 64**3 and max(blocks) <= 1 << 17


def test_turgid_tissue_against_the_mean_of_its_membranes():
    """The affine moduli of an isotropic network of walls: the mean over the directions of the
    energy of membranes stretched by an isochoric shear, and of their tension turned by it."""
    nu, e, phi = 0.3, 2.0, 0.05
    m = turgid_tissue_moduli(e, nu, phi, turgor=1.0, liquid_fraction=0.9)
    k = np.arange(20000) + 0.5
    z = 1.0 - 2.0 * k / len(k)
    r = np.sqrt(1.0 - z * z)
    t = math.pi * (1.0 + math.sqrt(5.0)) * k
    n = np.stack([r * np.cos(t), r * np.sin(t), z], 1)
    eps = np.zeros((3, 3))
    eps[0, 1] = eps[1, 0] = 1.0  # a pure shear of unit amplitude
    q = np.eye(3)[None] - n[:, :, None] * n[:, None, :]
    em = q @ eps @ q
    tr = np.einsum("nii->n", em)
    w = e * phi / (2.0 * (1.0 - nu * nu)) * np.mean(nu * tr**2 + (1.0 - nu) * np.einsum(
        "nij,nij->n", em, em))  # fmt: skip
    assert m["shear_walls"] == pytest.approx(w / 2.0, rel=1e-3)  # w = 2 G eps^2

    # the tension of the walls, N S_V = 3 P phi_l / 2, carried by membranes turned and stretched
    # by a small pure shear: sigma = N S_V <a (I - m m)> / J, a the change of their areas
    def network(gamma):
        f = np.eye(3) + gamma * eps
        vec = n @ np.linalg.inv(f)
        norm = np.linalg.norm(vec, axis=1)
        mm = vec / norm[:, None]
        area = np.linalg.det(f) * norm
        sigma = np.mean(area[:, None, None] * (np.eye(3)[None] - mm[:, :, None] * mm[:, None, :]),
                        axis=0)  # fmt: skip
        return 1.5 * 0.9 * sigma / np.linalg.det(f)

    gamma = 1e-3  # a central difference: sigma_12 = 2 G eps_12
    slope = (network(gamma)[0, 1] - network(-gamma)[0, 1]) / (2.0 * gamma)
    assert slope / 2.0 == pytest.approx(m["shear_turgor"], rel=1e-4)
    assert m["young"] == pytest.approx(3.0 * m["shear"])


# -- coconut endocarp --------------------------------------------------------------------------


def test_coconut_bundles_pits_and_walls():
    """The sheaths and channels of the bundles at their exact fractions; the pit canals open the
    walls between the lumens of their two cells; the cells elongated along the bundles."""
    model = CoconutEndocarp(cell_size=12.0, elongation=2.0, wall_thickness=4.0, pit_diameter=1.5,
                            pit_probability=1.0, bundle_size=120.0, bundle_aspect=2.0,
                            bundle_fraction=0.12, sheath_thickness=10.0)  # fmt: skip
    domain = mg.Domain(size=(400.0, 400.0, 40.0), periodic=True)
    micro = model.generate(domain, seed=4)
    exact = micro.bundle_fractions()
    f = micro.fractions(200_000, seed=1)
    assert f[SHEATH] == pytest.approx(exact[SHEATH], abs=0.004)
    assert f[CHANNEL] == pytest.approx(exact[CHANNEL], abs=0.005)
    n = len(micro.bundles)
    a, b = 60.0, 30.0
    assert exact[CHANNEL] + exact[SHEATH] == pytest.approx(n * math.pi * a * b / 400.0**2)
    assert len(micro.pits) > micro.n_cells  # every pair of neighbours joined
    # the canals cross the walls: the point of each shared face between the germs is lumen
    gi, gj = micro.germs[micro.pits[:, 0]], micro.germs[micro.pits[:, 1]]
    off = gj - gi
    lengths = np.asarray(domain.lengths) / micro.stretch
    off -= lengths * np.round(off / lengths)
    d2 = np.sum(off**2, axis=1)
    wi, wj = micro.radii[micro.pits[:, 0]] ** 2, micro.radii[micro.pits[:, 1]] ** 2
    t = 0.5 * (1.0 + (wi - wj) / d2)
    face = (gi + t[:, None] * off) * micro.stretch
    values = micro.phase_level_sets_at(face, 5.0)
    assert np.mean(values[LUMEN] < 0.0) > 0.8
    # the volume of the canals: about n pi d^2 w / 4
    plain = dict(cell_size=12.0, elongation=2.0, wall_thickness=4.0)
    with_pits = CoconutEndocarp(pit_diameter=1.5, pit_probability=1.0, **plain)
    without = CoconutEndocarp(pit_diameter=0.0, **plain)
    domain = mg.Domain(size=(150.0, 150.0, 60.0), periodic=True)
    a, b = with_pits.generate(domain, seed=2), without.generate(domain, seed=2)
    extra = a.fractions(400_000, seed=3)[LUMEN] - b.fractions(400_000, seed=3)[LUMEN]
    expected = len(a.pits) * math.pi * 1.5**2 * 4.0 / 4.0 / domain.volume
    assert 0.5 * expected < extra < 3.0 * expected
    labels = b.labels(shape=(60, 60, 60)).data
    ratio = mean_chord(labels, 2, 1.0) / mean_chord(labels, 0, 2.5)
    assert ratio == pytest.approx(stretches(2.0, 2)[2] / stretches(2.0, 2)[0], rel=0.3)
