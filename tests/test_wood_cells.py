"""Wood cells (``wood_cells``): the exact fractions of the lumens, of the layers and of
the middle lamella, the relative density of balsa fibres (Malek and Gibson 2017), the
axial stiffness of the laminate walls against the FFT solver and its fall with the
microfibril angle (Fratzl and Weinkamer 2007; Eder et al. 2013), the orientations of the
labels, and the round trips of the models."""

import json
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization import Material, homogenize
from morphogen.models import Microstructure, model_from_config
from morphogen.models.wood import (
    LUMEN,
    MIDDLE_LAMELLA,
    S1,
    S2,
    S3,
    VESSEL,
    WoodCells,
    cell_wall_materials,
    laminate_axial_modulus,
    wall_layer,
)
from morphogen.orientations import euler_to_matrix

WALLS = {"middle_lamella": 0.1, "s1_thickness": 0.05, "s2_thickness": 0.2, "s3_thickness": 0.05}

#: configurations of the generic round trips (as in test_models_base), on a cube of 8
CONFIGS = {
    "files": {"cell_size": [2.0, 1.6], **WALLS, "ray_fraction": 0.2},
    "hexagons": {"arrangement": "hexagonal", "cell_size": 2.0, **WALLS, "mfa": 25.0},
    "rings": {"cell_size": [2.0, 1.6], **WALLS, "ring_width": 6.0, "latewood_size": 0.7},
    "balsa": {"arrangement": "hexagonal", "cell_size": [1.8, 1.6], **WALLS, "ray_fraction": 0.25,
              "ray_cells": 2, "ray_stacking": "staggered", "vessel_fraction": 0.0767,
              "vessel_size": 2.5},
}  # fmt: skip


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_config_and_json_round_trips(name, periodic):
    model = model_from_config({"type": "wood_cells", **CONFIGS[name]})
    assert model_from_config(model.to_config()) == model
    assert json.loads(json.dumps(model.to_config())) == model.to_config()
    for p in type(model).parameters():
        assert {"name", "kind", "default", "required", "unit", "doc"} <= set(p) and p["doc"]
    micro = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3)
    data = json.loads(json.dumps(micro.to_dict()))
    back = Microstructure.from_dict(data)
    assert back.model == model and back.seed == micro.seed
    a, b = micro.voxelize(shape=24), back.voxelize(shape=24)
    assert np.array_equal(a.data, b.data)
    assert a.metadata["model"]["type"] == "wood_cells" and a.metadata["phases"]
    assert np.array_equal(micro.labels(shape=24).data, back.labels(shape=24).data)
    assert np.allclose(micro.orientations, back.orientations)
    # same seed, same realization
    again = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3).voxelize(shape=24)
    assert np.array_equal(again.data, a.data)


@pytest.mark.parametrize("periodic", [True, False])
def test_points_agree_with_voxels(periodic):
    """Labels, phases, contains and the functions of the phases at points are those of
    the images (the same exact geometry)."""
    domain = mg.Domain(size=(10.0, 12.8, 4.0), periodic=periodic)  # two whole vessels
    micro = model_from_config({"type": "wood_cells", **CONFIGS["balsa"]}).generate(domain, seed=7)
    grid = domain.grid(shape=(80, 104, 32))
    phases, labels = micro.voxelize(grid=grid), micro.labels(grid=grid)
    assert np.array_equal(micro.cell_phases[labels.data], phases.data)
    assert set(np.unique(phases.data)) == set(micro.implicit_phases())
    pts = grid.center_points()
    pick = np.random.default_rng(0).choice(len(pts), 30000, replace=False)
    pts, ph, lab = pts[pick], phases.data.ravel()[pick], labels.data.ravel()[pick]
    assert np.array_equal(micro.phases_at(pts), ph)
    assert np.array_equal(micro.labels_at(pts), lab)
    assert np.array_equal(micro.contains(pts), ph == MIDDLE_LAMELLA)
    functions = micro.phase_level_sets_at(pts)
    for k, f in functions.items():
        assert np.array_equal(f < 0, ph == k), k
        grid_f = micro.phase_level_set(k, grid=grid).data.ravel()[pick]
        np.testing.assert_allclose(grid_f, f, atol=1e-5)
    np.testing.assert_array_equal(micro.level_set_at(pts), functions[MIDDLE_LAMELLA])


def _rectangle_fractions(a_r, a_t, depths):
    """The fractions of the layers of rectangles, by hand: ``A(r) = (a_R - 2r)(a_T - 2r)``."""
    r = np.concatenate([[0.0], np.cumsum(depths)])
    area = (a_r - 2 * r) * (a_t - 2 * r) / (a_r * a_t)
    rings = np.append(-np.diff(area), area[-1])
    return dict(zip((MIDDLE_LAMELLA, S1, S2, S3, LUMEN), rings, strict=True))


def test_layer_fractions_are_exact():
    """The fractions of the layers (inner parallel polygons) against the closed forms of
    rectangles and regular hexagons, and those of realizations: exact in a periodic box
    of whole cells, and against the points of a uniform sample (rings, rays, vessels)."""
    depths = [0.05, 0.05, 0.2, 0.05]
    rect = WoodCells(cell_size=[2.0, 1.6], **WALLS)
    expected = _rectangle_fractions(2.0, 1.6, depths)
    theory = rect.theory()
    for k, v in expected.items():
        assert theory[f"volume_fraction_{k}"] == pytest.approx(v, abs=1e-14)
    assert theory["relative_density"] == pytest.approx(1 - (1 - 0.7 / 2.0) * (1 - 0.7 / 1.6))
    # regular hexagons d between flat walls: A(r) = A (1 - 2r/d)^2
    hexa = WoodCells(arrangement="hexagonal", cell_size=2.0, **WALLS)
    r = np.concatenate([[0.0], np.cumsum(depths)])
    area = (1 - r) ** 2
    rings = np.append(-np.diff(area), area[-1])
    for k, v in zip((MIDDLE_LAMELLA, S1, S2, S3, LUMEN), rings, strict=True):
        assert hexa.theory()[f"volume_fraction_{k}"] == pytest.approx(v, abs=1e-14)
    # realizations in periodic boxes of whole cells: the fractions of the theory, exactly
    for model, size in ((rect, (8.0, 8.0, 2.0)), (hexa, (8.0, 4 * math.sqrt(3.0), 2.0))):
        micro = model.generate(mg.Domain(size=size), seed=1)
        exact = micro.phase_fractions()
        for k, v in exact.items():
            assert v == pytest.approx(model.theory()[f"volume_fraction_{k}"], abs=1e-12)
    # rings, rays and vessels: the exact fractions against points drawn at random
    rng = np.random.default_rng(1)
    for name, periodic in (("rings", True), ("balsa", True), ("balsa", False)):
        params = {**CONFIGS[name], "ray_fraction": 0.125} if name == "rings" else CONFIGS[name]
        domain = mg.Domain(size=(16.0, 12.8, 4.0), periodic=periodic)
        micro = model_from_config({"type": "wood_cells", **params}).generate(domain, seed=2)
        exact = micro.phase_fractions()
        assert sum(exact.values()) == pytest.approx(1.0, abs=1e-9)
        n = 400_000
        pts = domain.lower + rng.random((n, 3)) * domain.lengths
        found = np.bincount(micro.phases_at(pts), minlength=6) / n
        for k, v in exact.items():
            sigma = math.sqrt(max(v * (1 - v), 1e-12) / n)
            assert abs(found[k] - v) < 4.5 * sigma, (name, periodic, k, found[k], v)
        if name == "balsa":
            assert exact[VESSEL] > 0 and micro.n_vessels and micro.n_ray_cells


def test_relative_density_of_balsa_fibres():
    """Malek and Gibson (2017, Table 6): hexagonal fibres whose lumens are regular hexagons
    of side l (the free length of their walls) with double walls t = 0.9 um; the relative
    density ``1 - (l / (l + t / sqrt(3)))^2``, rounded as printed."""
    t = 0.9
    # the layers of Malek and Gibson (2017, Table 3) scaled to the half wall t / 2
    layers = np.array([0.13, 0.16, 1.09, 0.12]) * (0.5 * t / 1.5)
    table6 = {3: 0.27, 4: 0.22, 6: 0.15, 8: 0.12, 10: 0.10, 20: 0.05, 30: 0.03}
    for side, printed in table6.items():
        model = WoodCells(
            arrangement="hexagonal",
            cell_size=math.sqrt(3.0) * side + t,  # between flat walls, mid-wall
            middle_lamella=2 * layers[0],
            s1_thickness=layers[1],
            s2_thickness=layers[2],
            s3_thickness=layers[3],
        )
        rho = model.theory()["relative_density"]
        assert rho == pytest.approx(1 - (side / (side + t / math.sqrt(3.0))) ** 2, rel=1e-12)
        assert abs(rho - printed) <= 0.005, (side, rho, printed)
    # one realization: its exact density
    micro = model.generate(mg.Domain(size=(2 * model.cell_sizes[0], 2 * model.cell_sizes[1], 1)))
    assert 1 - micro.phase_fractions()[LUMEN] == pytest.approx(rho, rel=1e-12)


def _axial_fft(micro, shape, materials):
    """The axial Young's modulus (along z) of a realization by the FFT solver, its labels
    and their orientations turning the layers."""
    image = micro.voxelize(shape=shape)
    labels = micro.labels(grid=image.grid())
    res = homogenize(image, materials, properties=["stiffness"], grains=labels,
                     orientations=micro.orientations)  # fmt: skip
    fractions = {k: float(np.mean(image.data == k)) for k in micro.implicit_phases()}
    return res["stiffness.periodic"]["E3"], fractions


def test_axial_modulus_fft_against_laminate_theory():
    """Square cells aligned with the voxels, each layer whole voxels thick (one cell in a
    periodic box, the walls t/d = 0.2): the FFT solver against the laminate theory of the
    walls (sharp: the exact fractions are those of the voxels, only the junctions of the
    walls differ); isotropic walls give phi E exactly; hexagons on voxels converge to it
    (the staircase of their inclined layers)."""
    materials = cell_wall_materials()
    n = 60
    h = 1.0 / n
    layers = {"middle_lamella": 2 * h, "s1_thickness": h, "s2_thickness": 3 * h,
              "s3_thickness": h}  # fmt: skip
    for mfa in (0.0, 30.0):
        model = WoodCells(cell_size=1.0, file_shift=0.0, mfa=mfa, **layers)
        micro = model.generate(mg.Domain(size=(1.0, 1.0, 2 * h)), seed=1)
        e_fft, fractions = _axial_fft(micro, (n, n, 2), materials)
        exact = micro.phase_fractions()
        assert all(fractions[k] == pytest.approx(v, abs=1e-12) for k, v in exact.items())
        closed = micro.axial_modulus(materials)
        assert closed == pytest.approx(model.axial_modulus(materials), rel=1e-12)
        assert e_fft == pytest.approx(closed, rel=0.015 if mfa else 0.002), (mfa, e_fft, closed)
    # hexagons, isotropic walls: E_L = phi E, whatever the layers and their orientations
    iso = Material(young=10.0, poisson=0.3)
    model = WoodCells(arrangement="hexagonal", cell_size=1.0, mfa=25.0, **layers)
    micro = model.generate(mg.Domain(size=(1.0, math.sqrt(3.0), 2 * h)), seed=1)
    shape = (n, round(math.sqrt(3.0) * n), 2)
    mats = {LUMEN: materials[LUMEN], **dict.fromkeys((MIDDLE_LAMELLA, S1, S2, S3), iso)}
    e_iso, fractions = _axial_fft(micro, shape, mats)
    assert e_iso == pytest.approx(10.0 * (1.0 - fractions[LUMEN]), rel=1e-9)
    # hexagons, layered walls: within the staircase of their inclined layers
    e_fft, fractions = _axial_fft(micro, shape, materials)
    closed = laminate_axial_modulus(fractions, materials, model.layer_angles)
    assert e_fft == pytest.approx(closed, rel=0.04)
    assert closed == pytest.approx(micro.axial_modulus(materials), rel=0.002)


def test_axial_modulus_against_microfibril_angle():
    """The closed form of the default spruce earlywood (relative density 0.24) against the
    MFA: a steep monotonic fall. A documented comparison (theory notes), loose bounds:
    with the dry layers of Malek and Gibson (2017) it falls about fivefold from 5 to 50
    degrees; with their transverse and shear moduli softened (wet matrix) about tenfold, as
    the spruce of Fratzl and Weinkamer (2007, Fig. 28: about 14 down to about 1 GPa); an
    isolated fibre free to twist is softer than the walls of a tissue at intermediate
    angles (Eder et al. 2013, Fig. 2: single fibres against wood strips)."""
    dry = cell_wall_materials()
    wet = {**dry, MIDDLE_LAMELLA: Material(young=3.0, poisson=0.4)}
    for phase, axial in ((S1, 43.74), (S2, 59.52), (S3, 54.49)):
        wet[phase] = wall_layer(axial, 3.0, 1.0, 0.205, 0.4)
    angles = np.arange(0.0, 51.0, 5.0)
    rho = WoodCells().theory()["relative_density"]
    assert rho == pytest.approx(0.238, abs=0.001)
    curves = {}
    for name, mats in (("dry", dry), ("wet", wet)):
        for twist in ("restrained", "free"):
            curves[name, twist] = np.array(
                [WoodCells(mfa=a).axial_modulus(mats, twist=twist) for a in angles]
            )
    for curve in curves.values():
        assert np.all(np.diff(curve) < 0)  # steeper fibrils, softer wood
    dry_r, wet_r = curves["dry", "restrained"], curves["wet", "restrained"]
    assert 4.0 < dry_r[1] / dry_r[-1] < 6.0
    assert 9.0 < wet_r[1] / wet_r[-1] < 14.0
    assert 9.0 < wet_r[1] < 14.0 and 0.7 < wet_r[-1] < 1.4  # GPa, spruce: about 14 and 1
    # restrained walls (tissue) stiffer than free fibres in between, alike at 0 degrees
    for name in ("dry", "wet"):
        assert curves[name, "free"][0] == pytest.approx(curves[name, "restrained"][0])
        assert np.all(curves[name, "free"][1:] < curves[name, "restrained"][1:])
    # single wet fibres per wall area (Eder et al. 2013: 20-38 GPa at 5-10, 1-5 at 40-45)
    fibre = curves["wet", "free"] / rho
    assert 20.0 < fibre[2] < 40.0 and 1.0 < fibre[9] < 5.0


@pytest.mark.slow
def test_axial_modulus_fft_against_the_angle():
    """The FFT solver follows the laminate theory over the angles (square cells, the
    walls t/d = 0.1, 120 voxels across a cell)."""
    materials = cell_wall_materials()
    n = 120
    h = 1.0 / n
    layers = {"middle_lamella": 2 * h, "s1_thickness": h, "s2_thickness": 3 * h,
              "s3_thickness": h}  # fmt: skip
    for mfa in (10.0, 20.0, 40.0, 50.0):
        model = WoodCells(cell_size=1.0, file_shift=0.0, mfa=mfa, **layers)
        micro = model.generate(mg.Domain(size=(1.0, 1.0, 2 * h)), seed=1)
        e_fft, _ = _axial_fft(micro, (n, n, 2), materials)
        assert e_fft == pytest.approx(micro.axial_modulus(materials), rel=0.005)


def _frames(micro):
    """The frames of the labels from their Bunge angles (rows: the axes of the material)."""
    return euler_to_matrix(micro.orientations)


@pytest.mark.parametrize("periodic", [True, False])
def test_label_orientations(periodic):
    """Each layer label turns its material so that the fibrils lie in the plane of its
    wall at the asked angle to the cell axis, towards the direction in which the face turns
    around the cell (right-handed helices for positive angles); the middle lamella has its
    axis along the normal; across a double wall the two halves are mirrored."""
    params = {**CONFIGS["balsa"], "mfa": 25.0, "s1_angle": -70.0, "s3_angle": 80.0}
    model = model_from_config({"type": "wood_cells", **params})
    micro = model.generate(mg.Domain(size=(10.0, 12.8, 4.0), periodic=periodic), seed=4)
    g = _frames(micro)
    np.testing.assert_allclose(g, micro.frames, atol=1e-9)
    e = np.eye(3)
    n_cells = micro.n_cells
    cells, phases, normals = micro.label_cells, micro.cell_phases, micro.face_normals
    # the cell axis of each label: the grain (z) for the fibres, radial (x) for the rays
    axis = np.where((cells >= n_cells)[:, None], e[0], e[2])
    angles = {S1: -70.0, S2: 25.0, S3: 80.0}
    for phase, mu in angles.items():
        sel = phases == phase
        assert sel.sum() > 0
        f, n, a = g[sel, 2], normals[sel], axis[sel]
        np.testing.assert_allclose(np.einsum("ij,ij->i", f, n), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.einsum("ij,ij->i", f, a), math.cos(math.radians(mu)),
                                   atol=1e-12)  # fmt: skip
        turn = np.cross(a, n)  # the face turning around its cell
        np.testing.assert_allclose(np.einsum("ij,ij->i", f, turn), math.sin(math.radians(mu)),
                                   atol=1e-12)  # fmt: skip
        np.testing.assert_allclose(g[sel, 0], n, atol=1e-12)
        np.testing.assert_allclose(np.einsum("ij,ij->i", n, a), 0.0, atol=1e-12)
    middle = phases == MIDDLE_LAMELLA
    np.testing.assert_allclose(g[middle, 2], normals[middle], atol=1e-12)
    # the two halves of the double walls: points on either side of the midpoints of faces
    half = micro.walls[0]
    depth = half[0] + half[1] + 0.5 * half[2]  # the middle of the S2 layer
    pairs = []
    for polygon in micro.polygons:
        centre = polygon.mean(axis=0)
        if periodic or np.all(np.abs(centre - [5.0, 6.4]) < [3.5, 5.0]):
            side = np.roll(polygon, -1, axis=0) - polygon
            mids = polygon + 0.5 * side
            outward = np.column_stack([side[:, 1], -side[:, 0]])
            outward /= np.hypot(*outward.T)[:, None]
            for mid, nrm in zip(mids, outward, strict=True):
                for sign in (-1.0, 1.0):
                    p = mid + sign * depth * nrm
                    pairs.append([p[0], p[1], 1.0])
    labels = micro.labels_at(np.array(pairs)).reshape(-1, 2)
    inner, outer = labels[:, 0], labels[:, 1]
    both = (phases[inner] == S2) & (phases[outer] == S2)
    both &= (cells[inner] < n_cells) & (cells[outer] < n_cells) & (cells[inner] != cells[outer])
    assert both.sum() > 50
    fa, fb = g[inner[both], 2], g[outer[both], 2]
    na = normals[inner[both]]
    np.testing.assert_allclose(normals[outer[both]], -na, atol=1e-12)
    tangent = np.cross(e[2], na)
    np.testing.assert_allclose(fa[:, 2], fb[:, 2], atol=1e-12)  # same angle with the grain
    np.testing.assert_allclose(np.einsum("ij,ij->i", fa, tangent),
                               -np.einsum("ij,ij->i", fb, tangent), atol=1e-12)  # fmt: skip
    assert np.all(np.einsum("ij,ij->i", fa, tangent) > 0.4)  # mirrored, not equal


def test_rings_rays_and_vessels():
    """Latewood cells shorter radially with thicker S layers; ray bands over whole files
    with their cells along the radial axis; vessels outside the rays, not overlapping."""
    model = WoodCells(cell_size=[2.0, 1.6], **WALLS, ring_width=8.0, latewood_size=0.6,
                      latewood_wall=1.5, ray_fraction=0.2, vessel_fraction=0.05,
                      vessel_size=[2.4, 1.8])  # fmt: skip
    micro = model.generate(mg.Domain(size=(24.0, 16.0, 3.2)), seed=3)
    sizes = np.array([np.ptp(p[:, 0]) for p in micro.polygons])
    s2 = micro.walls[:, 2]
    assert sizes.max() == pytest.approx(2.0, rel=0.25) and sizes.min() < 1.4
    assert s2.max() == pytest.approx(1.5 * 0.2) and s2.min() == pytest.approx(0.2)
    assert np.all(micro.walls[:, 0] == 0.05)  # the middle lamella keeps its thickness
    # thick walls go with short cells (latewood)
    assert np.corrcoef(sizes, s2)[0, 1] < -0.8
    band = micro.bands[0]
    assert band["width"] == pytest.approx(1.6) and micro.n_ray_cells == 2 * band["rows"]
    assert band["rows"] * band["height"] == pytest.approx(3.2)
    v = micro.vessel_centres
    assert micro.n_vessels >= 2
    for band in micro.bands:  # each vessel between the end of a band and its next image
        u = np.mod(v[:, 1] - band["t0"], 16.0)
        assert np.all((u >= band["width"] + 0.9) & (u <= 16.0 - 0.9))
    off = v[:, None, :] - v[None, :, :]
    off -= np.array([24.0, 16.0]) * np.floor(off / np.array([24.0, 16.0]) + 0.5)
    scaled = (off[..., 0] / 1.2) ** 2 + (off[..., 1] / 0.9) ** 2
    assert np.all(scaled[~np.eye(len(v), dtype=bool)] >= 4.0)
    assert micro.phase_fractions()[VESSEL] == pytest.approx(
        micro.n_vessels * math.pi * 1.2 * 0.9 / (24.0 * 16.0), rel=1e-6
    )


def test_configuration_errors():
    with pytest.raises(ValueError, match="lumen remains"):
        WoodCells(cell_size=2.0, s2_thickness=1.0)
    with pytest.raises(ValueError, match="lumen remains"):
        WoodCells(cell_size=2.0, **WALLS, ring_width=8.0, latewood_size=0.3)
    with pytest.raises(ValueError, match="file_shift"):
        WoodCells(arrangement="hexagonal", file_shift=0.5)
    with pytest.raises(ValueError, match="arrangement"):
        WoodCells(arrangement="voronoi")
    with pytest.raises(ValueError, match="mfa"):
        WoodCells(mfa=95.0)
    with pytest.raises(ValueError, match="twice as wide"):
        WoodCells(cell_size=2.0, **WALLS, vessel_fraction=0.1, vessel_size=5.0).generate(
            mg.Domain.cube(8.0), seed=1
        )
    with pytest.raises(ValueError, match="higher than their walls"):
        WoodCells(cell_size=2.0, **WALLS, ray_fraction=0.2, ray_cells=3)
    with pytest.raises(ValueError, match="no rays"):
        WoodCells(cell_size=2.0, **WALLS, ray_fraction=0.2).axial_modulus(cell_wall_materials())
