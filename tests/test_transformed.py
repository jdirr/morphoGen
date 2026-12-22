"""Polycrystals transformed into finer units: the orientation relationships and their variants
(Kurdjumov-Sachs, Nishiyama-Wassermann, Burgers) against their definitions and the
disorientations of the literature; steels (pearlite colonies and their spacing, lath martensite
in packets of one close-packed plane, blocks of variant pairs, films; lower bainite and its
inclined carbides), titanium alloys (lamellae of the Burgers variants with the parent β between
them, bimodal and equiaxed fractions) and Widmanstätten plates (sideplates near the boundaries,
the intersecting families of octahedrites); the labels against the images, the functions of
the phases and the round trip of the geometry."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen import variants as V
from morphogen.homogenization.crystal import _rotations
from morphogen.orientations import euler_to_matrix


def _closest_variant(g_child, g_parent, transforms, lattice="cubic"):
    """The smallest disorientation (degrees) of a crystal from the variants of a parent."""
    ops = np.array(_rotations(lattice))
    best = 180.0
    for t in transforms:
        d = g_child @ (t @ g_parent).T
        c = np.max(0.5 * (np.einsum("kij,ji->k", ops, d) - 1.0))
        best = min(best, math.degrees(math.acos(min(1.0, max(-1.0, c)))))
    return best


def test_relationships_and_their_variants():
    """KS: 24 variants in four groups of six on the {111} of the austenite, pairs at 10.53°,
    the disorientations of Morito et al. (2003) from the first; NW: 12; Burgers: 12 in six
    groups of two; each variant takes its parent plane and direction onto those of the
    product."""
    T, planes = V.variants("KS")
    assert len(T) == 24 and np.allclose(np.linalg.det(T), 1.0)
    groups = V.plane_groups(planes)
    assert sorted(np.bincount(groups)) == [6, 6, 6, 6]
    assert np.allclose(np.abs(planes) * math.sqrt(3), 1.0)  # the {111}
    pairs = V.variant_pairs("KS")
    assert len(pairs) == 12
    for a, b in pairs:
        assert V.disorientation_angle("KS", a, b) == pytest.approx(10.53, abs=0.01)
    angles = sorted({round(V.disorientation_angle("KS", 0, j), 2) for j in range(24)})
    assert angles == [0.0, 10.53, 14.88, 20.61, 21.06, 47.11, 49.47, 50.51, 51.73, 57.21, 60.0]
    for name, count, group in (("NW", 12, [3, 3, 3, 3]), ("Burgers", 12, [2] * 6)):
        T, planes = V.variants(name)
        assert len(T) == count
        assert sorted(np.bincount(V.plane_groups(planes))) == group
    for name, (_, _, n_p, d_p, n_c, d_c) in V.RELATIONSHIPS.items():
        T = V.relationship(name)
        for v_p, v_c in ((n_p, n_c), (d_p, d_c)):
            u = T @ (np.asarray(v_p, float) / np.linalg.norm(v_p))
            np.testing.assert_allclose(u, np.asarray(v_c, float) / np.linalg.norm(v_c), atol=1e-12)


def test_pearlite_colonies_and_their_spacing():
    """A fully pearlitic steel: the fraction of cementite that of the colonies; along the
    normal of a colony, the cementite and ferrite alternate with the period of its spacing."""
    model = mg.models.Steel(grain_size=20.0, fractions={"pearlite": 1.0}, colony_size=8.0,
                            interlamellar_spacing=0.5, cementite_fraction=0.15)  # fmt: skip
    s = model.generate(mg.Domain.cube(40.0), seed=1)
    pts = np.random.default_rng(0).random((40_000, 3)) * 40.0
    phase = s.phase_at(pts)
    assert np.mean(phase == 2) == pytest.approx(0.15, abs=0.01)
    assert model.theory()["volume_fraction_cementite"] == pytest.approx(0.15)
    t = s.tables
    key = "c0_colony"
    c = 0
    owner = t[f"{key}_parent"][c]
    start = s.parents.germs[owner] + t[key][c]
    n = t[f"{key}_normal"][c]
    line = start + np.linspace(-0.6, 0.6, 2401)[:, None] * n
    ph = s.phase_at(line)
    switches = np.flatnonzero(np.diff(ph) != 0)
    gaps = np.diff(np.linspace(-0.6, 0.6, 2401)[switches])
    assert np.allclose(np.sort(gaps)[[0, -1]], [0.075, 0.425], atol=0.002)


def test_lath_martensite():
    """Lath martensite: every lath a KS variant of its prior grain within its scatter, the
    laths of a packet on one close-packed plane of the parent, normal to it; adjacent
    sub-blocks of a block the two variants of a pair; films of austenite at the fraction of
    their thickness over the width of the laths."""
    model = mg.models.Steel(grain_size=20.0, fractions={"martensite": 1.0}, packet_size=8.0,
                            block_width=2.0, sub_block_width=1.0, lath_width=0.25,
                            lath_spread=0.0, film_thickness=0.02)  # fmt: skip
    s = model.generate(mg.Domain.cube(30.0), seed=2)
    T, planes = V.variants("KS")
    groups = V.plane_groups(planes)
    rng = np.random.default_rng(1)
    pts = rng.random((3000, 3)) * 30.0
    labels = s.label_of(pts)
    parent = s.parents.cell_of(pts)
    g = euler_to_matrix(s.orientations[labels])
    lath = s.label_phase[labels] == 3
    # the crystal of the parent: that of the films (the austenite of the parent)
    film_g = euler_to_matrix(s.orientations[s.tables["c0_packet_film_label"]])
    gp = {int(s.tables["c0_packet_parent"][k]): film_g[k] for k in range(len(film_g))}
    for i in np.flatnonzero(lath)[:300]:
        assert (
            _closest_variant(g[i], gp[int(parent[i])], T) < 1e-4
        )  # (round-off of the Euler angles)
    # one close-packed plane per packet: the normal of the packet that of its variants
    edges_label = s.tables["c0_lath_label"]
    first, last = s.tables["c0_packet_first"], s.tables["c0_packet_last"]
    for k in range(min(len(first), 40)):
        own = edges_label[first[k] : last[k] + 1]
        gk = euler_to_matrix(s.orientations[own])
        p = int(s.tables["c0_packet_parent"][k])
        found = set()
        for x in gk:
            d = [np.linalg.norm(x - t @ gp[p]) for t in T]
            found.add(int(groups[int(np.argmin(d))]))
        assert len(found) == 1
        normal = s.tables["c0_packet_normal"][k]
        group_plane = planes[np.flatnonzero(groups == found.pop())[0]] @ gp[p]
        assert abs(abs(normal @ group_plane) - 1.0) < 1e-9
    film = np.mean(s.label_phase[labels] == 5)
    assert film == pytest.approx(0.02 / 0.25, abs=0.03)
    assert model.theory()["volume_fraction_austenite"] == pytest.approx(0.08)


def test_lower_bainite_and_its_carbides():
    """Lower bainite: laths of bainitic ferrite with carbides inclined at 60 degrees to their
    plane, at the fraction of their thickness over their spacing."""
    model = mg.models.Steel(grain_size=15.0, fractions={"bainite": 1.0}, bainite="lower",
                            sheaf_size=6.0, lath_width=0.4, carbide_spacing=0.3,
                            carbide_thickness=0.03)  # fmt: skip
    s = model.generate(mg.Domain.cube(20.0), seed=3)
    n = s.tables["c0_packet_normal"]
    m = s.tables["c0_packet_carbide_normal"]
    np.testing.assert_allclose(np.abs(np.einsum("ij,ij->i", n, m)), math.cos(math.radians(60)),
                               atol=1e-12)  # fmt: skip
    pts = np.random.default_rng(2).random((30_000, 3)) * 20.0
    phase = s.phase_at(pts)
    assert np.mean(phase == 2) == pytest.approx(0.1, abs=0.015)


def test_titanium_lamellae_of_the_burgers_variants():
    """Lamellar titanium: every α a Burgers variant of its prior β grain, its basal plane the
    plane of its lamellae; the β ribs of the orientation of the parent; their fraction the
    ribs over the period; bimodal and equiaxed fractions."""
    model = mg.models.Titanium(microstructure="lamellar", grain_size=60.0, colony_size=20.0,
                               alpha_thickness=1.5, beta_thickness=0.5)  # fmt: skip
    s = model.generate(mg.Domain.cube(80.0), seed=4)
    T, _ = V.variants("Burgers")
    t = s.tables
    for c in range(min(40, len(t["c0_colony"]))):
        g_beta = euler_to_matrix(s.orientations[t["c0_colony_label2"][c]])[0]
        g_alpha = euler_to_matrix(s.orientations[t["c0_colony_label"][c]])[0]
        assert _closest_variant(g_alpha, g_beta, T, "hexagonal") < 1e-4
        # the axis c of the α (its third axis, the third row of g) is the normal of its lamellae
        assert abs(abs(g_alpha[2] @ t["c0_colony_normal"][c]) - 1.0) < 1e-9
    pts = np.random.default_rng(3).random((40_000, 3)) * 80.0
    assert np.mean(s.phase_at(pts) == 2) == pytest.approx(0.25, abs=0.015)
    assert model.theory()["volume_fraction_beta"] == pytest.approx(0.25)
    # the scatter of the thicknesses is that of their law
    law = {"type": "gamma", "mean": 1.5, "std": 0.6}
    s = dataclasses.replace(model, alpha_thickness=law).generate(mg.Domain.cube(80.0), seed=4)
    period = s.tables["c0_colony_spacing"]
    assert len(period) > 100 and period.min() > 0.5
    assert (period.mean(), period.std()) == pytest.approx((2.0, 0.6), rel=0.15)
    bimodal = mg.models.Titanium(microstructure="bimodal", grain_size=15.0, colony_size=10.0,
                                 alpha_thickness=1.5, beta_thickness=0.5,
                                 primary_fraction=0.4)  # fmt: skip
    b = bimodal.generate(mg.Domain.cube(60.0), seed=5)
    assert np.mean(b.phase_at(pts * 0.75) == 2) == pytest.approx(0.6 * 0.25, abs=0.02)
    equiaxed = mg.models.Titanium(microstructure="equiaxed", grain_size=15.0, boundary_beta=0.4)
    e = equiaxed.generate(mg.Domain.cube(60.0), seed=6)
    beta = np.mean(e.phase_at(pts * 0.75) == 2)
    # to first order, the layer of beta: its thickness times the area of the boundaries
    cx = e.parents.cell_complex(whole=False)
    area, _ = cx.facet_vectors()
    s_v = np.linalg.norm(area[np.asarray(cx.facet_box) == 0], axis=1).sum() / 60.0**3
    assert beta == pytest.approx(0.4 * s_v, rel=0.1)


def test_widmanstatten_plates():
    """Sideplates within their growth length of the boundaries only, at the fraction of their
    thickness over their spacing there; the intersecting plates of an octahedrite on the four
    {111} of its parent, each family of a KS variant on its plane."""
    model = mg.models.Widmanstatten(pattern="sideplates", grain_size=100.0, growth_length=15.0,
                                    plate_thickness=2.0, spacing=8.0, colony_size=20.0)  # fmt: skip
    s = model.generate(mg.Domain.cube(150.0), seed=7)
    pts = np.random.default_rng(4).random((60_000, 3)) * 150.0
    phase = s.phase_at(pts)
    depth = s.parents.boundary_distance(pts, 20.0)
    assert np.all(phase[depth > 15.0 + 1e-9] == 0)
    near = depth < 15.0
    assert np.mean(phase[near] == 1) == pytest.approx(0.25, abs=0.02)
    octa = mg.models.Widmanstatten(pattern="intersecting", grain_size=400.0, plate_thickness=3.0,
                                   spacing=15.0)  # fmt: skip
    o = octa.generate(mg.Domain.cube(150.0), seed=8)
    assert len(o.tables["c0_family"]) == 4
    T, planes = V.variants("KS")
    gp = euler_to_matrix(o.orientations[o.tables["c0_matrix_label"]])
    labels = o.tables["c0_family_label"]
    for cell in range(o.parents.n_cells):
        for f, n in enumerate(o.tables["c0_family"]):
            g = euler_to_matrix(o.orientations[labels[cell, f]])[0]
            on = np.flatnonzero(np.abs(planes @ n) > 1 - 1e-9)
            assert _closest_variant(g, gp[cell], T[on]) < 1e-4
    union = np.mean(o.phase_at(pts) == 1)
    assert 0.2 * 4 > union > 1 - (1 - 0.2) ** 4 - 0.15  # four families, partly overlapping


def test_labels_images_functions_and_geometry():
    """The labels of the points those of the images; the functions of the phases of the
    signs of the voxels; the geometry back from its dictionary."""
    model = mg.models.Steel(grain_size=10.0, fractions={"ferrite": 0.5, "pearlite": 0.3,
                                                        "martensite": 0.2},
                            colony_size=4.0, packet_size=4.0, film_thickness=0.05,
                            allotriomorph_thickness=0.5)  # fmt: skip
    s = model.generate(mg.Domain.cube(20.0), seed=9)
    grid = mg.domain.Grid.for_domain(s.domain, shape=32)
    labels = s.labels(grid=grid).data
    assert np.array_equal(labels.ravel(), s.label_of(grid.center_points()).reshape(32, 32, 32)
                          .ravel())  # fmt: skip
    image = s.voxelize(grid=grid).data
    for k in s.implicit_phases():
        f = s.phase_level_set(k, grid=grid).data
        assert np.all((f < 0) == (image == k))
    back = mg.models.Microstructure.from_dict(s.to_dict())
    assert np.array_equal(back.labels(grid=grid).data, labels)
    with pytest.raises(ValueError, match="fractions"):
        mg.models.Steel(fractions={"ferrite": 0.5})
    with pytest.raises(ValueError, match="microstructure"):
        mg.models.Titanium(microstructure="globular")
