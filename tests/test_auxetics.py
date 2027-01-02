"""Auxetic structures (morphogen.models.auxetics): the closed forms of their mechanisms
against the periodic frames of beams of their cells (low density), their kinematic ratios
against the periods of their cells along the mechanism, their fractions against voxels, and
the finite elements of a sheet at finite density."""

import dataclasses
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization.networks import frame_stiffness, network_frame
from morphogen.models import model_from_config
from morphogen.models.auxetics import (
    AuxeticLattice,
    PerforatedAuxetic,
    RotatingUnits,
    arrowhead_parameters,
    chiral_lattice,
    double_arrowhead,
    double_arrowhead_3d,
    hinge_stiffness,
    reentrant_honeycomb,
    reentrant_lattice_3d,
    rotating_units,
)
from morphogen.models.shapes import CellGraph, ShapeTable, capsule, ellipse, polygon
from morphogen.models.swelling import gibson_ashby


def frame_constants(model):
    """The compliance of the frame of a cell of the model."""
    micro = model.generate(model.cell_domain(1), seed=0)
    return np.linalg.inv(frame_stiffness(micro.frame()).stiffness)


def poisson(s, i, j):
    return -s[i, j] / s[i, i]


# -- closed forms ---------------------------------------------------------------------------


def test_reentrant_closed_forms():
    """Reciprocity, the flexure limit of Gibson and Ashby (as the honeycomb of the swelling
    keels writes it, its walls h along its first axis) and the kinematic ratios."""
    for angle in (-30.0, -10.0, 25.0):
        f = reentrant_honeycomb(angle, 1.5, 0.05)
        assert f["nu12"] / f["E1"] == pytest.approx(f["nu21"] / f["E2"], rel=1e-12)
        flex = reentrant_honeycomb(angle, 1.5, 0.05, stretching=False)
        ga = gibson_ashby(1.5, angle, 0.05)  # the keels: walls h along u, E_u along h
        assert flex["E2"] == pytest.approx(ga["E_u"], rel=1e-12)
        assert flex["E1"] == pytest.approx(ga["E_v"], rel=1e-12)
        assert flex["nu21"] == pytest.approx(ga["nu_uv"], rel=1e-12)
        assert flex["nu12"] == pytest.approx(flex["nu12_kinematic"], rel=1e-12)
        assert flex["G12"] == pytest.approx(ga["G_uv"], rel=1e-12)
    # hinging softens the normal compliance alone: the ratios of flexure are kept
    soft = reentrant_honeycomb(-30.0, 2.0, 0.05, hinging=1e-5, stretching=False)
    assert soft["nu12"] == pytest.approx(-1.0, rel=1e-12)
    assert soft["E1"] < reentrant_honeycomb(-30.0, 2.0, 0.05, stretching=False)["E1"]
    with pytest.raises(ValueError, match="sin"):
        reentrant_honeycomb(-60.0, 0.5, 0.05)


def test_kinematic_ratios_are_those_of_the_periods():
    """The ratios of the mechanisms against central differences of the periods of the cells
    at fixed ribs: re-entrant, double arrowhead and rotating rectangles (closed forms), and
    the isotropic contraction of the chiral lattices as their ligaments wind."""
    model = AuxeticLattice(cell="re_entrant", angle=-20.0, length_ratio=1.5, thickness=0.05)
    assert model.theory()["nu12_kinematic"] == pytest.approx(
        reentrant_honeycomb(-20.0, 1.5, 0.05)["nu12_kinematic"], rel=1e-6
    )
    arrow = AuxeticLattice(cell="double_arrowhead", angle=55.0, length_ratio=0.8)
    closed = double_arrowhead(55.0, 0.8)
    assert arrow.theory()["nu12_kinematic"] == pytest.approx(closed["nu12_kinematic"], rel=1e-6)
    assert arrow.period[1] == pytest.approx(closed["period_2"], rel=1e-12)
    for cell in ("tetrachiral", "hexachiral", "trichiral", "anti_tetrachiral", "anti_trichiral"):
        lattice = AuxeticLattice(cell=cell, node_radius=0.2, thickness=0.05, wrap=20.0)
        assert lattice.theory()["nu12_kinematic"] == pytest.approx(-1.0, abs=1e-6)
        wound = AuxeticLattice(cell=cell, node_radius=0.2, thickness=0.05, wrap=40.0)
        assert np.all(wound.period < lattice.period)  # the ligaments wind: it contracts
    rect = RotatingUnits(unit="rectangles", aspect=0.6, opening=30.0)
    assert rect.theory()["nu12_kinematic"] == pytest.approx(
        -1.0 / (rect.kinematic_rates()[0] / rect.kinematic_rates()[1]), rel=1e-6
    )
    for unit in ("squares", "triangles"):
        assert rotating_units(unit, 50.0)["nu12_kinematic"] == pytest.approx(-1.0, abs=1e-6)


# -- frames of thin ribs: the closed forms --------------------------------------------------


@pytest.mark.parametrize("angle", [-30.0, -15.0, 20.0])
def test_reentrant_frame_is_masters_and_evans(angle):
    """The frame of Euler-Bernoulli beams is the model of flexure and stretching of Masters
    and Evans (1996), exactly."""
    model = AuxeticLattice(cell="re_entrant", angle=angle, length_ratio=2.0, thickness=0.02)
    s = frame_constants(model)
    th = model.theory()
    assert 1.0 / s[0, 0] == pytest.approx(th["E1"], rel=1e-5)
    assert 1.0 / s[1, 1] == pytest.approx(th["E2"], rel=1e-5)
    assert poisson(s, 0, 1) == pytest.approx(th["nu12"], rel=1e-5)
    assert poisson(s, 1, 0) == pytest.approx(th["nu21"], rel=1e-5)


def test_arrowhead_stars_and_missing_rib_frames():
    """Thin ribs bend along the mechanism of the double arrowhead: its kinematic ratio; the
    stars and the missing rib have other soft modes than the paths of their parameters."""
    for angle in (45.0, 70.0):
        model = AuxeticLattice(cell="double_arrowhead", angle=angle, thickness=0.004)
        s = frame_constants(model)
        assert poisson(s, 0, 1) == pytest.approx(double_arrowhead(angle)["nu12_kinematic"],
                                                  rel=2e-3)  # fmt: skip
    sharp = frame_constants(AuxeticLattice(cell="star_4", angle=10.0, thickness=0.005))
    blunt = frame_constants(AuxeticLattice(cell="star_4", angle=40.0, thickness=0.005))
    assert poisson(sharp, 0, 1) == pytest.approx(-0.78, abs=0.01) and poisson(blunt, 0, 1) > 0
    rib = frame_constants(AuxeticLattice(cell="missing_rib", angle=20.0, thickness=0.005))
    assert poisson(rib, 0, 1) == pytest.approx(-0.6, abs=2e-3)
    assert AuxeticLattice(cell="star_4", angle=10.0).theory()["nu12_kinematic"] == pytest.approx(
        -1.0, abs=1e-6
    )


def test_arrowheads_with_flat_tips():
    """Flats at the tips and the feet: the period of a drawing, the ribs of a cell, the ratios
    along the mechanism and those of the frames of thin ribs."""
    # the cell of Lv et al. (2027): flats of 9 and 8 mm, half spans of 9, 10.34 and 41.37 high
    drawn = arrowhead_parameters(9.0, 10.34, 31.03)
    for cell, legs in (("double_arrowhead", 1), ("double_arrowhead_3d", 2)):
        model = AuxeticLattice(cell=cell, thickness=0.2, tip_flat=9.0, foot_flat=8.0, **drawn)
        assert model.period[:legs] == pytest.approx(35.0) and model.period[-1] == pytest.approx(
            31.03
        )
        length = 2 * (math.hypot(9.0, 10.34) + math.hypot(9.0, 41.37)) + 17.0
        assert model._cell().graph.material_length() == pytest.approx(legs * length)
        closed = double_arrowhead(drawn["angle"], drawn["length_ratio"], 17.0 / drawn["rib_length"])
        ratio = -(9.0 / 10.34) * (9.0 / 41.37) * 35.0 / 18.0
        assert closed["nu12_kinematic"] == pytest.approx(ratio)
        assert closed["nu21_kinematic"] == pytest.approx(1.0 / ratio)
        th = model.theory()
        axis = "nu12_kinematic" if legs == 1 else "nu13_kinematic"
        assert th[axis] == pytest.approx(ratio, rel=1e-6)
        s = frame_constants(model)
        assert poisson(s, 0, legs) == pytest.approx(ratio, rel=3e-3)
        assert poisson(s, legs, 0) == pytest.approx(1.0 / ratio, rel=2e-2)
    # the flats bend with the ribs: a cell softer than that of pointed tips
    stiff = AuxeticLattice(cell="double_arrowhead", thickness=0.2, **drawn)
    soft = AuxeticLattice(
        cell="double_arrowhead", thickness=0.2, tip_flat=9.0, foot_flat=8.0, **drawn
    )
    loads = [model.period[0] / frame_constants(model)[1, 1] for model in (stiff, soft)]
    assert 0.3 * loads[0] < loads[1] < loads[0]  # per chevron
    coarse = dataclasses.replace(soft, thickness=2.0)
    micro = coarse.generate(coarse.cell_domain(1, thickness=1.0), seed=0)
    image = micro.voxelize(grid=micro.domain.grid(shape=(700, 620, 1)))
    assert image.data.mean() == pytest.approx(coarse.cell_fraction(), rel=0.01)
    with pytest.raises(ValueError, match="arrowhead cells only"):
        AuxeticLattice(cell="star_4", tip_flat=0.1)
    with pytest.raises(ValueError, match="at least 0"):
        AuxeticLattice(cell="double_arrowhead", foot_flat=-0.1)
    with pytest.raises(ValueError, match="positive lengths"):
        arrowhead_parameters(0.0, 1.0, 1.0)


def test_chiral_frames_against_the_rigid_node_model():
    """Hexachiral and anti-tetrachiral: -1 and the moduli of bending ligaments; the
    tetrachiral lattice shears under a stress along its axes and its ratio vanishes; the
    trichiral ratio is positive, the anti-trichiral one changes sign with the nodes."""
    t, r = 0.01, 0.15
    for cell in ("hexachiral", "anti_tetrachiral", "tetrachiral"):
        model = AuxeticLattice(cell=cell, node_radius=r, thickness=t)
        s = frame_constants(model)
        closed = chiral_lattice(cell, 1.0, r, t)
        assert 1.0 / s[0, 0] == pytest.approx(closed["E1"], rel=5e-3)
        assert poisson(s, 0, 1) == pytest.approx(closed["nu12"], abs=6e-3)
    tetra = frame_constants(AuxeticLattice(cell="tetrachiral", node_radius=r, thickness=t))
    assert abs(tetra[0, 2]) > 0.1 * tetra[0, 0]  # the coupling of the stretch and the shear
    tri = frame_constants(AuxeticLattice(cell="trichiral", node_radius=r, thickness=t))
    assert poisson(tri, 0, 1) > 0.5
    long = frame_constants(AuxeticLattice(cell="anti_trichiral", node_radius=0.15, thickness=t))
    short = frame_constants(AuxeticLattice(cell="anti_trichiral", node_radius=0.3, thickness=t))
    assert poisson(long, 0, 1) > 0 > poisson(short, 0, 1)


@pytest.mark.parametrize("unit", ["squares", "rectangles", "rhombi", "triangles"])
def test_rotating_units_frames(unit):
    """Rigid units and short necks: the kinematic ratio and the moduli of hinges of
    stiffness E w^2 / 12 (Grima and Evans), within the length of the necks."""
    model = RotatingUnits(unit=unit, opening=35.0, hinge_width=0.01)
    s = frame_constants(model)
    th = model.theory()
    assert poisson(s, 0, 1) == pytest.approx(th["nu12"], rel=0.02)
    assert 1.0 / s[0, 0] == pytest.approx(th["E1"], rel=0.02)
    assert 1.0 / s[1, 1] == pytest.approx(th["E2"], rel=0.02)
    squares = rotating_units("squares", 35.0, hinge_stiffness=hinge_stiffness(0.01))
    k = hinge_stiffness(0.01)
    assert squares["E1"] == pytest.approx(8.0 * k / (1.0 - math.sin(math.radians(35.0))),
                                          rel=1e-6)  # fmt: skip


def test_lattices_of_space():
    """The re-entrant lattice of space against its closed forms; the double arrowhead of
    space tends to its kinematic ratios as its struts thin."""
    model = AuxeticLattice(cell="re_entrant_3d", angle=-15.0, thickness=0.02)
    s = frame_constants(model)
    closed = reentrant_lattice_3d(-15.0, 2.0, 0.01)
    assert 1.0 / s[0, 0] == pytest.approx(closed["E1"], rel=0.01)
    assert 1.0 / s[2, 2] == pytest.approx(closed["E3"], rel=0.01)
    assert poisson(s, 0, 1) == pytest.approx(-1.0, abs=0.01)
    assert poisson(s, 0, 2) == pytest.approx(closed["nu13"], rel=0.01)
    assert poisson(s, 2, 0) == pytest.approx(closed["nu31"], rel=0.01)
    arrow = AuxeticLattice(cell="double_arrowhead_3d", angle=60.0, thickness=0.005)
    s = frame_constants(arrow)
    kin = double_arrowhead_3d(60.0)
    assert poisson(s, 0, 2) == pytest.approx(kin["nu13_kinematic"], rel=0.01)
    assert poisson(s, 2, 0) == pytest.approx(kin["nu31_kinematic"], rel=0.02)
    assert arrow.theory()["nu13_kinematic"] == pytest.approx(kin["nu13_kinematic"], rel=1e-6)
    chiral = frame_constants(AuxeticLattice(cell="chiral_3d", node_radius=0.2, thickness=0.01))
    assert abs(poisson(chiral, 0, 1)) < 1e-3  # a free stress twists it: no lateral strain


# -- realizations --------------------------------------------------------------------------


def test_fractions_of_the_realizations():
    """Thin ribs take their first-order fraction (to the overlaps of their joints, of order
    t^2); the units and hinges, and the holes, their exact areas (random points)."""
    for t in (0.01, 0.02):
        lattice = AuxeticLattice(cell="re_entrant", angle=-25.0, thickness=t)
        assert lattice.cell_fraction() == pytest.approx(
            lattice.theory()["volume_fraction_first_order"], rel=2.0 * t
        )
    units = RotatingUnits(unit="triangles", opening=50.0, hinge_width=0.04)
    assert units.cell_fraction() == pytest.approx(units.theory()["volume_fraction"], rel=5e-3)
    for pattern, extra in (("ellipses", {"aspect": 3.0}), ("peanuts", {"shape": 0.35}),
                           ("slits", {})):  # fmt: skip
        sheet = PerforatedAuxetic(pattern=pattern, porosity=0.2, **extra)
        assert 1.0 - sheet.cell_fraction() == pytest.approx(sheet.hole_fraction, rel=0.01)
    slots = PerforatedAuxetic(pattern="slots", ligament=0.1, slit_width=0.04)
    assert 1.0 - slots.cell_fraction(400_000) == pytest.approx(
        slots.theory()["porosity_first_order"], rel=0.05
    )


def test_periodic_windows_and_round_trips():
    """A periodic domain of whole cells, refused otherwise; a window of the lattice is the
    same lattice; the frame of a realization is that of its cell (network_frame)."""
    model = AuxeticLattice(cell="hexachiral", node_radius=0.25, thickness=0.05)
    domain = model.cell_domain((2, 1), thickness=0.1)
    micro = model.generate(domain, seed=1)
    window = model.generate(mg.Domain(domain.size, periodic=False), seed=1)
    grid = domain.grid(shape=(96, 84, 1))
    assert np.array_equal(micro.voxelize(grid=grid).data, window.voxelize(grid=grid).data)
    with pytest.raises(ValueError, match="whole cells"):
        model.generate(mg.Domain((1.0, 1.0, 0.1), periodic=True))
    back = mg.models.Microstructure.from_dict(micro.to_dict())
    assert np.array_equal(back.voxelize(grid=grid).data, micro.voxelize(grid=grid).data)
    a = frame_stiffness(network_frame(micro)).stiffness
    np.testing.assert_allclose(a, frame_stiffness(micro.frame()).stiffness, rtol=1e-12)
    with pytest.raises(ValueError, match="frame"):
        PerforatedAuxetic().generate(PerforatedAuxetic().cell_domain(1)).frame()
    cfg = model_from_config({"type": "rotating_units", "unit": "rhombi", "opening": 40.0})
    assert cfg.theory()["nu12_kinematic"] < 0


def test_validation():
    with pytest.raises(ValueError, match="cell"):
        AuxeticLattice(cell="nope")
    with pytest.raises(ValueError, match="sin"):
        AuxeticLattice(cell="re_entrant", angle=-70.0, length_ratio=0.5)
    with pytest.raises(ValueError, match="wrap"):
        AuxeticLattice(cell="re_entrant", wrap=10.0)
    with pytest.raises(ValueError, match="length_ratio"):
        AuxeticLattice(cell="star_4", angle=10.0, length_ratio=0.5)
    with pytest.raises(ValueError, match="hinges touch"):
        RotatingUnits(opening=2.0, hinge_width=0.1)
    with pytest.raises(ValueError, match="holes touch"):
        PerforatedAuxetic(pattern="ellipses", porosity=0.5, aspect=8.0)


def test_shapes_against_their_distances():
    """The kernels of the shapes: exact distances of a capsule, a polygon and an ellipse
    (on its axes), in a periodic cell."""
    shapes = [capsule((1.0, 1.0), (3.0, 1.0), 0.2), polygon([(1.0, 2.5), (2.0, 2.5), (2.0, 3.5)])]
    table = ShapeTable.of(2, (4.0, 4.0), shapes)
    pts = np.array([[2.0, 1.5], [0.5, 1.0], [1.8, 2.7], [4.5, 1.0]])
    values = table.evaluate(pts, 10.0)
    assert values[0] == pytest.approx(0.3) and values[1] == pytest.approx(0.3)
    assert values[2] < 0 and values[3] == pytest.approx(0.3)  # an image of the capsule
    hole = ShapeTable.of(2, (4.0, 4.0), [ellipse((2.0, 2.0), 1.0, 0.5)], matrix=True)
    assert hole.evaluate(np.array([[3.5, 2.0], [2.0, 2.75]]), 10.0) == pytest.approx([-0.5, -0.25])
    graph = CellGraph.of((1.0, 1.0), [[(0.5, 0.5), (1.5, 0.5)], [(0.5, 0.5), (0.5, 1.5)]], 0.1)
    assert len(graph.nodes) == 1 and len(graph.edges) == 2 and np.all(graph.lengths() == 1.0)


def test_finite_density_against_finite_elements():
    """The re-entrant honeycomb at t / l = 0.1 meshed in its plane (six-node triangles,
    plane strain of a solid of Poisson's ratio 0): its ratios are those of the frame of its
    beams within a few hundredths, the frame of rigid joints overestimating its compliance
    at the joints."""
    from morphogen.homogenization import Material
    from morphogen.homogenization.apparent import stiffness_tensor
    from morphogen.homogenization.plane import PlaneElasticProblem
    from morphogen.mesh.conforming import has_mmg
    from morphogen.mesh.triangles import section_mesh

    if not has_mmg():
        pytest.skip("needs the mmg2d mesher")
    model = AuxeticLattice(cell="re_entrant", angle=-30.0, length_ratio=2.0, thickness=0.1)
    micro = model.generate(model.cell_domain(1, thickness=0.1), seed=0)
    mesh = section_mesh(micro, size=0.03, phases="solid", order=2)
    c, _ = stiffness_tensor(PlaneElasticProblem(mesh, {1: Material(young=1.0, poisson=0.0)},
                                                "periodic", plane="strain"))  # fmt: skip
    s = np.linalg.inv(c[np.ix_([0, 1, 5], [0, 1, 5])])
    frame = frame_constants(model)
    assert poisson(s, 0, 1) == pytest.approx(poisson(frame, 0, 1), abs=0.05)
    assert poisson(s, 0, 1) < -0.8


# -- the cells of columns (§520) ------------------------------------------------------------


def test_links_of_another_length():
    """Ribs h and links of two lengths: the closed forms at their mean length (the inclined ribs
    carry the same loads), against the frame of the cell."""
    model = AuxeticLattice(angle=25.0, length_ratio=1.8, link_ratio=0.7, thickness=0.01)
    assert model.period[1] == pytest.approx(1.8 + 0.7 + 2.0 * math.sin(math.radians(25.0)))
    s, closed = frame_constants(model), model.theory()
    assert 1.0 / s[0, 0] == pytest.approx(closed["E1"], rel=2e-3)
    assert 1.0 / s[1, 1] == pytest.approx(closed["E2"], rel=2e-3)
    assert poisson(s, 0, 1) == pytest.approx(closed["nu12"], rel=2e-3)
    assert poisson(s, 1, 0) == pytest.approx(closed["nu21"], rel=2e-3)
    assert "G12" not in closed and "G12" in AuxeticLattice().theory()


def test_columns_of_convex_and_re_entrant_cells_have_no_poisson_s_ratio():
    """One column widens as much as the other narrows: zero ratios but for the stretch of the
    ribs, and the modulus along the columns of the convex and the re-entrant cells alone (their
    inclined ribs bend alike)."""
    angle, ratio = 25.0, 1.6
    model = AuxeticLattice(cell="re_entrant_hybrid", angle=angle, length_ratio=ratio,
                           link_ratio=0.9, thickness=0.01)  # fmt: skip
    assert model.theory()["nu12_kinematic"] == 0.0
    c = math.cos(math.radians(angle))
    assert model.period == pytest.approx([2.0 * c, 2.0 * (ratio + 0.9)])
    s = frame_constants(model)
    assert abs(poisson(s, 0, 1)) < 1e-3 and abs(poisson(s, 1, 0)) < 1e-3
    alone = [reentrant_honeycomb(sign * angle, ratio, 0.01) for sign in (1.0, -1.0)]
    # the same force bends each column: E1 over the width of a column is theirs
    width = [ratio + sign * math.sin(math.radians(angle)) for sign in (1.0, -1.0)]
    forces = [one["E1"] * w for one, w in zip(alone, width, strict=True)]
    assert forces[0] == pytest.approx(forces[1], rel=2e-3)
    assert 1.0 / s[0, 0] * 0.5 * model.period[1] == pytest.approx(2.0 * forces[0], rel=5e-3)
    # the mirrored cell is the same lattice
    other = dataclasses.replace(model, angle=-angle)
    assert frame_constants(other) == pytest.approx(s, rel=1e-9, abs=1e-9 * s.max())


def test_the_stiffener_of_the_re_entrant_cell():
    """Straight, the rib between the two vertices of a cell holds its mechanism: the ribs stretch, a
    modulus in t / l, not in its cube. Inclined, it lets the ribs h tilt: the ratio of this
    mechanism, (1 - skew²) times that of the re-entrant cell, against the frame of thin ribs."""
    shape = {"angle": -25.0, "length_ratio": 1.6, "link_ratio": 1.9}
    plain = reentrant_honeycomb(-25.0, 1.75)["nu12_kinematic"]
    for skew in (0.2, 0.5):
        model = AuxeticLattice(cell="re_entrant_stiffened", skew=skew, thickness=0.002, **shape)
        theory = model.theory()
        assert theory["nu12_kinematic"] == pytest.approx((1.0 - skew**2) * plain, rel=1e-12)
        s = frame_constants(model)
        assert poisson(s, 0, 1) == pytest.approx(theory["nu12_kinematic"], rel=5e-3)
        assert poisson(s, 1, 0) == pytest.approx(theory["nu21_kinematic"], rel=5e-3)
    period = [2.0 * math.cos(math.radians(25.0)),
              2.0 * (1.6 + 1.9 - 2.0 * math.sin(math.radians(25.0)))]  # fmt: skip
    assert model.period == pytest.approx(period)
    held = [
        AuxeticLattice(cell="re_entrant_stiffened", thickness=t, **shape) for t in (0.01, 0.005)
    ]
    moduli = [1.0 / frame_constants(one)[0, 0] for one in held]
    assert moduli[0] / moduli[1] == pytest.approx(2.0, rel=0.02)
    assert "nu12_kinematic" not in held[0].theory() and not held[0].kinematic_rates().any()
    for cell in ("re_entrant_hybrid", "re_entrant_stiffened"):
        thin = AuxeticLattice(cell=cell, thickness=0.02)
        assert thin.cell_fraction() == pytest.approx(thin.first_order_fraction(), rel=0.05)


def test_validation_of_the_columns():
    for bad, match in (({"cell": "star_4", "link_ratio": 1.0}, "link_ratio"),
                       ({"link_ratio": 0.5, "angle": -30.0}, "link_ratio"),
                       ({"cell": "re_entrant_hybrid", "angle": 50.0}, "apart"),
                       ({"cell": "re_entrant_stiffened", "angle": 0.0}, "not 0"),
                       ({"cell": "re_entrant_stiffened", "skew": 1.0}, "skew"),
                       ({"skew": 0.1}, "skew")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            AuxeticLattice(**bad)
