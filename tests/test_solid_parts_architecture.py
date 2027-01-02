"""Parts of oriented walls and struts: their law against exact laminates and bounds, their
sensitivities against finite differences, their designs against solid ones and proved bounds, and
the walls drawn from them."""

import json

import numpy as np
import pytest
from scipy import ndimage
from scipy.stats import special_ortho_group

from morphogen.cli import main
from morphogen.config import ConfigError
from morphogen.optimization.multigrid import brick_stiffness
from morphogen.optimization.solid_parts.architecture import (
    ArchitectedDesign,
    ArchitectedOptimization,
    Architecture,
    _Bricks,
)
from morphogen.optimization.solid_parts.drawing import (
    _Drawing,
    _Phases,
    _widths,
    draw,
    matched_frames,
)
from morphogen.optimization.solid_parts.optimizer import SolidPartOptimization
from morphogen.optimization.solid_parts.part import SolidPart
from morphogen.optimization.solid_parts.run import build_solid_part_design, load_solid_part_config

E, NU = 70.0, 0.33
K, G = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))


def beam(shape=(24, 8, 4), size=(3.0, 1.0, 0.5), **options):
    """Held at its left end, and pulled down at the middle of the other."""
    long, high, thick = size
    return SolidPart(size, shape, [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "box": [[long, 0.25 * high, 0], [long, 0.75 * high, thick]],
         "value": [0, -1.0, 0]},
    ], young=1.0, poisson=0.3, density=1.0, **options)  # fmt: skip


# -- the law --------------------------------------------------------------------------------------


def test_walls_of_one_family_are_a_laminate_and_equal_ones_reach_the_bulk_bound():
    walls = Architecture("walls", E, NU)
    one = np.array([[1.0 - 2e-9, 1e-9, 1e-9]])
    c = walls.stiffness([0.3], one, np.eye(3)[None])[0]
    flat = 0.3 * E / (1 - NU**2)
    assert c[1, 1] == pytest.approx(flat) and c[1, 2] == pytest.approx(NU * flat)
    assert c[3, 3] == pytest.approx(0.3 * G) and c[0, 0] < 1e-6 and c[4, 4] < 1e-6
    turn = special_ortho_group.rvs(3, random_state=2)[None]
    for f in (0.1, 0.5, 0.9):  # Hashin and Shtrikman
        c = walls.stiffness([f], np.full((1, 3), 1 / 3), turn)[0]
        bulk = 1.0 / np.linalg.solve(c, [1.0, 1, 1, 0, 0, 0])[:3].sum()
        assert bulk == pytest.approx(4 * G * K * f / (4 * G + 3 * K * (1 - f)))


@pytest.mark.parametrize("kind", ["walls", "struts"])
def test_the_law_is_symmetric_solid_when_full_and_its_slope_right(kind):
    a = Architecture(kind, E, NU)
    frames, shares = special_ortho_group.rvs(3, size=2, random_state=3), [[0.5, 0.3, 0.2]] * 2
    c, slope = a.stiffness([0.37, 0.8], shares, frames, slope=True)
    assert c == pytest.approx(c.transpose(0, 2, 1)) and np.linalg.eigvalsh(c).min() > 0
    h = 1e-6
    up, down = (a.stiffness(np.array([0.37, 0.8]) + s * h, shares, frames) for s in (1, -1))
    assert slope == pytest.approx((up - down) / (2 * h), rel=1e-6, abs=1e-5)
    assert a.stiffness([1.0], shares[:1], frames[:1])[0] == pytest.approx(a.solid)
    # no stiffer than its share of the solid: what the proved bounds rest on
    for one, f in zip(c, (0.37, 0.8), strict=True):
        assert np.linalg.eigvalsh(f * a.solid - one).min() > -1e-9 * E


@pytest.mark.parametrize("kind", ["walls", "struts"])
def test_no_turned_frame_beats_the_fitted_one_under_a_single_load(kind):
    a = Architecture(kind, E, NU)
    stress = np.random.default_rng(0).normal(size=(4, 6))
    moments = np.einsum("ei,ej->eij", stress, stress)
    _, _, energy = a.fitted(moments, np.full((4, 3), 1 / 3), np.tile(np.eye(3), (4, 1, 1)))
    for r in special_ortho_group.rvs(3, size=150, random_state=5):
        other = a._shares(moments, np.tile(r, (4, 1, 1)), None, 30)[1]
        assert np.all(energy <= other * (1 + 1e-6))


@pytest.mark.parametrize("unit", [1e-3, 1.0, 1e6])  # of the modulus
def test_the_shares_of_struts_are_as_the_stresses_along_them(unit):
    """Their energy, the sum of s²/(m E) along them and that of the shears, which no share
    changes, is the least where the shares are as the stresses s."""
    stress = np.array([[3.0, -2, 1, 1, 0.5, 0.5], [1.0, 2, 4, -0.5, 0, 1], [-5.0, 1, 1, 0, 2, 1]])
    a = Architecture("struts", E * unit, NU)
    moments, frames = stress[:, :, None] * stress[:, None, :], np.tile(np.eye(3), (3, 1, 1))
    shares, energy = a._shares(moments, frames, None, 300)
    along = np.abs(stress[:, :3])
    assert shares == pytest.approx(along / along.sum(axis=1, keepdims=True), abs=1e-4)
    sheared = np.sum(stress[:, 3:] ** 2, axis=1) / (0.02 * G)
    assert energy * unit == pytest.approx(along.sum(axis=1) ** 2 / E + sheared, rel=1e-6)


def test_the_matrices_of_the_voxels_are_those_of_the_solid():
    part = beam((3, 4, 2))
    a = Architecture("walls", part.young, part.poisson)
    matrices, _ = _Bricks(part).matrices(np.tile(a.solid, (part.n_elements, 1, 1)))
    assert matrices[5] == pytest.approx(brick_stiffness(part.spacing, part.poisson, part.young))
    # and the multigrid takes them one by one as it takes factors
    scale = np.linspace(0.2, 1.0, part.n_elements)
    x = np.random.default_rng(1).normal(size=(part.n_nodes, 3))
    x[part.held] = 0.0
    first = part.stiffness.update(scale).product(x)
    own = part.stiffness.update(scale[:, None, None] * matrices)
    assert own.product(x) == pytest.approx(first)
    b = np.where(part.held, 0.0, x)
    assert own.solve(b, tolerance=1e-10) == pytest.approx(
        part.stiffness.update(scale).solve(b, tolerance=1e-10), rel=1e-6, abs=1e-6)  # fmt: skip


def test_the_sensitivities_are_those_of_finite_differences():
    rng = np.random.default_rng(3)
    part = SolidPart((5, 3, 3), (5, 3, 3), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "mass", "box": [[5, 0, 0], [5, 1, 3]], "value": 2.0, "at": [6, 0, 1]},
    ], young=100.0, poisson=0.3, density=0.05, cases={
        "push": [{"type": "traction", "plane": {"z": "max"}, "value": [0.1, 0, -0.2]}],
        "weight": [{"type": "gravity", "value": [0, 1.0, -3.0]}],
    })  # fmt: skip
    o = ArchitectedOptimization(part, "mass", limits={"frequency": 0.1}, modes=2)
    shares = rng.dirichlet(np.ones(3), size=part.n_elements)
    frames = special_ortho_group.rvs(3, size=part.n_elements, random_state=4)
    rho, d = 0.1 + 0.8 * rng.random(part.n_elements), rng.normal(size=part.n_elements)
    d[part.solid.ravel()] = 0.0

    def responses(density):
        return o.solve_with(density, shares, frames, None, (1e-12, 1e-12))[1]

    out, h = responses(rho), 1e-5
    up, down = responses(rho + h * d), responses(rho - h * d)
    for key in ("compliances", "eigenvalues"):
        assert out[key][1] @ d == pytest.approx((up[key][0] - down[key][0]) / (2 * h), rel=1e-5)


# -- the designs ----------------------------------------------------------------------------------


def test_walls_are_stiffer_than_solid_members_and_no_stiffer_than_the_bound():
    part, limits = beam(), {"volume_fraction": 0.3}
    walls = ArchitectedOptimization(part, limits=limits, iterations=60).run()
    bound = walls.certify(tolerance=0.02)
    solid = SolidPartOptimization(part, limits=limits, filter_radius=0.19, iterations=60).run()
    assert walls.fraction == pytest.approx(0.3, abs=2e-3) and walls.excess < 2e-3
    assert bound.value < walls.value < 0.95 * solid.value
    assert walls.distance == pytest.approx(walls.value / bound.value - 1.0)
    data = walls.summary()
    assert data["optimization"]["architecture"] == "walls" and data["objective"] == walls.value
    assert set(walls.fields()) == {"density", "share"}
    struts = ArchitectedOptimization(part, limits=limits, architecture="struts",
                                     iterations=60).run()  # fmt: skip
    assert walls.value < struts.value


def test_the_walls_of_several_cases_come_to_rest_near_the_limit_of_each():
    end = [[40, 5, 5], [40, 15, 15]]
    part = SolidPart((40, 20, 20), (12, 8, 8), [{"type": "fixed", "plane": {"x": "min"}}],
                         young=68900, poisson=0.33, density=2.7e-9, cases={
        "down": [{"type": "force", "box": end, "value": [0, 0, -1000.0]}],
        "side": [{"type": "force", "box": end, "value": [0, 1000.0, 0]}],
        "pull": [{"type": "force", "box": end, "value": [3000.0, 0, 0]}],
    })  # fmt: skip
    limits = dict.fromkeys(part.case_names, 65.0)
    design = ArchitectedOptimization(part, "mass", limits={"compliance": limits},
                                     symmetry="yz", iterations=90).run()  # fmt: skip
    assert design.converged and design.excess < 1e-3
    assert design.compliances == pytest.approx(limits, rel=0.05)
    bound = design.certify(iterations=30)
    assert bound.value < design.mass < 1.12 * bound.value


@pytest.mark.parametrize("limits, options, message", [
    ({"volume_fraction": 0.3}, {"architecture": "foam"}, "walls, struts"),
    ({"volume_fraction": 0.3, "stress": 1.0}, {}, "no stress with an architecture"),
])  # fmt: skip
def test_architectures_refused(limits, options, message):
    with pytest.raises(ValueError, match=message):
        ArchitectedOptimization(beam((6, 4, 1)), limits=limits, **options)


# -- the drawing ----------------------------------------------------------------------------------


def test_the_families_of_neighbours_are_put_in_the_same_order():
    rng = np.random.default_rng(2)
    shape = (6, 5, 3)
    angle = np.linspace(0, 1.2, 6)[:, None, None] * np.ones(shape)
    frames = np.zeros((*shape, 3, 3))
    frames[..., 0, 0], frames[..., 1, 0] = np.cos(angle), np.sin(angle)
    frames[..., 0, 1], frames[..., 1, 1] = -np.sin(angle), np.cos(angle)
    frames[..., 2, 2] = 1.0
    shares = np.tile([0.5, 0.3, 0.2], (*shape, 1))
    mixed, some = frames.copy(), shares.copy()
    for at in np.ndindex(shape):
        order = rng.permutation(3)
        mixed[at] = frames[at][:, order] * rng.choice([-1, 1], 3)
        some[at] = shares[at][order]
    m, r = matched_frames(some, mixed, np.ones(shape))
    first = m[0, 0, 0].argsort()[::-1]
    assert m[..., first] == pytest.approx(shares)
    same = np.einsum("...ai,...ai->...i", r[..., first], frames)
    assert same == pytest.approx(np.broadcast_to(same[0, 0, 0], same.shape))
    assert np.abs(same) == pytest.approx(np.ones_like(same))


def test_the_phases_of_parallel_walls_are_a_plane_wave():
    n = np.array([0.6, 0.0, 0.8])
    shape = (8, 4, 6)
    solver = _Phases((0.5, 0.5, 0.4), np.tile(n, (*shape, 1)), np.ones(shape), np.full(shape, 2.0))
    field = solver.solve()
    slope = np.stack(np.gradient(field, 0.5, 0.5, 0.4), axis=-1)
    assert slope == pytest.approx(np.broadcast_to(n / 2.0, slope.shape), abs=1e-4)


@pytest.mark.parametrize("kind", ["walls", "struts"])
def test_the_walls_and_the_struts_have_the_density_of_their_voxel(kind):
    shares = np.array([[0.5, 0.3, 0.2], [0.98, 0.01, 0.01], [1 / 3, 1 / 3, 1 / 3]])
    density = np.array([0.3, 0.1, 0.7])
    x = (np.arange(120) + 0.5) / 120 - 0.5
    near = np.abs(np.stack(np.meshgrid(x, x, x, indexing="ij")))
    for w, rho in zip(_widths(kind, density, shares), density, strict=True):
        inside = [near[i] < 0.5 * w[i] for i in range(3)]
        if kind == "struts":
            inside = [(near[(i + 1) % 3] < 0.5 * w[i]) & (near[(i + 2) % 3] < 0.5 * w[i])
                      for i in range(3)]  # fmt: skip
        assert np.any(inside, axis=0).mean() == pytest.approx(rho, abs=0.02)
    assert np.all(_widths(kind, np.array([0.0, 1.0]), shares[:2]) == [[0.0] * 3, [1.0] * 3])


def uniform(density, allowed=0.7, size=(12, 6, 6)):
    """A box pulled along x, of walls of normal y and of one density."""
    part = SolidPart(size, size, [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"x": "max"}, "value": [1.0, 0, 0]},
    ], young=1.0, poisson=0.3, density=1.0)  # fmt: skip
    o = ArchitectedOptimization(part, limits={"volume_fraction": allowed})
    frames = np.tile(np.eye(3)[:, [1, 0, 2]], (*part.shape, 1, 1))
    shares = np.tile([1.0 - 2e-6, 1e-6, 1e-6], (*part.shape, 1))
    return ArchitectedDesign(o, np.where(part.solid, 1.0, density), shares, frames, None)


def test_uniform_walls_are_drawn_at_their_density_and_thickness():
    design = uniform(0.3)
    drawn = draw(design, cell=3.0, thickness=0.8, refine=4)
    assert drawn.part.shape == (48, 24, 24) and drawn.excess <= 0.0 and drawn.joins
    section = drawn.layout[24]
    assert np.all(section == section[:, :1])  # walls of normal y
    edges = np.flatnonzero(np.diff(np.pad(section[:, 0].astype(int), 1)))
    widths = np.diff(edges)[::2] / 4
    assert len(widths) in (2, 3) and widths.min() >= 0.75
    with pytest.raises(ValueError, match="thickness"):
        draw(design, cell=1.0, thickness=2.0)


def test_a_drawing_in_pieces_takes_more_material_also_under_a_mass_allowed(caplog):
    """Walls of a share of 0.1 and 7.5 apart (three cells) are thinner than half of 2: they come
    with densities 1.34 times larger."""
    size, options = (12, 16, 4), {"cell": 2.5, "thickness": 2.0, "gap": 0.5, "refine": 2}
    design = uniform(0.1, 0.5, size)
    drawing = _Drawing(design, 2.5, design.part.refined(2), 2.0, 0.5)
    assert not drawing.layout(1.0)[:-2].any() and drawing.layout(1.45)[:-2].any()
    drawn = draw(design, **options)
    assert drawn.joins and drawn.excess <= 0.0 and 0.1 < drawn.layout[10].mean() < 0.5
    with pytest.raises(RuntimeError, match="walls drawn do not join the loads"):
        draw(uniform(0.02, 0.5, size), **options)
    assert draw(uniform(0.02, 0.5, size), polish=2, **options).joins
    assert "the polish starts from their pieces" in caplog.text


def test_a_mass_allowed_is_used_to_meet_the_other_limits():
    """Walls of 0.40 of the part vibrate at 1.60 mHz, those of 0.55 at 2.44 mHz."""
    design = uniform(0.3, 0.7, (12, 12, 4))
    limits = {"volume_fraction": 0.55, "frequency": 2.3e-3}
    drawn = draw(design, cell=4.0, thickness=1.0, refine=2, limits=limits)
    assert drawn.excess <= 0.0 and 0.5 < drawn.fraction


def test_what_is_full_stays_full_where_the_walls_are_close():
    design = uniform(1.0)
    drawing = _Drawing(design, 2.5, design.part.refined(2), 2.0, 2.0)
    drawing.periods = [np.full_like(p, 0.5) for p in drawing.periods]  # of half a voxel
    assert drawing.layout(1.0).all() and drawing.lost == 0.0


@pytest.mark.parametrize("shares", [(0.5, 0.35, 0.15), (0.6, 0.35, 0.05)])
def test_struts_of_unlike_shares_have_the_least_thickness_on_both_sides(shares):
    """Their sections: where the planes across an axis cut them, between the struts of these
    planes."""
    size = (16, 16, 16)
    part = SolidPart(size, size, [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"x": "max"}, "value": [1.0, 0, 0]},
    ], young=1.0, poisson=0.3)  # fmt: skip
    o = ArchitectedOptimization(part, limits={"volume_fraction": 0.9}, architecture="struts")
    design = ArchitectedDesign(o, np.where(part.solid, 1.0, 0.2), np.tile(shares, (*size, 1)),
                               np.tile(np.eye(3), (*size, 1, 1)), None)  # fmt: skip
    layout = _Drawing(design, 4.0, part.refined(4), 1.0, 1.0).layout(1.0)
    found = 0
    for axis in range(3):
        for plane in np.moveaxis(layout, axis, 0)[4:-4]:
            for place in ndimage.find_objects(ndimage.label(plane)[0]):
                sides = [s.stop - s.start for s in place]
                cut = any(s.start == 0 or s.stop == 64 for s in place)
                if not cut and max(sides) < 14:  # a section, whole, of one strut
                    assert min(sides) >= 4
                    found += 1
    assert found > 200


def test_a_family_left_out_does_not_fill_the_gaps_between_its_walls():
    """Walls of 2 and 7.5 apart, 0.27 of the part, also beside the loaded face, where the periods
    of the two families without material are shorter than the gap."""
    design = uniform(0.1, 0.5, (12, 16, 4))
    layout = _Drawing(design, 2.5, design.part.refined(2), 2.0, 2.0).layout(1.45)
    assert np.all(np.abs(layout[:20].mean(axis=(1, 2)) - 2.0 / 7.5) < 0.05)


@pytest.mark.parametrize("skins", [False, True])
def test_a_light_core_is_drawn_alike_between_solid_skins_and_between_free_faces(skins):
    """Two families at 45 degrees, each of the share f = 1 - √(1 - 0.2): walls of the least
    thickness, 0.5, are 0.5 / f apart."""
    size = (30, 6, 20)
    layers = [{"type": "solid", "box": [[0, 0, z], [30, 6, z + 1]]} for z in (0, 19)]
    part = SolidPart(size, size, [
        {"type": "fixed", "plane": {"y": "min"}},
        {"type": "force", "plane": {"y": "max"}, "value": [0, 0, -1.0]},
    ], young=1.0, poisson=0.3, zones=layers if skins else ())  # fmt: skip
    o = ArchitectedOptimization(part, limits={"volume_fraction": 0.9})
    half = np.sqrt(0.5)
    turned = np.array([[half, 0, -half], [0, 1, 0], [half, 0, half]])
    design = ArchitectedDesign(o, np.where(part.solid, 1.0, 0.2),
                               np.tile([0.5, 1e-6, 0.5], (*size, 1)),
                               np.tile(turned, (*size, 1, 1)), None)  # fmt: skip
    drawing = _Drawing(design, 4.0, part.refined(2), 0.5, 0.5)
    core = np.zeros(drawing.fine.shape, dtype=bool)
    core[16:-16, 2:-4, 4:-4] = True
    assert drawing.layout(1.0)[core].mean() == pytest.approx(0.2, rel=0.15)
    own = core[drawing.fine.inside]
    apart = [
        np.median(drawing.periods[i][own]) for i in range(3) if drawing.shares[own, i].mean() > 0.01
    ]
    assert apart == pytest.approx([0.5 / (1.0 - np.sqrt(0.8))] * 2, rel=0.1)


def test_a_web_that_bends_is_one_wall_from_end_to_end():
    part = SolidPart((24, 12, 4), (24, 12, 4), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"x": "max"}, "value": [1.0, 0, 0]},
    ], young=1.0, poisson=0.3)  # fmt: skip
    o = ArchitectedOptimization(part, limits={"volume_fraction": 0.5})
    x, y, _ = np.moveaxis(part.centres(), -1, 0)
    slope = 0.25 * np.cos(x / 5.0)
    away = np.abs(y - 6.0 - 1.25 * np.sin(x / 5.0))
    density = np.where(part.solid, 1.0, np.where(away < 2.0 + 0.06 * x, 0.2, 0.0))
    normal = np.stack([-slope, np.ones_like(slope), 0 * slope], -1) / np.hypot(1, slope)[..., None]
    along = np.stack([normal[..., 1], -normal[..., 0], 0 * slope], -1)
    frames = np.stack([normal, along, np.broadcast_to([0, 0, 1.0], normal.shape)], -1)
    shares = np.tile([1.0 - 2e-3, 1e-3, 1e-3], (*part.shape, 1))
    rng = np.random.default_rng(4)
    for at in np.ndindex(part.shape):  # families without names nor signs
        order = rng.permutation(3)
        frames[at] = frames[at][:, order] * rng.choice([-1, 1], 3)
        shares[at] = shares[at][order]
    design = ArchitectedDesign(o, density, shares, frames, None)
    layout = _Drawing(design, 3.0, part.refined(4), 0.8, 0.8).layout(1.0)
    middles = []
    for section in layout[8:-8, :, 8]:
        edges = np.flatnonzero(np.diff(np.pad(section.astype(int), 1)))
        assert len(edges) == 2  # one wall
        middles.append(edges.mean() / 4)
    assert np.abs(np.diff(middles)).max() <= 0.25  # that goes on: a voxel at most
    line = 6.0 + 1.25 * np.sin((np.arange(8, 88) + 0.5) / 20.0)
    assert np.abs(np.array(middles) - line).max() < 0.8


def test_a_part_drawn_without_a_polish_is_reported_and_refined():
    drawn = draw(uniform(0.3), cell=3.0, thickness=1.0, refine=1)
    summary = drawn.summary()
    assert summary["objective"] == drawn.value and summary["fraction"] == drawn.fraction
    assert summary["iterations"] == 0 and "before_projection" not in summary
    finer, start = drawn.optimization.finer(drawn, 2, reach=1.0, iterations=4)
    there = drawn.layout.repeat(2, 0).repeat(2, 1).repeat(2, 2)[finer.free]
    assert start[there].min() > 0.5 > start[~there].max()  # the walls, smoothed
    again = finer.run(start=start)
    assert again.joins and again.summary()["before_projection"]["fraction"] > 0.0


SPEC = {
    "size": [24, 12, 6],
    "grid": [12, 6, 3],
    "young": 68900,
    "poisson": 0.33,
    "density": 2.7e-9,
    "conditions": [{"type": "fixed", "plane": {"x": "min"}}],
    "cases": {"down": [{"type": "force", "box": [[24, 4, 0], [24, 8, 6]], "value": [0, 0, -100]}]},
    "objective": "mass",
    "limits": {"compliance": 7.0, "stress": 300},
    "symmetry": "y",
    "bound": {"iterations": 20},
    "architecture": {"cell": 4.0, "thickness": 1.0, "refine": 2, "polish": 12, "iterations": 25},
}


def test_an_architecture_designed_drawn_and_optimized_again(tmp_path, capsys):
    text = json.dumps({"solid_part_design": SPEC, "outputs": {"name": "b", "image": ["npz"]}})
    (tmp_path / "b.json").write_text(text, encoding="utf-8")
    assert main(["optimize", str(tmp_path / "b.json"), "-o", str(tmp_path / "out")]) == 0
    assert "oriented walls" in capsys.readouterr().out
    data = json.loads((tmp_path / "out" / "solid_part_design.json").read_text(encoding="utf-8"))
    first = data["architecture"]
    assert first["grid"] == [12, 6, 3] and data["part"]["grid"] == [24, 12, 6]
    assert first["bound"]["value"] <= first["mass"]  # (that of the first grid, not of the second)
    assert data["excess"] <= 0.0 and data["joins"] and data["stresses"]["down"] <= 300
    assert data["compliances"]["down"] <= 7.0 and "body" not in data
    for name in ("b_layout.npz", "b_architecture_density.npz", "b_architecture_share.npz"):
        assert (tmp_path / "out" / name).stat().st_size > 0


def test_an_architecture_drawn_as_it_is(tmp_path, capsys):
    drawing = {**SPEC["architecture"], "polish": 0}
    spec = {**SPEC, "limits": {"compliance": 7.0}, "architecture": drawing}
    text = json.dumps({"solid_part_design": spec, "outputs": {"directory": "out"}})
    (tmp_path / "b.json").write_text(text, encoding="utf-8")
    assert main(["optimize", str(tmp_path / "b.json")]) == 0, capsys.readouterr().err
    data = json.loads((tmp_path / "out" / "solid_part_design.json").read_text(encoding="utf-8"))
    assert data["iterations"] == 0 and data["excess"] <= 0.0 and data["joins"]
    assert data["part"]["grid"] == [24, 12, 6] and data["architecture"]["grid"] == [12, 6, 3]


@pytest.mark.parametrize("change, message", [
    ({"architecture": {"cell": 4.0}}, "thickness"),
    ({"architecture": {"cell": 4.0, "thickness": 1.0, "polish": 0}}, "its polish"),
    ({"architecture": {"cell": 4.0, "thickness": 1.0, "kind": "foam"}}, "walls, struts"),
])  # fmt: skip
def test_configurations_refused(change, message, tmp_path):
    with pytest.raises(ConfigError, match=message):
        build_solid_part_design(load_solid_part_config({"solid_part_design": {**SPEC, **change}},
                                                     base_dir=tmp_path))  # fmt: skip
