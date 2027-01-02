"""The mid-surfaces of thin walls (morphogen.dynamics.shells): their volume against that of the
solid, no cracks between the walls, the sheets of a sandwich, and the inputs of OpenRadioss
written from them; with the loading of a blast, on shells and on solid elements."""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pytest

from fake_openradioss import fake_installation
from morphogen import dynamics, io
from morphogen.domain import Domain
from morphogen.dynamics import BlastWave, ExplicitLoading, Pulse, sandwich_shells, shell_mesh
from morphogen.dynamics.results import KUHN
from morphogen.io import radioss
from morphogen.io.radioss import loaded_segments
from morphogen.mesh.tetra import TetMesh
from morphogen.models import AuxeticLattice, CrossedLattice, FoldedLattice
from morphogen.models.base import model_from_config
from test_radioss import _cards, _cube, _get, _ints, _reals

posix = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in runs by its shebang")
ALUMINIUM = {"young": 70e3, "poisson": 0.33, "density": 2.7e-9, "plasticity": {"yield": 95.0}}
MM = ("Mg", "mm", "s")


def _lattice(thickness=0.1, axis=0, **other):
    return AuxeticLattice(axis=axis, rib_length=5.0, thickness=thickness, **other)


def _fraction(micro, n=3_000_000):
    points = np.random.default_rng(0).random((n, 3)) * micro.domain.lengths
    return float(micro.contains(micro.domain.lower + points).mean())


def _free_edges(mesh):
    """The nodes of the edges that one element alone has."""
    pairs = np.stack([mesh.elements, np.roll(mesh.elements, -1, axis=1)], axis=-1).reshape(-1, 2)
    edges, count = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
    return edges[count == 1]


@pytest.mark.parametrize("kind", ["extruded", "folded", "crossed"])
def test_volume_of_the_walls(kind):
    """The walls of a lattice: the share of the box that they fill is that of the solid, up to
    the junctions, counted once per wall: the gap falls as the thickness."""
    gaps = []
    for thickness in (0.2, 0.1):
        lattice = _lattice(thickness)
        model = {"extruded": lattice, "folded": FoldedLattice(model=lattice, length=6.0),
                 "crossed": CrossedLattice(model=lattice, width=4.0)}[kind]  # fmt: skip
        micro = model.generate(model.cell_domain(1), seed=0)
        mesh = shell_mesh(micro, 1.0)
        assert mesh.lengths().max() <= 1.0 + 1e-9 and mesh.elements.max() == len(mesh.nodes) - 1
        gaps.append(mesh.solid_fraction / _fraction(micro) - 1.0)
    assert 0.01 < gaps[0] < 0.03 and gaps[1] == pytest.approx(0.5 * gaps[0], abs=0.006)


@pytest.mark.parametrize("kind", ["extruded", "folded", "crossed", "sandwich"])
def test_shells_lie_in_the_middle_of_the_walls(kind):
    """0.45 thicknesses away from the middle of a shell, on both sides, is in the solid; 0.6 is
    not, but near a junction."""
    lattice = _lattice()
    if kind == "sandwich":
        micro = _sandwich()
    else:
        model = {"extruded": lattice, "folded": FoldedLattice(model=lattice, length=6.0),
                 "crossed": CrossedLattice(model=lattice, width=4.0)}[kind]  # fmt: skip
        micro = model.generate(model.cell_domain(1), seed=0)
    mesh = shell_mesh(micro, 1.0)
    middle = mesh.nodes[mesh.elements].mean(axis=1)
    lower, upper = micro.domain.lower, micro.domain.upper
    picked = (mesh.phase == 1) & np.all((middle > lower) & (middle < upper), axis=1)
    step = mesh.thickness[picked, None] * mesh.normals()[picked]
    for side in (1.0, -1.0):
        near, far = (np.clip(middle[picked] + side * k * step, lower, upper) for k in (0.45, 0.6))
        assert micro.contains(near).all() and micro.contains(far).mean() < 0.03


def test_walls_meet_on_their_nodes():
    """The walls share the nodes of their junctions: an edge of one element alone lies on the box
    (for a folded lattice, on the sides of the lattice before the folds)."""
    lattice = _lattice()
    u, v = lattice.period
    micro = lattice.generate(Domain((8.0, 2 * u, 1.3 * v), periodic=False), seed=0)
    mesh = shell_mesh(micro, 1.0)
    sides = np.concatenate(list(mesh.node_sets.values()))
    assert np.all(np.isin(_free_edges(mesh), sides))
    assert mesh.nodes.min() >= 0.0 and np.all(mesh.nodes.max(axis=0) <= micro.domain.lengths)
    folded = FoldedLattice(model=lattice, angle=25.0, length=4.0)
    bent = shell_mesh(folded.generate(micro.domain, seed=0), 1.0)
    assert len(bent.nodes) == len(mesh.nodes) and np.array_equal(bent.elements, mesh.elements)
    assert bent.volumes().sum() == pytest.approx(mesh.volumes().sum())
    # across the walls of the normal n, the thickness of the section over sqrt(1 + s² n_z²)
    slope = math.tan(math.radians(25.0))
    across = np.sqrt(1.0 + slope**2 * mesh.normals()[:, 2] ** 2)
    assert np.allclose(bent.thickness, mesh.thickness / across)
    flat = np.abs(mesh.normals()[:, 1]) > 1 - 1e-9  # the long ribs, in their plane
    assert flat.any() and np.allclose(bent.nodes[bent.elements[flat], 1],
                                      mesh.nodes[mesh.elements[flat], 1])  # fmt: skip


def test_strips_cross_on_the_same_elements():
    lattice = _lattice(0.2)
    model = CrossedLattice(model=lattice, width=3.0)
    mesh = shell_mesh(model.generate(model.cell_domain(1), seed=0), 1.0)
    assert len(np.unique(np.sort(mesh.elements, axis=1), axis=0)) == mesh.n_elements
    centres = mesh.nodes[mesh.elements].mean(axis=1)
    square = np.all(np.abs(centres[:, [0, 2]] - 0.25 * lattice.period[1]) < 1.5, axis=1)
    levels = np.unique(np.round(centres[square, 1], 6))
    assert len(levels) == 1 and square.sum() == 9  # the long rib of both, once
    with pytest.raises(ValueError, match="cross at walls inclined"):
        shell_mesh(CrossedLattice(model=lattice, width=3.0, offset=0.5).generate(
            model.cell_domain(1), seed=0))  # fmt: skip


def test_refused_morphologies():
    for spec, match in (
        ({"type": "auxetic_lattice", "cell": "tetrachiral"}, "without rigid nodes"),
        ({"type": "auxetic_lattice", "cell": "re_entrant_3d"}, "struts"),
        ({"type": "perforated_auxetic"}, "not a continuum"),
        ({"type": "tpms", "surface": "gyroid", "volume_fraction": 0.3}, "a lattice of walls"),
    ):
        model = model_from_config(spec)
        box = model.cell_domain(1) if hasattr(model, "cell_domain") else Domain(1.0)
        with pytest.raises(ValueError, match=match):
            shell_mesh(model.generate(box, seed=0))


def _sandwich(core=None, cells=(1, 1, 1)):
    """A panel normal to y: a folded re-entrant core between sheets of 1 and 2 mm."""
    core = core or FoldedLattice(model=_lattice(0.2), angle=20.0, length=6.0)
    a, b, c = core.cell_domain(cells).lengths
    layers = [{"thickness": 1.0, "phase": 3}, {"thickness": b, "model": core.to_config(),
              "phase": 1}, {"thickness": 2.0, "phase": 2}]  # fmt: skip
    model = model_from_config({"type": "sandwich", "axis": 1, "layers": layers})
    return model.generate(Domain((a, b + 3.0, c), periodic=False), seed=0)


def test_sandwich_of_shells():
    micro = _sandwich()
    mesh = shell_mesh(micro, 2.0)
    assert np.allclose([mesh.lower[1], mesh.upper[1]], [0.0, micro.domain.lengths[1]])
    for q, level, thickness in ((2, micro.domain.lengths[1] - 1.0, 2.0), (3, 0.5, 1.0)):
        sheet = mesh.phase == q
        assert np.allclose(mesh.nodes[mesh.elements[sheet]][:, :, 1], level)
        assert np.allclose(mesh.thickness[sheet], thickness)
        # the sheets cover the core where it zigzags out of the box
        area = mesh.areas()[sheet].sum()
        assert area == pytest.approx(np.prod((mesh.upper - mesh.lower)[[0, 2]]))
        assert area > np.prod(micro.domain.lengths[[0, 2]])
    for tie, side in zip(mesh.ties, (1, 0), strict=True):
        gap = np.abs(mesh.nodes[tie["nodes"], 1] - mesh.nodes[mesh.node_sets[f"y{side}"], 1][0])
        assert np.allclose(gap, tie["distance"])
    assert set(mesh.ties[0]["nodes"]) <= set(np.unique(mesh.elements[mesh.phase == 1]))
    image = micro.voxelize(voxel_size=0.1)
    solid = np.mean(image.data == 1) * np.prod(micro.domain.lengths)
    assert mesh.volumes()[mesh.phase == 1].sum() == pytest.approx(solid, rel=0.04)
    with pytest.raises(ValueError, match="flat edges"):  # folded out of the plane of the panel
        shell_mesh(_sandwich(FoldedLattice(model=_lattice(0.2), length=6.0, direction=1)), 2.0)
    with pytest.raises(ValueError, match="two thicknesses"):
        sandwich_shells(mesh, [1.0, -1.0])


def test_inputs_of_shells(tmp_path):
    mesh = shell_mesh(_sandwich(), 2.0)
    material = dynamics.ExplicitMaterial.from_config(ALUMINIUM)
    weak = dynamics.ExplicitMaterial.from_config({**ALUMINIUM, "failure_strain": 0.3})
    materials = {1: material, 2: weak, 3: material}
    loading = {"kind": "compression", "axis": "y", "strain": 0.5, "strain_rate": 1000}
    inputs = io.write_radioss(tmp_path, mesh, materials, loading, name="shells")
    cards = _cards(inputs.starter)
    blocks = dict(cards)
    assert inputs.manifest["elements"] == "shell" and not _get(cards, "/PROP/SOLID")
    for k in (1, 2, 3):
        assert _ints(blocks[f"/PART/{k}"][1]) == [k, k, 0]
        rows = blocks[f"/SHELL/{k}"]
        own = np.flatnonzero(mesh.phase == k)
        assert len(rows) == len(own)
        row = rows[0]
        assert _ints(row[:50])[1:] == (mesh.elements[own[0]] + 1).tolist()
        assert row[50:60].strip() == "" and len(row) == 100
        assert _reals(row[60:]) == pytest.approx([0.0, mesh.thickness[own[0]]])
        title, flags, _, last = blocks[f"/PROP/SHELL/{k}"]
        assert _ints(flags[:50]) == [24, 4, 2, 0, 0] and "phase" in title
        assert int(last[:10]) == 5
        assert _reals(last[20:40]) == pytest.approx([mesh.thickness[own].max()])
        assert _ints(last[70:]) == [1, 1]
    # the edges of the core tied to the sheets, which are driven and held, their turns too
    for k, (tie, fails) in enumerate(zip(mesh.ties, (2, 0), strict=True), start=1):
        group, surface, *flags = _ints(blocks[f"/INTER/TYPE2/{k}"][1][:70])
        assert flags == [0, 5, 0, 2, fails]
        assert _ints(blocks[f"/SURF/PART/{surface}"][1]) == [tie["phase"]]
        members = [n for line in blocks[f"/GRNOD/NODE/{group}"][1:] for n in _ints(line)]
        assert members == (np.asarray(tie["nodes"]) + 1).tolist()
        assert _reals(blocks[f"/INTER/TYPE2/{k}"][1][80:]) == [2 * tie["distance"]]
    assert "/INTER/TYPE24/3" in blocks
    assert [d[1][:10] for _, d in _get(cards, "/BCS")] == ["   111 111", "   101 111"]
    # the time step of a plate wave across the smallest element, and the mass of the walls
    wave = math.sqrt(70e3 / (2.7e-9 * (1 - 0.33**2)))
    assert inputs.manifest["critical_time_step"] == pytest.approx(0.9 * mesh.lengths().min() / wave)
    assert inputs.manifest["mass"] == pytest.approx(2.7e-9 * mesh.volumes().sum())
    viscous = dynamics.ExplicitMaterial.from_config(
        {"young": 10.0, "poisson": 0.4, "density": 1e-9,
         "viscoelasticity": {"shear": [[0.5, 0.1]]}})  # fmt: skip
    with pytest.raises(ValueError, match="no viscoelastic"):
        io.write_radioss(tmp_path, mesh, {1: viscous, 2: weak, 3: material}, loading)


def test_loading_of_a_blast():
    pulse = {"peak": 10.0, "impulse": 1e-3, "shape": "triangle"}
    loading = ExplicitLoading(kind="blast", axis="y", pulse=pulse, duration=1e-3)
    assert loading.pulse == Pulse(10.0, 1e-3, "triangle")
    assert ExplicitLoading.from_config(loading.to_config()) == loading
    assert loading.sign() == -1.0 and loading.speed([1, 1, 1]) == 0.0
    assert loading.end_time([1, 1, 1]) == 1e-3 and loading.wave() is None
    wave = BlastWave(0.1, 0.12, "ground", equivalence=1.3)
    charge = ExplicitLoading.of_blast(wave, MM, duration=1e-3, support="base")
    assert charge.charge == pytest.approx({"mass": 1.3e-4, "distance": 120.0, "burst": "ground"})
    assert ExplicitLoading.from_config(charge.to_config()) == charge
    assert charge.wave(MM).reflected_impulse == pytest.approx(wave.reflected_impulse)
    uniform = ExplicitLoading.of_blast(wave, MM, uniform=True, duration=1e-3)
    assert uniform.pulse.peak == pytest.approx(wave.reflected_pressure * 1e-6)  # MPa
    assert uniform.pulse.impulse == pytest.approx(wave.reflected_impulse * 1e-6)  # MPa s
    for spec, match in (
        ({"kind": "blast", "duration": 1e-3}, "its pulse"),
        ({"kind": "blast", "pulse": pulse}, "duration"),
        ({"kind": "blast", "pulse": pulse, "duration": 1, "support": "top"}, "support"),
        ({"kind": "blast", "pulse": {"peak": 1, "force": 2}, "duration": 1}, "pulse"),
        ({"kind": "blast", "charge": {"mass": 1}, "duration": 1}, "charge"),
        ({"kind": "blast", "charge": {"mass": 1, "distance": 0}, "duration": 1}, "> 0"),
        ({"kind": "compression", "pulse": pulse}, "of a blast"),
    ):
        with pytest.raises(ValueError, match=match):
            ExplicitLoading.from_config(spec)


def _normals(nodes, segments):
    """The normal of Radioss's segments, N1N3 x N2N4 (N4 = N3 for a triangle), times 1/2."""
    x = np.asarray(nodes)[segments]
    return 0.5 * np.cross(x[:, 2] - x[:, 0], x[:, -1] - x[:, 1])


def test_segments_of_every_element():
    """The loaded segments cover the solid of the face, their normals outward."""
    cube = _cube(3)
    for axis in range(3):
        upper = radioss.face_nodes(cube, axis, 1)
        segments = loaded_segments("brick", cube.elements, cube.nodes, upper, axis)
        total = _normals(cube.nodes, segments).sum(axis=0)
        area = np.prod(np.delete(np.ptp(cube.nodes, axis=0), axis))
        assert len(segments) == 9 and np.allclose(total, area * np.eye(3)[axis])
    tets = np.asarray(cube.elements)[:, KUHN].reshape(-1, 4)
    linear = TetMesh(cube.nodes, tets, np.ones(len(tets), dtype=int), *radioss.box_of(cube))
    ends = tets[:, [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]]]
    middles, rank = np.unique(np.sort(ends.reshape(-1, 2), axis=1), axis=0, return_inverse=True)
    nodes = np.concatenate([cube.nodes, np.asarray(cube.nodes)[middles].mean(axis=1)])
    quadratic = np.column_stack([tets, len(cube.nodes) + rank.reshape(-1, 6)])
    curved = TetMesh(nodes, quadratic, linear.phase, linear.lower, linear.upper)
    for mesh, kind, count in ((linear, "tetra4", 18), (curved, "tetra10", 72)):
        for axis in range(3):
            upper = radioss.face_nodes(mesh, axis, 1)
            segments = loaded_segments(kind, radioss.oriented(mesh), mesh.nodes, upper, axis)
            normals = _normals(mesh.nodes, segments)
            assert len(segments) == count and np.allclose(normals, normals[0])
            area = np.prod(np.delete(np.ptp(cube.nodes, axis=0), axis))
            assert np.allclose(normals.sum(axis=0), area * np.eye(3)[axis])


def test_a_bare_core_has_no_face_to_load(tmp_path):
    lattice = _lattice()
    mesh = shell_mesh(lattice.generate(lattice.cell_domain(1), seed=0), 2.0)
    loading = ExplicitLoading.of_blast(BlastWave(0.1, 0.12), MM, axis="z", duration=1e-3)
    material = dynamics.ExplicitMaterial.from_config(ALUMINIUM)
    with pytest.raises(ValueError, match="nothing to load; face sheets take the pressure"):
        io.write_radioss(tmp_path, mesh, {1: material}, loading, name="bare")


def test_inputs_of_a_blast(tmp_path):
    mesh = shell_mesh(_sandwich(), 2.0)
    materials = dict.fromkeys((1, 2, 3), dynamics.ExplicitMaterial.from_config(ALUMINIUM))
    wave = BlastWave(0.1, 0.12)
    loading = ExplicitLoading.of_blast(wave, MM, axis="y", duration=1e-3)
    inputs = io.write_radioss(tmp_path, mesh, materials, loading, name="charge")
    cards = _cards(inputs.starter)
    blocks = dict(cards)
    _, flags, point, _ = blocks["/LOAD/PBLAST/1"]
    assert _ints(flags[:60]) == [2, 1, 2, 100, 2, 2] and int(flags[90:]) == 0
    middle = 0.5 * (mesh.lower + mesh.upper)
    assert _reals(point) == pytest.approx([middle[0], mesh.upper[1] + 120.0, middle[2], 0.0, 1e-4])
    rows = np.array([_ints(line) for line in blocks["/SURF/SEG/2"][1:]])
    normals = _normals(mesh.nodes, rows[:, 1:] - 1)
    assert np.all(normals[:, 1] > 0) and len(rows) == np.sum(mesh.phase == 2)
    blast = inputs.manifest["blast"]
    assert blast["loaded_area"] == pytest.approx(normals[:, 1].sum())
    assert blast["reflected_impulse"] == pytest.approx(wave.reflected_impulse * 1e-6)
    # the nodes of the sides held, but those that are tied to the sheets; nothing driven
    ((_, held),) = _get(cards, "/BCS")
    assert held[1].startswith("   111 111") and not _get(cards, "/IMPVEL")
    members = {n for line in blocks["/GRNOD/NODE/1"][1:] for n in _ints(line)}
    tied = {int(n) + 1 for tie in mesh.ties for n in tie["nodes"]}
    sides = {int(n) + 1 for k in ("x0", "x1", "z0", "z1") for n in mesh.node_sets[k]}
    assert members == sides - tied
    # the middles of the two faces in the time history
    near = mesh.nodes[[blast["front"] - 1, blast["back"] - 1]]
    assert np.all(np.linalg.norm((near - middle)[:, [0, 2]], axis=1) < 2.0)
    assert blocks["/TH/NODE/1"][1].split() == ["DY", "VY"]
    # a uniform pulse on voxels held at their base: a pressure against the outward normals
    pulse = Pulse(10.0, 1e-3, "exponential")
    spec = {"kind": "blast", "pulse": pulse, "duration": 1e-2, "support": "base"}
    steel = {1: dynamics.ExplicitMaterial.from_config(ALUMINIUM)}
    inputs = io.write_radioss(tmp_path, _cube(3), steel, spec, name="pulse")
    blocks = dict(_cards(inputs.starter))
    surface, funct, *_ = _ints(blocks["/PLOAD/1"][1][:50])
    assert surface == 2 and _reals(blocks["/PLOAD/1"][1][60:]) == [1.0, -1.0]
    table = np.array([_reals(line) for line in blocks[f"/FUNCT/{funct}"][1:]])
    drawn = np.sum(0.5 * np.diff(table[:, 0]) * (table[1:, 1] + table[:-1, 1]))
    assert drawn == pytest.approx(1e-3, rel=1e-6) and table[-1, 0] > 1e-2
    assert blocks["/BCS/1"][1].startswith("   111 000")


@posix
@pytest.mark.parametrize("support", ["edges", "base"])
def test_run_of_a_blast_on_shells(tmp_path, support):
    """From the morphology to the deflections of a panel, by the stand-in."""
    root = fake_installation(tmp_path / "OpenRadioss")
    test = dynamics.explicit_test(
        _sandwich(), {0: "void", 1: ALUMINIUM, 2: ALUMINIUM, 3: ALUMINIUM},
        {"kind": "blast", "axis": "y", "charge": {"mass": 1e-4, "distance": 120.0},
         "duration": 1e-3, "support": support},
        tmp_path / "run", mesh="shells", element_size=3.0, frames=3, history=20,
        installation=root,
    )  # fmt: skip
    result = test.result
    height = result.manifest["lengths"][1]
    nodes = test.result.mesh["nodes"][:, 1]
    blast = result.manifest["blast"]
    front = 0.05 * height * (1 + nodes[blast["front"] - 1] / height)
    back = 0.05 * height * (1 + nodes[blast["back"] - 1] / height)
    assert result.source == "time history" and not result.warnings
    values = dynamics.summary(result)
    assert values["final deflection, loaded face"] == pytest.approx(front, rel=1e-6)
    assert values["final deflection, back face"] == pytest.approx(back, rel=1e-6)
    assert values["final shortening"] == pytest.approx(front - back, rel=1e-5)
    assert values["largest speed, loaded face"] > values["largest speed, back face"] > 0.0
    assert ("peak force on the support" in values) == (support == "base")
    # without the time history, from the animations
    for path in (tmp_path / "run").glob("*T01*.csv"):
        path.unlink()
    again = dynamics.read_explicit_run(tmp_path / "run")
    assert again.source == "animations"
    assert dynamics.summary(again)["final deflection, loaded face"] == pytest.approx(front, 1e-5)
    # the frames: each shell as the brick of its thickness, at the place of its nodes
    from morphogen.dynamics.results import display_mesh, frames_mesh

    drawn, owner = frames_mesh(result)
    follows = display_mesh(result.mesh)[3]
    volumes = np.bincount(owner, drawn.volumes())
    mesh = result.mesh
    shells = dynamics.ShellMesh(mesh["nodes"], mesh["elements"], mesh["thickness"], mesh["phase"],
                                np.zeros(3), np.ones(3))  # fmt: skip
    assert np.allclose(volumes, shells.volumes(), rtol=1e-6)
    away = np.linalg.norm(drawn.nodes - mesh["nodes"][follows], axis=1)
    assert away.max() == pytest.approx(0.5 * mesh["thickness"].max())
    files = dynamics.write_frames(result, tmp_path / "view")
    assert len(files) == 4


def test_command_line_of_a_blast(tmp_path, capsys):
    from morphogen.cli import main

    io.save_microstructure(_sandwich(), tmp_path / "panel.json")
    metal = "{young: 7.0e4, poisson: 0.33, density: 2.7e-9, plasticity: {yield: 95}}"
    (tmp_path / "mats.yaml").write_text(
        f"0: void\n1: {metal}\n2: {metal}\n3: {metal}\n", encoding="utf-8"
    )
    export = ["radioss", "export", str(tmp_path / "panel.json"), "--materials",
              str(tmp_path / "mats.yaml"), "--loading", "blast", "--axis", "y", "--json",
              "-o", str(tmp_path / "run"), "--mesh", "shells", "--element-size", "3"]  # fmt: skip
    charge = ["--charge", "1e-4", "--distance", "120", "--duration", "1e-3"]
    assert main([*export, *charge]) == 0
    assert json.loads(capsys.readouterr().out)["elements"].endswith("shell")
    deck = (tmp_path / "run" / "sandwich_0000.rad").read_text(encoding="ascii")
    assert "/LOAD/PBLAST/1" in deck and "/PROP/SHELL/1" in deck
    pulse = ["--peak", "10", "--impulse", "1e-3", "--duration", "1e-3", "--support", "base"]
    assert main([*export, *pulse, "--pulse", "exponential"]) == 0
    manifest = json.loads((tmp_path / "run" / "morphogen_radioss.json").read_text())
    assert manifest["loading"]["support"] == "base"
    assert manifest["loading"]["pulse"]["shape"] == "exponential"
    for options, message in ((["--charge", "1e-4"], "--distance"), (["--peak", "1"], "--impulse"),
                             (charge[:4], "duration")):  # fmt: skip
        capsys.readouterr()
        assert main([*export, *options]) == 2
        assert message in capsys.readouterr().err
