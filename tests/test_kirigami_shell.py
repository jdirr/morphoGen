"""The geometrically exact Kirchhoff-Love shell of a cut sheet (morphogen.kirigami.shell):
its forces and stiffness are the derivatives of its energy, its energy does not change
under finite rotations, a rolled sheet has the bending energy of its cylinder, its
interior penalty gives the thresholds of the KiriSMILES engine (Hanakata 2026, Table
VIII), a compressed strip follows Euler's elastica to large rotations, and the single cut
deflects as the paper's shell (Table IX)."""

import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
from scipy.special import ellipe, ellipk

from morphogen import cli
from morphogen.kirigami import check, corpus, mesh_sheet
from morphogen.kirigami.notation import Cut, Pattern, parse, piece_key
from morphogen.kirigami.plate import PET, Material, Plate, simulate
from morphogen.kirigami.shell import Shell


def _state(shell, positions):
    """The dofs of a state whose quadratic nodes are at ``positions`` (``(size, 3)``)."""
    sp = shell.space
    d = positions - np.column_stack([sp.coords, np.zeros(sp.size)])
    return np.concatenate([d[:, 0], d[:, 1], d[:, 2]])


def _rolled(shell, radius, centre=10.0):
    """The sheet rolled about an axis along y, a little twisted."""
    x = np.column_stack([shell.space.coords, np.zeros(shell.space.size)])
    t = (x[:, 0] - centre) / radius
    return np.stack(
        [centre + radius * np.sin(t), x[:, 1] + 0.3 * np.sin(x[:, 0] / 5.0),
         radius * (1.0 - np.cos(t)) + 0.01 * x[:, 0] * x[:, 1]], axis=1)  # fmt: skip


@pytest.fixture(scope="module")
def slit():
    return mesh_sheet("V6@0,0", 20.0, 10.0, h_cut=1.0, h_far=2.5)


@pytest.mark.parametrize("law", ["svk", "neo-hookean"])
def test_forces_and_stiffness_are_derivatives_of_the_energy(slit, law):
    """At a state of large rotations, against central differences: the triangles, the
    kinks across the edges and the clamped ends (Nitsche)."""
    shell = Shell(slit, Material(3500.0, 0.38, 0.127, law), "clamped")
    assert set(shell._points) == {"bulk", "edges", "clamps"}
    rng = np.random.default_rng(0)
    x = _state(shell, _rolled(shell, 8.0)) + 0.01 * rng.standard_normal(shell.space.n_dofs)
    r, k = shell.residual(x)
    v = rng.standard_normal(len(x))
    eps = 1e-6
    de = (shell.energy(x + eps * v) - shell.energy(x - eps * v)) / (2 * eps)
    assert r @ v == pytest.approx(de, rel=1e-6)
    dr = (shell.residual(x + eps * v, False)[0] - shell.residual(x - eps * v, False)[0]) / (2 * eps)
    assert np.abs(k @ v - dr).max() <= 1e-6 * np.abs(dr).max()
    assert abs(k - k.T).max() <= 1e-12 * abs(k).max()


def test_finite_rotations_cost_no_energy(slit):
    """A bent and twisted sheet turned by 70 degrees about an oblique axis: the same
    energy, its forces turned with it (no clamped end: the roller mode)."""
    shell = Shell(slit, PET, "roller")
    pos = _rolled(shell, 8.0)
    q = Rotation.from_rotvec(np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0) * math.radians(70.0))
    moved = q.apply(pos) + np.array([3.0, -2.0, 5.0])
    x1, x2 = _state(shell, pos), _state(shell, moved)
    assert shell.energy(x2) == pytest.approx(shell.energy(x1), rel=1e-12)
    f1 = q.apply(np.stack(np.split(shell.residual(x1, False)[0], 3), axis=1))
    f2 = np.stack(np.split(shell.residual(x2, False)[0], 3), axis=1)
    assert np.abs(f1 - f2).max() <= 1e-12 * np.abs(f1).max()


def test_a_half_cylinder_has_the_energy_of_its_curvature():
    """A strip of 30 x 10 mm rolled into half a cylinder (rotations up to 180 degrees),
    without stretching: the bending energy D L W / 2 R^2, the stretching of the
    interpolation vanishing as h^4."""
    length, width = 30.0, 10.0
    radius = length / math.pi
    exact = 0.5 * PET.bending * length * width / radius**2
    errors = []
    for h in (1.0, 0.5):
        shell = Shell(mesh_sheet(Pattern(length, width), h_cut=h, h_far=h), PET, "roller")
        x0 = np.column_stack([shell.space.coords, np.zeros(shell.space.size)])
        t = x0[:, 0] / radius
        pos = np.stack([radius * np.sin(t), x0[:, 1], radius * (1.0 - np.cos(t))], axis=1)
        x = _state(shell, pos)
        bending = shell._assemble(x, False, membrane=False)[0]
        assert bending == pytest.approx(exact, rel=1e-4)
        errors.append(shell.energy(x) / exact - 1.0)
    assert 0.0 < errors[1] < errors[0] < 1e-2
    assert errors[0] / errors[1] > 10.0  # fourth order


def test_the_interior_penalty_of_the_paper():
    """The single cut (182 x 100 mm, b = 80 mm, PET, clamped) on the mesh of the first
    row of Table VIII (h_cut 0.8, h_far 6 mm): the threshold 2.928 um and the critical
    force 0.3655 N of the paper's engine (P2 elements, the same penalty), within 1 %;
    a stronger penalty stiffens the sheet, more on this coarse mesh than on the finer
    one of the table (+0.3 % and +0.8 % for alpha = 20 and 40 at h_cut 0.35 mm; +0.4 %
    and +1.1 % here at 0.35 mm)."""
    mesh = mesh_sheet("V80@0,0", 182.0, 100.0, h_cut=0.8, h_far=6.0)
    found = {a: Shell(mesh, PET, "clamped", penalty=a).buckling(2) for a in (10.0, 20.0, 40.0)}
    b = found[10.0]
    assert b.threshold == pytest.approx(2.928e-3, rel=1e-2)
    assert b.force == pytest.approx(0.3655, rel=1e-2)
    assert b.thresholds[1] / b.thresholds[0] == pytest.approx(1.60, abs=0.03)
    assert 1.002 < found[20.0].threshold / b.threshold < 1.012
    assert found[20.0].threshold < found[40.0].threshold < 1.03 * b.threshold
    # the plate's Morley element converges from below, the interior penalty from above
    assert Plate(mesh, PET, "clamped").buckling(1).threshold < b.threshold


def _elastica(shortening: float) -> tuple[float, float]:
    """Euler's elastica, pinned or clamped: the largest deflection over the length,
    ``k / K(k)``, and the load over Euler's, ``(2 K(k) / pi)^2``, at an end shortening
    ``2 (1 - E(k) / K(k))``."""
    m = brentq(lambda m: 2.0 * (1.0 - ellipe(m) / ellipk(m)) - shortening, 1e-14, 1.0 - 1e-12)
    return math.sqrt(m) / ellipk(m), (2.0 * ellipk(m) / math.pi) ** 2


@pytest.mark.parametrize(("mode", "factor"), [("roller", 1.0), ("clamped", 4.0)])
def test_a_compressed_strip_follows_the_elastica(mode, factor):
    """A strip of 100 x 4 mm without Poisson's ratio (a beam) pushed between pinned
    (roller) or clamped ends to a shortening of 30 % of its length, turning by up to 65
    degrees: its deflection and its load on Euler's elastica (within 0.3 % and 0.6 %:
    the strip also shortens a little by its compression, which the elastica leaves
    out), where the plate errs by 11 % (Foppl's strip: delta/L = 2/pi sqrt(Delta/L))."""
    length, width, h = 100.0, 4.0, 0.5
    material = Material(1000.0, 0.0, h)
    mesh = mesh_sheet(Pattern(length, width), h_cut=2.0, h_far=2.0)
    shell = Shell(mesh, material, mode, compress=True)
    euler = factor * math.pi**2 * h**2 / (12.0 * length)
    assert shell.buckling(1).threshold == pytest.approx(euler, rel=2e-3)
    path = shell.run(30.0, steps=12, keep=False)
    assert path.delta[-1] == pytest.approx(30.0)
    load = factor * math.pi**2 * material.young * h**3 * width / (12.0 * length**2)
    for d, w, f in zip(path.delta, path.deflection, path.force, strict=True):
        if d > 2.0:
            deflection, force = _elastica(d / length)
            assert w / length == pytest.approx(deflection, rel=3e-3), d
            assert f / load == pytest.approx(force, rel=6e-3), d


def test_probes_follow_the_sheet(slit):
    """A rigid tilt of the sheet by 30 degrees about y, then a turn by 20 degrees about
    z: the tilt and the in-plane rotation of a segment along x, and the positions of
    points, exact (the quadratic elements hold the turned sheet)."""
    shell = Shell(slit, PET, "roller")
    x0 = np.column_stack([shell.space.coords, np.zeros(shell.space.size)])
    q = Rotation.from_euler("yz", [-30.0, 20.0], degrees=True)
    x = _state(shell, q.apply(x0))
    along_x = shell.probe(x, (4.0, 2.0), (8.0, 2.0))
    assert along_x["tilt"] == pytest.approx(30.0, abs=1e-9)
    assert along_x["rotation"] == pytest.approx(20.0, abs=1e-9)
    assert along_x["lift"] == pytest.approx(q.apply([6.0, 2.0, 0.0])[2], abs=1e-9)
    pts = [(1.0, 1.0), (13.0, 7.5), (19.0, 9.0)]
    expected = q.apply(np.column_stack([pts, np.zeros(3)]))
    assert np.abs(shell.position(x, pts) - expected).max() < 1e-9
    with pytest.raises(ValueError, match="outside"):
        shell.position(x, [(25.0, 5.0)])


def test_paths_stop_where_asked(slit):
    """``run(..., at=...)``: the path of the plate and of the shell also stops at the
    displacements asked for below its end, the others left out."""
    for model in (Plate(slit, PET), Shell(slit, PET)):
        path = model.run(0.2, steps=3, keep=False, at=[0.1, 0.15, 0.3, -1.0])
        assert {0.1, 0.15} <= set(np.round(path.delta, 12))
        assert path.delta[-1] == pytest.approx(0.2) and 0.3 not in path.delta
        assert np.all(np.diff(path.delta) > 0.0)


def test_a_path_seeded_by_another_mode(slit):
    """``run(..., mode=1)``: the second buckling mode breaks the symmetry, the steps start
    from its threshold, and the expansion of Koiter is that of this mode; ``mode=(0,
    1)``: the two, summed."""
    for model in (Plate(slit, PET), Shell(slit, PET)):
        b = model.buckling(2)
        second = model.koiter(1)
        assert second.threshold == pytest.approx(b.thresholds[1])
        assert second.kb == pytest.approx(b.modes[:, 1] @ (model.kb @ b.modes[:, 1]))
        assert model.koiter(0).threshold == pytest.approx(b.threshold)
        path = model.run(0.2, steps=3, keep=False, mode=1)
        assert path.delta[1] == pytest.approx(0.5 * b.thresholds[1])
        assert path.delta[-1] == pytest.approx(0.2)
        # two modes summed: both break the symmetry, the steps start from the lower one
        both = model.run(0.2, steps=3, keep=False, mode=(0, 1))
        assert both.delta[1] == pytest.approx(0.5 * b.thresholds[0])
        assert both.deflection[-1] > 0.0


def test_the_pitch_cell_switches_with_its_cracks():
    """The pitch cell of the paper (180 x 60 mm: a ribbon of 95 x 32 mm hung on two
    ligaments of 4 mm, edge cracks through them): with cracks of 18.75 mm (a concave cell)
    its first buckling mode pitches the ribbon about the cross axis; with cracks of 8 mm
    (convex) it lifts it, the pitch coming second, 6 % higher. The switch of Dias et al.
    (2017) at (2 Lc + L_ribbon)/W = 1."""
    concave = corpus.get("pitch actuator cell").string
    ribbon = ((60.0, 30.0), (120.0, 30.0))
    for string, first_pitches in ((concave, True), (concave.replace("K18.75@0", "K8@0"), False)):
        shell = Shell(mesh_sheet(string, 180.0, 60.0, h_cut=1.2, h_far=6.0), PET)
        b = shell.buckling(2)
        tilts = []
        for k in range(2):
            x = np.zeros(shell.space.n_dofs)
            x[2 * shell.space.size :] = b.modes[:, k]  # the mode, its largest value 1 mm
            tilts.append(abs(shell.probe(x, *ribbon)["tilt"]))
        pitching, lifting = (tilts[0], tilts[1]) if first_pitches else (tilts[1], tilts[0])
        assert pitching > 0.2 and lifting < 0.05, (first_pitches, tilts)
        if not first_pitches:
            assert b.thresholds[1] / b.thresholds[0] == pytest.approx(1.058, abs=0.02)


def test_the_actuators_of_the_example(tmp_path):
    """examples/kirigami_actuators.py: its sheets are valid and its probes on them; its
    supercell is built as the paper describes it, a slot between the two rows stopping
    10 mm short of the clamped ends, the top row the inversion of the bottom one through
    the centre; its figures are drawn, and those of the guide are there."""
    script = Path(__file__).resolve().parents[1] / "examples" / "kirigami_actuators.py"
    if not script.is_file():  # an installed package without its examples
        return
    spec = importlib.util.spec_from_file_location("kirigami_actuators", script)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    for name, case in example.CASES.items():
        string = case["string"] or example.supercell()
        sheet = parse(string).pattern(*case["sheet"])
        assert check(string, *case["sheet"]).valid, name
        for a, b in case["probes"].values():
            assert all(0 < x < sheet.length and 0 < y < sheet.width for x, y in (a, b)), name
    sheet = parse(example.supercell()).pattern(290.0, 121.0)
    corner = np.array([290.0, 121.0])  # the inversion through the centre: corner - point
    keys = {piece_key(c) for c in sheet.cuts}
    assert keys == {piece_key(Cut(corner - c.points, c.kerf, c.kind)) for c in sheet.cuts}
    slot = [c for c in sheet.cuts if np.allclose(c.points[:, 1], 60.5)]
    assert len(slot) == 1 and slot[0].kerf == 1.0
    assert np.sort(slot[0].points[:, 0]) == pytest.approx([10.0, 280.0])
    pytest.importorskip("matplotlib")
    grid = np.array([(x, y) for y in (0.0, 1.0) for x in (0.0, 1.0, 2.0)])
    result = {"name": "two_cuts", "length": 2.0, "delta": np.array([0.0, 0.01]),
              "probes": {"strip": {"lift": np.array([0.0, 0.5])}}, "nodes": grid,
              "triangles": np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]),
              "u": np.column_stack([np.zeros((6, 2)), [0.0, 0.5, 0.0, 0.0, 0.5, 0.0]])}  # fmt: skip
    example.figures([result], prefix=str(tmp_path / "actuators"))
    assert (tmp_path / "actuators.png").is_file() and (tmp_path / "actuators_shapes.png").is_file()
    docs = Path(__file__).resolve().parents[1] / "docs"
    guide = (docs / "kirigami.md").read_text(encoding="utf-8")
    shown = set(re.findall(r"_static/kirigami/([\w.-]+\.png)", guide))
    folder = docs / "_static" / "kirigami"
    assert shown == {"actuators.png", "actuators_shapes.png"}
    assert {p.name for p in folder.glob("*.png")} == shown
    assert all((folder / name).stat().st_size < 400_000 for name in shown)


def test_the_shell_in_a_simulation(tmp_path, capsys):
    """simulate(model='shell') and `morphogen kirigami simulate --shell`: the linear
    analyses of the interior penalty (above the plate's Morley element on so coarse a
    mesh: the one converges from above, the other from below), a path past the
    threshold, the probes as columns; the probes are refused to the plate."""
    probes = {"middle": ((12.0, 5.0), (16.0, 5.0))}  # beside the slit, not across it
    run = simulate("V6@0,0", 20.0, 10.0, model="shell", delta=0.2, steps=3, h_cut=1.0,
                   h_far=3.0, probes=probes)  # fmt: skip
    assert isinstance(run.model, Shell)
    plate = simulate("V6@0,0", mesh=run.mesh)
    assert plate.linear["threshold"] < run.linear["threshold"] < 1.25 * plate.linear["threshold"]
    rows = run.table()
    assert len(rows) == 5 and {"middle_tilt", "middle_rotation", "middle_lift"} <= set(rows[-1])
    assert rows[-1]["deflection"] > abs(rows[-1]["middle_lift"]) > 0.0
    with pytest.raises(ValueError, match="shell"):
        simulate("V6@0,0", 20.0, 10.0, delta=0.2, probes=probes)
    with pytest.raises(ValueError, match="model"):
        simulate("V6@0,0", 20.0, 10.0, model="beam")
    table = tmp_path / "path.csv"
    args = ["kirigami", "simulate", "V6@0,0", "-L", "20", "-W", "10", "--h-cut", "1",
            "--h-far", "3", "--delta", "0.2", "--steps", "3", "--shell", "--probe", "12,5,16,5",
            "--table", str(table), "--json"]  # fmt: skip
    assert cli.main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["model"] == "shell" and "probe1_lift" in out["path"][-1]
    header = table.read_text().splitlines()[0]
    assert header.endswith("probe1_tilt_deg,probe1_rotation_deg,probe1_lift_mm")
    assert cli.main([*args[:-3], "--probe", "7,5,13"]) == 2
    assert "X1,Y1,X2,Y2" in capsys.readouterr().err


# -- the single cut of the paper -------------------------------------------------------------


@pytest.mark.slow
def test_single_cut_deflects_as_the_shell_of_the_paper():
    """The single cut (b = 80 mm) stretched to 0.5 mm: its largest deflection that of the
    paper's shell (Table IX, h_cut 0.5 mm there, 0.8 mm here) within 1.5 %; the plate's
    (Table IX: 5.557 mm at 0.5 mm) is larger by 3 %."""
    mesh = mesh_sheet("V80@0,0", 182.0, 100.0, h_cut=0.8, h_far=6.0)
    path = Shell(mesh, PET, "clamped").run(0.5, steps=12, keep=False)
    paper = {0.0117: 0.674, 0.0447: 1.590, 0.1: 2.462, 0.171: 3.227, 0.2924: 4.190, 0.5: 5.375}
    for delta, expected in paper.items():
        found = np.interp(delta, path.delta, path.deflection)
        assert found == pytest.approx(expected, rel=1.5e-2), delta
    assert np.all(np.diff(path.force) > 0.0)
