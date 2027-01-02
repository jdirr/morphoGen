"""The recipes of the documentation (docs/howto.md), the first study of its landing
page (docs/index.md) and the first computation of the page for newcomers
(docs/introduction.md) stay correct: their Python snippets run one after another in one
session, as they are written (they are small by design), and give what the pages say;
the README shows the same first study, and each ``morphogen`` command of the pages of
the documentation and of the README is one that the command line parses."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import numpy as np
import pytest

import morphogen as mg
from morphogen import cli

DOCS = Path(__file__).resolve().parents[1] / "docs"
README = DOCS.parent / "README.md"
HOWTO = DOCS / "howto.md"
if not DOCS.is_dir():  # an installed package without its sources
    pytest.skip("the documentation is not here", allow_module_level=True)


def _blocks(page: Path, language: str) -> list[str]:
    text = page.read_text(encoding="utf-8")
    return re.findall(rf"^```{language}\n(.*?)^```$", text, flags=re.M | re.S)


def _melting_history(path):
    """One track along x over a layer, as a simulation of its pool gives it to ExaCA."""
    x, y, z = (v.ravel() for v in np.meshgrid(np.arange(5.0, 200, 10), np.arange(5.0, 200, 10),
                                              np.arange(-100.0, 1, 10), indexing="ij"))  # fmt: skip
    root = np.sqrt(np.maximum(0.0, 1 - ((y - 100) / 90) ** 2 - (z / 115) ** 2))
    start, end = (x - 90 * root) / 750e3, (x + 500 * root) / 750e3
    rows = np.column_stack([1e-6 * x, 1e-6 * y, 1e-6 * z, start, end, np.full(len(x), 4.4e5)])
    np.savetxt(path, rows[root > 0], delimiter=",", header="x,y,z,tm,tl,cr", comments="")


def _series_of_tests(path):
    """Three specimens of each of two architectures, two fillers and three fractions."""
    rng = np.random.default_rng(1)
    rows = [f"{a},{f},{x},{900 * (1 + 0.2 * i) * 1.6**j * x**1.5 * np.exp(0.03 * rng.normal())}"
            for i, a in enumerate(("gyroid", "diamond")) for j, f in enumerate(("soft", "hard"))
            for x in (0.2, 0.3, 0.4) for _ in range(3)]  # fmt: skip
    path.write_text("\n".join(["architecture,filler,fraction,modulus", *rows]), encoding="utf-8")


@pytest.mark.slow
def test_recipes_run(tmp_path, monkeypatch):
    if not mg.mesh.conforming.has_mmg():
        pytest.skip("MMG (pymmg) is not installed")
    monkeypatch.chdir(tmp_path)
    blocks = _blocks(HOWTO, "python")
    assert len(blocks) >= 18
    _melting_history(tmp_path / "layer.csv")
    _series_of_tests(tmp_path / "tests.csv")
    ns: dict = {"__name__": "recipes"}
    for block in blocks:
        exec(compile(block, str(HOWTO), "exec"), ns)
    # the track of the melting history, and the grains behind it
    track = ns["history"].tracks()
    assert track["speed"] == pytest.approx([750.0], rel=0.01)
    assert track["length"] == pytest.approx([590.0], rel=0.02)
    assert ns["part"].attributes["second_phase"] > 0.5
    # the realization read back is the one saved; the section is a layer of the image
    assert np.array_equal(ns["same"].voxelize(shape=24).data, ns["micro"].voxelize(shape=24).data)
    assert ns["section"].shape == (32, 32, 1) and ns["mixed"].implicit_phases() == [0, 1, 2]
    fraction = float(np.mean(ns["image"].data == 1))
    assert ns["surface"].volume() / ns["domain"].volume == pytest.approx(fraction, rel=0.05)
    assert set(np.unique(ns["solid"].phase)) == {0}
    # the grains of the map that comes with morphoGen; the exact bulk modulus of its crystals
    assert ns["grains"].count == 56 and round(ns["figure"].maximum, 1) == 5.7
    assert len(ns["polycrystal"].orientations) == 200 and ns["poles"].at([0, 0, 1]) > 4.0
    exact = (246.5 + 2 * 147.3) / 3
    assert ns["moduli"]["bulk_modulus.periodic"].value == pytest.approx(exact, rel=1e-6)
    # a uniaxial stress: the strain is the compliance, the lateral stress zero
    response = ns["response"]
    assert response["E11"] == pytest.approx(1.0 / ns["stiffness"]["E1"], rel=1e-6)
    assert response["S11"] == pytest.approx(1.0) and abs(response["S22"]) < 1e-9
    limits = ns["limits"]
    assert limits["reuss"] <= limits["hs_lower"] <= limits["hs_upper"] <= limits["voigt"]
    # the materials of the library: glass spheres in epoxy expand between the two
    alpha = ns["expansion"]["thermal_expansion.periodic"]["tensor"][0, 0]
    assert 4.9e-6 < alpha < 58e-6 and ns["glass"].name == "e_glass"
    assert ns["point"].stress[5, 0] > 100.0 > 0.0 > ns["point"].stress[10, 0]
    assert ns["large"].finite and ns["large"].log_strain[-1, 0] == pytest.approx(np.log(1.5))
    broken = ns["broken"]
    assert broken.stress[-1, 0] < 0.05 * broken.strength() and broken.crack_surface[-1] > 0.05
    assert ns["law"].K == pytest.approx(4.0, rel=0.2) and ns["law"].gamma == 1.0
    # the filler and the architecture multiply the moduli, and do not depend on each other
    terms = {t.name: t.adjusted for t in ns["effects"].terms}
    assert terms["filler"] < 1e-9 < 0.01 < terms["architecture:filler:fraction"]
    assert ns["pair"].effect == pytest.approx(1.6, rel=0.1)
    assert ns["trend"].exponent == pytest.approx(1.507, abs=1e-3)
    for name in ("spheres.json", "spheres.stl", "composite.inp", "composite_equations.inp",
                 "voxels.inp", "amitex/spheres_run.sh", "laws/Alloy.mfront", "grains.stl",
                 "grains.data", "grains.txt", "grains.msh", "bodies.msh"):  # fmt: skip
        assert (tmp_path / name).is_file(), name
    assert (tmp_path / "settle" / "morphogen_blender.py").is_file()
    assert ns["stream"].objects == ["phase_1"] and (tmp_path / "tunnel" / "scene.json").is_file()
    # the ply of misaligned fibres: its axial modulus below that of its section, in order
    e3 = {k: ns["engineering_constants"](c)["E3"] for k, c in ns["ply"].items()}
    assert ns["ply_mesh"].metadata["mesher"] == "exact contours (mmg2d)"
    assert ns["straight"]["E3"] > e3["voigt"] > e3["layers"] >= e3["reuss"] * (1 - 1e-9)
    # the perforated sheet (7 % open): softer than the plain one, near 1 - 3 phi of dilute
    # holes; the hole of Sampson and its tube
    plain = 200.0 * 0.3 / (1 - 0.3**2)
    assert 0.75 * plain < ns["plate"]["A"][0, 0] < 0.9 * plain
    hole = 1.0 / (3.0 / 0.15**3 + 8.0 * 0.3 / (np.pi * 0.15**4))
    assert ns["sieve"]["permeance"] == pytest.approx(hole, rel=0.04)
    # a laminated glass: its mass, and its Rw that of acoustic laminated glasses
    assert ns["si"]["mass"] == pytest.approx(2.5 * 6.0 + 1.07 * 0.76, rel=1e-9)
    assert 32.0 <= ns["rw"] <= 36.0
    assert ns["scene"].kinds == {"sphere": len(ns["micro"].spheres)}
    # the clusters of the spheres, whole but the one that winds around the periodic box
    assert len(ns["bodies"]) == 4 and [p.whole for p in ns["bodies"]].count(False) == 1
    assert np.shares_memory(ns["shared"], ns["u"].data) and ns["u"].data.dtype == np.float32


def test_first_study_of_the_landing_page(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    page = DOCS / "index.md"
    blocks = _blocks(page, "python")
    assert len(blocks) == 1
    ns: dict = {"__name__": "landing"}
    exec(compile(blocks[0], str(page), "exec"), ns)
    # the values that the comments of the snippet give
    assert float(np.mean(ns["image"].data == 1)) == pytest.approx(0.29, abs=0.005)
    assert ns["model"].theory()["volume_fraction"] == pytest.approx(0.3)
    values = {name: result.value for name, result in ns["out"].items()}
    assert values["bulk_modulus.periodic"] == pytest.approx(5.89, rel=0.01)
    assert values["shear_modulus.periodic"] == pytest.approx(2.59, rel=0.01)
    assert values["conductivity.periodic"] == pytest.approx(0.33, rel=0.02)
    # the template of its commands is one of the templates
    assert cli.main(["template", "homogenization_spheres", "-o", "study.yaml"]) == 0
    assert (tmp_path / "study.yaml").is_file()


@pytest.mark.slow
def test_first_computation_of_the_introduction(tmp_path, monkeypatch):
    """The three lattices of the page for newcomers (docs/introduction.md): the Young's
    moduli that its comments give, along an edge and along a diagonal of the cell, and
    its figure."""
    monkeypatch.chdir(tmp_path)
    page = DOCS / "introduction.md"
    (block,) = _blocks(page, "python")
    ns: dict = {"__name__": "introduction"}
    exec(compile(block, str(page), "exec"), ns)
    expected = {"cubic": (9.4, 1.5), "octet": (4.4, 7.2), "kelvin": (5.8, 4.0)}
    for name, (edge, diagonal) in expected.items():
        assert ns["moduli"][name] == pytest.approx((edge, diagonal), abs=0.05), name
    assert (tmp_path / "introduction_lattices.png").is_file()


def test_the_figures_of_the_introduction_are_there():
    """The figures of docs/_static/intro are those that the introduction shows."""
    text = (DOCS / "introduction.md").read_text(encoding="utf-8")
    shown = set(re.findall(r"_static/intro/([\w.-]+\.png)", text))
    folder = DOCS / "_static" / "intro"
    assert shown and {p.name for p in folder.glob("*.png")} == shown
    for name in shown:
        assert (folder / name).stat().st_size < 400_000


def test_first_study_of_the_readme_is_that_of_the_landing_page():
    assert _blocks(README, "python") == _blocks(DOCS / "index.md", "python")


#: The pages that give ``morphogen`` commands (the README among them)
PAGES_WITH_COMMANDS = [
    "index.md", "introduction.md", "installation.md", "tutorial.md", "tutorial_rve.md",
    "tutorial_interface.md", "howto.md", "gallery.md", "measures.md",
    "properties.md", "physics.md", "behaviours.md", "fracture.md", "rve.md",
    "laser.md", "dynamics.md", "running.md", "interop.md", "configuration.md", "structures.md",
    "verification.md",
    "../README.md",
]  # fmt: skip


@pytest.mark.parametrize("page", PAGES_WITH_COMMANDS)
def test_commands_of_the_pages_parse(page):
    parser = cli.build_parser()
    commands = []
    for block in _blocks(DOCS / page, "bash"):
        for line in block.replace("\\\n", " ").splitlines():  # continuations joined
            for part in line.split("&&"):
                words = shlex.split(part, comments=True)
                if words and words[0] == "morphogen":
                    commands.append(words)
    assert commands, page
    for words in commands:
        args = parser.parse_args(words[1:])
        assert callable(args.func), words
    if page == "howto.md":
        assert {"run", "status", "submit", "merge", "db", "ashby"} <= {w[1] for w in commands}
