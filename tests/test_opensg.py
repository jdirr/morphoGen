"""The structure genomes of OpenSG (morphogen.io.opensg): the files that morphoGen writes and
reads back (meshes of tetrahedra and of triangles, the materials and their frames, voids,
the reference plane of a plate and the axis of a beam), the conventions of OpenSG's files
(Gmsh's order of the nodes, 1-based elements, materials by element sets, the frames by their
components along y2, y3, y1, the layups of plies), morphoGen's problems of an SG (a strip
for the line elements, voxels for a regular grid, the cell of a plate of a 2-D SG), the
results of a run (``.out``), the runs by a stand-in of the program and the command
``morphogen opensg``; with OpenSG installed, the laws of the cells that morphoGen writes."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

from helpers import box_mesh
from morphogen import cli
from morphogen.homogenization import Material
from morphogen.homogenization.apparent import (
    conductivity_tensor,
    make_problem,
    stiffness_tensor,
    thermal_expansion,
)
from morphogen.homogenization.materials import rotate_stiffness
from morphogen.homogenization.plates import plate_cell, plate_stiffness
from morphogen.io import opensg
from morphogen.io.opensg import (
    CYCLIC,
    IDENTITY,
    moved_stiffness,
    opensg_executable,
    read_blocks,
    read_opensg,
    read_opensg_output,
    run_opensg,
    voigt_rotation,
    write_opensg,
)
from morphogen.mesh.triangles import TriMesh, rectangle_mesh
from morphogen.orientations import euler_to_matrix

PLY = opensg._engineering_stiffness([140e3, 10e3, 10e3, 5e3, 5e3, 3.5e3, 0.3, 0.3, 0.45])
MATERIALS = {
    1: Material(stiffness=PLY, conductivities=np.diag([5.0, 0.5, 0.5]),
                expansion=(-1e-6, 3e-5, 3e-5), density=1.6e-9),
    2: Material(young=3.5e3, poisson=0.35, conductivity=0.2, expansion=6e-5, density=1.2e-9),
    3: Material(young=70e3, poisson=0.3, conductivity=150.0, expansion=2.3e-5, density=2.7e-9),
}  # fmt: skip


def _relative(a, b):
    return float(np.abs(np.asarray(a) - b).max() / np.abs(b).max())


@pytest.fixture(scope="module")
def cell():
    """A cell of a plate: two skins of the ply turned by 30 and -60 degrees over a core of a
    matrix with an insert, 10-node tetrahedra."""
    plane = rectangle_mesh((0.0, 0.0), (1.0, 1.0), (3, 3), phase=1, order=2)
    centre = plane.nodes[plane.elements[:, :3]].mean(axis=1)
    core = np.where(np.all(np.abs(centre - 0.5) < 0.2, axis=1), 3, 2)
    return plate_cell(plane, [-0.5, -0.4, 0.4, 0.5], phases=[1, core, 1],
                      orientations=[30.0, None, -60.0])  # fmt: skip


def _section(order=1):
    plane = rectangle_mesh((0.0, 0.0), (1.0, 1.0), (4, 4), phase=2, order=order)
    centre = plane.nodes[plane.elements[:, :3]].mean(axis=1)
    fibre = np.hypot(*(centre - 0.5).T) < 0.3
    return TriMesh(plane.nodes, plane.elements, np.where(fibre, 1, 2), plane.lower, plane.upper,
                   periodic=True, cell=fibre.astype(int),
                   orientations=np.array([[0.0, 0.0, 0.0], [20.0, 35.0, 10.0]]))  # fmt: skip


def test_voigt_rotation_is_that_of_morphogen():
    """The rotation of a stiffness by the axes of a material (columns of r) is morphoGen's
    turn of a crystal by its Bunge angles (r = g^T)."""
    euler = np.array([37.0, 71.0, 12.0])
    g = euler_to_matrix(euler)[0]
    k = voigt_rotation(g.T)
    np.testing.assert_allclose(k @ PLY @ k.T, rotate_stiffness(PLY, euler), rtol=0, atol=1e-9)
    np.testing.assert_allclose(voigt_rotation(np.eye(3)), np.eye(6))


@pytest.mark.parametrize("model", ["solid", "plate"])
def test_cells_written_and_read_back(tmp_path, cell, model):
    """A cell of tetrahedra written as an SG and read back: the same nodes (the reference
    plane of a plate at z = 0), elements and materials of each element in the axes of the
    sample (the frames of the plies), the same apparent stiffness, expansion and
    conductivity, and the same plate."""
    path = write_opensg(tmp_path / f"{model}.yaml", cell, MATERIALS, model=model)
    text = path.read_text()
    assert f"n_model: {opensg.MODELS[model]}" in text and "orientation:" in text
    assert ("omega: 1.0" in text) == (model == "solid")
    sg = read_opensg(path)
    assert (sg.model, sg.dim, sg.n_elements, sg.axes) == (model, 3, cell.n_elements, IDENTITY)
    mesh, materials = sg.to_morphogen()
    np.testing.assert_allclose(mesh.nodes, cell.nodes)  # the middle of the cell is z = 0
    np.testing.assert_array_equal(mesh.elements, cell.elements)
    # each element's stiffness in the axes of the sample, as morphoGen turns it
    euler = cell.orientations[cell.cell]
    for e in (0, cell.n_elements // 2, cell.n_elements - 1):
        mine = MATERIALS[int(cell.phase[e])].matrix("elastic", euler[e])
        theirs = materials[int(mesh.phase[e])].matrix("elastic")
        np.testing.assert_allclose(theirs, mine, rtol=0, atol=1e-8 * np.abs(mine).max())
    if model == "solid":
        for physics, tensor in (("elastic", stiffness_tensor), ("thermal", conductivity_tensor)):
            a, _ = tensor(make_problem(cell, MATERIALS, physics, "periodic", tol=1e-12))
            b, _ = tensor(make_problem(mesh, materials, physics, "periodic", tol=1e-12))
            assert _relative(b, a) < 1e-9
        a, _ = thermal_expansion(make_problem(cell, MATERIALS, "elastic", "periodic", tol=1e-12))
        b, _ = thermal_expansion(make_problem(mesh, materials, "elastic", "periodic", tol=1e-12))
        assert _relative(b, a) < 1e-9
    else:
        a = plate_stiffness(cell, MATERIALS, tol=1e-12)
        b = plate_stiffness(mesh, materials, reference=0.0, tol=1e-12)
        assert _relative(b["tensor"], a["tensor"]) < 1e-9
        assert _relative(b["thermal_resultants"], a["thermal_resultants"]) < 1e-9


def test_sections_and_beams_written_and_read_back(tmp_path):
    """A mesh of the plane as the SG of a solid (its frames by their components along
    (y2, y3, y1), morphoGen's (x, y, z)), of a plate (thickness along y, moved to its
    middle) and of a beam (the axis through the centre of the section); a beam of
    tetrahedra along x written with its axis as the third column."""
    section = _section()
    sg = read_opensg(write_opensg(tmp_path / "s.yaml", section, MATERIALS, model="solid"))
    assert (sg.dim, sg.axes, sg.element_types()) == (2, CYCLIC, ["tri3"])
    mesh, materials = sg.to_morphogen()
    assert isinstance(mesh, TriMesh)
    for physics, tensor in (("elastic", stiffness_tensor), ("thermal", conductivity_tensor)):
        a, _ = tensor(make_problem(section, MATERIALS, physics, "periodic", tol=1e-12))
        b, _ = tensor(make_problem(mesh, materials, physics, "periodic", tol=1e-12))
        assert _relative(b, a) < 1e-9
    plate = read_opensg(write_opensg(tmp_path / "p.yaml", section, MATERIALS, model="plate"))
    assert plate.model == "plate" and plate.nodes[:, 1].min() == pytest.approx(-0.5)
    beam = read_opensg(write_opensg(tmp_path / "b.yaml", section, MATERIALS, model="beam",
                                    refined=True, origin=(0.25, 0.0)))  # fmt: skip
    assert (beam.model, beam.refined) == ("beam", True)
    np.testing.assert_allclose(beam.nodes.min(axis=0), [-0.25, 0.0])
    prism = box_mesh((2, 2, 3), upper=(1.5, 1.0, 0.5), phase=lambda c: 1 + (c[:, 1] > 0.5))
    text = write_opensg(tmp_path / "x.yaml", prism, MATERIALS, model="beam", axis=0,
                        aperiodic=True).read_text()  # fmt: skip
    assert "aperiodic: 1" in text
    sg = read_opensg(tmp_path / "x.yaml")
    np.testing.assert_allclose(sg.nodes.min(axis=0), [-0.5, -0.25, 0.0])  # (y, z, x) of the box
    np.testing.assert_allclose(sg.nodes.max(axis=0), [0.5, 0.25, 1.5])
    np.testing.assert_allclose(sg.solver_nodes().max(axis=0), [1.5, 0.5, 0.25])


def test_voids_and_errors(tmp_path, cell):
    """Voids are left out of the SG (their nodes too); a whole periodic cell, missing
    materials, a mix of elastic and conducting materials, a refined solid are refused."""
    void = {**MATERIALS, 3: Material(void=True)}
    sg = read_opensg(write_opensg(tmp_path / "v.yaml", cell, void))
    assert sg.n_elements == int(np.sum(cell.phase != 3))
    assert len(sg.nodes) == len(np.unique(cell.elements[cell.phase != 3]))
    assert sg.omega == pytest.approx(1.0)
    with pytest.raises(ValueError, match="no materials"):
        write_opensg(tmp_path / "e.yaml", cell, {1: MATERIALS[1]})
    with pytest.raises(ValueError, match="elastic constants for every"):
        write_opensg(tmp_path / "e.yaml", cell, {**MATERIALS, 2: Material(conductivity=1.0)})
    with pytest.raises(ValueError, match="refined"):
        write_opensg(tmp_path / "e.yaml", cell, MATERIALS, refined=True)
    with pytest.raises(ValueError, match="model"):
        write_opensg(tmp_path / "e.yaml", cell, MATERIALS, model="shell")
    with pytest.raises(TypeError):
        write_opensg(tmp_path / "e.yaml", "mesh", MATERIALS)


# -- OpenSG's own files ----------------------------------------------------------------------

#: A 2-D SG of the files of OpenSG's tests: 1-based elements, list-form materials by element
#: sets, the solver's identity frame written along (y2, y3, y1), a ply angle
SECTION_FILE = """\
msg: solid      # comment
n_model: 3
refined: 0
materials:
- name: matrix
  density: 1200.0
  cte: 6.0e-05
  elastic:
    E: [3500.0, 3500.0, 3500.0]
    G: [1296.2962962962963, 1296.2962962962963, 1296.2962962962963]
    nu: [0.35, 0.35, 0.35]
- name: fibre
  conductivity: [10.0, 2.0, 2.0]
  elastic: {E: [140000.0, 10000.0, 10000.0], G: [5000.0, 5000.0, 3500.0], nu: [0.3, 0.3, 0.45]}
  angle: 30.0
nodes:
- [0.0 0.0 0.0]
- [1.0 0.0 0.0]
- [1.0 1.0 0.0]
- [0.0 1.0 0.0]
- [0.5 0.5 0.0]
elements:
- [1 2 5]
- [2 3 5]
- [3 4 5]
- [4 1 5]
orientation:
- [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
- [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
- [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
- [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
sets:
  element:
  - name: matrix
    labels: [1, 3]
  - name: fibre
    labels:
    - 2
    - 4
"""


def test_the_files_of_opensg(tmp_path):
    """OpenSG's conventions: 1-based elements, materials named by element sets, the frames
    by their components along (y2, y3, y1) (the identity of the solver as [0 0 1 1 0 0 0 1
    0]), a ply turned about y3, a cte of one value, a conductivity of three."""
    path = tmp_path / "section.yaml"
    path.write_text(SECTION_FILE)
    sg = read_opensg(path)
    assert (sg.model, sg.dim, sg.element_types()) == ("solid", 2, ["tri3"])
    np.testing.assert_array_equal(sg.material, [1, 2, 1, 2])
    np.testing.assert_allclose(sg.frames, np.repeat(np.eye(3)[None], 4, axis=0))
    assert sg.materials[1].isotropic is None and not sg.materials[1].oriented()
    assert sg.materials[2].angle == 30.0 and sg.materials[2].oriented()
    np.testing.assert_allclose(sg.materials[1].expansion, [6e-5] * 3 + [0] * 3)
    turned = sg.rotations()[1]
    np.testing.assert_allclose(turned[:, 0], [np.cos(np.pi / 6), np.sin(np.pi / 6), 0.0])
    mesh, materials = sg.to_morphogen()
    # the fibres along y1 of OpenSG are z of the plane, turned 30 degrees towards y2 = x
    c = materials[2].matrix("elastic")
    r = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]) @ turned
    k = voigt_rotation(r)
    np.testing.assert_allclose(c, k @ sg.materials[2].stiffness @ k.T, atol=1e-8 * c.max())
    assert materials[1].young == pytest.approx(3500.0) and materials[1].poisson == 0.35
    # a tetrahedron of 10 nodes in Gmsh's order, a layup of plies
    tet = tmp_path / "tet.yaml"
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    mids = [(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)]  # Gmsh's mid-edge nodes
    all_nodes = np.vstack([nodes, [(nodes[a] + nodes[b]) / 2 for a, b in mids]])
    tet.write_text("n_model: 3\nnodes:\n" + "".join(f"- [{x}, {y}, {z}]\n" for x, y, z in all_nodes)
                   + "cells:\n- [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]\nmaterials:\n"
                   "  1: {type: 0, E: 1.0, nu: 0.25}\n")  # fmt: skip
    mesh, _ = read_opensg(tet).to_morphogen()
    assert mesh.order == 2 and not mesh.curved and mesh.volumes()[0] == pytest.approx(1 / 6)
    layup = tmp_path / "layup.yaml"
    layup.write_text(
        "n_model: 2\nrefined: 0\nmsg: solid\nsg: {reference_fraction: 0.25}\n"
        "nodes:\n" + "".join(f"- [{z}]\n" for z in np.linspace(0, 2, 9))
        + "elements:\n- [1, 2, 3, 4, 5]\n- [5, 6, 7, 8, 9]\n"
        "materials:\n- name: ply\n  elastic: {E: [140.0, 10.0, 10.0], G: [5.0, 5.0, 3.5], "
        "nu: [0.3, 0.3, 0.45]}\n  cte: [1.0e-6, 3.0e-5, 3.0e-5]\n"
        "sets:\n  element:\n  - {name: p1, labels: [1]}\n  - {name: p2, labels: [2]}\n"
        "sections:\n- {elementSet: p1, material: ply, angle: 0.0, thickness: 1.0}\n"
        "- {elementSet: p2, material: ply, angle: 90.0, thickness: 1.0}\n"
    )  # fmt: skip
    sg = read_opensg(layup)
    assert sg.layers() == [(-0.5, 0.5, 1, 0.0), (0.5, 1.5, 1, 90.0)]
    laminate, middle = sg.laminate()
    assert middle == pytest.approx(0.5) and laminate.code() == "[0/90]"
    abd = moved_stiffness(laminate.abd, middle)
    q = np.diag(laminate.abd[:3, :3])
    assert abd[0, 3] == pytest.approx(laminate.abd[0, 3] + 0.5 * laminate.abd[0, 0])
    assert q[0] == pytest.approx(q[1])
    strip, materials = sg.to_morphogen()
    assert isinstance(strip, TriMesh) and strip.n_elements == 4 and sorted(materials) == [1, 2]


def test_the_problems_of_an_sg(tmp_path):
    """A 1-D SG: a strip of triangles whose problems are those of the line (the
    conductivities of layers, harmonic across and arithmetic along); a regular grid of
    quadrilaterals: one voxel across, those of the bilinear elements; quadrilaterals cut
    into triangles on request; the cell of a plate of a 2-D SG: one layer of tetrahedra in
    OpenSG's axes."""
    line = tmp_path / "line.yaml"
    line.write_text("n_model: 3\nnodes:\n- [0.0]\n- [0.25]\n- [1.0]\ncells:\n- [0, 1]\n- [1, 2]\n"
                    "mat_id: [1, 2]\nmaterials:\n  1: {conductivity: 10.0}\n"
                    "  2: {conductivity: 1.0}\n")  # fmt: skip
    strip, materials = read_opensg(line).to_morphogen()
    k, _ = conductivity_tensor(make_problem(strip, materials, "thermal", "periodic", tol=1e-12))
    np.testing.assert_allclose(np.diag(k), [3.25, 1 / (0.025 + 0.75), 3.25], rtol=1e-10)
    grid = tmp_path / "grid.yaml"
    xs = np.linspace(0, 1, 4)
    nodes = np.array([[x, y] for y in xs for x in xs])
    quads = [[j * 4 + i, j * 4 + i + 1, (j + 1) * 4 + i + 1, (j + 1) * 4 + i]
             for j in range(3) for i in range(3)]  # fmt: skip
    grid.write_text(
        "n_model: 2\nrefined: 0\nnodes:\n" + "".join(f"- [{x}, {y}]\n" for x, y in nodes)
        + "cells:\n" + "".join(f"- {q}\n" for q in quads)
        + "mat_id: [1, 1, 1, 1, 2, 1, 1, 1, 1]\nmaterials:\n  1: {E: 10.0, nu: 0.3}\n"
        "  2: {E: 1.0, nu: 0.3}\n"
    )  # fmt: skip
    sg = read_opensg(grid)
    assert sg.regular()
    image, materials = sg.to_morphogen()
    assert image.data.shape == (3, 3, 1) and image.data[1, 1, 0] == 2
    split, _ = sg.to_morphogen(voxels=False, split=True)
    assert isinstance(split, TriMesh) and split.n_elements == 18
    with pytest.raises(ValueError, match="split"):
        sg.to_morphogen(voxels=False)
    cell, materials = sg.plate_cell(split=True)
    assert cell.n_elements == 54 and np.allclose(cell.upper[1:], [1.0, 1.0])
    with pytest.raises(ValueError, match="2-D SG"):
        read_opensg(line).plate_cell()


def _rows(matrix) -> str:
    """The rows of a matrix as OpenSG prints them (``%.7E`` in 19 characters)."""
    return "".join("".join(f"{v:19.7E}" for v in row) + "\n" for row in np.atleast_2d(matrix))


LAW = np.diag([2.0, 2.0, 1.0, 3.0, 3.0, 1.0, 4.0, 4.0])
LAW[0, 1] = LAW[1, 0] = 0.1
OUT = (
    " OpenSG msg-solid plate model\n Date:   2026-12-16T14:01:02\n Solver: direct\n\n"
    " The Effective Reissner-Mindlin Stiffness Matrix\n --------------------------------\n"
    + _rows(LAW)
    + "\n The Effective Thermal Stress Resultants per Unit Temperature Change\n"
    " ----------------------------------------------------------\n"
    + "".join(f"  {name:9s}= {v:15.7E}\n" for name, v in zip(
        ("N11T", "N22T", "N12T", "M11T", "M22T", "M12T", "Q1T", "Q2T"),
        (618.18846, 618.18846, 0, 0, 0, 0, 0, 0), strict=True))
    + "\n Effective Mass Matrix =\n --------------------------------\n"
    + _rows(2.95 * np.eye(2))
    + "\n Mass Center Location     1.5932259E-017\n Mass per unit area     2.9500000E+000\n"
    " Mass moments of inertia i11=i22     6.2120833E-005\n\n Time taken: 2.59 sec\n"
)  # fmt: skip


def test_results_of_a_run(tmp_path):
    """The blocks of ``.out`` (matrices, named values, labelled lines): the law and its
    name, the thermal resultants, the mass matrix and properties, the time."""
    path = tmp_path / "plate.out"
    path.write_text(OUT)
    out = read_opensg_output(path)
    assert (out.model, out.law) == ("plate", "Reissner-Mindlin")
    assert out.stiffness.shape == (8, 8) and out.stiffness[0, 1] == 0.1
    np.testing.assert_allclose(out.thermal_resultants[:2], [618.18846] * 2)
    assert out.mass.shape == (2, 2) and out.seconds == 2.59
    assert out.values["Mass per unit area"] == 2.95
    assert out.values["Mass moments of inertia i11=i22"] == pytest.approx(6.2120833e-5)
    assert "Date" not in " ".join(out.values)
    blocks, values, notes = read_blocks("Title\n-----\n a = 1.0\n b = 2.5E+000\n\nlabel: 3\n")
    assert blocks == {"Title": {"a": 1.0, "b": 2.5}} and values == {"label": 3.0} and not notes


def _stand_in(tmp_path, fail=False):
    """A stand-in of the program opensg: it writes the ``.out`` above beside the SG given
    (or fails)."""
    script = tmp_path / "opensg_stand_in.py"
    script.write_text(
        "import sys, pathlib\n"
        f"OUT = {OUT!r}\n"
        "path = pathlib.Path(sys.argv[1])\n"
        "print('OpenSG stand-in', path)\n"
        f"if {fail}:\n"
        "    print('Traceback: an error'); sys.exit(1)\n"
        "path.with_suffix('.out').write_text(OUT)\n"
    )
    return [sys.executable, str(script)]


def test_runs_and_commands(tmp_path, cell, monkeypatch, capsys):
    """run_opensg: the program (MORPHOGEN_OPENSG, or opensg on the PATH) run on the SG in
    its directory, its output kept, the results read; a run that fails raised with the end
    of its output; the command morphogen opensg export, run and read."""
    path = write_opensg(tmp_path / "plate.yaml", cell, MATERIALS, model="plate", refined=True)
    out = run_opensg(path, opensg=_stand_in(tmp_path))
    assert out.law == "Reissner-Mindlin" and "stand-in" in (tmp_path / "plate.log").read_text()
    with pytest.raises(RuntimeError, match="an error"):
        run_opensg(path, opensg=_stand_in(tmp_path, fail=True))
    monkeypatch.setenv("MORPHOGEN_OPENSG", "/opt/opensg/bin/opensg")
    assert opensg_executable() == "/opt/opensg/bin/opensg"
    monkeypatch.delenv("MORPHOGEN_OPENSG")
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    assert opensg_executable() is None and opensg.opensg_version() == ""
    with pytest.raises(RuntimeError, match="OpenSG not found"):
        run_opensg(path)
    from morphogen import io

    io.save_mesh(cell, tmp_path / "cell.vtu")
    materials = [
        "1=young:70e3,poisson:0.3,conductivity:150",
        "2=young:3.5e3,poisson:0.35,conductivity:0.2",
        "3=young:70e3,poisson:0.3,conductivity:150",
    ]
    assert cli.main(["opensg", "export", str(tmp_path / "cell.vtu"), "--material", *materials,
                     "--periodic", "--model", "plate", "--refined", "-o",
                     str(tmp_path / "cmd")]) == 0  # fmt: skip
    assert "opensg cell.yaml" in capsys.readouterr().out
    sg = read_opensg(tmp_path / "cmd" / "cell.yaml")
    assert (sg.model, sg.refined, sg.n_elements) == ("plate", True, cell.n_elements)
    if os.name == "posix":
        program = tmp_path / "opensg"
        words = " ".join(f'"{w}"' for w in _stand_in(tmp_path))
        program.write_text(f'#!/bin/sh\nexec {words} "$@"\n')
        program.chmod(0o755)
        monkeypatch.setenv("MORPHOGEN_OPENSG", str(program))
        assert cli.main(["opensg", "run", str(tmp_path / "cmd" / "cell.yaml"), "--json"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["law"] == "Reissner-Mindlin" and len(result["stiffness"]) == 8
    (tmp_path / "cmd" / "cell.out").write_text(OUT)
    assert cli.main(["opensg", "read", str(tmp_path / "cmd" / "cell.yaml")]) == 0
    assert "Reissner-Mindlin" in capsys.readouterr().out


@pytest.mark.skipif(opensg_executable() is None,
                    reason="OpenSG (opensg, or MORPHOGEN_OPENSG) not found")  # fmt: skip
def test_with_opensg(tmp_path, cell):
    """The SGs that morphoGen writes run by OpenSG itself: the classical part of the law of
    a plate and its thermal resultants, the stiffness, expansion and conductivity of a solid
    of tetrahedra and of a section of triangles, those of morphoGen on the same meshes to
    the eight digits that OpenSG prints; the transverse shear of the plate, another theory,
    within 2 %."""
    out = run_opensg(write_opensg(tmp_path / "plate.yaml", cell, MATERIALS, model="plate",
                                  refined=True))  # fmt: skip
    plate = plate_stiffness(cell, MATERIALS, shear=True, tol=1e-12)
    assert _relative(out.stiffness[:6, :6], plate["tensor"]) < 1e-6
    assert _relative(out.thermal_resultants[:6], -plate["thermal_resultants"]) < 1e-6
    assert _relative(np.diag(out.stiffness)[6:], np.diag(plate["shear_stiffness"])) < 0.02
    for name, sample, axes in (("solid", cell, IDENTITY), ("section", _section(2), CYCLIC)):
        out = run_opensg(write_opensg(tmp_path / f"{name}.yaml", sample, MATERIALS))
        c, _ = stiffness_tensor(make_problem(sample, MATERIALS, "elastic", "periodic", tol=1e-12))
        k, _ = conductivity_tensor(make_problem(sample, MATERIALS, "thermal", "periodic",
                                                tol=1e-12))  # fmt: skip
        from morphogen.validation.opensg_cases import to_opensg_axes

        assert _relative(out.stiffness, to_opensg_axes(c, axes)) < 1e-6
        assert _relative(out.conductivity, to_opensg_axes(k, axes)) < 1e-6
