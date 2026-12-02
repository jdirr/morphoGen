"""Meshes for LS-DYNA and ANSYS (theory.md §146)."""

import numpy as np
import pytest

import morphogen as mg
from morphogen import io, pipeline
from morphogen.config import load_config
from morphogen.homogenization import Material
from morphogen.io.structural import read_lsdyna, write_ansys, write_lsdyna
from morphogen.mesh.voxel import voxel_mesh
from morphogen.models.boolean import BooleanSpheres

STEEL = Material(young=210e3, poisson=0.3, density=7.85e-9)
RESIN = Material(young=3e3, poisson=0.35)


def _voxels():
    micro = BooleanSpheres(radius=0.25, volume_fraction=0.3).generate(mg.Domain.cube(1.0), 1)
    return voxel_mesh(micro.voxelize(shape=6))


def _tetrahedra():
    from morphogen.mesh.tetra import TetMesh

    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=float)
    elements = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    return TetMesh(nodes, elements, np.array([0, 1]), np.zeros(3), np.ones(3))


def test_lsdyna_voxels(tmp_path):
    """A voxel mesh: its nodes and bricks read back as written, a part per phase, the
    elastic materials, the sets of the faces; fixed fields of eight columns."""
    mesh = _voxels()
    path = write_lsdyna(tmp_path / "v.k", mesh, materials={0: RESIN, 1: STEEL})
    back = read_lsdyna(path)
    assert np.allclose(back["nodes"], mesh.nodes, atol=1e-8)
    assert np.array_equal(back["elements"], mesh.elements + 1)
    assert np.array_equal(back["parts"], mesh.phase + 1)
    text = path.read_text()
    assert text.startswith("*KEYWORD") and text.rstrip().endswith("*END")
    assert "*MAT_ELASTIC\n2,7.85e-09,210000,0.3" in text
    assert "*MAT_ELASTIC\n1,1,3000,0.35" in text  # a density of 1 when none is given
    assert text.count("*PART") == 2 and "*SECTION_SOLID\n1,1" in text
    assert text.count("*SET_NODE_LIST_TITLE") == 6
    lines = text.splitlines()
    first = lines.index("*ELEMENT_SOLID") + 1
    assert len(lines[first]) == 80  # EID, PID and eight nodes of eight columns


def test_lsdyna_tetrahedra(tmp_path):
    """Tetrahedra of four nodes repeat their fourth node; ELFORM 10; no material: a
    comment; quadratic tetrahedra refused."""
    mesh = _tetrahedra()
    path = write_lsdyna(tmp_path / "t.k", mesh)
    back = read_lsdyna(path)
    assert back["elements"].tolist() == [[1, 2, 3, 4, 4, 4, 4, 4], [2, 3, 4, 5, 5, 5, 5, 5]]
    text = path.read_text()
    assert "*SECTION_SOLID\n1,10" in text and "to be defined" in text
    from morphogen.mesh.tetra import TetMesh

    quadratic = TetMesh(mesh.nodes, np.hstack([mesh.elements] * 3)[:, :10], mesh.phase,
                        mesh.lower, mesh.upper)  # fmt: skip
    with pytest.raises(ValueError, match="10-node"):
        write_lsdyna(tmp_path / "q.k", quadratic)


def test_ansys(tmp_path):
    """An APDL input: the element type of each mesh, the materials, a node and an element
    command each, the components of the faces; EMORE for the nodes beyond eight."""
    mesh = _voxels()
    path = io.save_mesh(mesh, tmp_path / "v.ans", materials={1: STEEL})
    text = path.read_text()
    assert "/PREP7" in text and "ET,1,SOLID185" in text and text.rstrip().endswith("FINISH")
    assert "MP,EX,2,210000" in text and "MP,PRXY,2,0.3" in text and "MP,DENS,2,7.85e-09" in text
    nodes = [ln for ln in text.splitlines() if ln.startswith("N,")]
    elements = [ln for ln in text.splitlines() if ln.startswith("EN,")]
    assert len(nodes) == mesh.n_nodes and len(elements) == mesh.n_elements
    first = elements[0].split(",")
    assert len(first) == 10
    for face in ("X0", "X1", "Y0", "Y1", "Z0", "Z1"):
        assert f"CM,{face},NODE" in text
    from morphogen.mesh.tetra import TetMesh

    tets = _tetrahedra()
    assert "ET,1,SOLID285" in write_ansys(tmp_path / "t.ans", tets).read_text()
    mids = np.arange(5, 11).reshape(1, 6) % 5
    quadratic = TetMesh(tets.nodes, np.hstack([tets.elements[:1], mids]), tets.phase[:1],
                        tets.lower, tets.upper)  # fmt: skip
    text = write_ansys(tmp_path / "q.ans", quadratic).read_text()
    assert "ET,1,SOLID187" in text and "EMORE," in text


def test_in_a_run(tmp_path):
    """A run writes its voxel mesh for LS-DYNA and ANSYS with the materials of its
    homogenization."""
    config = {
        "model": {"type": "boolean_spheres", "radius": 0.25, "volume_fraction": 0.3},
        "domain": {"size": 1.0, "periodic": True},
        "voxels": {"shape": 8},
        "seed": 1,
        "outputs": {"directory": str(tmp_path), "name": "spheres", "mesh": ["k", "ans"]},
    }
    outdir = pipeline.run(load_config(config))
    assert list(outdir.rglob("spheres*.k")) and list(outdir.rglob("spheres*.ans"))
