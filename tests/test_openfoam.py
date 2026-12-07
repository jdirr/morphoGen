"""The meshes and cases of OpenFOAM (morphogen.io.openfoam): the polyMesh of voxels and of
conforming tetrahedra checked on its own (closed cells of the right volumes, the order and
orientation of the faces, the patches, the cyclic pairs), read back, the diffusion case run
by a stand-in of laplacianFoam (tests/fake_openfoam.py) against finite volumes on the
voxels of the image, the flow case and the reading of the results; the periodic flows at a
mean velocity and Forchheimer's law (theory.md §139), run by a law standing in for
OpenFOAM, and by OpenFOAM itself where it is found."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse import linalg as splinalg

import fake_openfoam as fof
import morphogen as mg
from helpers import box_mesh
from morphogen import cli, io, pipeline
from morphogen.config import ConfigError, load_config
from morphogen.io import openfoam as foam
from morphogen.io.openfoam import (
    FACES,
    REFERENCE,
    WALLS,
    cell_mean_velocities,
    fit_forchheimer,
    forchheimer,
    openfoam_found,
    polymesh,
    pressure_gradient,
    read_openfoam,
    read_polymesh,
    run_openfoam,
    write_openfoam,
    write_polymesh,
)


def _image(shape=(7, 6, 5), fraction=0.35, seed=0, spacing=(0.5, 0.4, 0.3)):
    rng = np.random.default_rng(seed)
    data = (rng.random(shape) < fraction).astype(np.uint8)  # phase 0: the pores
    return mg.VoxelImage(data, spacing=spacing, origin=(1.0, 2.0, 3.0), periodic=True)


def _check(mesh):
    """The polyMesh on its own: closed cells, owner < neighbour in the upper-triangular
    order, normals from the owner to the neighbour and outward, contiguous patches."""
    n_int = mesh.n_internal
    s = mesh.face_areas()
    closed = np.zeros((mesh.n_cells, 3))
    np.add.at(closed, mesh.owner, s)
    np.add.at(closed, mesh.neighbour, -s[:n_int])
    assert np.abs(closed).max() <= 1e-12 * np.abs(s).max()
    o, n = mesh.owner[:n_int], mesh.neighbour
    assert np.all(o < n)
    assert np.all((np.diff(o) > 0) | ((np.diff(o) == 0) & (np.diff(n) > 0)))
    vol = mesh.cell_volumes()
    assert np.all(vol > 0)
    centres = np.zeros((mesh.n_cells, 3))
    count = np.zeros(mesh.n_cells)
    fc = mesh.face_centres()
    np.add.at(centres, mesh.owner, fc)
    np.add.at(count, mesh.owner, 1)
    np.add.at(centres, n, fc[:n_int])
    np.add.at(count, n, 1)
    centres /= count[:, None]
    assert np.all(np.einsum("ij,ij->i", s[:n_int], centres[n] - centres[o]) > 0)
    bo = mesh.owner[n_int:]
    assert np.all(np.einsum("ij,ij->i", s[n_int:], fc[n_int:] - centres[bo]) > 0)
    start = n_int
    for p in mesh.patches:
        assert p.start == start
        start += p.size
    assert start == len(mesh.faces)
    return vol


def _check_cyclic(mesh, axis, length):
    lo, hi = mesh.patch(FACES[2 * axis]), mesh.patch(FACES[2 * axis + 1])
    assert lo.type == hi.type == "cyclic" and lo.size == hi.size
    assert lo.entries["neighbourPatch"] == hi.name and hi.entries["neighbourPatch"] == lo.name
    a = mesh.points[mesh.faces[lo.start : lo.start + lo.size]]
    b = mesh.points[mesh.faces[hi.start : hi.start + hi.size]]
    shift = np.zeros(3)
    shift[axis] = length
    m = mesh.faces.shape[1]
    reverse = [0, *range(m - 1, 0, -1)]  # the reverse order from the same first point
    np.testing.assert_allclose(b, (a + shift)[:, reverse], atol=1e-12)
    # no transform given: OpenFOAM computes the translation from the faces
    assert not {"transform", "separationVector"} & (set(lo.entries) | set(hi.entries))


def test_voxel_polymesh():
    image = _image()
    pores = np.asarray(image.data) == 0
    for cyclic in ((), (1, 2), (0, 1, 2)):
        mesh = polymesh(image, (0,), cyclic=cyclic)
        vol = _check(mesh)
        np.testing.assert_allclose(vol, np.prod(image.spacing), rtol=1e-12)
        assert mesh.n_cells == pores.sum()
        np.testing.assert_array_equal(mesh.zones["phase0"], np.arange(mesh.n_cells))
        # the walls: the faces between a pore and a solid voxel, through the cyclic faces
        walls = sum(np.sum(pores & ~np.roll(pores, d, axis=a)) for a in range(3) for d in (1, -1))
        across = sum(
            np.sum(np.take(pores, 0, a) & ~np.take(pores, -1, a))
            + np.sum(np.take(pores, -1, a) & ~np.take(pores, 0, a))
            for a in range(3)
            if a not in cyclic
        )
        assert mesh.patch(WALLS).size == walls - across
        for a in range(3):
            if a in cyclic:
                _check_cyclic(mesh, a, image.spacing[a] * image.shape[a])
            else:
                assert mesh.patch(FACES[2 * a]).size == np.take(pores, 0, a).sum()
    with pytest.raises(ValueError, match="either cyclic or a symmetry"):
        polymesh(image, (0,), cyclic=(1,), symmetry=(1,))


def test_tetrahedral_polymesh():
    def phase(c):
        return (np.linalg.norm(c - [0.5, 0.6, 0.45], axis=1) < 0.3).astype(int)

    mesh = box_mesh((4, 3, 3), upper=(1.0, 1.2, 0.9), phase=phase, perturb=0.2)
    for cyclic in ((), (1, 2), (0, 1, 2)):
        poly = polymesh(mesh, (0,), cyclic=cyclic)
        vol = _check(poly)
        np.testing.assert_allclose(
            np.sort(vol), np.sort(np.abs(mesh.volumes()[mesh.phase == 0])), rtol=1e-12
        )
        for a in cyclic:
            _check_cyclic(poly, a, mesh.size[a])
        assert poly.patch(WALLS).type == "wall" and poly.patch(WALLS).size > 0
    both = polymesh(mesh.quadratic(), (0, 1))  # the corners of 10-node elements
    _check(both)
    assert both.patch(WALLS).size == 0
    assert sorted(both.zones) == ["phase0", "phase1"]
    assert len(both.zones["phase1"]) == int((mesh.phase == 1).sum())
    # whole periodic cells: their boundary is a patch, OUTER
    micro = mg.models.Voronoi(n_cells=5).generate(mg.Domain.cube(1.0, periodic=True), seed=2)
    from morphogen.mesh.conforming import conforming_mesh

    cells = conforming_mesh(micro, size=0.35, cells="whole")
    poly = polymesh(cells, np.unique(cells.phase))
    _check(poly)
    assert [p.name for p in poly.patches] == ["OUTER", WALLS]
    assert poly.patch("OUTER").size == len(cells.outer_faces())
    with pytest.raises(ValueError, match="whole cells"):
        polymesh(cells, np.unique(cells.phase), cyclic=(0,))


def test_files_read_back(tmp_path):
    mesh = polymesh(_image(), (0,), cyclic=(1, 2))
    files = write_polymesh(tmp_path, mesh)
    assert [f.name for f in files] == [
        "points",
        "faces",
        "owner",
        "neighbour",
        "boundary",
        "cellZones",
    ]
    owner = (tmp_path / "constant" / "polyMesh" / "owner").read_text()
    assert "class       labelList;" in owner and 'location    "constant/polyMesh";' in owner
    assert (
        f'note        "nPoints:{len(mesh.points)}  nCells:{mesh.n_cells}  '
        f'nFaces:{len(mesh.faces)}  nInternalFaces:{mesh.n_internal}";'
    ) in owner
    back = read_polymesh(tmp_path)
    np.testing.assert_allclose(back.points, mesh.points, rtol=1e-11)
    for name in ("faces", "owner", "neighbour"):
        np.testing.assert_array_equal(getattr(back, name), getattr(mesh, name))
    assert [(p.name, p.type, p.start, p.size) for p in back.patches] == [
        (p.name, p.type, p.start, p.size) for p in mesh.patches
    ]
    assert back.patch("YMIN").entries["neighbourPatch"] == "YMAX"
    assert back.patch("YMIN").entries["matchTolerance"] == "0.0001"
    np.testing.assert_array_equal(back.zones["phase0"], mesh.zones["phase0"])


def _direct_diffusivity(image, cyclic):
    """The effective diffusivity along x of the pores of an image by finite volumes on its
    voxels (the flux of two points between neighbours, half a voxel to the inlet and the
    outlet, no flux through the solid; the lateral faces periodic or closed)."""
    pores = np.asarray(image.data) == 0
    h = np.asarray(image.spacing, dtype=float)
    shape = pores.shape
    index = np.arange(pores.size).reshape(shape)
    rows, cols, vals = [], [], []
    rhs = np.zeros(pores.size)
    for a in range(3):
        area = np.prod(h) / h[a]
        coef = area / h[a]
        nb = np.roll(index, -1, axis=a)
        both = pores & np.roll(pores, -1, axis=a)
        if a not in cyclic:  # no coupling across the last layer
            last = [slice(None)] * 3
            last[a] = -1
            both[tuple(last)] = False
        i, j = index[both], nb[both]
        rows += [i, j, i, j]
        cols += [i, j, j, i]
        vals += [np.full(i.size, coef)] * 2 + [np.full(i.size, -coef)] * 2
    area = h[1] * h[2]
    for layer, value in ((0, 1.0), (-1, 0.0)):  # T = 1 at the inlet, 0 at the outlet
        i = index[layer][pores[layer]]
        rows.append(i)
        cols.append(i)
        vals.append(np.full(i.size, area / (0.5 * h[0])))
        rhs[i] += area / (0.5 * h[0]) * value
    k = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(pores.size, pores.size),
    )
    k = k + sparse.identity(pores.size) * 1e-14  # the solid voxels and the closed pores
    t = splinalg.spsolve(k.tocsc(), rhs)
    outlet = index[-1][pores[-1]]
    flux = np.sum(area / (0.5 * h[0]) * t[outlet])
    length, section = shape[0] * h[0], shape[1] * h[1] * shape[2] * h[2]
    return flux * length / section


def test_diffusion_case(tmp_path):
    """The case of the diffusion run by the stand-in of laplacianFoam: straight channels
    give their fraction exactly; a random medium the effective diffusivity of finite
    volumes on its voxels, with closed or periodic lateral faces."""
    data = np.ones((6, 5, 4), np.uint8)
    data[:, 1, 1] = data[:, 3, 2] = data[:, 0, 3] = 0
    channels = mg.VoxelImage(data, spacing=(0.5, 0.4, 0.3), periodic=True)
    for lateral in ("symmetryPlane", "cyclic"):
        case = tmp_path / f"channels_{lateral}"
        write_openfoam(
            case, channels, kind="diffusion", lateral=lateral, diffusivity=2.0, difference=3.0
        )
        result = fof.solve(case)
        run = read_openfoam(case)
        assert run.properties["relative_diffusivity"] == pytest.approx(0.15, rel=1e-12)
        assert run.properties["effective_diffusivity"] == pytest.approx(0.3, rel=1e-12)
        assert result["flux"]["XMIN"] == pytest.approx(-result["flux"]["XMAX"], rel=1e-12)
    image = _image((10, 8, 8), fraction=0.3, seed=1, spacing=(1.0, 1.0, 1.0))
    for lateral, cyclic in (("symmetryPlane", ()), ("cyclic", (1, 2))):
        case = tmp_path / f"random_{lateral}"
        export = write_openfoam(case, image, kind="diffusion", lateral=lateral)
        result = fof.solve(case)
        run = read_openfoam(case)
        direct = _direct_diffusivity(image, cyclic)
        assert run.properties["relative_diffusivity"] == pytest.approx(direct, rel=1e-10)
        assert result["flux"]["XMIN"] == pytest.approx(-result["flux"]["XMAX"], rel=1e-10)
        assert export.manifest["connected_fraction"] <= export.manifest["fraction"]
        text = (case / "system" / "controlDict").read_text()
        assert "application     laplacianFoam;" in text and "volIntegrate" in text


def test_closed_pores_left_out(tmp_path):
    data = np.ones((6, 5, 5), np.uint8)
    data[:, 2, 2] = 0  # a channel from the inlet to the outlet
    data[2, 2, 3] = 0  # a dead end on it: kept
    data[3, 0, 0] = data[3, 0, 1] = 0  # a closed pore: left out
    image = mg.VoxelImage(data, spacing=(1.0, 1.0, 1.0))
    export = write_openfoam(tmp_path, image, kind="flow", lateral="symmetryPlane")
    assert export.mesh.n_cells == 7
    assert export.manifest["fraction"] == pytest.approx(9 / data.size)
    whole = write_openfoam(
        tmp_path / "all", image, kind="flow", lateral="symmetryPlane", connected=False
    )
    assert whole.mesh.n_cells == 9
    with pytest.raises(ValueError, match="joins the inlet"):
        write_openfoam(tmp_path / "none", image, kind="flow", axis=1, lateral="symmetryPlane")


def test_flow_case(tmp_path):
    mesh = box_mesh(
        (4, 3, 3),
        upper=(1.0, 1.2, 0.9),
        phase=lambda c: (np.linalg.norm(c - 0.5, axis=1) < 0.3).astype(int),
    )
    export = write_openfoam(tmp_path, mesh, kind="flow", viscosity=1e-3, pressure_drop=2.0)
    assert export.manifest["lateral"] == "cyclic"  # a periodic mesh with matching faces
    names = sorted(str(p.relative_to(tmp_path)).replace("\\", "/") for p in export.files)
    for name in (
        "0/U",
        "0/p",
        "system/controlDict",
        "system/fvSchemes",
        "system/fvSolution",
        "constant/transportProperties",
        "constant/physicalProperties",
        "constant/momentumTransport",
        "constant/turbulenceProperties",
        "Allrun",
        "morphogen_openfoam.json",
    ):
        assert name in names
    u = (tmp_path / "0" / "U").read_text()
    p = (tmp_path / "0" / "p").read_text()
    for patch in export.mesh.patches:  # every patch has its condition
        assert f"    {patch.name}\n" in u and f"    {patch.name}\n" in p
    assert "type            noSlip;" in u
    assert "uniform 2;" in p and "uniform 0;" in p
    control = (tmp_path / "system" / "controlDict").read_text()
    assert (
        "application     simpleFoam;" in control
        and "solver          incompressibleFluid;" in control
    )
    assert "name            XMAX;" in control and "patch           XMAX;" in control
    assert "nNonOrthogonalCorrectors 2;" in (tmp_path / "system" / "fvSolution").read_text()
    assert (
        "nu              [0 2 -1 0 0 0 0] 0.001;"
        in (tmp_path / "constant" / "transportProperties").read_text()
    )
    manifest = json.loads((tmp_path / "morphogen_openfoam.json").read_text())
    assert manifest["area"] == pytest.approx(1.08) and manifest["length"] == 1.0
    # the outputs of the function object: the last flow rate gives the permeability
    folder = tmp_path / "postProcessing" / "flowRate" / "0"
    folder.mkdir(parents=True)
    (folder / "surfaceFieldValue.dat").write_text(
        "# Region type : patch XMAX\n# Faces  : 18\n# Time\tsum(phi)\n1\t1.0e-4\n57\t-2.16e-3\n"
    )
    run = read_openfoam(tmp_path)
    assert run.properties["flow_rate"] == pytest.approx(2.16e-3)
    assert run.properties["permeability"] == pytest.approx(1e-3 * 2.16e-3 * 1.0 / (1.08 * 2.0))
    assert run.properties["mean_velocity"] == pytest.approx(2.16e-3 / 1.08)


@pytest.mark.skipif(importlib.util.find_spec("vtk") is None, reason="VTK reads the polyMesh")
def test_read_by_vtk(tmp_path):
    """VTK's reader of OpenFOAM (vtkOpenFOAMReader): the cells, points, patches and volumes
    of a case of voxels and of one of tetrahedra, with cyclic patches."""
    import vtk
    from vtkmodules.util.numpy_support import vtk_to_numpy

    tets = box_mesh(
        (4, 3, 3),
        upper=(1.0, 1.2, 0.9),
        phase=lambda c: (np.linalg.norm(c - 0.5, axis=1) < 0.3).astype(int),
    )
    for name, sample in (("voxels", _image()), ("tetrahedra", tets)):
        export = write_openfoam(tmp_path / name, sample, kind="flow", lateral="cyclic")
        reader = vtk.vtkOpenFOAMReader()
        reader.SetFileName(str(tmp_path / name / f"{name}.foam"))
        reader.Update()
        reader.EnableAllPatchArrays()
        reader.Update()
        blocks = reader.GetOutput()
        internal = blocks.GetBlock(0)
        assert internal.GetNumberOfCells() == export.mesh.n_cells
        assert internal.GetNumberOfPoints() == len(export.mesh.points)
        patches = blocks.GetBlock(1)
        read = {
            patches.GetMetaData(i).Get(vtk.vtkCompositeDataSet.NAME()): patches.GetBlock(
                i
            ).GetNumberOfCells()
            for i in range(patches.GetNumberOfBlocks())
        }
        assert read == {p.name: p.size for p in export.mesh.patches if p.size}
        size = vtk.vtkCellSizeFilter()
        size.SetInputData(internal)
        size.SetComputeVolume(True)
        size.Update()
        volume = vtk_to_numpy(size.GetOutput().GetCellData().GetArray("Volume"))
        assert volume.sum() == pytest.approx(export.mesh.cell_volumes().sum(), rel=1e-6)


def test_runs_and_commands(tmp_path, capsys):
    """outputs.openfoam in a run (the pores of the image of each realization, or the
    conforming mesh), its errors; the commands morphogen openfoam export and read."""
    cfg = {
        "model": {"type": "boolean_spheres", "radius": 0.5, "volume_fraction": 0.3},
        "domain": {"size": 2.0, "periodic": True},
        "seed": 1,
        "voxels": {"shape": 10},
        "outputs": {"directory": str(tmp_path / "out"), "name": "sph",
                    "openfoam": {"kind": "diffusion", "diffusivity": 2.0}},
    }  # fmt: skip
    outdir = pipeline.run(load_config(cfg))
    case = outdir / "sph_0000_openfoam"
    manifest = json.loads((case / "morphogen_openfoam.json").read_text())
    assert manifest["kind"] == "diffusion" and manifest["lateral"] == "cyclic"
    fof.solve(case)
    run = read_openfoam(case)
    assert 0.0 < run.properties["relative_diffusivity"] < manifest["fraction"]
    for change, match in [
        ({"outputs": {**cfg["outputs"], "openfoam": {"kind": "boiling"}}}, "kind"),
        ({"outputs": {**cfg["outputs"], "openfoam": {"sample": "mesh"}}}, "mesh"),
        ({"outputs": {**cfg["outputs"], "openfoam": {"axis": 3}}}, "axis"),
    ]:
        with pytest.raises(ConfigError, match=match):
            load_config({**cfg, **change})
    dual = load_config({**cfg, "outputs": {**cfg["outputs"], "openfoam": {"dual": 1}}})
    assert dual.outputs.openfoam == {"dual": True}
    for change, match in [
        ({"kind": "diffusion", "velocity": 1.0}, "periodic flow"),
        ({"velocity": -1.0}, "velocity"),
        ({"convection": "upwind"}, "convection"),
    ]:
        with pytest.raises(ConfigError, match=match):
            load_config({**cfg, "outputs": {**cfg["outputs"], "openfoam": change}})
    periodic = {**cfg["outputs"], "openfoam": {"velocity": 0.5, "convection": "linearUpwind"},
                "directory": str(tmp_path / "periodic")}  # fmt: skip
    outdir = pipeline.run(load_config({**cfg, "outputs": periodic}))
    manifest = json.loads((outdir / "sph_0000_openfoam" / "morphogen_openfoam.json").read_text())
    assert manifest["velocity"] == 0.5 and manifest["convection"] == "linearUpwind"
    # the commands: an image exported (a flow), its outputs read back
    image = _image()
    io.save_image(image, tmp_path / "pores.vti")
    assert cli.main(["openfoam", "export", str(tmp_path / "pores.vti"), "--periodic",
                     "--viscosity", "0.01", "-o", str(tmp_path / "flow")]) == 0  # fmt: skip
    assert "./Allrun" in capsys.readouterr().out
    assert cli.main(["openfoam", "read", str(tmp_path / "flow")]) == 0
    assert "no outputs" in capsys.readouterr().out
    folder = tmp_path / "flow" / "postProcessing" / "flowRate" / "0"
    folder.mkdir(parents=True)
    (folder / "surfaceFieldValue.dat").write_text("# Time sum(phi)\n10 0.25\n")
    assert cli.main(["openfoam", "read", str(tmp_path / "flow"), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    length, area = 7 * 0.5, 6 * 0.4 * 5 * 0.3
    assert out["properties"]["permeability"] == pytest.approx(0.01 * 0.25 * length / area)
    assert out["lateral"] == "cyclic"


def _slit(n):
    """A slit between two plane walls, 0.25 < y < 0.75 of a box of 1 x 1 x 0.5, meshed with
    tetrahedra (the walls on planes of nodes): the fluid the phase 0."""
    return box_mesh(
        (n, n, n // 2),
        upper=(1.0, 1.0, 0.5),
        phase=lambda c: ((c[:, 1] < 0.25) | (c[:, 1] > 0.75)).astype(int),
    )


def test_dual_of_tetrahedra(tmp_path):
    """The flow through a tetrahedral mesh is solved on its polyhedral dual, which Allrun
    makes first with polyDualMesh in the options of either line of OpenFOAM; not the
    diffusion, nor voxels; checkMesh before the solver."""
    mesh = _slit(4)
    flow = write_openfoam(tmp_path / "flow", mesh, kind="flow")
    text = (tmp_path / "flow" / "Allrun").read_text()
    assert flow.manifest["dual"] and "polyDualMesh -overwrite 75" in text
    assert "    polyDualMesh 75 >" in text  # the Foundation's, which overwrites by default
    assert text.index("polyDualMesh") < text.index("checkMesh") < text.index("simpleFoam")
    # the tetrahedra kept for the next run, which makes the dual of them again
    assert "cp -r constant/polyMesh constant/polyMesh.tetrahedra" in text
    assert text.index("polyMesh.tetrahedra") < text.index("polyDualMesh")
    diffusion = write_openfoam(tmp_path / "diffusion", mesh, kind="diffusion")
    assert not diffusion.manifest["dual"]
    assert "polyDualMesh" not in (tmp_path / "diffusion" / "Allrun").read_text()
    assert write_openfoam(tmp_path / "forced", mesh, kind="diffusion", dual=True).manifest["dual"]
    assert not write_openfoam(tmp_path / "raw", mesh, kind="flow", dual=False).manifest["dual"]
    image = _image()
    assert not write_openfoam(tmp_path / "voxels", image).manifest["dual"]
    with pytest.raises(ValueError, match="dual"):
        write_openfoam(tmp_path / "no", image, dual=True)
    (tmp_path / "raw" / "log.checkMesh").write_text("...\nFailed 2 mesh checks.\n\nEnd\n")
    assert read_openfoam(tmp_path / "raw").mesh_check == "failed 2"
    (tmp_path / "raw" / "log.checkMesh").write_text("...\nMesh OK.\n\nEnd\n")
    assert read_openfoam(tmp_path / "raw").mesh_check == "OK"
    # run again, OpenFOAM writes <name>_0.dat beside the first output: the newest is read
    folder = tmp_path / "raw" / "postProcessing" / "flowRate" / "0"
    folder.mkdir(parents=True)
    (folder / "surfaceFieldValue.dat").write_text("# Time sum(phi)\n10 0.25\n")
    newer = folder / "surfaceFieldValue_0.dat"
    newer.write_text("# Time sum(phi)\n10 0.5\n")
    later = time.time() + 10.0
    os.utime(newer, (later, later))
    assert read_openfoam(tmp_path / "raw").properties["flow_rate"] == 0.5


@pytest.mark.skipif(os.name != "posix", reason="stand-ins of OpenFOAM's programs: sh scripts")
def test_run_openfoam(tmp_path, monkeypatch, capsys):
    """run_openfoam: Allrun run after the environment file sourced (stand-ins of checkMesh
    and laplacianFoam on its PATH), its logs, the results read; a solver that fails raises
    the end of its log; the command morphogen openfoam run."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tests = os.path.dirname(fof.__file__)
    (bin_dir / "checkMesh").write_text("#!/bin/sh\necho 'Mesh OK.'\necho\necho End\n")
    solver = (
        f'#!/bin/sh\n"{sys.executable}" -c "import sys; sys.path.insert(0, {tests!r}); '
        "import fake_openfoam; fake_openfoam.solve('.')\" || exit 1\necho End\n"
    )
    (bin_dir / "laplacianFoam").write_text(solver)
    for program in bin_dir.iterdir():
        program.chmod(0o755)
    environment = tmp_path / "bashrc"
    environment.write_text(f'export PATH="{bin_dir}:$PATH"\n')
    image = _image((10, 8, 8), fraction=0.3, seed=1, spacing=(1.0, 1.0, 1.0))
    case = tmp_path / "case"
    write_openfoam(case, image, kind="diffusion", lateral="cyclic")
    run = run_openfoam(case, environment=environment)
    assert run.mesh_check == "OK" and (case / "log.Allrun").is_file()
    direct = _direct_diffusivity(image, (1, 2))
    assert run.properties["relative_diffusivity"] == pytest.approx(direct, rel=1e-10)
    monkeypatch.setenv("MORPHOGEN_OPENFOAM", str(environment))
    assert openfoam_found()
    assert cli.main(["openfoam", "run", str(case), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mesh_check"] == "OK"
    assert out["properties"]["relative_diffusivity"] == pytest.approx(direct, rel=1e-10)
    (bin_dir / "laplacianFoam").write_text("#!/bin/sh\necho '--> FOAM FATAL ERROR: no T'\n")
    with pytest.raises(RuntimeError, match="FOAM FATAL ERROR"):
        run_openfoam(case)
    monkeypatch.delenv("MORPHOGEN_OPENFOAM")
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    assert not openfoam_found()
    with pytest.raises(RuntimeError, match="OpenFOAM not found"):
        run_openfoam(case)


@pytest.mark.skipif(os.name != "posix", reason="stand-ins of OpenFOAM's programs: sh scripts")
def test_run_the_package_of_debian(tmp_path, monkeypatch):
    """The package of Debian and Ubuntu, its solvers on the PATH that fail without the
    environment of its bashrc: run_openfoam sources it, unless an environment of OpenFOAM
    is set or named."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tests = os.path.dirname(fof.__file__)
    (bin_dir / "checkMesh").write_text("#!/bin/sh\necho 'Mesh OK.'\necho\necho End\n")
    (bin_dir / "laplacianFoam").write_text(
        '#!/bin/sh\nif [ -z "$WM_PROJECT_DIR" ]; then\n'
        "    echo \"--> FOAM FATAL ERROR: Could not find mandatory etc entry 'controlDict'\"\n"
        "    exit 1\nfi\n"
        f'"{sys.executable}" -c "import sys; sys.path.insert(0, {tests!r}); '
        "import fake_openfoam; fake_openfoam.solve('.')\" || exit 1\necho End\n"
    )
    shutil.copy(bin_dir / "laplacianFoam", bin_dir / "simpleFoam")  # that of the PATH first
    for program in bin_dir.iterdir():
        program.chmod(0o755)
    bashrc = tmp_path / "etc" / "bashrc"
    bashrc.parent.mkdir()
    bashrc.write_text(f'export WM_PROJECT_DIR="{tmp_path}"\n')
    monkeypatch.setattr(foam, "_DEBIAN_BIN", bin_dir)
    monkeypatch.setattr(foam, "_DEBIAN_ENVIRONMENT", bashrc)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.delenv("MORPHOGEN_OPENFOAM", raising=False)
    monkeypatch.delenv("WM_PROJECT_DIR", raising=False)
    image = _image((10, 8, 8), fraction=0.3, seed=1, spacing=(1.0, 1.0, 1.0))
    case = tmp_path / "case"
    write_openfoam(case, image, kind="diffusion", lateral="cyclic")
    assert foam._packaged_environment() == bashrc
    run = run_openfoam(case)
    direct = _direct_diffusivity(image, (1, 2))
    assert run.properties["relative_diffusivity"] == pytest.approx(direct, rel=1e-10)
    monkeypatch.setenv("WM_PROJECT_DIR", str(tmp_path))  # an environment of OpenFOAM set
    assert foam._packaged_environment() is None
    monkeypatch.delenv("WM_PROJECT_DIR")
    monkeypatch.setattr(foam, "_DEBIAN_BIN", tmp_path)  # the solvers of another installation
    assert foam._packaged_environment() is None
    with pytest.raises(RuntimeError, match="mandatory etc entry"):
        run_openfoam(case)


@pytest.mark.skipif(
    not openfoam_found(), reason="OpenFOAM (its environment, or MORPHOGEN_OPENFOAM) not found"
)
def test_with_openfoam(tmp_path):
    """The cases run by OpenFOAM itself: the flow through a slit of voxels, the permeability
    of finite volumes with the walls on the faces of the cells (n^2/12 + 1/6 per voxel of the
    slit, n voxels across), with symmetry planes and cyclic pairs, and between walls normal
    to z (wrong with the build v2412 of conda-forge); the diffusion through a
    random medium, that of the finite volumes on its voxels; on tetrahedra, the diffusion
    exact for a uniform gradient, and the flow through the slit solved on the polyhedral
    dual, converging at the second order to the exact Poiseuille flow. A build whose
    function objects cannot be read (v1912 of Ubuntu 24.04) gives the flow rates from the
    flux through the outlet, and the diffusion fails with the reason."""
    data = np.ones((6, 10, 3), np.uint8)
    data[:, 1:9, :] = 0  # the pores: 8 voxels between two walls
    slit = mg.VoxelImage(data, spacing=(1.0, 1.0, 1.0), periodic=True)
    found = set()
    for lateral in ("symmetryPlane", "cyclic"):
        case = tmp_path / f"slit_{lateral}"
        write_openfoam(case, slit, lateral=lateral, tolerance=1e-9, iterations=6000)
        run = run_openfoam(case)
        found.add(run.flow_rate_from)
        assert run.mesh_check == "OK"
        assert run.properties["permeability"] == pytest.approx(0.8 * (64 / 12 + 1 / 6), rel=1e-6)
    assert found in ({"flowRate"}, {"phi"})
    # the walls normal to z, the flow along x: wrong with the build v2412 of conda-forge
    slit_z = mg.VoxelImage(np.ascontiguousarray(data.transpose(0, 2, 1)), spacing=(1.0, 1.0, 1.0),
                           periodic=True)  # fmt: skip
    case = tmp_path / "slit_z"
    write_openfoam(case, slit_z, lateral="cyclic", tolerance=1e-9, iterations=6000)
    k = run_openfoam(case).properties["permeability"]
    assert k == pytest.approx(0.8 * (64 / 12 + 1 / 6), rel=1e-6), (
        f"the flow along x between walls normal to z: {k / (0.8 * (64 / 12 + 1 / 6)):.4f} of "
        "the exact; the build v2412 of conda-forge gives 0.66 (installation guide)"
    )
    image = _image((10, 8, 8), fraction=0.3, seed=1, spacing=(1.0, 1.0, 1.0))
    if found == {"phi"}:  # its function objects cannot be read: the diffusion needs them
        write_openfoam(tmp_path / "random", image, kind="diffusion")
        with pytest.raises(RuntimeError, match="issue 2481"):
            run_openfoam(tmp_path / "random")
    else:
        for lateral, cyclic in (("symmetryPlane", ()), ("cyclic", (1, 2))):
            case = tmp_path / f"random_{lateral}"
            write_openfoam(case, image, kind="diffusion", lateral=lateral)
            run = run_openfoam(case)
            direct = _direct_diffusivity(image, cyclic)
            assert run.properties["relative_diffusivity"] == pytest.approx(direct, rel=1e-8)
        case = tmp_path / "slit_tetrahedra_diffusion"
        write_openfoam(case, _slit(8), kind="diffusion")
        relative = run_openfoam(case).properties["relative_diffusivity"]
        assert relative == pytest.approx(0.5, rel=1e-8)
    errors = []
    for n in (8, 16):
        case = tmp_path / f"slit_tetrahedra_{n}"
        write_openfoam(case, _slit(n), tolerance=1e-8, iterations=4000)
        run = run_openfoam(case)
        assert run.mesh_check == "OK"
        errors.append(run.properties["permeability"] / (0.5 * 0.5**2 / 12) - 1)
    assert abs(errors[1]) < 0.04 and abs(errors[1]) < abs(errors[0]) / 3


# -- the periodic flow and Forchheimer's law ---------------------------------------------------


def _rods(n=8):
    """A periodic cell of a staggered array of square rods along z, the pores the phase 0."""
    data = np.zeros((n, n, 2), np.uint8)
    s = n * 3 // 8
    for cx, cy in ((0, 0), (n // 2, n // 2)):
        xs = np.arange(cx - s // 2, cx - s // 2 + s) % n
        ys = np.arange(cy - s // 2, cy - s // 2 + s) % n
        data[np.ix_(xs, ys, np.arange(2))] = 1
    return mg.VoxelImage(data, spacing=(1.0 / n,) * 3, periodic=True)


def test_periodic_flow_case(tmp_path):
    """write_openfoam with a velocity: the faces along the axis a cyclic pair too, the
    pressure fixed at one cell, the source meanVelocityForce of both lines driving the cells
    of the pores to the filtration velocity over their fraction, the scheme of the
    convection; a pressure-driven case written in its place leaves no source; the errors."""
    image = _rods()
    case = tmp_path / "periodic"
    export = write_openfoam(
        case, image, axis=1, velocity=0.5, viscosity=0.01, convection="linearUpwind"
    )
    mesh = read_polymesh(case)
    _check(mesh)
    for axis, length in enumerate((1.0, 1.0, 0.25)):  # 8 x 8 x 2 voxels of 1/8
        _check_cyclic(mesh, axis, length)
    for name in ("U", "p"):
        field = (case / "0" / name).read_text()
        for face in FACES:
            assert f"    {face}\n    {{\n        type            cyclic;" in field
    assert "pRefCell        0;" in (case / "system" / "fvSolution").read_text()
    schemes = (case / "system" / "fvSchemes").read_text()
    assert "div(phi,U)      bounded Gauss linearUpwind grad(U);" in schemes
    m = export.manifest
    assert m["velocity"] == 0.5 and m["convection"] == "linearUpwind"
    assert m["cell_mean_velocity"] == pytest.approx(0.5 / m["connected_fraction"])
    assert m["connected_fraction"] == pytest.approx(1 - 2 * 9 / 64)
    opencfd = (case / "system" / "meanVelocityForce.opencfd").read_text()
    foundation = (case / "system" / "meanVelocityForce.foundation").read_text()
    ubar = f"(0 {m['cell_mean_velocity']:.12g} 0)"
    assert "object      fvOptions;" in opencfd and "object      fvConstraints;" in foundation
    for text in (opencfd, foundation):
        assert "type            meanVelocityForce;" in text and f"Ubar            {ubar};" in text
    assert "fields          (U);" in opencfd
    for entry in ("selectionMode   all;", "select          all;", "cellZone        all;"):
        assert entry in foundation
    assert "cp system/meanVelocityForce.opencfd system/fvOptions" in (case / "Allrun").read_text()
    (case / "system" / "fvOptions").write_text("put in place by an earlier Allrun")
    write_openfoam(case, image, axis=1)  # driven by a pressure drop: no source left
    assert not (case / "system" / "fvOptions").exists()
    assert not (case / "system" / "meanVelocityForce.opencfd").exists()
    assert "meanVelocityForce" not in (case / "Allrun").read_text()
    for kwargs, match in [
        ({"velocity": 1.0, "kind": "diffusion"}, "periodic flow"),
        ({"velocity": -1.0}, "positive"),
        ({"convection": "upwind"}, "convection"),
    ]:
        with pytest.raises(ValueError, match=match):
            write_openfoam(tmp_path / "bad", image, **kwargs)
    shut = mg.VoxelImage(np.asarray(image.data), spacing=image.spacing)  # not periodic
    write_openfoam(tmp_path / "shut", shut, velocity=1.0)  # warned, faces joined as they are
    assert all(p.type == "cyclic" for p in read_polymesh(tmp_path / "shut").patches[:2])


@pytest.mark.skipif(os.name != "posix", reason="Allrun: a sh script")
def test_force_put_in_place(tmp_path):
    """Allrun puts the source of the periodic flow in place for the line of OpenFOAM it
    runs: OpenCFD's fvOptions (v2412), the Foundation's fvConstraints in system (with
    foamRun: 11, 12, dev) or in constant (9, 10)."""
    import subprocess

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "checkMesh").write_text("#!/bin/sh\necho 'Mesh OK.'\necho End\n")
    (bin_dir / "simpleFoam").write_text("#!/bin/sh\necho End\n")
    for program in bin_dir.iterdir():
        program.chmod(0o755)
    cases = {"v2412": "system/fvOptions", "10": "constant/fvConstraints"}
    for version, target in cases.items():
        case = tmp_path / f"case_{version}"
        write_openfoam(case, _rods(), velocity=1.0)
        env = {**os.environ, "PATH": f"{bin_dir}:/usr/bin:/bin", "WM_PROJECT_VERSION": version}
        subprocess.run(["sh", "./Allrun"], cwd=case, env=env, check=True)
        placed = [p for p in ("system/fvOptions", "system/fvConstraints",
                              "constant/fvConstraints") if (case / p).exists()]  # fmt: skip
        assert placed == [target]
    (bin_dir / "simpleFoam").unlink()  # the Foundation's 11, 12 and dev: foamRun
    (bin_dir / "foamRun").write_text("#!/bin/sh\necho End\n")
    (bin_dir / "foamRun").chmod(0o755)
    case = tmp_path / "case_12"
    write_openfoam(case, _rods(), velocity=1.0)
    env = {**os.environ, "PATH": f"{bin_dir}:/usr/bin:/bin", "WM_PROJECT_VERSION": "12"}
    subprocess.run(["sh", "./Allrun"], cwd=case, env=env, check=True)
    assert (case / "system" / "fvConstraints").read_text() == (
        case / "system" / "meanVelocityForce.foundation"
    ).read_text()
    assert not (case / "system" / "fvOptions").exists()


#: The flux of a run through the faces of the patches XMIN and XMAX, as OpenFOAM writes it
_PHI = """FoamFile
{
    version     2.0;
    format      ascii;
    class       surfaceScalarField;
    object      phi;
}
dimensions      [0 3 -1 0 0 0 0];

internalField   nonuniform List<scalar> 2(0.5 0.5);

boundaryField
{
    XMIN
    {
        type            calculated;
        value           nonuniform List<scalar> 2(-1 -2);
    }
    XMAX
    {
        type            calculated;
        value           %s;
    }
}
"""


@pytest.mark.skipif(os.name != "posix", reason="Allrun: a sh script")
def test_without_function_objects(tmp_path, capsys):
    """A build of OpenFOAM whose function objects cannot be read (its issue 2481, v1912 of
    Ubuntu 24.04): Allrun runs simpleFoam again without them; the flow rate of the
    periodic flow is read from the log of its source, that of a flow driven by a pressure
    drop from the flux through the outlet written with the last time; the diffusion,
    which needs them, fails with the reason."""
    case = tmp_path / "case"
    write_openfoam(case, _rods(), velocity=0.2, viscosity=0.01)
    mean = json.loads((case / "morphogen_openfoam.json").read_text())["cell_mean_velocity"]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    phi = tmp_path / "phi"
    phi.write_text(_PHI % "nonuniform List<scalar> \n2\n(\n1.25\n1.75\n)\n")
    failure = (
        "echo '--> FOAM FATAL IO ERROR: '\n"
        'echo \'error in IOstream "sha1" for operation Foam::Ostream& '
        "Foam::operator<<(Ostream&, const word&)'\nexit 1\n"
    )
    (bin_dir / "checkMesh").write_text("#!/bin/sh\necho 'Mesh OK.'\necho End\n")
    (bin_dir / "simpleFoam").write_text(
        '#!/bin/sh\nif [ "$1" = "-noFunctionObjects" ]; then\n'
        + "".join(
            f"echo 'Pressure gradient source: uncorrected Ubar = {u!r}, "
            f"pressure gradient = {g!r}'\n"
            for u, g in ((0.9 * mean, 2.0), (mean, 2.5))
        )
        + f"mkdir -p 2\ncp {phi} 2/phi\n"
        + "echo 'SIMPLE solution converged in 2 iterations'\necho End\nexit 0\nfi\n"
        + failure
    )
    (bin_dir / "laplacianFoam").write_text("#!/bin/sh\n" + failure)
    for program in bin_dir.iterdir():
        program.chmod(0o755)
    environment = tmp_path / "bashrc"
    environment.write_text(f'export PATH="{bin_dir}:$PATH"\nexport WM_PROJECT_VERSION=v1912\n')
    run = run_openfoam(case, environment=environment)
    assert "-noFunctionObjects" in (case / "Allrun").read_text()
    assert run.flow_rate_from == "log" and run.converged is True and run.iterations == 2
    assert run.properties["mean_velocity"] == pytest.approx(0.2, rel=1e-10)
    assert run.properties["permeability"] == pytest.approx(0.01 * 0.2 / 2.5, rel=1e-10)
    driven = tmp_path / "driven"
    write_openfoam(driven, _rods(), viscosity=0.01, pressure_drop=2.0)
    run = run_openfoam(driven, environment=environment)
    m = run.manifest
    assert run.flow_rate_from == "phi" and run.properties["flow_rate"] == pytest.approx(3.0)
    expected = 0.01 * 3.0 * m["length"] / (m["area"] * 2.0)
    assert run.properties["permeability"] == pytest.approx(expected, rel=1e-12)
    capsys.readouterr()
    assert cli.main(["openfoam", "read", str(case)]) == 0
    assert "from the log of the source" in capsys.readouterr().out
    assert cli.main(["openfoam", "read", str(driven)]) == 0
    assert "from the flux through the outlet" in capsys.readouterr().out
    (driven / "2" / "phi").write_text(_PHI % "uniform 0.25")  # a value for all the faces
    faces = read_polymesh(driven).patch("XMAX").size
    assert read_openfoam(driven).properties["flow_rate"] == pytest.approx(0.25 * faces)
    diffusion = tmp_path / "diffusion"
    write_openfoam(diffusion, _rods(), kind="diffusion")
    with pytest.raises(RuntimeError, match="issue 2481"):
        run_openfoam(diffusion, environment=environment)


def _outputs(case, velocity, gradient, converged=True, functions=True):
    """The outputs of a run of a periodic flow, as OpenFOAM writes them: the log of the
    solver (the pressure gradients of the source and the mean velocities of the cells that
    give the filtration velocity, SIMPLE's convergence) and the flow rate (or not: the run
    without its function objects)."""
    m = json.loads((case / "morphogen_openfoam.json").read_text())
    mean = velocity / m["connected_fraction"]
    text = "".join(
        f"Pressure gradient source: uncorrected Ubar = {u!r}, pressure gradient = {g!r}\n"
        for u, g in ((0.5 * mean, 0.5 * gradient), (mean, gradient))
    )
    if converged:
        text += "\nSIMPLE solution converged in 57 iterations\n"
    (case / "log.simpleFoam").write_text(text + "\nEnd\n")
    folder = case / "postProcessing" / "flowRate" / "0"
    if functions:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "surfaceFieldValue.dat").write_text(
            f"# Time sum(phi)\n57 {velocity * m['area']!r}\n"
        )
    elif folder.exists():
        shutil.rmtree(case / "postProcessing")


def test_read_periodic_flow(tmp_path):
    """read_openfoam of a periodic flow: the last pressure gradient of its source, the
    filtration velocity of its flow rate, the apparent permeability and the Reynolds
    number; SIMPLE's convergence and iterations."""
    case = tmp_path / "case"
    write_openfoam(case, _rods(), velocity=0.2, viscosity=0.01)
    _outputs(case, 0.19, 2.5)
    run = read_openfoam(case)
    assert run.converged is True and run.iterations == 57
    props = run.properties
    assert props["pressure_gradient"] == 2.5 and props["mean_velocity"] == pytest.approx(0.19)
    assert props["permeability"] == pytest.approx(0.01 * 0.19 / 2.5)
    assert props["reynolds"] == pytest.approx(0.19 * np.sqrt(0.01 * 0.19 / 2.5) / 0.01)
    assert run.flow_rate_from == "flowRate"
    _outputs(case, 0.19, 2.5, converged=False)
    run = read_openfoam(case)
    assert run.converged is False and run.iterations is None
    assert pressure_gradient("SIMPLE solution converged in 3 iterations") is None
    _outputs(case, 0.19, 2.5, functions=False)  # without the function objects: the log
    run = read_openfoam(case)
    assert run.flow_rate_from == "log" and run.values == {}
    assert run.properties["mean_velocity"] == pytest.approx(0.19, rel=1e-12)
    assert run.properties["permeability"] == pytest.approx(0.01 * 0.19 / 2.5, rel=1e-12)
    assert cell_mean_velocities("SIMPLE solution converged in 3 iterations") == []


def test_fit_forchheimer():
    """fit_forchheimer: Forchheimer's law and the weak inertia recovered exactly from flows
    that follow them, the exponents 2 and 1 of their deviations from Darcy's law; the
    order of the flows does not matter; the errors."""
    nu, k, a_weak, beta = 1e-6, 1e-9, 0.05, 2.0e5
    re = np.array([0.1, 0.3, 1.0, 3.0, 10.0, 30.0])
    u = re * nu / np.sqrt(k)
    g = np.where(re < 1, nu * u / k * (1 + a_weak * re**2), nu * u / k + beta * u**2)
    order = [3, 0, 5, 1, 4, 2]
    fit = fit_forchheimer(u[order], g[order], nu, k, fit_from=1.0)
    assert fit["permeability"] == pytest.approx(k, rel=1e-10)
    assert fit["beta"] == pytest.approx(beta, rel=1e-10)
    assert fit["forchheimer_coefficient"] == pytest.approx(beta * np.sqrt(k), rel=1e-10)
    assert fit["forchheimer_residual"] < 1e-10
    assert fit["weak_inertia"] == pytest.approx(a_weak, rel=1e-10)
    assert fit["weak_inertia_residual"] < 1e-10
    assert fit["reynolds"] == pytest.approx(re.tolist(), rel=1e-12)
    assert fit["exponents"][0] == pytest.approx(2.0, abs=1e-9)
    assert fit["exponents"][3:] == pytest.approx([1.0, 1.0], abs=1e-9)
    # the Reynolds numbers reached a little below those asked for are fitted
    fit = fit_forchheimer(0.97 * u[2:], g[2:], nu, k, fit_from=1.0)
    assert fit["beta"] is not None and fit["weak_inertia"] is None
    assert fit_forchheimer(u[:3], g[:3], nu, k, fit_from=1.0)["beta"] is None
    with pytest.raises(ValueError, match="as many"):
        fit_forchheimer(u, g[:-1], nu, k)
    with pytest.raises(ValueError, match="positive"):
        fit_forchheimer(-u, g, nu, k)


def _fake_runs(law, ratio=0.98, fail=(), stall=()):
    """A stand-in for run_openfoam: the flow of the filtration velocity asked for, reached
    at ``ratio`` times it, its pressure gradient by ``law``; the cases of ``fail`` fail,
    those of ``stall`` do not converge."""

    def run(case, environment=None, timeout=None):
        case = Path(case)
        m = json.loads((case / "morphogen_openfoam.json").read_text())
        if case.name in fail:
            raise RuntimeError("OpenFOAM failed (log.simpleFoam):\nFloating point exception")
        u = ratio * m["velocity"]
        _outputs(case, u, law(u), converged=case.name not in stall)
        return read_openfoam(case)

    return run


def test_forchheimer_sweep(tmp_path, monkeypatch, capsys):
    """forchheimer (OpenFOAM's runs stood in for by a law): the creeping flow of reference,
    Darcy's permeability, the Reynolds numbers asked for reached, the law recovered; the
    flows that fail or do not converge reported and left out; its files; the command
    morphogen openfoam forchheimer."""
    nu, k, beta = 0.01, 2e-3, 3.0
    law = lambda u: nu * u / k + beta * u**2  # noqa: E731
    monkeypatch.setattr(foam, "run_openfoam", _fake_runs(law))
    targets = (0.3, 1.0, 3.0, 10.0)
    result = forchheimer(tmp_path / "sweep", _rods(), reynolds=targets, viscosity=nu)
    ref = result.points[0]
    assert ref["case"] == "reference" and REFERENCE / 10 <= ref["reynolds"] <= REFERENCE * 10
    darcy = k / (1 + beta * k * ref["velocity"] / nu)
    assert result.darcy_permeability == pytest.approx(darcy, rel=1e-12)
    for p, target in zip(result.points[1:], targets, strict=True):
        assert p["case"] == f"re_{target:g}" and p["converged"] and p["error"] is None
        assert p["reynolds"] == pytest.approx(target, rel=1e-9)
        assert p["forchheimer_number"] == pytest.approx(beta * darcy * p["velocity"] / nu)
    assert result.permeability == pytest.approx(k, rel=1e-9)
    assert result.beta == pytest.approx(beta, rel=1e-9)
    assert result.forchheimer_coefficient == pytest.approx(beta * np.sqrt(darcy), rel=1e-9)
    assert result.fit["exponents"][-1] == pytest.approx(1.0, abs=0.01)
    saved = json.loads((tmp_path / "sweep" / "forchheimer.json").read_text())
    assert saved["beta"] == pytest.approx(beta) and len(saved["points"]) == 5
    rows = (tmp_path / "sweep" / "forchheimer.csv").read_text().splitlines()
    assert rows[0].startswith("case,reynolds_target") and len(rows) == 6
    # a flow that fails, one that does not converge: reported, out of the fits
    monkeypatch.setattr(foam, "run_openfoam", _fake_runs(law, fail={"re_30"}, stall={"re_10"}))
    result = forchheimer(tmp_path / "again", _rods(), reynolds=(1, 3, 10, 30), viscosity=nu)
    states = {p["case"]: (p["converged"], p["error"]) for p in result.points}
    assert states["re_10"] == (False, None)
    assert states["re_30"][0] is False and "OpenFOAM failed" in states["re_30"][1]
    assert result.beta == pytest.approx(beta, rel=1e-9)  # from the flows at 1 and 3
    # the command
    monkeypatch.setattr(foam, "run_openfoam", _fake_runs(law))
    io.save_image(_rods(), tmp_path / "rods.vti")
    args = ["openfoam", "forchheimer", str(tmp_path / "rods.vti"), "--periodic", "--viscosity",
            str(nu), "--reynolds", "1", "3", "-o", str(tmp_path / "cli")]  # fmt: skip
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "Darcy permeability" in out and "Forchheimer (Re >= 1)" in out
    assert cli.main([*args, "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["beta"] == pytest.approx(beta, rel=1e-9) and len(out["points"]) == 3


@pytest.mark.skipif(
    not openfoam_found(), reason="OpenFOAM (its environment, or MORPHOGEN_OPENFOAM) not found"
)
def test_forchheimer_with_openfoam(tmp_path):
    """The periodic flows run by OpenFOAM itself: through the slit, the developed flow of
    Poiseuille has no inertia, the permeability of the finite volumes on the voxels
    (n^2/12 + 1/6 per voxel of the slit) at every Reynolds number; through the staggered
    rods, the weak inertia (k / k_app - 1 as Re^2), then a stronger inertia, Forchheimer's
    law fitted above Re = 3."""
    data = np.ones((6, 10, 3), np.uint8)
    data[:, 1:9, :] = 0  # the pores: 8 voxels between two walls
    slit = mg.VoxelImage(data, spacing=(1.0, 1.0, 1.0), periodic=True)
    result = forchheimer(
        tmp_path / "slit", slit, reynolds=(0.3, 3.0, 30.0), tolerance=1e-10, iterations=2000
    )
    for p in result.points:  # the pressure vanishes: SIMPLE's residual of it never falls
        assert p["converged"] and p["convergence"] == "stationary"
        assert p["apparent_permeability"] == pytest.approx(0.8 * (64 / 12 + 1 / 6), rel=1e-6)
    assert abs(result.forchheimer_coefficient) < 1e-6
    rods = forchheimer(tmp_path / "rods", _rods(16), reynolds=(0.1, 0.3, 1, 3, 10), fit_from=3.0)
    assert all(p["converged"] for p in rods.points)
    k_app = [p["apparent_permeability"] for p in rods.points]
    assert np.all(np.diff(k_app) < 0)
    assert rods.fit["exponents"][1:3] == pytest.approx([2.0, 2.0], abs=0.05)
    assert rods.forchheimer_coefficient > 0 and rods.permeability > rods.darcy_permeability
