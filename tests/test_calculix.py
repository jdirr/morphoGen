"""The runs of CalculiX and their results for ParaView (morphogen.io.calculix): results files
written by CalculiX 2.24 (tests/calculix: a 20-node brick pressed on its top face, a
15-node wedge loaded in four increments then its first two modes, a 10-node tetrahedron
with a load at a middle node), and the same in binary, read and turned into the files of
ParaView; the script of ParaView; the runs through a stand-in of ccx; the command
``morphogen calculix``. ParaView draws the pictures where it is found."""

import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from morphogen import cli
from morphogen.io import calculix
from morphogen.io.calculix import (
    FRD_ELEMENTS,
    ccx_executable,
    frd_cells,
    frd_to_vtu,
    frd_von_mises,
    paraview_executable,
    principal_values,
    read_dat,
    read_frd,
    run_calculix,
    run_paraview,
    write_paraview_script,
)
from morphogen.io.vtk import read_pvd, read_vtu

DATA = Path(__file__).with_name("calculix")

#: The middle nodes of the edges of VTK's quadratic cells: position -> its two corners
VTK_EDGES = {
    24: {4: (0, 1), 5: (1, 2), 6: (2, 0), 7: (0, 3), 8: (1, 3), 9: (2, 3)},
    25: {8: (0, 1), 9: (1, 2), 10: (2, 3), 11: (3, 0), 12: (4, 5), 13: (5, 6), 14: (6, 7),
         15: (7, 4), 16: (0, 4), 17: (1, 5), 18: (2, 6), 19: (3, 7)},
    26: {6: (0, 1), 7: (1, 2), 8: (2, 0), 9: (3, 4), 10: (4, 5), 11: (5, 3), 12: (0, 3),
         13: (1, 4), 14: (2, 5)},
}  # fmt: skip


def _copy(tmp_path, *names) -> Path:
    for name in names:
        shutil.copy(DATA / name, tmp_path / name)
    return tmp_path / names[0]


def _cells_in_vtk_order(frd):
    """Each cell of the file: its middle nodes halfway between the corners of their edge in
    VTK's order (the order of the nodes of the quadratic cells checked by their places)."""
    cells, types, kept = frd_cells(frd)
    assert len(cells) == frd.n_elements and len(kept) == frd.n_elements
    x = frd.points
    for rows, vtk in zip(cells, types, strict=True):
        for mid, (a, b) in VTK_EDGES[int(vtk)].items():
            np.testing.assert_allclose(x[rows[mid]], 0.5 * (x[rows[a]] + x[rows[b]]))
    return cells, types


def test_a_20_node_brick():
    """The header, nodes, element and fields of a file; the reactions of the pressed face
    summed from the nodal forces as the ``.dat`` file sums them."""
    frd = read_frd(DATA / "one.frd")
    assert frd.header["PGM"] == "CalculiX" and frd.header["VERSION"] == "Version 2.24"
    assert frd.header["HEADING"] == "probe of the node orders of the frd"
    assert frd.header["MAT"] == {1: "M"}
    assert frd.n_nodes == 20 and frd.n_elements == 1
    assert FRD_ELEMENTS[int(frd.element_types[0])][0] == "he20"
    _, types = _cells_in_vtk_order(frd)
    assert types.tolist() == [25]
    (frame,) = frd.frames
    assert (frame.step, frame.increment, frame.kind, frame.value) == (1, 1, "static", 1.0)
    assert frd.names() == ["DISP", "STRESS", "TOSTRAIN", "FORC", "ERROR"]
    disp = frd.frames[0].blocks["DISP"]
    assert disp.components == ("D1", "D2", "D3") and disp.computed == ("ALL",)
    u = frd.field("DISP")
    top = frd.rows([5, 6, 7, 8, 13, 14, 15, 16])
    bottom = frd.rows([1, 2, 3, 4, 9, 10, 11, 12])
    np.testing.assert_allclose(u[top, 2], 0.01, rtol=1e-6)
    np.testing.assert_allclose(u[bottom], 0.0, atol=1e-12)
    (table,) = read_dat(DATA / "one.dat")
    assert (table.name, table.components, table.set, table.time) == (
        "total force", ("fx", "fy", "fz"), "BOT", 1.0)  # fmt: skip
    assert table.ids.shape == (1, 0)
    reaction = frd.field("FORC")[bottom].sum(axis=0)
    np.testing.assert_allclose(reaction, table.values[0], atol=1e-4)
    assert table.values[0, 2] == pytest.approx(-10.51805, rel=1e-6)
    assert frd.rows([20, 21]).tolist() == [frd.rows([20])[0], -1]
    summary = frd.summary()
    assert summary["program"] == "CalculiX Version 2.24" and summary["element_types"] == ["he20"]


def test_increments_and_modes_of_a_15_node_wedge():
    """Four increments of a static step, then two modes: their times and frequencies; the
    nodes of the deck that no element holds are not in the file."""
    frd = read_frd(DATA / "wedge.frd")
    assert frd.n_nodes == 15 and frd.node_ids.max() == 15
    _, types = _cells_in_vtk_order(frd)
    assert types.tolist() == [26]
    steps = [(f.step, f.increment, f.kind, f.mode) for f in frd.frames]
    assert steps == [(1, 1, "static", None), (1, 2, "static", None), (1, 3, "static", None),
                     (1, 4, "static", None), (2, 1, "frequency", 1),
                     (2, 1, "frequency", 2)]  # fmt: skip
    np.testing.assert_allclose([f.value for f in frd.frames[:4]], [0.25, 0.5, 0.875, 1.0])
    np.testing.assert_allclose([f.value for f in frd.frames[4:]], [120784.4051, 139226.0],
                               rtol=1e-5)  # fmt: skip
    assert "mode 2" in frd.frames[-1].label and "time 0.875" in frd.frames[2].label
    for k in range(4):  # the top face pushed in proportion to the time
        u = frd.field("DISP", k)
        top = frd.rows([4, 5, 6, 10, 11, 12])
        np.testing.assert_allclose(u[top, 2], 0.05 * frd.frames[k].value, rtol=1e-5)
    assert read_dat(DATA / "wedge.dat") == []  # its eigenvalues: no table of nodes


def test_a_10_node_tetrahedron():
    frd = read_frd(DATA / "tet.frd")
    _, types = _cells_in_vtk_order(frd)
    assert types.tolist() == [24]
    assert frd.names() == ["DISP", "FORC"]
    (table,) = read_dat(DATA / "tet.dat")
    bottom = frd.rows([1, 2, 3, 5, 6, 7])
    np.testing.assert_allclose(frd.field("FORC")[bottom].sum(axis=0), table.values[0],
                               atol=1e-6)  # fmt: skip
    assert table.values[0, 2] == pytest.approx(-1.0)


def test_principal_and_von_mises_stresses():
    s = np.array([[2.0, 0, 0, 0, 0, 0], [0, 0, 0, 1.0, 0, 0], [np.nan] * 6,
                  [1.0, 2.0, 3.0, 0.5, -0.25, 0.75]])  # fmt: skip
    np.testing.assert_allclose(frd_von_mises(s)[:2], [2.0, np.sqrt(3.0)])
    principal = principal_values(s)
    np.testing.assert_allclose(principal[0], [2.0, 0.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(principal[1], [1.0, 0.0, -1.0], atol=1e-14)
    assert np.isnan(principal[2]).all() and np.isnan(frd_von_mises(s)[2])
    m = np.array([[1.0, 0.5, 0.75], [0.5, 2.0, -0.25], [0.75, -0.25, 3.0]])
    np.testing.assert_allclose(principal[3], np.linalg.eigvalsh(m)[::-1])


def test_the_files_of_paraview(tmp_path):
    """One output: a .vtu and its collection, with the von Mises and principal stresses;
    several: a file each, the modes numbered in the collection."""
    frd = read_frd(DATA / "one.frd")
    files = frd_to_vtu(frd, tmp_path, name="brick")
    assert [f.name for f in files] == ["brick.vtu", "brick.pvd"]
    grid = read_vtu(files[0])
    data = grid["point_data"]
    assert {"node", "DISP", "STRESS", "STRESS_von_Mises", "STRESS_principal", "TOSTRAIN",
            "TOSTRAIN_principal", "FORC", "ERROR"} <= set(data)  # fmt: skip
    np.testing.assert_allclose(data["STRESS_von_Mises"], frd_von_mises(frd.field("STRESS")))
    principal = data["STRESS_principal"]
    assert np.all(np.diff(principal, axis=1) <= 1e-9)
    np.testing.assert_allclose(principal.sum(axis=1), frd.field("STRESS")[:, :3].sum(axis=1),
                               rtol=1e-9, atol=1e-9)  # fmt: skip
    np.testing.assert_array_equal(grid["types"], [25])
    assert grid["cell_data"]["element"].tolist() == [1]
    assert float(grid["field_data"]["time"][0]) == 1.0
    assert read_pvd(files[1]) == [(1.0, files[0])]
    wedge = frd_to_vtu(DATA / "wedge.frd", tmp_path)
    assert [f.name for f in wedge][:2] == ["wedge.1.vtu", "wedge.2.vtu"] and len(wedge) == 7
    entries = read_pvd(wedge[-1])
    assert [t for t, _ in entries] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]  # modes: numbered
    last = read_vtu(wedge[-2])["field_data"]
    assert float(last["frequency"][0]) == pytest.approx(139226.0, rel=1e-5)
    assert int(last["mode"][0]) == 2


def test_the_script_of_paraview(tmp_path):
    files = frd_to_vtu(DATA / "wedge.frd", tmp_path)
    script = write_paraview_script(tmp_path / "show.py", files[-1], view="+y", levels=8,
                                   picture=tmp_path / "w.png")  # fmt: skip
    text = script.read_text(encoding="utf-8")
    compile(text, str(script), "exec")
    assert "FIELD = 'STRESS_von_Mises'" in text and "ResetActiveCameraToPositiveY" in text
    assert "LEVELS = 8" in text and "the outputs one after the other" in text
    values = np.concatenate([read_vtu(f)["point_data"]["STRESS_von_Mises"] for f in files[:-1]])
    assert f"RANGE = [{float(values.min())!r}, {float(values.max())!r}]" in text
    with pytest.raises(ValueError, match="view"):
        write_paraview_script(tmp_path / "x.py", files[-1], view="top")
    with pytest.raises(ValueError, match="field"):
        write_paraview_script(tmp_path / "x.py", files[-1], field="TEMPERATURE")
    single = frd_to_vtu(DATA / "one.frd", tmp_path / "one")[0]  # a .vtu: a collection of it
    script = write_paraview_script(tmp_path / "one.py", single, field="DISP", scale=10.0)
    assert (tmp_path / "one" / "one.pvd").exists() and "SCALE = 10.0" in script.read_text()


@pytest.mark.skipif(paraview_executable() is None, reason="ParaView is not installed")
def test_paraview_draws_the_results(tmp_path):
    files = frd_to_vtu(DATA / "one.frd", tmp_path)
    script = write_paraview_script(tmp_path / "show.py", files[-1], frames=3, size=(320, 200),
                                   picture=tmp_path / "one.png",
                                   animation=tmp_path / "one_frames.png")  # fmt: skip
    log = run_paraview(script, timeout=300)
    assert log.exists() and (tmp_path / "one.png").stat().st_size > 0
    assert len(list(tmp_path.glob("one_frames.*.png"))) == 3


#: A stand-in of ccx: the results of the brick copied for any job, its threads printed;
#: a deck that asks for it fails as ccx does
STAND_IN = """\
import os, shutil, sys
job = sys.argv[sys.argv.index("-i") + 1]
text = open(job + ".inp").read()
print("threads", os.environ.get("OMP_NUM_THREADS"), os.environ.get("CCX_NPROC_STIFFNESS"))
if "FAIL" in text:
    print(" *ERROR reading *STEP: the stand-in was asked to fail")
    sys.exit(0)
data = sys.argv[1]
shutil.copy(os.path.join(data, "one.frd"), job + ".frd")
shutil.copy(os.path.join(data, "one.dat"), job + ".dat")
print(" Job finished")
"""


@pytest.fixture
def stand_in(tmp_path):
    script = tmp_path / "fake_ccx.py"
    script.write_text(STAND_IN, encoding="utf-8")
    return [sys.executable, str(script), str(DATA)]


def test_runs_through_a_stand_in_of_ccx(tmp_path, stand_in):
    deck = _copy(tmp_path, "one.inp")
    (tmp_path / "one.sta").write_text("an earlier run")
    run = run_calculix(tmp_path / "one", ccx=stand_in, threads=3)
    assert run.job == "one" and run.frd.n_nodes == 20 and len(run.dat) == 1
    assert "threads 3 3" in run.log.read_text() and run.time_s >= 0
    assert set(run.files) == {"inp", "frd", "dat", "log"}  # the earlier .sta removed
    deck.write_text(deck.read_text() + "** FAIL\n")
    with pytest.raises(RuntimeError, match="asked to fail"):
        run_calculix(deck, ccx=stand_in)
    with pytest.raises(FileNotFoundError):
        run_calculix(tmp_path / "none.inp", ccx=stand_in)


def test_the_program_found(tmp_path, monkeypatch):
    monkeypatch.setenv(calculix.CCX, "my-ccx --flag")
    assert ccx_executable() == "my-ccx --flag"
    assert calculix._command("my-ccx --flag") == ["my-ccx", "--flag"]
    monkeypatch.delenv(calculix.CCX)
    suffix = ".exe" if sys.platform == "win32" else ""
    for name in ("ccx_2.9", "ccx_2.22", "ccx_2.19", "cgx"):
        path = tmp_path / f"{name}{suffix}"
        path.write_text("")
        path.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert Path(ccx_executable()).name == f"ccx_2.22{suffix}"
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    assert ccx_executable() is None
    with pytest.raises(RuntimeError, match="CalculiX not found"):
        run_calculix(_copy(tmp_path, "one.inp"))
    monkeypatch.delenv(calculix.PARAVIEW, raising=False)
    assert paraview_executable() is None
    with pytest.raises(RuntimeError, match="ParaView not found"):
        run_paraview(tmp_path / "show.py")


def test_the_command(tmp_path, capsys, monkeypatch, stand_in):
    results = _copy(tmp_path, "one.frd", "one.dat")
    assert cli.main(["calculix", str(results), "-o", str(tmp_path / "pv"), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["nodes"] == 20 and out["program"] == "CalculiX Version 2.24"
    assert 0.01 < out["outputs"][0]["max_displacement"] < 0.0105  # the top face pushed by 0.01
    assert out["outputs"][0]["max_von_mises"] > 0
    assert out["totals"]["BOT"][2] == pytest.approx(-10.51805)
    names = [Path(f).name for f in out["files"]]
    assert names == ["one.vtu", "one.pvd", "one_paraview.py"]
    deck = _copy(tmp_path / "pv", "one.inp")
    monkeypatch.setattr(calculix, "ccx_executable", lambda: stand_in)
    assert cli.main(["calculix", str(deck), "--view=-z", "--threads", "2"]) == 0
    text = capsys.readouterr().out
    assert "CalculiX Version 2.24" in text and "total force of BOT" in text
    assert "pvpython" in text and (tmp_path / "pv" / "one_paraview.py").exists()


def _binary(source: Path, target: Path, points: int, fields: int) -> Path:
    """The ASCII results file ``source`` written as CalculiX writes a binary one: the text
    of the records that open the blocks, the format (2: single, 3: double precision) in
    their last column, then the packed numbers, without a ``-3`` record."""
    frd = read_frd(source)
    real = {2: "f", 3: "d"}
    out, block = [], iter(b for f in frd.frames for b in f.blocks.values())
    lines = source.read_text(encoding="latin-1").splitlines()
    k = 0

    def opening(line: str, fmt: int) -> bytes:
        return (line[:73].ljust(74) + str(fmt)).encode("latin-1") + b"\n"

    while k < len(lines):
        line = lines[k]
        code = line[:6].strip()
        if code == "2C":
            out.append(opening(line, points))
            for number, x in zip(frd.node_ids, frd.points, strict=True):
                out.append(struct.pack(f"<i3{real[points]}", number, *x))
        elif code == "3C":
            out.append(opening(line, 2))
            for row in zip(frd.element_ids, frd.element_types, frd.groups, frd.materials,
                           frd.connectivity, strict=True):  # fmt: skip
                out.append(struct.pack(f"<4i{len(row[4])}i", *row[:4], *row[4]))
        elif code == "100C":
            out.append(opening(line, fields))
            while lines[k + 1][:3] in (" -4", " -5"):
                k += 1
                out.append(lines[k].encode("latin-1") + b"\n")
            this = next(block)
            for number, row in zip(this.nodes, this.values, strict=True):
                out.append(struct.pack(f"<i{len(row)}{real[fields]}", number, *row))
        else:
            out.append(line.encode("latin-1") + b"\n")
            k += 1
            continue
        while not lines[k].startswith(" -3"):
            k += 1
        k += 1
    target.write_bytes(b"".join(out))
    return target


@pytest.mark.parametrize(("points", "fields"), [(3, 2), (2, 3)])
@pytest.mark.parametrize("name", sorted(p.name for p in DATA.glob("*.frd")))
def test_binary_results_files(tmp_path, name, points, fields):
    """The same file in text and in binary gives the same nodes, elements and fields."""
    text = read_frd(DATA / name)
    binary = read_frd(_binary(DATA / name, tmp_path / name, points, fields))
    assert binary.header == text.header and len(binary.frames) == len(text.frames) > 0
    np.testing.assert_array_equal(binary.node_ids, text.node_ids)
    np.testing.assert_allclose(binary.points, text.points, rtol=1e-6)
    np.testing.assert_array_equal(binary.element_types, text.element_types)
    for a, b in zip(binary.connectivity, text.connectivity, strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(binary.frames, text.frames, strict=True):
        assert (a.step, a.increment, a.kind, a.value, a.mode) == (
            b.step, b.increment, b.kind, b.value, b.mode)  # fmt: skip
        assert list(a.blocks) == list(b.blocks)
        for key, block in a.blocks.items():
            assert block.components == b.blocks[key].components
            np.testing.assert_array_equal(block.nodes, b.blocks[key].nodes)
            np.testing.assert_allclose(block.values, b.blocks[key].values, rtol=1e-6)


def test_binary_results_files_that_cannot_be_read(tmp_path):
    """A truncated file and an unknown format are refused: never an empty result."""
    name = sorted(p.name for p in DATA.glob("*.frd"))[0]
    whole = _binary(DATA / name, tmp_path / name, 3, 2)
    data = whole.read_bytes()
    cut = tmp_path / "cut.frd"
    first = data.index(b"\n", data.index(b"ALL", data.index(b"100CL")))
    cut.write_bytes(data[: first + 30])  # in the second record of the displacements
    with pytest.raises(ValueError, match="cut short"):
        read_frd(cut)
    at = data.index(b"    2C")
    end = data.index(b"\n", at)
    cut.write_bytes(data[: end - 1] + b"7" + data[end:])
    with pytest.raises(ValueError, match="unknown format, 7"):
        read_frd(cut)
