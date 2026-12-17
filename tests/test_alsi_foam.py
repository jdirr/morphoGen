"""The AlSi10Mg foam of Schlüter et al. (2026) (morphogen.validation.alsi_foam): the record
(the files read, their sums and their places in the archives), the members of an archive
read out of it by range requests from a stand-in of the server, or out of the whole archive
where the server ignores ranges, each checked; the workbooks read without a spreadsheet
library, the volumes, the authors' results and the tests on small files of the same form."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from xml.sax.saxutils import escape

import numpy as np
import pytest

from morphogen.validation import alsi_foam as af

# -- small files of the forms of the record ---------------------------------------------------


def _column(index: int) -> str:
    name = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        name = chr(65 + rest) + name
    return name


def _xlsx(sheets: dict[str, list[list]]) -> bytes:
    """A workbook of the Office Open XML form, written by hand: strings shared, one inline,
    numbers, booleans and empty cells; the sheets' files in the reverse order of their
    names, as the relations of the workbook map them."""
    strings: list[str] = []
    main = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    files = {}
    names = list(sheets)
    for k, name in enumerate(names):
        rows = []
        for r, row in enumerate(sheets[name], start=1):
            cells = []
            for c, value in enumerate(row):
                ref = f"{_column(c)}{r}"
                if value is None:
                    cells.append(f'<c r="{ref}" s="1"/>')
                elif isinstance(value, bool):
                    cells.append(f'<c r="{ref}" t="b"><v>{int(value)}</v></c>')
                elif isinstance(value, str) and value.startswith("inline:"):
                    cells.append(
                        f'<c r="{ref}" t="inlineStr"><is><t>{escape(value[7:])}</t></is></c>'
                    )
                elif isinstance(value, str):
                    strings.append(value)
                    cells.append(f'<c r="{ref}" t="s"><v>{len(strings) - 1}</v></c>')
                else:
                    cells.append(f'<c r="{ref}"><v>{float(value)!r}</v></c>')
            rows.append(f'<row r="{r}">{"".join(cells)}</row>')
        files[f"xl/worksheets/sheet{len(names) - k}.xml"] = (
            f'<?xml version="1.0" encoding="UTF-8"?><worksheet {main}><sheetData>'
            f"{''.join(rows)}</sheetData></worksheet>"
        )
    entries = "".join(
        f'<sheet name="{escape(name)}" sheetId="{k + 1}" r:id="rId{k + 1}"/>'
        for k, name in enumerate(names)
    )
    files["xl/workbook.xml"] = f"<workbook {main} {rel}><sheets>{entries}</sheets></workbook>"
    relations = "".join(
        f'<Relationship Id="rId{k + 1}" Type="worksheet" '
        f'Target="worksheets/sheet{len(names) - k}.xml"/>'
        for k in range(len(names))
    )
    files["xl/_rels/workbook.xml.rels"] = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{relations}</Relationships>"
    )
    shared = "".join(f"<si><t>{escape(s)}</t></si>" for s in strings)
    files["xl/sharedStrings.xml"] = f"<sst {main}>{shared}</sst>"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as book:
        for name, text in files.items():
            book.writestr(name, "\ufeff" + text if name.endswith("sheet1.xml") else text)
    return out.getvalue()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Reply(io.BytesIO):
    def __init__(self, data: bytes, status: int, headers: dict):
        super().__init__(data)
        self.status, self.headers = status, headers


@pytest.fixture
def server(monkeypatch):
    """A stand-in of Zenodo: the files it serves by name, whether it answers ranges, and
    the requests made (name, range)."""
    state = {"files": {}, "ranges": True, "asked": []}

    def urlopen(request, timeout):
        assert request.get_header("User-agent") == af.USER_AGENT
        match = re.fullmatch(re.escape(af.URL).replace(r"\{\}", "(.+)"), request.full_url)
        data = state["files"][match.group(1)]
        span = request.get_header("Range")
        state["asked"].append((match.group(1), span))
        if span is None or not state["ranges"]:
            return _Reply(data, 200, {})
        start, stop = (int(v) for v in span.removeprefix("bytes=").split("-"))
        stop = min(stop, len(data) - 1)
        return _Reply(
            data[start : stop + 1], 206, {"Content-Range": f"bytes {start}-{stop}/{len(data)}"}
        )

    monkeypatch.setattr(af.urllib.request, "urlopen", urlopen)
    return state


def _record(monkeypatch, server, members: dict[str, bytes], padding: int = 3 << 20):
    """The members of :data:`FILES` given, in archives of the record's names (the members at
    the places :func:`source` gives, with a large incompressible member in front, so that
    the members asked for are far from the start), served by the stand-in; the sums of the
    record those of these files."""
    archives: dict[str, dict[str, bytes]] = {}
    for name, data in members.items():
        archive, member = af.source(name)
        if member is None:
            server["files"][archive] = data
        else:
            archives.setdefault(archive, {})[member] = data
    sizes = {}
    for archive, content in archives.items():
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zipped:
            zipped.writestr("large/scan.bin", np.random.default_rng(0).bytes(padding))
            for member, data in content.items():
                zipped.writestr(member, data)
        server["files"][archive] = out.getvalue()
    for archive, data in server["files"].items():
        sizes[archive] = (len(data), hashlib.md5(data, usedforsecurity=False).hexdigest())
    monkeypatch.setattr(af, "ARCHIVES", sizes)
    monkeypatch.setattr(
        af, "FILES", {name: (len(data), _sha(data)) for name, data in members.items()}
    )


# -- the record ---------------------------------------------------------------------------------


def test_the_record():
    """58 files: three volumes, six simulated compressions, the authors' three files for the
    specimens and their twelve quarters, the indents and the workbook of the tests; each in
    its place in its archive, with a SHA-256 sum."""
    assert len(af.FILES) == 58 and af.DOI.endswith(str(af.RECORD)) and af.LICENCE == "CC BY 4.0"
    assert all(re.fullmatch(r"[0-9a-f]{64}", sha) and size > 0 for size, sha in af.FILES.values())
    assert sum(name.endswith("Chom.json") for name in af.FILES) == 15
    assert af.source("B/compression_y.txt") == (
        "compression_experiment.zip",
        "compression_experiment/Specimen_B_compression_experiment/JM-25-24-std-y/"
        "JM-25-24_segmented_3D/subvolume_x93_y70/linearelastic_pressure_test_graphs.txt",
    )
    assert af.source("C/x266_y79/Chom.json")[1] == (
        "numerical_homogenization/Specimen_C_ebody/4-part/JM-25-33-std-x/JM-25-33_segmented_3D/"
        "subvolume_x266_y79/Chom.json"
    )
    assert af.source("A/whole/E_moduli.json")[1].endswith(
        "1-part/JM-25-19-std-x/JM-25-19_segmented_3D/subvolume_x81_y90/E_moduli.json"
    )
    assert af.source("nanoindentation/Circle4_153_corr.xlsx")[1] == (
        "Microstructural_characterization/S_Pos2_153points_50mN/Circle4_153_corr.xlsx"
    )
    assert af.source("Data_compression_tests.xlsx") == ("Data_compression_tests.xlsx", None)
    assert {af.source(name)[0] for name in af.FILES} == set(af.ARCHIVES)
    with pytest.raises(ValueError, match="not a file"):
        af.source("A/scan.dcm")
    assert af.USER_AGENT.startswith("morphoGen/") and "Python-urllib" not in af.USER_AGENT
    for name, ((x0, x1), (y0, _), _) in af.BOXES.items():
        assert af.SPECIMENS[name][1] == (x0, y0) and af.AUTHORS_BOXES[name][0] == (x0, x1)
    assert af.AUTHORS_BOXES["A"][1][1] - af.AUTHORS_BOXES["A"][1][0] == 420
    extent = af.AUTHORS_MESH["A"]["extent"]
    assert np.allclose(np.array(extent) / af.VOXEL, (367, 420, 50), atol=0.01)


def test_members_read_by_ranges(monkeypatch, server, tmp_path):
    """The members asked for read out of the archives by range requests carrying morphoGen's
    User-Agent, the archives never downloaded whole; the workbook of the tests fetched
    whole; the files kept while their sums are right, fetched again when changed, refused
    when the sum of the record is not theirs."""
    members = {
        "A/compression_x.txt": b"# t u fx fy\n0 0 0 0\n0.02 0.1 -314.0 -0.5\n",
        "nanoindentation/readme.txt": b"indents\n",
        "Data_compression_tests.xlsx": b"a workbook",
    }
    _record(monkeypatch, server, members)
    paths = af.fetch(tmp_path)
    assert {name: path.read_bytes() for name, path in paths.items()} == members
    ranged = [asked for asked in server["asked"] if asked[0].endswith(".zip")]
    assert ranged and all(span is not None for _, span in ranged)
    read = sum(int(s.split("-")[1]) - int(s.split("=")[1].split("-")[0]) + 1 for _, s in ranged)
    assert read < 0.7 * len(server["files"]["compression_experiment.zip"])
    assert ("Data_compression_tests.xlsx", None) in server["asked"]
    count = len(server["asked"])
    af.fetch(tmp_path, ["A/compression_x.txt"])
    assert len(server["asked"]) == count  # kept
    paths["A/compression_x.txt"].write_bytes(b"changed")
    af.fetch(tmp_path, "A/compression_x.txt")
    assert (
        len(server["asked"]) > count
        and paths["A/compression_x.txt"].read_bytes() == members["A/compression_x.txt"]
    )
    monkeypatch.setitem(af.FILES, "nanoindentation/readme.txt", (8, "0" * 64))
    paths["nanoindentation/readme.txt"].unlink()
    with pytest.raises(OSError, match="SHA-256"):
        af.fetch(tmp_path, "nanoindentation/readme.txt")
    assert not paths["nanoindentation/readme.txt"].exists()
    with pytest.raises(ValueError, match="not a file"):
        af.fetch(tmp_path, "A/scan.dcm")


def test_whole_archive_where_ranges_are_ignored(monkeypatch, server, tmp_path):
    """A server that answers a range request with the whole file: the archive downloaded
    whole, checked against its MD5 sum, its members taken out and the archive removed;
    refused when the archive is larger than ``largest``."""
    members = {
        "B/compression_x.txt": b"0 0 0 0\n0.02 0.1 -309.4 -2.3\n",
        "B/compression_y.txt": b"0 0 0 0\n0.02 0.1 -0.04 -292.4\n",
    }
    _record(monkeypatch, server, members, padding=1 << 16)
    server["ranges"] = False
    with pytest.raises(OSError, match="largest"):
        af.fetch(tmp_path, largest=1e3)
    paths = af.fetch(tmp_path)
    assert paths["B/compression_y.txt"].read_bytes() == members["B/compression_y.txt"]
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == [
        "compression_x.txt",
        "compression_y.txt",
    ]
    assert af.simulated_compression(tmp_path, "B")["y"] == pytest.approx((0.02, -0.04, -292.4))


def test_remote_file_reads_by_blocks(monkeypatch, server):
    """A file on the server read as a seekable file: the blocks read once, long reads in one
    request, a range refused when the answer is not that range."""
    data = bytes(range(256)) * 64
    server["files"]["f.bin"] = data
    remote = af.RemoteFile(af.URL.format("f.bin"), len(data), block=1024)
    remote.seek(-100, 2)
    assert remote.read() == data[-100:] and remote.requests == 1
    remote.seek(16000)
    assert remote.read(200) == data[16000:16200] and remote.requests == 1  # the same block
    remote.seek(10)
    assert remote.read(9000) == data[10:9010] and remote.requests == 2  # in one request
    remote.seek(0)
    buffer = bytearray(5)
    assert remote.readinto(buffer) == 5 and bytes(buffer) == data[:5]
    server["ranges"] = False
    remote.seek(4096)
    with pytest.raises(af.RangesRefused):
        remote.read(10)


# -- the readers --------------------------------------------------------------------------------


def test_read_xlsx(tmp_path):
    """Sheets in the order of the workbook, rows with their gaps, shared and inline strings,
    numbers, booleans and empty cells."""
    path = tmp_path / "book.xlsx"
    path.write_bytes(_xlsx({"first": [["a", 1.5, None, True], [], ["inline:b & c", -2.0]],
                            "second": [[None, None, 3.0]]}))  # fmt: skip
    sheets = af.read_xlsx(path)
    assert list(sheets) == ["first", "second"]
    assert sheets["first"] == [["a", 1.5, None, True], [], ["b & c", -2.0]]
    assert sheets["second"] == [[None, None, 3.0]]


def _ramp(section, slope, peak, lines=(1.0, 0.9, 1.1, 1.0, 0.95, 1.05)):
    """A sheet of the workbook of the tests: its five rows of heads, then a ramp of the
    nominal stress to ``peak`` with the strains of six extensometers (mstrain, negative),
    held at the peak after it, and the machine's columns."""
    stress = np.r_[np.linspace(0.0, peak, 41), np.full(5, peak)]
    mean = 1e3 * stress / slope
    rows = [["Specimen cross-section in mm2", None, section],
            ["Data from DIC", None, None, None, None, None, None, None, None, None, None,
             "Data from testing system"],
            [None, "Extensometer", 1, 2, 3, 4, 5, 6, "Mean 1-6"],
            ["Step N", "Time t", *[f"Line strain {k}" for k in range(6)], "|mean|", "stress", None,
             "Time t", "Force F", "Displacement u", "Nominal stress"],
            ["-", "in s"]]  # fmt: skip
    for k, (s, e) in enumerate(zip(stress, mean, strict=True)):
        strains = [-e * f for f in lines]
        rows.append([float(k), 0.1 * k, *strains, float(np.mean(strains) * -1), s, None,
                     0.01 * k, s * section, 1e-3 * k, s])  # fmt: skip
    rows.append([None] * 11 + [0.5, 1.0, 0.05, 0.01])  # the machine records longer
    return rows


def test_compression_tests(tmp_path):
    """The sheets of the tests, their section, their strains in units of 1, the slope of the
    stress against the mean strain on the ramp, and that of each extensometer."""
    book = {"Specimen A, x, 80N": _ramp(110.0, 6000.0, 0.73),
            "Specimen A, y, 350N ": _ramp(110.0, 5000.0, 3.18),
            "Notes": [["nothing"]]}  # fmt: skip
    (tmp_path / "Data_compression_tests.xlsx").write_bytes(_xlsx(book))
    tests = af.compression_tests(tmp_path)
    assert [(t.specimen, t.axis, t.peak) for t in tests] == [("A", "x", 80.0), ("A", "y", 350.0)]
    first, second = tests
    assert first.section == 110.0 and first.lines.shape == (46, 6) and len(first.force) == 47
    assert first.strain.max() == pytest.approx(0.73 / 6000.0)
    assert first.modulus() == pytest.approx(6000.0) and second.modulus() == pytest.approx(5000.0)
    np.testing.assert_allclose(second.moduli(), 5000.0 / np.array([1.0, 0.9, 1.1, 1.0, 0.95, 1.05]))
    assert first.modulus(window=(0.5, 0.9)) == pytest.approx(6000.0)


def test_nanoindentation(tmp_path):
    """The columns of the two patterns by name, the rows of the indents only."""
    head = ["No.", "File", "Sample", "Av.", "Pos", "X", "Y", "Z", "t", "F", "h", "H", "HVe", "E",
            "Er", "ns"]  # fmt: skip
    units = [None, None, None, None, None, "µm", "µm", "µm", "s", "mN", "µm", "GPa", "", "GPa"]
    folder = tmp_path / "nanoindentation"
    folder.mkdir()
    for name, force in (("Circle3", 30.0), ("Circle4", 50.0)):
        rows = [head, units]
        for k in range(3):
            rows.append([float(k + 1), f"VP3_{k}.DAT", "VP3", 1.0, float(k + 2), 80.0 * k, 0.0, 0.1,
                         14.0, force, 0.5 + k, 1.2, 0.0, 60.0 + k, 63.0 + k, 0.33])  # fmt: skip
        (folder / f"{name}_153_corr.xlsx").write_bytes(_xlsx({f"{name}_153_corr.xlsx": rows}))
    indents = af.nanoindentation(tmp_path)
    assert list(indents) == ["Circle3", "Circle4"]
    np.testing.assert_allclose(indents["Circle4"]["E"], [60.0, 61.0, 62.0])
    np.testing.assert_allclose(indents["Circle3"]["F"], 30.0)
    np.testing.assert_allclose(indents["Circle3"]["x"], [0.0, 80.0, 160.0])
    np.testing.assert_allclose(indents["Circle3"]["nu"], 0.33)


def test_volume_boxes_and_quarters(monkeypatch, tmp_path):
    """The solid (0 in the file) as 1, the box of the specimen or the authors', the voxels of
    the authors' meshes; the authors' quarters by the corner of each."""
    data = np.ones((12, 14, 6), dtype=np.uint8)
    data[2:10, 3:11, 1:5] = 0  # a block of solid, a speck beyond it along y
    data[5, 12, 2] = 0
    (tmp_path / "A").mkdir()
    np.save(tmp_path / "A" / "segmented_3D_volume.npy", data)
    monkeypatch.setitem(af.BOXES, "A", ((2, 10), (3, 11), (1, 5)))
    monkeypatch.setitem(af.AUTHORS_BOXES, "A", ((2, 10), (3, 13), (1, 5)))
    image = af.volume(tmp_path, "A")
    assert image.shape == (8, 8, 4) and image.data.all() and image.spacing == (af.VOXEL,) * 3
    assert image.metadata["specimen"] == "A" and image.metadata["name"] == "JM-25-19"
    whole = af.volume(tmp_path, "A", box=None)
    assert whole.shape == data.shape and whole.data.sum() == (data == 0).sum()
    authors = af.volume(tmp_path, "A", box="authors")
    assert authors.shape == (8, 10, 4)
    parts = af.quarters(authors)
    assert list(parts) == ["x2_y3", "x6_y3", "x2_y8", "x6_y8"]
    assert all(part.shape == (4, 5, 4) for part in parts.values())
    assert parts["x2_y8"].data[:, -1].sum() == 1 and parts["x2_y8"].data[3, 4, 1] == 1  # the speck
    assert parts["x6_y8"].data[:, -1].sum() == 0
    with pytest.raises(ValueError, match="authors' box"):
        af.quarters(image)
    with pytest.raises(ValueError, match="box"):
        af.volume(tmp_path, "A", box="mine")


def test_the_authors_results(tmp_path):
    """The authors' stiffness, moduli and shear moduli of the whole and of each quarter, and
    their simulated compressions, read from files of the record's forms."""
    folder = tmp_path / "C"
    for name in ("whole", "x81_y79", "x266_y79", "x81_y264", "x266_y264"):
        (folder / name).mkdir(parents=True)
        tensor = (np.eye(6) * (1000.0 if name == "whole" else 900.0)).tolist()
        (folder / name / "Chom.json").write_text(json.dumps(tensor))
        extreme = {"value": 1.0, "direction": [1.0, 0.0, 0.0]}
        (folder / name / "E_moduli.json").write_text(
            json.dumps(
                {
                    "E11": 7.0,
                    "E22": 8.0,
                    "E33": 6.0,
                    "Emax": dict(extreme, value=8.5),
                    "Emin": extreme,
                }
            )
        )
        (folder / name / "G_moduli.json").write_text(json.dumps(
            {"G11": 3.0, "G22": 3.1, "G33": 2.9, "Gmax": extreme, "Gmin": extreme}))  # fmt: skip
    for axis, line in (("x", "0.02 0.19 -406.36 -3.2"), ("y", "0.02 0.21 -11.5 -405.07")):
        (folder / f"compression_{axis}.txt").write_text(f"# a header\n0 0 0 0\n{line}\n")
    results = af.homogenization(tmp_path, "C")
    assert list(results) == ["whole", "x266_y264", "x266_y79", "x81_y264", "x81_y79"]
    assert (
        results["whole"]["stiffness"][0, 0] == 1000.0
        and results["x81_y79"]["stiffness"][1, 1] == 900.0
    )
    np.testing.assert_allclose(results["whole"]["young"], [7.0, 8.0, 6.0])
    assert results["whole"]["young_max"] == 8.5 and results["whole"]["young_min"] == 1.0
    np.testing.assert_allclose(results["x266_y79"]["shear"], [3.0, 3.1, 2.9])
    assert af.simulated_compression(tmp_path, "C") == {"x": (0.02, -406.36, -3.2),
                                                       "y": (0.02, -11.5, -405.07)}  # fmt: skip


def test_the_paper_holds_together():
    """The values transcribed from the paper agree with each other and with the record: the
    section of the workbook is that of the specimens as cut, the walls the mean of the two
    patterns, the moduli of the simulated tests their reactions over the sections and
    lengths of Table 7, the means of Table 10 those of the ramps of Table 9, the boxes of
    Table 4 the authors' boxes of voxels."""
    paper = af.PAPER
    assert af.SECTION == pytest.approx(paper["cut"][0] * paper["cut"][2])
    assert paper["wall_modulus"] / 1e3 == pytest.approx(
        np.mean([mean for mean, _ in paper["indents"].values()]), abs=0.005
    )
    for name, (lx, ly, _) in paper["boxes"].items():
        for k, axis in enumerate("xy"):
            reaction, modulus = paper["simulated"][name][axis]
            length = (lx, ly)[k]
            computed = -reaction * length / (paper["sections"][name][k] * 0.02) / 1e3
            assert computed == pytest.approx(modulus, abs=0.006), (name, axis)
            ramps = [v for (s, a, _), v in paper["measured"].items() if (s, a) == (name, axis)]
            assert paper["means"][name][k] == pytest.approx(np.mean(ramps), abs=0.006)
        voxels = [stop - start for start, stop in af.AUTHORS_BOXES[name]]
        np.testing.assert_allclose(np.array(voxels) * af.VOXEL, paper["boxes"][name], atol=0.006)
        quarters = [key for key in paper["homogenized"] if key.startswith(f"{name}(")]
        assert len(quarters) == 4
    assert paper["voxel"] == pytest.approx(4 * af.SCAN_VOXEL)


def test_the_scans_show_plates_of_five_millimetres():
    """Read through their raw scans, the plates are 4.7 to 5.1 mm thick, as cut, their metal
    spread over more of the stack by their tilt, and the volumes hold their cores."""
    for name in af.SPECIMENS:
        scan = af.scan_thickness(name)
        core = (af.BOXES[name][2][1] - af.BOXES[name][2][0]) * af.VOXEL
        assert 4.6 < scan["thickness"] < 5.2 and core < 0.75 * scan["thickness"]
        assert scan["metal"] > scan["thickness"]
    with pytest.raises(ValueError, match="one of"):
        af.scan_slice("D", 0)


def test_dicom_pixels():
    """The grey levels of an uncompressed DICOM slice: its rows and columns from their tags,
    its pixels the last bytes of the file."""

    def element(group, number, vr, value):
        return (group.to_bytes(2, "little") + number.to_bytes(2, "little") + vr
                + len(value).to_bytes(2, "little") + value)  # fmt: skip

    pixels = np.arange(12, dtype="<u2").reshape(3, 4)
    raw = (b"\0" * 128 + b"DICM" + element(0x0028, 0x0010, b"US", (3).to_bytes(2, "little"))
           + element(0x0028, 0x0011, b"US", (4).to_bytes(2, "little"))
           + (0x7FE0).to_bytes(2, "little") + (0x0010).to_bytes(2, "little") + b"OW\0\0"
           + (24).to_bytes(4, "little") + pixels.tobytes())  # fmt: skip
    np.testing.assert_array_equal(af._dicom_pixels(raw), pixels)
    with pytest.raises(ValueError, match="no rows"):
        af._dicom_pixels(b"\0" * 200)


def test_the_modulus_between_the_papers_stresses():
    """The modulus of a ramp is its slope between the nominal stresses of the paper (0.2 to
    0.6 MPa to 80 N), whatever the ramp does beyond them; other stresses or fractions of the
    peak may be asked for."""
    stress = np.linspace(0.0, 0.8, 81)
    strain = np.where(stress <= 0.6, stress / 6000.0, 0.6 / 6000.0 + (stress - 0.6) / 3000.0)
    lines = -np.repeat(strain[:, None], 6, axis=1)
    test = af.CompressionTest("A", "x", 80.0, 110.0, np.arange(81.0), lines, strain, stress,
                              np.arange(81.0), 110.0 * stress, strain)  # fmt: skip
    assert test.modulus() == pytest.approx(6000.0)
    assert test.modulus((0.65, 0.8)) == pytest.approx(3000.0)
    assert test.modulus(window=(0.5, 1.0)) < 5000.0
    np.testing.assert_allclose(test.moduli(), 6000.0)
