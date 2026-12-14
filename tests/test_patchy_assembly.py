"""The patchy tiles of Lin et al. (2026) (morphogen.validation.patchy_assembly): the record
fetched and checked against its SHA-256 sums (here from a fake server), the designs read
from the file names, and the snapshots and the authors' processed data read without their
code."""

from __future__ import annotations

import hashlib
import io
import zipfile

import numpy as np
import pytest

from morphogen.validation import patchy_assembly as pa


def _tile_beads(centre, angle, bits, p):
    """The beads of a tile as the record writes them (y up): 3 x 3 cores, the central one of
    type 3, patches at (1 + p) from the centre on the sites read clockwise."""
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    beads = []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            beads.append(((i, j), 3 if i == j == 0 else 1))
    # clockwise from the left end of the top edge: top, right, bottom, left
    normals = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    for e, n in enumerate(normals):
        n = np.array(n, dtype=float)
        t = np.array([n[1], -n[0]])  # clockwise tangent
        for s, along in enumerate((-1.0, 0.0, 1.0)):
            if bits[3 * e + s]:
                beads.append((tuple((1 + p) * n + along * t), 2))
    return [(np.asarray(centre) + rot @ np.asarray(x, dtype=float), k) for x, k in beads]


def _data_file(tiles, box, lo=-2.0) -> str:
    lines = [
        "LAMMPS data file via write_data, version 29 Sep 2021, timestep = 50600001",
        "",
        "0 atoms",
        "3 atom types",
        "",
        f"{lo} {lo + box} xlo xhi",
        f"{lo} {lo + box} ylo yhi",
        "-0.5 0.5 zlo zhi",
        "",
        "Atoms # molecular",
        "",
    ]
    atom = 0
    for m, beads in enumerate(tiles, start=1):
        for x, k in beads[::-1]:  # not in order
            atom += 1
            w = np.mod(x - lo, box) + lo  # wrapped into the box
            lines.append(f"{atom} {m} {k} {float(w[0])!r} {float(w[1])!r} 0 0 0 0")
    lines += ["", "Velocities", ""] + [f"{i} 0 0 0" for i in range(1, atom + 1)]
    return "\n".join(lines) + "\n"


def test_designs_read_from_the_names():
    bits, p = pa.design_of("64610.20.data")
    np.testing.assert_array_equal(bits, [1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1])
    assert p == 0.2
    assert pa.name_of(bits, p) == "64610.20"
    assert pa.design_of("77771.00")[1] == 1.0
    for bad in ("6461.20", "84610.20.data", "6461a.20"):
        with pytest.raises(ValueError):
            pa.design_of(bad)
    # the rotations of a design: cyclic shifts of three bits, mirror images apart
    b = pa.design_of("21000.10")[0]
    np.testing.assert_array_equal(pa.canonical(np.roll(b, 3)), pa.canonical(b))
    assert not np.array_equal(pa.canonical(pa.design_of("20010.10")[0]), pa.canonical(b))


def test_snapshot_read_unwrapped_in_the_frames_of_the_tiles():
    box, p = 20.0, 0.3
    bits = pa.design_of("21000.30")[0]
    tiles = [
        _tile_beads((0.4, 9.0), 0.3, bits, p),  # across the edge x = lo
        _tile_beads((9.0, 17.7), 1.2, bits, p),  # across y = lo + box
    ]
    snap = pa.read_snapshot(_data_file(tiles, box).encode(), "21000.30.data")
    assert snap.n_tiles == 2 and snap.box == box and snap.timestep == 50600001
    np.testing.assert_allclose(snap.centres, [[0.4, 9.0], [9.0, 17.7]], atol=1e-12)
    np.testing.assert_allclose(snap.angles, [0.3, 1.2], atol=1e-9)
    for i in range(2):
        beads = snap.positions[snap.tile == i]
        assert np.ptp(beads, axis=0).max() < 5  # unwrapped about the centre
        radii = np.sort(np.hypot(*snap.patches(i).T))
        np.testing.assert_allclose(radii, [1 + p, np.hypot(1 + p, 1)])
    np.testing.assert_array_equal(snap.bits, bits)
    with pytest.raises(ValueError, match="name"):
        pa.read_snapshot(b"abc")


def test_snapshots_of_an_archive(tmp_path):
    box, p = 30.0, 0.5
    path = tmp_path / "square_dataset.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("simulation_data/", "")
        for name in ("10000.50", "40000.50"):
            bits = pa.design_of(name)[0]
            text = _data_file([_tile_beads((5, 5), 0.0, bits, p)], box)
            z.writestr(f"simulation_data/{name}.data", text)
    snaps = list(pa.snapshots(path))
    assert [s.name for s in snaps] == ["10000.50.data", "40000.50.data"]
    # code 4 is the first site met clockwise, code 1 the last: mirror images of each other
    first, last = (s.patches(0)[0] for s in snaps[::-1])
    np.testing.assert_allclose(np.abs(first), np.abs(last))
    assert next(pa.snapshots(path, ["40000.50"])).name == "40000.50.data"
    with pytest.raises(KeyError):
        next(pa.snapshots(path, ["77770.10"]))


def test_processed_data_and_targets(tmp_path):
    x = tmp_path / "x.csv"
    y = tmp_path / "y.csv"
    x.write_text(
        ",".join([f"b{i}" for i in range(12)] + ["last_param", "source_filename"])
        + "\n"
        + "1,1,0,1,0,0,1,1,0,0,0,1,0.2,64610.20.data\n"
        + "0,0,1,0,0,0,0,0,0,0,0,0,0.1,10000.10.data\n"
    )
    cols = [f"rdf_bin{i}" for i in range(18)] + [f"bo{i}" for i in range(140)]
    cols += [f"voronoi_feature{i}" for i in range(35)]
    rows = np.arange(2 * 193, dtype=float).reshape(2, 193) / 1000
    y.write_text(",".join(cols) + "\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n")
    data = pa.processed(x, y)
    assert data.names == ["64610.20.data", "10000.10.data"]
    np.testing.assert_allclose(data.protrusion, [0.2, 0.1])
    assert data.x.shape == (2, 13) and data.block("VC").shape == (2, 35)
    np.testing.assert_allclose(data.block("RDF")[1], rows[1, :18])
    x.write_text(x.read_text().replace("0.2,64610", "0.2,64620"))
    with pytest.raises(ValueError, match="bits"):
        pa.processed(x, y)
    t = tmp_path / "t.csv"
    t.write_text("lattice_name,a,b\nsquare_lattice,1,2\nPythagorean_lattice,3,4\n")
    assert list(pa.targets(t)) == ["square_lattice", "Pythagorean_lattice"]


def test_files_fetched_checked_and_kept(tmp_path, monkeypatch):
    payload = b"lattice_name,a\nsquare_lattice,1\n"
    monkeypatch.setitem(
        pa.FILES,
        "targets",
        (pa._CODE + "targets/target_y_RDF%2BBO%2BVC.csv", len(payload),
         hashlib.sha256(payload).hexdigest()),
    )  # fmt: skip
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(pa.urllib.request, "urlopen", urlopen)
    paths = pa.fetch("targets", tmp_path)
    assert paths["targets"].name == "target_y_RDF+BO+VC.csv"
    assert paths["targets"].read_bytes() == payload and len(asked) == 1
    pa.fetch(["targets"], tmp_path)
    assert len(asked) == 1  # kept
    monkeypatch.setitem(pa.FILES, "targets", (asked[0], len(payload), "0" * 64))
    with pytest.raises(OSError, match="SHA-256"):
        pa.fetch("targets", tmp_path)
    with pytest.raises(ValueError, match="largest"):
        pa.fetch("simulations", tmp_path)
    with pytest.raises(ValueError, match="not a file"):
        pa.fetch("nothing", tmp_path)


def test_the_record():
    assert set(pa.FILES) == {"simulations", "x_train", "x_test", "y_train", "y_test", "targets"}
    assert all(len(sha) == 64 for _, _, sha in pa.FILES.values())
    assert pa.COMMIT in pa.FILES["targets"][0]


def _toy(names, values):
    y = np.zeros((len(names), 193))
    y[:, 18:] = np.asarray(values, dtype=float)[:, None]
    bits = np.array([pa.design_of(n)[0] for n in names])
    p = np.array([pa.design_of(n)[1] for n in names])
    return pa.Processed(list(names), bits, p, y, [f"c{i}" for i in range(193)])


def test_runs_found_by_design_under_rotation():
    train = _toy(["21000.30.data", "64610.20.data"], [0.1, 0.2])
    test = _toy(["10000.10.data"], [0.3])
    data = train + test
    assert data.names[-1] == "10000.10.data" and data.y.shape == (3, 193)
    b = pa.design_of("21000.30")[0]
    designs = [
        np.r_[np.roll(b, 6), 0.29],  # a rotation, p to the nearest tenth
        np.r_[pa.design_of("10000.10")[0], 0.1],
        np.r_[pa.design_of("20010.30")[0], 0.3],  # the mirror image: no run
    ]
    np.testing.assert_array_equal(data.rows(designs), [0, 2, -1])
    with pytest.raises(ValueError, match="different"):
        train + pa.Processed([], np.zeros((0, 12)), np.zeros(0), np.zeros((0, 2)), ["a", "b"])


def test_true_losses_and_the_oracle():
    data = _toy(["21000.30.data", "64610.20.data", "10000.10.data"], [0.1, 0.2, 0.3])
    target = np.full(175, 0.2)

    def scale(y):
        return np.asarray(y) * 10.0

    designs = [np.r_[pa.design_of(n)[0], pa.design_of(n)[1]] for n in ("10000.10", "20010.30")]
    loss = pa.true_losses(data, designs, target, scale)
    np.testing.assert_allclose(loss[0], 1.0)
    assert np.isnan(loss[1])
    rows, losses = pa.oracle(data, target, scale)
    np.testing.assert_array_equal(rows, [1, 0, 2])
    np.testing.assert_allclose(losses, [0.0, 1.0, 1.0])


def test_paper_descriptors_of_a_lattice():
    n = 12
    side = 3.5
    ij = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2)
    v = pa.paper_descriptors(ij * side, n * side)
    assert v.shape == (193,)
    bo = v[18:158].reshape(7, 20)
    assert bo[2, -1] == 1.0  # |psi_4| = 1 on squares
    vc = v[158:]
    assert vc.sum() == pytest.approx(1.0) and vc[np.argmax(vc)] == 1.0
    # the area of a square over the disc of its side: 4 / pi, in bin 4 of 35 on [1, 3]
    assert np.argmax(vc) == int((4 / np.pi - 1) / (2 / 35))
    assert v[:9].max() <= 1.0  # positions over the first, divided by 9
    with pytest.raises(ValueError):
        pa.paper_descriptors(ij * side, n * side, which=("XX",))


def test_targets_mapped_onto_exact_tilings():
    assert len(pa.TARGETS) == 14 and pa.TARGETS["gyrated_hexagonal_lattice"] == "gyrated_hexagonal"
    exact = pa.exact_targets()
    assert exact["square_lattice"].shape == (175,)
    np.testing.assert_allclose(exact["gyrated_hexagonal_lattice"], exact["3_4_6_lattice"])
    assert pa.design_space().n_variables == 13
    b = pa.design_of("21000.30")[0]
    np.testing.assert_array_equal(
        pa.rotations().canonical(np.r_[np.roll(b, 3), 0.3][None])[0][:12],
        pa.rotations().canonical(np.r_[b, 0.3][None])[0][:12],
    )
