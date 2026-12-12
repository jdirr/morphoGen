"""The data of the DVC Challenge 2.0 (morphogen.validation.dvc_challenge): fetched and checked
against their SHA-256 sums (here from a fake server), read from their archives, and the
tables of the paper kept whole and consistent."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from morphogen.validation import dvc_challenge as dc


def _archive(volume=None, *, mat=None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(
            "Toy/metadata.json",
            json.dumps({"dataset_name": "Toy", "voxel_size_um": [0.5, 0.5, 2.0]}),
        )
        if volume is not None:
            tifffile = pytest.importorskip("tifffile")
            page = io.BytesIO()
            tifffile.imwrite(page, volume)
            z.writestr("Toy/tiff_files/stack0.tif", page.getvalue())
        if mat is not None:
            z.writestr("synthetic_data/Toy/Toy_noise_ws60_st60.mat", mat)
    return buffer.getvalue()


def test_the_record_and_the_tables():
    assert len(dc.FILES) == 41 and len(dc.TABLE) == 37
    assert set(dc.TABLE) <= set(dc.FILES)
    assert sum(size for _, size, _ in dc.FILES.values()) == pytest.approx(204.5e9, rel=0.01)
    for name, row in dc.TABLE.items():
        assert len(row["shape"]) == 3 and len(row["noise_floor"]) == 3, name
        assert row["mesoscale"] > row["feature"] > 0
        assert np.all(np.asarray(np.atleast_1d(row["subset"])) % 2 == 1)
    # the repeated scans carry a bias; the others were given a synthetic noise
    biased = {k for k, row in dc.TABLE.items() if row["bias"] is not None}
    assert biased == {f"DVC1_S{i}" for i in ("1", "2", "3", "4", "5a", "5b", "6")} | {
        "Nguyen_LaminaCribrosa"
    }
    assert (
        dc.TABLE["Chen_Balsa"]["rve"] == (240, 160)
        and dc.TABLE["Shaikeea_Polymer"]["rve"][0] is None
    )
    np.testing.assert_array_equal(dc.paper_axes([[1, 2, 3]]), [[2, 1, 3]])


def test_archives_fetched_checked_and_kept(tmp_path, monkeypatch):
    payload = _archive()
    monkeypatch.setitem(
        dc.FILES,
        "Toy",
        ("synthetic_data/Toy.zip", len(payload), hashlib.sha256(payload).hexdigest()),
    )
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(dc.urllib.request, "urlopen", urlopen)
    paths = dc.fetch("Toy", tmp_path)
    assert asked == [dc.RECORD + "synthetic_data/Toy.zip"] and paths["Toy"].read_bytes() == payload
    dc.fetch(["Toy"], tmp_path)
    assert len(asked) == 1  # kept
    monkeypatch.setitem(dc.FILES, "Toy", ("synthetic_data/Toy.zip", len(payload), "0" * 64))
    with pytest.raises(OSError, match="SHA-256"):
        dc.fetch("Toy", tmp_path)
    assert not (tmp_path / "Toy.zip").exists()
    with pytest.raises(ValueError, match="largest"):
        dc.fetch("Shaikeea_Polymer", tmp_path)
    with pytest.raises(ValueError, match="not a dataset"):
        dc.fetch("Nobody", tmp_path)


def test_volumes_read_in_morphogens_axes(tmp_path):
    stack = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)  # pages (z, y, x)
    path = tmp_path / "Toy.zip"
    path.write_bytes(_archive(stack))
    images = dc.volumes(path)
    image = images["stack0"]
    assert image.shape == (4, 3, 2) and image.spacing == (0.5, 0.5, 2.0)
    np.testing.assert_array_equal(image.data, stack.transpose(2, 1, 0))
    assert image.metadata["dataset"] == "Toy"


def test_noise_results_of_the_authors(tmp_path):
    from scipy import io as sio

    buffer = io.BytesIO()
    sio.savemat(
        buffer,
        {
            "DVCpara": {"winsize": np.array([60, 60, 60]), "winstepsize": np.array([60, 60, 60])},
            "ResultDisp": {"U": np.zeros(30)},
            "mean_ux": 0.1,
            "mean_uy": 0.2,
            "mean_uz": 0.3,
            "std_ux": 0.01,
            "std_uy": 0.02,
            "std_uz": 0.03,
        },
    )
    path = tmp_path / "noise.zip"
    path.write_bytes(_archive(mat=buffer.getvalue()))
    out = dc.noise_results(path)
    row = out["Toy/Toy_noise_ws60_st60.mat"]
    assert row["subset"] == [61, 61, 61] and row["step"] == [60, 60, 60] and row["points"] == 10
    assert row["std"] == pytest.approx([0.01, 0.02, 0.03]) and row["mean"][2] == pytest.approx(0.3)
