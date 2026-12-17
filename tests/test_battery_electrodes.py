"""The battery electrodes of the NLR library and the values of Usseglio-Viretta et al. (2018)
(morphogen.validation.battery_electrodes): the record whole and consistent with the paper's
own arithmetic, the volumes fetched and checked against their SHA-256 sums (here from a
fake server) and read with their through-plane axis along z."""

from __future__ import annotations

import hashlib
import io

import numpy as np
import pytest

from morphogen.validation import battery_electrodes as be


def test_the_record():
    assert len(be.ELECTRODES) == 14 and len(be.FILES) == 28
    assert set(be.FILES) == {(name, omega) for name in be.ELECTRODES for omega in be.OMEGAS}
    assert sum(size for _, size, _ in be.FILES.values()) == pytest.approx(118.6e6, rel=0.001)
    assert len({sha for _, _, sha in be.FILES.values()}) == 28
    for (name, omega), (file, _, sha) in be.FILES.items():
        number, state = name.split("-")
        stem = f"{be.material(name).lower()}-{number}-{state.lower()}-withcbd-"
        assert file.startswith(stem + ("w001" if omega == 0.01 else "w099")), file
        assert len(sha) == 64 and int(sha, 16) >= 0
    assert set(be.COLUMNS_THROUGH_PLANE) <= set(be.ELECTRODES)
    assert "DOE" in be.LICENCE and "this entire notice appears in all copies" in be.LICENCE
    assert "10.1149/2.0731814jes" in be.SOURCES[0] and be.LIBRARY in be.SOURCES[1]


@pytest.mark.parametrize("name", list(be.ELECTRODES))
def test_the_tables_of_the_paper(name):
    """The fractions of a recipe add up to one; the TauFactor value lies within the bounds,
    and the bounds times the corrective factors give the factors of the pores of Table III
    (its own arithmetic, a check of the transcription); the factors grow with the
    calendering; what was not measured is None."""
    row = be.ELECTRODES[name]
    assert row["porosity"] + row["active"] + row["cbd"] == pytest.approx(1.0, abs=1e-3)
    assert row["segmented"] > row["porosity"]
    low, high = row["bounds"]
    assert low <= row["taufactor"] <= high
    assert low <= row["fenics"][0] <= row["fenics"][1] <= high
    k = row["corrective"]
    assert row["micro"][0] == pytest.approx(low * k[0], abs=0.006)
    assert row["micro"][1] == pytest.approx(high * k[1], abs=0.006)
    assert (row["measured"] is None) == (row["cells"] == 0)
    assert set(row["notes"]) <= set(be.FOOTNOTES)
    if row["calendered"]:
        loose = name.replace("CAL", "UNCAL")
        if loose in be.ELECTRODES:
            assert row["taufactor"] > be.ELECTRODES[loose]["taufactor"]
            assert row["porosity"] < be.ELECTRODES[loose]["porosity"]


def test_wrong_names():
    with pytest.raises(ValueError, match="not an electrode"):
        be.material("9-CAL")
    with pytest.raises(ValueError, match="omega"):
        be.fetch("1-CAL", "nowhere", omegas=0.5)


def test_volumes_fetched_checked_and_kept(tmp_path, monkeypatch):
    payload = b"a stack of pages"
    file = "nmc-1-cal-withcbd-w099-binarized.tif?sfvrsn=0"
    monkeypatch.setitem(
        be.FILES, ("1-CAL", 0.99), (file, len(payload), hashlib.sha256(payload).hexdigest())
    )
    asked = []

    def urlopen(request, timeout):
        asked.append(request)
        return io.BytesIO(payload)

    monkeypatch.setattr(be.urllib.request, "urlopen", urlopen)
    paths = be.fetch("1-CAL", tmp_path, omegas=0.99)
    path = paths["1-CAL", 0.99]
    assert [request.full_url for request in asked] == [be.URL + file]
    assert asked[0].get_header("User-agent").startswith("morphoGen/")  # not Python's
    assert path.name == "nmc-1-cal-withcbd-w099-binarized.tif"
    assert path.read_bytes() == payload
    be.fetch(["1-CAL"], tmp_path, omegas=(0.99,))
    assert len(asked) == 1  # kept
    monkeypatch.setitem(be.FILES, ("1-CAL", 0.99), (file, len(payload), "0" * 64))
    with pytest.raises(OSError, match="SHA-256"):
        be.fetch("1-CAL", tmp_path, omegas=0.99)
    assert not path.exists()


def test_volumes_read_with_z_through_plane(tmp_path):
    """The pages of a stack are z, its columns x; for the five skeletons whose columns are
    through-plane, the columns are z; the voxels are those of the material."""
    tifffile = pytest.importorskip("tifffile")
    stack = np.zeros((5, 4, 3), np.uint8)  # (pages, rows, columns)
    stack[1] = 2
    stack[..., 0] = 1
    for name, columns in (("2-CAL", False), ("6-CAL", True)):
        file = be.FILES[name, 0.01][0].split("?")[0]
        tifffile.imwrite(tmp_path / file, stack)
        image = be.read_volume(tmp_path / file)
        assert image.metadata["electrode"] == name
        if columns:
            assert image.shape == (5, 4, 3) and np.all(image.data[1] == np.where(
                np.arange(3) == 0, 1, 2)[None, :])  # fmt: skip
            assert image.spacing == (0.126, 0.126, 0.126)
        else:
            assert image.shape == (3, 4, 5) and np.all(image.data[0] == 1)
            assert np.all(image.data[1:, :, 1] == 2) and image.spacing == (0.398,) * 3
    other = tmp_path / "other.tif"
    tifffile.imwrite(other, stack)
    with pytest.raises(ValueError, match="name its electrode"):
        be.read_volume(other)
    assert be.read_volume(other, "4-CAL").shape == (3, 4, 5)
