"""The tool of the piezoelectric patches wired to circuits: a beam whose circuits resonate at the
frequency asked for, and a morphology of the workspace whose layer of ceramic gives the same
shares as the library in SI units."""

import json

import numpy as np
import pytest

import morphogen as mg
from morphogen.domain import Domain
from morphogen.gui import api, tools
from morphogen.gui.tools import ToolJob
from morphogen.homogenization import (
    Electrodes,
    Material,
    Shunt,
    patch_capacitance,
    piezoelectric_ceramic,
    row_scattering,
    tuned_inductance,
)
from morphogen.models.lattice_field import LatticeField


def _run(session, **params):
    job = ToolJob({"tool": "shunted_patches", "params": params}, session)
    job._run()  # synchronously
    status = job.status()
    assert status["state"] == "done", status.get("error")
    json.dumps(status)  # sent to the page as it is
    return status["result"]


def _table(result, start: str) -> list[dict]:
    table = next(t for t in result["tables"] if t["title"].startswith(start))
    return [dict(zip(table["columns"], row, strict=True)) for row in table["rows"]]


def _layers() -> np.ndarray:
    data = np.zeros((16, 2, 2), np.uint8)
    data[4:12] = 1
    return data


@pytest.fixture
def workspace(tmp_path):
    """A session that holds a layer of ceramic between two layers of metal, along x."""
    session = api.Session(tmp_path)
    key, _ = session.folder()
    micro = LatticeField(Domain(size=(16.0, 2.0, 2.0), periodic=True), _layers())
    session.add(key, "morphology", "layers", micro=micro, phases={"0": "metal", "1": "ceramic"})
    return session, key


def test_the_form(tmp_path):
    """The fields of the beam by default, those of a morphology and of a custom ceramic hidden."""
    form = tools.TOOLS["shunted_patches"] if tools.catalog() else None
    p = form.parse({}, api.Session(tmp_path))
    assert p["geometry"] == "beam" and p["source"] is None and p["stiffness"] is None
    assert p["ceramic"] == "PZT-5H" and p["circuit"] == "parallel" and p["inductance"] is None
    assert form.parse({"circuit": "open"}, None)["resistance"] is None
    fields = {f["name"]: f for f in form.to_dict()["fields"]}
    assert fields["resolution"]["when"] == {"geometry": ["morphology"], "mesh": ["voxels"]}
    assert fields["densities"]["required"] and fields["circuit"]["group"] == "Circuit"
    with pytest.raises(ValueError, match="required"):
        form.parse({"geometry": "morphology"}, None)


def test_a_beam_with_patches(tmp_path):
    """The circuits left blank resonate at the frequency asked for: they harvest the most of a
    bending wave there, and the shares sum to one; the beam shaken, its patches on one face."""
    session = api.Session(tmp_path)
    beam = {"lowest": 2400, "highest": 4000, "steps": 9, "tuned": 3200}
    r = _run(session, **beam)
    v, rows = r["values"], _table(r, "shares of the power")
    assert abs(v["most harvested at (Hz)"] - 3200) <= 200 and v["most harvested"] > 0.75
    assert v["capacitance of the patches (nF)"] > 1.5 * v["capacitance, held still (nF)"]
    omega, c = 2 * np.pi * 3200, 1e-9 * v["capacitance of the patches (nF)"]
    assert v["inductance (H)"] == pytest.approx(tuned_inductance(c, omega))
    assert v["resistance (Ω)"] == pytest.approx(3 / (omega * c))
    for row in rows:
        shares = [row[k] for k in ("reflected", "transmitted", "dissipated", "harvested")]
        assert sum(shares) == pytest.approx(1.0, abs=1e-6)  # the digits of the page
        assert row["transmitted, circuits open"] > 0.9
    assert min(row["transmitted"] for row in rows) < 0.2
    patches = _table(r, "cell by cell")
    assert len(patches) == 10
    assert sum(row["harvested"] for row in patches) == pytest.approx(v["most harvested"])
    assert [f["title"] for f in r["figures"]] == ["the cell", "shares of the power"]
    shaken = _run(session, **{**beam, "steps": 3, "count": 2}, excitation="base", faces="upper",
                  circuit="resistance", beam_loss=0.01, dielectric_loss=0.02)  # fmt: skip
    assert shaken["values"]["most harvested (µW/µm²)"] > 0
    assert "inductance (H)" not in shaken["values"]
    assert len(_table(shaken, "transmissibility")) == 3


def test_circuits_of_the_form(tmp_path):
    """Nothing harvested by an open and a short circuit; an added capacitance moves the
    inductance, in parallel and in series; the constants of a ceramic given one by one."""
    session = api.Session(tmp_path)
    beam = {"count": 1, "steps": 2, "lowest": 3000, "highest": 3200, "tuned": 3200}
    for circuit in ("open", "short"):
        r = _run(session, **beam, circuit=circuit)
        assert "most harvested" not in r["values"] and "resistance (Ω)" not in r["values"]
    omega = 2 * np.pi * 3200
    given = {"ceramic": "custom", "stiffness": "126 79.1 83.9 117 23", "coupling": "-6.5 23.3 17",
             "permittivities": [1699.76, 1470.49]}  # fmt: skip
    for circuit, added in (("parallel", -5), ("series", -50)):
        v = _run(session, **beam, **given, circuit=circuit, added=added)["values"]
        c = v["capacitance of the patches (nF)"]
        assert c == pytest.approx(19.6235, rel=1e-4)  # that of PZT-5H by its name
        seen = c + added if circuit == "parallel" else 1 / (1 / c + 1 / added)
        assert v["inductance (H)"] == pytest.approx(tuned_inductance(1e-9 * seen, omega))
    for wrong, message in (({"added": -30}, "none resonates"), ({"tuned": -1}, "tuned at"),
                           ({**given, "coupling": "1 2"}, "coupling of the ceramic: 3 values"),
                           ({"patch": 70}, "shorter than the cell")):  # fmt: skip
        with pytest.raises(AssertionError, match=message):
            _run(session, **{**beam, **wrong})


def test_a_morphology_with_a_layer_of_ceramic(workspace):
    """The layer of the workspace, its lengths in mm, against the library in SI units."""
    session, key = workspace
    params = {"geometry": "morphology", "source": key, "resolution": 2, "densities": [2700, 1],
              "materials": {"0": {"young": 100, "poisson": 0.3}}, "poling": "x", "wave": "P",
              "count": 3, "lowest": 7e4, "highest": 1.5e5, "steps": 3, "tuned": 1e5}  # fmt: skip
    r = _run(session, **params)
    image = mg.VoxelImage(_layers(), 1e-3, periodic=True)
    materials = {0: Material(young=100e9, poisson=0.3, density=2700.0),
                 1: piezoelectric_ceramic("PZT-5H", "x")}  # fmt: skip
    pair, omega = Electrodes(live=(1, "+x"), ground=(1, "-x")), 2e5 * np.pi
    c = patch_capacitance(image, materials, pair, order=2, held="ends")[0]
    shunt = Shunt(resistance=3 / (omega * c), inductance=tuned_inductance(c, omega))
    direct = row_scattering(image, materials, 2 * np.pi * np.array([7e4, 1.1e5, 1.5e5]), count=3,
                            order=2, electrodes=pair, shunts=shunt)  # fmt: skip
    rows = _table(r, "shares of the power")
    found = [row["harvested"] for row in rows]
    np.testing.assert_allclose(found, direct.harvested.sum(axis=1), rtol=1e-3)
    assert max(found) > 0.6
    # the electrodes swapped: the same power
    swapped = _run(session, **{**params, "piezoelectric": [1], "turned": [1], "steps": 2})
    first = _table(swapped, "shares of the power")[0]
    assert first["harvested"] == pytest.approx(found[0], rel=1e-3)
    for wrong, message in (({"piezoelectric": [3]}, "piezoelectric phases: among"),
                           ({"piezoelectric": [0]}, "end face"),
                           ({"materials": {"0": {"young": 1, "poisson": 0.3}, "1": "void"}},
                            "void, or not in the cell")):  # fmt: skip
        with pytest.raises(AssertionError, match=message):
            _run(session, **{**params, **wrong})
