"""The tool of the periodic element in the interface: the mesh of one cell of a morphology
of the workspace (its box, the whole grains of a periodic tessellation, or the whole cells
of its germs repeated by an oblique lattice), its effective law, its response to a mixed
loading and the links of its nodes."""

import numpy as np
import pytest

from morphogen.domain import Domain
from morphogen.gui import api
from morphogen.gui.tools import ToolJob
from morphogen.mesh.conforming import has_mmg
from morphogen.models.base import model_from_config
from morphogen.seeding import derive_seed

needs_mmg = pytest.mark.skipif(not has_mmg(), reason="MMG (pymmg) is not installed")


def _session(tmp_path, config, size=1.0):
    session = api.Session(tmp_path)
    model = model_from_config(config)
    micro = model.generate(Domain(size=size, periodic=True), derive_seed(3, 0))
    key, _ = session.folder()
    session.add(key, "morphology", config["type"], micro=micro, seed=3,
                model=model.to_config(), domain={"size": size, "periodic": True},
                phases={"0": "matrix", "1": "grains"})  # fmt: skip
    return session, key


def _run(session, params):
    job = ToolJob({"tool": "periodic_element", "params": params}, session)
    job._run()  # synchronously
    status = job.status()
    assert status["state"] == "done", status.get("error")
    return status["result"]


@needs_mmg
def test_the_whole_grains_of_a_polycrystal(tmp_path):
    """The whole grains of a periodic Voronoi polycrystal of copper: the effective
    stiffness between the bounds of Voigt and Reuss, the uniaxial stress applied."""
    session, item = _session(tmp_path, {"type": "voronoi", "n_cells": 6,
                                        "crystal_orientations": True})  # fmt: skip
    res = _run(session, {"source": item, "crystal": "cubic", "cell": "whole",
                         "element_size": 0.3, "order": "1", "loading": "S11=0.01"})  # fmt: skip
    values = res["values"]
    assert values["links"] > 0 and values["S11"] == pytest.approx(0.01, rel=1e-9)
    stiffness = np.array(res["tables"][0]["rows"])[:, 1:].astype(float)
    bulk = (1.684 + 2 * 1.214) / 3  # (C11 + 2 C12) / 3 of copper
    # (the bulk modulus; the tables of the page to six digits)
    assert stiffness[:3, :3].sum() / 9 == pytest.approx(bulk, rel=1e-5)
    titles = [t["title"] for t in res["tables"]]
    assert any("response" in t for t in titles)
    files = str(res["files"])
    assert "links.csv" in files and "equations.inp" in files and "cell.vtu" in files


@needs_mmg
def test_the_whole_cells_of_an_oblique_lattice(tmp_path):
    """The germs of a periodic Voronoi polycrystal of copper repeated by a lattice of
    hexagonal prisms: the bulk modulus of the cubic crystals, whatever their grains; the
    periods of the lattice checked."""
    session, item = _session(tmp_path, {"type": "voronoi", "n_cells": 5,
                                        "crystal_orientations": True})  # fmt: skip
    params = {"source": item, "crystal": "cubic", "cell": "whole", "element_size": 0.3,
              "order": "1", "periods": "1,0,0; 0.5,0.8660254,0; 0,0,1.2",
              "loading": "S11=0.01"}  # fmt: skip
    res = _run(session, params)
    assert res["values"]["links"] > 0 and res["values"]["S11"] == pytest.approx(0.01, rel=1e-9)
    stiffness = np.array(res["tables"][0]["rows"])[:, 1:].astype(float)
    assert stiffness[:3, :3].sum() / 9 == pytest.approx((1.684 + 2 * 1.214) / 3, rel=1e-5)
    job = ToolJob({"tool": "periodic_element", "params": {**params, "periods": "1,0;0,1"}},
                  session)  # fmt: skip
    job._run()
    assert job.status()["state"] == "error" and "3 rows" in job.status()["error"]


@needs_mmg
def test_the_section_of_spheres_in_plane_stress(tmp_path):
    session, item = _session(tmp_path, {"type": "boolean_spheres", "radius": 0.2,
                                        "volume_fraction": 0.2})  # fmt: skip
    res = _run(session, {"source": item, "space": "stress", "cell": "box",
                         "element_size": 0.1, "expansions": [1e-5, 3e-5],
                         "loading": "E11=0.001 dT=10"})  # fmt: skip
    values = res["values"]
    assert values["E11"] == 0.001 and abs(values["S22"]) < 1e-9
    assert any("thermal expansion" in t["title"] for t in res["tables"])
