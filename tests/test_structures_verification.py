"""The verification of the analysis of parts (morphogen.structures.verification): the NAFEMS
benchmarks LE1 (elliptic membrane, σyy at D 92.7 MPa) and LE10 (thick plate under
pressure, σyy at D -5.38 MPa), Cook's membrane (23.96), the NAFEMS benchmarks of
conduction T3 (a bar heated at one end, 36.60 °C at C after 32 s) and T4 (a plate held and
cooled, 18.25 °C at E) and the thermal stresses of a thick hollow sphere (the hoop stress
of its hot face, -204.08 MPa) within their tolerances, their convergence as the meshes are
refined (Richardson's extrapolation, the grid convergence index); the lines of nodes of the
selections (an edge of a part, the middle line of LE10)."""

import json
import math

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")

from morphogen import cli  # noqa: E402
from morphogen.io.cad import mesh_cad, shape_step  # noqa: E402
from morphogen.structures import Condition, Selection, fixed  # noqa: E402
from morphogen.structures.verification import (  # noqa: E402
    CASES,
    convergence,
    format_table,
    grid_convergence,
    ring_step,
    verify,
    verify_all,
)


def test_the_benchmarks_within_their_tolerances():
    results = {r.case: r for r in verify_all()}
    assert set(results) == set(CASES)
    for r in results.values():
        assert r.passed, format_table([r])
        assert r.mesh["order"] == 2 and r.mesh["nodes"] > 1000
    le1, le10, cook = results["le1"], results["le10"], results["cook"]
    # LE1 in plane strain: the stress the same across the thickness, the free edge at D
    # (its normal along x) bearing no σxx
    through = np.asarray(le1.details["sigma_yy_through_thickness"])
    assert np.ptp(through) < 0.005 * le1.reference
    assert abs(le1.details["sigma_xx_at_D"]) < 0.002 * le1.reference
    assert abs(le1.error) < 0.003
    assert abs(le10.error) < 0.01
    # the loaded edge of Cook's membrane turns: its upper corner rises more than its middle
    assert 25.0 < cook.details["uy_at_48_60"] < 25.3
    assert abs(cook.error) < 0.001
    t3, t4, sphere = results["t3"], results["t4"], results["sphere"]
    # the heat balances: what enters leaves or is stored, to the round-off
    assert t3.details["balance"] < 1e-9 and t4.details["balance"] < 1e-9
    # T3: C warms from rest, behind the heated end, and still warms at 32 s
    history = np.asarray(t3.details["temperature_at_C"])
    assert history[0] == 0.0 and np.all(np.diff(history[2:]) > 0.0)
    assert abs(t3.error) < 0.002
    # T4: the heat that the held edge gives leaves by the two cooled ones; the same
    # temperature across the slab at E
    flows = t4.details["flows"]
    assert flows["AB"] > 0.0 and flows["right"] < 0.0 and flows["top"] < 0.0
    assert np.ptp(t4.details["temperature_across_E"]) < 0.02
    assert abs(t4.error) < 0.001
    # the sphere: the heat that flows through it, and the hoop stress of its cold face
    flow, exact = sphere.details["heat_flow"], sphere.details["heat_flow_exact"]
    assert flow == pytest.approx(exact, rel=1e-4)
    hoop, exact = sphere.details["hoop_at_outer_face"], sphere.details["hoop_at_outer_face_exact"]
    assert hoop == pytest.approx(exact, rel=0.005)
    assert abs(sphere.error) < 0.002
    table = format_table(results.values())
    assert "le10" in table and "t4" in table and "yes" in table


def test_the_lines_of_nodes_of_a_selection(tmp_path):
    cad = mesh_cad(shape_step(tmp_path / "bar.step", {"box": {"size": [10.0, 2.0, 1.0]}}),
                   size=0.5, order=2)  # fmt: skip
    x = cad.mesh.nodes
    edge = Selection.from_config({"plane": {"y": 0.0}, "line": {"plane": {"z": "min"}}})
    nodes = edge.nodes(cad)
    assert edge.selects_nodes and len(nodes) >= 2 * 20 + 1
    assert np.allclose(x[nodes, 1], 0.0) and np.allclose(x[nodes, 2], 0.0)
    # the same edge as a knife edge: the nodes of the boundary in a box flat in y and z
    knife = Selection.from_config({"line": {"box": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]}})
    assert np.array_equal(np.sort(knife.nodes(cad)), np.sort(nodes))
    with pytest.raises(ValueError, match="selects nodes"):
        edge.triangles(cad)
    with pytest.raises(ValueError, match="no node"):  # no node of the part at z = 2
        Selection.from_config({"plane": {"y": 0.0}, "line": {"plane": {"z": 2.0}}}).nodes(cad)
    # the mappings of the configuration files, and what a line refuses
    spec = {"type": "fixed", "components": ["z"], "faces": [3], "line": {"plane": {"z": 0}}}
    condition = Condition.from_config(spec)
    assert condition.to_dict()["where"] == {"faces": [3], "line": {"plane": {"z": 0.0}}}
    assert Selection.from_config(condition.to_dict()["where"]) == condition.where
    for bad in ({"line": {}}, {"line": {"sphere": {"center": [0, 0, 0], "radius": 1}}},
                {"line": {"plane": {"z": 0}}, "point": [0, 0, 0]}):  # fmt: skip
        with pytest.raises(ValueError, match=r"line|point"):
            Selection.from_config(bad)
    for kind in ("pressure", "traction", "force"):
        value = 1.0 if kind == "pressure" else [0.0, 0.0, 1.0]
        with pytest.raises(ValueError, match="not on a line"):
            Condition.from_config({"type": kind, "value": value, "line": {"plane": {"z": 0}}})


def test_the_middle_line_of_le10(tmp_path):
    cad = mesh_cad(ring_step(tmp_path / "le10.step", (-0.3, 0.0, 0.3)), size=0.25, order=2)
    assert len(cad.body.solids) == 2
    outer = [k for k, f in cad.body.faces.items()
             if not f.planar and (f.centroid[0] / 2) ** 2 + f.centroid[1] ** 2 > 1.5]  # fmt: skip
    assert len(outer) == 2  # the outer face of each half
    line = fixed({"faces": outer, "line": {"plane": {"z": 0.0}}}, "z").where.nodes(cad)
    x = cad.mesh.nodes[line]
    assert np.allclose(x[:, 2], 0.0)
    # the middle nodes too lie on the ellipse of the CAD geometry
    assert np.allclose((x[:, 0] / 3.25) ** 2 + (x[:, 1] / 2.75) ** 2, 1.0, atol=1e-9)
    assert x[:, 0].min() < 1e-9 and x[:, 1].min() < 1e-9  # from one axis to the other


def test_grid_convergence_recovers_richardson():
    exact, c, p = 2.0, 0.5, 2.0
    sizes = (0.1, 0.13, 0.2)  # ratios of refinement 1.3 and 1.54
    out = grid_convergence(sizes, [exact + c * h**p for h in sizes])
    assert out["order"] == pytest.approx(p, rel=1e-9)
    assert out["extrapolated"] == pytest.approx(exact, rel=1e-12)
    phi1, phi2 = exact + c * 0.1**p, exact + c * 0.13**p
    gci = 1.25 * abs(phi2 - phi1) / phi1 / ((0.13 / 0.1) ** p - 1)
    assert out["gci"] == pytest.approx(gci, rel=1e-9)
    assert not out["oscillating"]
    # in any order, and an exact value below: converging from below
    flipped = grid_convergence(sizes[::-1], [exact - c * h**3 for h in sizes[::-1]])
    assert flipped["order"] == pytest.approx(3.0, rel=1e-9)
    assert flipped["extrapolated"] == pytest.approx(exact, rel=1e-12)
    wobble = grid_convergence(sizes, [1.0, 1.1, 0.95])
    assert wobble["oscillating"] and math.isfinite(wobble["order"])
    flat = grid_convergence(sizes, [1.0, 1.0, 1.2])
    assert math.isnan(flat["order"]) and flat["extrapolated"] == 1.0
    for bad in (((0.1, 0.2), (1.0, 2.0)), ((0.1, 0.1, 0.2), (1.0, 2.0, 3.0))):
        with pytest.raises(ValueError, match="three"):
            grid_convergence(*bad)


def test_verify_from_the_command_line(capsys, tmp_path):
    assert cli.main(["verify", "cook", "--json", "-o", str(tmp_path)]) == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["case"] == "cook" and row["passed"] and (tmp_path / "cook.step").is_file()
    assert row["source"].startswith("R. D. Cook")
    # 4-node tetrahedra lock in bending: outside the tolerance, the exit status 1
    assert cli.main(["verify", "cook", "--order", "1"]) == 1
    assert "NO" in capsys.readouterr().out
    assert cli.main(["verify", "t4", "--json"]) == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["unit"] == "°C" and row["passed"] and row["source"].endswith("test T4")
    assert cli.main(["verify", "le7"]) == 2
    with pytest.raises(ValueError, match="case"):
        verify("le7")


@pytest.mark.slow
@pytest.mark.parametrize("case", ["le1", "cook"])
def test_convergence_and_richardson_extrapolation(case):
    study = convergence(case)
    values = [r.value for r in study["runs"]]
    reference = CASES[case]["reference"]
    # the values converge to the reference from below, monotonically
    assert values[0] < values[1] < values[2] < reference * 1.001
    r = study["richardson"]
    # the corners of the clamped edge of Cook's membrane, singular, slow its convergence
    assert not r["oscillating"] and r["order"] > (1.0 if case == "cook" else 2.0)
    assert abs(r["error"]) < 0.001 and r["gci"] < 0.002
    assert all(run.passed for run in study["runs"])


@pytest.mark.slow
def test_le10_on_finer_meshes():
    # σyy at D, a corner of the part where the pressure meets a free face, recovered at a
    # node shared by few elements, moves by tenths of a percent from one mesh to the next
    runs = [verify("le10", refine=f) for f in (1.25, 1.5)]
    assert all(r.passed for r in runs)
    assert abs(runs[0].value - runs[1].value) < 0.005 * 5.38
