"""The verification of the analysis of parts (morphogen.structures.verification): the NAFEMS
benchmarks LE1 (elliptic membrane, σyy at D 92.7 MPa) and LE10 (thick plate under
pressure, σyy at D -5.38 MPa), Cook's membrane (23.96), the NAFEMS benchmarks of
thermal stresses LE11 (a solid of revolution under a temperature, σzz at A -105 MPa) and
T1 (a membrane with a hot spot, σyy at D 50 MPa), the NAFEMS benchmarks of conduction T3
(a bar heated at one end, 36.60 °C at C after 32 s) and T4 (a plate held and cooled,
18.25 °C at E) and the thermal stresses of a thick hollow sphere (the hoop stress of its
hot face, -204.08 MPa) within their tolerances, their convergence as the meshes are refined
(Richardson's extrapolation, the grid convergence index); the stresses at the nodes
averaged within solids; plane stress computed in plane strain (a block stretched and
heated, a disk with a hot spot); the lines of nodes of the selections (an edge of a part,
the middle line of LE10)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")

from morphogen import cli  # noqa: E402
from morphogen.io.cad import _session, mesh_cad, read_cad, shape_step  # noqa: E402
from morphogen.structures import (  # noqa: E402
    Condition,
    EffectiveMaterial,
    Selection,
    analyze,
    displacement,
    fixed,
)
from morphogen.structures.verification import (  # noqa: E402
    CASES,
    _vertical_edge,
    _write_step,
    convergence,
    format_table,
    grid_convergence,
    le11_step,
    plane_strain_constants,
    ring_step,
    t1_step,
    verify,
    verify_all,
)

#: The cases of the two tests of the default meshes: the mechanical ones, and those of the
#: heat and its stresses
MECHANICAL, THERMAL = ("le1", "le10", "cook", "fv32"), ("le11", "t1", "t3", "t4", "sphere")


def test_the_benchmarks_within_their_tolerances():
    assert sorted(MECHANICAL + THERMAL) == sorted(CASES)
    results = {r.case: r for r in verify_all(MECHANICAL)}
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
    table = format_table(results.values())
    assert "le10" in table and "yes" in table


def test_the_thermal_benchmarks_within_their_tolerances():
    results = {r.case: r for r in verify_all(THERMAL)}
    for r in results.values():
        assert r.passed, format_table([r])
        # the bar of T3 the smallest: 1 500 nodes with gmsh 4, 1 000 with gmsh 5, whose
        # meshes of the same sizes have fewer nodes
        assert r.mesh["order"] == 2 and r.mesh["nodes"] > 500
    t3, t4, sphere = results["t3"], results["t4"], results["sphere"]
    # the heat balances: what enters leaves or is stored, to the round-off
    assert t3.details["balance"] < 1e-9 and t4.details["balance"] < 1e-9
    # T3: C warms from rest, behind the heated end, and still warms at 32 s
    history = np.asarray(t3.details["temperature_at_C"])
    assert history[0] == 0.0 and np.all(np.diff(history[2:]) > 0.0)
    assert abs(t3.error) < 0.002
    # T4: the heat that the held edge gives leaves by the two cooled ones; the same
    # temperature across the slab at E, within 0.05 °C (0.01 °C on the meshes of gmsh 4,
    # 0.03 °C on those of gmsh 5, one element across the slab)
    flows = t4.details["flows"]
    assert flows["AB"] > 0.0 and flows["right"] < 0.0 and flows["top"] < 0.0
    assert np.ptp(t4.details["temperature_across_E"]) < 0.05
    assert abs(t4.error) < 0.001
    # the sphere: the heat that flows through it, and the hoop stress of its cold face
    flow, exact = sphere.details["heat_flow"], sphere.details["heat_flow_exact"]
    assert flow == pytest.approx(exact, rel=1e-4)
    hoop, exact = sphere.details["hoop_at_outer_face"], sphere.details["hoop_at_outer_face_exact"]
    assert hoop == pytest.approx(exact, rel=0.005)
    assert abs(sphere.error) < 0.002
    le11, t1 = results["le11"], results["t1"]
    # LE11: A lies on the free inner sphere, whose normal is radial there, and bears no
    # radial stress; σzz the same along the circle of A (the part is one of revolution);
    # the hottest point, I (r = 1, z = 1.79), at 2.79 °C. The stresses recovered at the
    # nodes: within 0.5 % and 3 % (0.01 % and 1.3 % on the meshes of gmsh 4, 0.2 % and
    # 1.9 % on those of gmsh 5)
    assert abs(le11.details["sigma_radial_at_A"]) < 0.005 * abs(le11.reference)
    low, high = le11.details["sigma_zz_along_the_circle_of_A"]
    assert high - low < 0.03 * abs(le11.reference)
    assert le11.details["temperature_max"] == pytest.approx(2.79, rel=1e-12)
    assert abs(le11.error) < 0.01
    # T1: across the edge of the hot spot the radial stress is continuous and the hoop
    # stress jumps by EαT = 100 MPa; inside, -EαT/2 = -50 MPa, less 1 % in a plate of
    # finite size; the mean over all the elements of D lies between the two sides
    inside = t1.details["sigma_yy_inside_D"]
    assert t1.value - inside == pytest.approx(100.0, rel=0.005)
    assert t1.details["sigma_xx_at_D"] == pytest.approx(t1.details["sigma_xx_inside_D"],
                                                         rel=0.005)  # fmt: skip
    assert inside == pytest.approx(-50.0, rel=0.015)
    assert inside < t1.details["sigma_yy_averaged_at_D"] < t1.value
    # the same σyy across the thickness (plane strain), and at D' (0, 1) by the symmetry
    # of the square; the finite plate above the infinite one, (EαT/2)(1 + a²/R²) in a disk:
    # its converged value 50.46 MPa (Richardson's extrapolation: 50.475 MPa on the meshes
    # of gmsh 4, from below, 50.449 MPa on those of gmsh 5, from above)
    assert np.ptp(t1.details["sigma_yy_through_thickness"]) < 0.02 * t1.reference
    assert t1.details["sigma_xx_at_D_prime"] == pytest.approx(t1.value, rel=0.005)
    assert t1.error > 0.0 and t1.value == pytest.approx(50.46, rel=0.005)
    table = format_table(results.values())
    assert "le11" in table and "t4" in table and "yes" in table


def test_the_parts_of_le11_and_t1(tmp_path):
    # the volume of revolution of the profile of LE11, (π/4) ∫ (r_out² - r_in²) dz: its
    # outer sphere, taper and cylinder, its inner sphere and cylinder
    s, r0 = math.sqrt(0.5), math.sqrt(1.47)
    outer = (1.96 * 0.7 - 0.7**3 / 3) + 0.69 * (r0**2 + r0 + 1.0) / 3 + 0.4
    inner = (s - s**3 / 3) + 0.5 * (1.79 - s)
    body = read_cad(le11_step(tmp_path / "le11.step"))
    assert body.volume == pytest.approx(0.25 * math.pi * (outer - inner), rel=1e-9)
    kinds = sorted(f.kind for f in body.faces.values())
    assert kinds == ["Cone", "Cylinder", "Cylinder", "Plane", "Plane", "Plane", "Plane",
                     "Sphere", "Sphere"]  # fmt: skip
    assert np.allclose(body.bounds, [[0.0, 0.0, 0.0], [1.4, 1.4, 1.79]], atol=1e-7)
    # T1: the quarter of the hot spot and the rest of the plate, sharing their face; a
    # product for each solid in the file, named after it (gmsh 5 would write the two as
    # one non-manifold product, their names lost)
    body = read_cad(t1_step(tmp_path / "t1.step"))
    volumes = sorted(solid.volume for solid in body.solids)
    assert volumes == pytest.approx([0.25 * math.pi, 100.0 - 0.25 * math.pi], rel=1e-9)
    assert len(set(body.solids[0].faces) & set(body.solids[1].faces)) == 1
    text = (tmp_path / "t1.step").read_text(encoding="latin-1")
    assert text.count("MANIFOLD_SOLID_BREP(") == 2 and "NON_MANIFOLD" not in text
    assert [solid.name for solid in body.solids] == ["t1", "t1"]
    with pytest.raises(ValueError, match="radius"):
        t1_step(tmp_path / "bad.step", width=2.0, radius=1.0)


def _step(path, build) -> Path:
    """The STEP file (millimetres) of the solids that ``build(occ)`` makes with gmsh's
    OpenCascade kernel, its products named after the file."""
    with _session("test_verification") as session:
        build(session.gmsh.model.occ)
        return _write_step(session, Path(path), "millimeter")


def test_the_stresses_at_the_nodes_averaged_within_solids(tmp_path):
    """Two blocks of different moduli and the same Poisson's ratio, sharing a face, pulled
    along it: each bears its own uniform stress, which jumps across the face. Averaged
    over the elements of one solid, the stresses at the nodes are its own to the
    round-off, NaN at the nodes of none of its elements; averaged over all the elements
    (the default), those of the shared face lie between the two."""
    step = _step(tmp_path / "two.step",
                 lambda occ: occ.fragment([(3, occ.addBox(0, 0, 0, 1, 1, 1))],
                                          [(3, occ.addBox(1, 0, 0, 2, 1, 1))]))  # fmt: skip
    cad = mesh_cad(step, size=0.4, order=2)
    small = int(np.argmin([solid.volume for solid in cad.body.solids]))
    stiff, soft, strain = 3000.0, 1000.0, 1e-3
    materials = [EffectiveMaterial.isotropic(stiff if k == small else soft, 0.3)
                 for k in range(2)]  # fmt: skip
    conditions = [fixed({"plane": {"x": 0.0}}, "x", name="x0"),
                  fixed({"plane": {"y": 0.0}}, "y", name="y0"),
                  fixed({"plane": {"z": 0.0}}, "z", name="z0"),
                  displacement({"plane": {"z": 1.0}}, {"z": strain}, name="pulled")]  # fmt: skip
    result = analyze(cad, materials, conditions, local=False, solver="direct")
    mesh = cad.mesh
    held = np.zeros((2, mesh.n_nodes), dtype=bool)
    for k in range(2):
        held[k, mesh.elements[mesh.phase == k].ravel()] = True
    for k in range(2):
        stress = result.nodal_stresses(solids=[k])
        modulus = stiff if k == small else soft
        np.testing.assert_allclose(stress[held[k], 2], modulus * strain, rtol=1e-9)
        others = stress[held[k]][:, [0, 1, 3, 4, 5]]
        np.testing.assert_allclose(others, 0.0, atol=1e-9 * stiff * strain)
        assert np.isnan(stress[~held[k]]).all()
    shared = held.all(axis=0)
    mixed = result.nodal_stresses()
    assert shared.any() and np.allclose(mesh.nodes[shared, 0], 1.0)
    assert np.all((mixed[shared, 2] > soft * strain) & (mixed[shared, 2] < stiff * strain))
    alone = held[small] & ~shared
    np.testing.assert_allclose(mixed[alone, 2], stiff * strain, rtol=1e-9)
    # by name (the solids of a STEP file of the verification bear its name, both here),
    # the default kept, each choice computed once
    assert [solid.name for solid in cad.body.solids] == ["two", "two"]
    np.testing.assert_array_equal(result.nodal_stresses(solids="two"), mixed)
    assert result.nodal_stresses() is mixed
    assert result.nodal_stresses(solids=(small,)) is result.nodal_stresses(solids=[small])
    for bad in (2, -1, "three", []):
        with pytest.raises(ValueError, match="solids"):
            result.nodal_stresses(solids=bad)


def test_plane_stress_computed_in_plane_strain(tmp_path):
    """A block held along z on both faces (plane strain) with the constants of
    plane_strain_constants, stretched along x and heated, free along y: the displacements
    and the stresses in its plane of the plane stress of (E, ν, α), σxx = E (ε - αΔT),
    σyy = 0 and εyy = -ν (ε - αΔT) + αΔT, and across it σzz = ν* σxx - E* α* ΔT, to the
    round-off."""
    young, poisson, alpha, strain, change = 100e3, 0.3, 1e-5, 1e-3, 40.0
    e, nu, a = plane_strain_constants(young, poisson, alpha)
    # plane strain is plane stress with E/(1 - ν²), ν/(1 - ν) and (1 + ν) α
    assert (e / (1 - nu**2), nu / (1 - nu), (1 + nu) * a) == pytest.approx(
        (young, poisson, alpha), rel=1e-14
    )
    cad = mesh_cad(shape_step(tmp_path / "block.step", {"box": {"size": [2.0, 1.0, 0.5]}}),
                   size=0.4, order=2)  # fmt: skip
    conditions = [fixed({"plane": {"x": "min"}}, "x"),
                  displacement({"plane": {"x": "max"}}, {"x": 2.0 * strain}, name="pulled"),
                  fixed({"plane": {"y": "min"}}, "y"), fixed({"plane": {"z": "min"}}, "z"),
                  fixed({"plane": {"z": "max"}}, "z")]  # fmt: skip
    result = analyze(cad, EffectiveMaterial.isotropic(e, nu, expansion=a), conditions,
                     temperature=change, local=False, solver="direct")  # fmt: skip
    mechanical = strain - alpha * change
    stress = result.nodal_stresses()
    np.testing.assert_allclose(stress[:, 0], young * mechanical, rtol=1e-9)
    np.testing.assert_allclose(stress[:, [1, 3, 4, 5]], 0.0, atol=1e-9 * young * mechanical)
    np.testing.assert_allclose(stress[:, 2], nu * young * mechanical - e * a * change,
                               rtol=1e-9)  # fmt: skip
    y = cad.mesh.nodes[:, 1]
    np.testing.assert_allclose(result.displacement[:, 1],
                               (alpha * change - poisson * mechanical) * y,
                               atol=1e-12)  # fmt: skip
    np.testing.assert_allclose(result.displacement[:, 2], 0.0, atol=1e-15)


def _quarter_disk(occ, outer: float, inner: float, thickness: float) -> None:
    """The quarter (x, y >= 0) of a disk of radius ``outer``, ``thickness`` thick, and its
    hot spot, the disk of radius ``inner`` at its centre: two solids sharing their face."""
    quarter, _ = occ.intersect([(3, occ.addCylinder(0, 0, 0, 0, 0, thickness, outer))],
                               [(3, occ.addBox(0, 0, 0, outer, outer, thickness))])  # fmt: skip
    spot, _ = occ.intersect([(3, occ.addCylinder(0, 0, 0, 0, 0, thickness, inner))], quarter,
                            removeTool=False)  # fmt: skip
    occ.fragment(quarter, spot)


def test_a_disk_with_a_hot_spot_in_plane_stress(tmp_path):
    """The closed form of a disk of radius R in plane stress whose hot spot, the disk of
    radius a at its centre, has the free thermal strain αT: inside, σrr = σθθ =
    -(EαT/2)(1 - a²/R²); outside, σθθ(a) = (EαT/2)(1 + a²/R²) (T1's 50 MPa as R grows),
    and at the rim σθθ(R) = EαT a²/R² and u_r(R) = αT a²/R. Computed as T1 is, in plane
    strain with the constants of plane_strain_constants (with E, ν and α themselves, its
    stresses would be 1/(1 - ν) = 1.43 times as large), its stresses averaged within each
    solid."""
    young, poisson, free, a, r = 100e3, 0.3, 1e-3, 1.0, 2.0
    step = _step(tmp_path / "disk.step", lambda occ: _quarter_disk(occ, r, a, 0.5))
    cad = mesh_cad(step, size=0.25, order=2, curvature=48)
    spot = int(np.argmin([solid.volume for solid in cad.body.solids]))
    e, nu, alpha = plane_strain_constants(young, poisson, free)
    materials = [EffectiveMaterial.isotropic(e, nu, expansion=alpha if k == spot else None)
                 for k in range(2)]  # fmt: skip
    conditions = [
        fixed({"plane": {"x": 0.0}}, "x"),
        fixed({"plane": {"y": 0.0}}, "y"),
        fixed({"plane": {"z": "min"}}, "z"),
        fixed({"plane": {"z": "max"}}, "z"),
    ]
    result = analyze(cad, materials, conditions, temperature=1.0, local=False)
    half, ratio = 0.5 * young * free, (a / r) ** 2
    edge = _vertical_edge(cad.mesh.nodes, a, 0.0)
    outside = result.nodal_stresses(solids=[1 - spot])[edge].mean(axis=0)
    inside = result.nodal_stresses(solids=[spot])[edge].mean(axis=0)
    assert outside[1] == pytest.approx(half * (1 + ratio), rel=0.005)
    assert outside[0] == pytest.approx(-half * (1 - ratio), rel=0.005)
    assert inside[:2] == pytest.approx([-half * (1 - ratio)] * 2, rel=0.005)
    rim = _vertical_edge(cad.mesh.nodes, r, 0.0)
    assert result.displacement[rim, 0].mean() == pytest.approx(free * a**2 / r, rel=1e-3)
    hoop = result.nodal_stresses(solids=[1 - spot])[rim, 1].mean()
    assert hoop == pytest.approx(young * free * ratio, rel=0.005)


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
