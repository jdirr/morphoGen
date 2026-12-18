"""The analyses of structures through CalculiX (morphogen.structures.exports): the
stresses at the nodes as CalculiX gives them (exact for a pure bending of 10-node
tetrahedra), the input deck (its numbers in the 20 characters that CalculiX reads, the
isotropic materials, the sums of the reactions), the stress concentration of a plate with
a hole against Howland's, and, where ccx is found, CalculiX against morphoGen on the same
mesh, from a script and from a configuration file."""

import dataclasses

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")

from morphogen.config import ConfigError  # noqa: E402
from morphogen.io import calculix  # noqa: E402
from morphogen.io.cad import mesh_cad, shape_step  # noqa: E402
from morphogen.io.calculix import ccx_executable  # noqa: E402
from morphogen.structures import (  # noqa: E402
    EffectiveMaterial,
    analyze,
    fixed,
    force,
    solve_with_calculix,
    traction,
)
from morphogen.structures.exports import write_calculix, write_fields  # noqa: E402

E, NU = 210000.0, 0.3
STEEL = EffectiveMaterial.isotropic(E, NU, name="steel")
needs_ccx = pytest.mark.skipif(ccx_executable() is None, reason="CalculiX (ccx) is not found")


@pytest.fixture(scope="module")
def beam(tmp_path_factory):
    """A cantilever 10 x 1 x 1 of 10-node tetrahedra, loaded by 1 at its free end."""
    folder = tmp_path_factory.mktemp("beam")
    mesh = mesh_cad(shape_step(folder / "beam.step", {"box": {"size": [10.0, 1.0, 1.0]}}),
                    size=0.5, order=2)  # fmt: skip
    return analyze(mesh, STEEL, [fixed({"plane": {"x": "min"}}, name="clamp"),
                                 force({"plane": {"x": "max"}}, [0.0, 0.0, -1.0],
                                       name="load")], local=False)  # fmt: skip


def test_nodal_stresses_of_a_pure_bending(beam):
    """The displacements of a pure bending (quadratic) given to 10-node tetrahedra: the
    stresses at the nodes, extrapolated from the integration points and averaged, are the
    linear stress of the beam to the round-off; a uniform strain gives 4-node tetrahedra
    their uniform stress."""
    x, y, z = (beam.problem.mesh.nodes - [0.0, 0.5, 0.5]).T
    kappa = 1e-4
    u = np.column_stack([-kappa * x * z, NU * kappa * y * z,
                         0.5 * kappa * (x**2 + NU * (z**2 - y**2))])  # fmt: skip
    bent = dataclasses.replace(beam, displacement=u)
    stress = bent.nodal_stresses()
    np.testing.assert_allclose(stress[:, 0], -E * kappa * z, atol=1e-9 * E * kappa)
    np.testing.assert_allclose(stress[:, 1:], 0.0, atol=1e-9 * E * kappa)
    np.testing.assert_allclose(bent.nodal_von_mises(), E * kappa * np.abs(z),
                               atol=1e-9 * E * kappa)  # fmt: skip
    assert bent.nodal_stresses() is stress  # computed once
    linear = mesh_cad(beam.problem.cad.body, size=0.5, order=1)
    strained = analyze(linear, STEEL, [fixed({"plane": {"x": "min"}}, name="clamp")],
                       local=False)  # fmt: skip
    nodes = linear.mesh.nodes
    uniform = dataclasses.replace(strained, displacement=np.column_stack(
        [1e-3 * nodes[:, 0], -NU * 1e-3 * nodes[:, 1], -NU * 1e-3 * nodes[:, 2]]))  # fmt: skip
    np.testing.assert_allclose(uniform.nodal_stresses()[:, 0], E * 1e-3, rtol=1e-10)
    np.testing.assert_allclose(uniform.nodal_stresses()[:, 1:], 0.0, atol=1e-10 * E * 1e-3)


def test_nodal_stresses_in_the_fields(beam, tmp_path):
    from morphogen.io.vtk import read_vtu

    data = read_vtu(write_fields(tmp_path / "beam.vtu", beam))["point_data"]
    np.testing.assert_allclose(data["nodal_stress"], beam.nodal_stresses())
    np.testing.assert_allclose(data["nodal_von_mises"], beam.nodal_von_mises())
    write_fields(tmp_path / "beam.xdmf", beam)
    assert (tmp_path / "beam_nodal_stress_11.raw").exists()
    summary = beam.summary()
    assert summary["max_nodal_von_mises"] == pytest.approx(beam.nodal_von_mises().max())


def test_the_deck_of_calculix(beam, tmp_path):
    """Every number of the deck in the 20 characters that CalculiX reads (13 digits), the
    round-off zeros of the loads left out, an isotropic material as E and nu, an anisotropic
    one as its 21 constants, the reactions of each held set summed in the .dat file."""
    text = write_calculix(tmp_path / "beam.inp", beam).read_text()
    lines = text.splitlines()
    data = [line for k, line in enumerate(lines)  # the data lines (the heading is text)
            if line and not line.startswith("*") and lines[k - 1] != "*HEADING"]  # fmt: skip
    longest = max(len(word.strip()) for line in data for word in line.split(","))
    assert longest <= 20
    assert "*ELASTIC\n210000, 0.3\n" in text and "ANISOTROPIC" not in text
    for c in "XYZ":
        assert f"*NODE PRINT, NSET=CLAMP_{c}, TOTALS=ONLY\nRF\n" in text
    loads = text.split("*CLOAD\n")[1].split("*")[0].strip().splitlines()
    values = np.array([float(line.split(",")[2]) for line in loads])
    assert np.all(np.abs(values) > 1e-13 * np.abs(values).max())
    assert values.sum() == pytest.approx(-1.0, rel=1e-12)
    stiffness = STEEL.part_stiffness.copy()
    stiffness[0, 0] *= 1.5
    other = analyze(beam.problem.cad, EffectiveMaterial(stiffness), beam.problem.conditions,
                    local=False)  # fmt: skip
    assert "*ELASTIC, TYPE=ANISOTROPIC" in write_calculix(tmp_path / "b.inp", other).read_text()


def _plate(folder, length, width, hole, size):
    """A plate 1 thick with a central hole, pulled by 10 at both ends, held by three points;
    its result and the nodes of the edge of its hole."""
    step = shape_step(folder / f"plate_{length:g}.step", {
        "box": {"size": [length, width, 1.0]},
        "holes": [{"center": [length / 2, width / 2], "radius": hole / 2}],
    })  # fmt: skip
    mesh = mesh_cad(step, size=size, order=2, curvature=64)
    result = analyze(mesh, STEEL, [
        traction({"plane": {"x": "min"}}, [-10.0, 0.0, 0.0], name="left"),
        traction({"plane": {"x": "max"}}, [10.0, 0.0, 0.0], name="right"),
        fixed({"point": [0.0, 0.0, 0.0]}, name="a"),
        fixed({"point": [length, 0.0, 0.0]}, components="yz", name="b"),
        fixed({"point": [0.0, width, 0.0]}, components="z", name="c"),
    ], local=False)  # fmt: skip
    nodes = mesh.mesh.nodes
    rim = np.abs(np.hypot(nodes[:, 0] - length / 2, nodes[:, 1] - width / 2) - hole / 2) < 1e-6
    return result, rim


def test_the_stress_concentration_of_a_hole(tmp_path):
    """A square plate 100 wide with a hole of 10 pulled by 10: Kt = 3.09 (converged: 3.095;
    its ends near the hole raise it above Howland's 3.03 of a long strip); where ccx is
    found, CalculiX gives the same, and the three supports no reaction. The largest stress
    at the nodes of the rim moves by half a percent from one mesh to another: 3.0925 with
    gmsh 4, 3.0988 with gmsh 5 on Linux, 3.1059 with gmsh 5 on macOS."""
    result, rim = _plate(tmp_path, 100.0, 100.0, 10.0, 5.0)
    kt = result.nodal_stresses()[rim, 0].max() / 10.0
    assert kt == pytest.approx(3.095, abs=0.02)
    for name in ("a", "b", "c"):
        assert np.abs(result.reactions[name]).max() < 1e-6
    if ccx_executable() is not None:
        check = solve_with_calculix(result, tmp_path / "ccx", name="plate", paraview=False)
        assert check.stress[rim, 0].max() / 10.0 == pytest.approx(kt, rel=1e-4)
        assert check.displacement_difference < 1e-4 and check.stress_difference < 1e-4
        assert "paraview" not in check.files


@needs_ccx
def test_a_cantilever_by_calculix_and_morphogen(beam, tmp_path):
    """The same mesh solved by both: the displacements to the six digits of the results
    file, the stresses at the nodes as close, the reactions of the clamp the load; the
    files of ParaView with the script that draws the beam from its side."""
    check = solve_with_calculix(beam, tmp_path, name="beam", paraview={"view": "+y"})
    assert check.displacement_difference < 1e-4 and check.stress_difference < 1e-4
    np.testing.assert_allclose(check.reactions["clamp"], [0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(check.reactions["clamp"], check.morphogen_reactions["clamp"],
                               atol=1e-6)  # fmt: skip
    assert check.max_displacement == pytest.approx(beam.max_displacement, rel=1e-4)
    inertia = 1.0 / 12.0
    assert check.max_displacement == pytest.approx(1000.0 / (3 * E * inertia), rel=0.02)
    assert {"inp", "frd", "dat", "vtu", "pvd", "paraview"} <= set(check.files)
    assert "ResetActiveCameraToPositiveY" in check.files["paraview"].read_text()
    summary = check.summary()
    assert summary["program"].startswith("CalculiX") and summary["reactions"]["clamp"]


def test_a_configuration_that_runs_calculix(tmp_path, monkeypatch):
    """``outputs.run: [calculix]``: the analysis of a bar solved by CalculiX too, its
    results beside those of morphoGen; refused without ccx, before anything is done."""
    from morphogen.structures.run import load_structure_config, run_structure

    data = {
        "structure": {
            "part": {"box": {"size": [10.0, 2.0, 2.0]}},
            "mesh": {"size": 1.0, "order": 2},
            "material": {"young": 70000.0, "poisson": 0.33},
            "conditions": [
                {"type": "fixed", "plane": {"x": "min"}, "name": "clamp"},
                {"type": "force", "plane": {"x": "max"}, "value": [100.0, 0, 0], "name": "pull"},
            ],
        },
        "outputs": {"directory": str(tmp_path / "out"), "fields": [], "run": ["calculix"]},
    }
    cfg = load_structure_config(data)
    assert cfg.run == ["calculix"]
    bad = {**data, "outputs": {**data["outputs"], "run": ["abaqus"]}}
    with pytest.raises(ConfigError, match=r"outputs\.run"):
        load_structure_config(bad)
    if ccx_executable() is not None:
        summary, outdir = run_structure(cfg)
        ours, theirs = summary["results"]["reactions"]["clamp"], summary["calculix"]
        np.testing.assert_allclose(theirs["reactions"]["clamp"], ours, atol=1e-6)
        assert theirs["displacement_difference"] < 1e-4
        assert (outdir / "calculix" / "structure.pvd").exists()
    monkeypatch.setattr(calculix, "ccx_executable", lambda: None)
    with pytest.raises(RuntimeError, match="CalculiX not found"):
        run_structure(cfg)
