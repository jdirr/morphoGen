"""The inelastic cross-check of morphoGen against Code_Aster and MFront on a notched round
bar (morphogen.validation.notched_bar): the profile and the exact volume of the bar, its
structured mesh, the laws and the loadings, morphoGen's histories (elastic steps against
linear elasticity, the plasticity and the porosity of the notch), the study of
Code_Aster written and its results read back from a stand-in; with Code_Aster (and the
MFront and C++ compiler that its job compiles the laws with), the two codes on the same
discrete problems, their differences over the whole histories bounded by the tolerances
of their Newton iterations."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import scipy.integrate
import scipy.sparse.linalg as spla

from morphogen.homogenization import CrystalPlasticity, Material
from morphogen.homogenization.porous import PorousPlasticity
from morphogen.io.code_aster import aster_executable, read_aster_mesh
from morphogen.io.mfront import mfront_brick, mfront_source
from morphogen.mesh.tetra import TET_FACES
from morphogen.validation.notched_bar import (
    GEOMETRY,
    bar_radius,
    behaviour_name,
    cases,
    compare_histories,
    cross_check,
    exact_volume,
    notched_bar_mesh,
    read_aster_study,
    run_morphogen,
    write_aster_study,
)

LENGTH = GEOMETRY["length"]


@pytest.fixture(scope="module")
def coarse():
    return notched_bar_mesh(2, 8)


def test_the_profile_and_the_exact_volume():
    """r = 5 away from the groove, 3 at its root, continuous at its edges (|x - L/2| =
    sqrt(12)); the closed form of the volume against a quadrature of π r²."""
    half = np.sqrt(12.0)
    r = bar_radius([0.0, LENGTH / 2, LENGTH / 2 - half, LENGTH / 2 + half - 1e-12, LENGTH])
    np.testing.assert_allclose(r, [5.0, 3.0, 5.0, 5.0, 5.0], atol=1e-5)
    assert np.all(np.diff(bar_radius(np.linspace(LENGTH / 2 - half, LENGTH / 2, 50))) < 0)
    edges = [LENGTH / 2 - half, LENGTH / 2 + half]
    volume, _ = scipy.integrate.quad(lambda x: np.pi * bar_radius(x) ** 2, 0.0, LENGTH,
                                     points=edges, epsabs=1e-12, epsrel=1e-13)  # fmt: skip
    assert exact_volume() == pytest.approx(volume, rel=1e-11)
    assert exact_volume() < np.pi * 25 * LENGTH
    other = {**GEOMETRY, "notch_radius": 2.0, "root_diameter": 8.0}
    volume, _ = scipy.integrate.quad(lambda x: np.pi * bar_radius(x, other) ** 2, 0.0, LENGTH,
                                     points=[14, 16], epsabs=1e-12, epsrel=1e-13)  # fmt: skip
    assert exact_volume(other) == pytest.approx(volume, rel=1e-11)
    for bad in ({**GEOMETRY, "root_diameter": 12.0}, {"diameter": 10.0},
                {**GEOMETRY, "length": 6.0}):  # fmt: skip
        with pytest.raises(ValueError, match="geometry"):
            exact_volume(bad)


def test_the_structured_mesh(coarse):
    """A conforming mesh of positive tetrahedra, the volume of its polygonal body to
    round-off and that of the bar to second order; the nodes of the surface on it, the
    groups of the ends and of the notch; deterministic."""
    errors = []
    for rings, layers in ((2, 8), (4, 16), (8, 32)):
        bar = notched_bar_mesh(rings, layers)
        mesh = bar.mesh
        assert mesh.n_elements == 3 * 6 * rings**2 * layers
        faces = np.sort(mesh.elements[:, np.asarray(TET_FACES)].reshape(-1, 3), axis=1)
        _, counts = np.unique(faces, axis=0, return_counts=True)
        assert counts.max() == 2  # conforming: a face in two elements at most
        assert np.sum(counts == 1) == 2 * 6 * rings**2 + 2 * 6 * rings * layers
        x = mesh.nodes[mesh.elements]
        signed = np.einsum("ij,ij->i", x[:, 1] - x[:, 0],
                           np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]))  # fmt: skip
        assert signed.min() > 0
        assert bar.volume == pytest.approx(bar.polygonal_volume(), rel=1e-12)
        errors.append(abs(bar.volume / exact_volume() - 1))
    # 6.2, 0.94 and 0.27 %: the polygons inside the circles, the chords of the groove outside
    assert errors[0] < 0.07 and errors[1] < 0.01 and errors[2] < 0.003
    bar = coarse
    nodes = bar.mesh.nodes
    np.testing.assert_array_equal(np.flatnonzero(nodes[:, 0] == 0.0), bar.fixed)
    np.testing.assert_array_equal(np.flatnonzero(nodes[:, 0] == LENGTH), bar.moving)
    assert len(bar.fixed) == len(bar.moving) == 1 + 3 * 2 * 3
    radial = np.hypot(nodes[:, 1], nodes[:, 2])
    surface = np.isclose(radial, bar_radius(nodes[:, 0]), rtol=1e-12)
    assert surface.sum() == 9 * 12  # the 12 nodes of the outer ring of the 9 stations
    centroids = nodes[bar.mesh.elements].mean(axis=1)
    stations = np.asarray(bar.mesh.metadata["stations"])
    inside = (centroids[:, 0] > stations[3]) & (centroids[:, 0] < stations[5])
    np.testing.assert_array_equal(np.flatnonzero(inside), bar.notch)
    again = notched_bar_mesh(2, 8)
    np.testing.assert_array_equal(again.mesh.elements, bar.mesh.elements)
    np.testing.assert_array_equal(again.mesh.nodes, bar.mesh.nodes)
    uniform = notched_bar_mesh(2, 8, grading=0.0)
    np.testing.assert_allclose(np.diff(uniform.mesh.metadata["stations"]), LENGTH / 8)
    for kwargs in ({"layers": 7}, {"rings": 0}, {"grading": -1.0}):
        with pytest.raises(ValueError):
            notched_bar_mesh(**{"rings": 2, "layers": 8, **kwargs})


def test_the_laws_and_the_loadings():
    """The two cases: von Mises elasto-viscoplasticity under cyclic tension, porous
    plasticity under tension and torsion a quarter of a cycle out of phase; laws of MFront's
    brick, written with their elastic constants as material properties for Code_Aster."""
    known = cases()
    cyclic, mixed = known["cyclic"], known["tension_torsion"]
    assert cyclic.material.plasticity.viscous and not cyclic.porous
    d, theta = cyclic.loading([0.0, 1 / 8, 1 / 4, 3 / 8, 1.0])
    np.testing.assert_allclose(d, [0.0, 0.06, 0.0, -0.06, 0.0], atol=1e-15)
    assert not np.any(theta)
    np.testing.assert_allclose(cyclic.times(), np.arange(81.0))
    pp = mixed.material.porous_plasticity
    assert mixed.porous and pp.criterion == "gurson" and pp.viscosity is None
    d, theta = mixed.loading([0.0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(d, [0.0, 0.05, 0.1, 0.05, 0.0], atol=1e-15)
    np.testing.assert_allclose(theta, [0.0, 0.03, 0.0, -0.03, 0.0], atol=1e-15)
    for case in known.values():
        assert mfront_brick(case.material)
        source = mfront_source(case.material, behaviour_name(case), elastic_properties=True)
        assert 'stress_potential : "Hooke",' in source and "young_modulus" not in source
        assert "young_modulus : 200000.0" in mfront_source(case.material, "Constants")
    source = mfront_source(mixed.material, "Porous", elastic_properties=True)
    assert "GursonTvergaardNeedleman1982" in source and "f_c : 0.1" in source
    assert '"PowerLaw (strain)" {fn : 0.04' in source
    assert behaviour_name(mixed) == "NotchedBarTensionTorsion"
    rousselier = Material(young=200e3, poisson=0.3, porous_plasticity=PorousPlasticity(
        "rousselier", yield_stress=300.0, sigma1=450.0, D=2.0, porosity=0.01))  # fmt: skip
    crystal = dataclasses.replace(Material.cubic(168e3, 121e3, 75e3),
                                  crystal_plasticity=CrystalPlasticity.from_config(
                                      {"families": ["octahedral"], "tau0": 40, "K": 20,
                                       "n": 12}))  # fmt: skip
    for material in (rousselier, crystal):
        with pytest.raises(ValueError, match="elastic_properties"):
            mfront_source(material, "Refused", elastic_properties=True)
    for change, match in (({"name": "1bad"}, "name"), ({"path": "spiral"}, "path"),
                          ({"steps": 0}, "positive")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            dataclasses.replace(cyclic, **change)


def _linear_reactions(bar, case, times):
    """The force and the torque on the moving end of the linear elastic bar under the
    displacements of the case at the instants ``times``."""
    from morphogen.homogenization.fe import assemble
    from morphogen.homogenization.materials import material_table
    from morphogen.validation.notched_bar import _end_resultants

    mesh = bar.mesh
    table = material_table(mesh.phase, {0: case.material}, "elastic")
    k = assemble(mesh, 3, table.mat, table.matrices).tocsr()
    ends = np.concatenate([bar.fixed, bar.moving])
    dofs = (3 * ends[:, None] + np.arange(3)).ravel()
    free = np.setdiff1d(np.arange(3 * mesh.n_nodes), dofs)
    solve = spla.splu(k[free][:, free].tocsc()).solve
    y, z = mesh.nodes[bar.moving, 1], mesh.nodes[bar.moving, 2]
    out = []
    for d, theta in zip(*case.loading(np.asarray(times) / case.duration), strict=True):
        u = np.zeros(3 * mesh.n_nodes)
        u[3 * bar.moving], u[3 * bar.moving + 1], u[3 * bar.moving + 2] = d, -theta * z, theta * y
        u[free] = solve(-(k[free][:, dofs] @ u[dofs]))
        out.append(_end_resultants(bar, k @ u))
    return np.array(out)


def test_elastic_steps_against_linear_elasticity(coarse):
    """Below the yield stress the histories of morphoGen are those of linear elasticity on
    the same mesh, step by step (the force, the torque); no plastic strain, the porosity
    its initial value; without twist, no torque (the layers slant alternately)."""
    for case in cases().values():
        small = dataclasses.replace(case, axial=0.004, twist=0.001 if case.porous else 0.0,
                                    steps=6)  # fmt: skip
        history = run_morphogen(coarse, small)
        np.testing.assert_allclose(history.times, small.times(), rtol=1e-12, atol=1e-12)
        linear = _linear_reactions(coarse, small, history.times)
        scale = np.abs(linear[:, 0]).max()
        assert np.abs(history.force - linear[:, 0]).max() < 1e-9 * scale
        assert np.abs(history.torque - linear[:, 1]).max() < 1e-9 * max(
            np.abs(linear[:, 1]).max(), scale
        )
        assert not np.any(history.plastic_strain) and not np.any(history.notch_plastic_strain)
        if case.porous:
            np.testing.assert_allclose(history.porosity, 0.02)
            assert np.abs(history.torque).max() > 100.0
        else:
            assert np.abs(history.torque).max() < 1e-9 * scale * 5.0
        assert set(history.histories()) >= {"force", "notch_plastic_strain"}


def test_the_inelastic_histories_of_morphogen(coarse):
    """Beyond the yield stress: the steps of the case kept (Newton's method from the
    elastic predictor, no step divided), the cumulated plastic strain of the notch that
    grows, the porosity that changes from its initial value where the matrix flows only,
    the reactions that follow the loading."""
    known = cases()
    mixed = dataclasses.replace(known["tension_torsion"], steps=24)
    history = run_morphogen(coarse, mixed)
    np.testing.assert_allclose(history.times, mixed.times(), rtol=1e-12, atol=1e-12)
    assert np.all(np.diff(history.notch_plastic_strain) >= 0)
    assert history.notch_plastic_strain[-1] > 0.02
    # the voids grow where the mean stress pulls, shrink where it pushes
    assert 0.01 < history.porosity.min() < 0.02 < 0.025 < history.porosity.max()
    flowing = history.plastic_strain[-1] > 0
    assert np.all(history.porosity[-1][~flowing] == 0.02)
    assert history.force[6] > 0 and history.torque[6] > 0 and history.torque[18] < 0
    assert set(history.histories()) == {"force", "torque", "notch_plastic_strain",
                                        "plastic_strain", "porosity"}  # fmt: skip
    rows = history.rows()
    assert len(rows) == 25 and rows[-1]["time"] == pytest.approx(1.0)
    assert rows[12]["porosity_max"] == pytest.approx(history.porosity[12].max())
    cyclic = dataclasses.replace(known["cyclic"], cycles=1.0, duration=40.0, steps=20)
    history = run_morphogen(coarse, cyclic, fields=False)
    assert history.plastic_strain is None and history.porosity is None
    assert history.force[5] > 0 > history.force[15]
    assert history.notch_plastic_strain[-1] > history.notch_plastic_strain[5] > 0
    assert "torque" not in history.histories()


def test_the_study_of_code_aster(tmp_path, coarse):
    """The files of the study: the mesh and its groups, the source of MFront's brick with
    its elastic constants as material properties, the command file (the instants, the
    histories of the displacements, the tolerance of Newton's method), the export file and
    the description of the study."""
    case = dataclasses.replace(cases()["tension_torsion"], steps=4)
    times = np.array([0.0, 0.1, 0.25, 0.5, 1.0])
    study = write_aster_study(tmp_path, coarse, case, times=times, name="bar", tol=1e-9)
    names = ["bar.mail", "NotchedBarTensionTorsion.mfront", "bar.comm", "bar.export",
             "bar_aster.json"]  # fmt: skip
    assert [f.name for f in study.files] == names
    mesh = read_aster_mesh(tmp_path / "bar.mail")
    np.testing.assert_allclose(mesh["nodes"], coarse.mesh.nodes)
    np.testing.assert_array_equal(mesh["groups_no"]["END0"], coarse.fixed)
    np.testing.assert_array_equal(mesh["groups_no"]["END1"], coarse.moving)
    assert mesh["groups_ma"]["NOTCH"] == [f"M{i + 1}" for i in coarse.notch]
    source = (tmp_path / "NotchedBarTensionTorsion.mfront").read_text()
    assert 'stress_potential : "Hooke",' in source
    comm = (tmp_path / "bar.comm").read_text()
    for text in ('NOM_COMPOR="NotchedBarTensionTorsion", UNITE_MFRONT=21, UNITE_LIBRAIRIE=22',
                 "LISTE_COEF=(200000.0, 0.3)", "RESI_GLOB_RELA=1e-09",
                 "DEFI_LIST_REEL(VALE=(\n        0.0, 0.1, 0.25, 0.5,\n        1.0,\n    ))",
                 'POINT=(30.0, 0.0, 0.0)', 'PREDICTION="ELASTIQUE"', "with disable_fpe():",
                 'MFRONT", COMPOR_MFRONT=LAW', "OFFSETS.get('Porosity')"):  # fmt: skip
        assert text in comm, text
    compile(comm, "bar.comm", "exec")  # a Python script
    export = (tmp_path / "bar.export").read_text().splitlines()
    for line in ("F comm bar.comm D 1", "F mail bar.mail D 20",
                 "F libr NotchedBarTensionTorsion.mfront D 21",
                 "F libr bar_reactions.table R 81", "F libr bar_fields.npz R 83"):  # fmt: skip
        assert line in export
    manifest = json.loads((tmp_path / "bar_aster.json").read_text())
    assert manifest["times"] == times.tolist() and manifest["initial_porosity"] == 0.02
    np.testing.assert_allclose(manifest["axial"], case.loading(times)[0])
    rousselier = Material(young=200e3, poisson=0.3, porous_plasticity=PorousPlasticity(
        "rousselier", yield_stress=300.0, sigma1=450.0, D=2.0, porosity=0.01))  # fmt: skip
    with pytest.raises(ValueError, match="brick"):
        write_aster_study(tmp_path, coarse, dataclasses.replace(case, material=rousselier))
    for bad in ([0.1, 0.2], [0.0, 0.5, 0.4], [0.0]):
        with pytest.raises(ValueError, match="times"):
            write_aster_study(tmp_path, coarse, case, times=bad)
    with pytest.raises(ValueError, match="name"):
        write_aster_study(tmp_path, coarse, case, name="a b")


def _stand_in(directory, name, history):
    """The results of Code_Aster as its job writes them, from a history: the tables of the
    reactions and of the notch (IMPR_TABLE, TABLEAU), the internal variables of the points
    (the porosity of the initial state zero, the natural state of the export)."""
    rows = ["#", "#" + "-" * 80, "##ASTER 18.01.17 CONCEPT 00000010 DE TYPE",
            "        NUME_ORDRE   INST                 RESULT_X             MOMENT_X"]  # fmt: skip
    for n, t in enumerate(history.times):
        rows.append(f"{n:20d} {t:20.13E} {history.force[n]:20.13E} {history.torque[n]:20.13E}")
    (directory / f"{name}_reactions.table").write_text("\n".join(rows) + "\n")
    volume = 39.5
    rows = ["#", "NOM_CHAM NUME_ORDRE INST VOL GROUP_MA INTE_V8 MOYE_V8"]
    for n, t in enumerate(history.times):
        mean = history.notch_plastic_strain[n]
        rows.append(f"VARI_ELGA {n} {t:.13E} {volume:.13E} NOTCH {mean * volume:.13E} "
                    f"{mean:.13E}")  # fmt: skip
    (directory / f"{name}_notch.table").write_text("\n".join(rows) + "\n")
    porosity = history.porosity.copy()
    porosity[0] = 0.0
    np.savez(directory / f"{name}_fields.npz", instants=history.times,
             plastic_strain=history.plastic_strain, porosity=porosity)  # fmt: skip


def test_a_study_read_back(tmp_path, coarse):
    """The results of a study read back (a stand-in of Code_Aster's): the reactions, the
    mean of the notch, the fields with the natural state of the porosity; the same history
    as the one they were written from, to the digits of the tables."""
    case = dataclasses.replace(cases()["tension_torsion"], steps=8)
    ours = run_morphogen(coarse, case)
    write_aster_study(tmp_path, coarse, case, times=ours.times, name="bar")
    _stand_in(tmp_path, "bar", ours)
    theirs = read_aster_study(tmp_path, "bar")
    assert theirs.program == "Code_Aster" and np.isnan(theirs.seconds)
    errors = compare_histories(ours, theirs)
    assert set(errors) == {"force", "torque", "notch_plastic_strain", "plastic_strain",
                           "porosity"}  # fmt: skip
    assert max(errors.values()) < 1e-12
    np.testing.assert_array_equal(theirs.porosity[0], 0.02)
    (tmp_path / "bar.log").write_text("Total    1.0   0.5   1.5   12.25\n")
    assert read_aster_study(tmp_path, "bar").seconds == 12.25
    shifted = dataclasses.replace(ours, times=ours.times * 2)
    with pytest.raises(ValueError, match="same instants"):
        compare_histories(ours, shifted)
    manifest = json.loads((tmp_path / "bar_aster.json").read_text())
    manifest["times"] = (np.asarray(manifest["times"]) * 1.5).tolist()
    (tmp_path / "bar_aster.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="instants"):
        read_aster_study(tmp_path, "bar")


#: The bounds of the differences of the two codes: the Newton iterations of both stop at a
#: relative residual of 1e-10, a relative error of the step of that order (times the ratio
#: of the elastic to the tangent stiffness), carried along the 60 to 80 steps of the
#: histories by the internal variables: 1e-8 relative on the global quantities and absolute
#: on the internal variables (a cumulated plastic strain of 0.1, a porosity of 0.03). The
#: differences measured are some 1e-11 (both iterations converge quadratically, well past
#: the tolerance); a difference of the equations (a law, an instant, a boundary condition)
#: shows from 1e-4 on.
GLOBAL_TOLERANCE = 1e-8
FIELD_TOLERANCE = 1e-8


@pytest.mark.slow
@pytest.mark.skipif(
    aster_executable() is None, reason="Code_Aster (run_aster, or MORPHOGEN_RUN_ASTER) not found"
)
def test_with_code_aster(tmp_path):
    """The two cases on the mesh of 6,912 tetrahedra by morphoGen and by Code_Aster with
    the MFront brick: the force, the torque (with the twist) and the mean cumulated plastic
    strain of the notch at every step, the cumulated plastic strain and the porosity of
    every point at every step, the same to the tolerances of the Newton iterations."""
    bar = notched_bar_mesh()
    for name, case in cases().items():
        check = cross_check(case, tmp_path / name, bar=bar)
        summary = check.summary()
        print(json.dumps(summary, indent=1))
        assert summary["steps"] == case.steps  # no step divided by morphoGen
        assert summary["plastic_strain_max"] > 0.05
        for quantity in ("force", "torque", "notch_plastic_strain"):
            if quantity in check.errors:
                assert check.errors[quantity] < GLOBAL_TOLERANCE, (name, quantity)
        for quantity in ("plastic_strain", "porosity"):
            if quantity in check.errors:
                assert check.errors[quantity] < FIELD_TOLERANCE, (name, quantity)
        if case.porous:
            assert set(check.errors) >= {"torque", "porosity"}
            assert check.morphogen.porosity.max() > 0.028
        else:  # no twist: no torque in either code
            scale = np.abs(check.morphogen.force).max() * GEOMETRY["diameter"] / 2
            assert np.abs(check.morphogen.torque).max() < 1e-12 * scale
            assert np.abs(check.aster.torque).max() < 1e-12 * scale
