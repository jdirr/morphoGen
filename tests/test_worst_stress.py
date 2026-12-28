"""The largest stress of the points of a cell over all the macroscopic loadings (theory
§412): against exact stresses, loadings drawn at random and the other solver."""

import json
import math

import numpy as np
import pytest

from helpers import box_mesh
from morphogen.cli import main
from morphogen.config import ConfigError, load_config
from morphogen.domain import Domain
from morphogen.homogenization import Material, homogenize
from morphogen.homogenization.apparent import make_problem
from morphogen.homogenization.core import Loading
from morphogen.homogenization.worst_stress import (
    WORST_ENTRIES,
    worst_stress,
    worst_von_mises,
)
from morphogen.image import VoxelImage
from morphogen.io.vtk import read_vti, write_vti
from morphogen.models import StrutLattice
from morphogen.models.union import PrimitiveUnion
from morphogen.pipeline import read_rows, run
from morphogen.primitives import Segments

VOID = Material(void=True)
SOLID = Material(young=1.0, poisson=0.3)
UNIFORM = math.sqrt(1.5)  # the worst von Mises stress of a homogeneous solid


def _von_mises(s):
    s = np.asarray(s, dtype=float)
    a = s[..., 0] - s[..., 1], s[..., 1] - s[..., 2], s[..., 2] - s[..., 0]
    shear = (s[..., 3:] ** 2).sum(axis=-1)
    return np.sqrt(0.5 * (a[0] ** 2 + a[1] ** 2 + a[2] ** 2) + 3.0 * shear)


def _loadings(count, seed=0):
    """Macroscopic stresses of unit norm, in the order 11 22 33 23 31 12."""
    x = np.random.default_rng(seed).normal(size=(count, 6))
    x /= np.linalg.norm(x, axis=1)[:, None]
    return x * np.array([1.0, 1.0, 1.0, *[math.sqrt(0.5)] * 3])


def test_amplifications_of_points():
    """Points whose stress is known: the worst is reached by the loading returned, and by
    no other of the same norm."""
    values, loads = worst_von_mises(np.eye(6))
    assert values == pytest.approx(UNIFORM, rel=1e-14)
    assert abs(loads[:3].sum()) < 1e-12  # (a deviatoric stress)
    a = np.random.default_rng(1).normal(size=(4, 5, 6, 6))
    values, loads = worst_von_mises(a)
    assert values.shape == (4, 5) and loads.shape == (4, 5, 6)
    norms = (loads[..., :3] ** 2).sum(-1) + 2.0 * (loads[..., 3:] ** 2).sum(-1)
    np.testing.assert_allclose(norms, 1.0, rtol=1e-13)
    np.testing.assert_allclose(_von_mises(np.einsum("...ij,...j->...i", a, loads)), values)
    tried = _von_mises(np.einsum("...ij,nj->n...i", a, _loadings(20000)))
    assert np.all(tried <= values * (1 + 1e-12))
    assert np.all(tried.max(axis=0) > 0.93 * values)
    with pytest.raises(ValueError, match="6 x 6"):
        worst_von_mises(np.eye(3))


def test_homogeneous_and_laminate():
    """A homogeneous solid gives √(3/2) everywhere; the layers of a laminate, whose fields
    are uniform, the worst of their exact stresses."""
    image = VoxelImage(np.ones((6, 6, 6), dtype=np.int32), (1.0, 1.0, 1.0), periodic=True)
    same = worst_stress(image, {1: SOLID})
    np.testing.assert_allclose(same.values, UNIFORM, rtol=1e-10)
    assert same.peak() == pytest.approx(same.quantile(0.5), rel=1e-10)
    assert same.limit(250.0) == pytest.approx(250.0 / UNIFORM, rel=1e-10)
    data = np.zeros((4, 4, 10), dtype=np.int32)
    data[..., :3] = 1
    mats = {0: Material(young=1.0, poisson=0.35), 1: Material(young=20.0, poisson=0.2)}
    layers = worst_stress(VoxelImage(data, (1.0, 1.0, 1.0), periodic=True), mats, tol=1e-10)
    c = {p: m.matrix("elastic") for p, m in mats.items()}
    # the in-plane strains and the stresses across the layers are uniform
    inside, across = [0, 1, 5], [2, 3, 4]
    s = np.linalg.inv(_laminate(c, {0: 0.7, 1: 0.3}))
    for p in (0, 1):
        a = np.zeros((6, 6))
        for j in range(6):
            sigma = np.eye(6)[j]
            strain = s @ sigma
            e = np.zeros(6)
            e[inside] = strain[inside]
            rhs = sigma[across] - c[p][np.ix_(across, inside)] @ e[inside]
            e[across] = np.linalg.solve(c[p][np.ix_(across, across)], rhs)
            a[:, j] = c[p] @ e
        exact, _ = worst_von_mises(a)
        np.testing.assert_allclose(layers.values[data == p], exact, rtol=1e-6)
        assert layers.peak(p) == pytest.approx(float(exact), rel=1e-6)
    assert layers.solid_phases == (0, 1)
    weakest = min(1.0 / layers.peak(0), 30.0 / layers.peak(1))
    assert layers.limit({0: 1.0, 1: 30.0}) == pytest.approx(weakest, rel=1e-12)
    with pytest.raises(ValueError, match="yield stress for phase 1"):
        layers.limit({0: 1.0})


def _laminate(c, fractions):
    """The stiffness of layers normal to z, by the averages of the partially inverted laws."""
    inside, across = [0, 1, 5], [2, 3, 4]
    mean = {k: 0.0 for k in ("a", "b", "d")}
    for p, f in fractions.items():
        inv = np.linalg.inv(c[p][np.ix_(across, across)])
        cross = c[p][np.ix_(inside, across)]
        mean["a"] = mean["a"] + f * inv
        mean["b"] = mean["b"] + f * cross @ inv
        mean["d"] = mean["d"] + f * (c[p][np.ix_(inside, inside)] - cross @ inv @ cross.T)
    out = np.zeros((6, 6))
    normal = np.linalg.inv(mean["a"])
    out[np.ix_(across, across)] = normal
    out[np.ix_(inside, across)] = mean["b"] @ normal
    out[np.ix_(across, inside)] = out[np.ix_(inside, across)].T
    out[np.ix_(inside, inside)] = mean["d"] + mean["b"] @ normal @ mean["b"].T
    return out


def test_no_loading_does_worse():
    """The stresses of a lattice under loadings drawn at random stay below the worst ones,
    which its own worst loading reaches."""
    box = Domain.cube(1.0, periodic=True)
    image = StrutLattice(cell="bcc", volume_fraction=0.25).generate(box, 1).voxelize(16)
    mats = {0: VOID, 1: SOLID}
    problem = make_problem(image, mats, "elastic", tol=1e-9)
    worst = worst_stress(image, mats, problem=problem)
    solid = np.asarray(image.data) == 1
    assert np.array_equal(~np.isnan(worst.values), solid)
    for load in _loadings(12, seed=3):
        stress = problem.solve(Loading.stress(load), fields=True).fields["stress"][solid]
        assert np.all(_von_mises(stress) <= worst.values[solid] * (1 + 1e-9))
    at = worst.critical()
    load = worst.loading()
    assert np.sum(load * load) == pytest.approx(1.0, rel=1e-12)
    vector = load[[0, 1, 2, 1, 2, 0], [0, 1, 2, 2, 0, 1]]
    stress = problem.solve(Loading.stress(vector), fields=True).fields["stress"][at]
    assert _von_mises(stress) == pytest.approx(worst.peak(), rel=1e-9)
    # by the symmetries of the cell, the peak has its images
    assert np.sum(worst.values[solid] > worst.peak() * (1 - 1e-4)) >= 8
    assert worst.mean() < worst.quantile(0.95) <= worst.quantile(0.99) <= worst.peak()
    assert worst.quantile(1.0) == worst.peak()
    with pytest.raises(ValueError, match="between 0 and 1"):
        worst.quantile(1.5)


def test_wall_of_a_hole():
    """A round hole that crosses a solid, rare: at its wall the hoop stress 3 Σ22 - Σ11, the
    axial stress Σ33 + 2 ν (Σ22 - Σ11) and the shear 2 Σ23 (Kirsch, generalized plane
    strain). The means of the elements of the wall approach the worst as their size, from
    below; far from the hole the solid is uniform."""
    from morphogen.mesh.triangles import disc_mesh

    a = np.zeros((6, 6))
    a[1, :2] = -1.0, 3.0
    a[2, :3] = -0.6, 0.6, 1.0
    a[3, 3] = 2.0
    exact, load = worst_von_mises(a)
    assert exact == pytest.approx(2.87825, abs=1e-5)
    assert load[[3, 4, 5]] == pytest.approx(0.0, abs=1e-12)  # (no shear at this point)
    radius, mats = 0.025, {0: SOLID, 1: VOID}
    box = Domain(size=(1.0, 1.0, 1.0), periodic=True)
    ends = [np.array([[0.5, 0.5, z]]) for z in (-0.2, 1.2)]
    rod = PrimitiveUnion(box, segments=Segments(*ends, np.array([radius])))
    peaks = []
    for band in (radius / 10, radius / 20):  # the size of the elements of the wall
        radii = np.array([[radius - band, radius, radius + band]])
        discs = (np.array([[0.5, 0.5]]), radii, [1, 1, 0, 0])
        mesh = disc_mesh(rod, discs=discs, size=0.1, min_size=band, order=2)
        worst = worst_stress(mesh, mats)
        peaks.append(worst.peak())
    assert peaks[0] < peaks[1] < exact
    assert 2 * peaks[1] - peaks[0] == pytest.approx(exact, rel=0.01)
    assert worst.quantile(0.5) == pytest.approx(UNIFORM, rel=0.02)
    assert np.sort(np.abs(np.linalg.eigvalsh(worst.loading()))) == pytest.approx(
        np.sort(np.abs(load[:3])), abs=0.03
    )
    with pytest.raises(ValueError, match="plane strain"):
        worst_stress(mesh, mats, plane="strain")
    with pytest.raises(ValueError, match="plane strain"):
        homogenize(mesh, mats, properties=["worst_stress"], plane="strain")


def test_mesh_and_boundary_conditions():
    """Tetrahedra in space: a homogeneous box under the three conditions."""
    mesh = box_mesh((2, 2, 2), order=2)
    found = homogenize(mesh, {0: SOLID}, bcs=["periodic", "kubc", "subc", "mixed"],
                       properties=["worst_stress"], fields=True)  # fmt: skip
    assert set(found) == {f"worst_stress.{bc}" for bc in ("periodic", "kubc", "subc")}
    for res in found.values():
        assert [res[n] for n in WORST_ENTRIES] == pytest.approx([UNIFORM] * 4, rel=1e-8)
        assert res["field"].weights.sum() == pytest.approx(mesh.volumes().sum())


def test_cells_that_do_not_carry_every_stress():
    """A layer of voids: the solid in slabs carries no stress across them."""
    data = np.ones((4, 4, 6), dtype=np.int32)
    data[..., 0] = 0
    image = VoxelImage(data, (1.0, 1.0, 1.0), periodic=True)
    with pytest.raises(ValueError, match="does not carry every macroscopic stress"):
        worst_stress(image, {0: VOID, 1: SOLID})
    with pytest.raises(ValueError, match="no phase carries stress"):
        worst_stress(image, {0: VOID, 1: VOID})


def _study(folder, method="fft", entry="q95") -> dict:
    return {
        "model": {"type": "strut_lattice", "cell": "octet", "volume_fraction": 0.3},
        "domain": {"periodic": True},
        "seed": 1,
        "voxels": {"voxel_size": 1 / 12},
        "homogenization": {
            "method": method,
            "materials": {0: "void", 1: {"young": 1.0, "poisson": 0.3}},
            "boundary_conditions": ["periodic"],
            "properties": ["stiffness", "worst_stress"],
            "fields": True,
        },
        "rve": {"sizes": [1], "realizations": [1], "properties": [f"worst_stress.{entry}"]},
        "outputs": {"directory": str(folder), "name": "octet"},
    }


def test_configuration(tmp_path):
    """The property of a configuration: its values in the table of the results, an entry in
    the study of the volume elements, its fields in a file; what does not give it is
    refused."""
    out = run(load_config(_study(tmp_path / "out")))
    row = read_rows(out / "results.csv")[0]
    values = {n: float(row[f"worst_stress.periodic.{n}"]) for n in (*WORST_ENTRIES, "phase")}
    assert UNIFORM < values["mean"] < values["q95"] <= values["q99"] <= values["peak"]
    load = [float(row[f"worst_stress.periodic.loading_{n}"])
            for n in ("11", "22", "33", "23", "31", "12")]  # fmt: skip
    assert _von_mises(load) <= UNIFORM * (1 + 1e-9)  # (of unit norm)
    entries = {r["property"]: float(r["value"]) for r in read_rows(out / "homogenization.csv")}
    assert entries["worst_stress.q95"] == pytest.approx(values["q95"])
    assert [f.name for f in out.rglob("*worst_stress_periodic.vti")]
    for change, message in ((_study(tmp_path, "xfem"), "computed on voxel images"),
                            (_study(tmp_path, entry="q50"), "unknown result 'q50'")):  # fmt: skip
        with pytest.raises(ConfigError, match=message):
            load_config(change)


def test_command_line(tmp_path, capsys):
    """``homogenize --property worst_stress``: the scalars, the worst loading, the fields."""
    box = Domain.cube(1.0, periodic=True)
    image = StrutLattice(cell="octet", volume_fraction=0.3).generate(box, 1).voxelize(12)
    path = write_vti(tmp_path / "octet.vti", image)
    folder = tmp_path / "fields"
    assert main(["homogenize", str(path), "--material", "0=void",
                 "1=young:1,poisson:0.3", "--bc", "periodic", "--property", "worst_stress",
                 "--fields", str(folder), "-o", str(tmp_path / "out.json")]) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert "worst_stress.periodic" in text and "worst loading of the peak (phase 1)" in text
    found = json.loads((tmp_path / "out.json").read_text())["worst_stress.periodic"]
    assert found["peak"] > found["mean"] and np.shape(found["loading"]) == (3, 3)
    fields = {f.name: f for f in read_vti(folder / "octet_worst_stress_periodic.vti")}
    assert "worst_loading_23" in fields
    assert np.max(np.asarray(fields["worst_stress"].data)) == pytest.approx(found["peak"], rel=1e-6)
