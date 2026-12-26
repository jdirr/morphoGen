"""The gaps thinner than the voxels beside the contacts of beads (morphogen.homogenization.gaps,
BeadStructure.thin_gaps): where they are, their widths and normals; the stiffness across
touching beads, which an image alone gives too large; and the runs of a configuration."""

import logging

import numpy as np
import pytest

import morphogen as mg
from morphogen import pipeline
from morphogen.config import load_config
from morphogen.homogenization import VOID, Material, homogenize
from morphogen.homogenization.gaps import gap_sample
from morphogen.homogenization.postprocess import engineering_constants

W, H, R = 0.5, 0.25, 0.8  # a bead, and its rounding
SOLID = {0: VOID, 1: Material(young=1.0, poisson=0.36, conductivity=1.0)}


def cell(rounding=R, length=0.1, **kwargs):
    """Beads along x, side by side and one over the other."""
    model = mg.models.PrintedBeads(width=W, height=H, angles=(0,), rounding=rounding, **kwargs)
    return model.generate(mg.Domain(size=(length, W + kwargs.get("gap", 0.0), H), periodic=True))


def constants(**sample):
    found = homogenize(**sample, properties=("stiffness",), tol=1e-5)
    return engineering_constants(found["stiffness.periodic"]["tensor"])


def test_the_gap_between_two_corners():
    beads, n = cell(), 40
    width, normal = beads.thin_gaps((1, n, n // 2))
    image = np.asarray(beads.voxelize((1, n, n // 2)).data)
    crossed = np.argwhere(width > 0)
    assert len(crossed) and np.all(image[width > 0] == 1)
    # beside the joint of the walls the gap at a height is that of two arcs of a circle
    r = 0.5 * R * H
    seen = 0
    for i, j, k in crossed:
        if abs(normal[i, j, k, 1]) > 0.9:
            t = max(abs((k + 0.5) * W / n - 0.5 * H) - (0.5 * H - r), 0.0)
            arcs = 2.0 * (r - np.sqrt(r * r - t * t))
            assert width[i, j, k] == pytest.approx(arcs, abs=0.4 * W / n)
            seen += 1
    assert seen >= 2
    assert np.allclose(np.linalg.norm(normal[width > 0], axis=1), 1.0, atol=1e-5)


def test_no_gap_to_keep():
    for beads in (cell(rounding=0.0), cell(rounding=0.0, gap=0.25)):
        assert not beads.thin_gaps((1, 40, 20))[0].any()
        assert set(gap_sample(beads, SOLID, (1, 40, 20))) == {"sample", "materials"}


def test_stiffness_across_touching_beads():
    """Kept, the gaps give the stiffness across the beads at 16 voxels a pitch within 5 % of
    that at 96; the image alone is 15 % above it at 96 still."""
    beads = cell()
    fine = constants(**gap_sample(beads, SOLID, (1, 96, 48)))
    coarse = constants(**gap_sample(beads, SOLID, (1, 16, 8)))
    closed = constants(sample=beads.voxelize((1, 96, 48)), materials=SOLID)
    for name in ("E2", "E3"):
        assert coarse[name] == pytest.approx(fine[name], rel=0.05)
    assert closed["E2"] > 1.1 * fine["E2"]
    assert fine["E1"] == pytest.approx(closed["E1"], rel=5e-3)  # their section, as before


def test_a_slit_thinner_than_a_voxel():
    """Sharp beads a tenth of a voxel apart: walls that carry nothing from one to the next."""
    beads = cell(rounding=0.0, gap=0.002)
    shape = (1, 24, 12)
    assert np.all(np.asarray(beads.voxelize(shape).data) == 1)
    sample = gap_sample(beads, SOLID, shape)
    assert constants(**sample)["E2"] < 0.01
    found = homogenize(**sample, properties=("conductivity_tensor",), tol=1e-6)
    k = np.diag(found["conductivity_tensor.periodic"]["tensor"])
    assert k[1] < 0.01 and k[0] > 0.99 and k[2] > 0.99


def test_what_is_refused():
    crystal = Material.cubic(200.0, 130.0, 80.0)
    with pytest.raises(ValueError, match="isotropic"):
        gap_sample(cell(), {0: VOID, 1: crystal}, (1, 16, 8))
    with pytest.raises(ValueError, match="void"):
        gap_sample(cell(), {0: Material(young=0.1, poisson=0.3), 1: SOLID[1]}, (1, 16, 8))


def test_cells_thin_along_the_beads():
    """A cell a hundredth of a pitch long has the section of the others."""
    thin, thick = cell(length=W / 100), cell()
    assert np.array_equal(thin.voxelize((1, 32, 16)).data, thick.voxelize((1, 32, 16)).data)
    assert len(thin._accelerator(0.0).items) < 1000


def results(directory, materials) -> dict:
    """The row of the results of a run on the same cell, 16 voxels a pitch."""
    directory = pipeline.run(load_config({
        "model": {"type": "printed_beads", "width": W, "height": H, "rounding": R, "angles": [0]},
        "domain": {"size": [0.1, W, H], "periodic": True},
        "voxels": {"shape": [2, 16, 8]},
        "seed": 1,
        "analysis": ["volume_fraction"],
        "outputs": {"directory": str(directory), "name": "beads"},
        "homogenization": {"method": "fft", "materials": materials, "properties": ["stiffness"]},
    }))  # fmt: skip
    return pipeline.read_rows(directory / "results.csv")[0]


def test_the_run_of_a_configuration(tmp_path, caplog):
    row = results(tmp_path / "a", {0: "void", 1: {"young": 1.0, "poisson": 0.36}})
    sample = gap_sample(cell(), SOLID, (2, 16, 8))
    assert float(row["stiffness.periodic.E2"]) == pytest.approx(constants(**sample)["E2"], rel=1e-3)
    beads = np.mean(np.asarray(sample["sample"].data) > 0)
    assert float(row["fraction_1"]) == pytest.approx(beads)
    assert not any(k.startswith("fraction_2") for k in row)
    with caplog.at_level(logging.WARNING):  # gaps full of another material: the image alone
        results(tmp_path / "b", {0: {"young": 0.1, "poisson": 0.3},
                                 1: {"young": 1.0, "poisson": 0.36}})  # fmt: skip
    assert "gaps thinner" in caplog.text
