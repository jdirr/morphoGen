"""The gaps thinner than the voxels beside the contacts of beads (morphogen.homogenization.gaps,
BeadStructure.thin_gaps): where they are, their widths and normals; the stiffness across
touching beads, which an image alone gives too large; and the runs of a configuration."""

import logging
from dataclasses import replace

import numpy as np
import pytest

import morphogen as mg
from morphogen import pipeline
from morphogen.config import load_config
from morphogen.homogenization import VOID, Material, homogenize
from morphogen.homogenization.gaps import gap_sample
from morphogen.homogenization.postprocess import engineering_constants
from morphogen.models.beads import BeadStructure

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
    width, normal, _ = beads.thin_gaps((1, n, n // 2))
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


@pytest.mark.parametrize("angle", [30.0, 45.0])
def test_gaps_at_an_angle_to_the_voxels(angle):
    """The gaps take their own volume from the voxels, whatever the angle: the modulus along
    the beads is their fraction of the section; and nothing passes between round beads, that
    touch along a line."""
    turn = np.radians(angle)
    along = np.array([np.cos(turn) ** 2, np.sin(turn) ** 2, 0, 0, 0, np.cos(turn) * np.sin(turn)])
    over = np.array([along[1], along[0], 0, 0, 0, -along[5]])
    for rounding, close in ((0.5, 0.012), (1.0, 0.03)):
        model = mg.models.PrintedBeads(width=W, height=H, angles=(angle,), rounding=rounding)
        beads = model.generate(model.cell())
        shape = tuple(round(v * 8 / H) for v in beads.domain.lengths)
        sample = gap_sample(beads, SOLID, shape)
        found = homogenize(**sample, properties=("stiffness",), tol=1e-4)
        compliance = np.linalg.inv(np.asarray(found["stiffness.periodic"]["tensor"]))
        exact = model.theory()["volume_fraction"]
        assert 1.0 / (along @ compliance @ along) == pytest.approx(exact, abs=close)
        if rounding == 1.0:
            assert 1.0 / (over @ compliance @ over) < 0.01


def test_the_volume_left_by_the_gaps():
    """The shares kept of the voxels, with those wholly solid, make the volume of the beads."""
    model = mg.models.PrintedBeads(width=W, height=H, angles=(45,), rounding=1.0)
    beads = model.generate(model.cell())
    image = gap_sample(beads, SOLID, (45, 45, 16))["sample"]
    kept = np.ones(256)
    kept[0] = 0.0
    for phase, share in image.metadata["gap_shares"].items():
        kept[phase] = share
    assert kept[image.data].mean() == pytest.approx(model.theory()["volume_fraction"], abs=0.01)


def across(voxels=32, **kwargs):
    e = constants(**gap_sample(cell(**kwargs), SOLID, (1, voxels, voxels // 2)))
    return np.array([e["E1"], e["E2"], e["E3"]])


def test_stiffness_of_the_bonds():
    """The bonds carry the load across the beads: those of a layer along the axis 2, those of
    the layers along the axis 3, and none of them changes the modulus along the beads much."""
    flat = across()
    none = across(bonded_width=0.0, bonded_height=0.0)
    assert none[1] < 0.01 and none[2] < 0.01 and none[0] == pytest.approx(flat[0], rel=0.01)
    less = across(bonded_height=0.5 * (1 - R) * H)  # a joint open beyond half of the flats
    assert less[1] < 0.95 * flat[1] and less[2] == pytest.approx(flat[2], rel=0.01)
    more = across(bonded_height=0.5 * H)
    assert more[1] > 1.1 * flat[1] and more[2] == pytest.approx(flat[2], rel=0.03)
    wide = across(bonded_width=0.9 * W)
    assert wide[2] > 1.1 * flat[2] and wide[1] == pytest.approx(flat[1], rel=0.05)
    assert np.allclose(across(16, bonded_width=W, bonded_height=H), 1.0, atol=1e-4)


@pytest.mark.parametrize("length", [0.02, 0.05])
def test_widths_beside_curved_paths(length):
    """Between two rings that touch, the gap between their arcs, however short the segments:
    the nearest one of a path faces a voxel, not the next ones."""
    box, start, end = mg.Domain(size=(4.0, 4.0, 0.5), periodic=False), [], []
    for radius in (1.0, 1.0 + W):
        turn = np.linspace(0.0, 2.0 * np.pi, round(2.0 * np.pi * radius / length) + 1)
        ring = np.stack([2.0 + radius * np.cos(turn), 2.0 + radius * np.sin(turn),
                         np.full(len(turn), 0.25)], axis=1)  # fmt: skip
        start.append(ring[:-1])
        end.append(ring[1:])
    beads = BeadStructure(box, np.concatenate(start), np.concatenate(end), W, H)
    width = beads.thin_gaps(voxel_size=0.025)[0]
    height = beads.grid(voxel_size=0.025).center_points()[width.ravel() > 0, 2] - 0.25
    arcs = 2.0 * (H / 2 - np.sqrt(H**2 / 4 - height**2))
    assert len(arcs) > 1000
    assert np.median(width[width > 0] / arcs) == pytest.approx(1.0, abs=0.05)
    assert np.max(width[width > 0] / arcs) < 1.3


def test_gaps_of_a_repeated_cell():
    model = mg.models.PrintedBeads(width=W, height=H, rounding=0.5, bonded_width=0.1)
    x, y, z = model.cell().size
    one, two = (model.generate(mg.Domain(size=(n * x, y, z), periodic=True))
                .thin_gaps(voxel_size=x / 24) for n in (1, 2))  # fmt: skip
    # the directions have no sign, and two equal gaps in a voxel no order
    for a, b in ((one[0], two[0]), (np.abs(one[2]), np.abs(two[2]))):
        assert np.allclose(np.concatenate([a, a]), b, atol=1e-6)


@pytest.mark.parametrize("lines", [{"angles": (0,), "stagger": 0.5}, {"angles": (0, 90)}])
def test_layers_without_bonds_come_apart(lines):
    """Joints and the gaps beside them leave no way through, whatever the layers."""

    def moduli(**bonds):
        model = mg.models.PrintedBeads(width=W, height=H, rounding=0.5, **lines, **bonds)
        beads = model.generate(model.cell())
        return constants(**gap_sample(beads, SOLID, voxel_size=H / 8))

    flat, none = moduli(), moduli(bonded_width=0.0)
    assert none["E3"] < 0.05 * flat["E3"]
    assert none["E1"] == pytest.approx(flat["E1"], rel=0.05)


def test_a_path_has_no_joint_with_itself():
    """Neither between its segments, however short, nor where it crosses another one."""
    box = mg.Domain(size=(3.0, 3.0, 0.6), periodic=False)
    for length in (0.05, 0.2, 0.6):
        turn = np.arange(0.0, 4.5, length)  # its ends apart
        path = np.stack([1.5 + np.cos(turn), 1.5 + np.sin(turn), np.full(len(turn), 0.3)], axis=1)
        for points in (path, path * [1.0, 0.0, 1.0] + [0.0, 1.5, 0.0]):
            beads = BeadStructure(box, points[:-1], points[1:], W, H, rounding=0.5,
                                  bonded_width=0.0, bonded_height=0.0)  # fmt: skip
            assert not np.any(beads.thin_gaps(voxel_size=0.04)[0])
    for pattern in ("grid", "triangles"):
        model = mg.models.PrintedBeads(width=0.4, height=0.2, pattern=pattern, infill=0.4)
        joint = replace(model, bonded_height=0.0)
        widths = [m.generate(m.cell()).thin_gaps(voxel_size=0.04)[0] for m in (model, joint)]
        assert np.array_equal(*widths)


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
