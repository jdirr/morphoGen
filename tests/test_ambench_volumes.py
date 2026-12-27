"""The measured volumes of printed IN625 and IN718 of AM Bench, on synthetic files."""

import io
import zipfile

import numpy as np
import pytest

from morphogen.homogenization.crystal import CrystalPlasticity
from morphogen.io.dream3d import OrientationVolume
from morphogen.validation import _remote
from morphogen.validation import ambench_anisotropy as aa
from morphogen.validation import ambench_volumes as av


def test_a_volume_is_fetched_once_and_thinned(tmp_path, monkeypatch):
    pytest.importorskip("h5py")
    from test_dream3d import write

    write(tmp_path / "a.dream3d", features=False)
    data, asked = (tmp_path / "a.dream3d").read_bytes(), []

    class File(io.BytesIO):
        def __init__(self, url):
            asked.append(url)
            super().__init__(data)

        def readinto(self, buffer):
            return super().readinto(buffer)

    monkeypatch.setattr(_remote, "RemoteFile", File)
    path = av.fetch(tmp_path / "kept", "IN718")
    assert av.fetch(tmp_path / "kept", "IN718") == path and len(asked) == 1
    assert asked[0].startswith("https://data.nist.gov/") and asked[0].endswith(".dream3d")
    volume = av.read_volume(path)
    assert volume.shape == (3, 4, 5) and volume.spacing == (2.0, 4.0, 6.0)
    assert volume.origin == (10.0, 20.0, -30.0)
    assert not volume.indexed[0, 0].any() and volume.indexed[1:].all()


def test_the_block_of_a_leg_is_the_largest_square_of_metal():
    metal = np.zeros((20, 16, 30), dtype=int)
    metal[:, :, :10] = 1  # the plate
    metal[4:18, 3:12, 10:] = 1  # the leg: 14 by 9
    metal[4, 3, 20] = 0  # a hole that spares the square of 9 further along x
    volume = OrientationVolume(np.zeros((*metal.shape, 3)), metal, (2.0, 2.0, 1.0),
                               origin=(0.0, 0.0, -10.0))  # fmt: skip
    block = av.leg(volume, (5.0, 15.0))
    assert block.shape == (9, 9, 11) and block.indexed.all()
    assert block.origin == (10.0, 6.0, 5.0)
    with pytest.raises(ValueError, match="no plane"):
        av.leg(volume, (100.0, 200.0))
    with pytest.raises(ValueError, match="no column"):
        av.leg(OrientationVolume(np.zeros((4, 4, 4, 3)), np.zeros((4, 4, 4), int)), (0.0, 3.0))


def test_the_moduli_of_one_crystal_and_of_a_laminate():
    c11, c12, c44 = av.VOLUMES["IN718"].stiffness
    along = (c11 - c12) * (c11 + 2 * c12) / (c11 + c12)
    volume = OrientationVolume(np.zeros((4, 4, 4, 3)), np.ones((4, 4, 4), int))
    one = volume.grains(5.0)
    assert av.moduli(one, (c11, c12, c44)) == pytest.approx((along,) * 3, rel=1e-4)
    # turned by 45 degrees about z, x and y are <110> and z remains <100>
    turned = OrientationVolume(np.full((4, 4, 4, 3), [45.0, 0, 0]), np.ones((4, 4, 4), int))
    s11, s12 = (c11 + c12) / ((c11 - c12) * (c11 + 2 * c12)), -c12 / ((c11 - c12) * (c11 + 2 * c12))
    diagonal = 1 / (s11 - 0.5 * (s11 - s12 - 0.5 / c44))
    found = av.moduli(turned.grains(5.0), (c11, c12, c44))
    assert found == pytest.approx((diagonal, diagonal, along), rel=1e-4)
    # layers of the two along z: both have the same modulus and contraction along z
    euler = np.zeros((4, 4, 4, 3))
    euler[:, :, 2:, 0] = 45.0
    layers = OrientationVolume(euler, np.ones((4, 4, 4), int)).grains(5.0)
    assert av.moduli(layers, (c11, c12, c44), "Z")[0] == pytest.approx(along, rel=1e-4)
    # along x, layers side by side: between the two, above the mean of the compliances
    (across,) = av.moduli(layers, (c11, c12, c44), "X")
    assert 2 / (1 / along + 1 / diagonal) < across < diagonal
    holed = OrientationVolume(np.zeros((2, 2, 2, 3)), np.arange(8).reshape(2, 2, 2) > 0)
    with pytest.raises(ValueError, match="a grain for each voxel"):
        av.moduli(holed.grains(5.0), (c11, c12, c44))


def test_one_crystal_pulled_along_an_edge_yields_at_schmid_s_stress():
    law = CrystalPlasticity.from_config({"tau0": 200.0, "K": 10.0, "n": 15.0})
    labels = np.zeros((2, 2, 2), dtype=np.int32)
    strain, stress = aa.pull(labels, np.zeros((1, 3)), (1.0, 1.0, 1.0), "Y", law,
                             av.VOLUMES["IN718"].stiffness)  # fmt: skip
    # eight systems of factor 1/sqrt(6), each slips at 0.001 sqrt(6) / 8 per second
    flow = np.sqrt(6) * (200.0 + 10.0 * (1e-3 * np.sqrt(6) / 8) ** (1 / 15))
    assert strain[-1] == pytest.approx(0.007)
    assert aa.proof_stress(strain, stress) == pytest.approx(flow, rel=2e-3)


def test_the_proof_stress_of_a_curve_of_two_lines():
    strain = np.linspace(0, 0.01, 21)
    stress = np.minimum(2e5 * strain, 400.0)
    assert aa.proof_stress(strain, stress) == pytest.approx(400.0)
    stress = np.where(strain < 0.002, 2e5 * strain, 400.0 + 1e4 * (strain - 0.002))
    # 2e5 (e - 0.002) = 400 + 1e4 (e - 0.002): e - 0.002 = 400 / 1.9e5
    assert aa.proof_stress(strain, stress) == pytest.approx(400.0 * 20 / 19)


def test_the_records_of_the_tests_and_their_slopes(tmp_path, monkeypatch):
    time = np.linspace(0, 10, 101)
    extension = 0.003 * time
    force = np.minimum(150.0 * time, 900.0)
    lines = "\r\n".join(
        f"{t}\t0.0\t{e}\t{f}" for t, e, f in zip(time, extension, force, strict=True)
    )
    text = (
        "MTS793|MPT\r\n\r\nSpecimen ID\tIN_718\r\nSpecimen Width\t1.25\tmm\r\n"
        "Specimen Thickness\t1.0\tmm\r\n\r\nTime\tAxial Displacement\tAxial Extensometer\t"
        f"Axial Force\r\nSec\tmm\tmm\tN\r\n{lines}\r\n"
    )
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        archive.writestr("raw tensile data/IN_718_MT1/specimen.dat", text)
        archive.writestr("raw tensile data/IN_718_MT1/specimen.log", "other")
    asked = []
    monkeypatch.setattr(
        _remote, "request", lambda url: asked.append(url) or io.BytesIO(packed.getvalue())
    )
    ((strain, stress),) = av.curves(tmp_path)
    av.curves(tmp_path)
    assert asked == [av.CURVES]
    assert strain == pytest.approx(extension / 3.0) and stress == pytest.approx(force / 1.25)
    # 120 MPa a second over 0.001 a second
    assert av.slopes(strain, stress, [(50, 150), (300, 500)]) == pytest.approx([1.2e5, 1.2e5])
