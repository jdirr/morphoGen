"""The porous ice in creep (``validation.porous_ice``) on small cells made here: the cell of the
record is computed in ``examples/porous_ice.py``."""

import numpy as np
import pytest

from morphogen.homogenization.crystal import slip_systems
from morphogen.validation import porous_ice as pi


def _vtk(path, data):
    size = " ".join(str(n + 1) for n in data.shape)
    header = ("# vtk DataFile Version 4.5\nMaterialId\nBINARY\nDATASET STRUCTURED_POINTS\n"
              f"DIMENSIONS {size}\nORIGIN 0 0 0\nSPACING 1 1 1\nCELL_DATA {data.size}\n"
              "SCALARS MaterialId int\nLOOKUP_TABLE default\n")  # fmt: skip
    path.write_bytes(header.encode() + data.transpose(2, 1, 0).astype(">i4").tobytes())


def test_the_files_of_the_record_read(tmp_path):
    rng = np.random.default_rng(0)
    solid, crystal = rng.integers(0, 2, (3, 4, 5)) == 1, rng.integers(0, 2, (3, 4, 5))
    axes = np.linalg.qr(rng.normal(size=(2, 3, 3)))[0]
    axes *= np.linalg.det(axes)[:, None, None]
    _vtk(tmp_path / "ice.vtk", 1 + solid)
    _vtk(tmp_path / "crystals.vtk", 1 + crystal)
    blocks = ['<Materials><Material numM="1"></Material><Material numM="2">']
    for index, values in zip(range(10, 16), axes[:, :2].reshape(2, 6).T, strict=True):
        zones = "".join(f'<Zone numZ="{k + 1}" Value="{float(v)!r}"/>'
                        for k, v in enumerate(values))  # fmt: skip
        blocks.append(f'<Coeff Index="{index}" Type="Constant_Zone">{zones}</Coeff>')
    (tmp_path / "mat.xml").write_text("".join(blocks))
    cell = pi.read_cell({"ice": tmp_path / "ice.vtk", "crystals": tmp_path / "crystals.vtk",
                         "materials": tmp_path / "mat.xml"})  # fmt: skip
    np.testing.assert_array_equal(cell.solid, solid)
    np.testing.assert_array_equal(cell.crystal, crystal)
    np.testing.assert_allclose(cell.axes, axes, atol=1e-12)
    (tmp_path / "mat.vtk").write_text("no voxels")
    with pytest.raises(ValueError, match="legacy VTK"):
        pi._voxels(tmp_path / "mat.vtk")

    values = np.arange(42.0)
    text = ",".join(map(str, range(42))) + "\n" + ",".join(map(str, values))
    (tmp_path / "table.csv").write_text(text)
    (row,) = pi.read_table(tmp_path / "table.csv")
    assert row["solid_fraction"] == 0 and row["reference_stress"] == 5
    assert row["strain_rates"][0, 0] == 6 and row["stresses"][2, 5] == 41
    # as the record says: three strain rates with their six stresses, rate after rate
    assert row["strain_rates"].shape == row["stresses"].shape == (3, 6)


def test_the_surfaces_of_a_cell():
    """Two crystals side by side under a layer of pores: 2 walls between them in a periodic cell and
    2 faces with the pores."""
    solid = np.ones((8, 8, 8), dtype=bool)
    solid[:, :, 6:] = False
    crystal = np.zeros((8, 8, 8), dtype=int)
    crystal[4:] = 1
    cell = pi.IceCell(solid, crystal, np.stack([np.eye(3)] * 2))
    assert pi.surface_ratio(cell) == pytest.approx(2 * 6 * 8 / (2 * 8 * 8))
    coarse = pi.sampled(cell, 4)
    assert coarse.solid.shape == (4, 4, 4) and coarse.solid.mean() == 0.75
    assert pi.surface_ratio(coarse) == pytest.approx(pi.surface_ratio(cell))
    dense = pi.polycrystal(5, 10, seed=1)
    assert dense.solid.all() and set(np.unique(dense.crystal)) == set(range(5))
    np.testing.assert_allclose(dense.axes @ dense.axes.transpose(0, 2, 1),
                               np.stack([np.eye(3)] * 5), atol=1e-12)  # fmt: skip
    assert pi.surface_ratio(dense) == float("inf")


def _single_crystal(axes, rate):
    """The stress along z of a crystal alone, whose slips sum up to the strain ``rate``."""
    from scipy.optimize import brentq

    z = axes[:, 2]  # the direction of the load in the axes of the crystal
    factors, k, n = [], [], []
    for family, (strength, power) in pi.SLIP.items():
        for a, b in zip(*slip_systems(family, pi.RATIO), strict=True):
            factors.append(abs((z @ a) * (z @ b)))
            k.append(strength)
            n.append(power)
    factors, k, n = np.array(factors), np.array(k), np.array(n)
    return brentq(lambda s: (factors * (s * factors / k) ** n).sum() - rate, 1e-6, 1e3)


@pytest.mark.parametrize("tilt", [0.0, 0.8])
def test_a_crystal_alone(tilt):
    """The flow stress of one crystal, along its c axis or tilted from it, is that of its slip
    systems at the three rates: 50 times less once its basal planes can slip."""
    c, s = np.cos(tilt), np.sin(tilt)
    axes = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    cell = pi.IceCell(np.ones((2, 2, 2), dtype=bool), np.zeros((2, 2, 2), dtype=int), axes[None])
    found = pi.flow_stress(cell)
    exact = [_single_crystal(axes, rate) for rate in pi.RATES]
    np.testing.assert_allclose(found["stresses"], exact, rtol=2e-3)
    assert max(map(abs, found["drift"])) < 1e-2
    power = pi.exponent(found["rates"], found["stresses"])
    assert power == pytest.approx(4.0, abs=0.01) if tilt == 0 else 2.0 < power < 2.1


def test_the_uniform_strain_bounds_the_polycrystal():
    """Along its c axis a crystal alone keeps an axisymmetric flow: the uniform strain gives its
    flow stress. That of a polycrystal lies under the uniform strain, itself under the bound."""
    rate = 1e-6 * np.diag([-0.5, -0.5, 1.0])
    alone = pi.uniform_strain(np.eye(3)[None], rate)
    exact = _single_crystal(np.eye(3), 1e-6)
    assert alone["stress"] == pytest.approx(exact, rel=1e-6)
    assert alone["bound"] == pytest.approx(1.5 / 1.25 * exact, rel=1e-6)  # all slips of exponent 4
    cell = pi.polycrystal(20, 6, seed=0)
    found = pi.flow_stress(cell, (1e-6,), increments=6)["stresses"][0]
    weights = np.bincount(cell.crystal.ravel(), minlength=20)
    many = pi.uniform_strain(np.repeat(cell.axes, weights, axis=0), rate)
    assert 0.4 * many["stress"] < found < many["stress"] < many["bound"]


def test_a_porous_cell_is_softer():
    """A cell of three crystals with a pore flows under less than the dense one, and closer to the
    exponent of the basal slip."""
    dense = pi.polycrystal(3, 6, seed=2)
    x = np.indices((6, 6, 6)) - 2.5
    porous = pi.IceCell(np.sqrt((x**2).sum(axis=0)) > 2.6, dense.crystal, dense.axes)
    options = {"rates": (1e-6,), "increments": 6}
    a, b = pi.flow_stress(dense, **options), pi.flow_stress(porous, **options)
    assert 0.1 * a["stresses"][0] < b["stresses"][0] < 0.8 * a["stresses"][0]


def test_the_laws_of_the_paper():
    """The two laws of exponents 3 are calibrated on Glen's law as that of the record is: a small
    dense polycrystal flows near it, and with the printed law far under it. A law of one exponent
    gives it to any cell."""
    np.testing.assert_allclose([pi.glen_stress(r) for r in pi.RATES], [5.21, 2.38, 1.09], atol=0.01)
    cell, options = pi.polycrystal(20, 6, seed=0), {"rates": (1e-6,), "increments": 6}
    target = pi.glen_stress(1e-6)
    found = {name: pi.flow_stress(cell, slip=slip, **options)["stresses"][0]
             for name, slip in {"printed": pi.SLIP, **pi.OTHER_LAWS}.items()}  # fmt: skip
    assert found["printed"] < 0.75 * target
    assert all(0.8 * target < found[name] < 1.3 * target for name in pi.OTHER_LAWS)
    rate = np.diag([-0.5, -0.5, 1.0])
    slow, fast = (pi.uniform_strain(cell.axes, r * rate, pi.OTHER_LAWS["3, 3, 3"])["stress"]
                  for r in (1e-6, 8e-6))  # fmt: skip
    assert fast == pytest.approx(2 * slow, rel=1e-6)
