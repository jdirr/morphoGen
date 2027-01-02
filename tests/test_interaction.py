"""The phases of a composite alone and together (theory.md §472)."""

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization import (
    Material,
    homogenize,
    phase_interaction,
)
from morphogen.homogenization.interaction import INTERACTION_ENTRIES
from morphogen.image import VoxelImage
from morphogen.models.tpms import TPMS

STIFF, SOFT, VOID = Material(2100.0, 0.36), Material(250.0, 0.45), Material(void=True)


def _stack(n=8, fraction=0.25):
    """Layers normal to z, one voxel wide across."""
    data = np.zeros((2, 2, n), dtype=np.uint8)
    data[:, :, : int(fraction * n)] = 1
    return VoxelImage(data, spacing=(1.0, 1.0, 1.0), periodic=(True,) * 3)


def test_layers_against_their_closed_form():
    """Layers bonded and alone, in closed form. Along them, each layer alone is a sheet free to
    thin, of modulus f E; bonded, both contract alike (the biaxial terms of a laminate). Across
    them a layer alone holds nothing: no sum, and the composite is all gain."""
    f = 0.25
    found = phase_interaction(_stack(fraction=f), {1: STIFF, 0: SOFT},
                              parts={"stiff": 1, "soft": [0]}, tol=1e-10)  # fmt: skip
    along = found.moduli("x")
    assert along["stiff"] == pytest.approx(f * STIFF.young, rel=1e-6)
    assert along["soft"] == pytest.approx((1 - f) * SOFT.young, rel=1e-6)
    # plane stress in both layers, the same strains in their plane: Q = sum of f_i Q_i
    q11 = sum(w * m.young / (1 - m.poisson**2) for w, m in ((f, STIFF), (1 - f, SOFT)))
    q12 = sum(w * m.young * m.poisson / (1 - m.poisson**2) for w, m in ((f, STIFF), (1 - f, SOFT)))
    assert along["bonded"] == pytest.approx(q11 - q12**2 / q11, rel=1e-6)
    assert along["together"] == pytest.approx(along["bonded"], rel=1e-6)
    assert along["gain"] == pytest.approx(100 * (along["bonded"] / along["sum"] - 1), rel=1e-9)
    across = found.moduli("z")
    assert across["stiff"] == across["soft"] == 0.0 and across["gain"] == np.inf
    assert across["bonded"] > 0
    assert found.fractions == pytest.approx({"stiff": f, "soft": 1 - f})


def test_conduction_of_layers():
    """Conduction adds up exactly along layers and not across them."""
    laws = {1: Material(conductivity=2.0), 0: Material(conductivity=0.5)}
    found = phase_interaction(_stack(), laws, physics="thermal", tol=1e-10)
    along, across = found.moduli("x"), found.moduli(2)
    assert along["bonded"] == pytest.approx(0.875) and along["gain"] == pytest.approx(0.0, abs=1e-6)
    assert across["sum"] == 0.0 and across["bonded"] == pytest.approx(1 / (0.25 / 2 + 0.75 / 0.5))
    assert found.amplification["0"]["x"] == pytest.approx(1.0)
    assert found.amplification["0"]["z"] == np.inf


@pytest.fixture(scope="module")
def gyroid():
    micro = TPMS(surface="gyroid", variant="sheet", wall_thickness=0.13)
    return micro.generate(mg.Domain.cube(1.0)).voxelize(shape=24)


@pytest.fixture(scope="module")
def sheet(gyroid):
    return phase_interaction(gyroid, {1: STIFF, 0: SOFT}, parts={"wall": 1, "filler": 0}, tol=1e-6)


def test_the_parts_never_add_up_to_the_composite(sheet):
    """The composite less the sum of its parts alone is positive definite, its energy in each
    part more than alone; the moduli follow in the same order, along any direction."""
    gap = np.linalg.eigvalsh(sheet.bonded - sheet.sum)
    assert gap[0] > 0
    rng = np.random.default_rng(0)
    for n in [*np.eye(3), *rng.normal(size=(20, 3))]:
        m = sheet.moduli(n)
        assert m["sum"] == pytest.approx(m["wall"] + m["filler"])
        assert m["sum"] < m["together"] < m["bonded"]
    for part in ("wall", "filler"):
        assert all(v > 1.0 for v in sheet.amplification[part].values())
    # the energies of the parts of the composite add up to its own
    s = np.linalg.solve(sheet.bonded, np.eye(6)[0])
    strain = s / s[0]
    total = sum(
        sheet.amplification[p]["x"] * (strain @ sheet.alone[p] @ strain) for p in sheet.alone
    )
    assert total == pytest.approx(sheet.moduli("x")["bonded"], rel=1e-4)


def test_place_of_a_measurement(sheet):
    """A measurement between the sum and the composite, on either side, and its error."""
    m = sheet.moduli("x")
    middle = sheet.place(0.5 * (m["sum"] + m["bonded"]), "x", error=0.05 * (m["bonded"] - m["sum"]))
    assert middle.index == pytest.approx(0.5) and middle.error == pytest.approx(0.05)
    assert middle.report().startswith("50 %")
    assert 0 < middle.gain < m["gain"]
    assert sheet.place(0.9 * m["sum"]).report().startswith("below")
    assert sheet.place(1.1 * m["bonded"]).report().startswith("above")
    near = sheet.place(0.999 * m["sum"], error=0.01 * m["sum"])
    assert near.report().endswith("within its error")
    same = Material(conductivity=1.0)
    layers = phase_interaction(_stack(), {1: same, 0: same}, physics="thermal")
    with pytest.raises(ValueError, match="nothing"):
        layers.place(1.0, "x")


def test_layers_by_finite_elements():
    """The same layers on a conforming mesh: the same closed form, alone and bonded."""
    from morphogen.mesh.conforming import conforming_mesh

    layers = mg.models.Laminate(mg.Domain.cube(1.0), 2, starts=[0.25], ends=[0.75])
    mesh = conforming_mesh(layers, size=0.25)
    assert mesh.phase_fractions() == pytest.approx({0: 0.5, 1: 0.5})
    found = phase_interaction(mesh, {1: STIFF, 0: SOFT}, amplification=False)
    exact = phase_interaction(
        _stack(fraction=0.5), {1: STIFF, 0: SOFT}, parts={"1": 1, "0": 0}, tol=1e-10
    )
    for axis in ("x", "y"):
        a, b = found.moduli(axis), exact.moduli(axis)
        assert a["sum"] == pytest.approx(b["sum"], rel=1e-6)
        assert a["bonded"] == pytest.approx(b["bonded"], rel=1e-6)
    assert found.moduli("z")["sum"] == 0.0
    assert found.amplification == {}


def test_property_of_homogenize(gyroid, sheet):
    """The property ``phase_interaction`` of homogenize and its entries; the errors."""
    out = homogenize(gyroid, {1: STIFF, 0: SOFT}, properties=["phase_interaction"], tol=1e-6)
    res = out["phase_interaction.periodic"]
    assert all(isinstance(res[name], float) for name in INTERACTION_ENTRIES)
    assert res["E1_gain"] == pytest.approx(sheet.moduli("x")["gain"], rel=1e-3)
    assert res["E2"] == pytest.approx(res["E2_sum"] * (1 + res["E2_gain"] / 100))
    assert res["E1_sum"] == pytest.approx(res["E1_0"] + res["E1_1"])
    with pytest.raises(ValueError, match="two parts"):
        phase_interaction(gyroid, {1: STIFF, 0: VOID})
    with pytest.raises(ValueError, match="parts"):
        phase_interaction(gyroid, {1: STIFF, 0: SOFT}, parts={"wall": 1})
    with pytest.raises(ValueError, match="another name"):
        phase_interaction(gyroid, {1: STIFF, 0: SOFT}, parts={"sum": 1, "b": 0})
    with pytest.raises(ValueError, match="periodic"):
        phase_interaction(gyroid, {1: STIFF, 0: SOFT}, bc="subc")
    with pytest.raises(ValueError, match="physics"):
        phase_interaction(gyroid, {1: STIFF, 0: SOFT}, physics="sound")
