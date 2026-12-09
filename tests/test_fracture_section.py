"""Sections of pixels broken by the phase-field cohesive zone model under displacements
prescribed on sets of their nodes (morphogen.fracture.section): the elastic patch test, the
reactions of the driven sets against the tractions of a homogeneous plate, a notched plate in
tension that breaks at its net section, whatever its regularization length, and the checks of
the drives and motions."""

from __future__ import annotations

import numpy as np
import pytest

from morphogen.fracture.section import SectionFracture, SectionSpecimen, affine_motion

ELASTIC = {"young": 1000.0, "poisson": 0.25}


def _modulus(young: float, poisson: float, plane: str) -> np.ndarray:
    """The plane stiffness (Voigt: xx, yy, xy with the engineering shear strain)."""
    if plane == "strain":
        young, poisson = young / (1.0 - poisson**2), poisson / (1.0 - poisson)
    c = young / (1.0 - poisson**2)
    return c * np.array([[1.0, poisson, 0.0], [poisson, 1.0, 0.0], [0.0, 0.0, 0.5 * (1 - poisson)]])


@pytest.mark.parametrize("plane", ["stress", "strain"])
def test_an_elastic_patch_under_a_uniform_strain_is_exact(plane):
    """Every node of the boundary driven by an affine field: the displacement of the inner
    nodes and the strain of every Gauss point are exact, and the reactions are the tractions
    of the uniform stress: the width times sigma . n on the upper edge (its corners
    included), the height less one pixel on a side without its corners."""
    nx, ny, h = 8, 6, 0.5
    grid = np.zeros((nx + 1, ny + 1), dtype=bool)
    top, bottom, left, right = grid.copy(), grid.copy(), grid.copy(), grid.copy()
    top[:, -1], bottom[:, 0], left[0, 1:-1], right[-1, 1:-1] = True, True, True, True
    spec = SectionSpecimen(np.ones((nx, ny), dtype=int), h, {1: ELASTIC}, length=1.0,
                           drives={"top": top, "bottom": bottom, "left": left, "right": right},
                           origin=(-2.0, -1.5), plane=plane)  # fmt: skip
    a = np.array([[2e-3, 1e-3], [-4e-4, 3e-3]])

    def motion(k, x, y):
        return np.column_stack([a[0, 0] * x + a[0, 1] * y, a[1, 0] * x + a[1, 1] * y]) * k

    u, _, eps = spec._solve(np.zeros(spec.n_d), spec._values(dict.fromkeys(spec.sets, motion), 1))
    ids = spec.node_ids
    x, y = -2.0 + h * (ids // (ny + 1)), -1.5 + h * (ids % (ny + 1))
    exact = np.column_stack([a[0, 0] * x + a[0, 1] * y, a[1, 0] * x + a[1, 1] * y]).ravel()
    assert np.allclose(u, exact, rtol=0.0, atol=1e-12)
    strain = np.array([a[0, 0], a[1, 1], a[0, 1] + a[1, 0]])
    assert np.allclose(eps, strain, rtol=0.0, atol=1e-12)
    result = spec.run(dict.fromkeys(spec.sets, motion), 2)
    stress = 2.0 * _modulus(ELASTIC["young"], ELASTIC["poisson"], plane) @ strain
    width, height = nx * h, ny * h
    assert np.allclose(result.forces["top"][2], width * stress[[2, 1]], rtol=1e-9)
    assert np.allclose(result.forces["bottom"][2], -width * stress[[2, 1]], rtol=1e-9)
    assert np.allclose(result.forces["left"][2], -(height - h) * stress[[0, 2]], rtol=1e-9)
    total = sum(f[2] for f in result.forces.values())
    assert np.allclose(total, 0.0, atol=1e-12 * width * np.abs(stress).max())
    assert result.damage.max() == 0.0 and result.steps == 2


def test_the_reactions_of_a_plate_in_tension_are_the_tractions_of_its_edges():
    """A plate stretched by its upper and lower edges, which follow the uniaxial field of
    plane stress (``affine_motion``): its upper edge carries E eps times its width, the lower
    one the opposite, no moment about their centroids; driven by an arbitrary affine motion
    of one edge, the forces and the moments about one point of the two edges balance."""
    nx, ny, h = 20, 10, 1.0
    young, poisson = ELASTIC["young"], ELASTIC["poisson"]
    edges = {"top": "top", "bottom": "bottom"}
    spec = SectionSpecimen(np.ones((nx, ny), dtype=int), h, {1: ELASTIC}, length=2.0,
                           drives=edges, origin=(-10.0, -5.0))  # fmt: skip
    assert np.allclose(spec.nodes("top")[:, 1], 5.0) and len(spec.nodes("bottom")) == nx + 1
    strains = 1e-3 * np.arange(1, 4)
    motions = {
        edge: affine_motion(np.column_stack([0 * strains, strains * y, -poisson * strains,
                                             0 * strains]))
        for edge, y in (("top", 5.0), ("bottom", -5.0))
    }  # fmt: skip
    result = spec.run(motions, 3)
    assert isinstance(result, SectionFracture)
    assert np.allclose(result.forces["top"][1:, 1], young * strains * nx * h, rtol=1e-9)
    assert np.allclose(result.forces["top"][:, 0], 0.0, atol=1e-9)
    assert np.allclose(result.forces["bottom"], -result.forces["top"], atol=1e-9)
    assert np.allclose(result.moments["top"], 0.0, atol=1e-8)
    assert result.pivots["top"] == pytest.approx((0.0, 5.0))
    point = (3.0, 12.0)
    spec = SectionSpecimen(np.ones((nx, ny), dtype=int), h, {1: ELASTIC}, length=2.0,
                           drives={"top": "top", "bottom": "bottom"}, origin=(-10.0, -5.0),
                           pivots={"top": point, "bottom": point})  # fmt: skip
    shear = affine_motion([[1e-3, 2e-3, 1e-4, 3e-4]])
    result = spec.run({"top": shear, "bottom": np.zeros((1, 2))}, 1)
    assert abs(result.forces["top"][1, 0]) > 1.0 and abs(result.moments["top"][1]) > 1.0
    assert np.allclose(result.forces["top"] + result.forces["bottom"], 0.0, atol=1e-9)
    assert np.allclose(result.moments["top"] + result.moments["bottom"], 0.0, atol=1e-8)


def _notched_plate(pixel: float, width: float = 16.0, notch: float = 4.0, gap: float = 1.0):
    """A square plate with two notches ``gap`` wide at mid-height, ``notch`` deep from each
    side: its pixels and its ligament."""
    n = round(width / pixel)
    centres = (np.arange(n) + 0.5) * pixel
    phases = np.ones((n, n), dtype=int)
    cut = (centres < notch) | (centres > width - notch)
    phases[np.ix_(cut, np.abs(centres - 0.5 * width) < 0.5 * gap)] = 0
    return phases, width - 2.0 * notch


def _tension_peak(length: float) -> tuple[float, float, SectionFracture]:
    """The peak force of the notched plate pulled by its upper edge, the lower one held, its
    net-section force and the result."""
    strength, young = 3.0, 30000.0
    phases, ligament = _notched_plate(0.5)
    solid = {"young": young, "poisson": 0.2, "strength": strength, "toughness": 0.03}
    spec = SectionSpecimen(phases, 0.5, {0: None, 1: solid}, length=length,
                           drives={"top": "top", "bottom": "bottom"}, guard=2.0)  # fmt: skip
    steps, stretch = 24, 3.0 * strength / young * 16.0
    result = spec.run({"top": lambda k, x, y: (0.0, stretch * k / steps),
                       "bottom": np.zeros((steps, 2))}, steps, snapshots=(steps,))  # fmt: skip
    return float(result.forces["top"][:, 1].max()), strength * ligament, result


def test_a_notched_plate_in_tension_breaks_at_its_net_section_whatever_its_length():
    """A plate with two notches pulled apart, its characteristic length E G_c / f_t² twelve
    times its ligament: it breaks at the strength times the ligament, within the bias of the
    pixels (a few %), across the ligament between the notches; doubling the regularization
    length moves the peak by less than 3 %."""
    peak, net, result = _tension_peak(1.0)
    assert 0.98 < peak / net < 1.08
    assert result.forces["top"][-1, 1] < 0.95 * peak  # softened past the peak
    assert np.allclose(result.forces["bottom"], -result.forces["top"], atol=1e-9 * peak)
    largest = float(np.nanmax(result.damage_field))
    crack = result.crack_profile(threshold=0.5 * largest, step=result.steps)
    assert largest > 0.0 and len(crack) >= 16  # across the ligament (8 mm, 17 nodes)
    assert np.all(np.abs(crack[:, 1] - 8.0) <= 1.0)
    assert len(result.cracked(threshold=0.5 * largest, step=result.steps)) >= len(crack)
    assert result.summary()["top_peak_force"] == pytest.approx(peak, rel=1e-6)
    longer, _, _ = _tension_peak(2.0)
    assert abs(longer / peak - 1.0) < 0.03


def test_the_drives_and_the_motions_are_checked():
    """Sets that share nodes, unknown faces, masks of the wrong shape, pivots of no set,
    missing motions, snapshots off the path and affine tables of the wrong shape refused."""
    phases = np.ones((6, 4), dtype=int)
    with pytest.raises(ValueError, match="share nodes"):
        SectionSpecimen(phases, 1.0, {1: ELASTIC}, length=2.0, drives={"a": "top", "b": "left"})
    with pytest.raises(ValueError, match="one of"):
        SectionSpecimen(phases, 1.0, {1: ELASTIC}, length=2.0, drives={"a": "middle"})
    with pytest.raises(ValueError, match="mask"):
        SectionSpecimen(phases, 1.0, {1: ELASTIC}, length=2.0, drives={"a": np.ones((3, 3))})
    with pytest.raises(ValueError, match="pivots"):
        SectionSpecimen(phases, 1.0, {1: ELASTIC}, length=2.0, drives={"a": "top"},
                        pivots={"b": (0.0, 0.0)})  # fmt: skip
    spec = SectionSpecimen(phases, 1.0, {1: ELASTIC}, length=2.0,
                           drives={"top": "top", "bottom": "bottom"})  # fmt: skip
    with pytest.raises(ValueError, match="none for"):
        spec.run({"top": np.zeros((1, 2))}, 1)
    with pytest.raises(ValueError, match="snapshots"):
        spec.run({"top": np.zeros((1, 2)), "bottom": np.zeros((1, 2))}, 1, snapshots=(2,))
    with pytest.raises(ValueError, match="parameters"):
        affine_motion(np.zeros((3, 3)))
    result = spec.run({"top": np.zeros((1, 2)), "bottom": np.zeros((1, 2))}, 1)
    with pytest.raises(KeyError, match="not kept"):
        result.cracked(step=1)
    assert result.crack_profile().shape == (0, 2)
