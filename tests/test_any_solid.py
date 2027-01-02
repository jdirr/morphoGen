"""The stiffness of porous architectures for any solid: the exact law of the plane against
solutions for each solid, and the bounds in space against solutions between them."""

import numpy as np
import pytest

from morphogen.homogenization import (
    AnySolid,
    Material,
    any_solid,
    change_solid,
    pixel_conductivity,
    pixel_moduli,
    pixel_stiffness,
    plane_constants,
    prism_stiffness,
)
from morphogen.homogenization.fft import FFTElasticProblem
from morphogen.image import VoxelImage


def isotropic(young, nu):
    s = np.zeros((6, 6))
    s[:3, :3] = -nu
    s[range(6), range(6)] = 1.0, 1.0, 1.0, *[2 * (1 + nu)] * 3
    return np.linalg.inv(s / young)


def gyroid(n=16, half=0.5):
    x = (np.arange(n) + 0.5) / n * 2 * np.pi
    x, y, z = np.meshgrid(x, x, x, indexing="ij")
    level = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
    return np.abs(level) < half


def solved(image, nu, tol=1e-8):
    """The stiffness by its six solutions, for a solid of modulus 1."""
    problem = FFTElasticProblem(
        VoxelImage(np.asarray(image, dtype=np.uint8), periodic=True),
        {1: Material(young=1.0, poisson=nu), 0: Material(void=True)},
        tol=tol,
        maxiter=5000,
    )
    return problem.pressure_products()[0]


# -- in the plane ----------------------------------------------------------------------------


def test_change_of_solid_in_the_plane():
    """Superelements of high degree, which the corners alone slow down, solved for each solid and
    moved from one: the same to the error of the mesh; exactly the same Young's moduli."""
    quadrant = "110/011/001"
    base = None
    for nu in (0.0, 0.3, 0.45, -0.5):
        m = pixel_moduli(quadrant, nu, degree=20)
        s = np.array([[1, -m["nu12"][0], 0], [0, m["E1"][0] / m["E2"][0], 0], [0, 0, 0]])
        s = (s + np.triu(s, 1).T) / m["E1"][0]
        s[2, 2] = 1 / m["G12"][0]
        c = np.linalg.inv(s)
        if base is None:
            base = c
            continue
        moved = change_solid(base, (1.0, 0.0), (1.0, nu))
        assert moved == pytest.approx(c, rel=2e-3)
        back = np.linalg.inv(moved)
        assert [back[0, 0], back[1, 1]] == pytest.approx(
            [np.linalg.inv(base)[0, 0], np.linalg.inv(base)[1, 1]], rel=1e-12
        )


def test_change_of_solid_forms():
    """Materials or pairs, arrays of solids against stacks of cells, from one plane to the
    other, and the solid itself."""
    solid = np.linalg.inv([[1, -0.3, 0], [-0.3, 1, 0], [0, 0, 2.6]])
    young, nu = np.array([[3.0], [70.0]]), np.array([[0.2], [0.33]])
    stack = np.stack([solid, 0.5 * solid, 0.1 * solid])
    out = change_solid(stack, Material(young=1.0, poisson=0.3), (young, nu))
    assert out.shape == (2, 3, 3, 3)
    for k in range(2):
        e, v = float(young[k, 0]), float(nu[k, 0])
        exact = np.linalg.inv(np.array([[1, -v, 0], [-v, 1, 0], [0, 0, 2 * (1 + v)]]) / e)
        assert out[k, 0] == pytest.approx(exact)
    cells = pixel_stiffness(np.pad(np.ones((3, 3), int), ((0, 3), (0, 0))), extrapolate=False)
    strain = pixel_stiffness(np.pad(np.ones((3, 3), int), ((0, 3), (0, 0))), plane="strain",
                             extrapolate=False)  # fmt: skip
    assert cells.shape == strain.shape == (1, 3, 3)
    dense = change_solid(solid, (1.0, 0.3), (1.0, 0.3), plane=("stress", "strain"))
    assert dense[0, 0] == pytest.approx(isotropic(1.0, 0.3)[0, 0])
    e, v = plane_constants(1.0, 0.5, "strain")
    assert (e, v) == pytest.approx((4 / 3, 1.0))
    for bad, words in (
        ({"solid": (1.0, 0.7)}, "poisson"),
        ({"solid": (-1.0, 0.3)}, "positive"),
        ({"new": "steel"}, "solid"),
        ({"new": [(1.0, 0.3), (2.0, 0.3)]}, "one solid for each"),
        ({"stiffness": np.eye(6)}, "3 x 3"),
        ({"plane": "both"}, "plane"),
    ):
        with pytest.raises(ValueError, match=words):
            change_solid(**{"stiffness": solid, "solid": (1.0, 0.3), "new": (1.0, 0.2), **bad})


def test_two_solids_by_one_shift():
    """Cells of two solids: the move holds when both compliances change by one shift, and is
    refused otherwise."""
    cell = np.zeros((12, 12), dtype=int)
    cell[2:10, 2:10], cell[4:8, 4:8] = 1, 2
    cell[:, 5:7], cell[5:7, :] = 2, 2
    first = [Material(young=1.0, poisson=0.1), Material(young=3.0, poisson=0.3)]
    last = [(2.0, 0.15), (6.0, 0.45)]
    found = [
        pixel_stiffness(cell, {1: Material(young=a[0], poisson=a[1]),
                               2: Material(young=b[0], poisson=b[1])}, refine=4)[0]
        for a, b in (((1.0, 0.1), (3.0, 0.3)), last)
    ]  # fmt: skip
    assert change_solid(found[0], first, last) == pytest.approx(found[1], rel=1e-9)
    with pytest.raises(ValueError, match="one factor"):
        change_solid(found[0], first, [(2.0, 0.15), (6.0, 0.4)])


def test_prism():
    """The whole stiffness of a prismatic cell from its plane and its conductivity, against the
    solver in space; that of the full solid."""
    solid = Material(young=2.0, poisson=0.0)
    dense = pixel_stiffness(np.ones((2, 2), int), {1: Material(young=2.0, poisson=0.3)})
    full = prism_stiffness(dense, np.eye(2), 1.0, (2.0, 0.3), plane="stress")
    assert full == pytest.approx(isotropic(2.0, 0.3)[None], abs=1e-7)
    rng = np.random.default_rng(3)
    k = np.fft.fftfreq(16) * 16
    field = np.fft.ifft2(np.fft.fft2(rng.normal(size=(16, 16)))
                         * np.exp(-(np.hypot(k[:, None], k) / 2.5) ** 2)).real  # fmt: skip
    cell = field > np.quantile(field, 0.35)
    flat = pixel_stiffness(cell, {1: solid}, plane="strain", extrapolate=False)
    shear = pixel_conductivity(cell, extrapolate=False)
    c = prism_stiffness(flat, shear, cell.mean(), solid)[0]
    assert c == pytest.approx(2.0 * solved(cell[:, :, None], 0.0), abs=2e-5)
    # another solid, in the order of the quadratic forms below the mesh that locks a little
    fine = np.repeat(np.repeat(cell, 4, axis=0), 4, axis=1)
    flat = pixel_stiffness(fine, {1: Material(young=1.0, poisson=0.3)}, extrapolate=False)
    shear = pixel_conductivity(fine, extrapolate=False)
    c = prism_stiffness(flat, shear, cell.mean(), (1.0, 0.3), plane="stress")[0]
    assert c == pytest.approx(solved(fine[:, :, None], 0.3, 1e-7), rel=5e-3, abs=2e-4)
    with pytest.raises(ValueError, match="fraction"):
        prism_stiffness(flat, shear, 1.5, (1.0, 0.3))


# -- in space --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sheets():
    return any_solid(gyroid(), tol=1e-8)


def order(low, high):
    """The extreme eigenvalues of ``high`` against ``low``, less 1."""
    root = np.linalg.inv(np.linalg.cholesky(low))
    w = np.linalg.eigvalsh(root @ high @ root.T)
    return w[0] - 1, w[-1] - 1


def test_bounds_in_space(sheets):
    """Solutions between the two ratios and beyond them are between the bounds; the estimate is
    within 0.3 % of them from 0 to 0.4."""
    for nu in (-0.3, 0.1, 0.25, 0.45):
        c = solved(gyroid(), nu)
        low, high = sheets.bounds(1.0, nu)
        assert order(low, c)[0] > -1e-6 and order(c, high)[0] > -1e-6
        assert np.array_equal(sheets.of(1.0, nu), low)
        assert order(low, c)[1] <= sheets.gap(nu) + 1e-9
        if 0 < nu < 0.4:
            assert order(low, c)[1] < 3e-3 and sheets.gap(nu) < 0.012
    assert sheets.of(Material(young=210.0, poisson=0.4)) == pytest.approx(
        210.0 * sheets.stiffness[1], rel=1e-9
    )
    many = sheets.of(np.array([1.0, 2.0]), np.array([0.1, 0.3]))
    assert many[1] == pytest.approx(2 * sheets.of(1.0, 0.3))


def test_bounds_without_the_pressures(sheets):
    bare = AnySolid(sheets.poisson, sheets.stiffness)
    c = solved(gyroid(), 0.25)
    low, high = bare.bounds(1.0, 0.25)
    assert order(low, c)[0] > 0 and order(c, high)[0] > 0
    assert order(c, bare.of(1.0, 0.25))[1] < 0.025
    with pytest.raises(ValueError, match="those of the two solutions"):
        bare.of(1.0, 0.45)


def test_slopes(sheets):
    """The products of the pressures are the derivative of the stiffness with the bulk modulus."""
    nu, step = 0.0, 1e-3
    shear, bulk = 0.5 / (1 + nu), 1 / (3 * (1 - 2 * nu))
    values = []
    for k in (bulk - step, bulk + step):
        young = 9 * k * shear / (3 * k + shear)
        values.append(young * solved(gyroid(), (3 * k - 2 * shear) / (2 * (3 * k + shear))))
    slope = (values[1] - values[0]) / (2 * step)
    assert sheets.pressures[0] / bulk**2 == pytest.approx(slope, abs=2e-4 * np.abs(slope).max())


def test_solid_without_pores():
    full = any_solid(np.ones((4, 4, 4), dtype=int))
    for nu in (-0.5, 0.2, 0.48):
        for bound in full.bounds(3.0, nu):
            assert bound == pytest.approx(isotropic(3.0, nu), rel=1e-9, abs=1e-10)
    assert full.fraction == 1.0


def test_refusals(sheets):
    for bad, words in (
        ({"poisson": (0.4, 0.0)}, "increasing"),
        ({"stiffness": np.zeros((2, 6, 6))}, "positive definite"),
        ({"stiffness": np.eye(6)}, "two finite matrices"),
        ({"pressures": np.eye(3)}, "two finite matrices"),
    ):
        with pytest.raises(ValueError, match=words):
            AnySolid(**{"poisson": (0.0, 0.4), "stiffness": sheets.stiffness, **bad})
    with pytest.raises(ValueError, match="poisson"):
        sheets.of(1.0, 0.5)
    with pytest.raises(ValueError, match="no voxel"):
        any_solid(np.zeros((3, 3, 3)))
