"""Guaranteed bounds of the effective conductivity (morphogen.homogenization.guaranteed): the
trilinear temperatures and the divergence-free fluxes of Raviart and Thomas, each integrated
exactly on the voxels, bound the effective tensor in the order of Loewner whatever the grid
and the convergence; the inner and outer media bound a finer medium from a coarser grid."""

import json

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization import (
    VOID,
    Material,
    conductivity_bounds,
    conductivity_tensor,
    guaranteed_conductivity,
    inner_outer,
    make_problem,
)
from morphogen.homogenization import guaranteed as gt
from morphogen.image import VoxelImage


def below(a, b, rtol=0.0):
    """``a <= b`` in the order of Loewner, within ``rtol`` times the largest eigenvalue of b."""
    scale = max(float(np.abs(np.linalg.eigvalsh(b)).max()), 1e-300)
    return float(np.linalg.eigvalsh(b - a)[0]) >= -rtol * scale


def two_phases(shape, fraction, seed):
    return np.random.default_rng(seed).random(shape) < fraction


def layered(k_layers, n, axis):
    """A laminate of layers normal to ``axis``, one voxel thick, conductivities ``k_layers``
    (scalars or tensors), repeated over ``n`` voxels across."""
    k = np.asarray(k_layers, dtype=float)
    shape = [n, n, n]
    shape[axis] = len(k)
    out = np.moveaxis(np.broadcast_to(k, (n, n, *k.shape)), 2, axis)
    return np.ascontiguousarray(out.reshape(*shape, *k.shape[1:]))


def laminate(tensors, axis):
    """The exact effective tensor of equal layers normal to ``axis``: the gradient jumps along
    the normal so that the normal flux is continuous."""
    t = np.asarray(tensors, dtype=float)
    out = np.zeros((3, 3))
    for j in range(3):
        g = np.eye(3)[j]
        kg = t @ g
        c = np.mean(kg[:, axis] / t[:, axis, axis]) / np.mean(1.0 / t[:, axis, axis])
        jump = (c - kg[:, axis]) / t[:, axis, axis]
        grads = g + jump[:, None] * np.eye(3)[axis]
        out[:, j] = np.mean(np.einsum("lij,lj->li", t, grads), axis=0)
    return out


def test_the_discrete_operators():
    rng = np.random.default_rng(0)
    n1, n2, n3 = 4, 3, 5
    h = np.array([1.0, 1.3, 0.7])
    a = rng.standard_normal((2, 3, n1, n2, n3))
    f = rng.standard_normal((2, 3, n1, n2, n3))
    q = np.empty_like(a)
    gt._curl(n1, n2, n3, h, a, q, True)
    back = np.empty_like(f)
    gt._curl_transpose(n1, n2, n3, h, f, back, True)
    assert np.sum(q * f) == pytest.approx(np.sum(a * back), rel=1e-12)
    # on threads or on the calling thread, the same to the bit
    alone, back_alone = np.empty_like(a), np.empty_like(f)
    gt._curl(n1, n2, n3, h, a, alone, False)
    gt._curl_transpose(n1, n2, n3, h, f, back_alone, False)
    assert np.array_equal(q, alone) and np.array_equal(back, back_alone)
    # the curl of any edge field is free of divergence and of mean zero
    div = sum((np.roll(q[:, d], -1, axis=1 + d) - q[:, d]) / h[d] for d in range(3))
    assert np.abs(div).max() < 1e-13 and np.abs(q.mean(axis=(2, 3, 4))).max() < 1e-14
    # the complementary energy of a Raviart-Thomas flux in a voxel, against the 2 x 2 x 2
    # Gauss points (exact: the integrand is quadratic in each coordinate)
    k = rng.standard_normal((3, 3))
    r = np.linalg.inv(k @ k.T + np.eye(3))
    m, p = rng.standard_normal(3), rng.standard_normal(3)
    t = 0.5 + np.array([-0.5, 0.5]) / np.sqrt(3.0)
    x = np.meshgrid(t, t, t, indexing="ij")
    flux = np.stack([m[d] * (1 - x[d]) + p[d] * x[d] for d in range(3)])
    quadrature = np.einsum("a...,ab,b...->...", flux, r, flux).mean()
    faces = np.zeros((1, 3, 2, 2, 2))  # one voxel of the cell of 2 x 2 x 2, the others void
    for d in range(3):
        index = [0, d, 0, 0, 0]
        faces[tuple(index)] = m[d]
        index[2 + d] = 1
        faces[tuple(index)] = p[d]
    group = np.array([0, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    rtab = np.ascontiguousarray(np.stack([r, np.zeros((3, 3))]))
    for threads in (True, False):
        exact = gt._rt0_gram(2, 2, 2, 1.0, group, rtab, faces, np.zeros((1, 3)), np.ones((1, 1)),
                             threads)  # fmt: skip
        assert exact[0, 0] == pytest.approx(quadrature, rel=1e-12)


def test_the_dual_minimum_is_that_of_a_direct_solve():
    """The conjugate gradients on the singular curl-curl system (its kernel: the gradients
    and the constants, N + 2 dimensions) find the minimum of a direct least-squares solve."""
    n1, n2, n3 = 3, 4, 3
    nn = n1 * n2 * n3
    k = np.where(two_phases((n1, n2, n3), 0.5, 3), 10.0, 1.0)
    medium = gt._field_medium(k, None)
    rtab = np.ascontiguousarray(np.linalg.inv(medium.table))
    h = np.ones(3)

    def operator(v):
        a = v.reshape(1, 3, n1, n2, n3)
        q, f, out = np.empty_like(a), np.empty_like(a), np.empty_like(a)
        gt._curl(n1, n2, n3, h, a, q, False)
        gt._rt0_mass(n1, n2, n3, 1.0, medium.group, rtab, True, q, f, False)
        gt._curl_transpose(n1, n2, n3, h, f, out, False)
        return out.ravel()

    matrix = np.array([operator(e) for e in np.eye(3 * nn)]).T
    assert np.linalg.matrix_rank(matrix) == 3 * nn - (nn + 2)
    unit = np.zeros((3, 3, n1, n2, n3))
    for d in range(3):
        unit[d, d] = 1.0
    f0, rhs = np.empty_like(unit), np.empty_like(unit)
    gt._rt0_mass(n1, n2, n3, 1.0, medium.group, rtab, True, unit, f0, True)
    gt._curl_transpose(n1, n2, n3, h, f0, rhs, True)
    a = np.linalg.lstsq(matrix, -rhs.reshape(3, -1).T, rcond=None)[0].T
    z = np.empty_like(unit)
    gt._curl(n1, n2, n3, h, np.ascontiguousarray(a.reshape(unit.shape)), z, True)
    direct = gt._rt0_gram(n1, n2, n3, 1.0, medium.group, rtab, z, np.eye(3), np.eye(3), True)
    direct /= nn
    out = conductivity_bounds(k, tol=1e-14)
    assert np.allclose(out.dual_energy, direct, rtol=1e-9, atol=1e-12)


def test_on_threads_or_on_the_calling_thread_the_same_bounds(monkeypatch):
    """The kernels run on threads, or on the calling thread alone where other processes
    keep the cores busy: the same bounds to the bit."""
    k = np.where(two_phases((8, 8, 8), 0.4, 8), 30.0, 1.0)
    out = {}
    for threads in (True, False):
        monkeypatch.setattr(gt, "_threads", lambda t=threads: t)
        monkeypatch.setattr(gt, "_paced", lambda run, t=threads: lambda x: run(x, threads=t))
        out[threads] = conductivity_bounds(k, maxiter=4)  # (crowded cores: slow on threads)
    assert np.array_equal(out[True].lower, out[False].lower)
    assert np.array_equal(out[True].upper, out[False].upper)


def test_homogeneous_media_are_exact():
    out = conductivity_bounds(np.full((5, 4, 3), 2.5), spacing=(1.0, 2.0, 0.5))
    assert np.allclose(out.lower, 2.5 * np.eye(3), atol=1e-10)
    assert np.allclose(out.upper, 2.5 * np.eye(3), atol=1e-10)
    tensor = np.array([[3.0, 0.4, -0.2], [0.4, 2.0, 0.3], [-0.2, 0.3, 1.0]])
    out = conductivity_bounds(np.broadcast_to(tensor, (6, 5, 4, 3, 3)))
    assert np.allclose(out.lower, tensor, atol=1e-10)
    assert np.allclose(out.upper, tensor, atol=1e-10)
    assert out.iterations == {"primal": (0, 0, 0), "dual": (0, 0, 0)} and out.gap < 1e-12


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_laminates_are_exact(axis):
    """Layers that are voxels: the temperature is piecewise linear across them, the flux
    piecewise constant, both in the spaces of the voxels."""
    k = np.array([1.0, 1.0, 10.0, 1.0, 10.0, 10.0, 10.0, 4.0])
    out = conductivity_bounds(layered(k, 6, axis), spacing=(1.0, 0.5, 2.0), tol=1e-12)
    exact = np.full(3, k.mean())
    exact[axis] = 1.0 / np.mean(1.0 / k)
    assert np.allclose(out.lower, np.diag(exact), rtol=1e-9, atol=1e-9)
    assert np.allclose(out.upper, np.diag(exact), rtol=1e-9, atol=1e-9)
    # anisotropic layers, off the axes of the voxels
    rng = np.random.default_rng(axis)
    tensors = []
    for _ in range(5):
        b = rng.standard_normal((3, 3))
        tensors.append(b @ b.T + 0.5 * np.eye(3))
    out = conductivity_bounds(layered(tensors, 4, axis), tol=1e-12)
    exact = laminate(tensors, axis)
    assert np.allclose(out.lower, exact, rtol=1e-8, atol=1e-8)
    assert np.allclose(out.upper, exact, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("contrast", [10.0, 100.0])
def test_random_media_between_the_bounds_of_wiener_and_about_the_fft_solver(contrast):
    phases = two_phases((12, 12, 12), 0.4, 1).astype(np.uint8)
    spacing = (1.0, 1.0, 1.5)
    out = conductivity_bounds(np.where(phases == 1, contrast, 1.0), spacing, tol=1e-10)
    f = phases.mean()
    voigt = (1 - f) + f * contrast
    reuss = 1.0 / ((1 - f) + f / contrast)
    assert np.allclose(out.voigt, voigt * np.eye(3)) and np.allclose(out.reuss, reuss * np.eye(3))
    assert below(out.reuss, out.lower) and below(out.lower, out.upper)
    assert below(out.upper, out.voigt) and out.converged
    assert 0.0 < out.gap < 1.0
    # the FFT solver of the package solves the same trilinear voxels: its tensor is the
    # upper bound, to the tolerance of the iterations
    image = VoxelImage(phases, spacing=spacing, periodic=True)
    materials = {0: Material(conductivity=1.0), 1: Material(conductivity=contrast)}
    fft, _ = conductivity_tensor(make_problem(image, materials, "thermal", tol=1e-10))
    assert out.contains(fft, rtol=1e-7)
    assert np.allclose(out.upper, fft, rtol=1e-6, atol=1e-6 * contrast)
    assert json.loads(json.dumps(out.to_dict()))["gap"] == pytest.approx(out.gap)


def test_anisotropic_phases_and_the_fft_solver():
    phases = two_phases((10, 10, 10), 0.5, 2).astype(np.uint8)
    rng = np.random.default_rng(5)
    b = rng.standard_normal((3, 3))
    crystal = b @ b.T + np.eye(3)
    materials = {0: Material(conductivity=1.0), 1: Material.anisotropic(conductivity=crystal)}
    out = guaranteed_conductivity(VoxelImage(phases, periodic=True), materials, tol=1e-10)
    fft, _ = conductivity_tensor(make_problem(VoxelImage(phases), materials, "thermal",
                                              tol=1e-10))  # fmt: skip
    assert out.contains(fft, rtol=1e-7) and below(out.lower, out.upper)
    assert np.allclose(out.upper, fft, rtol=1e-6, atol=1e-6)


def test_refined_voxels_tighten_the_bounds():
    """The same medium on voxels split in 2 x 2 x 2: the trilinear, edge and face spaces
    nest, so that the upper bound decreases, the lower one increases and the gap shrinks."""
    k = np.where(two_phases((8, 8, 8), 0.4, 4), 20.0, 1.0)
    coarse = conductivity_bounds(k, tol=1e-10)
    fine = conductivity_bounds(k, refine=2, tol=1e-10)
    assert fine.shape == (16, 16, 16) and fine.spacing == (0.5, 0.5, 0.5)
    assert below(fine.upper, coarse.upper, 1e-8) and below(coarse.lower, fine.lower, 1e-8)
    assert fine.gap < 0.75 * coarse.gap
    repeated = k.repeat(2, axis=0).repeat(2, axis=1).repeat(2, axis=2)
    explicit = conductivity_bounds(repeated, 0.5, tol=1e-10)
    assert np.allclose(explicit.upper, fine.upper) and np.allclose(explicit.lower, fine.lower)


def test_the_checkerboard_of_keller_and_dykhne():
    """Columns along z over a checkerboard of the plane: the effective conductivity in the
    plane is the geometric mean (Keller 1964; Dykhne 1971), exact for the voxels that draw
    the squares: within the bounds on every grid, which close on it as the grid refines;
    along the columns, the arithmetic mean, exact."""
    k1, k2 = 1.0, 10.0
    gaps = []
    for m in (2, 4, 8):
        i = np.arange(2 * m)
        board = (i[:, None] // m + i[None, :] // m) % 2 == 1
        out = conductivity_bounds(np.where(board, k2, k1)[:, :, None], tol=1e-12)
        exact = np.diag([np.sqrt(k1 * k2), np.sqrt(k1 * k2), (k1 + k2) / 2])
        assert out.contains(exact, rtol=1e-12)
        assert out.lower[2, 2] == pytest.approx((k1 + k2) / 2, rel=1e-12)
        assert out.upper[2, 2] == pytest.approx((k1 + k2) / 2, rel=1e-12)
        gaps.append(out.upper[0, 0] - out.lower[0, 0])
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 0.2 * np.sqrt(k1 * k2)


def test_unconverged_bounds_bracket_the_converged_ones():
    k = np.where(two_phases((10, 10, 10), 0.4, 6), 50.0, 1.0)
    converged = conductivity_bounds(k, tol=1e-12)
    for maxiter in (1, 3):
        loose = conductivity_bounds(k, maxiter=maxiter)
        assert not loose.converged
        assert below(loose.lower, converged.lower, 1e-10)
        assert below(converged.upper, loose.upper, 1e-10)
        assert below(loose.reuss, loose.lower) and below(loose.upper, loose.voigt)
    wiener = conductivity_bounds(k, maxiter=0)
    assert np.allclose(wiener.lower, wiener.reuss) and np.allclose(wiener.upper, wiener.voigt)
    only = conductivity_bounds(k, side="lower")
    assert np.allclose(only.lower, converged.lower, rtol=1e-6) and only.converged
    assert np.allclose(only.upper, only.voigt) and only.iterations["primal"] == (0, 0, 0)


def sphere(n, radius):
    x = np.arange(n) + 0.5 - n / 2
    r2 = x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2
    return (r2 < radius**2).astype(np.uint8)


def test_inner_and_outer_media_bound_the_fine_medium():
    """lower(inner) <= the bounds of the fine medium <= upper(outer): K_in <= K <= K_out
    pointwise, and the coarse spaces nest in the fine ones."""
    for phases, contrast in ((sphere(16, 5.3), 10.0), (two_phases((16,) * 3, 0.3, 7), 0.1)):
        phases = phases.astype(np.uint8)
        k = {0: 1.0, 1: contrast}
        fine = guaranteed_conductivity(phases, k, tol=1e-10)
        for factor in (2, 4):
            inner, outer = inner_outer(phases, k, factor)
            blocks = np.where(phases == 1, contrast, 1.0).reshape(
                16 // factor, factor, 16 // factor, factor, 16 // factor, factor
            )
            assert np.array_equal(inner, blocks.min(axis=(1, 3, 5)))
            assert np.array_equal(outer, blocks.max(axis=(1, 3, 5)))
            coarse = guaranteed_conductivity(phases, k, factor=factor, tol=1e-10)
            assert coarse.factor == factor and coarse.shape == (16 // factor,) * 3
            assert below(coarse.lower, fine.lower, 1e-8) and below(fine.upper, coarse.upper, 1e-8)
            low = conductivity_bounds(inner, factor, tol=1e-10)
            high = conductivity_bounds(outer, factor, tol=1e-10)
            assert np.allclose(coarse.lower, low.lower) and np.allclose(coarse.upper, high.upper)


def sangani_acrivos(fraction, ratio):
    """The conductivity of a simple cubic array of spheres of conductivity ``ratio`` in a
    matrix of unit conductivity (Sangani & Acrivos 1983, Proc. R. Soc. A 386, 263; as in
    tests/test_curved.py)."""
    c1, c2, c3, c4, c5, c6 = 1.3047, 0.4054, 0.0723, 0.2305, 0.1526, 0.0105
    l1, l2, l3, l4, l5 = ((ratio - 1.0) / (ratio + s) for s in (2.0, 4 / 3, 6 / 5, 8 / 7, 10 / 9))
    c = fraction
    series = (
        c1 * l2 * c ** (10 / 3) * (1.0 + c4 * l3 * c ** (11 / 3)) / (1.0 - c2 * l2 * c ** (7 / 3))
        + c3 * l3 * c ** (14 / 3)
        + c5 * l4 * c**6
        + c6 * l5 * c ** (22 / 3)
    )
    return 1.0 - 3.0 * c / (-1.0 / l1 + c + series)


def exact_media(n, radius, ratio):
    """The inner and outer media of the continuous sphere of conductivity ``ratio`` and
    radius ``radius`` centred in the unit cell of a unit matrix, on n³ voxels: each voxel
    classified exactly by its nearest and farthest points from the centre."""
    lo = np.arange(n) / n - 0.5
    hi = lo + 1.0 / n
    near = np.where(lo > 0, lo, np.where(hi < 0, -hi, 0.0)) ** 2
    far = np.maximum(lo**2, hi**2)
    near = near[:, None, None] + near[None, :, None] + near[None, None, :]
    far = far[:, None, None] + far[None, :, None] + far[None, None, :]
    inside, cut = far <= radius**2, (near < radius**2) & (far > radius**2)
    inner = np.where(inside, ratio, np.where(cut, min(ratio, 1.0), 1.0))
    outer = np.where(inside, ratio, np.where(cut, max(ratio, 1.0), 1.0))
    return inner, outer


@pytest.mark.parametrize("ratio", [10.0, 0.1])
def test_a_cubic_array_of_spheres_between_the_bounds_of_its_true_geometry(ratio):
    """The voxels classified exactly against a sphere (those it cuts take the smaller
    conductivity in the inner medium, the larger in the outer one) bound the continuous
    array: the series of Sangani and Acrivos lies between the bounds, which close on it as
    the grid refines (the inner and outer media of a finer grid nest in those of a coarser)."""
    radius = 0.4  # spheres filling 27 % of the volume
    reference = sangani_acrivos(4.0 / 3.0 * np.pi * radius**3, ratio) * np.eye(3)
    bounds = []
    for n in (8, 16):
        inner, outer = exact_media(n, radius, ratio)
        lower = conductivity_bounds(inner, 1.0 / n, side="lower").lower
        upper = conductivity_bounds(outer, 1.0 / n, side="upper").upper
        assert below(lower, reference) and below(reference, upper)
        bounds.append((lower, upper))
    (low8, up8), (low16, up16) = bounds
    assert below(low8, low16, 1e-8) and below(up16, up8, 1e-8)
    assert up16[0, 0] - low16[0, 0] < 0.5 * (up8[0, 0] - low8[0, 0])


def test_inner_and_outer_media_of_anisotropic_phases():
    phases = sphere(8, 2.6)
    crystal = np.diag([1.0, 2.0, 4.0])
    inner, outer = inner_outer(phases, {0: crystal, 1: 30.0}, 2)
    assert inner.shape == outer.shape == (4, 4, 4, 3, 3)
    # a voxel of one phase keeps its tensor, one of both takes the extreme principal value
    assert np.array_equal(inner[0, 0, 0], crystal) and np.array_equal(outer[0, 0, 0], crystal)
    blocks = phases.reshape(4, 2, 4, 2, 4, 2)
    mixed = blocks.min(axis=(1, 3, 5)) != blocks.max(axis=(1, 3, 5))
    assert mixed.any() and np.array_equal(outer[1, 1, 1], 30.0 * np.eye(3))
    assert np.allclose(inner[mixed], np.eye(3)) and np.allclose(outer[mixed], 30.0 * np.eye(3))


def test_guaranteed_conductivity_of_a_model_and_its_materials():
    """A realization sampled at factor³ points per voxel gives the bounds of its fine image;
    a void leaves the upper bound alone (the lower one is zero)."""
    model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.2)
    micro = model.generate(mg.Domain.cube(4.0, periodic=True), seed=2)
    materials = {0: Material(conductivity=1.0, electrical_conductivity=2.0),
                 1: Material(conductivity=8.0, electrical_conductivity=0.5)}  # fmt: skip
    out = guaranteed_conductivity(micro, materials, shape=6, factor=2)
    image = micro.voxelize(shape=12)
    same = guaranteed_conductivity(image, materials, factor=2)
    assert out.shape == (6, 6, 6) and out.spacing == pytest.approx((4.0 / 6,) * 3)
    assert np.allclose(out.lower, same.lower) and np.allclose(out.upper, same.upper)
    assert below(out.lower, out.upper)
    electrical = guaranteed_conductivity(image, materials, physics="electrical")
    assert below(electrical.reuss, electrical.lower) and below(electrical.upper, electrical.voigt)
    assert electrical.voigt[0, 0] == pytest.approx(2.0 + (0.5 - 2.0) * image.data.mean())
    voids = guaranteed_conductivity(layered([1, 1, 0, 0, 0], 3, 0).astype(np.uint8),
                                    {0: Material(conductivity=2.0), 1: VOID})  # fmt: skip
    assert np.array_equal(voids.lower, np.zeros((3, 3))) and voids.gap == 1.0
    assert np.allclose(voids.upper, np.diag([0.0, 1.2, 1.2]), atol=1e-9)
    assert np.isinf(voids.energies["dual"]).all() and voids.to_dict()["dual_energy"][0][0] is None
    assert voids.energies["primal"] is voids.upper


def test_wrong_inputs():
    with pytest.raises(ValueError, match="guaranteed_conductivity"):
        conductivity_bounds(VoxelImage(np.zeros((4, 4, 4), dtype=np.uint8)))
    with pytest.raises(ValueError, match="non-negative"):
        conductivity_bounds(-np.ones((4, 4, 4)))
    with pytest.raises(ValueError, match="symmetric"):
        conductivity_bounds(np.broadcast_to(np.triu(np.ones((3, 3))), (2, 2, 2, 3, 3)))
    with pytest.raises(ValueError, match="side"):
        conductivity_bounds(np.ones((4, 4, 4)), side="middle")
    with pytest.raises(ValueError, match="refine"):
        conductivity_bounds(np.ones((4, 4, 4)), refine=0)
    with pytest.raises(ValueError, match="multiples"):
        inner_outer(np.zeros((6, 6, 6), dtype=np.uint8), {0: 1.0}, 4)
    with pytest.raises(ValueError, match="phase 1"):
        guaranteed_conductivity(np.eye(4, dtype=np.uint8)[:, :, None].repeat(4, 2), {0: 1.0})
