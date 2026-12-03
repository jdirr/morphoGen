"""Small-angle scattering (morphogen.analysis.scattering): the invariant exact on the
voxels, Porod's law against the specific surface of Boolean models, the T parameter of
randomly coloured Voronoi cells independent of the volume fraction (Fratzl 1994),
the detector pattern of aligned fibres, windowed images that are not periodic."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.analysis import measure
from morphogen.analysis.scattering import scattering
from morphogen.image import VoxelImage


def mosaic(phi: float, seed: int = 1, n: int = 120, periodic: bool = True):
    model = mg.models.Voronoi(intensity=0.5, phase_fractions=(1.0 - phi, phi))
    domain = mg.Domain.cube(12.0, periodic=periodic)
    surface = model.theory(domain)["boundary_surface_density"]  # of all the cell walls
    return model.generate(domain, seed=seed).voxelize(shape=n), surface


def test_invariant_exact_and_its_integral():
    """Parseval: the invariant is contrast^2 phi (1 - phi) on the voxels, and the integral
    of q^2 I(q) over the shells 2 pi^2 times it."""
    img, _ = mosaic(0.3, n=64)
    s = scattering(img, contrast=2.0)
    phi = float(np.mean(img.data == 1))
    assert s.volume_fraction == pytest.approx(phi)
    assert s.invariant == pytest.approx(4.0 * phi * (1.0 - phi), rel=1e-10)
    # the shells stop at the Nyquist wavenumber of the axes: a few % short on 64 voxels
    assert s.integral() == pytest.approx(2.0 * math.pi**2 * s.invariant, rel=0.06)
    assert np.all(np.diff(s.q) > 0) and np.all(s.intensity >= 0)


@pytest.mark.parametrize("phi", [0.3, 0.5])
def test_T_of_coloured_cells_does_not_depend_on_the_fraction(phi):
    """The walls between cells of different colours, 2 phi (1 - phi) of all the walls:
    T = 4 phi (1 - phi) / S = 2 / S_cells whatever phi (Fratzl 1994), and Porod's
    constant gives that surface."""
    img, walls = mosaic(phi)
    s = scattering(img)
    expected = 2.0 * s.volume_fraction * (1.0 - s.volume_fraction) * walls
    assert s.porod_surface == pytest.approx(expected, rel=0.02)
    assert s.T == pytest.approx(2.0 / walls, rel=0.02)
    assert s.T_surface == pytest.approx(2.0 / walls, rel=0.05)  # Crofton, a few % low in S


def test_porod_law_of_polydisperse_spheres():
    """q^4 I(q) on a plateau at 2 pi S (the oscillations of monodisperse spheres averaged
    out): S that of the realization (Crofton), and of the Boolean model."""
    model = mg.models.BooleanSpheres(
        radius={"type": "lognormal", "mean": 1.0, "std": 0.3}, volume_fraction=0.2
    )
    img = model.generate(mg.Domain.cube(16.0, periodic=True), seed=1).voxelize(shape=160)
    s = scattering(img)
    assert s.porod_surface == pytest.approx(s.specific_surface, rel=0.05)
    assert s.porod_surface == pytest.approx(model.theory()["specific_surface"], rel=0.08)


def test_detector_of_aligned_fibres():
    """Fibres along x scatter at wavevectors normal to them: with the beam along z, a
    streak along q_y, the azimuthal profile at 90 degrees; with the beam along the fibres,
    a ring."""
    n = 64
    rng = np.random.default_rng(1)
    y, z = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    section = np.zeros((n, n), bool)
    for cy, cz in rng.uniform(0, n, size=(30, 2)):
        dy = (y - cy + n / 2) % n - n / 2
        dz = (z - cz + n / 2) % n - n / 2
        section |= dy**2 + dz**2 < 3.0**2
    data = np.broadcast_to(section[None], (n, n, n)).astype(np.uint8)
    s = scattering(VoxelImage(data.copy(), periodic=True), keep=True)
    plane, qa, qb = s.pattern(axis=2)
    assert plane.shape == (n, n) and qa[n // 2] == 0 and qb[n // 2] == 0
    angles, profile = s.azimuthal(axis=2, bins=18)
    assert abs(angles[np.argmax(profile)] - 90.0) <= 10.0
    assert profile[np.abs(angles - 90.0) <= 10.0].sum() > 0.9 * profile.sum()
    _, ring = s.azimuthal(axis=0, bins=18)  # a section of random discs: speckled
    assert ring.max() < 3.0 * np.median(ring)


def test_windowed_image_that_is_not_periodic():
    img, walls = mosaic(0.5, periodic=False)
    s = scattering(img)
    assert s.T == pytest.approx(2.0 / walls, rel=0.1)


def test_named_measure():
    img, walls = mosaic(0.5, n=96)
    out = measure(img, ["scattering"])
    assert {"T", "T_surface", "porod_surface", "invariant"} <= set(out)
    assert out["T"] == pytest.approx(2.0 / walls, rel=0.05)
    with pytest.raises(ValueError, match="phase image"):
        scattering(VoxelImage(np.zeros((4, 4, 4), np.float32)))
