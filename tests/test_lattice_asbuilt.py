"""Struts as built by powder bed fusion (morphogen.lattices.asbuilt): their surfaces, the
diameters of a smooth strut found again, the stair steps, the dross and the particles on
the downward side, the mechanical diameter against the others, and the structure whose
struts bear as built."""

import math

import numpy as np
import pytest

from morphogen.image import VoxelImage
from morphogen.lattices import (
    AsBuilt,
    Roughness,
    as_built,
    as_built_image,
    as_built_stiffness,
    axial_diameter,
    bending_diameters,
    effective_diameters,
    lattice_structure,
    offset_for_density,
    rough_image,
    section_circles,
    strut_angles,
    strut_image,
    strut_measures,
)
from morphogen.lattices.asbuilt import (
    _beads,
    _circle,
    _coupled_points,
    _particles,
    build_vector,
    change_of_diameter,
)
from morphogen.printing.literature import stair_step_roughness

#: A smooth strut, its dross (when one is given) dense and falling as the square
SMOOTH = AsBuilt(layer=0.0, coverage=(0.0,) * 3, dross=0.0, dross_exponent=2.0, beads=0.0,
                 offset=0.0, roughness=None)  # fmt: skip


def test_the_surface_of_struts_as_built():
    with pytest.raises(ValueError, match="powder"):
        AsBuilt(powder=(0.04, 0.03, 0.05))
    with pytest.raises(ValueError, match="coverage"):
        AsBuilt(coverage=(0.1, 0.2, 0.95))
    with pytest.raises(ValueError, match="embedding"):
        AsBuilt(embedding=0.6)
    with pytest.raises(ValueError, match="build"):
        AsBuilt(build="+w")
    with pytest.raises(ValueError, match="unknown keys"):
        AsBuilt.from_dict({"layers": 0.03})
    s = AsBuilt(powder=(0.02, 0.03, 0.045), coverage=(0.1, 0.2, 0.5), dross=0.04,
                dross_exponent=2.0)  # fmt: skip
    median, sigma = s.powder_law()
    assert median == 0.03
    assert sigma == pytest.approx(math.log(0.045 / 0.02) / (2 * 1.2815515655446004))
    assert s.coverage_at([-1.0, -0.5, 0.0, 0.5, 1.0]) == pytest.approx([0.1, 0.15, 0.2, 0.35, 0.5])
    assert s.dross_at([-1.0, 0.0, 0.5, 1.0]) == pytest.approx([0.0, 0.0, 0.01, 0.04])
    rng = np.random.default_rng(0)
    d = s.particle_diameters(20_000, rng)
    assert np.median(d) == pytest.approx(0.03, rel=0.03)
    assert np.quantile(d, 0.9) == pytest.approx(0.045, rel=0.05)
    assert d.min() >= 0.01 and d.max() <= 0.0675
    again = AsBuilt.from_dict({**s.to_dict(), "roughness": {"sq": 0.003, "modes": [8, 6]}})
    assert again.roughness == Roughness(0.003, modes=(8, 6))
    assert again.replace(roughness=None) == s
    assert build_vector("-x") == pytest.approx([-1.0, 0.0, 0.0])
    # the angles of struts from the build plate
    bcc = lattice_structure((1, 1, 1), 1.0, "bcc", 0.1)
    assert strut_angles(bcc) == pytest.approx(np.degrees(np.arcsin(1 / np.sqrt(3))))
    octet = np.unique(np.round(strut_angles(lattice_structure((1, 1, 1), 1.0, "octet", 0.1)), 6))
    assert octet.tolist() == [0.0, 45.0]
    assert strut_angles([[0, 0, 1], [1, 0, 0]], build="+x") == pytest.approx([0.0, 90.0])


@pytest.mark.parametrize("angle", [0.0, 35.0, 90.0])
def test_a_smooth_strut_has_its_diameter(angle):
    image = strut_image(0.4, angle, SMOOTH, voxel_size=0.01)
    assert image.metadata["particles"] == 0 and image.periodic
    m = strut_measures(image)
    for key in ("volume", "caliper", "envelope", "inscribed"):
        assert m[key] == pytest.approx(0.4, rel=0.02), key
    assert abs(m["offset"]) < 1e-9 and m["aspect"] == pytest.approx(1.0, abs=0.01)
    # a prismatic strut bears exactly as its section
    assert axial_diameter(image) == pytest.approx(m["volume"], rel=1e-6)


def test_the_stair_steps_of_the_layers():
    steps = SMOOTH.replace(layer=0.03)
    upright = strut_image(0.4, 90.0, steps, voxel_size=0.01)
    assert np.array_equal(upright.data, strut_image(0.4, 90.0, SMOOTH, voxel_size=0.01).data)
    # lying on the plate the layers run along the strut: a prism of stepped sections
    lying = strut_image(0.4, 0.0, steps, voxel_size=0.01)
    assert axial_diameter(lying) == pytest.approx(strut_measures(lying)["volume"], rel=1e-6)
    assert strut_measures(lying)["aspect"] > 1.0
    # inclined, the steps cross the strut: its length a whole number of layers upward
    image = strut_image(0.4, 35.0, steps, voxel_size=0.01)
    length = image.metadata["length"]
    assert length * math.sin(math.radians(35.0)) / 0.03 == pytest.approx(
        round(length * math.sin(math.radians(35.0)) / 0.03), abs=1e-9
    )
    m = strut_measures(image)
    assert m["volume"] == pytest.approx(0.4, rel=0.01)
    assert axial_diameter(image) < 0.99 * m["volume"]


def test_the_steps_have_the_roughness_of_the_layers():
    """On the upward and downward generatrices of an inclined strut, where its surface is
    at its angle from the plate, the steps are the sawtooth of stair_step_roughness."""
    steps = SMOOTH.replace(layer=0.03)
    image = strut_image(0.4, 35.0, steps, length=0.4, voxel_size=0.002, field="level_set")
    f = np.asarray(image.data)
    x = image.origin[0] + (np.arange(f.shape[0]) + 0.5) * image.spacing[0]
    y = image.origin[1] + (np.arange(f.shape[1]) + 0.5) * image.spacing[1]
    plane = f[:, int(np.argmin(np.abs(y))), :]  # the plane of the axis and the build direction
    inside = plane < 0
    assert not inside[0].any() and not inside[-1].any()  # void on both sides
    k = np.arange(plane.shape[1])
    up = plane.shape[0] - 1 - np.argmax(inside[::-1], axis=0)  # the last voxel inside
    down = np.argmax(inside, axis=0) - 1  # the last voxel outside
    for i in (up, down):
        # the zero of the level set between the two voxels
        edge = x[i] + (x[i + 1] - x[i]) * plane[i, k] / (plane[i, k] - plane[i + 1, k])
        assert np.abs(edge).mean() == pytest.approx(0.2, abs=2e-4)
        ra = np.abs(edge - edge.mean()).mean()
        assert ra == pytest.approx(stair_step_roughness(35.0, 0.03), rel=0.04)


def test_the_mechanical_diameter_between_its_bounds():
    """A stress carried by the section common to all the sections alone is admissible: the
    strut is at least as stiff (complementary energy). Plane sections are kinematically
    admissible: it is at most as stiff as its sections in series, with no Poisson's
    effect (potential energy, exact for the elements of the solver)."""
    surface = AsBuilt(roughness=Roughness(0.004, 0.8, (12, 8)))
    image = strut_image(0.4, 35.26, surface, voxel_size=0.01, seed=2)
    solid = np.asarray(image.data).astype(bool)
    hx, hy, _ = image.spacing
    areas = solid.sum(axis=(0, 1)) * hx * hy
    common = 2.0 * math.sqrt(solid.all(axis=2).sum() * hx * hy / math.pi)
    series = 2.0 * math.sqrt(1.0 / np.mean(1.0 / areas) / math.pi)
    mechanical = axial_diameter(image, {"young": 1.0, "poisson": 0.0})
    m = strut_measures(image)
    assert common < mechanical < series <= m["volume"] < m["caliper"]
    # the stress does not enter the particles: below the sections in series
    assert mechanical < series - 0.005
    # the inscribed cylinder within a voxel of the common section
    assert m["inscribed"] < common + 0.01
    # Poisson's ratio hardly matters: the sides of the strut are free
    assert axial_diameter(image) == pytest.approx(mechanical, rel=1e-3)


def test_the_bending_diameters():
    """Exact on a prism, whatever its section: the second moments of its voxels about
    their centroid (no Poisson's effect; nearly so with it). The dross deepens the
    section of an inclined strut in its vertical plane."""
    prism = strut_image(0.4, 0.0, SMOOTH.replace(layer=0.03, dross=0.05), voxel_size=0.01)
    section = np.asarray(prism.data).astype(bool)[:, :, 0]
    hx, hy, _ = prism.spacing
    x = prism.origin[0] + (np.arange(section.shape[0]) + 0.5) * hx
    y = prism.origin[1] + (np.arange(section.shape[1]) + 0.5) * hy
    gx, gy = np.meshgrid(x, y, indexing="ij")
    second = [((g[section] - g[section].mean()) ** 2).sum() * hx * hy for g in (gx, gy)]
    expected = [(64.0 * i / math.pi) ** 0.25 for i in second]
    assert expected[0] > expected[1] + 0.02  # deeper along the build direction
    found = bending_diameters(prism, {"young": 1.0, "poisson": 0.0}, tol=1e-8)
    assert found == pytest.approx(expected, rel=1e-9)
    assert bending_diameters(prism, tol=1e-6) == pytest.approx(expected, rel=1e-4)
    smooth = strut_image(0.4, 90.0, SMOOTH, voxel_size=0.01)
    volume = strut_measures(smooth)["volume"]
    assert bending_diameters(smooth) == pytest.approx([volume, volume], rel=1e-3)
    inclined = strut_image(0.4, 35.26, SMOOTH.replace(dross=0.05), voxel_size=0.01)
    vertical, horizontal = bending_diameters(inclined)
    axial = axial_diameter(inclined)
    assert vertical > axial + 0.004 and horizontal < axial - 0.004


def test_dross_and_particles_face_down():
    surface = AsBuilt(layer=0.0, coverage=(0.05, 0.15, 0.4), dross=0.05, beads=0.0, offset=0.0,
                      roughness=None)  # fmt: skip
    lying = strut_image(0.4, 0.0, surface, voxel_size=0.01, seed=1)
    upright = strut_image(0.4, 90.0, surface, voxel_size=0.01, seed=1)
    down, up = strut_measures(lying), strut_measures(upright)
    assert down["offset"] > 0.015 and abs(up["offset"]) < 0.005
    assert down["aspect"] > up["aspect"]
    assert lying.metadata["particles"] > upright.metadata["particles"]
    # as many particles as cover their share of the surface, within their scatter
    expected = 0.15 * math.pi * 0.4 * upright.metadata["length"] / surface.particle_area()
    assert upright.metadata["particles"] == pytest.approx(expected, rel=0.25)
    # the same seed, the same strut
    again = strut_image(0.4, 0.0, surface, voxel_size=0.01, seed=1)
    assert np.array_equal(again.data, lying.data)


def _outlines(image):
    """The profile roughness ``Ra`` of the downward and upward outlines of a strut: the
    lowest and highest of its voxels along the build direction, slice by slice."""
    solid = np.asarray(image.data).astype(bool).any(axis=1)  # seen across the y axis
    x = image.origin[0] + (np.arange(solid.shape[0]) + 0.5) * image.spacing[0]
    low = x[np.argmax(solid, axis=0)]
    high = x[solid.shape[0] - 1 - np.argmax(solid[::-1], axis=0)]
    return [float(np.mean(np.abs(e - e.mean()))) for e in (low, high)]


def test_the_beads_of_the_dross():
    """The part ``beads`` of the dross is beads under the downward surface, their tops at
    its depth: they add volume and roughness there and hardly any stiffness, where the
    dense dross bears with all its section."""
    with pytest.raises(ValueError, match="beads"):
        AsBuilt(beads=1.5)
    dense = SMOOTH.replace(layer=0.03, dross=0.1)
    beaded = dense.replace(beads=1.0)
    assert AsBuilt.from_dict(beaded.to_dict()) == beaded
    assert strut_image(0.4, 90.0, beaded, voxel_size=0.01, seed=1).metadata["beads"] == 0
    lying = strut_image(0.4, 0.0, beaded, voxel_size=0.01, seed=1)
    solid = strut_image(0.4, 0.0, dense, voxel_size=0.01, seed=1)
    assert lying.metadata["beads"] > 100 and solid.metadata["beads"] == 0
    m, n = strut_measures(lying), strut_measures(solid)
    # the median beads reach the depth of the dross, the largest beyond it
    voxels = np.asarray(lying.data).astype(bool).any(axis=(1, 2))
    x = lying.origin[0] + (np.arange(voxels.size) + 0.5) * lying.spacing[0]
    assert 0.2 + 0.1 < -x[voxels].min() < 0.2 + float(beaded.deepest_at(1.0)) + 0.01
    assert 0.41 < m["volume"] < n["volume"] - 0.01
    assert axial_diameter(solid) == pytest.approx(n["volume"], rel=1e-6)
    assert axial_diameter(lying) - 0.4 < 0.25 * (m["volume"] - 0.4)
    # the downward outline rough, the upward one smooth (the layers along the strut)
    down, up = _outlines(lying)
    assert down > 0.01 and up < 1e-9 and _outlines(solid)[0] < 1e-9
    # half the dross dense, the beads on it half as large
    half = strut_image(0.4, 0.0, dense.replace(beads=0.5), voxel_size=0.01, seed=1)
    assert m["volume"] < strut_measures(half)["volume"] < n["volume"]


def test_the_circles_of_the_sections():
    """Circles fitted to the sections, as scans are measured: a smooth strut has its
    diameter on its axis; long waves along it vary its thickness by twice their root mean
    square and leave the centres on the axis; the dross moves them toward the downward
    side."""
    c = section_circles(strut_image(0.2, 45.0, SMOOTH, length=0.6, voxel_size=0.01))
    assert c["thickness"].mean() == pytest.approx(0.2, rel=0.01)
    assert c["thickness"].std() < 1e-4
    assert c["deviation"].max() < 1e-4
    assert c["centre"].shape == (len(c["thickness"]), 2)
    waves = SMOOTH.replace(roughness=Roughness(0.015, modes=(3, 0)))
    c = section_circles(strut_image(0.2, 45.0, waves, length=0.6, voxel_size=0.01))
    assert c["thickness"].mean() == pytest.approx(0.2, rel=0.01)
    assert c["thickness"].std() == pytest.approx(0.03, rel=0.05)
    assert c["deviation"].max() < 2e-3
    c = section_circles(strut_image(0.2, 45.0, AsBuilt(), length=0.6, voxel_size=0.01))
    assert c["centre"][:, 0].mean() < -0.005
    assert 0.005 < c["deviation"].mean() < 0.03


def _outline(image, k):
    """The midpoints of the faces between the solid and void voxels of the section ``k``
    of ``image``, every piece of it."""
    m = np.asarray(image.data[:, :, k]).astype(bool)
    i1, j1 = np.nonzero(m[:-1] != m[1:])
    i2, j2 = np.nonzero(m[:, :-1] != m[:, 1:])
    h = image.spacing[0]
    x = image.origin[0] + np.concatenate([i1 + 1.0, i2 + 0.5]) * h
    y = image.origin[1] + np.concatenate([j1 + 0.5, j2 + 1.0]) * h
    return x, y


def test_the_circle_of_a_section_is_that_of_the_strut():
    """A bead or a particle apart from the strut in a section (holding to it in other
    sections) is left out of the circle of that section, even a bead larger than the strut
    there: the circles stay those of the strut, where the outline of all the pieces draws
    the circle toward them, or flattens it toward the line through them."""
    h = 0.01
    x = -0.45 + (np.arange(65) + 0.5) * h  # the axis on corners of the voxels
    y = -0.25 + (np.arange(50) + 0.5) * h
    gx, gy = np.meshgrid(x, y, indexing="ij")

    def disc(cx, cy, r):
        return (gx - cx) ** 2 + (gy - cy) ** 2 <= r * r

    data = np.repeat(disc(0.0, 0.0, 0.1)[:, :, None], 6, axis=2)  # a strut of 0.2 mm
    strut = VoxelImage(data.astype(np.uint8), spacing=(h, h, h), origin=(-0.45, -0.25, 0.0))
    data[:, :, 2] |= disc(-0.3, 0.0, 0.13)  # a bead apart, larger than the strut there
    data[:, :, 4] |= disc(-0.2, 0.0, 0.03) | disc(-0.35, -0.03, 0.08)  # a particle, a bead
    beaded = strut.with_data(data.astype(np.uint8))
    c, alone = section_circles(beaded), section_circles(strut)
    for key in ("thickness", "centre", "deviation"):
        np.testing.assert_array_equal(c[key], alone[key])
    assert c["thickness"] == pytest.approx(0.2, rel=0.01)
    assert c["deviation"].max() < 1e-3
    # all the pieces: a circle about the strut and the bead, or one wider than the image
    cx, cy, _ = _circle(*_outline(beaded, 2))
    assert math.hypot(cx, cy) > 0.1
    assert _circle(*_outline(beaded, 4))[2] > 0.5


def test_the_roughness_is_drawn_apart():
    """A seed has the same particles and beads with a roughness or without it."""
    plain = strut_image(0.3, 30.0, AsBuilt(), voxel_size=0.01, seed=3)
    waves = AsBuilt(roughness=Roughness(0.016, modes=(3, 0)))
    rough = strut_image(0.3, 30.0, waves, voxel_size=0.01, seed=3)
    assert rough.metadata["particles"] == plain.metadata["particles"]
    assert rough.metadata["beads"] == plain.metadata["beads"]
    assert not np.array_equal(rough.data, plain.data)


def test_the_particles_and_beads_stay_as_the_cores_grow():
    """Drawn by thinning, the particles and beads of a seed stay as the core grows: a
    thicker core keeps those of a thinner one at their places, moved outward with its
    surface and a little larger, and adds as many as their means grow, the smallest of
    their laws. Their numbers are still Poisson variables of the same means, their sizes
    independent and of their laws."""
    surface = AsBuilt()
    down = math.cos(math.radians(10.0))  # a strut at 10° from the plate
    for place in (_particles, _beads):
        s0, th0, dist0, r0 = place(surface, 0.8, 0.08, down, 0.0, None, (3, 1))
        s1, th1, dist1, r1 = place(surface, 0.8, 0.081, down, 0.0, None, (3, 1))
        assert len(s0) > 20
        index = {key: i for i, key in enumerate(zip(s1, th1, strict=True))}
        assert set(index) >= set(zip(s0, th0, strict=True))
        kept = np.array([index[key] for key in zip(s0, th0, strict=True)])
        grown = r1[kept] - r0  # by less than the core, by half a percent mostly
        assert grown.min() >= 0.0 and grown.max() < 0.001
        assert np.median(grown / r0) < 0.01
        assert np.all(dist1[kept] - dist0 >= 0.001 - 1e-12)
        # a core 1/80 thicker adds about 1/80 more of them
        assert len(s0) <= len(s1) <= 1.05 * len(s0) + 3
        added = np.setdiff1d(np.arange(len(s1)), kept)
        if place is _particles:  # those added the smallest of the powder, below its d10
            assert len(added) and np.all(2.0 * r1[added] < surface.powder[0])
    # their numbers Poisson variables: their mean and variance that of the means
    expected = np.full(720, 20.0 / 720)
    counts = [len(_coupled_points((seed, 1), 1, expected)[0]) for seed in range(400)]
    assert np.mean(counts) == pytest.approx(20.0, abs=1.0)
    assert np.var(counts, ddof=1) == pytest.approx(20.0, rel=0.3)
    # the places uniform within the sectors, the deviates standard normal
    sector, place, along, deviate = _coupled_points((0, 1), 1, np.full(720, 8.0))
    assert len(sector) == pytest.approx(8 * 720, rel=0.03)
    assert np.bincount(sector, minlength=720).std() == pytest.approx(math.sqrt(8.0), rel=0.15)
    assert place.mean() == pytest.approx(0.5, abs=0.01) and along.max() < 1.0
    assert deviate.mean() == pytest.approx(0.0, abs=0.03)
    assert deviate.std() == pytest.approx(1.0, abs=0.03)
    assert np.mean(deviate < -1.0) == pytest.approx(0.1587, abs=0.01)
    # unrelated to the places: the deviates of the sectors' halves alike
    assert deviate[place < 0.5].mean() == pytest.approx(deviate[place >= 0.5].mean(), abs=0.06)


def test_a_cell_rises_with_its_cores():
    """The density of a cell as built rises with the offset of its cores: a small change
    adds a skin, its particles and beads kept, and the offset for a density hits it."""
    octet = lattice_structure((1, 1, 1), 1.0, "octet", 0.1)
    surface = AsBuilt()

    def solid(offset):
        image = as_built_image(octet, surface.replace(offset=offset), shape=48, periodic=True)
        return np.asarray(image.data).astype(bool)

    density = [solid(offset).mean() for offset in np.linspace(-0.03, -0.01, 5)]
    assert np.all(np.diff(density) > 0.01)
    # a micrometre more: hardly a voxel lost (the sides of the particles moved outward),
    # a skin gained (drawn anew at each offset, the particles and beads moved a sixth of
    # the voxels)
    thin, thick = solid(-0.02), solid(-0.019)
    assert (thin & ~thick).sum() < 0.005 * thin.sum()
    assert 0.005 * thin.sum() < (thick & ~thin).sum() < 0.03 * thin.sum()
    offset = offset_for_density(octet, surface, 0.4, shape=48)
    assert solid(offset).mean() == pytest.approx(0.4, abs=1e-3)


def test_the_offset_for_a_density():
    """The offset of the cores found from the density alone: smooth struts of 0.1 take
    0.02 to have the density of struts of 0.12."""
    bcc = lattice_structure((1, 1, 1), 1.0, "bcc", 0.1)
    thicker = lattice_structure((1, 1, 1), 1.0, "bcc", 0.12)
    target = rough_image(thicker, Roughness(0.0), shape=48, periodic=True).data.mean()
    offset = offset_for_density(bcc, SMOOTH, target, shape=48)
    assert offset == pytest.approx(0.02, abs=0.002)
    image = as_built_image(bcc, SMOOTH.replace(offset=offset), shape=48, periodic=True)
    assert image.data.mean() == pytest.approx(target, abs=1e-3)
    with pytest.raises(ValueError, match="relative density"):
        offset_for_density(bcc, SMOOTH, 1.2, shape=48)
    with pytest.raises(ValueError, match="thinnest cores"):
        offset_for_density(bcc, SMOOTH.replace(dross=0.3), 0.01, shape=48)


def test_the_default_dross_is_that_measured_by_angle():
    """The defaults: the thickness of struts of 0.3 mm along the build direction, over that
    of the upright strut, is the excess that Bagheri et al. (2017) measured on Ti-6Al-4V
    struts of 0.2 to 0.4 mm (the mean of the three, its Fig. 2C): 173, 82 and 31 µm at
    0, 30 and 45 degrees (the dross, the steps and the particles; struts of 3 mm, sixteen
    seeds), within 15 µm at 30° and 45°. The beads, sparse where they are large, make
    the width of a lying strut vary by about 40 µm from one seed to the next, and the
    model, over 64 seeds, is 13 µm short of it: there within 30 µm."""

    def thickness(angle):
        out = []
        for seed in range(16):
            image = strut_image(0.3, angle, AsBuilt(), length=3.0, voxel_size=0.01, seed=seed)
            solid = np.asarray(image.data).astype(bool).any(axis=1)  # across the build plane
            first = np.argmax(solid, axis=0)
            last = solid.shape[0] - 1 - np.argmax(solid[::-1], axis=0)
            out.append(np.mean(last - first + 1) * image.spacing[0])
        return float(np.mean(out))

    upright = thickness(90.0)
    for angle, excess, tol in ((0.0, 0.173, 0.03), (30.0, 0.082, 0.015), (45.0, 0.031, 0.015)):
        assert thickness(angle) - upright == pytest.approx(excess, abs=tol)


def test_stuck_particles_add_volume_not_stiffness():
    surface = AsBuilt(layer=0.0, coverage=(0.2, 0.2, 0.2), dross=0.0, offset=0.0, roughness=None)
    image = strut_image(0.4, 90.0, surface, voxel_size=0.01)
    m = strut_measures(image)
    mechanical = axial_diameter(image)
    assert m["volume"] > 1.015 * 0.4 and m["caliper"] > m["volume"]
    assert mechanical == pytest.approx(0.4, rel=0.015)
    assert mechanical < m["volume"] - 0.005


def test_a_structure_as_built_takes_the_change_of_its_diameters():
    table = [
        {"angle": 0.0, "nominal": 0.2, "change": 0.02},
        {"angle": 90.0, "nominal": 0.2, "change": -0.01},
        {"angle": 0.0, "nominal": 0.4, "change": 0.03},
        {"angle": 90.0, "nominal": 0.4, "change": -0.03},
    ]
    assert change_of_diameter(table[:2], [0.0, 45.0, 90.0], [0.3, 0.3, 0.3]) == pytest.approx(
        [0.02, 0.005, -0.01]
    )
    # between two diameters, and the nearest beyond them
    assert change_of_diameter(table, [45.0, 45.0, 0.0], [0.3, 0.6, 0.1]) == pytest.approx(
        [0.0025, 0.0, 0.02]
    )
    octet = lattice_structure((2, 1, 1), 1.0, "octet", 0.1)
    built = as_built(octet, AsBuilt(), table=table[:2])
    angles = strut_angles(octet)
    expected = 0.1 + 0.5 * np.interp(angles, [0.0, 90.0], [0.02, -0.01])
    assert built.radii == pytest.approx(expected)
    assert octet.radii == pytest.approx(0.1)  # the structure itself unchanged
    entry = built.metadata["history"][-1]["as_built"]
    assert entry["table"][0]["change"] == 0.02 and entry["surface"]["layer"] == 0.03
    with pytest.raises(ValueError, match="too thin"):
        as_built(octet, AsBuilt(), table=[{"angle": 0.0, "nominal": 0.2, "change": -0.3}])


def test_a_cell_as_built():
    bcc = lattice_structure((1, 1, 1), 1.0, "bcc", 0.1)
    plain = rough_image(bcc, Roughness(0.0), shape=48, periodic=True)
    assert np.array_equal(as_built_image(bcc, SMOOTH, shape=48, periodic=True).data, plain.data)
    surface = AsBuilt(offset=0.0, roughness=Roughness(0.004))  # the surface on the cores
    image = as_built_image(bcc, surface, shape=64, periodic=True, seed=2)
    plain = rough_image(bcc, Roughness(0.0), shape=64, periodic=True)
    assert image.data.mean() > 1.05 * plain.data.mean()
    again = as_built_image(bcc, surface, shape=64, periodic=True, seed=2)
    assert np.array_equal(image.data, again.data)
    level = as_built_image(bcc, surface, shape=64, periodic=True, seed=2, field="level_set")
    assert np.array_equal(level.data < 0, image.data.astype(bool))
    with pytest.raises(ValueError, match="one of its axes"):
        as_built_image(bcc, surface.replace(build=(1.0, 1.0, 0.0)), shape=32, periodic=True)
    lone = as_built_image(lattice_structure((2, 1, 1), 1.0, "cubic", 0.1), surface, shape=48)
    assert lone.data.any() and not lone.periodic


def test_a_bcc_cell_as_built_bends_unlike_its_mechanical_diameters():
    """The struts of a bcc cell bend, and the dross deepens them in their vertical planes:
    at the same density, the cell as built is stiffer along the build direction than the
    cell of the mechanical diameters of its struts, and softer across it."""
    bcc = lattice_structure((1, 1, 1), 1.0, "bcc", 0.1)
    dross = SMOOTH.replace(dross=0.05)
    rows = effective_diameters(0.2, [35.26], dross, seeds=(0,), voxel_size=0.01, bending=False)
    material = {"young": 1.0, "poisson": 0.3}
    smooth = as_built_stiffness(as_built(bcc, dross, table=rows), material, SMOOTH, shape=64,
                                tol=1e-5)[0]  # fmt: skip
    built = as_built_stiffness(bcc, material, dross, shape=64, tol=1e-5)[0]
    assert built["density"] == pytest.approx(smooth["density"], rel=0.02)
    assert smooth["E1"] == pytest.approx(smooth["E3"], rel=1e-6)
    assert built["E3"] > 1.08 * smooth["E3"] and built["E1"] < 0.95 * smooth["E1"]


@pytest.mark.slow
def test_struts_as_built_bear_less_than_they_measure():
    surface = AsBuilt(offset=0.0, roughness=Roughness(0.004))
    rows = effective_diameters(0.3, [0.0, 90.0], surface, seeds=(0, 1), voxel_size=0.0075)
    lying, upright = rows
    for row in rows:
        assert row["mechanical"] < row["volume"] < row["caliper"] < row["envelope"]
        # the beads make the mechanical diameter of a lying strut vary by about 0.01 from
        # one seed to the next (32 seeds; 0.016 between these two), its volume diameter by
        # 0.04
        assert row["seeds"] == 2 and row["mechanical_sd"] < 0.02
        assert row["factor"] == pytest.approx(row["mechanical"] / 0.3)
    # the dross under a lying strut: thicker, lower, flatter
    assert lying["offset"] > upright["offset"] + 0.01
    assert lying["aspect"] > upright["aspect"]
    assert lying["mechanical"] > upright["mechanical"]
    # and deeper in its vertical plane: stiffer in bending there
    assert lying["bending_vertical"] > lying["bending_horizontal"] + 0.01
    # upright, the particles and the roughness add volume, not stiffness
    assert upright["mechanical"] == pytest.approx(0.3, rel=0.02)


def test_the_reach_of_the_melt_and_the_offset_in_the_plane():
    # the melt below its layer: a vertical shift, sink u along the normal, dense
    s = SMOOTH.replace(sink=0.05, dross=0.1, beads=0.6)
    assert s.fused_at([-1.0, 0.0, 0.5, 1.0]) == pytest.approx([0.0, 0.0, 0.035, 0.09])
    assert s.deepest_at(1.0) == pytest.approx(0.05 + 0.1 * (0.4 + 0.6 * 0.055 / 0.03))
    # an offset in the plane of the layers: none on the horizontal surfaces
    p = SMOOTH.replace(offset=0.02, in_plane=True)
    assert 0.02 + p.fused_at([-1.0, 0.0, 0.6, 1.0]) == pytest.approx([0.0, 0.02, 0.016, 0.0])
    with pytest.raises(ValueError, match="sink"):
        AsBuilt(sink=-0.1)
    assert AsBuilt.from_dict(p.to_dict()) == p
    # the section of a lying strut: that of its radius by angle
    theta = np.linspace(0.0, 2.0 * np.pi, 3601)[:-1]
    for surface in (SMOOTH.replace(sink=0.05), p):
        image = strut_image(0.4, 0.0, surface, length=0.02, voxel_size=0.005)
        r = 0.2 + surface.offset + surface.fused_at(-np.cos(theta))
        area = image.data.mean() * image.size[0] * image.size[1]
        assert area == pytest.approx(0.5 * np.mean(r**2) * 2.0 * np.pi, rel=0.004)
