"""Melt pools of laser tracks (morphogen.laser.meltpool): the heat spread over the depth of a
keyhole against its limits (the source on the face, the line source through a plate, the
conservation of energy) and the quadrature of images; the absorptivity of a cavity against its
limits; the pool of a slow point source against Rosenthal's; the volume left unmelted against
its closed form, the image of the tracks and the densities gathered by Tang et al. (2017); the
tracks of AM-Bench."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import integrate

from morphogen.laser import (
    MELTS,
    Beam,
    Melt,
    ThermalProperties,
    cavity_absorptivity,
    fit_melt_pools,
    fusion_index,
    keyhole_aspect,
    keyhole_depth,
    keyhole_number,
    melt_pool,
    moving_source,
    moving_source_grid,
    rosenthal_line,
    track_stack,
    unmelted_fraction,
)
from morphogen.validation import melt_pools as mp
from test_alsi_foam import _xlsx

NICKEL = MELTS["IN718"].props
X = np.array([0.05, 0.0, -0.1, -0.4, -1.5])


# -- the heat of a keyhole -----------------------------------------------------------------


def test_keyhole_source_tends_to_the_surface_source():
    beam = Beam(200.0, 800.0, 0.04)
    y, z = np.array([0.02, 0.0, 0.05, 0.1, 0.0]), np.array([0.0, 0.03, 0.05, 0.0, 0.2])
    flat = moving_source(X, y, z, beam, 0.5, NICKEL)
    np.testing.assert_allclose(
        moving_source(X, y, z, beam, 0.5, NICKEL, penetration=1e-5), flat, rtol=1e-4
    )


def test_keyhole_through_the_plate_is_the_line_source():
    beam = Beam(300.0, 20.0, 1e-3, absorptivity=1.0)
    x, y = np.array([0.4, -0.5, -3.0]), np.array([0.3, 0.4, 0.5])
    for z in (0.0, 0.37, 1.0):
        t = moving_source(x, y, z, beam, 1.0, NICKEL, penetration=1.0, nodes=4000)
        line = rosenthal_line(x, y, 300.0, 20.0, 1.0, NICKEL)
        np.testing.assert_allclose(t, line, rtol=1e-4)


def test_keyhole_source_is_the_mean_of_buried_sources():
    """Against the integral over the depth of the source of the kernel of an instantaneous one
    (with its images), at short and long times."""
    from morphogen.laser.heat import _depth

    a, h, e = 5.0, 0.4, 0.15
    for tau in (1e-5, 1e-3, 5e-3, 7e-3, 5e-2):
        for z in (0.0, 0.1, 0.15, 0.4):

            def kernel(s, z=z, tau=tau):
                m = np.arange(-40, 41)
                d = np.concatenate([z - s - 2 * m * h, z + s - 2 * m * h])
                return np.exp(-(d**2) / (4 * a * tau)).sum() / math.sqrt(4 * math.pi * a * tau)

            exact = integrate.quad(kernel, 0.0, e, points=[min(z, e)], limit=200)[0] / e
            got = float(_depth(np.array(z), np.array(tau), a, h, e))
            assert got == pytest.approx(exact, rel=2e-6, abs=1e-9)


def test_keyhole_source_conserves_energy():
    """Far behind the beam a cross-section holds the absorbed energy per unit length."""
    beam = Beam(250.0, 900.0, 0.05, absorptivity=0.6)
    y, z = np.linspace(-6.0, 6.0, 801), np.linspace(0.0, 0.8, 41)
    t = moving_source_grid([-60.0], y, z, beam, 0.8, NICKEL, ambient=0.0, penetration=0.3)[0]
    held = np.trapezoid(np.trapezoid(t, z, axis=1), y) * NICKEL.rho_c
    assert held == pytest.approx(beam.absorbed / beam.speed, rel=2e-3)


def test_keyhole_source_refuses_a_depth_out_of_the_plate():
    beam = Beam(250.0, 900.0, 0.05)
    for e in (-0.1, 0.6):
        with pytest.raises(ValueError, match="penetration"):
            moving_source(0.0, 0.0, 0.0, beam, 0.5, NICKEL, penetration=e)
        with pytest.raises(ValueError, match="penetration"):
            moving_source_grid([0.0], [0.0], [0.0], beam, 0.5, NICKEL, penetration=e)


# -- the keyhole ---------------------------------------------------------------------------


def test_cavity_absorptivity():
    for a in (0.1, 0.38, 1.0):
        assert cavity_absorptivity(a, 0.0) == pytest.approx(a)
        s = cavity_absorptivity(a, np.geomspace(0.01, 1e4, 60))
        assert np.all(np.diff(s) >= -1e-12) and s[-1] == pytest.approx(1.0, abs=2e-3 / a)
    # the share of the opening in the surface of the cone, by hand at an aspect of √3
    g, g0, a = 1 / 3, 1 / 4, 0.4
    assert cavity_absorptivity(a, math.sqrt(3.0)) == pytest.approx(
        a * (1 + (1 - a) * (g - g0)) / (a * (1 - g) + g)
    )
    with pytest.raises(ValueError):
        cavity_absorptivity(0.0, 1.0)
    with pytest.raises(ValueError):
        cavity_absorptivity(0.3, -1.0)


def test_keyhole_wall_boils():
    melt, h, r = MELTS["IN718"], 3.0, 0.035
    beam = melt.beam(285.0, 960.0, r)
    e = keyhole_depth(beam, h, melt, front=0.3)
    lit = beam.with_(absorptivity=cavity_absorptivity(beam.absorptivity, e / r))
    wall = moving_source(0.3 * r, 0.0, 0.5 * e, lit, h, melt.props, penetration=e, nodes=400)
    assert e > r and wall == pytest.approx(melt.boiling, abs=0.1)
    # deeper with the power, shallower with the speed and with the spot
    assert keyhole_depth(beam.with_(power=325.0), h, melt) > keyhole_depth(beam, h, melt)
    assert keyhole_depth(beam.with_(speed=1200.0), h, melt) < keyhole_depth(beam, h, melt)
    assert keyhole_depth(beam.with_(radius=0.045), h, melt) < keyhole_depth(beam, h, melt)
    # none where the surface does not boil, nor where no boiling temperature is known; through
    # a thin sheet
    assert keyhole_depth(beam.with_(power=30.0), h, melt) == 0.0
    assert keyhole_depth(beam, h, Melt(melt.props, melt.melting)) == 0.0
    assert keyhole_depth(beam.with_(power=2000.0), 0.1, melt) == 0.1


def test_keyhole_number_and_law():
    """The number of Gan et al. (2021) written out for one of their settings of Ti-6Al-4V."""
    melt = MELTS["Ti-6Al-4V"]
    beam = Beam(200.0, 700.0, 0.05, absorptivity=0.7)
    a = 33.4 / (3920 * 830)
    by_hand = 0.7 * 200 / ((1659.85 - 20) * math.pi * 3920 * 830 * math.sqrt(a * 0.7 * 5e-5**3))
    assert keyhole_number(beam, melt) == pytest.approx(by_hand, rel=1e-9)
    assert keyhole_number(beam, melt, absorptivity=0.35) == pytest.approx(by_hand / 2)
    np.testing.assert_allclose(keyhole_aspect([1.0, 1.4, 6.4]), [0.0, 0.0, 2.0])


# -- the pool ------------------------------------------------------------------------------


def test_pool_of_a_point_source_is_rosenthals():
    """A small spot in conduction on a thick plate: the isotherm of Rosenthal's point source,
    as deep as half its width, its length behind the beam P/(2πk ΔT)."""
    props = ThermalProperties(30.0, 7500.0, 700.0, convection=0.0)
    melt = Melt(props, 1300.0)
    beam = Beam(60.0, 100.0, 2e-3, absorptivity=0.5)
    pool = melt_pool(beam, 20.0, melt, ambient=20.0, nodes=2000)
    rise = 1280.0
    behind = beam.absorbed / (2 * math.pi * props.k * rise)
    lam = 100.0 / (2 * props.diffusivity)

    # the widest point of the isotherm (ρ, ξ): ρ ΔT 2πk/P = exp(−λ(ρ + ξ))
    rho = np.linspace(1e-4, behind, 200001)
    xi = -rho - np.log(rho / behind) / lam
    half = np.sqrt(np.clip(rho**2 - xi**2, 0.0, None)).max()
    assert pool.regime == "conduction" and pool.penetration == 0.0
    assert pool.depth == pytest.approx(half, rel=2e-3)
    assert pool.width == pytest.approx(2 * half, rel=2e-3)
    ahead = rho[np.argmin(np.abs(xi - rho))]
    assert pool.length == pytest.approx(behind + ahead, rel=5e-3)
    # a half disc: its area
    assert pool.area == pytest.approx(0.5 * math.pi * half**2, rel=1e-2)
    assert pool.half_width(0.5 * half) == pytest.approx(math.sqrt(0.75) * half, rel=1e-2)
    assert pool.half_width(1.1 * half) == 0.0


def test_pool_bounds_and_regimes():
    melt = MELTS["IN718"]
    beam = melt.beam(285.0, 960.0, 0.0335)
    pool = melt_pool(beam, 3.17, "IN718")
    # on the edges of the pool the highest temperature is the melting one
    x = np.linspace(0.05, -1.0, 4001)
    lit = beam.with_(absorptivity=pool.absorptivity)
    for y, z in ((0.5 * pool.width, 0.0), (0.0, pool.depth), (pool.half_width(0.07), 0.07)):
        t = moving_source(x, y, z, lit, 3.17, melt.props, penetration=pool.penetration, nodes=400)
        assert t.max() == pytest.approx(melt.melting, abs=0.02 * melt.melting)
    assert pool.regime == "keyhole" and pool.depth > pool.penetration > 0
    assert pool.aspect == pytest.approx(pool.penetration / 0.0335)
    assert melt.absorptivity < pool.absorptivity < 1
    flat = melt_pool(beam, 3.17, melt, penetration=0.0)
    assert flat.regime == "conduction" and flat.depth < pool.depth
    cold = melt_pool(beam.with_(power=1.0), 3.17, melt)
    assert cold.regime == "none" and cold.width == cold.depth == cold.length == cold.area == 0
    # through a thin sheet
    thin = melt_pool(beam.with_(power=2000.0), 0.1, melt)
    assert thin.depth == 0.1 and thin.half_width(0.1) > 0


def test_melts_and_their_errors():
    with pytest.raises(ValueError, match="melt: one of"):
        melt_pool(Beam(100.0, 500.0, 0.05), 1.0, "unobtainium")
    with pytest.raises(ValueError, match="boiling"):
        Melt(NICKEL, 1300.0, 1200.0)
    with pytest.raises(ValueError, match="absorptivity"):
        Melt(NICKEL, 1300.0, absorptivity=1.2)
    with pytest.raises(ValueError, match="ambient"):
        melt_pool(Beam(100.0, 500.0, 0.05), 1.0, "IN718", ambient=1400.0)
    assert all(m.sources and m.boiling > m.melting for m in MELTS.values())
    assert MELTS["316L"].beam(100.0, 500.0, 0.05).absorptivity == 0.33
    assert MELTS["316L"].beam(100.0, 500.0, 0.05, absorptivity=0.5).absorptivity == 0.5


def test_fit_recovers_the_numbers_it_was_given():
    beams = [Beam(p, v, 0.035) for p, v in ((285.0, 960.0), (245.0, 1200.0), (300.0, 800.0))]
    tracks = []
    for b in beams:
        q = melt_pool(b.with_(absorptivity=0.42), 3.0, "IN718", front=0.2, section=3)
        tracks.append((b, q.width, q.depth))
    tracks[0] = (beams[0], math.nan, tracks[0][2])  # a width not measured
    fit = fit_melt_pools(tracks, 3.0, "IN718", nodes=150)
    assert fit.absorptivity == pytest.approx(0.42, abs=1e-3)
    assert fit.front == pytest.approx(0.2, abs=2e-3)
    assert max(fit.rms) < 1e-3 and math.isnan(fit.errors[0, 0])
    held = fit_melt_pools(tracks, 3.0, "IN718", absorptivity=0.42, nodes=150)
    assert held.absorptivity == 0.42 and held.front == pytest.approx(0.2, abs=2e-3)
    with pytest.raises(ValueError, match="at least one"):
        fit_melt_pools([], 3.0, "IN718")
    with pytest.raises(ValueError, match="fewer measures"):
        fit_melt_pools([(beams[0], math.nan, 0.1)], 3.0, "IN718")


# -- lack of fusion ------------------------------------------------------------------------


def ellipse(width: float, depth: float):
    return SimpleNamespace(
        depth=depth,
        half_width=lambda z: (
            0.5 * width * np.sqrt(np.clip(1.0 - (np.asarray(z) / depth) ** 2, 0.0, None))
        ),
    )


def test_fusion_index_is_where_the_metal_stops_melting():
    w, d = 0.13, 0.09
    pool = ellipse(w, d)
    for hatch in (0.06, 0.1, 0.12):
        layer = d * math.sqrt(1.0 - (hatch / w) ** 2)  # the index is 1
        assert fusion_index(w, d, hatch, layer) == pytest.approx(1.0)
        for rotation in (0.0, 67.0, 90.0):
            assert unmelted_fraction(pool, hatch, 0.98 * layer, rotation=rotation) == 0.0
        assert unmelted_fraction(pool, hatch, 1.05 * layer) > 0.0
    assert fusion_index(0.0, 0.0, 0.1, 0.05) == math.inf
    with pytest.raises(ValueError):
        fusion_index(w, d, 0.0, 0.05)


def test_unmelted_fraction_closed_forms():
    """Rectangular pools: the strips between the tracks, their product at random crossings, and
    the strips that a shifted layer covers."""
    w, d, layer = 0.08, 0.045, 0.03  # each point within reach of one layer above, half of them
    box = SimpleNamespace(depth=d, half_width=lambda z: np.where(np.asarray(z) < d, 0.5 * w, 0.0))
    gap = 1.0 - w / 0.1
    assert unmelted_fraction(box, 0.1, layer) == pytest.approx(gap, rel=1e-6)
    crossed = 0.5 * gap + 0.5 * gap**2
    for rotation in (90.0, 67.0):
        got = unmelted_fraction(box, 0.1, layer, rotation=rotation)
        assert got == pytest.approx(crossed, rel=1e-6)
    shifted = unmelted_fraction(box, 0.1, layer, shift=0.5)
    assert shifted == pytest.approx(0.5 * gap, rel=1e-2)
    # one elliptic pool, layers as thick as it is deep: the area between half ellipses
    pool = ellipse(0.1, 0.05)
    exact = 1.0 - 0.25 * math.pi * 0.1 / 0.12
    assert unmelted_fraction(pool, 0.12, 0.05) == pytest.approx(exact, abs=2e-3)


@pytest.mark.parametrize("rotation, shift", [(0.0, 0.0), (90.0, 0.0), (67.0, 0.0), (0.0, 0.5)])
def test_track_stack_against_the_fraction(rotation, shift):
    w, d, hatch, layer = 0.1, 0.06, 0.12, 0.04
    pool = ellipse(w, d)
    image = track_stack(pool, hatch, layer, rotation=rotation, shift=shift, voxel_size=0.005,
                        size=(1.2, 1.2, 0.48))  # fmt: skip
    expected = unmelted_fraction(pool, hatch, layer, rotation=rotation, shift=shift)
    assert image.data.shape == (240, 240, 96) and image.spacing == (0.005,) * 3
    assert 1.0 - image.data.mean() == pytest.approx(expected, abs=8e-3)
    if rotation == 0.0:  # the tracks along x
        assert np.all(image.data == image.data[:1])


def test_track_stack_of_a_pool():
    pool = melt_pool(MELTS["IN718"].beam(285.0, 960.0, 0.0335), 3.17, "IN718")
    # as hatched by NIST, 110 µm apart in layers of 40 µm: nothing is left
    assert fusion_index(pool.width, pool.depth, 0.11, 0.04) < 1
    assert unmelted_fraction(pool, 0.11, 0.04, rotation=90.0) == 0.0
    assert track_stack(pool, 0.11, 0.04).data.all()
    assert unmelted_fraction(pool, 0.16, 0.04, rotation=90.0) > 0.0


# -- the lack of fusion of Tang et al. (2017) ----------------------------------------------

#: Their Table 1, at room temperature: absorptivity, melting temperature (K), W/m/K, kg/m³, J/kg/K.
ALLOYS = {
    "AlSi10Mg": (0.32, 849.0, 110.0, 2670.0, 915.0),
    "maraging": (0.35, 1703.0, 15.0, 8000.0, 450.0),
    "stainless": (0.35, 1678.0, 14.0, 7800.0, 460.0),
    "Ti-6Al-4V": (0.48, 1913.0, 6.7, 4430.0, 526.0),
}


def tang_pool(alloy, power, speed):
    """The pool of a beam of 4 µm in conduction, near that of Rosenthal's point, as theirs."""
    absorptivity, melting, k, rho, cp = ALLOYS[alloy]
    props = ThermalProperties(k, rho, cp, convection=0.0)
    melt = Melt(props, melting - 273.15, absorptivity=absorptivity)
    return melt_pool(melt.beam(power, speed, 0.004), 2.0, melt, ambient=30.0, penetration=0.0)


@pytest.mark.parametrize(
    "alloy, power, speed, depth",
    [
        ("maraging", 100, 200, 83),
        ("AlSi10Mg", 200, 1400, 75),
        ("maraging", 200, 750, 65),
        ("Ti-6Al-4V", 170, 1250, 64),
        ("stainless", 195, 800, 63),
        ("AlSi10Mg", 195, 800, 90),
        ("AlSi10Mg", 370, 1300, 113),
    ],
)
def test_the_depths_of_tang(alloy, power, speed, depth):
    """Their Table 4, printed to the micrometre."""
    pool = tang_pool(alloy, power, speed)
    assert 1e3 * pool.depth == pytest.approx(depth, abs=0.7)
    assert pool.width == pytest.approx(2.0 * pool.depth, rel=5e-3)


def test_the_unmelted_fraction_of_tang():
    """Their Fig. 10 (W = 100, L = 30, H = 150, layers turned by 67°), read off it, and the cap
    of the bead, which changes it little."""

    def bead(depth, cap):
        def half_width(z):
            z = np.asarray(z, dtype=float)
            high, low = (cap - z) / max(cap, 1e-9), (z - cap) / max(depth - cap, 1e-9)
            t = np.where(z < cap, high, low)
            return 50.0 * np.sqrt(np.clip(1.0 - t * t, 0.0, None))

        return SimpleNamespace(depth=depth, half_width=half_width)

    for depth, read in ((30.0, 0.47), (50.0, 0.28), (70.0, 0.16)):
        got = [
            unmelted_fraction(bead(depth, r * depth), 150.0, 30.0, rotation=67.0)
            for r in (0.0, 0.2, 0.5, 0.8, 1.0)
        ]
        assert got == pytest.approx([read] * 5, abs=0.015)
        assert max(got) - min(got) < 0.016


#: Densities (%) measured in the literature, read off their Fig. 6 (to about 0.2): the alloy and
#: the density of its melted metal, then for each series the power (W), the speeds (mm/s), the
#: hatches and the layers (µm). The porosities of their panels c and f are given as densities.
DENSITIES = [
    ("AlSi10Mg", 99.1, [180, 195] * 3, [900, 900, 800, 800, 700, 700], 100, 30,
     [98.2, 98.3, 98.5, 98.6, 98.7, 98.7]),
    ("AlSi10Mg", 99.1, [180, 195] * 3, [900, 900, 800, 800, 700, 700], 170, 30,
     [98.1, 98.5, 98.8, 98.8, 98.9, 99.0]),
    ("AlSi10Mg", 99.1, [180, 195] * 3, [900, 900, 800, 800, 700, 700], 250, 30,
     [94.3, 95.5, 95.9, 97.3, 97.4, 98.4]),
    ("maraging", 99.2, 200, [465, 610, 755, 905, 1065, 1510, 2255, 3005], 100, 40,
     [98.5, 99.3, 99.3, 99.3, 98.5, 91.8, 82.8, 81.8]),
    ("Ti-6Al-4V", 99.0, 40, [120, 240, 360, 480, 600, 720, 840, 960, 1080, 1200], 100, 30,
     [99.3, 99.4, 97.9, 95.0, 91.0, 88.4, 84.6, 82.6, 80.4, 77.7]),
    ("Ti-6Al-4V", 99.0, 80, [360, 480, 600, 720, 840, 960, 1080, 1200, 1320, 1440, 1560], 100,
     30, [99.8, 99.7, 100.0, 99.8, 99.4, 97.7, 96.1, 94.0, 91.5, 89.7, 87.7]),
    ("stainless", 99.0, 100, 450, [54, 90, 108, 126, 144, 162], 60,
     [98.8, 92.7, 90.3, 87.2, 83.7, 81.5]),
    ("stainless", 99.0, 100, 450, [90, 108, 126, 144, 162], 30, [98.8, 98.4, 97.2, 95.3, 94.5]),
    ("stainless", 99.0, 100, 225, [126, 162, 180], 40, [98.6, 97.6, 97.1]),
    ("maraging", 97.1, 100, [240, 280, 400, 600], 125, 30, [97.0, 96.9, 95.4, 87.4]),
    ("maraging", 97.1, 100, [240, 280, 350, 400, 500, 600], 125, 60,
     [93.7, 91.7, 88.0, 84.3, 84.2, 75.6]),
    ("Ti-6Al-4V", 99.1, 400, 2400, 75, [20, 40, 60, 80, 100], [99.9, 99.9, 98.6, 94.8, 89.3]),
]  # fmt: skip


def test_the_densities_gathered_by_tang():
    pools = {}
    errors, empty, index = [], [], []
    for alloy, full, *series, measured in DENSITIES:
        for power, speed, hatch, layer, density in np.broadcast(*series, measured):
            key = (alloy, float(power), float(speed))
            pool = pools.setdefault(key, None) or tang_pool(*key)
            pools[key] = pool
            hatch, layer = 1e-3 * hatch, 1e-3 * layer
            left = unmelted_fraction(pool, hatch, layer, rotation=67.0)
            errors.append(64.0 * left + full * (1.0 - left) - density)  # it stays full of powder
            empty.append(full * (1.0 - left) - density)
            index.append(fusion_index(pool.width, pool.depth, hatch, layer))
    errors, empty, index = np.array(errors), np.array(empty), np.array(index)
    assert len(errors) == 76
    assert math.sqrt(np.mean(errors**2)) < 1.8 and np.abs(errors).max() < 6.3
    assert np.abs(errors[index < 1]).max() < 1.1  # melted through: dense
    assert math.sqrt(np.mean(empty[index > 1] ** 2)) > 10.0


# -- the tracks of AM-Bench ----------------------------------------------------------------


def test_the_tracks_of_the_benchmark():
    fit = mp.calibrate(nodes=150)
    assert fit.absorptivity == pytest.approx(MELTS["IN718"].absorptivity, abs=5e-3)
    assert fit.front == pytest.approx(0.28, abs=5e-3)
    assert fit.rms[0] < 0.08 and fit.rms[1] < 0.06
    rows = mp.compare(nodes=150)
    in718, ammt, cbm = rows[:7], rows[7:10], rows[10:]
    for r in in718:
        assert r["regime"] == "keyhole" and math.isnan(r["length_error"])
        assert abs(r["width_error"]) < 0.145 and abs(r["depth_error"]) < 0.13
    for r in ammt:  # another alloy and another spot, nothing fitted
        assert abs(r["depth_error"]) < 0.15 and 0.05 < r["width_error"] < 0.30
        assert -0.30 < r["length_error"] < -0.10
    for r in cbm:  # a spot that was not measured
        assert -0.33 < r["depth_error"] < -0.27 and abs(r["width_error"]) < 0.10
        assert -0.55 < r["length_error"] < -0.35
    assert not any(t.measured_spot for t in mp.IN625 if t.machine == "CBM")
    # the law of Gan et al. with its published constants: far too deep here
    for t in mp.IN718:
        q = mp.pool(t)
        assert keyhole_aspect(q.number) * q.beam.radius > 1.8 * t.depth / 1e3
    # two neighbours of a pad meet as deep as measured
    q = mp.pool(mp.IN718[0])
    z = np.linspace(0.0, q.depth, 2001)
    meet = 1e3 * z[q.half_width(z) >= 0.5 * mp.HATCH / 1e3].max()
    for mean, deviation in mp.PADS.values():
        assert abs(meet - mean) < 0.5 * deviation
    with pytest.raises(ValueError, match="one alloy"):
        mp.calibrate(mp.IN718 + mp.IN625)


def test_the_table_of_the_cross_sections(tmp_path, monkeypatch):
    """Its rows by setting, from a workbook written as the record's; the sum checked."""
    from morphogen.validation import _records

    header = ["Sample", "Part No.", "Position (mm)", "Case and Line No.", "Velocity (mm/s)",
              "Power (W)", "Beam diameter (gauss, avg) (µm)", "Depth (µm)", "Width (µm)",
              "Overlap Depth (µm)", "Overlap Width (µm)"]  # fmt: skip
    line = ["BP1", "P3", 4.9, "Line 1.1_1", 960.0, 285.0, 49.0, 230.0, 111.0, "N/A", "N/A"]
    rows = [header, line, [*line[:3], "Line 1.1_2", *line[4:7], 228.0, 109.0, "N/A", "N/A"],
            [*line[:3], "Line 2.1_1", *line[4:7], 110.0, 113.0, "N/A", "N/A"],
            ["S-BP2", "P1", 4.9, 3.0, 960.0, 285.0, 67.0, 157.0, 93.0, 83.0, 122.0]]  # fmt: skip
    path = tmp_path / "source.xlsx"
    path.write_bytes(_xlsx({"Sheet1": rows}))
    table = mp.cross_sections(path)
    assert list(table) == ["1.1", "2.1"]
    np.testing.assert_allclose(table["1.1"], [[111.0, 230.0], [109.0, 228.0]])
    pads = mp.pad_overlaps(path)
    assert pads["X"].tolist() == [83.0] and pads["Y"].size == 0

    data = path.read_bytes()
    files = {"cross_sections": (path.as_uri(), len(data), _records.sha256(path))}
    monkeypatch.setattr(mp, "FILES", files)
    got = mp.fetch(tmp_path / "data")["cross_sections"]
    assert got.read_bytes() == data and got == mp.fetch(tmp_path / "data")["cross_sections"]
    monkeypatch.setattr(mp, "FILES", {"cross_sections": (path.as_uri(), 1, "0" * 64)})
    with pytest.raises(OSError, match="SHA-256"):
        mp.fetch(tmp_path / "other")
    with pytest.raises(ValueError, match="not a file"):
        mp.fetch(tmp_path, "nothing")
