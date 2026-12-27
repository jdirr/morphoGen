"""Fatigue from pores (:mod:`morphogen.homogenization.pore_fatigue`): Murakami's law against
the constants of its threshold, El Haddad's between its two limits, pores of known shape and
place, Gumbel's law against scipy's, Paris' law against its integral, and the S–N curve of
the porous material against the values worked out by hand."""

import math

import numpy as np
import pytest
from scipy import integrate, stats

from morphogen.homogenization.pore_fatigue import (
    ElHaddadLimit,
    Largest,
    MurakamiLimit,
    Pores,
    PorousCurve,
    fit_largest,
    growth_life,
    intensity,
    projected_root_areas,
)
from morphogen.homogenization.sn_curves import SNCurve


def test_the_intensity_of_a_penny_shaped_crack():
    """Inside, 0.5 √(π √area) is within 6 % of the exact 2/π √(π a) of a disc of radius a."""
    a = 100.0
    exact = 2.0 / math.pi * 300.0 * math.sqrt(math.pi * a * 1e-6)
    assert intensity(300.0, a * math.sqrt(math.pi), "internal") == pytest.approx(exact, rel=0.06)
    assert intensity(300.0, 100.0) == pytest.approx(0.65 * 300 * math.sqrt(math.pi * 1e-4))
    both = intensity([300.0, 300.0], 100.0, ["surface", "internal"])
    assert both[0] / both[1] == pytest.approx(1.3)
    with pytest.raises(ValueError, match="location"):
        intensity(300.0, 100.0, "outside")
    with pytest.raises(ValueError, match="positive root areas"):
        intensity(300.0, [10.0, np.nan])


def test_murakami_s_limit():
    law = MurakamiLimit(350.0)
    assert law.plain == pytest.approx(1.6 * 350)
    # 64 µm: √area^(1/6) = 2
    assert law.limit(64.0) == pytest.approx(1.43 * 470 / 2)
    assert law.limit(64.0, "internal") == pytest.approx(1.56 * 470 / 2)
    assert law.limit(1.0) == law.plain  # never above the sound material
    # the threshold printed with the law: ΔK_th = 3.3e-3 (HV + 120) √area^(1/3), 2.77e-3 inside
    sizes = np.array([64.0, 200.0, 900.0])
    assert law.threshold(sizes) == pytest.approx(3.3e-3 * 470 * np.cbrt(sizes), rel=3e-3)
    inside = law.threshold(sizes, "internal")
    assert inside == pytest.approx(2.77e-3 * 470 * np.cbrt(sizes), rel=3e-3)
    # the size is the inverse of the limit
    assert law.size(law.limit(sizes)) == pytest.approx(sizes)
    assert law.size(law.limit(sizes, "internal"), "internal") == pytest.approx(sizes)
    assert law.size(law.plain) == 0.0


def test_murakami_s_limit_under_a_mean_stress_and_from_the_sound_limit():
    alternate, pulsed = MurakamiLimit(400.0), MurakamiLimit(400.0, ratio=0.1)
    factor = 0.45 ** (0.226 + 0.04)
    assert pulsed.limit(200.0) == pytest.approx(factor * alternate.limit(200.0))
    assert MurakamiLimit.from_plain(560.0).hardness == pytest.approx(350.0)
    assert MurakamiLimit.from_plain(pulsed.plain, 0.1).hardness == pytest.approx(400.0)
    with pytest.raises(ValueError, match="load ratio"):
        MurakamiLimit(400.0, ratio=1.0)
    with pytest.raises(ValueError, match="no hardness"):
        MurakamiLimit.from_plain(1e9, 0.1)


def test_el_haddad_s_limit_between_the_sound_material_and_the_long_cracks():
    law = ElHaddadLimit(500.0, 6.0)
    assert law.limit(law.length) == pytest.approx(500.0 / math.sqrt(2))
    assert law.limit(1e-6) == pytest.approx(500.0, rel=1e-6)
    for location in ("surface", "internal"):
        assert law.threshold(1e7, location) == pytest.approx(6.0, rel=1e-4)
        assert law.size(law.limit(80.0, location), location) == pytest.approx(80.0)
    assert law.size(600.0) == 0.0


def test_the_projected_areas_of_a_labelled_image():
    image = np.zeros((20, 20, 20), dtype=int)
    image[2:5, 3:7, 1:19] = 4  # 3 x 4 along z, 3 x 18 along y
    image[10, 10, 5] = image[11, 11, 9] = image[10, 10, 9] = 9  # two pixels seen along z
    names, sizes = projected_root_areas(image, spacing=2.0)
    assert list(names) == [4, 9] and sizes == pytest.approx([2 * math.sqrt(12), 2 * math.sqrt(2)])
    _, sizes = projected_root_areas(image, spacing=(1.0, 2.0, 3.0), axis=1)
    assert sizes == pytest.approx([math.sqrt(3 * 18 * 3), math.sqrt(3 * 3)])
    with pytest.raises(ValueError, match="three axes"):
        projected_root_areas(image[0])


def _bar():
    """Four pores of 50 µm in a bar of radius 1000 µm: under the surface, a ligament narrower
    than the pore away, deeper, and on the axis."""
    radius = 50.0 / math.sqrt(math.pi)
    depths = np.array([0.5 * radius, 2.5 * radius, 8.0 * radius, 1000.0])
    return radius, depths, np.stack([1000.0 - depths, np.zeros(4)], axis=1)


def test_the_pores_of_a_round_bar():
    radius, depths, positions = _bar()
    pores = Pores.round_bar(positions, np.full(4, 50.0), 1000.0)
    assert list(pores.location) == ["surface", "surface", "internal", "internal"]
    assert pores.stress == pytest.approx(1.0 - depths / 1000.0)  # bending
    # the area of the second holds the ligament, 2 a wide and 1.5 a long
    joined = math.sqrt(50.0**2 + 3.0 * radius**2)
    assert pores.root_area == pytest.approx([50.0, joined, 50.0, 50.0])
    # the third, a measured ligament of 10 µm where a disc would leave more
    shown = Pores.round_bar(positions, np.full(4, 50.0), 1000.0, ligament=[0, 300, 10, 300])
    assert list(shown.location) == ["surface", "internal", "surface", "internal"]
    assert shown.root_area[2] == pytest.approx(math.sqrt(50.0**2 + 20.0 * radius))
    ratio = Pores.round_bar(positions, np.full(4, 50.0), 1000.0, near="ratio", ratio=0.35)
    assert list(ratio.location) == ["surface", "subsurface", "internal", "internal"]
    assert ratio.root_area == pytest.approx(np.full(4, 50.0))
    pulled = Pores.round_bar(positions, np.full(4, 50.0), [1000, 1100, 1200, 1300], bending=False)
    assert pulled.stress == pytest.approx((1000 / np.array([1000, 1100, 1200, 1300])) ** 2)
    with pytest.raises(ValueError, match="near"):
        Pores.round_bar(positions, np.full(4, 50.0), 1000.0, near="other")


def test_the_severity_and_the_rank_of_the_pores():
    pores = Pores([100.0, 60.0, 90.0], ["internal", "surface", "surface"], [1, 1, 0.5], [7, 8, 9])
    expected = [0.5 * math.sqrt(100), 0.65 * math.sqrt(60), 0.325 * math.sqrt(90)]
    assert pores.severity() == pytest.approx(np.array(expected) * math.sqrt(math.pi * 1e-6))
    assert pores.critical == 1 and list(pores.order()) == [1, 0, 2]
    assert [pores.rank(k) for k in (7, 8, 9)] == [2, 1, 3]
    law = MurakamiLimit(350.0)
    limits = [law.limit(100.0, "internal"), law.limit(60.0), 2 * law.limit(90.0)]
    assert pores.severity(law) == pytest.approx(1 / np.array(limits))
    # a pore and its equivalent at the surface have the same severity
    same = Pores(pores.equivalent(), "surface")
    assert same.severity() == pytest.approx(pores.severity())
    sizes = pores.equivalent(law)
    assert law.limit(sizes[:2]) == pytest.approx(limits[:2])
    assert sizes[2] == 0.0  # it does not lower the limit of the sound material
    with pytest.raises(ValueError, match="0 pores of label"):
        pores.rank(3)


def test_the_pores_of_an_image_in_a_bar():
    """Balls of an image: their projected areas, and the depth and stress read from images."""
    grid = np.indices((60, 60, 60)).transpose(1, 2, 3, 0) + 0.5
    image = np.zeros((60, 60, 60), dtype=int)
    image[np.linalg.norm(grid - [30, 30, 30], axis=3) < 8] = 1
    image[np.linalg.norm(grid - [49, 30, 30], axis=3) < 5] = 2
    depth, stress = 2.0 * (60 - grid[..., 0]), grid[..., 0] / 60
    pores = Pores.from_labels(image, spacing=2.0, depth=depth, stress=stress)
    radius = 2.0 * np.array([8.0, 5.0])
    ligament = 22.0 - radius[1]
    areas = np.pi * radius**2 + [0.0, 2 * radius[1] * ligament]
    assert pores.root_area == pytest.approx(np.sqrt(areas), rel=0.03)
    assert list(pores.location) == ["internal", "surface"]
    assert pores.stress == pytest.approx([0.5, 49 / 60], abs=0.01)
    assert set(Pores.from_labels(image).location) == {"internal"}
    with pytest.raises(ValueError, match="no pore"):
        Pores.from_labels(np.zeros((3, 3, 3), dtype=int))


def test_gumbel_s_law_of_the_largest_pore():
    maxima = stats.gumbel_r.rvs(60.0, 12.0, size=300, random_state=1)
    law = fit_largest(maxima)
    mode, scale = stats.gumbel_r.fit(maxima)
    assert (law.mode, law.scale) == pytest.approx((mode, scale), rel=1e-4)
    exact = stats.gumbel_r(law.mode, law.scale)
    assert law.quantile([0.1, 0.9]) == pytest.approx(exact.ppf([0.1, 0.9]))
    assert law.probability(80.0) == pytest.approx(exact.cdf(80.0))
    # the largest over n blocks: the n-th power of the probability
    assert law.over(7).probability(95.0) == pytest.approx(law.probability(95.0) ** 7)
    assert law.probability(law.returned(50.0)) == pytest.approx(0.98)
    with pytest.raises(ValueError, match="two different"):
        fit_largest([3.0, 3.0])
    with pytest.raises(ValueError, match="between 0 and 1"):
        Largest(1.0, 1.0).quantile(1.0)


@pytest.mark.parametrize("exponent", [2.0, 3.1])
def test_the_life_of_a_growing_crack(exponent):
    """Paris' law integrated on the radius of the crack, a half disc or a disc."""
    for location, area in (("surface", math.pi / 2), ("internal", math.pi)):
        ends = np.array([40e-6, 900e-6]) / math.sqrt(area)
        found, _ = integrate.quad(
            lambda a, area=area, location=location: (
                1 / (1e-11 * intensity(400.0, 1e6 * a * math.sqrt(area), location) ** exponent)
            ),
            *ends,
        )
        life = growth_life(400.0, 40.0, 1e-11, exponent, final=900.0, location=location)
        assert life == pytest.approx(found, rel=1e-8)
    with pytest.raises(ValueError, match="final size"):
        growth_life(400.0, 40.0, 1e-11, 3.0, final=30.0)


def test_the_curve_of_the_porous_material():
    sound = SNCurve(strength=560.0, slope=20.0, cycles=1e7)
    law = MurakamiLimit.from_plain(560.0)  # HV 350
    curve = PorousCurve(sound, law, tensile=900.0)
    factor = 1.43 * 470 / 2 / 560  # √area = 64 µm
    assert curve.stress(1e7, 64.0) == pytest.approx(560 * factor)
    assert curve.stress(1.0, 64.0) == 900.0  # the tension test, that the pore leaves alone
    middle = 10**3.5
    assert curve.stress(middle, 64.0) == pytest.approx(
        min(560 * (1e7 / middle) ** 0.05, 900.0) * math.sqrt(factor)
    )
    assert curve.stress(1e8, 64.0) == pytest.approx(560 * 10**-0.05 * factor)
    lives = np.array([1e2, 3e4, 1e6, 5e8])
    assert curve.life(curve.stress(lives, 64.0), 64.0) == pytest.approx(lives, rel=1e-6)
    assert curve.life(curve.stress(1e13, 64.0), 64.0) == math.inf
    # specimens of three pores: the median is that of the middle one
    assert curve.quantile(1e6, [30.0, 64.0, 200.0]) == pytest.approx(curve.stress(1e6, 64.0))
    assert curve.quantile([1e5, 1e6], [30, 64, 200], 0.9)[1] < curve.stress(1e6, 64.0)
    with pytest.raises(ValueError, match="start < cycles"):
        PorousCurve(sound, law, start=1e8)
