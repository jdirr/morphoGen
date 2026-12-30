"""The corrugated laser tracks of Wang (2022) against their force curves and strain maps
(morphogen.validation.corrugated_sheets)."""

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from morphogen.laser import (
    FlowLaw,
    PlasticSheet,
    Specimen,
    pattern_test,
    track_labels,
    wang_phases,
)
from morphogen.validation import corrugated_sheets as sheets

FAST = {"element": 0.5, "max_strain": 0.1}


def stronger_steel(factor: float) -> FlowLaw:
    return FlowLaw("swift", factor * 280.0, factor * 986.0, 0.24)


def test_the_numbers_read_off_the_thesis():
    for sample, sheet in sheets.SAMPLES.items():  # the largest stress against Table 5-2
        strain, stress = sheets.force_curve(sample)
        assert stress.max() == pytest.approx(sheet.strength, rel=0.03)
        assert (np.diff(strain) > 0).all()
    assert sheets.force_curve(0)[1].max() == pytest.approx(534, rel=0.02)  # the steel alone
    for sample, averages in sheets.MAPS.items():
        seen = sheets.strain_maps(sample)
        assert seen.printed.shape == seen.correlated.shape == (len(averages), len(seen.points))
        assert seen.points[:, 1].min() > 0 and seen.points[:, 1].max() < sheets.WIDTH
        for average, printed, found in zip(averages, seen.printed, seen.correlated, strict=True):
            mean = np.sqrt(1 + 2 * average) - 1  # the average is Green and Lagrange's
            ok = np.isfinite(printed)
            assert ok.mean() > 0.75
            # over the window common to the pictures, seven tenths of a period for the sample 5
            assert printed[ok].mean() == pytest.approx(mean, abs=0.004)
            assert found.mean() == pytest.approx(mean, abs=0.006)
            assert np.sqrt(np.mean((printed - found)[ok] ** 2)) < 0.01
            if average > 0.02:  # two readings of one picture: its colours and its speckle
                assert np.corrcoef(printed[ok], found[ok])[0, 1] > 0.92
    with pytest.raises(ValueError, match="force_curve"):
        sheets.force_curve(7)
    with pytest.raises(ValueError, match="strain_maps"):
        sheets.strain_maps(3)


def test_the_laws_of_the_thesis_and_the_straight_track():
    soft, hard = (phase.law for phase in wang_phases())
    assert sheets.laws() == (soft, hard)
    strain, stress = sheets.force_curve(0)
    used = (strain >= 0.01) & (strain < 0.14)
    ratio = stress[used] / sheets.uniform_stress(soft, strain[used])
    assert ratio.min() > 0.98 and ratio.max() < 1.04
    # the closed form against finite elements, whose rows of points make the track 1.25 mm wide
    strip = Specimen("strip", 5.0, 5.0, 1.0, clamped=False, element=0.25)
    line = np.array([[-5.0, 2.5], [10.0, 2.5]])
    laws = [PlasticSheet(law) for law in (soft, hard)]
    test = pattern_test(strip, laws, track_labels([line], 1.2), max_strain=0.05, step=0.005)
    at = test.measured(0.25, 1.0, inside=False, margin=0.5).gradients[:, :, 0, 0].mean(axis=1) - 1
    wide = sheets.pulled(1, width=1.25)
    late = at > 0.01
    np.testing.assert_allclose(wide.stress(at[late]), test.force[late] / 5, rtol=3e-3)
    assert wide.maps is None
    voce = FlowLaw("voce", 1000.0, 300.0, 30.0)  # any law, made stronger as a whole
    alone = [sheets.pulled(1, width=5.0, track=voce, strength=v).stress(0.05) for v in (1, 1.1)]
    assert alone[1] / alone[0] == pytest.approx(1.1, abs=3e-3)
    with pytest.raises(ValueError, match="corrugated"):
        wide.fit(sheets.strain_maps(4), 0)


def test_a_map_laid_on_itself_gives_its_track_back():
    made = sheets.pulled(4, offsets=(0.3,), **FAST)
    seen = sheets.strain_maps(4)
    x, y = seen.points.T
    along = ((x / 0.98 + 4.0) % 15.0) / 0.25 + 0.5
    known = map_coordinates(made._maps(0.06)[0], [along, y / 0.25 - 0.5], order=1, mode="nearest")
    fake = sheets.StrainMaps(4, (0.06,), seen.points, known[None], known[None])
    fit = sheets.pulled(4, offsets=(0.1, 0.3, 0.5), **FAST).fit(fake, 0)
    assert fit.error < 2e-4 and fit.contrast == pytest.approx(1, abs=0.01)
    assert (fit.offset, fit.phase, fit.scale) == pytest.approx((0.3, 4.0, 0.98), abs=0.02)
    assert fit.mean == pytest.approx(0.06, abs=1e-4)


def test_the_maps_take_the_track_of_the_thesis_and_not_a_stronger_one():
    seen = sheets.strain_maps(4)
    thesis = sheets.pulled(4, offsets=(0.44,), **FAST)
    strong = sheets.pulled(4, offsets=(0.44,), strength=1.4, **FAST)
    both = sheets.pulled(4, offsets=(0.44,), strength=1.19, matrix=stronger_steel(1.19), **FAST)
    for printed in (False, True):  # the two readings, at a mean strain of 0.09
        good, bad, alike = (v.fit(seen, 3, printed=printed) for v in (thesis, strong, both))
        assert good.error < 0.0105 and good.correlation > 0.98
        assert 0.85 < good.contrast < 1.05
        assert bad.error > 1.6 * good.error and bad.contrast < 0.87
        assert alike.error == pytest.approx(good.error, abs=5e-4)  # the level does not show
        assert alike.contrast == pytest.approx(good.contrast, abs=0.02)


def test_the_forces_ask_for_a_factor_common_to_the_two_metals():
    def ratio(sample, **options):
        measured = np.interp(0.045, *sheets.force_curve(sample))
        return measured / sheets.pulled(sample, **FAST, **options).stress(0.045)

    for sample in (1, 3, 4, 6):
        assert 1.17 < ratio(sample) < 1.24
        both = ratio(sample, strength=1.19, matrix=stronger_steel(1.19))
        assert both == pytest.approx(1, abs=0.04)
    assert ratio(1, strength=1.4) == pytest.approx(1, abs=0.02)  # enough for the straight track
    assert ratio(6, strength=1.4) > 1.1  # not for the corrugated one
    assert 1.05 < ratio(6, width=1.35) < 1.16  # the whole zone changed by the laser


def test_errors():
    with pytest.raises(ValueError, match="pulled: one of"):
        sheets.pulled(0)
    with pytest.raises(ValueError, match="increasing"):
        sheets.pulled(4, offsets=(0.3, 0.1))
