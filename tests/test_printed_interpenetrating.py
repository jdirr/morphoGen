"""The printed composites of PLA and polyurethane (theory notes, §476): the readings of the article
against what its text states, the cells against its drawings, and the computations stored against
bounds and against a computation made again."""

import numpy as np
import pytest

from morphogen.validation import printed_interpenetrating as ip
from morphogen.validation.factorial import factorial_anova

FACTORS = ("topology", "grade", "fraction")


def _mean(name, grade, fraction):
    return np.mean([r[name] for r in ip.tests()
                    if r["grade"] == grade and r["fraction"] == fraction])  # fmt: skip


def test_the_readings_have_the_averages_of_the_article():
    """Over the four topologies, at 20 and 50 % of PLA (the text of the article)."""
    assert len(ip.tests()) == 48 and len(ip.tests(lattices=True)) == 16
    stated = {
        "modulus": {"85A": (111, 547), "95A": (210, 564), "64D": (316, 724)},
        "energy": {"85A": (4.87, 13.8), "95A": (9.52, 17.2), "64D": (14.6, 22.0)},
    }
    for name, grades in stated.items():
        for grade, values in grades.items():
            found = [_mean(name, grade, fraction) for fraction in (0.2, 0.5)]
            assert found == pytest.approx(values, rel=0.01), (name, grade)
    with pytest.raises(ValueError, match="one of the properties"):
        ip.specimens("density")


def test_the_analysis_of_variance_of_the_article():
    """Its counts of significant differences between two grades, and their sizes (%), from the
    means and the standard deviations alone."""
    rows = ip.specimens("modulus")
    assert len(rows) == 144
    first = [r["modulus"] for r in rows[:3]]
    assert np.std(first, ddof=1) == pytest.approx(ip.tests()[0]["modulus_sd"])
    for name, significant in (("modulus", 13), ("yield_stress", 9), ("mean_stress", 16),
                              ("energy", 16)):  # fmt: skip
        found = factorial_anova(ip.specimens(name), name, FACTORS, log=True, covariance="HC3",
                                tests=28)  # fmt: skip
        assert found.residual_df == 96 and all(t.adjusted < 1e-3 for t in found.terms)
        pairs = found.compare("grade", within=("topology", "fraction"), tests=192)
        hard = [p for p in pairs if (p.first, p.second) == ("85A", "95A")]
        # (one pair more or less: a pixel of the figure decides of the closest ones)
        assert abs(sum(p.adjusted < 0.05 for p in hard) - significant) <= 1, name
        if name == "energy":
            ratios = [100 * (p.effect - 1) for p in hard]
            assert (min(ratios), max(ratios)) == pytest.approx((17, 127), abs=2)


def test_the_cells():
    for topology, walls in ip.WALLS.items():
        for fraction, wall in zip(ip.FRACTIONS, walls, strict=True):
            assert ip.lattice(topology, fraction).wall_thickness == wall
    image = ip.image("gyroid", 0.3, 20)
    assert image.data.shape == (20, 20, 20) and image.data.mean() == pytest.approx(0.3)
    # the voxels kept are the sheet itself: about as many as their centres in the sheet
    micro = ip.lattice("gyroid", 0.3).generate(image.domain())
    assert micro.voxelize(48).data.mean() == pytest.approx(0.3, abs=0.01)
    laws = ip.materials("95A", plastic=True)
    assert laws[1].young == 2109.42 and laws[0].plasticity.hardening > 0.0
    for wrong in (("cube", 0.3), ("gyroid", 0.25)):
        with pytest.raises(ValueError, match="one of"):
            ip.lattice(*wrong)
    with pytest.raises(ValueError, match="grade"):
        ip.materials("75A")


def test_the_results_stored():
    """Every design, its moduli between bounds: the phases alone below the bonded composite, which
    is between the means of Reuss and of Voigt; the energy of the PLA below the whole."""
    rows = ip.computed()
    assert {tuple(r[k] for k in FACTORS) for r in rows} == {
        tuple(r[k] for k in FACTORS) for r in ip.tests()
    }
    for row in rows:
        f = row["fraction"]
        stiff, soft = (ip.SOLIDS[n].modulus[0] for n in ("PLA", row["grade"]))
        voigt, reuss = f * stiff + (1 - f) * soft, 1.0 / (f / stiff + (1 - f) / soft)
        assert row["sum"] == pytest.approx(row["lattice"] + row["filler"], rel=1e-3)
        assert max(reuss, row["sum"]) < row["bonded"] < voigt
        assert 0.2 < row["pla_share"] < 0.9
    rows[0]["energy"] = 0.0
    assert ip.computed()[0]["energy"] > 0.0  # (copies)


def test_a_design_computed_again():
    """On a coarse grid, a few per cent from the result stored."""
    row, = ip.campaign([("gyroid", 0.4, "95A")], voxels=24, crushed=12, steps=6)  # fmt: skip
    kept = next(r for r in ip.computed() if all(r[k] == row[k] for k in FACTORS))
    assert set(row) == set(kept)
    for name in ("lattice", "filler", "bonded", "mean_stress", "energy", "pla_share"):
        assert row[name] == pytest.approx(kept[name], rel=0.08), name
