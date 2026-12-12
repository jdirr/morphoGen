"""The Laguerre models of the cells of foams of Redenbach (2009): the tables of the paper,
its fits of two open foams reproduced from its polynomials, and the cells of the
``laguerre`` tessellations of force-biased packings against them."""

import numpy as np
import pytest

import morphogen as mg
from morphogen.distributions import Gamma, LogNormal, RadiusOfVolume
from morphogen.validation import redenbach as rd

CUBE = mg.Domain.cube(1.0, periodic=True)


def _cells(law, fraction, c, n, seed=1):
    volume = LogNormal(1.0, c) if law == "lognormal" else Gamma(1.0, c)
    model = mg.models.Laguerre(
        n_cells=n,
        germs="packing",
        packing_method="force_biased",
        packing_fraction=fraction,
        radius=RadiusOfVolume(volume),
    )
    return model.generate(CUBE, seed=seed).cell_statistics()


def test_the_fits_of_the_foams():
    """Sec. 5: the eight models fitted to the aluminium and polymer foams (on the eight
    moments or the four means), from the polynomials of Tables 6-7 and the moments of
    Tables 3-4 (the paper prints 0.192 for the gamma fit of the aluminium on its means,
    0.191 here); the models of Table 3 at the fitted values."""
    for (foam, law, which), (fraction, c) in rd.FITS.items():
        f, cf, d, model = rd.fit_foam(rd.FOAMS[foam], law, means_only=which == "means")
        assert f == fraction and cf == pytest.approx(c, abs=0.0015)
        assert d < (0.3 if which == "all" else 0.04)
    _, _, d, model = rd.fit_foam(rd.FOAMS["aluminium"], "lognormal")
    assert d == pytest.approx(0.114, abs=0.001)
    table3 = (20.174, 2.751, 39.854, 3.423, 3.705, 0.179, 14.164, 1.298)
    assert model == pytest.approx(np.array(table3), rel=0.004)


def test_the_polynomials_against_the_tables():
    """The polynomials of Tables 6-7 give the means and standard deviations of the numbers
    of faces of Table 1 within their residuals; the edges per face of Table 2 follow
    the relation of normal tessellations ``6 - 12 / F̄_C``; the values of cells of unit
    mean volume."""
    for (law, fraction, c), (mean, std, *_) in rd.FACES.items():
        if law == "poisson_voronoi":
            assert rd.face_relation(mean) == pytest.approx(rd.FACE_EDGES[(law, None, None)][0],
                                                           abs=0.001)  # fmt: skip
            continue
        assert float(rd.polynomial(law, "mean_F", fraction, c)) == pytest.approx(mean, abs=0.03)
        assert float(rd.polynomial(law, "std_F", fraction, c)) == pytest.approx(std, abs=0.05)
        edges = rd.FACE_EDGES[(law, fraction, c)][0]
        assert rd.face_relation(mean) == pytest.approx(edges, abs=0.01)
    values = rd.scale_free("lognormal", 0.6, 0.2)
    expected = (0.160, 5.372, 0.537, 1.360, 0.074, 14.15, 1.40)
    assert list(values.values()) == pytest.approx(expected, abs=0.006)
    values = rd.scale_free("gamma", 0.3, 2.0)
    expected = (1.107, 5.121, 3.022, 1.315, 0.328, 13.79, 6.52)
    assert list(values.values()) == pytest.approx(expected, abs=0.006)
    assert rd.model_moments("gamma", 0.6, 1.0)[0] == 1.0 / rd.CELLS
    with pytest.raises(ValueError, match="law"):
        rd.polynomial("weibull", "mean_F", 0.3, 0.2)
    with pytest.raises(ValueError, match="fraction"):
        rd.polynomial("gamma", "mean_F", 0.35, 0.2)
    with pytest.raises(ValueError, match="characteristic"):
        rd.polynomial("gamma", "mean_E", 0.3, 0.2)


def test_laguerre_cells_against_the_paper():
    """The cells of 1000 force-biased spheres of lognormal volumes, CV 0.2, at 60 %: the
    scale-free characteristics of the polynomials of the paper (10 000 cells, five
    realizations), the edges per face of Table 2."""
    stats = _cells("lognormal", 0.6, 0.2, 1000)
    ours = rd.compare(stats, "lognormal", 0.6, 0.2)
    assert ours["mean_faces"][0] == pytest.approx(ours["mean_faces"][1], abs=0.25)
    assert ours["std_faces"][0] == pytest.approx(ours["std_faces"][1], abs=0.2)
    assert ours["cv_volume"][0] == pytest.approx(ours["cv_volume"][1], abs=0.02)
    assert ours["mean_area"][0] == pytest.approx(ours["mean_area"][1], abs=0.03)
    assert ours["mean_width"][0] == pytest.approx(ours["mean_width"][1], abs=0.01)
    assert stats["face_edges"].mean() == pytest.approx(rd.FACE_EDGES[("lognormal", 0.6, 0.2)][0],
                                                       abs=0.03)  # fmt: skip
    moments = rd.cell_moments(stats)
    assert moments[0] == pytest.approx(1e-3) and moments[6] == ours["mean_faces"][0]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("law", "fraction", "c"),
    [
        ("lognormal", 0.3, 0.2),
        ("lognormal", 0.6, 0.2),
        ("lognormal", 0.3, 2.0),
        ("lognormal", 0.6, 2.0),
        ("gamma", 0.6, 2.0),
    ],
)
def test_laguerre_cells_against_tables_1_and_2(law, fraction, c):
    """The cells of 4000 force-biased spheres at the corners of the design: the numbers of
    faces and of edges per face of Tables 1 and 2, the scale-free characteristics of the
    polynomials (10 000 cells and five realizations in the paper)."""
    stats = _cells(law, fraction, c, 4000)
    ours = rd.compare(stats, law, fraction, c)
    mean, std, *_ = rd.FACES[(law, fraction, c)]
    assert ours["mean_faces"][0] == pytest.approx(mean, abs=0.3)
    assert ours["std_faces"][0] == pytest.approx(std, rel=0.1)
    edges, *_ = rd.FACE_EDGES[(law, fraction, c)]
    assert stats["face_edges"].mean() == pytest.approx(edges, abs=0.03)
    assert ours["cv_volume"][0] == pytest.approx(ours["cv_volume"][1], rel=0.12)
    assert ours["mean_area"][0] == pytest.approx(ours["mean_area"][1], rel=0.015)
    assert ours["mean_width"][0] == pytest.approx(ours["mean_width"][1], rel=0.015)
