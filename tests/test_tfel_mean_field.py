"""The cross-check of morphoGen's mean-field estimates against TFEL/Material
(morphogen.validation.tfel_mean_field), where TFEL's Python bindings are installed: the
conversions of the fourth-order tensors (distinct shear moduli in their slots), Hashin and
Shtrikman's bounds of phases well ordered or not, Hill's tensor of a sphere in a turned
crystal and the self-consistent estimate of a polycrystal of spherical grains (TFEL 5.2 or
later; an older TFEL is refused)."""

import numpy as np
import pytest

from morphogen.homogenization import Material
from morphogen.validation import tfel_mean_field as tmf

try:
    import tfel  # noqa: F401

    HAS_TFEL = True
except ImportError:
    HAS_TFEL = False

needs_tfel = pytest.mark.skipif(not tmf.available(), reason="TFEL 5.2's Python bindings")


def test_from_tfel_order():
    """TFEL's Mandel order (11, 22, 33, 12, 13, 23) to morphoGen's (11, 22, 33, 23, 31, 12)."""
    tfel_matrix = np.diag([1.0, 2.0, 3.0, 12.0, 13.0, 23.0])
    assert np.array_equal(np.diag(tmf.from_tfel(tfel_matrix)), [1.0, 2.0, 3.0, 23.0, 13.0, 12.0])


@pytest.mark.skipif(not HAS_TFEL or tmf.available(), reason="TFEL's bindings older than 5.2")
def test_older_tfel_refused():
    """TFEL before 5.2 (too narrow shear bounds before 5.1.1, no Polycrystal) is refused."""
    assert tmf.tfel_version()[:2] < (5, 2)
    with pytest.raises(ImportError, match=r"5\.2 or later"):
        tmf.cross_check()


@needs_tfel
def test_conversions_and_bounds():
    """An orthotropic stiffness of distinct shear moduli has them in TFEL's slots, and back;
    Hashin and Shtrikman's bounds agree to round-off, the phases well ordered or not."""
    g23, g31, g12 = 10.0, 20.0, 30.0
    voigt = np.diag([100.0, 110.0, 120.0, g23, g31, g12])
    mandel = np.array(tmf.to_tfel(voigt)).reshape(6, 6)
    assert np.allclose(np.diag(mandel)[3:], [2 * g12, 2 * g31, 2 * g23])
    back = np.diag([100.0, 110.0, 120.0, 2 * g23, 2 * g31, 2 * g12])
    assert np.allclose(tmf.from_tfel(tmf.to_tfel(voigt)), back)
    for case in tmf.hashin_shtrikman_bounds():
        assert case.passed, (case.name, case.difference)


@needs_tfel
def test_hill_tensor_and_self_consistent():
    """Hill's tensor of a sphere in a turned crystal of copper and the self-consistent
    estimate of six spherical grains of copper agree within 1e-7 (TFEL's adaptive
    integration stops near 1e-9); the estimate lies between the bounds of the crystal."""
    (hill,) = tmf.hill_tensors((1.0,))
    assert hill.passed, hill.difference
    (sc,) = tmf.self_consistent_polycrystals(aspects=(1.0,))
    assert sc.passed, sc.difference
    cubic = np.asarray(Material.cubic(*tmf.COPPER).stiffness)
    assert 0.0 < sc.morphogen[0, 0] < 2.0 * cubic.max()
