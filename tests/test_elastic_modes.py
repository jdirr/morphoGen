"""The soft and stiff modes of a stiffness (:mod:`morphogen.homogenization.elastic_modes`,
docs/theory.md §501): closed forms of isotropic, cubic and transversely isotropic solids, the
extremal classes of pin-jointed lattices (Milton and Cherkaev 1995), and the energies."""

import numpy as np
import pytest

from morphogen.homogenization.directional import ElasticTensor
from morphogen.homogenization.elastic_modes import elastic_modes
from morphogen.lattices import affine_stiffness, effective_stiffness, lattice_structure


def _cubic(c11, c12, c44):
    c = np.zeros((6, 6))
    c[:3, :3] = c12
    c[np.arange(3), np.arange(3)] = c11
    c[np.arange(3, 6), np.arange(3, 6)] = c44
    return c


def _turned(c, seed=0):
    """A stiffness in turned axes (by its fourth-order tensor)."""
    from scipy.spatial.transform import Rotation

    r = Rotation.random(random_state=seed).as_matrix()
    return np.einsum("ia,jb,kc,ld,abcd->ijkl", r, r, r, r, ElasticTensor(c).tensor)


def test_an_isotropic_solid():
    """One mode of volume, 3 K, and five of shear, 2 G."""
    young, nu = 210.0, 0.3
    m = elastic_modes(ElasticTensor.isotropic(young, nu))
    bulk, shear = young / (3 * (1 - 2 * nu)), young / (2 * (1 + nu))
    assert np.allclose(m.moduli, [2 * shear] * 5 + [3 * bulk])
    assert [m.character(k) for k in range(6)] == ["stretch", "shear", "shear", "shear", "shear",
                                                  "volume"]  # fmt: skip
    assert np.allclose(m.volumetric, [0, 0, 0, 0, 0, 1])
    assert np.allclose(m.strains[-1], np.eye(3) / np.sqrt(3))


@pytest.mark.parametrize("turned", [False, True])
def test_a_cubic_solid(turned):
    """C11 - C12 twice, 2 C44 three times, C11 + 2 C12, whatever the axes."""
    c = _cubic(168.4, 121.4, 75.4)
    m = elastic_modes(_turned(c) if turned else c)
    assert np.allclose(m.moduli, [47.0] * 2 + [150.8] * 3 + [411.2])
    # the modes rebuild the stiffness
    w = np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
    again = (m.vectors.T * m.moduli) @ m.vectors / np.outer(w, w)
    assert np.allclose(elastic_modes(again).moduli, m.moduli)
    if not turned:
        assert np.allclose(again, c)
        assert np.allclose(m.strains[0], np.diag([-1, -1, 2]) / np.sqrt(6))
        assert np.allclose(m.strains[2], np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]]) / np.sqrt(2))


def test_notations_and_planes():
    c = _cubic(168.4, 121.4, 75.4)
    w = np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
    mandel = elastic_modes(c * np.outer(w, w), notation="mandel")
    assert np.allclose(mandel.moduli, elastic_modes(c).moduli)
    assert np.allclose(elastic_modes({"stiffness": c}).moduli, mandel.moduli)
    plane = elastic_modes(np.array([[3.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 0.5]]))
    assert plane.dimension == 2
    assert np.allclose(plane.moduli, [1.0, 2.0, 4.0])
    assert [plane.character(k) for k in range(3)] == ["shear", "shear", "volume"]


@pytest.mark.parametrize(
    "cell, name, soft",
    [("octet", "nullmode", 0), ("bcc", "bimode", 2), ("cubic", "trimode", 3),
     ("diamond", "pentamode", 5), ("kelvin", "pentamode", 5)],
)  # fmt: skip
def test_the_classes_of_lattices(cell, name, soft):
    """Slender struts bear hardly any bending: a lattice has as many soft modes as its bars,
    pinned, leave mechanisms of the mean strain."""
    s = lattice_structure((1, 1, 1), 1.0, cell, 0.01)
    h = effective_stiffness(s, {"young": 1.0, "poisson": 0.3}, joints="none")
    m = h.modes()
    assert m.extremal() == name and m.soft().sum() == soft
    assert m.summary()["extremal"] == name
    assert m.contrast == pytest.approx(m.moduli[-1] / m.moduli[0])
    # the affine estimate is above along every mode, and right for the volume
    upper = affine_stiffness(s, {"young": 1.0, "poisson": 0.3})
    assert np.linalg.eigvalsh(h.affine - h.stiffness).min() > -1e-12 * h.affine.max()
    assert m.ratios(h.affine).min() > 1 - 1e-9
    assert m.ratios(upper)[-1] == pytest.approx(1.0, rel=2e-3)


def test_the_affine_estimate():
    """The struts alone of a cubic cell: E A / a² along the axes and nothing else; of an
    octet, exact (every strut stretches)."""
    r, mat = 0.01, {"young": 1.0, "poisson": 0.3}
    c = affine_stiffness(lattice_structure((1, 1, 1), 1.0, "cubic", r), mat)
    assert np.allclose(c, np.diag([1, 1, 1, 0, 0, 0]) * np.pi * r**2)
    s = lattice_structure((1, 1, 1), 1.0, "octet", r)
    c, h = affine_stiffness(s, mat), effective_stiffness(s, mat, joints="none")
    assert np.allclose(c, h.stiffness, atol=2e-3 * c.max())


def test_the_shares_of_the_energy():
    """Under a uniaxial stress a cubic solid stores (1 / 9 K) of its energy in its volume and
    the rest in its stretches; the shares are those of the compliance."""
    c = _cubic(168.4, 121.4, 75.4)
    m = elastic_modes(c)
    young = 1 / np.linalg.inv(c)[0, 0]
    shares = m.shares([1, 0, 0, 0, 0, 0])
    assert shares.sum() == pytest.approx(1.0)
    assert shares[-1] == pytest.approx(young / (3 * 411.2))
    assert np.allclose(shares[2:5], 0.0)
    assert np.allclose(m.shares(np.diag([2.0, 0, 0])), shares)
    assert np.allclose(m.shares([0, 0, 0, 1, 1, 0])[2:5], [0.5, 0.5, 0.0])


def test_a_mechanism():
    """A lattice of pinned cubes: its shears cost nothing."""
    m = elastic_modes(np.diag([1.0, 1, 1, 0, 0, 0]))
    assert m.contrast == np.inf and m.extremal() == "trimode"
    assert m.shares([1, 1, 1, 0, 0, 0])[3:].sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="does not bear"):
        m.shares([0, 0, 0, 1, 0, 0])
    assert np.all(np.isinf(m.ratios(np.eye(6))[:3]))


def test_refusals():
    with pytest.raises(ValueError, match="6 x 6"):
        elastic_modes(np.eye(4))
    with pytest.raises(ValueError, match="negative modulus"):
        elastic_modes(np.diag([1.0, 1, 1, 1, 1, -1]))
    with pytest.raises(ValueError, match="notation"):
        elastic_modes(np.eye(6), notation="kelvin")
    with pytest.raises(ValueError, match="dimension"):
        elastic_modes(np.eye(6)).ratios(np.eye(3))
