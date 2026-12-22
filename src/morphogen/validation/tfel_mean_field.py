"""morphoGen's mean-field estimates against those of TFEL/Material (theory notes §335): the
homogenization of TFEL 5.2's Python bindings (``tfel.material.homogenization``, which
conda-forge's ``mfront`` package installs), run where they are installed; morphoGen ships
none of it.

**The cases** (:func:`cross_check`):

* Hill's polarization tensor of spheroids of aspects 0.2, 1 and 5 along the axis 3 in a
  crystal of copper turned by the Euler angles (30°, 40°, 50°): morphoGen's
  :func:`~morphogen.homogenization.polycrystal.polarization_tensor` against TFEL's
  ``computeAnisotropicHillTensor`` (:func:`hill_tensors`);
* the self-consistent estimate of polycrystals of copper of random orientations, of
  spherical grains and of spheroids of aspect 3 along the axis 3: morphoGen's
  :func:`~morphogen.homogenization.polycrystal.self_consistent` against TFEL's
  ``computeSelfConsistentScheme`` of a ``Polycrystal`` (:func:`self_consistent_polycrystals`);
* Hashin and Shtrikman's bounds of the bulk and shear moduli of isotropic phases, well
  ordered or not (the stiffest phase in bulk not the stiffest in shear): morphoGen's
  :func:`~morphogen.homogenization.bounds.hashin_shtrikman_bulk` and
  :func:`~morphogen.homogenization.bounds.hashin_shtrikman_shear` against TFEL's
  ``computeIsotropicHashinShtrikmanBounds3D`` (:func:`hashin_shtrikman_bounds`).

**Conventions.** TFEL's fourth-order tensors (``ST2toST23D``) are in Mandel's notation in
the order (11, 22, 33, 12, 13, 23), morphoGen's in Voigt's notation in the order (11, 22,
33, 23, 31, 12): :func:`to_tfel` and :func:`from_tfel` convert them (in Mandel's notation,
morphoGen's order). Hill's tensor is compared in the convention of compliances, in Mandel's
notation. A grain of TFEL 5.2 (``Grain``, an ``OrientedDistribution``) takes its stiffness in
its local basis ``(n_a, n_b, n_a × n_b)``, ``n_a`` the axis of its spheroid (TFEL 5.2 rotates
it to the global basis: before, it was taken as global, TFEL's issue 1299): the
stiffnesses of morphoGen's grains, in the axes of the sample, are turned to that basis. TFEL
before 5.1.1 gave too narrow bounds of the shear modulus of phases that are not well
ordered: the check asks TFEL 5.2 (the ``Polycrystal`` came with it too).

**Costs.** TFEL integrates Hill's tensor of a spheroid in an anisotropic medium by
iterations of an adaptive rule: 10 to 70 s a tensor, 50 to 100 s a self-consistent
estimate of six grains; a scheduled job of the CI runs it (``programs.yml``).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import numpy as np

from morphogen.homogenization import polycrystal as pc
from morphogen.homogenization.materials import (
    Material,
    rotate_stiffness,
    tensor4_to_voigt,
    voigt_to_tensor4,
)

#: TFEL's index of each of morphoGen's components (11, 22, 33, 23, 31, 12) in Mandel's notation
_TFEL_ORDER = np.array([0, 1, 2, 5, 4, 3])
#: The cubic elastic constants of copper (MPa): C11, C12, C44
COPPER = (168.4e3, 121.4e3, 75.4e3)
#: The tolerances of the cases (relative to the largest component): TFEL's adaptive
#: integration of Hill's tensors stops near 1e-9
TOLERANCES = {"hill_tensor": 1e-7, "self_consistent": 1e-7, "hashin_shtrikman": 1e-12}
#: Sets of isotropic phases (fractions, bulk moduli, shear moduli) of the bounds
HASHIN_SHTRIKMAN = {
    "well ordered": ((0.3, 0.5, 0.2), (10.0, 50.0, 200.0), (5.0, 30.0, 120.0)),
    "not well ordered": ((0.4, 0.6), (200.0, 20.0), (10.0, 80.0)),
    "three, crossed": ((0.2, 0.3, 0.5), (160.0, 40.0, 90.0), (20.0, 70.0, 45.0)),
}


def _tfel():
    try:
        return importlib.import_module("tfel.material.homogenization"), importlib.import_module(
            "tfel.math"
        )
    except ImportError:
        raise ImportError(
            "the cross-check needs TFEL's Python bindings (conda install -c conda-forge mfront)"
        ) from None


def tfel_version() -> tuple[int, ...] | None:
    """The version of TFEL's Python bindings (``tfel.getTFELVersion()``), or None without
    them."""
    try:
        text = importlib.import_module("tfel").getTFELVersion()
    except (ImportError, AttributeError):
        return None
    digits = []
    for part in str(text).split("."):
        number = "".join(c for c in part if c.isdigit())
        if not number:
            break
        digits.append(int(number))
    return tuple(digits) or None


def available() -> bool:
    """Whether TFEL's Python bindings of version 5.2 or later can be imported."""
    try:
        _tfel()
    except ImportError:
        return False
    version = tfel_version()
    return version is not None and version[:2] >= (5, 2)


def to_tfel(stiffness):
    """TFEL's ``ST2toST23D`` of a Voigt matrix of morphoGen (6 x 6, its order)."""
    _, tm = _tfel()
    mandel = pc.to_mandel(np.asarray(stiffness, dtype=float))
    return tm.ST2toST23D(np.ascontiguousarray(mandel[np.ix_(_TFEL_ORDER, _TFEL_ORDER)]))


def from_tfel(tensor) -> np.ndarray:
    """The Mandel matrix (6 x 6, morphoGen's order) of TFEL's ``ST2toST23D``."""
    m = np.array(tensor, dtype=float).reshape(6, 6)
    out = np.empty((6, 6))
    out[np.ix_(_TFEL_ORDER, _TFEL_ORDER)] = m
    return out


def _relative(mine, theirs) -> float:
    return float(np.abs(np.asarray(mine) - np.asarray(theirs)).max() / np.abs(theirs).max())


@dataclass(frozen=True)
class Case:
    """A case of the cross-check: its name, the difference of morphoGen's and TFEL's values
    (relative to the largest of TFEL's), its tolerance, both values and the seconds
    each took."""

    name: str
    difference: float
    tolerance: float
    morphogen: object
    tfel: object
    seconds: tuple[float, float]

    @property
    def passed(self) -> bool:
        return self.difference <= self.tolerance

    def summary(self) -> dict:
        return {"difference": self.difference, "tolerance": self.tolerance,
                "passed": self.passed, "seconds": list(self.seconds)}  # fmt: skip


def copper(euler=(30.0, 40.0, 50.0)) -> np.ndarray:
    """The stiffness of a crystal of copper (:data:`COPPER`) turned by the Euler angles
    ``euler`` (degrees), in the axes of the sample (Voigt)."""
    cubic = np.asarray(Material.cubic(*COPPER).stiffness, dtype=float)
    return rotate_stiffness(cubic, np.asarray(euler, dtype=float))


def hill_tensors(aspects=(0.2, 1.0, 5.0), *, euler=(30.0, 40.0, 50.0),
                 max_iterations: int = 20) -> list[Case]:  # fmt: skip
    """Hill's polarization tensor of spheroids of semi-axes ``(1, 1, aspect)`` along the
    axis 3 in a turned crystal of copper: morphoGen's (its default rule) against TFEL's
    ``computeAnisotropicHillTensor`` (``max_iterations`` of its integration)."""
    import time

    h, tm = _tfel()
    c = copper(euler)
    out = []
    for aspect in aspects:
        t0 = time.perf_counter()
        p = pc.polarization_tensor(c, aspect, axis=2)
        # the convention of compliances to Mandel's notation
        mine = p / np.outer(pc._ENGINEERING, pc._ENGINEERING) * np.outer(pc._ROOT2, pc._ROOT2)
        t1 = time.perf_counter()
        e3, e1 = tm.TVector3D(np.array([0.0, 0.0, 1.0])), tm.TVector3D(np.array([1.0, 0.0, 0.0]))
        theirs = from_tfel(h.computeAnisotropicHillTensor(to_tfel(c), e3, float(aspect), e1, 1.0,
                                                          1.0, int(max_iterations)))  # fmt: skip
        t2 = time.perf_counter()
        out.append(Case(f"hill_tensor_aspect_{aspect:g}", _relative(mine, theirs),
                        TOLERANCES["hill_tensor"], mine, theirs, (t1 - t0, t2 - t1)))  # fmt: skip
    return out


def _grain_basis(axis: int) -> np.ndarray:
    """The local basis of TFEL's grains, ``(n_a, n_b, n_a × n_b)``, ``n_a`` along ``axis``."""
    e = np.eye(3)
    a, b = e[axis], e[(axis + 1) % 3]
    return np.array([a, b, np.cross(a, b)])


def self_consistent_polycrystals(n_grains: int = 6, aspects=(1.0, 3.0), *, seed: int = 3,
                                 axis: int = 2) -> list[Case]:  # fmt: skip
    """The self-consistent estimate of ``n_grains`` crystals of copper of random orientations
    (``seed``), of equal shares, spheres or spheroids of ``aspects`` along ``axis``:
    morphoGen's against TFEL's ``computeSelfConsistentScheme`` of a ``Polycrystal`` (its
    grains' stiffnesses turned to their local bases, the scheme anisotropic, from Voigt's
    mean)."""
    import time

    from morphogen.orientations import random_orientations

    h, tm = _tfel()
    rng = np.random.default_rng(seed)
    cubic = np.asarray(Material.cubic(*COPPER).stiffness, dtype=float)
    stiffnesses = rotate_stiffness(cubic, random_orientations(rng, n_grains))
    weights = np.full(n_grains, 1.0 / n_grains)
    basis = _grain_basis(axis)
    local = [tensor4_to_voigt(np.einsum("ai,bj,ck,dl,ijkl->abcd", basis, basis, basis, basis,
                                        voigt_to_tensor4(c), optimize=True))
             for c in stiffnesses]  # fmt: skip
    out = []
    for aspect in aspects:
        t0 = time.perf_counter()
        mine = pc.to_mandel(pc.self_consistent(stiffnesses, weights, aspect=aspect, axis=axis,
                                               tol=1e-12).stiffness)  # fmt: skip
        t1 = time.perf_counter()
        poly = h.Polycrystal()
        shape = h.Sphere() if aspect == 1.0 else h.Spheroid(float(aspect), 1.0)
        for k in range(n_grains):
            poly.addGrain(h.Grain(shape, float(weights[k]), to_tfel(local[k]),
                                  tm.TVector3D(basis[0]), tm.TVector3D(basis[1])))  # fmt: skip
        scheme = h.computeSelfConsistentScheme(poly, 1e-12, to_tfel(stiffnesses.mean(axis=0)),
                                               False, 12)  # fmt: skip
        theirs = from_tfel(scheme.homogenized_stiffness)
        t2 = time.perf_counter()
        name = f"self_consistent_aspect_{aspect:g}"
        out.append(Case(name, _relative(mine, theirs), TOLERANCES["self_consistent"], mine,
                        theirs, (t1 - t0, t2 - t1)))  # fmt: skip
    return out


def hashin_shtrikman_bounds(cases=None) -> list[Case]:
    """Hashin and Shtrikman's bounds (lower and upper, bulk then shear) of sets of
    isotropic phases (:data:`HASHIN_SHTRIKMAN`: name to fractions, bulk and shear moduli):
    morphoGen's against TFEL's ``computeIsotropicHashinShtrikmanBounds3D``."""
    import time

    from morphogen.homogenization.bounds import hashin_shtrikman_bulk, hashin_shtrikman_shear

    h, _ = _tfel()
    out = []
    for name, (f, k, mu) in (cases or HASHIN_SHTRIKMAN).items():
        t0 = time.perf_counter()
        mine = np.array([*hashin_shtrikman_bulk(f, k, mu), *hashin_shtrikman_shear(f, k, mu)])
        t1 = time.perf_counter()
        (kl, ml), (ku, mu_u) = h.computeIsotropicHashinShtrikmanBounds3D(list(f), list(k), list(mu))
        theirs = np.array([kl, ku, ml, mu_u])
        t2 = time.perf_counter()
        out.append(Case(f"hashin_shtrikman_{name.replace(' ', '_').replace(',', '')}",
                        _relative(mine, theirs), TOLERANCES["hashin_shtrikman"], mine, theirs,
                        (t1 - t0, t2 - t1)))  # fmt: skip
    return out


def cross_check(*, quick: bool = False) -> dict[str, Case]:
    """All the cases (:func:`hill_tensors`, :func:`self_consistent_polycrystals`,
    :func:`hashin_shtrikman_bounds`); ``quick``: the sphere and the spheroid of aspect 5
    only, and the spherical grains (a few minutes instead of five)."""
    if not available():
        raise ImportError(
            f"the cross-check needs TFEL's Python bindings of version 5.2 or later (found "
            f"{tfel_version()}): conda install -c conda-forge 'mfront>=5.2'"
        )
    cases = [
        *hill_tensors((1.0, 5.0) if quick else (0.2, 1.0, 5.0)),
        *self_consistent_polycrystals(aspects=(1.0,) if quick else (1.0, 3.0)),
        *hashin_shtrikman_bounds(),
    ]
    return {case.name: case for case in cases}
