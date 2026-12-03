"""Bounds and estimates of the effective laws of generalized continua
(morphogen.continua.estimates): the decoupled cell problems lie between the Voigt and
Reuss bounds, the curvature modulus of plane Cosserat composites within the bounds of
Hashin & Shtrikman, and the checkerboard gives Dykhne's exact value."""

import numpy as np
import pytest

from morphogen.continua import CosseratElasticity, MicromorphicElasticity
from morphogen.continua.estimates import (
    dykhne,
    hashin_shtrikman,
    mori_tanaka,
    self_consistent,
    voigt_reuss,
)
from morphogen.continua.homogenization import generalized_cell
from morphogen.continua.meshes import graded, tensor_mesh

A = CosseratElasticity(1.0, 0.5, 0.5, 0.0, 0.01, 0.01)
B = CosseratElasticity(10.0, 5.0, 5.0, 0.0, 0.2, 0.2)


def _square_inclusion(f, n=12):
    half = 0.5 * np.sqrt(f)
    xs = np.concatenate([np.linspace(-0.5, -half, 4)[:-1], np.linspace(-half, half, n + 1)[:-1],
                         np.linspace(half, 0.5, 4)])  # fmt: skip
    return tensor_mesh(xs, xs, lambda c: (np.abs(c) < half).all(axis=1).astype(int))


def test_estimates_of_conduction():
    lo, hi = hashin_shtrikman(1.0, 10.0, 0.3)
    assert lo < hi
    assert np.isclose(mori_tanaka(1.0, 10.0, 0.3), lo)  # stiff inclusions: the lower bound
    assert np.isclose(mori_tanaka(10.0, 1.0, 0.7), hi)  # soft inclusions: the upper bound
    sc = self_consistent(1.0, 10.0, 0.3)
    assert lo < sc < hi
    assert np.isclose(self_consistent(1.0, 10.0, 0.5), dykhne(1.0, 10.0))
    for d in (2, 3):  # the self-consistent equation holds
        k = self_consistent(2.0, 7.0, 0.4, d)
        assert abs(0.6 * (2 - k) / (2 + (d - 1) * k) + 0.4 * (7 - k) / (7 + (d - 1) * k)) < 1e-12


@pytest.mark.parametrize("law_a, law_b", [
    (A, B),
    (MicromorphicElasticity.simplified(1.0, 0.5, 1.0, 1.0, 0.5, 0.01, 0.02),
     MicromorphicElasticity.simplified(10.0, 5.0, 10.0, 10.0, 5.0, 0.1, 0.2)),
])  # fmt: skip
def test_the_decoupled_cell_lies_between_voigt_and_reuss(law_a, law_b):
    mesh = _square_inclusion(0.4)
    eff = generalized_cell(mesh, {0: law_a, 1: law_b}, method="asymptotic").primary
    f = float(np.mean(mesh.phase))  # elements of equal areas? use the true fractions:
    areas = np.abs(mesh.areas())
    f = float(areas[mesh.phase == 1].sum() / areas.sum())
    upper, lower = voigt_reuss([law_a, law_b], [1 - f, f])
    assert np.linalg.eigvalsh(upper - eff).min() > -1e-10 * np.abs(upper).max()
    assert np.linalg.eigvalsh(eff - lower).min() > -1e-10 * np.abs(upper).max()


def test_cosserat_curvature_modulus_within_hashin_shtrikman():
    mesh = _square_inclusion(0.4)
    eff = generalized_cell(mesh, {0: A, 1: B}, method="asymptotic").cosserat_moduli()
    lo, hi = hashin_shtrikman(0.02, 0.4, 0.4)
    assert lo < eff["C3131"] < hi
    assert np.isclose(eff["C3131"], eff["C3232"])  # square symmetry: isotropic in the plane


def test_cosserat_checkerboard_has_the_curvature_modulus_of_dykhne():
    """The curvature cell problem of a Cosserat checkerboard is a plane conduction problem:
    its modulus tends to (C1 C2)^½ from above (the elements bound the energy), on meshes
    graded towards the corners of the squares, where the gradients are singular."""
    soft = CosseratElasticity(1.0, 0.5, 0.5, 0.0, 0.01, 0.01)
    stiff = CosseratElasticity(10.0, 5.0, 5.0, 0.0, 0.04, 0.04)
    errors = []
    for n, ratio in ((8, 1.25), (16, 1.12)):
        half = graded(0.0, 0.25, n, ratio)
        xs = np.unique(np.round(np.concatenate([half, 0.5 - half, 0.5 + half, 1.0 - half]), 14))
        mesh = tensor_mesh(xs, xs, lambda c: ((c[:, 0] < 0.5) ^ (c[:, 1] < 0.5)).astype(int))
        eff = generalized_cell(mesh, {0: soft, 1: stiff}, method="asymptotic").cosserat_moduli()
        errors.append(eff["C3131"] / dykhne(0.02, 0.08) - 1)
    assert 0 < errors[1] < errors[0] and errors[1] < 5e-3
