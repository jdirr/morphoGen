"""Digital volume correlation (morphogen.imaging.correlation): grids of subsets, the
compatible field fitted in the metric of their Hessians, the median test, strains, series;
checked on affine fields, which every step must reproduce exactly, and on rendered images
of beads deformed by known fields."""

from __future__ import annotations

import numpy as np
import pytest

import morphogen as mg
from morphogen.imaging import correlation as C
from morphogen.imaging import deformations as dfm
from morphogen.imaging import optics
from morphogen.imaging.render import Beads, Imaging, bead_centres, render


@pytest.fixture(scope="module")
def beads():
    domain = mg.Domain.cube(48.0, periodic=True)
    centres = bead_centres(domain, density=0.012, min_distance=3.0, seed=4)
    return Beads(centres, domain, brightness=0.6, background=0.2)


def _image(beads, deformation=None):
    return (
        render(
            beads, imaging=Imaging(psf=optics.PointSpread(1.3)), shape=48, deformation=deformation
        ).data
        * 255.0
    )


def _affine_field(dims=(5, 4, 6), step=6, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.normal(0, 0.02, (3, 3))
    t = rng.normal(0, 0.5, 3)
    axes = [10 + step * np.arange(n) for n in dims]
    pts = np.stack([a.ravel() for a in np.meshgrid(*axes, indexing="ij")], axis=1)
    n = len(pts)
    hess = np.empty((n, 12, 12))
    for i in range(n):
        a = rng.normal(size=(12, 12))
        hess[i] = a @ a.T + 12 * np.eye(12)
    field = C.Field(
        points=pts,
        shape=dims,
        step=step,
        subset=11,
        displacement=t + pts @ g.T,
        gradient=np.broadcast_to(g, (n, 3, 3)).copy(),
        valid=np.ones(n, bool),
        zncc=np.ones(n),
        hessian=hess,
    )
    return field, g, t


def test_the_compatible_field_of_an_affine_field_is_itself():
    local, _, _ = _affine_field()
    fit = C.compatible(local)
    np.testing.assert_allclose(fit.displacement, local.displacement, atol=1e-8)
    np.testing.assert_allclose(fit.gradient, local.gradient, atol=1e-9)
    # a rejected node, its values wrong, takes the field of its neighbours
    bad = local.valid.copy()
    bad[17] = False
    corrupt = local.displacement.copy()
    corrupt[17] += 3.0
    local2 = C.Field(
        points=local.points,
        shape=local.shape,
        step=local.step,
        subset=11,
        displacement=corrupt,
        gradient=local.gradient,
        valid=bad,
        zncc=local.zncc,
        hessian=local.hessian,
    )
    fit2 = C.compatible(local2)
    np.testing.assert_allclose(fit2.displacement, local.displacement, atol=1e-7)
    assert fit2.local is local2 and fit2.kind == "compatible"


def test_trilinear_values_and_strains():
    field, g, t = _affine_field()
    pos = field.points[:5] + np.array([1.5, 2.0, 0.5])
    u, grads = field.at(pos, gradients=True)
    np.testing.assert_allclose(u, t + pos @ g.T, atol=1e-12)
    np.testing.assert_allclose(grads, np.broadcast_to(g, (5, 3, 3)))
    np.testing.assert_allclose(field.strain()[0], 0.5 * (g + g.T))
    np.testing.assert_allclose(field.strain("green")[0], 0.5 * (g + g.T + g.T @ g))
    image = field.to_image(field.displacement[:, 0])
    assert image.shape == field.shape and image.spacing == (6.0, 6.0, 6.0)


def test_the_median_test_rejects_a_spike():
    field, _, _ = _affine_field(dims=(6, 6, 6))
    u = field.displacement.copy()
    u[40, 1] += 0.8
    kept = C.median_test(u, np.ones(len(u), bool), field.shape)
    assert not kept[40] and kept.sum() == len(u) - 1


def test_a_rendered_affine_deformation_measured(beads):
    centre = beads.domain.center
    turn = dfm.Affine(
        matrix=dfm.rotation(3.0, (0.2, 0.3, 1.0)).matrix @ np.diag([1.02, 0.99, 1.0]),
        translation=(1.3, -0.7, 2.1),
        centre=centre,
    )
    ref, moved = _image(beads), _image(beads, turn)
    c, p = C.affine_guess(ref, moved)
    expected = turn.displacement(c + 0.5)[0]
    np.testing.assert_allclose(p[:3], expected, atol=0.15)
    np.testing.assert_allclose(p[3:].reshape(3, 3), turn.matrix - np.eye(3), atol=0.01)
    for compatible in (False, True):
        field = C.correlate(ref, moved, subset=15, step=8, compatible_field=compatible)
        truth = turn.displacement(field.points + 0.5)
        err = field.errors(truth)
        assert field.valid.mean() > 0.95 and err.rms < 0.01
        np.testing.assert_allclose(field.gradient.mean(axis=0), turn.matrix - np.eye(3), atol=2e-3)


def test_series_cumulative_and_incremental(beads):
    shifts = [dfm.translation((0.0, 0.0, s)) for s in (1.5, 3.0, 4.5)]
    ref = _image(beads)
    images = [_image(beads, d) for d in shifts]
    for mode in ("cumulative", "incremental"):
        fields = C.correlate_series(
            ref, images, mode=mode, subset=15, step=10, compatible_field=False
        )
        assert len(fields) == 3
        for field, s in zip(fields, (1.5, 3.0, 4.5), strict=True):
            assert field.errors([0.0, 0.0, s]).rms < 0.01
    with pytest.raises(ValueError, match="mode"):
        C.correlate_series(ref, images, mode="lagrangian")
