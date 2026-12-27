"""A carbon-fibre ply with bean-shaped fibres (``validation.carbon_ply``) on sections drawn here:
the micrograph (6 MB) is measured in ``examples/carbon_ply.py``."""

import math

import numpy as np
import pytest

from morphogen import Domain
from morphogen.models import KidneyFibers
from morphogen.models.kidney_fibers import kidney
from morphogen.validation import carbon_ply as cp


def test_the_sections_of_a_drawn_micrograph():
    size, area = 110.0, 25.0
    model = KidneyFibers(radius=math.sqrt(area / math.pi), volume_fraction=0.35, aspect_ratio=2.2,
                         bend=85.0, min_gap=0.7)  # fmt: skip
    micro = model.generate(Domain((size, size, 1.0), periodic=True), seed=0)
    n = round(size / cp.PIXEL)
    grey = 40.0 + 140.0 * micro.voxelize((n, n, 1)).data[:, :, 0]
    got = cp.sections(grey, size / n, filament=area)
    assert got["bright_aspect_ratio"] == pytest.approx(2.2, abs=0.11)
    assert got["bend"] == pytest.approx(85.0, abs=10.0)
    assert got["area"] == pytest.approx(area, rel=0.03)
    assert got["aspect_ratio"] == pytest.approx(got["bright_aspect_ratio"], rel=0.02)
    # those cut by a side are counted on both
    assert 1.0 <= got["fraction"] / 0.35 < 1.25


def test_an_outline_widened_evenly():
    before, wide = kidney(1.0, 2.2, 80.0), 0.3
    t = before["thickness"] + wide
    area = 2 * t * before["length"] + math.pi * t * t
    got = cp.widened(2.2, math.pi, area)
    assert got == pytest.approx(1 + before["length"] / (2 * t))
    assert cp.widened(2.2, 5.0, 5.0) == pytest.approx(2.2)


def test_the_constituents():
    s = np.linalg.inv(cp.fibre().matrix("elastic"))
    f = cp.FIBRE
    assert 1 / s[2, 2] == pytest.approx(f["axial"]) and 1 / s[0, 0] == pytest.approx(19.8)
    assert -s[0, 2] / s[2, 2] == pytest.approx(0.28) and 1 / s[3, 3] == pytest.approx(29.2)
    assert 1 / s[5, 5] == pytest.approx(7.5)  # the G23 of the paper, from E22 and nu23
    assert pytest.approx(37.45, abs=0.01) == cp.FILAMENT


def test_the_ply():
    """Round fibres against the composite cylinders, and beans above them in axial shear only."""
    closed = cp.round_fibres(0.4)
    disc = cp.ply(0.4, 1.0, 0.0, seed=1, fibres=30, pixels=160)
    bean = cp.ply(0.4, 2.2, 85.0, seed=1, fibres=30, pixels=160)
    assert disc["fraction"] == pytest.approx(0.4, abs=0.01)
    for name, tolerance in [("young_axial", 0.02), ("poisson_axial", 0.01),
                            ("young_transverse", 0.03), ("shear_transverse", 0.04)]:  # fmt: skip
        assert disc[name] == pytest.approx(closed[name], rel=tolerance), name
        assert bean[name] == pytest.approx(disc[name], rel=0.02), name
    assert disc["shear_axial"] >= closed["shear_axial"]  # the least of the fibre composites
    assert bean["shear_axial"] > 1.03 * disc["shear_axial"]


def test_the_measured_ply():
    assert all(low <= mean <= high for mean, low, high in cp.PLY.values())
    found = cp.round_fibres(0.5)
    assert cp.PLY["young_axial"][1] < found["young_axial"] < cp.PLY["young_axial"][2]
