"""The precompressed metamaterial beam of Cai et al. (2022): the elastica of its curved beams and
the transfer matrix of its cell against the article, the Bloch waves of the loaded resonator
against the elastica, and rows of loaded cells against the band gap."""

import numpy as np
import pytest

from morphogen.homogenization import Material, band_structure, loaded_cell, row_transmissibility
from morphogen.validation.precompressed_beam import (
    BEAM,
    CAI,
    FRAME,
    MASS,
    PLATE,
    CurvedBeam,
    beam_cell,
    beam_materials,
    guided_elastica,
    lumped_gap,
    resonances,
    resonator_cell,
    resonator_stiffness,
    transfer_matrix,
)


def test_the_curved_beam_of_the_article():
    """Its segments end where the article's Fig. 6(b) draws them, 20 mm across and 16.1 mm high;
    under a small displacement its elastica has the stiffness of its flexibility."""
    ends = CurvedBeam.published().ends
    np.testing.assert_allclose(-ends[:, 0], [0.0, 2.1, 16.6, 20.0], atol=1e-9)
    np.testing.assert_allclose(ends[:, 1], [0.0, 6.277, 7.603, 16.126], atol=1e-3)
    # a small displacement: the curvature (M0 - V x + H y) / EI turns the end by nothing, moves
    # it by nothing along x and by -d along y
    points, _ = CurvedBeam.published().centre_line(0.005)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    x, y = 0.5 * (points[1:] + points[:-1]).T
    shapes = np.array([np.ones_like(x), -x, y])
    _, shear, _ = np.linalg.solve(shapes * steps @ shapes.T, [0.0, -1e-3, 0.0]) * 5.0
    force = guided_elastica(CurvedBeam.published(), 5.0, [1e-3])
    assert force[0] == pytest.approx(abs(shear), rel=1e-3)


def test_the_stiffness_falls_with_the_precompression():
    found = resonator_stiffness([0.0, 8.0, 12.0])
    for stiffness, asked, error in zip(found, (0.0, 8.0), (0.03, 0.06), strict=False):
        assert stiffness == pytest.approx(CAI["stiffness"][asked], rel=error)
    assert abs(found[2]) < 0.005 * found[0]  # the quasi-zero stiffness


def test_the_band_gaps_of_the_article():
    """Those of its transfer matrix for plates 70 mm wide, within the hertz of its text; not
    for the 700 mm of its table."""
    matrix = transfer_matrix(2 * np.pi * 80.0, 6.988)
    assert np.linalg.det(matrix) == pytest.approx(1.0)
    for asked, stiffness in CAI["stiffness"].items():
        np.testing.assert_allclose(lumped_gap(stiffness), CAI["gaps"][asked], atol=0.7)
    low, high = lumped_gap(CAI["stiffness"][0.0], width=700.0)
    assert high - low < 3.0


def test_translations_of_a_cell_with_light_phases():
    """The curved beams much lighter than the masses they join: the shift below zero
    of the Bloch problem is then far from the frequencies asked; the three translations at zero
    wave vector are all found, next to the resonance."""
    mesh = resonator_cell(spacing=1.0)
    volumes = np.bincount(mesh.phase, mesh.volumes(), minlength=MASS + 1)
    each = CAI["mass"] / CAI["depth"]
    for lightness in (1e-4, 1e-3, 1.0):
        materials = {
            FRAME: Material(young=1e5, poisson=0.0, density=1e3 * each / volumes[FRAME]),
            MASS: Material(young=1e5, poisson=0.0, density=each / volumes[MASS]),
            BEAM: Material(young=CAI["young"], poisson=0.0, density=lightness * CAI["density"]),
        }
        bands = band_structure(mesh, materials, np.zeros((1, 3)), bands=8).frequencies[0]
        assert np.all(bands[:3] < 1e-2 * bands[3])
        assert bands[3] / (2 * np.pi) == pytest.approx(156.3, rel=0.002 if lightness < 1 else 0.05)
        assert np.all(bands[3:] < 2 * np.pi * 720.0)


def test_the_loaded_resonator_against_the_elastica():
    """The resonance of the mass between two walls, by the Bloch waves of the loaded cell in
    finite strains, falls with the precompression as the elastica says, to instability."""
    asked = [0.0, 4.0, 8.0, 14.0]
    found = resonances(asked, spacing=1.0, steps=14)
    exact = np.sqrt(resonator_stiffness(asked[:3]) / CAI["mass"]) / (2 * np.pi)
    np.testing.assert_allclose(found[:3], exact, rtol=0.045)
    assert np.all(found[:3] > exact)  # the elements are stiffer
    assert found[3] < 0.0


def test_a_row_of_loaded_cells_stops_the_waves_of_the_gap():
    """Ten whole cells on a coarse mesh, shaken at their base: the end moves less than the base
    in the gap of the transfer matrix with the resonance of the same mesh, precompressed or not,
    and more beside it."""
    mesh = beam_cell(spacing=2.0, layers=1)
    materials = beam_materials(mesh, poisson=0.0, light=True)
    path = {"times": [0.0, 1.0], "increments": 8, "temperature": [0.0, 1.0],
            "strain": dict.fromkeys(("11", "22", "33", "23", "31", "12"), 0.0)}  # fmt: skip
    cells = loaded_cell(mesh, materials, path, at=[0.0, 1.0], solver="direct")
    assert np.abs(cells[1].stress).max() < 0.05
    plates = np.bincount(mesh.phase, mesh.volumes())[PLATE]
    assert plates == pytest.approx(2 * CAI["plate_width"] * CAI["plate_thickness"] * CAI["period"])
    for cell, resonance in zip(cells, resonances([0.0, 8.0], spacing=2.0), strict=True):
        low, high = lumped_gap(CAI["mass"] * (2 * np.pi * resonance) ** 2)
        inside = low + np.array([0.3, 0.6]) * (high - low)
        beside = [0.95 * low, 1.05 * high]
        row = row_transmissibility(cell, None, 2 * np.pi * np.append(inside, beside), count=10,
                                   axis=2, direction=(0, 1, 0), free="xy")  # fmt: skip
        assert np.all(row.decibels[:2] < -8.0) and np.all(row.decibels[2:] > 0.0)
