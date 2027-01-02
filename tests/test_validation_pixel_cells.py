"""The cells of pixels of a published figure, against the stiffnesses printed with them."""

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import splu

from morphogen.validation.pixel_cells import DIGIT, SOLID, compared, printed_cells


def test_the_cells_of_the_figure():
    figure = printed_cells()
    cells = figure["cells"]
    assert cells.shape == (30, 50, 50) and figure["row"][::10] == ["C11", "C12", "C33"]
    for image in (cells[:, ::-1], cells[:, :, ::-1], cells.transpose(0, 2, 1)):
        assert np.array_equal(cells, image)
    assert cells.mean() == pytest.approx(0.425, abs=0.01)
    assert cells.mean(axis=(1, 2)).min() > 0.2


def test_numbers_printed_with_the_cells():
    """Seventeen numbers are the C11 of the cells they stand under, in the three rows, in plane
    strain with one element per pixel: far more than chance gives, or than another plane, another
    solid or the limit of fine meshes. One of the others is above the bound of Voigt."""
    figure, found = printed_cells(), compared()
    c, printed = found["stiffness"], figure["printed"]
    same = found["same"].reshape(3, 10).sum(axis=1)
    assert same.tolist() == [5, 6, 6]
    assert np.flatnonzero(printed - DIGIT > found["voigt"]).tolist() == [3]
    rng, rows = np.random.default_rng(0), np.arange(30).reshape(3, 10)
    by_chance = [
        np.sum(np.abs(c[rng.permuted(rows, axis=1).ravel(), 0, 0] - printed) <= DIGIT)
        for _ in range(2000)
    ]
    assert np.mean(by_chance) < 4 and max(by_chance) < 14
    for row, (i, j) in {1: (0, 1), 2: (2, 2)}.items():  # not the components that head the rows
        assert np.sum(np.abs(c[:, i, j] - printed)[10 * row : 10 * row + 10] <= DIGIT) <= 1
    assert compared(plane="stress")["same"].sum() < 9
    assert compared(extrapolate=True)["same"].sum() < 9
    assert compared((1.0, 0.33))["same"].sum() < 12


def _by_plain_elements(cell, young, poisson) -> np.ndarray:
    """The stiffness of a periodic cell in plane strain: an element of four nodes and four
    points per pixel, of the solid itself, assembled and solved as in a textbook."""
    n = len(cell)
    lame, shear = young * poisson / ((1 + poisson) * (1 - 2 * poisson)), young / (1 + poisson) / 2
    law = np.array([[lame + 2 * shear, lame, 0], [lame, lame + 2 * shear, 0], [0, 0, shear]])
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    strains = []
    for x in 0.5 + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) / np.sqrt(12):
        shape = np.where(corners == 1, x, 1 - x)
        slope = (2 * corners - 1) * shape[:, ::-1]
        b = np.zeros((3, 8))
        b[0, ::2] = b[2, 1::2] = slope[:, 0]
        b[1, 1::2] = b[2, ::2] = slope[:, 1]
        strains.append(b / 4)
    stiffness = sum(4 * b.T @ law @ b for b in strains)
    load, mean = sum(b.T @ law for b in strains), law
    i, j = np.nonzero(cell)
    nodes = (i[:, None] + corners[:, 0]) % n * n + (j[:, None] + corners[:, 1]) % n
    dofs = np.stack([2 * nodes, 2 * nodes + 1], axis=2).reshape(len(i), 8)
    used, dofs = np.unique(dofs, return_inverse=True)
    dofs = dofs.reshape(len(i), 8)
    rows, cols = np.repeat(dofs, 8, axis=1).ravel(), np.tile(dofs, (1, 8)).ravel()
    k = sparse.csc_array((np.tile(stiffness.ravel(), len(i)), (rows, cols)), (len(used),) * 2)
    f = np.zeros((len(used), 3))
    np.add.at(f, dofs, load)
    u = splu((k + 1e-9 * sparse.eye_array(len(used))).tocsc()).solve(f)
    return (len(i) * mean - f.T @ u) / n**2


def test_cells_solved_as_their_authors_did():
    """The elements of a textbook, with the solid itself, find eighteen of the numbers, and the
    stiffnesses of ``compared``, moved from a solid without contraction, to a thousandth."""
    figure, ours = printed_cells(), compared()["stiffness"]
    plain = np.array([_by_plain_elements(cell, *SOLID) for cell in figure["cells"]])
    assert np.sum(np.abs(plain[:, 0, 0] - figure["printed"]) <= DIGIT) == 18
    away = np.abs(ours[:, 0, 0] / plain[:, 0, 0] - 1.0)
    assert np.median(away) < 2e-3 and away.max() < 0.02
