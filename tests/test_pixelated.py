"""Pixelated cells: the complete list of the quadrants against a search by labelling, their
classes under the reflections and the quarter turns, their text; the model (its pixels exact
on voxels, the maximal rectangles, the fraction and surface, the errors); the moduli of
lists of cells against the closed form of the full solid, the finite elements of the plane,
their symmetries and the convergence of their elements, for a nearly incompressible solid
too; the ranks of the ten best cells of Zhai et al. (2026)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy import ndimage

from morphogen.design import (
    canonical_quadrant,
    count_pixel_quadrants,
    format_quadrant,
    is_valid_quadrant,
    mirrored_cell,
    parse_quadrant,
    pixel_quadrants,
)
from morphogen.homogenization import VOID, Material
from morphogen.homogenization.apparent import stiffness_tensor
from morphogen.homogenization.pixels import pixel_moduli
from morphogen.homogenization.plane import PlaneElasticProblem
from morphogen.mesh.triangles import rectangle_mesh
from morphogen.models import PixelatedCell
from morphogen.models.pixelated import maximal_rectangles

BEST = "1000/1111/0001/0001"  # the best cell of Zhai et al. (2026)


def _search(n):
    """The valid quadrants by labelling the pieces of every pattern."""
    found = []
    for bits in itertools.product((0, 1), repeat=n * n):
        q = np.array(bits, dtype=bool).reshape(n, n)
        if not (q[0].any() and q[-1].any() and q[:, 0].any() and q[:, -1].any()):
            continue
        if ndimage.label(q)[1] != 1:
            continue
        a, b, c, d = q[:-1, :-1], q[1:, 1:], q[1:, :-1], q[:-1, 1:]
        if np.any((a & b & ~c & ~d) | (~a & ~b & c & d)):
            continue
        found.append(q)
    return np.array(found)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_complete_list(n):
    every = _search(n)
    listed = pixel_quadrants(n, shifts=False)
    key = {q.tobytes() for q in every}
    assert len(listed) == len(every) == count_pixel_quadrants(n, shifts=False)
    assert {q.tobytes() for q in listed} == key
    classes = {canonical_quadrant(q).tobytes() for q in every}
    tilings = pixel_quadrants(n)
    assert {q.tobytes() for q in tilings} == classes and len(tilings) == len(classes)
    for q in tilings[:: max(1, len(tilings) // 20)]:
        for image, moved in ((q[::-1], (n, 0)), (q[:, ::-1], (0, n)), (q[::-1, ::-1], (n, n))):
            assert np.array_equal(canonical_quadrant(image), q) and is_valid_quadrant(image)
            # the same tiling, moved by half a cell
            assert np.array_equal(np.roll(mirrored_cell(image), moved, (0, 1)), mirrored_cell(q))


def test_numbers_of_cells():
    """The table of the module (the quarter turns: the smaller of a tiling and its turned one)."""
    for n, quadrants, tilings, turned in ((2, 5, 2, 2), (3, 107, 37, 23), (4, 6531, 1663, 863),
                                          (5, 1164291, 292908, 146857)):  # fmt: skip
        listed = pixel_quadrants(n)
        assert (count_pixel_quadrants(n, shifts=False), len(listed)) == (quadrants, tilings)
        weights = 1 << np.arange(n * n)
        t = listed.transpose(0, 2, 1)
        images = [q.reshape(len(q), -1) @ weights
                  for q in (t, t[:, ::-1], t[:, :, ::-1], t[:, ::-1, ::-1])]  # fmt: skip
        words = listed.reshape(len(listed), -1) @ weights
        assert np.count_nonzero(words <= np.min(images, axis=0)) == turned
    with pytest.raises(ValueError, match="1 to 5 pixels"):
        pixel_quadrants(6)


def test_quadrants_as_text():
    q = parse_quadrant(BEST)
    assert format_quadrant(q) == BEST and q.sum() == 7
    assert q[0].tolist() == [False, False, True, True]  # the left column, from below
    assert q[3].tolist() == [True, True, True, False]
    assert is_valid_quadrant(BEST) and is_valid_quadrant("1")
    # the quarter of the cell that its upper right quadrant is
    assert np.array_equal(mirrored_cell(q)[4:, 4:], q)
    for bad in ("1001/1111/0001/0101", "000/111/000", "100/110/001", "10/01"):
        assert not is_valid_quadrant(bad), bad
    big = np.zeros((9, 9), dtype=bool)
    big[4], big[:, 4] = True, True
    assert is_valid_quadrant(big)
    big[1, 1] = True
    assert not is_valid_quadrant(big)
    for bad in ("11/01/11", "12/11", ""):
        with pytest.raises(ValueError, match="quadrant"):
            parse_quadrant(bad)
    with pytest.raises(ValueError, match="square"):
        parse_quadrant(np.ones((2, 3)))


def test_model():
    listed = pixel_quadrants(4)
    rng = np.random.default_rng(1)
    for q in [parse_quadrant(BEST), np.ones((4, 4), bool), *rng.choice(listed, 25, replace=False)]:
        model = PixelatedCell(quadrant=format_quadrant(q), pixel=0.5)
        cell = mirrored_cell(q)
        micro = model.generate(model.cell_domain(2))
        image = micro.voxelize((48, 48, 1)).data[:, :, 0].astype(bool)
        assert np.array_equal(image, np.kron(np.tile(cell, (2, 2)), np.ones((3, 3), bool)))
        theory = model.theory()
        assert theory["volume_fraction"] == q.mean() and theory["period_1"] == 4.0
        # the seams between the pixels are inside
        x = np.arange(16) * 0.5
        faces = np.stack(np.meshgrid(x, x + 0.25, [0.1], indexing="ij"), -1).reshape(-1, 3)
        inside = (np.tile(cell, (2, 2)) & np.roll(np.tile(cell, (2, 2)), 1, 0)).ravel()
        assert np.array_equal(micro.contains(faces), inside)
    assert PixelatedCell(quadrant="1").theory()["specific_surface"] == 0.0
    # a cross of struts one pixel wide in a cell of 6: 4 x 4 faces of 2 pixels
    cross = PixelatedCell(quadrant="100/100/111", pixel=2.0)
    assert cross.theory()["specific_surface"] == pytest.approx(16 / 36 / 2.0)
    along = PixelatedCell(quadrant=BEST, axis=0)
    image = along.generate(along.cell_domain(1, thickness=1.0)).voxelize((1, 8, 8)).data[0]
    assert np.array_equal(image.astype(bool), mirrored_cell(BEST))
    for bad in ({"quadrant": "10/01"}, {"quadrant": "1a/11"}, {"pixel": 0.0}, {"axis": 3}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            PixelatedCell(**bad)


def test_maximal_rectangles():
    for q in (BEST, "1100/0100/0111/0001", "111/101/111"):
        cell = mirrored_cell(q)
        n = len(cell)
        cover = np.zeros_like(cell)
        for i, j, w, h in maximal_rectangles(cell):
            rows, columns = np.arange(i, i + w) % n, np.arange(j, j + h) % n
            assert cell[np.ix_(rows, columns)].all()
            cover[np.ix_(rows, columns)] = True
            for lines, others in ((rows, columns), (columns, rows)):
                image = cell if lines is rows else cell.T
                if len(lines) < n:  # neither side extends it
                    assert not image[(lines[0] - 1) % n, others].all()
                    assert not image[(lines[-1] + 1) % n, others].all()
        assert np.array_equal(cover, cell)
    assert maximal_rectangles(np.ones((4, 4), bool)) == [(0, 0, 4, 4)]


# -- moduli ---------------------------------------------------------------------------------


def test_moduli_of_the_full_solid():
    nu = 0.3
    full = pixel_moduli("111/111/111", nu)
    assert [full[k][0] for k in ("E1", "E2", "nu12", "G12", "fraction")] == pytest.approx(
        [1.0, 1.0, nu, 0.5 / (1 + nu), 1.0], rel=1e-10
    )
    deep = pixel_moduli("111/111/111", nu, plane="strain", degree=2)
    assert [deep[k][0] for k in ("E1", "nu12", "G12")] == pytest.approx(
        [1 / (1 - nu**2), nu / (1 - nu), 0.5 / (1 + nu)], rel=1e-10
    )


def test_moduli_against_finite_elements():
    """The periodic cell of six-node triangles, in plane strain: both converge from above."""
    nu = 0.3
    quadrant = parse_quadrant("110/011/001")
    cell = mirrored_cell(quadrant)
    n, per = len(cell), 24
    mesh = rectangle_mesh((0, 0), (n, n), (n * per, n * per), phase=1, order=2)
    centres = mesh.nodes[mesh.elements[:, :3]].mean(axis=1)[:, :2].astype(int)
    mesh.phase[:] = cell[centres[:, 0], centres[:, 1]]
    problem = PlaneElasticProblem(mesh, {0: VOID, 1: Material(1.0, nu)}, plane="strain")
    c, _ = stiffness_tensor(problem)
    s = np.linalg.inv(c[np.ix_([0, 1], [0, 1])])
    fine = pixel_moduli(quadrant, nu, plane="strain", degree=16)
    assert fine["E1"][0] == pytest.approx(1 / s[0, 0], rel=5e-3)
    assert fine["E2"][0] == pytest.approx(1 / s[1, 1], rel=5e-3)
    assert fine["nu12"][0] == pytest.approx(-s[0, 1] / s[0, 0], rel=5e-3)
    assert fine["G12"][0] == pytest.approx(c[5, 5], rel=5e-3)


@pytest.mark.parametrize("nu", [0.3, 0.4999])
def test_convergence_and_symmetries(nu):
    cells = np.array([parse_quadrant(q) for q in (BEST, "1100/0100/0111/0001")])
    moduli = [pixel_moduli(cells, nu, degree=p, plane="strain") for p in (4, 6, 8, 16)]
    for key in ("E1", "E2", "G12"):
        values = np.array([m[key] for m in moduli])
        assert np.all(np.diff(values, axis=0) < 0)  # from above
        error = values[:3] / values[3] - 1.0
        assert np.all(error.max(axis=1) < [0.09, 0.035, 0.02])
    base = moduli[0]
    assert np.all(base["E1"] < base["fraction"] / (1 - nu**2))  # below Voigt's bound
    turned = pixel_moduli(cells.transpose(0, 2, 1), nu, degree=4, plane="strain")
    assert turned["E1"] == pytest.approx(base["E2"]) and turned["G12"] == pytest.approx(base["G12"])
    assert turned["nu12"] / turned["E1"] == pytest.approx(base["nu12"] / base["E1"])
    moved = pixel_moduli(cells[:, ::-1], nu, degree=4, plane="strain")
    for key, values in base.items():
        assert moved[key] == pytest.approx(values, rel=1e-8)


def test_all_the_cells_of_three_pixels():
    """The list at once is each cell alone; the errors."""
    cells = pixel_quadrants(3)
    seen = []
    moduli = pixel_moduli(cells, 0.45, degree=3, progress=seen.append)
    assert seen[-1] == 1.0 and len(moduli["E1"]) == 37
    alone = pixel_moduli(format_quadrant(cells[7]), 0.45, degree=3)
    assert alone["E2"][0] == pytest.approx(moduli["E2"][7], rel=1e-12)
    pair = pixel_moduli([format_quadrant(q) for q in cells[:2]], 0.45, degree=3)
    assert pair["G12"] == pytest.approx(moduli["G12"][:2], rel=1e-12)
    for bad, words in (
        ({"quadrants": "10/01"}, "not valid"),
        ({"quadrants": np.ones((2, 2, 3))}, "quadrants"),
        ({"plane": "generalized"}, "plane"),
        ({"poisson": 0.5}, "poisson"),
        ({"degree": 0}, "degree"),
    ):
        with pytest.raises(ValueError, match=words):
            pixel_moduli(**{"quadrants": cells[:1], **bad})


def test_best_cells_of_a_drop():
    """The ten best cells of Zhai et al. (2026), by explicit computations of the drop in large
    strains, are among the softest 3 % of the 1,663 by their linear modulus alone."""
    from morphogen.validation.drop_tower import BEST_CELLS

    cells = pixel_quadrants(4)
    modulus = pixel_moduli(cells, 0.45, degree=3)["E2"]
    best = pixel_moduli(list(BEST_CELLS), 0.45, degree=3)["E2"]
    ranks = 1 + np.sum(modulus < best[:, None] * (1 - 1e-9), axis=1)
    assert len(BEST_CELLS) == 10 and ranks.max() <= 50 and ranks[0] <= 3
    assert np.count_nonzero(ranks <= 21) >= 9
