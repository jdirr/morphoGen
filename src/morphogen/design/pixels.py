"""Pixelated cells: the solid quadrants of ``n x n`` pixels whose mirror images make a
periodic cell in one piece, listed completely.

A quadrant is a square of ``n x n`` pixels, each solid or void. Its mirror images across its
sides make a cell of ``2 n x 2 n`` pixels that repeats by translation, whose axes are mirror
planes: an orthotropic architecture, printed or cut without support, described by ``n^2``
bits. Not every pattern makes a cell. A quadrant is *valid* here when

* its solid is in one piece, its pixels joined through their edges;
* it touches the four sides of the quadrant, so that the mirrored cells hold together along
  both axes;
* no two solid pixels meet at a corner alone (a hinge without section, singular and
  impossible to make), inside the quadrant; across its sides, the mirror images of a pixel
  are joined to it by an edge.

The mirrored tiling of a quadrant shifted by half a cell is that of the quadrant reflected:
the quadrants that differ by the reflections of the two axes (and the half turn, their
product) make **one and the same tiling**. :func:`pixel_quadrants` lists one representative of
each class, the smallest of its four words; turning a tiling by 90° exchanges its axes, and
is another one for a load along an axis. The numbers of cells:

======  ===================  ================  =====================  ======================
``n``   patterns             valid quadrants   tilings (the list)     up to quarter turns too
======  ===================  ================  =====================  ======================
2       16                   5                 2                      2
3       512                  107               37                     23
4       65,536               6,531             1,663                  863
5       33,554,432           1,164,291         292,908                146,857
======  ===================  ================  =====================  ======================

The 1,663 tilings of the quadrants of 4 x 4 pixels are the design space that Zhai et al.
(2026) searched for the cells that pass on the least impulse and force of a drop.

A quadrant is written row by row from the top, ``"1000/1111/0001/0001"``, as it is seen in
the upper right quarter of the cell. In an array it is ``solid[i, j]``: ``i`` along the first
axis (to the right), ``j`` along the second (upwards), like the images of morphoGen.

* X. Zhai, J. Khan, E. Bondi-Kelly, A. Rodríguez, E. M. Arruda, *Int. J. Mech. Sci.*
  (2026) 112383, doi:10.1016/j.ijmecsci.2026.112383.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

#: The largest quadrants whose list is complete in memory (2^25 patterns)
MAX_PIXELS = 5


@njit(cache=True)
def _valid(b: int, n: int, masks) -> bool:
    """Whether the quadrant of bits ``b`` (bit ``i n + j``) is valid: the masks are those of
    the four sides, then of the pixels with a neighbour up and to the right."""
    low_i, high_i, low_j, high_j, inner = masks
    if not (b & low_i and b & high_i and b & low_j and b & high_j):
        return False
    up, right, across = b >> 1, b >> n, b >> (n + 1)
    if ((b & across & ~up & ~right) | (~b & ~across & up & right)) & inner:
        return False  # two pixels that meet at a corner alone
    piece = b & -b
    while True:  # the piece of the first pixel, grown through the edges
        grown = piece | ((piece & ~high_j) << 1) | ((piece & ~low_j) >> 1)
        grown = (grown | (piece << n) | (piece >> n)) & b
        if grown == piece:
            return piece == b
        piece = grown


@njit(cache=True)
def _reflections(b: int, n: int) -> tuple[int, int, int]:
    """The bits of the quadrant reflected along the first axis, the second, both."""
    first = second = both = 0
    for i in range(n):
        for j in range(n):
            if (b >> (i * n + j)) & 1:
                first |= 1 << ((n - 1 - i) * n + j)
                second |= 1 << (i * n + n - 1 - j)
                both |= 1 << ((n - 1 - i) * n + n - 1 - j)
    return first, second, both


@njit(cache=True, parallel=True)
def _scan(n: int, masks, shifts: bool, starts, out):
    """The numbers of quadrants of the blocks of patterns; written in ``out`` from the
    ``starts`` of the blocks, unless it is empty."""
    blocks = len(starts)
    size = (1 << (n * n)) // blocks
    counts = np.zeros(blocks, dtype=np.int64)
    for block in prange(blocks):
        found = 0
        for b in range(block * size, (block + 1) * size):
            if not _valid(b, n, masks):
                continue
            if shifts:
                first, second, both = _reflections(b, n)
                if b > min(first, second, both):
                    continue
            if len(out):
                out[starts[block] + found] = b
            found += 1
        counts[block] = found
    return counts


def _masks(n: int) -> tuple[int, int, int, int, int]:
    column = (1 << n) - 1
    low_j = sum(1 << (i * n) for i in range(n))
    inner = sum(1 << (i * n + j) for i in range(n - 1) for j in range(n - 1))
    return column, column << (n * (n - 1)), low_j, low_j << (n - 1), inner


def _words(n: int, shifts: bool) -> np.ndarray:
    n = int(n)
    if not 1 <= n <= MAX_PIXELS:
        raise ValueError(
            f"pixelated cells: quadrants of 1 to {MAX_PIXELS} pixels a side can be listed "
            f"(2^{n * n} patterns for {n})"
        )
    masks, starts = _masks(n), np.zeros(min(1 << (n * n), 64), dtype=np.int64)
    counts = _scan(n, masks, bool(shifts), starts, np.empty(0, dtype=np.int64))
    starts[1:] = np.cumsum(counts)[:-1]
    out = np.empty(counts.sum(), dtype=np.int64)
    if len(out):
        _scan(n, masks, bool(shifts), starts, out)
    return out


def pixel_quadrants(n: int = 4, *, shifts: bool = True) -> np.ndarray:
    """All the valid quadrants of ``n x n`` pixels: an array ``(count, n, n)`` of booleans, the
    solid pixels ``[i, j]`` along the first and the second axis; one per tiling by default,
    all the quadrants with ``shifts=False`` (their four reflections counted apart). In 0.3 s
    for ``n = 5`` on four threads."""
    words = _words(n, shifts)
    bits = (words[:, None] >> np.arange(int(n) ** 2)) & 1
    return bits.astype(bool).reshape(-1, int(n), int(n))


def count_pixel_quadrants(n: int = 4, *, shifts: bool = True) -> int:
    """The number of quadrants that :func:`pixel_quadrants` lists."""
    return len(_words(n, shifts))


def _square(quadrant) -> np.ndarray:
    solid = np.asarray(quadrant)
    if solid.ndim != 2 or solid.shape[0] != solid.shape[1] or not solid.size:
        raise ValueError(f"quadrant: a square of pixels, got the shape {solid.shape}")
    return solid.astype(bool)


def is_valid_quadrant(quadrant) -> bool:
    """Whether a quadrant of any size makes a cell in one piece: connected through edges,
    touching its four sides, without pixels that meet at a corner alone."""
    solid = parse_quadrant(quadrant)
    n = len(solid)
    bits = sum(1 << int(k) for k in np.flatnonzero(solid))
    if n * n < 63:
        return bool(_valid(bits, n, _masks(n)))
    return bool(_valid.py_func(bits, n, _masks(n)))  # integers of any length


def canonical_quadrant(quadrant) -> np.ndarray:
    """The representative of the tiling of a quadrant: among its reflections along the two
    axes, the one that :func:`pixel_quadrants` lists."""
    solid = parse_quadrant(quadrant)
    images = [solid, solid[::-1], solid[:, ::-1], solid[::-1, ::-1]]
    return min(images, key=lambda q: tuple(q.ravel()[::-1])).copy()


def parse_quadrant(quadrant) -> np.ndarray:
    """The pixels ``solid[i, j]`` of a quadrant written row by row from the top, the rows
    separated by ``/`` (``"1000/1111/0001/0001"``); an array is returned as booleans."""
    if not isinstance(quadrant, str):
        return _square(quadrant)
    rows = [row.strip() for row in quadrant.strip().split("/")]
    n = len(rows)
    if not all(len(row) == n and set(row) <= {"0", "1"} for row in rows):
        raise ValueError(
            "quadrant: n rows of n pixels 0 or 1 from the top, separated by '/' "
            f"(1000/1111/0001/0001), got {quadrant!r}"
        )
    return np.array([[c == "1" for c in row] for row in rows])[::-1].T


def format_quadrant(quadrant) -> str:
    """A quadrant written row by row from the top, that :func:`parse_quadrant` reads."""
    return "/".join("".join("1" if c else "0" for c in row) for row in _square(quadrant).T[::-1])


def mirrored_cell(quadrant) -> np.ndarray:
    """The ``2 n x 2 n`` pixels of the periodic cell of a quadrant, its upper right quarter."""
    solid = parse_quadrant(quadrant)
    right = np.concatenate([solid[::-1], solid], axis=0)
    return np.concatenate([right[:, ::-1], right], axis=1)
