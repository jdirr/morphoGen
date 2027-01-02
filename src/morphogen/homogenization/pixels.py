"""The stiffness of pixelated cells, many at once: the four moduli of the plane of a cell of
pixels, from its quadrant alone.

A pixelated cell is a quadrant of ``n x n`` pixels, solid or void, and its mirror images
(:mod:`morphogen.design.pixels`). Its axes are mirror planes of the periodic medium, so that
the periodic fields of the uniform strains are known on them: under strains along the axes,
the displacement across a mirror plane is uniform (and the shear traction vanishes); under a
shear, the displacement along it is (and the normal traction vanishes). The quadrant with
these conditions on its four sides gives the stiffness of the infinite medium *exactly*:

    (E11, E22): u1 = 0 and n E11, u2 = 0 and n E22 on the sides  ->  C11, C12, C22;
    shear 2 E12: u2 = 0 on the sides across 1, u1 = 0 and 2 E12 n on those across 2 -> G12.

All the solid pixels are the same square of the same solid. It is a **superelement**: one
element of high degree ``p`` (Lagrange polynomials at the Gauss-Lobatto points, integrated
exactly), its inner unknowns eliminated once for all, so that ``4 p`` nodes are left, on its
sides. The stiffnesses of a list of cells differ by which pixels are there: they are
assembled and solved together, by blocks, as dense systems. Such elements do not lock for
nearly incompressible solids; the singularities at the re-entrant corners of the pixels
limit their convergence, from above, to about ``1 / p^2``: on cells of struts one pixel
wide, 2 to 5 % at ``p = 4``, 1 to 2 % at ``p = 6`` (the default), 0.5 to 1 % at ``p = 8``, and
half as much again for nearly incompressible solids in plane strain. A list of 1,663 cells of 4 x 4
pixels takes about ten seconds.

:func:`pixel_moduli` gives the moduli over the Young's modulus of the solid, in plane stress
(thin sheets) or plane strain (deep prisms), and the fraction of the solid: the design space
at a glance, before a striker (:func:`morphogen.dynamics.drop_screen`), large strains or a
buckling analysis on the few cells that matter. Cells of tens of pixels a side, with mirrors or
not, and of several solids are for :func:`morphogen.homogenization.pixel_stiffness`.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre

#: The unknowns (in double precision) of the systems solved together
_BLOCK = 24_000_000


def _lobatto(degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The Gauss-Lobatto points of a degree on ``[0, 1]`` and the integrals of the products of
    their Lagrange polynomials: mass, stiffness and mixed (``N_i N_j'``)."""
    p = int(degree)
    top = np.zeros(p + 1)
    top[p] = 1.0
    x = np.sort(np.concatenate([[-1.0, 1.0], np.real(legendre.legroots(legendre.legder(top)))]))
    q, w = legendre.leggauss(p + 1)
    inverse = np.linalg.inv(legendre.legvander(x, p))
    value = legendre.legvander(q, p) @ inverse
    slope = np.stack([legendre.legval(q, legendre.legder(row)) for row in np.eye(p + 1)], 1)
    slope = slope @ inverse
    mass = 0.5 * (value * w[:, None]).T @ value
    stiffness = 2.0 * (slope * w[:, None]).T @ slope
    mixed = (value * w[:, None]).T @ slope
    return 0.5 * (x + 1.0), mass, stiffness, mixed


def _pixel(poisson: float, plane: str, degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The stiffness of a pixel of unit side and modulus on the nodes of its sides, and their
    indices along the two axes (``0`` to ``degree``)."""
    young, nu = 1.0, float(poisson)
    if plane == "strain":
        young, nu = 1.0 / (1.0 - nu * nu), nu / (1.0 - nu)
    c = young / (1.0 - nu * nu)
    lame, shear = c * nu, 0.5 * c * (1.0 - nu)
    _, m, s, x = _lobatto(degree)
    n = len(m) ** 2
    k = np.empty((2 * n, 2 * n))
    k[0::2, 0::2] = c * np.kron(s, m) + shear * np.kron(m, s)
    k[1::2, 1::2] = c * np.kron(m, s) + shear * np.kron(s, m)
    k[0::2, 1::2] = lame * np.kron(x.T, x) + shear * np.kron(x, x.T)
    k[1::2, 0::2] = k[0::2, 1::2].T
    i, j = np.divmod(np.arange(n), len(m))
    side = (i % degree == 0) | (j % degree == 0)
    outer, inner = np.flatnonzero(np.repeat(side, 2)), np.flatnonzero(~np.repeat(side, 2))
    kept = k[np.ix_(outer, outer)]
    if len(inner):
        coupling = k[np.ix_(inner, outer)]
        kept = kept - coupling.T @ np.linalg.solve(k[np.ix_(inner, inner)], coupling)
    return 0.5 * (kept + kept.T), i[side], j[side]


def _energies(stiffness, used, held, given) -> np.ndarray:
    """``u_a . K u_b`` at equilibrium under the displacements ``given`` (columns) of the unknowns
    ``held``, for a stack of stiffnesses whose unknowns are partly ``used``."""
    free = ~held
    system = stiffness[:, free][:, :, free]
    load = -stiffness[:, free][:, :, held] @ given[held]
    # the unknowns away from the solid: a unit diagonal
    rows, columns = np.nonzero(~used[:, free])
    system[rows, columns, columns] = 1.0
    u = np.broadcast_to(given, (len(stiffness), *given.shape)).copy()
    u[:, free] = np.linalg.solve(system, load)
    return np.swapaxes(u, 1, 2) @ (stiffness @ u)


def pixel_moduli(quadrants, poisson: float = 0.3, *, plane: str = "stress",
                 degree: int = 6, progress=None) -> dict[str, np.ndarray]:  # fmt: skip
    """The effective moduli of the periodic cells of a list of quadrants (an array ``(cells, n,
    n)`` of booleans, the pixels ``[i, j]`` along the axes 1 and 2, as
    :func:`morphogen.design.pixel_quadrants` lists them; or one quadrant, or its text), over the
    Young's modulus of their solid of Poisson's ratio ``poisson``: arrays ``E1``, ``E2``,
    ``nu12`` (the strain along 2 under a tension along 1), ``G12`` and the ``fraction`` of the
    solid. ``plane``: ``"stress"`` (thin sheets) or ``"strain"``; ``degree``: that of the
    elements, one per pixel. Each quadrant must be valid (in one piece and touching its four
    sides). ``progress``: called with the share done."""
    from morphogen.design.pixels import is_valid_quadrant, parse_quadrant

    if isinstance(quadrants, str) or np.ndim(quadrants) == 2:
        cells = parse_quadrant(quadrants)[None]
    elif len(quadrants) and isinstance(quadrants[0], str):
        cells = np.array([parse_quadrant(q) for q in quadrants])
    else:
        cells = np.asarray(quadrants).astype(bool)
    if cells.ndim != 3 or not len(cells) or cells.shape[1] != cells.shape[2]:
        raise ValueError("pixel_moduli: quadrants (cells, n, n)")
    if plane not in ("stress", "strain"):
        raise ValueError("plane: 'stress' or 'strain'")
    if not -1.0 < float(poisson) < 0.5:
        raise ValueError("poisson: in (-1, 0.5)")
    p = int(degree)
    if not 1 <= p <= 24:
        raise ValueError("degree: 1 to 24")
    bad = [k for k, q in enumerate(cells) if not is_valid_quadrant(q)]
    if bad:
        raise ValueError(
            f"pixel_moduli: the quadrant {bad[0]} is not valid (in one piece through its "
            "edges, touching its four sides, without pixels that meet at a corner alone)"
        )
    n = cells.shape[1]
    pixel, i, j = _pixel(poisson, plane, p)
    side = n * p + 1
    a, b = np.divmod(np.arange(side * side), side)
    on = (a % p == 0) | (b % p == 0)
    number = np.full(side * side, -1)
    number[on] = np.arange(np.count_nonzero(on))
    a, b = a[on], b[on]
    size = 2 * len(a)
    nodes = {(k, m): number[(k * p + i) * side + m * p + j] for k in range(n) for m in range(n)}
    unknowns = {at: np.stack([2 * v, 2 * v + 1], 1).ravel() for at, v in nodes.items()}
    first, second = 2 * np.arange(len(a)), 2 * np.arange(len(a)) + 1
    ends_1, ends_2 = (a == 0) | (a == side - 1), (b == 0) | (b == side - 1)
    stretched, sheared = np.zeros((size, 2)), np.zeros((size, 1))
    stretched[first[a == side - 1], 0] = stretched[second[b == side - 1], 1] = n
    sheared[first[b == side - 1], 0] = n
    normal, tangent = np.zeros(size, dtype=bool), np.zeros(size, dtype=bool)
    normal[first[ends_1]] = normal[second[ends_2]] = True
    tangent[second[ends_1]] = tangent[first[ends_2]] = True
    out = {key: np.empty(len(cells)) for key in ("E1", "E2", "nu12", "G12", "fraction")}
    block = max(1, _BLOCK // size**2)
    for start in range(0, len(cells), block):
        some = cells[start : start + block]
        where = slice(start, start + len(some))
        stiffness = np.zeros((len(some), size, size))
        used = np.zeros((len(some), size), dtype=bool)
        for (k, m), dofs in unknowns.items():
            there = np.flatnonzero(some[:, k, m])
            stiffness[np.ix_(there, dofs, dofs)] += pixel
            used[np.ix_(there, dofs)] = True
        c = _energies(stiffness, used, normal, stretched) / n**2
        g = _energies(stiffness, used, tangent, sheared) / n**2
        s = np.linalg.inv(0.5 * (c + np.swapaxes(c, 1, 2)))
        out["E1"][where], out["E2"][where] = 1.0 / s[:, 0, 0], 1.0 / s[:, 1, 1]
        out["nu12"][where] = -s[:, 0, 1] / s[:, 0, 0]
        out["G12"][where] = g[:, 0, 0]
        out["fraction"][where] = some.mean(axis=(1, 2))
        if progress is not None:
            progress((start + len(some)) / len(cells))
    return out
