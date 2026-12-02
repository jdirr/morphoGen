"""Spherical volume elements and the comparison of the shapes of volume elements.

Glüge, Weber and Bertram (2012) cut balls rather than cubes out of a non-periodic
microstructure, and couple each point of their sphere to its antipode (antipodal
conditions: the same fluctuation at ``x`` and ``2 c - x``, opposite tractions there;
:func:`morphogen.homogenization.fe.antipodal_map`). The ball has no edges, no corners and
no preferred direction: it takes the place of the periodic conditions, meaningful for
periodic microstructures only, without the cubic anisotropy that the shape of a cube
gives to the apparent stiffness of an isotropic material (largest for the small cubes
under periodic conditions), and with 19 % less surface at the same volume (the coupled
nodes and the bandwidth of the system: Glüge and Weber 2013).

This module cuts windows of a microstructure: balls (:func:`spherical_window`, meshed by
:func:`morphogen.mesh.ball.ball_mesh`, symmetric with respect to their centre) and cubes
(:func:`cubic_window`, the Kuhn triangulation of their grid, symmetric too), whose
elements take the phase of the microstructure at their centroid (the interfaces are
staircases of element faces, as the material assignment of Glüge et al. at the
integration points: what is compared is the shape and the conditions, at the same element
size). :func:`shape_study` solves the windows of the same random centres under the
conditions of each shape and gives, per shape, condition and size, the statistics of the
apparent moduli and the anisotropy of their mean stiffness: the logarithmic measures
``a`` and ``a_c`` (:func:`~morphogen.homogenization.postprocess.log_anisotropy`,
:func:`~morphogen.homogenization.postprocess.cubic_log_anisotropy`) and the Zener ratio.
Its rows (:meth:`ShapeStudy.series_rows`) feed the statistical RVE analysis
(:func:`morphogen.rve.study.series_from_rows`, one series per shape and condition).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

from morphogen.mesh.ball import ball_mesh
from morphogen.mesh.conforming import background_mesh
from morphogen.mesh.tetra import TetMesh
from morphogen.seeding import SeedLike, make_rng

log = logging.getLogger("morphogen")

#: The shapes of the windows
SHAPES = ("ball", "cube")
#: The conditions solved on each shape by default: the antipodal conditions of the ball
#: in place of the periodic conditions of the cube (meaningless on a ball)
SHAPE_CONDITIONS = {
    "ball": ("antipodal", "kubc", "subc"),
    "cube": ("periodic", "antipodal", "kubc", "subc"),
}


def phases_at(micro, points) -> np.ndarray:
    """The phase of a microstructure at points (rows): a function of the points, the
    phases of the structures that give them (images, hierarchies, lattices), the phase
    whose implicit function is the smallest, the point query of two phases, or the voxels
    of an image of it (:func:`morphogen.fracture.lefm.phases_at`). The points of a
    periodic domain are wrapped into its box."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if callable(micro) and not hasattr(micro, "domain"):
        return np.asarray(micro(points), dtype=np.int64)
    domain = micro.domain
    if domain.periodic:
        points = domain.wrap(points)
    own = getattr(micro, "phases_at", None)
    if callable(own):
        return np.asarray(own(points), dtype=np.int64)
    try:
        from morphogen.morphology.measures import phases_at as by_functions

        return np.asarray(by_functions(micro, points), dtype=np.int64)
    except (NotImplementedError, AttributeError):
        pass
    from morphogen.fracture.lefm import phases_at as by_image

    return by_image(micro, points)


def _centroids(mesh: TetMesh) -> np.ndarray:
    return mesh.nodes[mesh.elements[:, :4]].mean(axis=1)


def _default_centre(micro) -> np.ndarray:
    if callable(micro) and not hasattr(micro, "domain"):
        return np.zeros(3)
    return 0.5 * (np.asarray(micro.domain.lower) + np.asarray(micro.domain.upper))


def spherical_window(
    micro, diameter: float, *, centre=None, divisions: int = 16, order: int = 1
) -> TetMesh:
    """The ball of ``diameter`` and ``centre`` (by default that of the box) cut from a
    microstructure (or a function giving the phase of points): a mesh of ``divisions``
    elements across (:func:`~morphogen.mesh.ball.ball_mesh`), each element in the phase
    of the microstructure at its centroid. Its sphere has its nodes in antipodal pairs:
    the antipodal conditions are exact."""
    centre = _default_centre(micro) if centre is None else np.asarray(centre, dtype=float)
    mesh = ball_mesh(0.5 * float(diameter), divisions, centre=centre, order=order)
    mesh.phase[:] = phases_at(micro, _centroids(mesh))
    mesh.metadata["window"] = "ball"
    return mesh


def cubic_window(
    micro, edge: float, *, centre=None, divisions: int = 16, order: int = 1
) -> TetMesh:
    """The cube of ``edge`` and ``centre`` (by default that of the box), its axes those of
    the microstructure, cut from it: its Kuhn triangulation (six tetrahedra per cube of a
    grid of ``divisions`` cubes along an edge, opposite faces matching, symmetric with
    respect to the centre: the periodic and the antipodal conditions are exact), each
    element in the phase of the microstructure at its centroid."""
    centre = _default_centre(micro) if centre is None else np.asarray(centre, dtype=float)
    n = int(divisions)
    if n < 1:
        raise ValueError(f"cubic_window: at least one division, got {divisions}")
    half = 0.5 * float(edge)
    lower, upper = centre - half, centre + half
    nodes, tets, _, _ = background_mesh((n, n, n), lower, upper)
    mesh = TetMesh(nodes, tets, np.zeros(len(tets), dtype=np.int64), lower, upper)
    if order == 2:
        mesh = mesh.quadratic()
    elif order != 1:
        raise ValueError(f"cubic_window: order 1 or 2, got {order}")
    mesh.phase[:] = phases_at(micro, _centroids(mesh))
    mesh.metadata["window"] = "cube"
    return mesh


def window(micro, shape: str, size: float, **options) -> TetMesh:
    """The window of a shape (``"ball"``: ``size`` its diameter; ``"cube"``: its edge)."""
    if shape == "ball":
        return spherical_window(micro, size, **options)
    if shape == "cube":
        return cubic_window(micro, size, **options)
    raise ValueError(f"window: shape among {SHAPES}, got {shape!r}")


def isotropic_moduli(stiffness) -> dict[str, float]:
    """The bulk, shear and Young's moduli of the isotropic part of a Voigt stiffness
    (its Voigt averages, ``E = 9 K G / (3 K + G)``)."""
    c = np.asarray(stiffness, dtype=float)
    a, b, d = np.trace(c[:3, :3]), c[0, 1] + c[0, 2] + c[1, 2], np.trace(c[3:, 3:])
    k, g = (a + 2.0 * b) / 9.0, (a - b + 3.0 * d) / 15.0
    return {"bulk_modulus": float(k), "shear_modulus": float(g),
            "young_modulus": float(9.0 * k * g / (3.0 * k + g))}  # fmt: skip


def stiffness_measures(stiffness) -> dict[str, float]:
    """The isotropic moduli of a stiffness, its logarithmic anisotropy ``a``, the part
    ``a_c`` of it that is not cubic (cubic axes: those of the frame) and its Zener ratio
    (:func:`~morphogen.homogenization.postprocess.anisotropy`)."""
    from morphogen.homogenization.postprocess import (
        anisotropy,
        cubic_log_anisotropy,
        log_anisotropy,
    )

    c = np.asarray(stiffness, dtype=float)
    return {
        **isotropic_moduli(c),
        "log_anisotropy": log_anisotropy(c),
        "cubic_log_anisotropy": cubic_log_anisotropy(c),
        "zener_ratio": anisotropy(c)["zener_ratio"],
    }


@dataclass
class ShapeStudy:
    """The windows of :func:`shape_study`: one row per window and condition (``shape``,
    ``bc``, ``size``, ``volume``, ``realization``, ``centre``, ``fraction`` of the phase
    followed, ``stiffness`` (6 x 6, Voigt) and its :func:`stiffness_measures`), and
    the elements and nodes of the meshes (``meshes``)."""

    rows: list[dict] = field(default_factory=list)
    phase: int = 1
    meshes: list[dict] = field(default_factory=list)

    def groups(self) -> list[dict]:
        """Per shape, condition and size: the number of windows, their volume, the mean
        and standard deviation of the fraction of the phase and of the isotropic moduli,
        the mean of the anisotropy of each window, and the measures of the mean stiffness
        (``mean_stiffness``; ``a``, ``a_c``, Zener ratio: the anisotropy that is left
        once the windows are averaged, that of the shape and the conditions)."""
        keys: dict[tuple, list[dict]] = {}
        for row in self.rows:
            keys.setdefault((row["shape"], row["bc"], row["size"]), []).append(row)
        out = []
        for (shape, bc, size), sub in keys.items():
            c = np.mean([r["stiffness"] for r in sub], axis=0)
            mean = stiffness_measures(c)
            entry = {"shape": shape, "bc": bc, "size": size, "volume": sub[0]["volume"],
                     "count": len(sub)}  # fmt: skip
            for name in ("fraction", "bulk_modulus", "shear_modulus", "young_modulus"):
                values = np.array([r[name] for r in sub], dtype=float)
                entry[f"{name}_mean"] = float(values.mean())
                entry[f"{name}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            entry["window_log_anisotropy_mean"] = float(np.mean([r["log_anisotropy"] for r in sub]))
            entry.update({f"mean_{k}": v for k, v in mean.items()})
            entry["mean_stiffness"] = c.tolist()
            out.append(entry)
        return out

    def series_rows(self, properties=("young_modulus", "bulk_modulus", "shear_modulus")):
        """Long rows (``property``, ``value``, ``bc`` = ``<shape>.<condition>``,
        ``volume``) for :func:`morphogen.rve.study.series_from_rows`: one series per
        property, shape and condition."""
        return [
            {
                "property": p,
                "value": r[p],
                "bc": f"{r['shape']}.{r['bc']}",
                "volume": r["volume"],
                "realization": r["realization"],
            }
            for r in self.rows
            for p in properties
        ]

    def table(self) -> list[dict]:
        """The rows without their stiffness (for a CSV file)."""
        return [{k: v for k, v in r.items() if k not in ("stiffness", "centre")} for r in self.rows]


def _centres(micro, half: float, count: int, rng) -> np.ndarray:
    lower = np.asarray(micro.domain.lower, dtype=float)
    upper = np.asarray(micro.domain.upper, dtype=float)
    if micro.domain.periodic:
        return lower + rng.random((count, 3)) * (upper - lower)
    lo, hi = lower + half, upper - half
    if np.any(hi < lo):
        raise ValueError(
            f"shape_study: a window of half-size {half:g} does not fit in the box "
            f"{lower.tolist()} - {upper.tolist()} (a non-periodic domain)"
        )
    return lo + rng.random((count, 3)) * (hi - lo)


def shape_study(
    micro,
    materials,
    sizes,
    *,
    shapes=SHAPES,
    bcs: dict | None = None,
    realizations: int = 10,
    element_size: float | None = None,
    order: int = 1,
    equal_volume: bool = False,
    phase: int = 1,
    target_fraction: float | None = None,
    fraction_tolerance: float = 0.005,
    max_draws: int = 200,
    seed: SeedLike = None,
    solver: str = "auto",
    tol: float = 1e-8,
) -> ShapeStudy:
    """Balls and cubes cut from one realization of a microstructure at the same random
    centres, solved under the conditions of each shape (Glüge, Weber and Bertram 2012).

    ``sizes``: the diameters of the balls, also the edges of the cubes (whose volume is
    then ``6 / pi`` times that of the balls), or with ``equal_volume`` the edges of cubes
    of the volume of the balls; ``bcs``: the conditions of each shape (by default
    :data:`SHAPE_CONDITIONS`); ``realizations``: the windows of each size; every shape
    is meshed with elements of about ``element_size`` (by default an eighth of the
    smallest size), ``order`` 1 or 2. With ``target_fraction``, only the centres whose
    ball has a fraction of ``phase`` within ``fraction_tolerance`` of it are kept (as
    Glüge et al.: 0.3 within 0.005), out of at most ``max_draws`` draws per window. The
    windows of a periodic microstructure may cross its box (wrapped), the others lie in
    it. ``materials``: the material of each phase (:class:`~morphogen.homogenization.
    materials.Material`); ``solver``, ``tol``: those of the finite elements.
    """
    from morphogen.homogenization.apparent import stiffness_tensor
    from morphogen.homogenization.fe import FEElasticProblem

    sizes = [float(s) for s in np.atleast_1d(sizes)]
    if not sizes or min(sizes) <= 0:
        raise ValueError("shape_study: positive sizes")
    shapes = tuple(shapes)
    for s in shapes:
        if s not in SHAPES:
            raise ValueError(f"shape_study: shapes among {SHAPES}, got {s!r}")
    conditions = {s: tuple((bcs or {}).get(s, SHAPE_CONDITIONS[s])) for s in shapes}
    h = min(sizes) / 8.0 if element_size is None else float(element_size)
    rng, _ = make_rng(seed)
    study = ShapeStudy(phase=int(phase))
    cube_factor = (math.pi / 6.0) ** (1.0 / 3.0) if equal_volume else 1.0
    for size in sizes:
        lengths = {"ball": size, "cube": size * cube_factor}
        half = 0.5 * max(lengths[s] for s in shapes)
        if "cube" in shapes and not micro.domain.periodic:
            half = max(half, 0.5 * lengths["cube"])
        for r in range(int(realizations)):
            for _ in range(max(1, int(max_draws))):
                centre = _centres(micro, half, 1, rng)[0]
                if target_fraction is None:
                    break
                probe = spherical_window(micro, lengths["ball"], centre=centre,
                                         divisions=max(2, round(lengths["ball"] / h)))  # fmt: skip
                frac = probe.phase_fractions().get(int(phase), 0.0)
                if abs(frac - float(target_fraction)) <= fraction_tolerance:
                    break
            else:
                log.warning("shape_study: no centre within the tolerance of the fraction; "
                            "the last one is kept")  # fmt: skip
            for shape in shapes:
                n = max(2, round(lengths[shape] / h))
                mesh = window(micro, shape, lengths[shape], centre=centre, divisions=n,
                              order=order)  # fmt: skip
                fraction = mesh.phase_fractions().get(int(phase), 0.0)
                study.meshes.append(
                    {
                        "shape": shape,
                        "size": size,
                        "realization": r,
                        "nodes": mesh.n_nodes,
                        "elements": mesh.n_elements,
                    }
                )
                for bc in conditions[shape]:
                    problem = FEElasticProblem(mesh, materials, bc, solver=solver, tol=tol)
                    c, _ = stiffness_tensor(problem)
                    study.rows.append(
                        {
                            "shape": shape,
                            "bc": problem.bc,
                            "size": size,
                            "length": lengths[shape],
                            "volume": mesh.box_volume,
                            "realization": r,
                            "centre": centre.tolist(),
                            "fraction": fraction,
                            "stiffness": c.tolist(),
                            **stiffness_measures(c),
                        }
                    )
            log.info("shape_study: size %g, window %d of %d", size, r + 1, realizations)
    return study
