"""Stacked Miura honeycombs pressed along their tubes, their sides free or held, against the
computations of Schiavone and McShane (2027).

**The honeycombs** (:data:`GEOMETRIES`, :func:`honeycomb`). Four geometries of facets of 1.25 by 1,
walls of a fortieth of the longer side, of the model ``miura_origami``: ``A``, folded far and
auxetic; ``B``, of sharp facets; ``C``, nearly flat sheets, whose tubes are almost straight prisms;
``D``, of nearly rectangular facets. The load is along ``z``, the axis of the tubes; the sides are
free, or held along ``x`` (the corrugation), along ``y`` (the normal of the sheets) or along both.

**What the article gives.** The moduli of the cells at small strains, by solid elements with the
strain along ``z``, the sides held by the nodes of their edges (:data:`PUBLISHED`, its Table 2, in
thousandths of the modulus of the solid, a Poisson's ratio of 0.3). The nominal stress of arrays of
5 x 5 x 5 cells of a rubber of 1 GPa crushed between rigid plates to half their height, by explicit
dynamics with shells: morphoGen's readings of its figures are in :data:`READINGS`, to some 5 %.

**What is computed.** The moduli of the periodic cell on meshes that follow its walls
(:func:`moduli`), the map of the stiffening over the two angles (:func:`stiffening_map`), and small
arrays crushed between plates (:mod:`morphogen.lattices.crushing`). The map and the curves of the
arrays take hours: :func:`computed_map` and :func:`computed_curves` read them from the package,
``examples/origami_honeycombs.py`` computes them again (docs/case_origami_honeycombs.md).
"""

from __future__ import annotations

import csv
from importlib.resources import files

import numpy as np

from morphogen.homogenization.apparent import homogenize
from morphogen.homogenization.materials import VOID, Material
from morphogen.mesh.folded import folded_mesh
from morphogen.models.miura import MiuraOrigami

#: The source of the published results
SOURCE = (
    "A. Schiavone, G. McShane, Mechanics of elastomeric origami honeycombs under laterally "
    "constrained compression, Int. J. Mech. Sci. 334 (2027) 112350, "
    "doi:10.1016/j.ijmecsci.2026.112350, CC BY"
)

#: The sides of the facets (``a``, ``b``) and the thickness of the walls over ``a``
SIDE, CREASE, THICKNESS = 1.25, 1.0, 0.025

#: The geometries of the article: the dihedral angle of the folds and the acute angle of the
#: facets (degrees)
GEOMETRIES = {"A": (60.0, 49.1), "B": (98.1, 30.0), "C": (152.1, 49.1), "D": (98.1, 76.1)}

#: The sides held
HELD = ("free", "x", "y", "xy")

#: Its moduli along ``z`` (Table 2), in thousandths of that of the solid, in the order of
#: :data:`HELD`
PUBLISHED = {
    "A": (0.12, 0.34, 0.61, 0.62),
    "B": (1.19, 1.67, 3.88, 3.92),
    "C": (7.77, 13.81, 18.53, 19.11),
    "D": (0.24, 1.07, 1.07, 1.26),
}

#: morphoGen's readings of its curves of crushing (``E`` = 1 GPa), by geometry, then by sides
#: held and plates (``friction``: Coulomb's, of 0.25; ``rough``: no slip): the strain and the
#: stress in thousandths of ``E``, for geometry A at a strain of 0.2, for C at the first peak
READINGS = {
    "A": {
        ("free", "friction"): (0.2, 0.0245),
        ("free", "rough"): (0.2, 0.044),
        ("x", "friction"): (0.2, 0.059),
        ("y", "friction"): (0.2, 0.072),
        ("xy", "friction"): (0.2, 0.0775),
        ("xy", "rough"): (0.2, 0.093),
    },
    "C": {
        ("free", "friction"): (0.04, 0.53),
        ("free", "rough"): (0.04, 0.565),
        ("x", "friction"): (0.11, 0.90),
        ("y", "friction"): (0.07, 0.83),
        ("xy", "friction"): (0.075, 0.86),
        ("xy", "rough"): (0.065, 0.85),
    },
}


def honeycomb(geometry: str | tuple[float, float]) -> MiuraOrigami:
    """The honeycomb of a geometry of the article, by its name or by its two angles."""
    fold, facet = GEOMETRIES[geometry] if isinstance(geometry, str) else geometry
    return MiuraOrigami(side=SIDE, crease=CREASE, facet_angle=float(facet), fold_angle=float(fold),
                        thickness=THICKNESS * SIDE)  # fmt: skip


def moduli(geometry, divisions: tuple[int, int] = (12, 10), *, through: int = 2,
           poisson: float = 0.3) -> dict[str, float]:  # fmt: skip
    """The moduli of the periodic cell along ``z``, over that of the solid, the sides as in
    :data:`HELD`, and its Poisson's ratios ``nu_zx`` and ``nu_zy``, by tetrahedra of ten nodes:
    ``divisions`` and ``through`` as in :func:`~morphogen.mesh.folded.folded_mesh`."""
    model = honeycomb(geometry)
    mesh = folded_mesh(model.generate(model.cell_domain()), divisions=divisions, through=through)
    phases = {0: VOID, 1: Material(young=1.0, poisson=poisson)}
    found = homogenize(mesh, phases, properties=["stiffness"], solver="direct")
    c = found["stiffness.periodic"]
    return {
        "free": float(c["E3"]),
        "x": float(c["E3_held_1"]),
        "y": float(c["E3_held_2"]),
        "xy": float(c["E3_held_12"]),
        "nu_zx": float(c["nu31"]),
        "nu_zy": float(c["nu32"]),
    }


def stiffening_map(fold_angles, facet_angles, progress=None, **options) -> list[dict[str, float]]:
    """:func:`moduli` for every pair of a dihedral angle and an angle of the facets, as rows
    (``fold_angle``, ``facet_angle``, the moduli); ``progress``: called with each row."""
    rows = []
    for facet in facet_angles:
        for fold in fold_angles:
            row = {"fold_angle": float(fold), "facet_angle": float(facet)}
            row.update(moduli((fold, facet), **options))
            rows.append(row)
            if progress is not None:
                progress(row)
    return rows


def _table(name: str) -> list[dict[str, str]]:
    path = files("morphogen.validation") / "data" / name
    return list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))


def computed_map() -> dict[str, np.ndarray]:
    """The map of the moduli over the two angles, computed once by :func:`stiffening_map`:
    the axes ``fold_angle`` and ``facet_angle`` (degrees), and the grids (facet angles x fold
    angles) of the moduli of :data:`HELD` and of the two ratios."""
    rows = _table("origami_map.csv")
    fold = np.unique([float(r["fold_angle"]) for r in rows])
    facet = np.unique([float(r["facet_angle"]) for r in rows])
    out = {"fold_angle": fold, "facet_angle": facet}
    for name in (*HELD, "nu_zx", "nu_zy"):
        grid = np.full((len(facet), len(fold)), np.nan)
        for r in rows:
            at = (
                np.searchsorted(facet, float(r["facet_angle"])),
                np.searchsorted(fold, float(r["fold_angle"])),
            )
            grid[at] = float(r[name])
        out[name] = grid
    return out


def computed_curves() -> dict[tuple[str, str, str], dict[str, np.ndarray]]:
    """The curves of crushing of arrays of 2 x 2 x 2 cells, computed once, by geometry, sides held
    and plates (``rough`` or ``smooth``): the nominal ``strain``, the ``stress`` over the modulus
    of the solid (0.475 its Poisson's ratio) and the share of the walls that ``touches`` another."""
    out: dict[tuple[str, str, str], dict[str, list[float]]] = {}
    for r in _table("origami_crushing.csv"):
        curve = out.setdefault((r["geometry"], r["held"], r["plates"]), {})
        for name in ("strain", "stress", "touches"):
            curve.setdefault(name, []).append(float(r[name]))
    return {key: {k: np.array(v) for k, v in curve.items()} for key, curve in out.items()}
