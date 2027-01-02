"""The solid and the cell of an architecture chosen together, for a target stiffness or the least
mass.

A search over cells alone holds the solid fixed, and one over solids alone the cell; the best pair
is found by neither. Here every cell of a list is made of every solid of another: the stiffness of a
cell is computed once and moved to each solid (:mod:`morphogen.homogenization.any_solid`: exactly in
the plane, by the estimate of two solutions in space), which takes microseconds. The whole product
is looked at, so that the best pair is the best of the lists: 77 solids of the library and 1,663
cells are ranked in some hundredths of a second.

:class:`CellCatalogue` holds the cells and their stiffnesses; :func:`choose` gives the best pairs:

* nearest to a ``target`` stiffness, whose entries may be left free;
* stiffer than a stiffness in every strain (``at_least``, in the order of the quadratic forms);
* within ``limits`` on the moduli, the density or the solid fraction;
* of the least density, or of the least or largest value of any of these properties.

:func:`front` gives the pairs that no other beats in two properties at once, such as the density and
a modulus: the chart of Ashby with the cells in it.

    >>> from morphogen.design import pixel_quadrants
    >>> from morphogen.library import default_library
    >>> from morphogen.optimization import CellCatalogue, choose
    >>> cells = CellCatalogue.from_pixels(pixel_quadrants(3), quadrants=True)
    >>> metals = default_library().search(category="metal", has=("density", "young"))
    >>> best = choose(cells, metals, limits={"E1": (20, None), "E2": (20, None)}, units="GPa")[0]
    >>> best.stiffness.shape
    (3, 3)
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen.homogenization.any_solid import AnySolid, change_solid
from morphogen.homogenization.materials import Material

__all__ = ["CellCatalogue", "Choice", "choose", "front"]

#: What the order of the quadratic forms may miss, over the size of the stiffness asked
ROUNDED = 1e-9


@dataclass(frozen=True)
class Choice:
    """A cell made of a solid: their names, the ``index`` of the cell in its catalogue, its
    ``stiffness`` (3 x 3 in the plane, 6 x 6 in space), its ``density`` (None when the solid has
    none), the ``fraction`` of the solid, the ``value`` of what was minimized and, with a target,
    its ``distance`` from it, relative."""

    solid: str
    cell: str
    index: int
    stiffness: np.ndarray = field(repr=False, compare=False)
    fraction: float = 1.0
    density: float | None = None
    value: float = 0.0
    distance: float | None = None
    #: The moduli of the cell (``E1``, ``nu12``, ``G12``...)
    moduli: dict = field(default_factory=dict, repr=False, compare=False)


class CellCatalogue:
    """A list of cells whose stiffness is known for any solid.

    In the plane: ``stiffness``, ``(cells, 3, 3)`` (Voigt order 11, 22, 12, engineering shears), of
    porous cells made of one ``solid`` (a :class:`~morphogen.homogenization.Material`, or its
    Young's modulus and its Poisson's ratio) in ``plane`` ``"stress"`` or ``"strain"``; in space, a
    list of :class:`~morphogen.homogenization.AnySolid`. ``fraction``: those of the solid in the
    cells; ``names``: theirs (their numbers by default). :meth:`from_pixels` solves images."""

    def __init__(self, stiffness, solid=(1.0, 0.0), *, fraction=None, plane: str = "stress",
                 names: Sequence[str] | None = None):  # fmt: skip
        self.plane, self.volumes, self.solid = plane, None, solid
        if len(stiffness) and isinstance(stiffness[0], AnySolid):
            self.volumes = tuple(stiffness)
            if fraction is None:
                fraction = [v.fraction for v in self.volumes]
            self.reference = np.stack([v.stiffness[0] for v in self.volumes])
        else:
            self.reference = np.asarray(stiffness, dtype=float)
            if self.reference.ndim != 3 or self.reference.shape[1:] != (3, 3):
                raise ValueError("stiffness: (cells, 3, 3) in the plane, or a list of AnySolid")
            change_solid(self.reference[0], solid, solid, plane=plane)  # (their checks)
        count = len(self.reference)
        if fraction is None or any(f is None for f in np.ravel(fraction)):
            raise ValueError("fraction: that of the solid in each cell")
        self.fraction = np.broadcast_to(np.asarray(fraction, dtype=float), (count,)).copy()
        if not np.all((self.fraction > 0) & (self.fraction <= 1 + 1e-12)):
            raise ValueError("fraction: in (0, 1]")
        self.names = [str(k) for k in range(count)] if names is None else [str(n) for n in names]
        if len(self.names) != count:
            raise ValueError(f"names: one for each of the {count} cells")

    def __len__(self) -> int:
        return len(self.reference)

    @classmethod
    def from_pixels(cls, cells, *, plane: str = "stress", names=None, **options) -> CellCatalogue:
        """That of periodic images of a solid (not 0) and its voids, or of quadrants
        (``quadrants=True``), solved by :func:`~morphogen.homogenization.pixel_stiffness`, whose
        ``options`` are taken."""
        from morphogen.homogenization.fine_pixels import pixel_stiffness

        cells = np.asarray(cells) != 0
        if cells.ndim != 3:
            raise ValueError("cells: images (cells, nx, ny)")
        solid = Material(young=1.0, poisson=0.0)
        stiffness = pixel_stiffness(cells, {1: solid}, plane=plane, **options)
        return cls(stiffness, solid, fraction=cells.mean(axis=(1, 2)), plane=plane, names=names)

    def stiffness(self, young: float, poisson: float) -> np.ndarray:
        """The stiffness of every cell made of a solid."""
        if self.volumes is None:
            return change_solid(self.reference, self.solid, (young, poisson), plane=self.plane)
        return np.stack([v.of(young, poisson) for v in self.volumes])

    def properties(self, young: float, poisson: float, density: float | None = None) -> dict:
        """The properties of every cell made of a solid, by name: the moduli along the axes
        (``E1``, ``E2``, ``nu12``, ``nu21``, ``G12``; in space, all of those of
        :func:`~morphogen.homogenization.postprocess.engineering_constants`), the
        ``stiffness``, the ``fraction`` and, with the ``density`` of the solid, the
        ``density``."""
        c = self.stiffness(young, poisson)
        s = np.linalg.inv(c)
        d = 2 if c.shape[-1] == 3 else 3
        out = {f"E{i + 1}": 1.0 / s[:, i, i] for i in range(d)}
        for i in range(d):
            for j in range(d):
                if i != j:
                    out[f"nu{i + 1}{j + 1}"] = -s[:, i, j] / s[:, i, i]
        for k, name in ((2, "G12"),) if d == 2 else ((3, "G23"), (4, "G31"), (5, "G12")):
            out[name] = 1.0 / s[:, k, k]
        out |= {"stiffness": c, "fraction": self.fraction}
        if density is not None:
            out["density"] = self.fraction * float(density)
        return out

    def save(self, path) -> Path:
        """Write the catalogue of a plane as a file ``.npz``."""
        if self.volumes is not None:
            raise ValueError("save: a catalogue of plane cells")
        path = Path(path)
        solid = self.solid
        if isinstance(solid, Material):
            solid = solid.young, solid.poisson
        with open(path, "wb") as file:
            np.savez_compressed(file, stiffness=self.reference, solid=np.array(solid, dtype=float),
                                fraction=self.fraction, plane=np.array(self.plane),
                                names=np.array(self.names))  # fmt: skip
        return path

    @classmethod
    def load(cls, path) -> CellCatalogue:
        """The catalogue of a file that :meth:`save` wrote."""
        with np.load(path, allow_pickle=False) as data:
            return cls(data["stiffness"], tuple(data["solid"].tolist()), fraction=data["fraction"],
                       plane=str(data["plane"]), names=data["names"].tolist())  # fmt: skip


def _solids(solids, units) -> dict[str, tuple[float, float, float | None]]:
    """The Young's modulus, the Poisson's ratio and the density of each solid, by name."""
    from morphogen.library import Entry, default_library

    if isinstance(solids, Mapping):
        items = list(solids.items())
    else:
        items = [(s.name if isinstance(s, Entry) else str(s), s) for s in solids]
    out = {}
    for name, solid in items:
        if isinstance(solid, str):
            solid = default_library()[solid]
        if isinstance(solid, Entry):
            solid = solid.material(units, isotropic=True)
        if isinstance(solid, Material):
            if solid.young is None:
                raise ValueError(f"solid {name!r}: an isotropic material with elastic constants")
            solid = solid.young, solid.poisson, solid.density
        young, poisson, density = (*solid, None)[:3]
        out[str(name)] = float(young), float(poisson), None if density is None else float(density)
    if not out:
        raise ValueError("solids: one at least")
    return out


def _distance(stiffness, target) -> np.ndarray:
    """The distance from a target, over its size (the norm of the tensors of order four), its
    entries that are not numbers left free."""
    size = len(target)
    w = np.array([1.0] * (2 if size == 3 else 3) + [np.sqrt(2.0)] * (1 if size == 3 else 3))
    weight = np.where(np.isnan(target), 0.0, np.outer(w, w))
    goal = np.nan_to_num(target)
    return np.linalg.norm(weight * (stiffness - goal), axis=(1, 2)) / np.linalg.norm(weight * goal)


def choose(catalogue: CellCatalogue, solids, *, target=None, at_least=None,
           limits: Mapping | None = None, objective: str | Callable | None = None, count: int = 10,
           per_solid: bool = False, units=None) -> list[Choice]:  # fmt: skip
    """The best pairs of a solid and of a cell of a ``catalogue``, the best first.

    ``solids``: entries or names of the library of materials (crystals as polycrystals without
    texture; ``units``: those in which their values are taken, SI by default), or a mapping of names
    to a :class:`~morphogen.homogenization.Material` or to ``(young, poisson, density)``.

    ``target``: a stiffness (3 x 3 in the plane, 6 x 6 in space; NaN where it is free) to come
    nearest to, in the norm of the tensors; ``at_least``: a stiffness that the cell must exceed in
    every strain; ``limits``: the least and the largest value (or None) of properties of
    :meth:`CellCatalogue.properties`, ``{"nu12": (None, 0), "density": (0, 1500)}``.

    ``objective``: what is minimized, the name of a property or of its opposite (``"-E1"``: the
    largest), ``"distance"`` to the target, or a function of the properties of the cells of one
    solid; by default the distance with a target and the density without. ``count``: how many pairs,
    at the most; ``per_solid``: the best cell of each solid. An empty list: no pair meets what is
    asked."""
    size = catalogue.reference.shape[-1]
    asked = {}
    for name, value in (("target", target), ("at_least", at_least)):
        if value is not None:
            value = np.asarray(value, dtype=float)
            if value.shape != (size, size) or np.isnan(value).all():
                raise ValueError(f"{name}: a stiffness, {size} x {size}")
            asked[name] = value
    if at_least is not None and not np.all(np.isfinite(asked["at_least"])):
        raise ValueError("at_least: a whole stiffness, without free entries")
    if objective is None:
        objective = "density" if target is None else "distance"
    found = []
    for name, p in _made(catalogue, solids, units):
        c = p["stiffness"]
        if target is not None:
            p["distance"] = _distance(c, asked["target"])
        kept = _within(p, limits, name)
        if at_least is not None:
            least = np.linalg.eigvalsh(c - asked["at_least"])[:, 0]
            kept &= least >= -ROUNDED * np.abs(asked["at_least"]).max()
        if callable(objective):
            value = np.asarray(objective(p), dtype=float)
        else:
            value = _property(p, objective, name)
        rows = np.flatnonzero(kept)
        for k in rows[np.argsort(value[rows], kind="stable")][: 1 if per_solid else count]:
            found.append(_chosen(catalogue, name, p, k, value[k]))
    return sorted(found, key=lambda one: one.value)[:count]


def _made(catalogue, solids, units):
    """The properties of the cells made of each solid, in turn."""
    for name, solid in _solids(solids, units).items():
        yield name, catalogue.properties(*solid)


def _within(properties, limits, solid: str) -> np.ndarray:
    """Which cells keep the limits."""
    kept = np.ones(len(properties["fraction"]), dtype=bool)
    for key, (low, high) in dict(limits or {}).items():
        value = _property(properties, key, solid)
        kept &= value >= (-np.inf if low is None else low)
        kept &= value <= (np.inf if high is None else high)
    return kept


def _chosen(catalogue, solid: str, p: dict, k, value) -> Choice:
    """The pair of a solid and of the cell ``k``."""
    given = {key: float(p[key][k]) for key in ("density", "distance") if key in p}
    moduli = {key: float(v[k]) for key, v in p.items() if key[0] in "EG" or key[:2] == "nu"}
    return Choice(solid, catalogue.names[k], int(k), p["stiffness"][k], float(p["fraction"][k]),
                  value=float(value), moduli=moduli, **given)  # fmt: skip


def _property(properties: dict, key: str, solid: str) -> np.ndarray:
    """The values of a property of the cells, or of its opposite (``"-E1"``)."""
    sign, key = (-1.0, key[1:]) if key.startswith("-") else (1.0, key)
    if key not in properties or key == "stiffness":
        known = ", ".join(k for k in properties if k != "stiffness")
        missing = f"the density of {solid!r} is not known" if key == "density" else f"among {known}"
        raise ValueError(f"no property {key!r}: {missing}")
    return sign * properties[key]


def front(catalogue: CellCatalogue, solids, lower: str = "density", higher: str = "E1", *,
          limits: Mapping | None = None, units=None) -> list[Choice]:  # fmt: skip
    """The pairs of a solid and of a cell that no other beats at once in a property wanted
    ``lower`` and in one wanted ``higher`` (``"-nu12"``: its opposite), by increasing ``lower``;
    ``solids``, ``limits`` and ``units`` as in :func:`choose`."""
    found = []
    for name, p in _made(catalogue, solids, units):
        x, y = _property(p, lower, name), _property(p, higher, name)
        rows, best = np.flatnonzero(_within(p, limits, name)), -np.inf
        for k in rows[np.lexsort((-y[rows], x[rows]))]:
            if y[k] > best:
                found.append((float(y[k]), _chosen(catalogue, name, p, k, x[k])))
                best = y[k]
    out, best = [], -np.inf
    for value, one in sorted(found, key=lambda pair: (pair[1].value, -pair[0])):
        if value > best:
            out.append(one)
            best = value
    return out
