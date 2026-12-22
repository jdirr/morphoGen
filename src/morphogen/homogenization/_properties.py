"""The properties that :func:`~morphogen.homogenization.apparent.homogenize` gives: what the
library knows of each, written once (:data:`TABLE`), and the run from which each is computed
(:class:`Run`).

A new property is an entry of the table and the function that computes it from a run. The
entry says the physics of its problem, the samples and the boundary conditions that it takes
and the options of ``homogenize`` that are its own.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import KW_ONLY, dataclass
from functools import cached_property

from morphogen.homogenization.fe import integration_of
from morphogen.homogenization.materials import Material
from morphogen.homogenization.panels import panel_collapse, panel_result
from morphogen.homogenization.plate_buckling import PLATE_PATH, plate_buckling
from morphogen.homogenization.plate_collapse import COLLAPSE_RESULTANTS, plate_collapse
from morphogen.homogenization.plate_strength import plate_strength
from morphogen.homogenization.plates import (
    SHEAR_KEYS,
    PlateProblem,
    panel_sound,
    plate_bowing,
    plate_conductance,
    plate_inertance,
    plate_permeance,
    plate_stiffness,
)
from morphogen.mesh.tetra import TetMesh
from morphogen.stopping import checkpoint

log = logging.getLogger("morphogen")

#: The conditions of a periodic cell
PERIODIC = ("periodic",)


@dataclass(frozen=True, eq=False)
class Run:
    """A sample under one boundary condition, with the options of
    :func:`~morphogen.homogenization.apparent.homogenize` (of the same names), and the
    problems that its properties share, each built once."""

    sample: object
    materials: dict[int, Material]
    #: the names of the properties asked for
    properties: tuple[str, ...]
    _: KW_ONLY
    bc: str = "periodic"
    solver: str
    tol: float
    maxiter: int | None
    integration: str | None
    # the options of some properties only (Property.options)
    sound: dict | None
    strength: dict | None
    collapse: dict | None
    buckling: dict | None
    panel: dict | None

    @cached_property
    def plate(self) -> PlateProblem:
        """The cell of the plate, whose solutions serve its stiffness, its shear, its bowing,
        its elastic limits and its collapse."""
        return PlateProblem(self.sample, self.materials, solver=self.solver, tol=self.tol,
                            maxiter=self.maxiter,
                            integration=self.integration or "full")  # fmt: skip

    @cached_property
    def plate_law(self) -> dict:
        """The stiffness of the plate, with its transverse shear if a property needs it."""
        shear = not {"plate_shear", "plate_sound", "plate_panel"}.isdisjoint(self.properties)
        return plate_stiffness(self.sample, self.materials, shear=shear, problem=self.plate)


@dataclass(frozen=True)
class Property:
    """What the library knows of a property of
    :func:`~morphogen.homogenization.apparent.homogenize`."""

    name: str
    #: the physics of its problem
    physics: str
    #: the kinds of samples that it takes
    samples: tuple[type, ...]
    #: its result for a run
    compute: Callable[[Run], object]
    _: KW_ONLY
    #: the boundary conditions that it takes
    conditions: tuple[str, ...] = PERIODIC
    #: the options of homogenize that are its own, each a field of Run
    options: tuple[str, ...] = ()
    #: what is said of a sample of another kind (None: what computes the property says it)
    needs: str | None = None
    #: what it asks besides of a sample and of the conditions asked for
    check: Callable[[Property, object, list[str]], None] | None = None

    def refuse(self, sample) -> None:
        """Raise for a sample that the property does not take."""
        if self.needs is not None and not isinstance(sample, self.samples):
            raise ValueError(f"{self.name}: {self.needs}")


def compute(run: Run, asked: Iterable[Property]) -> dict:
    """The results ``<property>.<bc>`` of the properties ``asked`` that take the boundary
    condition of the run."""
    out = {}
    for entry in asked:
        checkpoint()  # each property a stop of morphogen.stopping
        if run.bc in entry.conditions:
            out[f"{entry.name}.{run.bc}"] = entry.compute(run)
        elif entry.conditions != PERIODIC:  # (a periodic cell: once, whatever the others)
            log.info("%s skipped for %s boundary conditions", entry.name, run.bc)
    return out


# -- the plates ---------------------------------------------------------------------------


def _check_plate(entry: Property, sample, conditions: list[str]) -> None:
    entry.refuse(sample)
    if "periodic" not in conditions:
        raise ValueError(f"{entry.name}: the cell of a plate is periodic in its plane "
                         "(periodic conditions)")  # fmt: skip


def _check_holes(entry: Property, sample, conditions: list[str]) -> None:
    _check_plate(entry, sample, conditions)
    if "plate_cell" not in sample.metadata:
        raise ValueError(f"{entry.name}: the cell of a plate stacked over a mesh of its plane "
                         "(plate_cell), whose holes go through it")  # fmt: skip


def _plate_stiffness(run: Run) -> dict:
    return {k: v for k, v in run.plate_law.items() if k not in SHEAR_KEYS}


def _plate_shear(run: Run) -> dict:
    return run.plate_law


def _plate_sound(run: Run) -> dict:
    return panel_sound(run.plate_law, **(run.sound or {}))


def _plate_panel(run: Run) -> dict:
    if "size" not in (run.panel or {}):
        raise ValueError("plate_panel: the size of the panel (panel={'size': [a, b]})")
    return panel_result(run.plate_law, **run.panel)


def _plate_strength(run: Run) -> dict:
    options = run.strength or {}
    limits = plate_strength(run.sample, run.materials, problem=run.plate,
                            criterion=options.get("criterion", "von_mises"),
                            strengths=options.get("strengths"))  # fmt: skip
    values = limits.limits()
    first = {name: limits.critical({name.lstrip("-"): -1.0 if name[0] == "-" else 1.0})["phase"]
             for name in values}  # fmt: skip
    return {"limits": values, "first": first, "criterion": limits.criterion}


def _plate_collapse(run: Run) -> dict:
    options = run.collapse or {}
    panel = options.get("panel")
    res = plate_collapse(run.sample, run.materials, strengths=options.get("strengths"),
                         resultants=tuple(options.get("resultants") or COLLAPSE_RESULTANTS),
                         lines=options.get("lines") or (8 if panel else None),
                         # (the same elements: those of the collapse have 10 nodes)
                         problem=run.plate if run.sample.order == 2 else None)  # fmt: skip
    out = {"limits": res.limits, "reserve": res.reserve, "elastic": res.elastic,
           "settled": res.settled}  # fmt: skip
    if res.yield_lines is not None:
        keys = ("angles", "moments", "elastic", "hinges", "settled")
        out["yield_lines"] = {key: getattr(res.yield_lines, key).tolist() for key in keys}
    if panel:
        edges = panel.get("edges", "SSSS")
        mechanism = panel_collapse(res.yield_lines, panel["size"], edges)
        out["panel"] = {"size": [float(v) for v in panel["size"]], "edges": edges,
                        "pressure": mechanism.pressure,
                        "rotations": mechanism.rotations.tolist()}  # fmt: skip
    return out


def _plate_buckling(run: Run) -> dict:
    if integration_of(run.integration) != "full":
        log.warning("plate_buckling: no integration %r of its elements, integrated in full",
                    run.integration)  # fmt: skip
    options = run.buckling or {}
    changes = {key: options.get(key) for key in ("temperature", "content", "held")}
    unloaded = [0.0, 0.0, 0.0] if changes["temperature"] or changes["content"] else None
    bands = plate_buckling(run.sample, run.materials,
                           options.get("forces", unloaded or [-1.0, 0.0, 0.0]),
                           tuple(options.get("path", PLATE_PATH)),
                           modes=int(options.get("modes", 2)),
                           points=int(options.get("points", 4)), **changes)  # fmt: skip
    minima = bands.minima()
    return {"corners": bands.corners(), "local": minima[0][0] if minima else float("nan"),
            "factors": bands.factors, "wavevectors": bands.wavevectors}  # fmt: skip


def _plate_conductance(run: Run) -> dict:
    return plate_conductance(run.sample, run.materials, solver=run.solver, tol=run.tol,
                             maxiter=run.maxiter)  # fmt: skip


def _plate_bowing(run: Run) -> dict:
    return plate_bowing(run.sample, run.materials, solver=run.solver, tol=run.tol,
                        maxiter=run.maxiter, problem=run.plate)  # fmt: skip


def _plate_permeance(run: Run) -> dict:
    solver = run.solver if run.solver in ("direct", "minres") else "auto"
    return plate_permeance(run.sample, run.materials, solver=solver, tol=run.tol)


def _plate_inertance(run: Run) -> dict:
    return plate_inertance(run.sample, run.materials, solver=run.solver, tol=run.tol)


def _plate(name: str, compute, *options: str, check=_check_plate) -> Property:
    return Property(name, "plate", (TetMesh,), compute, options=options, check=check,
                    needs="the cell of a plate is a tetrahedral mesh of its box (TetMesh), "
                          "its faces along z free")  # fmt: skip


# -- the table ----------------------------------------------------------------------------

#: The properties by name
TABLE: dict[str, Property] = {entry.name: entry for entry in (
    _plate("plate_stiffness", _plate_stiffness),
    _plate("plate_shear", _plate_shear),
    _plate("plate_sound", _plate_sound, "sound"),
    _plate("plate_strength", _plate_strength, "strength"),
    _plate("plate_collapse", _plate_collapse, "collapse"),
    _plate("plate_buckling", _plate_buckling, "buckling"),
    _plate("plate_panel", _plate_panel, "panel"),
    _plate("plate_conductance", _plate_conductance),
    _plate("plate_bowing", _plate_bowing),
    _plate("plate_permeance", _plate_permeance, check=_check_holes),
    _plate("plate_inertance", _plate_inertance, check=_check_holes),
)}  # fmt: skip

#: The properties whose results come in this order, whatever that asked for
_FIXED = ("plate_panel", "plate_shear", "plate_sound", "plate_stiffness", "plate_strength",
          "plate_collapse", "plate_buckling", "plate_conductance", "plate_bowing",
          "plate_permeance", "plate_inertance")  # fmt: skip


def in_turn(names: Iterable[str]) -> list[Property]:
    """The properties ``names`` in the order in which they are computed, that of their
    results."""
    return [TABLE[name] for name in sorted(dict.fromkeys(names), key=_FIXED.index)]
