"""The section ``rve``: the study of a representative volume, its properties, their names."""

from __future__ import annotations

import logging
import math

import numpy as np

from morphogen.analysis.measures import MEASURES
from morphogen.config._checks import (
    ConfigError,
    _check_keys,
    _float,
    _floats,
    _integer,
    _items,
    _natural,
    _positive_float,
    _positive_int,
)
from morphogen.config._meshes import _meshes_of_the_plane
from morphogen.config._specs import FATIGUE_QUANTITIES, HomogenizationSpec, RunConfig, RVESpec
from morphogen.homogenization._properties import PERIODIC, TABLE
from morphogen.homogenization.apparent import (
    PROPERTIES,
)
from morphogen.homogenization.core import VOIGT_NAMES, boundary_condition
from morphogen.homogenization.paths import PathQuantity
from morphogen.rve.study import TENSOR_PROPERTIES

log = logging.getLogger("morphogen")


def _rve_properties(value, homog: HomogenizationSpec | None) -> list[str]:
    """RVE properties: measures, apparent properties (all their BCs) or '<prop>.<bc>', the
    stiffness ('stiffness' or 'stiffness.<bc>': its mean and compliance per volume) and the
    conductivity tensor ('conductivity_tensor', '.<bc>') like the tensors of the other
    transport phenomena, quantities of the curves of the loading paths
    ('<path>.<quantity>[@<time>][.<bc>]': a column, or 'strength' and 'work') and scalar
    results of the strong couplings and of the harmonic properties
    ('<property>.<entry>[.<bc>]': 'piezoelectric.e33', 'dynamic_stiffness.shear_loss_1')."""
    series = homog.series() if homog is not None else []
    tensors = homog.tensors() if homog is not None else []
    if value is None:
        return ["volume_fraction", *series, *tensors]
    out = []
    for item in _items("rve.properties", value, "a list of properties"):
        item = str(item)
        if item in MEASURES or item in series or item in tensors:
            names = [item]
        elif homog is not None and item in homog.properties and item in PROPERTIES:
            names = [f"{item}.{bc}" for bc in homog.boundary_conditions]
        elif item in TENSOR_PROPERTIES and any(t.startswith(f"{item}.") for t in tensors):
            names = [t for t in tensors if t.startswith(f"{item}.")]
        elif homog is not None and "." in item and item.partition(".")[0] in homog.paths:
            names = [_path_quantity(item, homog)]
        elif homog is not None and item.partition(".")[0] in _entry_properties(homog):
            names = [_property_entry(item, homog)]
        else:
            heads = [p for p in TENSOR_PROPERTIES if any(t.startswith(f"{p}.") for t in tensors)]
            allowed = list(MEASURES) + series + heads + tensors
            if homog is not None and homog.paths:
                allowed.append("<path>.<quantity>[@<time>][.<bc>] (e.g. tension.S11@5)")
            for prop in _entry_properties(homog) if homog is not None else ():
                allowed.append(
                    f"{prop}.<entry>[.<bc>] (e.g. {prop}.{_entry_names(prop, homog)[0]})"
                )
            raise ConfigError(f"rve.properties: unknown value {item!r}; allowed: {allowed}")
        out.extend(n for n in names if n not in out)
    return out


def path_quantities(names, homog: HomogenizationSpec | None) -> list[PathQuantity]:
    """The quantities of the loading paths of ``homog`` among the RVE properties ``names``."""
    if homog is None or not homog.paths:
        return []
    return [PathQuantity.parse(n) for n in names if "." in n and n.partition(".")[0] in homog.paths]


def _entry_properties(homog: HomogenizationSpec) -> list[str]:
    """The properties computed whose results have named scalars."""
    return [p for p in homog.properties if p in TABLE and TABLE[p].names is not None]


def _entry_names(prop: str, homog: HomogenizationSpec) -> tuple[str, ...]:
    """The names of the scalar results of a property of ``homog``."""
    return TABLE[prop].entry_names(homog)


def _property_entry(item: str, homog: HomogenizationSpec) -> str:
    """Canonical name ``<property>.<entry>[.<bc>]`` of a scalar result of a property,
    checked against the names and the boundary conditions of its results."""
    prop, _, rest = item.partition(".")
    entry, _, bc = rest.partition(".")
    names = _entry_names(prop, homog)
    if entry not in names:
        shown = ", ".join(names[:12]) + (" ..." if len(names) > 12 else "")
        raise ConfigError(
            f"rve.properties: {item!r}: unknown result {entry!r} of {prop}; use one of {shown}"
        )
    if TABLE[prop].conditions != PERIODIC:
        solved = [b for b in homog.boundary_conditions if b in TABLE[prop].conditions]
        if bc:
            try:
                bc = boundary_condition(bc)
            except ValueError as exc:
                raise ConfigError(f"rve.properties: {item!r}: {exc}") from None
            if bc not in solved:
                raise ConfigError(
                    f"rve.properties: {item!r}: {prop} is computed under {solved} conditions"
                )
        return f"{prop}.{entry}" + (f".{bc}" if bc else "")
    if bc and bc != "periodic":
        raise ConfigError(f"rve.properties: {item!r}: {prop} is solved under periodic conditions")
    return f"{prop}.{entry}" + (".periodic" if bc else "")


def property_entries(names, homog: HomogenizationSpec | None) -> list[tuple[str, str]]:
    """The scalar results ``(property, entry)`` of the properties of ``homog`` among the RVE
    properties ``names``."""
    if homog is None:
        return []
    props = _entry_properties(homog)
    out = []
    for name in names:
        prop, _, rest = str(name).partition(".")
        if prop in props and rest:
            out.append((prop, rest.partition(".")[0]))
    return out


def _path_quantity(item: str, homog: HomogenizationSpec) -> str:
    """Canonical name of a quantity of a loading path, checked against the path (its
    times), the boundary conditions and the components of the curves."""
    try:
        q = PathQuantity.parse(item)
    except ValueError as exc:
        raise ConfigError(f"rve.properties: {exc}") from None
    finite = homog.nonlinear.get("kinematics") == "finite"
    families = ["E", "S", "LE", "TS"] if finite else ["E", "S"]
    allowed = [f + n for f in families for n in VOIGT_NAMES] + ["p"]
    phases = [p for p, m in homog.materials.items() if not m.void]
    allowed += [
        f"{f}{n}_{p}"
        for p in phases
        for f in (["S", "TS"] if finite else ["S"])
        for n in VOIGT_NAMES
    ]
    allowed += [f"p_{p}" for p in phases]
    # the largest stress of the loading and the work done; the columns of a fracture
    allowed += ["strength", "work"]
    if homog.fracture:
        allowed += ["damage", "crack_surface", "elastic_energy", "fracture_energy"]
    contact = homog.nonlinear.get("contact") is not None
    if contact:
        from morphogen.contact.periodic import SERIES

        allowed += list(SERIES)
    interfaces = homog.nonlinear.get("interfaces") is not None
    if interfaces:
        from morphogen.fracture.periodic import SERIES as DEBONDING

        allowed += list(DEBONDING)
    # the twinned fraction, the opening and the damage of the cleavage planes of crystals
    crystals = [m.crystal_plasticity for m in homog.materials.values() if m.crystal_plastic]
    twinned = list(dict.fromkeys(name for cp in crystals for name in cp.field_names))
    allowed += twinned
    fatigue = homog.fatigue is not None and homog.fatigue["path"] == q.path
    life = fatigue and bool(homog.fatigue.get("life"))
    if fatigue:
        allowed += list(FATIGUE_QUANTITIES) + (["fatigue_life"] if life else [])
    beremin = homog.beremin is not None and homog.beremin["path"] == q.path
    if beremin:
        from morphogen.homogenization.beremin import SERIES as BEREMIN

        allowed += list(BEREMIN)
    if q.quantity not in allowed:
        raise ConfigError(
            f"rve.properties: {item!r}: unknown quantity {q.quantity!r} of the curves; use "
            f"E11 ... S12{', LE11 ... TS12' if finite else ''}, p, a phase (S11_<phase>, "
            "p_<phase>), strength or work"
            + (", damage, crack_surface, elastic_energy, fracture_energy" if homog.fracture else "")
            + (
                ", contact_area, contact_pressure, contact_penetration, contact_dissipation"
                if contact
                else ""
            )
            + (
                ", debonded_area, interface_damage, interface_opening, interface_dissipation"
                if interfaces
                else ""
            )
            + (", fatigue_utilization, fatigue_safety, fatigue_beyond" if fatigue else "")
            + (", fatigue_life" if life else "")
            + (f", {', '.join(twinned)}" if twinned else "")
            + (", beremin_weibull, beremin_probability" if beremin else "")
        )
    if q.time is not None:
        ends = homog.paths[q.path].schedule()
        if not np.any(np.isclose(ends, q.time, rtol=1e-9, atol=1e-12)):
            raise ConfigError(
                f"rve.properties: {item!r}: no step of the path {q.path!r} ends at the time "
                f"{q.time:g} (the steps end at {[float(f'{t:.6g}') for t in ends]})"
            )
    solved = [b for b in homog.boundary_conditions if b in ("periodic", "kubc", "antipodal")]
    if q.bc is not None and q.bc not in solved:
        raise ConfigError(
            f"rve.properties: {item!r}: the paths are solved under {solved} conditions"
        )
    return q.key


def _rve(data, homog: HomogenizationSpec | None = None) -> RVESpec:
    allowed = {
        "method",
        "sizes",
        "realizations",
        "size",
        "window_sizes",
        "properties",
        "relative_errors",
        "n_realizations",
        "gamma",
        "min_volume",
        "max_volume",
        "bootstrap",
        "weights",
        "shifts",
    }
    _check_keys("rve", data, allowed)
    method = data.get("method", "ensemble")
    if method not in ("ensemble", "windows"):
        raise ConfigError("rve.method: 'ensemble' or 'windows'")
    spec = RVESpec(method=method)
    if "shifts" in data:
        if method != "windows":
            raise ConfigError("rve.shifts: the shifted tilings of the window method")
        spec.shifts = _positive_int("rve.shifts", data["shifts"])
    spec.properties = _rve_properties(data.get("properties"), homog)
    spec.relative_errors = _floats("rve.relative_errors", data.get("relative_errors", [0.01, 0.05]))
    counts = _items("rve.n_realizations", data.get("n_realizations", [1, 10]), "a list of numbers")
    spec.n_realizations = [_integer("rve.n_realizations", n) for n in counts]
    if any(e <= 0 for e in spec.relative_errors) or any(n < 1 for n in spec.n_realizations):
        raise ConfigError("rve: relative_errors must be positive and n_realizations >= 1")
    spec.gamma = None if data.get("gamma") is None else _float("rve.gamma", data["gamma"])
    low, high = data.get("min_volume") or None, data.get("max_volume")  # (0, .inf: no bound)
    high = None if high == math.inf else high
    spec.min_volume = _positive_float("rve.min_volume", low, optional=True)
    spec.max_volume = _positive_float("rve.max_volume", high, optional=True)
    spec.bootstrap = _natural("rve.bootstrap", data.get("bootstrap", 1000))
    spec.weights = str(data.get("weights", "none"))
    if spec.weights not in ("none", "n"):
        raise ConfigError("rve.weights: 'none' or 'n'")
    if method == "ensemble":
        if "sizes" not in data or "realizations" not in data:
            raise ConfigError("rve: the ensemble method needs 'sizes' and 'realizations'")
        sizes = _items("rve.sizes", data["sizes"], "a list of numbers")
        spec.sizes = [_positive_float("rve.sizes", s) for s in sizes]
        reals = data["realizations"]
        reals = reals if isinstance(reals, (list, tuple)) else [reals] * len(spec.sizes)
        if len(reals) != len(spec.sizes):
            raise ConfigError("rve.realizations: one number, or one per size")
        spec.realizations = [_positive_int("rve.realizations", r) for r in reals]
    else:
        if "size" not in data or "window_sizes" not in data:
            raise ConfigError("rve: the window method needs 'size' and 'window_sizes'")
        spec.size = _positive_float("rve.size", data["size"])
        sizes = _items("rve.window_sizes", data["window_sizes"], "a list of numbers")
        spec.window_sizes = [_positive_float("rve.window_sizes", s) for s in sizes]
        if homog is not None:
            _window_homogenization(homog)
        tensors = homog.tensors() if homog is not None else []
        bad = [p for p in spec.properties if p != "volume_fraction" and p not in tensors]
        if bad:
            raise ConfigError(
                "rve: the window method measures volume_fraction and the tensors of its "
                f"windows (stiffness, conductivity_tensor), not {bad}"
            )
    return spec


def _window_homogenization(homog: HomogenizationSpec) -> None:
    """The homogenization of a window study: the tensors of its windows (the stiffness, the
    conductivity tensor), the realization solved once per unit load by the FFT solver."""
    other = [p for p in homog.properties if p not in TENSOR_PROPERTIES]
    if other or not homog.properties:
        raise ConfigError(
            "rve: the window method computes the tensors of its windows "
            f"(homogenization.properties: stiffness, conductivity_tensor), not {other}"
        )
    if homog.loadings or homog.paths or homog.ntfa:
        raise ConfigError(
            "rve: the window method solves the unit loads of its tensors, not loadings or "
            "paths (homogenization.loadings, paths, ntfa)"
        )
    if homog.fields:
        raise ConfigError("rve: the window method writes no fields (homogenization.fields)")


def _sample_dimensions(cfg: RunConfig) -> dict[str, int]:
    """The dimension of the samples of each property of an RVE study: 3 (volumes), or 2 for those
    of a fixed thickness, whose size is an area: the layer of ``voxels.section``, the meshes of
    the plane and the cells of plates (``mesh.plate``)."""
    mesh, homog = cfg.mesh, cfg.homogenization
    section = cfg.voxels is not None and cfg.voxels.section is not None
    plane = mesh is not None and (mesh.plate is not None or _meshes_of_the_plane(mesh, cfg.model))
    measured = section if cfg.voxels is not None else plane
    solved = homog is not None and {"fe": plane, "fft": section}.get(homog.method, False)
    return {p: 2 if (measured if p in MEASURES else solved) else 3 for p in cfg.rve.properties}


def _study_dimension(cfg: RunConfig) -> int:
    """The dimension of the samples of an ensemble RVE study, whose sizes are volumes (3) or areas
    (2): of those on which it solves its properties, or of its measures when it has no other."""
    dimensions = _sample_dimensions(cfg)
    solved = [d for p, d in dimensions.items() if p not in MEASURES]
    return next(iter(solved or dimensions.values()), 3)


def _check_dimensions(cfg: RunConfig) -> None:
    """A warning for the measures of a study that are taken on the volume while it solves its
    properties on planar samples, or on a section while it solves them on the volume; none for
    columnar grains, whose volume has the measures of its section."""
    size = _study_dimension(cfg)
    other = [p for p, d in _sample_dimensions(cfg).items() if d != size]
    if other and not _meshes_of_the_plane(None, cfg.model):
        samples = ("the volume", "planar samples") if size == 2 else ("a section", "the volume")
        log.warning("rve.properties: %s on the voxels of %s (voxels.section), the others on %s, "
                    "whose sizes are those of the report: one exponent rve.gamma holds for both "
                    "only if the structure does not vary across the plane",
                    ", ".join(other), *samples)  # fmt: skip
