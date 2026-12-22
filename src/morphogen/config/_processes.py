"""The sections of processes: diffusion, printability, the mechanics of a strand,
coextrusion."""

from __future__ import annotations

import itertools
import math

import numpy as np

from morphogen.config._checks import (
    LENGTH_UNITS,
    ConfigError,
    _array,
    _check_keys,
    _float,
    _floats,
    _integer,
    _items,
    _limit,
    _list_of,
    _positive_float,
    _positive_int,
    _solid,
    _unit,
    _unit_given,
)
from morphogen.config._specs import COEXTRUSION_KEYS, PRINTABILITY_OPTIONS, DiffusionSpec
from morphogen.domain import Domain
from morphogen.homogenization.materials import materials_from_config


def _diffusion(data) -> DiffusionSpec:
    """The ``diffusion`` section of a configuration."""
    from morphogen.coupling.diffusion import FACES

    if not isinstance(data, dict):
        raise ConfigError("diffusion: a mapping (phases, exposed, activity, times...)")
    _check_keys(
        "diffusion",
        data,
        {"phases", "exposed", "activity", "initial", "times", "steps", "fields"},
        {"phases", "times"},
    )
    phases = data["phases"]
    if not isinstance(phases, dict) or not phases:
        raise ConfigError(
            "diffusion.phases: a mapping phase -> {diffusivity, solubility, consumption}"
        )
    diff, sol, cons = {}, {}, {}
    for key, props in phases.items():
        name = f"diffusion.phases.{key}"
        if not isinstance(props, dict):
            raise ConfigError(f"{name}: a mapping (diffusivity, solubility, consumption)")
        _check_keys(name, props, {"diffusivity", "solubility", "consumption"}, {"diffusivity"})
        p = _integer("diffusion.phases", key)
        diff[p] = _float(f"{name}.diffusivity", props["diffusivity"])
        sol[p] = _float(f"{name}.solubility", props.get("solubility", 1.0))
        cons[p] = _float(f"{name}.consumption", props.get("consumption", 0.0))
        if diff[p] < 0 or cons[p] < 0:
            raise ConfigError(f"{name}: non-negative diffusivity and consumption")
        if sol[p] <= 0:
            raise ConfigError(f"{name}.solubility: positive (an impermeable phase: diffusivity 0)")
    exposed = tuple(str(f) for f in _items("diffusion.exposed", data.get("exposed") or FACES[:2]))
    wrong = [f for f in exposed if f not in FACES]
    if wrong:
        raise ConfigError(f"diffusion.exposed: faces among {', '.join(FACES)}, got {wrong}")
    activity = data.get("activity", 1.0)
    if isinstance(activity, dict):
        _check_keys("diffusion.activity", activity, {"times", "values"}, {"times", "values"})
        t = tuple(_floats("diffusion.activity.times", activity["times"]))
        v = tuple(_floats("diffusion.activity.values", activity["values"]))
        if len(t) != len(v) or len(t) < 2 or any(b <= a for a, b in itertools.pairwise(t)):
            raise ConfigError("diffusion.activity: increasing times and one value per time")
        activity = (t, v)
    else:
        activity = _float("diffusion.activity", activity)
    times = data["times"] if isinstance(data["times"], list) else [data["times"]]
    times = tuple(_floats("diffusion.times", times))
    if not times or times[0] <= 0 or any(b <= a for a, b in itertools.pairwise(times)):
        raise ConfigError("diffusion.times: positive, increasing output times")
    steps = _positive_int("diffusion.steps", data.get("steps", 40))
    return DiffusionSpec(
        diff,
        sol,
        cons,
        exposed,
        activity,
        _float("diffusion.initial", data.get("initial", 0.0)),
        times,
        steps,
        bool(data.get("fields", False)),
    )


def _printability(data) -> dict | None:
    """The options of the checks of printability: ``true`` (the measures, their defaults),
    the name of a process, or a mapping of their options; with ``process``, the limits of
    the process replaced (``min_strut: 0.3 mm``...) gathered under ``limits``."""
    if data is None or data is False:
        return None
    if data is True:
        return {}
    if isinstance(data, str):
        data = {"process": data}
    if not isinstance(data, dict):
        raise ConfigError("printability: true, the name of a process, or a mapping of its options")
    from morphogen.analysis.printability import CHECKS, FIXES, build_direction

    out = {k: v for k, v in data.items() if k in PRINTABILITY_OPTIONS}
    limits = {k: v for k, v in data.items() if k not in PRINTABILITY_OPTIONS}
    if out.get("process") is None:
        measures_only = set(PRINTABILITY_OPTIONS) - {"process", "fixes", "strict", "checks"}
        _check_keys("printability", data, measures_only)
    else:
        from morphogen.printing.processes import get_process

        for key, name in (("min_wall", "min_wall"), ("min_hole", "min_hole"),
                          ("overhang_angle", "overhang")):  # fmt: skip
            if key in out:  # thresholds of the measures: limits of the process
                limits[name] = out.pop(key)
        try:
            get_process(str(out["process"]), "mm", **limits)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"printability: {exc}") from None
        out["process"] = str(out["process"])
        out["limits"] = limits
        for key, known in (("fixes", FIXES), ("checks", CHECKS)):
            if out.get(key) is not None:
                out[key] = _list_of(f"printability.{key}", out[key], known)
    try:
        out["build"] = build_direction(out.get("build", "+z"))
    except ValueError as exc:
        raise ConfigError(f"printability.{exc}") from None
    for key in ("min_wall", "min_hole"):
        if out.get(key) is not None:
            out[key] = _positive_float(f"printability.{key}", out[key])
    if out.get("voxel_size") is not None:  # (one, or that of each axis)
        out["voxel_size"] = _array("printability.voxel_size", out["voxel_size"])
    if out.get("max_voxels") is not None:
        out["max_voxels"] = _limit("printability.max_voxels", out["max_voxels"])
    if "solid" in out:
        out["solid"] = _solid("printability.solid", out["solid"])
    angle = _float("printability.overhang_angle", out.get("overhang_angle", 45.0))
    if not 0.0 < angle < 90.0:
        raise ConfigError("printability.overhang_angle: between 0 and 90 degrees")
    tolerance = _float("printability.tolerance", out.get("tolerance", 0.01))
    if not 0.0 <= tolerance < 1.0:
        raise ConfigError("printability.tolerance: between 0 and 1")
    return out


def _strand_mechanics(data, model) -> dict | None:
    """The options of the mechanics of the cell of a strand (``strand_mechanics``): the
    ``materials`` of its wires (``young`` and ``poisson``, one for all, or by phase), the
    ``friction`` between them, the axial strain ``tension`` that presses them before the
    tangent, the ``elements_per_lay`` of each wire, the ``contact_stiffness`` (relative to
    that of a line contact) and, optionally, a ``bending`` (``curvature``, ``steps``,
    ``cycle``)."""
    if data is None or data is False:
        return None
    if not isinstance(data, dict):
        raise ConfigError("strand_mechanics: a mapping of its options (materials, friction, "
                          "tension, elements_per_lay, contact_stiffness, bending)")  # fmt: skip
    if getattr(model, "name", None) != "strand":
        raise ConfigError("strand_mechanics: the cell of a model 'strand' (the strands of a "
                          "rope one by one)")  # fmt: skip
    _check_keys("strand_mechanics", data, {"materials", "friction", "tension",
                                           "elements_per_lay", "contact_stiffness",
                                           "bending"}, {"materials"})  # fmt: skip
    raw = data["materials"]
    if not isinstance(raw, dict) or not raw:
        raise ConfigError("strand_mechanics.materials: young and poisson, or a mapping phase "
                          "-> young and poisson")  # fmt: skip
    single = "young" in raw
    by_phase = {"all": raw} if single else raw
    materials = {}
    for phase, spec in by_phase.items():
        where = "strand_mechanics.materials" + ("" if single else f".{phase}")
        if not isinstance(spec, dict):
            raise ConfigError(f"{where}: young and poisson")
        _check_keys(where, spec, {"young", "poisson"}, {"young"})
        young = _positive_float(f"{where}.young", spec["young"])
        poisson = _float(f"{where}.poisson", spec.get("poisson", 0.3))
        if not -1.0 < poisson < 0.5:
            raise ConfigError(f"{where}.poisson: between -1 and 0.5")
        try:
            key = "all" if single else int(phase)
        except (TypeError, ValueError):
            raise ConfigError(
                f"strand_mechanics.materials: phases are integers, not {phase!r}"
            ) from None
        materials[key] = {"young": young, "poisson": poisson}
    if not single:
        wanted = sorted(p for p in model.active_phases() if p != 0)
        missing = [p for p in wanted if p not in materials]
        if missing:
            raise ConfigError(f"strand_mechanics.materials: none for the wires of phase(s) "
                              f"{missing}")  # fmt: skip
    out: dict = {"materials": materials}
    friction = _float("strand_mechanics.friction", data.get("friction", 0.0))
    if not 0.0 <= friction <= 2.0:
        raise ConfigError("strand_mechanics.friction: a coefficient from 0 to 2")
    out["friction"] = friction
    tension = _float("strand_mechanics.tension", data.get("tension", 1e-4))
    if not 0.0 < tension < 0.1:
        raise ConfigError("strand_mechanics.tension: an axial strain between 0 and 0.1")
    out["tension"] = tension
    out["elements_per_lay"] = _positive_int("strand_mechanics.elements_per_lay",
                                            data.get("elements_per_lay", 24))  # fmt: skip
    if out["elements_per_lay"] < 6:
        raise ConfigError("strand_mechanics.elements_per_lay: 6 or more")
    out["contact_stiffness"] = _positive_float("strand_mechanics.contact_stiffness",
                                               data.get("contact_stiffness", 1.0))  # fmt: skip
    bending = data.get("bending")
    if bending is not None:
        if not isinstance(bending, dict):
            raise ConfigError("strand_mechanics.bending: a mapping of curvature, steps, cycle")
        _check_keys("strand_mechanics.bending", bending, {"curvature", "steps", "cycle"},
                    {"curvature"})  # fmt: skip
        out["curvature"] = _positive_float("strand_mechanics.bending.curvature",
                                           bending["curvature"])  # fmt: skip
        out["steps"] = _positive_int("strand_mechanics.bending.steps", bending.get("steps", 10))
        if out["steps"] > 200:
            raise ConfigError("strand_mechanics.bending.steps: at most 200")
        if not isinstance(bending.get("cycle", False), bool):
            raise ConfigError("strand_mechanics.bending.cycle: true or false")
        out["cycle"] = bool(bending.get("cycle", False))
    return out


def _coextrusion_phase(where: str, key, phases) -> int:
    """A phase of the wire of a model 'coextrusion', from a key of a mapping by phase."""
    try:
        phase = int(key)
    except (TypeError, ValueError):
        raise ConfigError(f"{where}: phases are integers, not {key!r}") from None
    if phase not in phases:
        raise ConfigError(f"{where}: phase {phase} is not one of the wire ({phases}; 0 is "
                          "outside it)")  # fmt: skip
    return phase


def _coextrusion_value(where: str, value, kind: str, factor: float, *, infinite=False) -> float:
    """A positive value of the section ``coextrusion``: a number in the unit of SI value
    ``factor`` (that of the materials, or the unit of length), or a string of a number and
    its unit (``"350 MPa"``, ``"0.256 nm"``); with ``infinite``, ``inf`` or ``elastic``."""
    from morphogen.library.units import quantity

    if infinite and (value in ("elastic", "inf") or (isinstance(value, float)
                                                       and value == math.inf)):  # fmt: skip
        return math.inf
    try:
        out = quantity(value, kind) / factor if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        out = -1.0
    if isinstance(value, bool) or not (math.isfinite(out) and out > 0.0):
        hint = ", inf or elastic" if infinite else ""
        raise ConfigError(f"{where}: a positive number, or a number and its unit{hint}; got "
                          f"{value!r}")  # fmt: skip
    return out


def _coextrusion(data, model, domain: Domain) -> dict | None:
    """The options of the multiscale homogenization of a wire of accumulative drawing and
    bundling (``coextrusion``, :mod:`morphogen.homogenization.coextrusion`): the
    ``materials`` of its phases (as ``homogenization.materials`` reads them; the channels
    Cu-1 ... Cu-n and the cores take the material of the channels Cu-0, phase 2, and its
    options, unless given), the fibre ``textures`` of those given as crystals (by phase, a
    list of components: ``direction`` along the wire, ``share``, ``spread`` in degrees;
    a direction ``null``: random), the ``grain_aspect`` of their grains along the wire, the
    size effects on the ``conduction`` (by phase: the ``bulk`` conductivity, by default the
    electrical conductivity of the material, and ``free_path`` or ``free_path_product``,
    ``rho l`` in Ohm m^2 or the name of a metal of
    :data:`~morphogen.homogenization.coextrusion.FREE_PATH_PRODUCTS`) and on the
    ``strength`` (by phase: a yield stress, ``elastic``, or Orowan's law: ``bulk``,
    ``shear_modulus``, ``burgers``, ``alpha``), the ``widths`` of the phases instead of
    those of the stacking, the ``length_unit`` of the domain (default: ``domain.unit``) and
    the ``transverse_shear`` of the assemblages (``gscs``, ``lower``, ``upper``). Numbers are
    in the units of the materials (``materials.units``: the stresses, the conductivities)
    and the lengths in ``length_unit``; a string gives a value with its unit."""
    if data is None or data is False:
        return None
    if not isinstance(data, dict):
        raise ConfigError(f"coextrusion: a mapping of its options ({', '.join(COEXTRUSION_KEYS)})")
    if getattr(model, "name", None) != "coextrusion":
        raise ConfigError("coextrusion: the wire of a model 'coextrusion' (accumulative "
                          "drawing and bundling)")  # fmt: skip
    _check_keys("coextrusion", data, set(COEXTRUSION_KEYS), {"materials"})
    from morphogen.homogenization.coextrusion import FREE_PATH_PRODUCTS
    from morphogen.homogenization.unidirectional import TRANSVERSE_SHEAR
    from morphogen.library import Units, split_options

    raw = data["materials"]
    try:
        given = materials_from_config(raw)
        units = Units.parse(split_options(raw)[1].get("units"))
    except ValueError as exc:
        raise ConfigError(f"coextrusion.{exc}") from None
    phases = [p for p in model.active_phases() if p != 0]
    for p in given:
        _coextrusion_phase("coextrusion.materials", p, phases)
    missing = [p for p in (1, 2) if p not in given]
    if missing:
        raise ConfigError(f"coextrusion.materials: none for phase(s) {missing} (1 the "
                          "filaments, 2 the channels Cu-0)")  # fmt: skip
    #: the phases that take the material of the channels Cu-0 (and its options)
    inherit = [p for p in phases if p not in given]
    materials = {p: given.get(p, given[2]) for p in phases}
    for p, m in materials.items():
        if m.void or not m.elastic:
            raise ConfigError(f"coextrusion.materials.{p}: an elastic solid")

    def by_phase(name: str) -> dict:
        value = data.get(name) or {}
        if not isinstance(value, dict):
            raise ConfigError(f"coextrusion.{name}: a mapping by phase")
        out = {_coextrusion_phase(f"coextrusion.{name}", k, phases): v for k, v in value.items()}
        if 2 in out:
            out.update({p: out[2] for p in inherit if p not in out})
        return out

    textures = {}
    for p, comps in by_phase("textures").items():
        where = f"coextrusion.textures.{p}"
        if materials[p].stiffness is None:
            raise ConfigError(f"{where}: the texture of a crystal (a material of stiffness)")
        comps = [comps] if isinstance(comps, dict) else comps
        if not isinstance(comps, list) or not comps:
            raise ConfigError(f"{where}: a list of components (direction, share, spread)")
        out = []
        for i, comp in enumerate(comps):
            at = f"{where}[{i}]"
            if not isinstance(comp, dict):
                raise ConfigError(f"{at}: a mapping of direction, share, spread")
            _check_keys(at, comp, {"direction", "share", "spread"})
            direction = comp.get("direction")
            if direction is not None:
                try:
                    d = np.asarray(direction, dtype=float)
                except (TypeError, ValueError):
                    d = np.zeros(0)
                if d.shape != (3,) or not np.all(np.isfinite(d)) or not np.linalg.norm(d) > 0:
                    raise ConfigError(
                        f"{at}.direction: the indices of the direction of the crystal along "
                        "the wire ([1, 1, 1]), or null (random)"
                    )
                direction = tuple(float(x) for x in d)
            share = _positive_float(f"{at}.share", comp.get("share", 1.0))
            spread = comp.get("spread", 0.0)
            if isinstance(spread, bool) or not isinstance(spread, (int, float)) or not (
                    0.0 <= spread <= 180.0):  # fmt: skip
                raise ConfigError(f"{at}.spread: the full width at half maximum, in degrees")
            out.append((share, direction, float(spread)))
        textures[p] = out
    aspect = data.get("grain_aspect", 1.0)
    try:
        aspect = float(aspect) if not isinstance(aspect, bool) else -1.0
    except (TypeError, ValueError):
        aspect = -1.0
    if not aspect > 0.0:
        raise ConfigError("coextrusion.grain_aspect: the length of the grains along the wire "
                          "over their width, a positive number (inf: columns)")  # fmt: skip
    metres = _unit_given(data, "coextrusion.length_unit", domain.unit, None)
    if metres is not None:
        metres = _unit("coextrusion.length_unit", metres, LENGTH_UNITS)
    stress = units.factor("stress")
    sigma = units.factor("electrical_conductivity")

    def unit_of_lengths(where: str) -> float:
        if metres is None:
            raise ConfigError(
                f"{where}: the unit of the lengths of the domain (coextrusion.length_unit, "
                "or domain.unit: m, mm, um...)"
            )
        return metres

    def length(where: str, value) -> float:
        return _coextrusion_value(where, value, "length", unit_of_lengths(where))

    widths = {p: length(f"coextrusion.widths.{p}", v) for p, v in by_phase("widths").items()}
    conduction = {}
    for p, spec in by_phase("conduction").items():
        where = f"coextrusion.conduction.{p}"
        if not isinstance(spec, dict):
            raise ConfigError(f"{where}: a mapping of bulk and free_path or free_path_product")
        _check_keys(where, spec, {"bulk", "free_path", "free_path_product"})
        own = materials[p].electrical_conductivity
        if "bulk" in spec:
            bulk = _coextrusion_value(f"{where}.bulk", spec["bulk"], "electrical_conductivity",
                                      sigma)  # fmt: skip
        elif own is not None and np.allclose(own, np.ravel(own)[0]):
            bulk = float(np.ravel(own)[0])
        else:
            raise ConfigError(f"{where}.bulk: the conductivity of the bulk metal (none, or "
                              "not isotropic, in its material)")  # fmt: skip
        if ("free_path" in spec) == ("free_path_product" in spec):
            raise ConfigError(f"{where}: free_path or free_path_product (one of them)")
        if "free_path" in spec:
            path = length(f"{where}.free_path", spec["free_path"])
        else:
            product = spec["free_path_product"]
            if isinstance(product, str):
                if product not in FREE_PATH_PRODUCTS:
                    raise ConfigError(f"{where}.free_path_product: rho l in Ohm m^2, or one "
                                      f"of {sorted(FREE_PATH_PRODUCTS)}")  # fmt: skip
                product = FREE_PATH_PRODUCTS[product]
            product = _positive_float(f"{where}.free_path_product", product)
            # l = (rho l) sigma_bulk in metres, then in the unit of the lengths
            path = product * bulk * sigma / unit_of_lengths(where)
        conduction[p] = {"bulk": bulk, "free_path": path}
    strength = None
    if data.get("strength") is not None:
        strength = {}
        rules = by_phase("strength")
        missing = [p for p in phases if p not in rules]
        if missing:
            raise ConfigError(f"coextrusion.strength: none for phase(s) {missing}")
        for p, spec in rules.items():
            where = f"coextrusion.strength.{p}"
            if not isinstance(spec, dict):
                strength[p] = _coextrusion_value(where, spec, "stress", stress, infinite=True)
                continue
            _check_keys(where, spec, {"bulk", "shear_modulus", "burgers", "alpha"},
                        {"bulk", "shear_modulus", "burgers"})  # fmt: skip
            strength[p] = {
                "bulk": _coextrusion_value(f"{where}.bulk", spec["bulk"], "stress", stress),
                "shear_modulus": _coextrusion_value(f"{where}.shear_modulus",
                                                    spec["shear_modulus"], "stress", stress),
                "burgers": length(f"{where}.burgers", spec["burgers"]),
                "alpha": _positive_float(f"{where}.alpha", spec.get("alpha", 0.6)),
            }  # fmt: skip
    shear = data.get("transverse_shear", "gscs")
    if shear not in TRANSVERSE_SHEAR:
        raise ConfigError(f"coextrusion.transverse_shear: one of {', '.join(TRANSVERSE_SHEAR)}")
    names = {"stress": units.name("stress"),
             "electrical_conductivity": units.name("electrical_conductivity")}  # fmt: skip
    return {"materials": materials, "textures": textures, "grain_aspect": aspect,
            "conduction": conduction, "strength": strength, "widths": widths,
            "length_unit": metres, "transverse_shear": shear, "units": names}  # fmt: skip
