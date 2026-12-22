"""The loading paths of the section ``homogenization`` and what goes with them: fatigue,
cleavage, microdamage, contact, interfaces, the reduced model."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from morphogen.config._checks import ConfigError, _check_keys, _integer, _positive_int
from morphogen.homogenization.apparent import (
    CONTACT_OPTIONS,
    INTERFACE_OPTIONS,
    PHYSICS,
)
from morphogen.homogenization.paths import LoadingPath


def _beremin(value, paths: dict) -> dict | None:
    """The criterion of cleavage of Beremin along a loading path (``homogenization.
    beremin``): its ``modulus``, ``scale`` and reference ``volume``, the cleavage
    ``planes`` of the crystals and the ``plastic`` strain of the plastic zone; the
    ``path`` (the only one, when left out)."""
    from morphogen.homogenization.beremin import Beremin

    if value is None:
        return None
    name = "homogenization.beremin"
    if not isinstance(value, dict):
        raise ConfigError(f"{name}: a mapping (modulus, scale, volume, planes, plastic, path)")
    if not paths:
        raise ConfigError(f"{name}: the fields of a loading path (homogenization.paths)")
    value = dict(value)
    path = value.pop("path", None)
    distance = value.pop("distance", None)
    if distance is not None:
        from morphogen.homogenization.critical_distance import distance_from_config

        try:
            distance = distance_from_config(distance)
        except ValueError as exc:
            raise ConfigError(f"{name}.distance: {exc}") from None
        if distance.method != "volume":
            raise ConfigError(
                f"{name}.distance: the fields of a cell are read by the volume method, got "
                f"{distance.method!r}"
            )
    if path is None and len(paths) != 1:
        raise ConfigError(f"{name}.path: one of the loading paths {list(paths)}")
    path = next(iter(paths)) if path is None else str(path)
    if path not in paths:
        raise ConfigError(f"{name}.path: one of the loading paths {list(paths)}, got {path!r}")
    try:
        Beremin.from_config(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name}: {str(exc).removeprefix('beremin: ')}") from None
    return {"path": path, "criterion": value}


def _fatigue(value, paths: dict, materials: dict) -> dict | None:
    """The fatigue of the points along a cycle of a loading path (``homogenization.
    fatigue``): one criterion and its limits for the solid phases (or those of
    ``phases``), or the ``criteria`` of the phases; the ``path`` (the only one, when
    left out), the times of its ``cycle`` (the whole path) and a critical ``distance``
    (its ``length``, or a mapping of it and of its ``method``, the volume method) over which
    the stresses are averaged before they are judged."""
    from morphogen.homogenization.fatigue import FiniteLife, criterion_from_config

    if value is None:
        return None
    name = "homogenization.fatigue"
    if not isinstance(value, dict):
        raise ConfigError(f"{name}: a mapping (criterion, bending, torsion, path, cycle...)")
    if not paths:
        raise ConfigError(f"{name}: the cycle of a loading path (homogenization.paths)")
    value = dict(value)
    path = value.pop("path", None)
    distance = value.pop("distance", None)
    if distance is not None:
        from morphogen.homogenization.critical_distance import distance_from_config

        try:
            distance = distance_from_config(distance)
        except ValueError as exc:
            raise ConfigError(f"{name}.distance: {exc}") from None
        if distance.method != "volume":
            raise ConfigError(
                f"{name}.distance: the fields of a cell are read by the volume method, got "
                f"{distance.method!r}"
            )
    if path is None and len(paths) != 1:
        raise ConfigError(f"{name}.path: one of the loading paths {list(paths)}")
    path = next(iter(paths)) if path is None else str(path)
    if path not in paths:
        raise ConfigError(f"{name}.path: one of the loading paths {list(paths)}, got {path!r}")
    cycle = value.pop("cycle", None)
    steps = np.concatenate([[paths[path].times[0]], paths[path].schedule()])
    if cycle is not None:
        try:
            start, end = (float(v) for v in cycle)
        except (TypeError, ValueError):
            raise ConfigError(f"{name}.cycle: the times of its start and of its end") from None
        if not steps[0] <= start < end <= steps[-1]:
            raise ConfigError(
                f"{name}.cycle: two times of the path {path!r}, from {steps[0]:g} to "
                f"{steps[-1]:g}, the first before the second"
            )
        cycle = (start, end)
        steps = steps[(steps >= start - 1e-9) & (steps <= end + 1e-9)]
    if steps.size < 3:
        raise ConfigError(
            f"{name}: a cycle of two steps of the path {path!r} at least (its fields are "
            "kept at the ends of its steps)"
        )
    solid = sorted(p for p, m in materials.items() if not m.void)
    criteria = value.pop("criteria", None)
    phases = value.pop("phases", None)
    try:
        if criteria is not None:
            if value or phases is not None or not isinstance(criteria, dict) or not criteria:
                raise ValueError
            specs = {int(p): dict(c) for p, c in criteria.items()}
        else:
            chosen = solid if phases is None else np.atleast_1d(phases).tolist()
            specs = {int(p): dict(value) for p in chosen}
    except (TypeError, ValueError):
        raise ConfigError(
            f"{name}: one criterion and its limits (for the solid phases, or 'phases'), or "
            "'criteria', a mapping of the phases to theirs"
        ) from None
    absent = sorted(set(specs) - set(solid))
    if absent:
        raise ConfigError(f"{name}: {absent} are not solid phases of the materials {solid}")
    life = False
    for phase, spec in specs.items():
        try:
            law = criterion_from_config(spec)
            life |= isinstance(law, FiniteLife) or getattr(law, "needs_strain", False)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{name} (phase {phase}): {exc}") from None
    return {"path": path, "cycle": cycle, "criteria": specs, "life": life, "distance": distance}


def _ntfa(raw, paths, base: Path | None) -> dict:
    """Options of the reduced model (NTFA) that follows the loading paths."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError("homogenization.ntfa: a mapping (training, modes, save, full_field)")
    _check_keys(
        "homogenization.ntfa", raw, {"training", "modes", "save", "full_field"}, {"training"}
    )
    if not paths:
        raise ConfigError("homogenization.ntfa: give the paths to follow (homogenization.paths)")
    try:
        training = _paths(raw["training"])
    except ConfigError as exc:
        raise ConfigError(
            str(exc).replace("homogenization.paths", "homogenization.ntfa.training")
        ) from None
    if not training:
        raise ConfigError("homogenization.ntfa.training: at least one path")
    modes = raw.get("modes", 6)
    if isinstance(modes, dict):
        modes = {
            _integer("homogenization.ntfa.modes", k): _positive_int(
                f"homogenization.ntfa.modes.{k}", v)
            for k, v in modes.items()
        }  # fmt: skip
    else:
        modes = _positive_int("homogenization.ntfa.modes", modes)
    out = {"training": training, "modes": modes, "full_field": bool(raw.get("full_field", False))}
    if raw.get("save"):
        save = Path(str(raw["save"]))
        out["save"] = str(save if base is None or save.is_absolute() else base / save)
    return out


def _paths(raw) -> dict[str, LoadingPath]:
    """Loading paths of a configuration (name -> path)."""
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ConfigError("homogenization.paths: a mapping name -> path")
    out = {}
    for name, spec in raw.items():
        name = str(name)
        if name in PHYSICS or "." in name:
            raise ConfigError(f"homogenization.paths: {name!r} is not a valid name")
        try:
            out[name] = LoadingPath.from_spec(spec)
        except ValueError as exc:
            raise ConfigError(f"homogenization.paths.{name}: {exc}") from None
    return out


def _microdamage(name: str, value) -> dict:
    """The options of the alternate scheme of the microdamage of regularized cleavage
    planes (``homogenization.nonlinear.microdamage``): its ``tolerance``, the most
    ``passes`` of a step, its ``acceleration``."""
    if not isinstance(value, dict):
        raise ConfigError(f"{name}: a mapping (tolerance, passes, acceleration)")
    _check_keys(name, value, {"tolerance", "passes", "acceleration"}, set())
    out = {}
    if "tolerance" in value:
        tolerance = value["tolerance"]
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
            raise ConfigError(f"{name}.tolerance: a number in (0, 1)")
        if not 0.0 < tolerance < 1.0:
            raise ConfigError(f"{name}.tolerance: a number in (0, 1)")
        out["tolerance"] = float(tolerance)
    if "passes" in value:
        out["passes"] = _positive_int(f"{name}.passes", value["passes"])
    if "acceleration" in value:
        if not isinstance(value["acceleration"], bool):
            raise ConfigError(f"{name}.acceleration: true or false")
        out["acceleration"] = value["acceleration"]
    return out


def _contact(name: str, value) -> dict:
    """The options of the contact of the walls of the pores along the loading paths
    (``true``, or a mapping of them): those of morphogen.contact.periodic.ContactCell."""
    if value is True:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"{name}: true, or a mapping of its options {list(CONTACT_OPTIONS)}")
    _check_keys(name, value, set(CONTACT_OPTIONS), set())
    out = {}
    for key in ("friction", "stiffness", "tangential", "depth", "tolerance"):
        if key not in value:
            continue
        number = value[key]
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            raise ConfigError(f"{name}.{key}: a number, got {number!r}")
        out[key] = float(number)
        if key == "friction" and not (np.isfinite(out[key]) and out[key] >= 0):
            raise ConfigError(f"{name}.friction: Coulomb's coefficient, 0 or more")
        if key != "friction" and not (np.isfinite(out[key]) and out[key] > 0):
            raise ConfigError(f"{name}.{key}: a positive number")
    if "augmentations" in value:
        count = value["augmentations"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ConfigError(f"{name}.augmentations: a number of updates of the multipliers")
        out["augmentations"] = count
    if "points" in value:
        if value["points"] not in ("gauss", "nodes"):
            raise ConfigError(
                f"{name}.points: 'gauss' (inside the faces) or 'nodes' (their nodes: corners "
                f"and edges that touch), got {value['points']!r}"
            )
        out["points"] = value["points"]
    return out


#: The options of the cell of the interfaces, beside their law
_CELL_OPTIONS = ("faces", "viscosity", "slip")


def _interface_numbers(name: str, value: dict, keys) -> dict:
    """The numbers ``keys`` of the options of the interfaces: positive, or of 0 or more
    for the friction and the viscosity."""
    out = {}
    for key in keys:
        if key not in value or value[key] is None:
            continue
        number = value[key]
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            raise ConfigError(f"{name}.{key}: a number, got {number!r}")
        out[key] = float(number)
        if key in ("friction", "viscosity", "r"):
            if not (np.isfinite(out[key]) and out[key] >= 0):
                raise ConfigError(f"{name}.{key}: a number of 0 or more")
        elif not (np.isfinite(out[key]) and out[key] > 0):
            raise ConfigError(f"{name}.{key}: a positive number")
    return out


def _interface_law(name: str, value, extra=()) -> dict:
    """A law of interfaces: its kind and its parameters (morphogen.fracture.periodic.
    interface_law); ``extra``: the other keys allowed beside them."""
    from morphogen.fracture.periodic import LAW_OPTIONS

    if not isinstance(value, dict):
        raise ConfigError(f"{name}: a mapping of the law of the interfaces and its parameters")
    law = str(value.get("law", "bilinear"))
    if law not in LAW_OPTIONS:
        raise ConfigError(f"{name}.law: one of {list(LAW_OPTIONS)}, got {law!r}")
    allowed = set(LAW_OPTIONS[law]) | {"law", *extra}
    foreign = sorted(set(value) - allowed)
    if foreign:
        raise ConfigError(
            f"{name}: {foreign} are not parameters of the law {law!r}; use {sorted(allowed)}"
        )
    pair = ("strength", "energy")
    required = {"bilinear": ("normal_strength", "mode_I"), "exponential": pair,
                "xu_needleman": pair, "trapezoidal": pair, "yang_thouless": pair,
                "camacho_ortiz": pair}  # fmt: skip
    missing = [key for key in required.get(law, ()) if key not in value]
    if missing:
        raise ConfigError(f"{name}: the law {law!r} needs {missing}")
    out = {"law": law}
    if "variant" in LAW_OPTIONS[law] and "variant" in value:
        if value["variant"] not in ("original", "modified"):
            raise ConfigError(f"{name}.variant: 'original' or 'modified'")
        out["variant"] = value["variant"]
    numbers = [key for key in LAW_OPTIONS[law] if key != "variant"]
    return {**out, **_interface_numbers(name, value, numbers)}


def _interfaces(name: str, value) -> dict:
    """The law of the interfaces of the phases along the loading paths — or their
    ``laws``, by pair of phases (``"0-1"``) — and the options of their cell (a mapping):
    those of morphogen.fracture.periodic (interface_law and CohesiveCell)."""
    if not isinstance(value, dict):
        raise ConfigError(f"{name}: a mapping of the law of the interfaces and its options")
    _check_keys(name, value, set(INTERFACE_OPTIONS), set())
    if "laws" in value:
        foreign = sorted(set(value) - {"laws", *_CELL_OPTIONS})
        laws = value["laws"]
        if foreign or not isinstance(laws, dict) or not laws:
            raise ConfigError(
                f"{name}: 'laws', a mapping of pairs of phases (0-1) to their laws, beside "
                f"{list(_CELL_OPTIONS)} only"
            )
        out: dict = {"laws": {}}
        for key, law in laws.items():
            try:
                p, q = sorted(int(part) for part in str(key).split("-"))
            except ValueError:
                raise ConfigError(f"{name}.laws: pairs of two phases (0-1), got {key!r}") from None
            out["laws"][f"{p}-{q}"] = _interface_law(f"{name}.laws.{key}", law)
    else:
        out = _interface_law(name, value, _CELL_OPTIONS)
    out.update(_interface_numbers(name, value, ("viscosity", "slip")))
    faces = value.get("faces", "phases")
    if isinstance(faces, str):
        if faces not in ("phases", "grains"):
            raise ConfigError(f"{name}.faces: 'phases', 'grains' or pairs of phases")
    else:
        try:
            faces = [[int(p) for p in pair] for pair in faces]
        except (TypeError, ValueError):
            faces = []
        if not faces or any(len(pair) != 2 or pair[0] == pair[1] for pair in faces):
            raise ConfigError(
                f"{name}.faces: 'phases', 'grains' or pairs of two different phases ([[0, 1]])"
            )
    out["faces"] = faces
    return out
