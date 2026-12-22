"""The properties of plates, in the section ``homogenization``: strength, collapse,
buckling, sound."""

from __future__ import annotations

import numpy as np

from morphogen.config._checks import (
    LENGTH_UNITS,
    STRESS_UNITS,
    ConfigError,
    _check_keys,
    _float,
    _integer,
    _mapping,
    _unit,
    _unit_given,
)


def _buckling(value, properties, materials) -> dict | None:
    """``homogenization.buckling``: the membrane ``forces`` N11, N22, N12 of the property
    'plate_buckling' (default [-1, 0, 0], a compression among them; none under a change of
    temperature or of content), the changes of ``temperature`` and of ``content`` (the
    expansions and the swellings of the phases), the generalized strains ``held`` at zero
    (``plane``, ``flat`` or names of resultants, with a change), the ``path`` of the zone of
    the plane (corners among G, X, Y, M; default G X M G), its ``points`` per segment (1 to
    24, default 4) and the ``modes`` at each (1 to 12, default 2)."""
    from morphogen.homogenization.plate_buckling import HELD

    if "plate_buckling" not in properties:
        if value is not None:
            raise ConfigError("homogenization.buckling: that of the property 'plate_buckling'")
        return None
    data = _mapping("homogenization.buckling", value)
    _check_keys("homogenization.buckling", data, {"forces", "path", "points", "modes",
                                                  "temperature", "content", "held"})  # fmt: skip
    changes = {}
    for key, word, attribute in (("temperature", "expands", "expands"),
                                 ("content", "swells", "swelling")):  # fmt: skip
        if data.get(key) is None:
            continue
        try:
            change = float(data[key])
        except (TypeError, ValueError):
            change = float("nan")
        if not np.isfinite(change) or change == 0.0:
            raise ConfigError(f"homogenization.buckling.{key}: a change (a number, not zero)")
        solid = [m for m in materials.values() if not m.void]
        if not any(m.expands if key == "temperature" else m.swelling is not None for m in solid):
            raise ConfigError(f"homogenization.buckling.{key}: no phase {word} (its {attribute})")
        changes[key] = change
    held = data.get("held")
    names = HELD["flat"]
    if held is not None:
        listed = HELD.get(held, (held,)) if isinstance(held, str) else held
        if not isinstance(listed, (list, tuple)) or any(n not in names for n in listed):
            raise ConfigError(f"homogenization.buckling.held: plane, flat or resultants among "
                              f"{list(names)}")  # fmt: skip
        if not changes:
            raise ConfigError("homogenization.buckling.held: with a change of temperature or "
                              "of content")  # fmt: skip
        held = held if isinstance(held, str) else [str(n) for n in listed]
    try:
        given = [0.0, 0.0, 0.0] if changes else [-1.0, 0.0, 0.0]
        forces = np.asarray(data.get("forces", given), dtype=float).reshape(-1)
    except (TypeError, ValueError):
        forces = np.empty(0)
    if forces.size != 3 or not np.all(np.isfinite(forces)):
        raise ConfigError("homogenization.buckling.forces: N11, N22 and N12")
    holds = HELD.get(held, ()) if isinstance(held, str) else tuple(held or ())
    if any(forces[names.index(n)] for n in holds if names.index(n) < 3):
        raise ConfigError("homogenization.buckling.forces: zero along the held strains (their "
                          "reactions)")  # fmt: skip
    if not changes and np.linalg.eigvalsh([[forces[0], forces[2]],
                                           [forces[2], forces[1]]]).min() >= 0.0:  # fmt: skip
        raise ConfigError("homogenization.buckling.forces: a compression (a negative value)")
    given = data.get("path", ["G", "X", "M", "G"])
    path = [str(c) for c in (given if isinstance(given, (list, tuple, str)) else [given])]
    if len(path) < 2 or any(c not in ("G", "X", "Y", "M") for c in path):
        raise ConfigError("homogenization.buckling.path: two corners at least among G, X, Y, M")
    try:
        points, modes = int(data.get("points", 4)), int(data.get("modes", 2))
    except (TypeError, ValueError):
        points = modes = 0
    if not 1 <= points <= 24 or not 1 <= modes <= 12:
        raise ConfigError("homogenization.buckling: points from 1 to 24, modes from 1 to 12")
    return {"forces": forces.tolist(), "path": path, "points": points, "modes": modes,
            **changes, "held": held}  # fmt: skip


def _panel(value, properties, materials) -> dict | None:
    """``homogenization.panel``: the rectangular panel of the property 'plate_panel', its
    ``size`` (its edges a and b), its ``edges`` (four letters among S, C, F of the edges x =
    0, y = 0, x = a, y = b; default SSSS, held against its rigid motions), the loading of its
    buckling (``forces`` N11, N22, N12, by default a unit compression N11; or the changes of
    ``temperature`` and of ``content`` of the panel ``held: plane`` by its edges) and its
    ``modes`` (1 to 12, default 3)."""
    from morphogen.homogenization.panels import supports

    if "plate_panel" not in properties:
        if value is not None:
            raise ConfigError("homogenization.panel: that of the property 'plate_panel'")
        return None
    data = _mapping("homogenization.panel", value)
    _check_keys("homogenization.panel", data, {"size", "edges", "forces", "temperature",
                                               "content", "held", "modes"})  # fmt: skip
    try:
        size = np.asarray(data.get("size"), dtype=float).reshape(-1)
    except (TypeError, ValueError):
        size = np.empty(0)
    if size.size != 2 or not np.all(size > 0.0) or not np.all(np.isfinite(size)):
        raise ConfigError("homogenization.panel.size: the edges a and b of the panel, positive")
    edges = str(data.get("edges", "SSSS")).upper()
    if len(edges) != 4 or any(c not in "SCF" for c in edges):
        raise ConfigError("homogenization.panel.edges: four letters among S, C, F (the edges "
                          "x = 0, y = 0, x = a, y = b)")  # fmt: skip
    if not supports(edges):
        raise ConfigError("homogenization.panel.edges: supports that hold the panel (a clamped "
                          "edge, or two simply supported)")  # fmt: skip
    out = {"size": size.tolist(), "edges": edges}
    for key, attribute in (("temperature", "expands"), ("content", "swelling")):
        if data.get(key) is None:
            continue
        try:
            change = float(data[key])
        except (TypeError, ValueError):
            change = float("nan")
        if not np.isfinite(change) or change == 0.0:
            raise ConfigError(f"homogenization.panel.{key}: a change (a number, not zero)")
        solid = [m for m in materials.values() if not m.void]
        if not any(m.expands if key == "temperature" else m.swelling is not None for m in solid):
            raise ConfigError(f"homogenization.panel.{key}: no phase {attribute}")
        out[key] = change
    held = data.get("held")
    if held is not None:
        if held != "plane" or "F" in edges:
            raise ConfigError("homogenization.panel.held: plane, the panel held by all its edges "
                              "(S or C)")  # fmt: skip
        if "temperature" not in out and "content" not in out:
            raise ConfigError("homogenization.panel.held: with a change of temperature or of "
                              "content")  # fmt: skip
        out["held"] = held
    if data.get("forces") is not None:
        try:
            forces = np.asarray(data["forces"], dtype=float).reshape(-1)
        except (TypeError, ValueError):
            forces = np.empty(0)
        if forces.size != 3 or not np.all(np.isfinite(forces)):
            raise ConfigError("homogenization.panel.forces: N11, N22 and N12")
        if held is not None and np.any(forces):
            raise ConfigError("homogenization.panel.forces: zero for a panel held in its plane")
        out["forces"] = forces.tolist()
    try:
        modes = int(data.get("modes", 3))
    except (TypeError, ValueError):
        modes = 0
    if not 1 <= modes <= 12:
        raise ConfigError("homogenization.panel.modes: from 1 to 12")
    out["modes"] = modes
    return out


def _strength(value, properties, materials) -> dict | None:
    """``homogenization.strength``: the criterion (``von_mises``, the default, ``tresca`` or
    ``rankine``) and the ``strengths`` of the phases (``{phase: value}``, or ``[tension,
    compression]`` for Rankine's) of the property 'plate_strength'; a phase without one
    takes the yield stress of its ``plasticity`` (von Mises's and Tresca's criteria)."""
    from morphogen.homogenization.plate_strength import CRITERIA

    if "plate_strength" not in properties:
        if value is not None:
            raise ConfigError("homogenization.strength: that of the property 'plate_strength'")
        return None
    data = _mapping("homogenization.strength", value)
    _check_keys("homogenization.strength", data, {"criterion", "strengths"})
    criterion = data.get("criterion", "von_mises")
    if criterion not in CRITERIA:
        raise ConfigError(f"homogenization.strength.criterion: one of {list(CRITERIA)}")
    given = data.get("strengths") or {}
    if not isinstance(given, dict):
        raise ConfigError("homogenization.strength.strengths: a mapping {phase: value}")
    strengths = {}
    for key, entry in given.items():
        phase = _integer("homogenization.strength.strengths", key)
        try:
            values = np.atleast_1d(np.asarray(entry, dtype=float))
        except (TypeError, ValueError):
            values = np.empty(0)
        if values.size not in (1, 2) or not np.all(values > 0) or not np.all(np.isfinite(values)):
            raise ConfigError(f"homogenization.strength.strengths.{phase}: a positive value "
                              "(or a tension and a compression, Rankine's)")  # fmt: skip
        strengths[phase] = float(values[0]) if values.size == 1 else values.tolist()
    for phase, material in materials.items():
        if material.void or phase in strengths:
            continue
        if criterion == "rankine" or material.plasticity is None:
            raise ConfigError(
                f"homogenization.properties: 'plate_strength' needs the strength "
                f"of phase {phase} (homogenization.strength.strengths"
                + (")" if criterion == "rankine" else ", or its plasticity)")
            )
    return {"criterion": criterion, "strengths": strengths or None}


def _collapse(value, properties, materials) -> dict | None:
    """``homogenization.collapse``: the ``strengths`` of the phases (``{phase: value}``) of the
    property 'plate_collapse', perfectly plastic (von Mises; a phase without one takes the
    yield stress of its ``plasticity``), its ``resultants`` (by default the six membrane
    forces and moments: a loading path each), the number of the angles of its yield
    ``lines`` (2 or more: a path each; by default none, or 8 with a panel) and the ``panel``
    whose collapse by yield lines it gives (its ``size``, the edges a and b, and its
    ``edges``, four letters among S, C, F of the edges x = 0, y = 0, x = a, y = b, default
    SSSS)."""
    from morphogen.homogenization.panels import supports
    from morphogen.homogenization.plate_collapse import COLLAPSE_RESULTANTS

    if "plate_collapse" not in properties:
        if value is not None:
            raise ConfigError("homogenization.collapse: that of the property 'plate_collapse'")
        return None
    data = _mapping("homogenization.collapse", value)
    _check_keys("homogenization.collapse", data, {"strengths", "resultants", "lines", "panel"})
    panel = None
    if data.get("panel") is not None:
        given = data["panel"]
        if not isinstance(given, dict):
            raise ConfigError("homogenization.collapse.panel: a mapping {size, edges}")
        _check_keys("homogenization.collapse.panel", given, {"size", "edges"})
        try:
            size = np.asarray(given.get("size"), dtype=float).reshape(-1)
        except (TypeError, ValueError):
            size = np.empty(0)
        if size.size != 2 or not np.all(size > 0.0) or not np.all(np.isfinite(size)):
            raise ConfigError("homogenization.collapse.panel.size: the edges a and b of the "
                              "panel, positive")  # fmt: skip
        edges = str(given.get("edges", "SSSS")).upper()
        if len(edges) != 4 or any(c not in "SCF" for c in edges) or not supports(edges):
            raise ConfigError("homogenization.collapse.panel.edges: four letters among S, C, F "
                              "(the edges x = 0, y = 0, x = a, y = b) that hold the panel (a "
                              "clamped edge, or two simply supported)")  # fmt: skip
        panel = {"size": size.tolist(), "edges": edges}
    lines = data.get("lines", 8 if panel else None)
    if lines is not None and (isinstance(lines, bool) or not isinstance(lines, int | float)
                              or int(lines) != lines or lines < 2):  # fmt: skip
        raise ConfigError("homogenization.collapse.lines: the number of the angles of the yield "
                          "lines, an integer, 2 or more")  # fmt: skip
    if panel and lines is None:
        raise ConfigError("homogenization.collapse.panel: with the yield lines (lines)")
    resultants = data.get("resultants", list(COLLAPSE_RESULTANTS))
    if isinstance(resultants, str):
        resultants = [resultants]
    if (not isinstance(resultants, list | tuple) or not resultants
            or not set(resultants) <= set(COLLAPSE_RESULTANTS)
            or len(set(resultants)) != len(resultants)):  # fmt: skip
        raise ConfigError(
            f"homogenization.collapse.resultants: some of {list(COLLAPSE_RESULTANTS)}"
        )
    given = data.get("strengths") or {}
    if not isinstance(given, dict):
        raise ConfigError("homogenization.collapse.strengths: a mapping {phase: value}")
    strengths = {}
    for key, entry in given.items():
        phase = _integer("homogenization.collapse.strengths", key)
        try:
            value = float(entry)
        except (TypeError, ValueError):
            value = float("nan")
        if not (np.isfinite(value) and value > 0):
            raise ConfigError(f"homogenization.collapse.strengths.{phase}: a positive value")
        strengths[phase] = value
    for phase, material in materials.items():
        if material.void or phase in strengths or material.plasticity is not None:
            continue
        raise ConfigError(
            f"homogenization.properties: 'plate_collapse' needs the strength of phase {phase} "
            "(homogenization.collapse.strengths, or its plasticity)"
        )
    return {"strengths": strengths or None, "resultants": list(resultants),
            "lines": None if lines is None else int(lines), "panel": panel}  # fmt: skip


def _sound(value, properties, materials, units=None, domain_unit: str = "") -> dict | None:
    """``homogenization.sound``: the units and the options of the sound of the panel of the
    property 'plate_sound' (``length_unit``: m, mm, um... or the metres of the unit of the
    lengths, default that of the domain, else mm; ``modulus_unit``: Pa, kPa, MPa, GPa or the
    pascals of that of the moduli, default GPa, or the stresses of the ``units`` of the
    materials; ``density_unit``: the kg/m^3 of that of the densities, default 1, or that of
    the ``units`` of the materials; ``loss``: the loss factor or two, bending and shear,
    default 0.01; ``limit``: the largest angle of the diffuse field from the normal, in
    degrees, default 78)."""
    if "plate_sound" not in properties:
        if value is not None:
            raise ConfigError("homogenization.sound: that of the property 'plate_sound'")
        return None
    solid = [m for m in materials.values() if not m.void]
    if any(m.density is None for m in solid):
        raise ConfigError(
            "homogenization.properties: 'plate_sound' needs the mass of the plate (the "
            "density of each solid phase)"
        )
    data = _mapping("homogenization.sound", value)
    _check_keys("homogenization.sound", data,
                {"length_unit", "modulus_unit", "density_unit", "loss", "limit"})  # fmt: skip
    try:
        loss = np.atleast_1d(np.asarray(data.get("loss", 0.01), dtype=float))
    except (TypeError, ValueError):
        loss = np.empty(0)
    if loss.size not in (1, 2) or not np.all(loss >= 0.0):
        raise ConfigError("homogenization.sound.loss: a factor, or two (bending, shear)")
    limit = _float("homogenization.sound.limit", data.get("limit", 78.0))
    if not 0.0 < limit <= 90.0:
        raise ConfigError("homogenization.sound.limit: an angle in (0, 90] degrees")
    stress, density = "GPa", 1.0
    if units is not None:  # those of the values of the library of materials
        from morphogen.library import Units

        chosen = Units.parse(units)
        stress, density = chosen.factor("stress"), chosen.factor("density")
    where = "homogenization.sound"
    length = _unit_given(data, f"{where}.length_unit", domain_unit, "mm")
    return {"unit": _unit(f"{where}.length_unit", length, LENGTH_UNITS),
            "stress_unit": _unit(f"{where}.modulus_unit", data.get("modulus_unit", stress),
                                 STRESS_UNITS, "pascals"),
            "density_unit": _unit(f"{where}.density_unit", data.get("density_unit", density), {},
                                  "kg/m³"),
            "loss": float(loss[0]) if loss.size == 1 else (float(loss[0]), float(loss[1])),
            "limit": float(np.radians(limit))}  # fmt: skip
