"""The tool of the piezoelectric patches wired to circuits (menu Waves of the tab Stability;
:mod:`morphogen.homogenization.shunts`): a row of cells whose ceramics, on the faces of a beam or
in a morphology of the workspace, give a part of the power of a wave to a resistance."""

from __future__ import annotations

import dataclasses

import numpy as np

from morphogen.gui.tools import Field, tool
from morphogen.gui.tools.dynamics import LENGTH_UNITS, TO_MM
from morphogen.gui.tools.stability import (
    _WAVE_FIELDS,
    AXES,
    ROW_EXCITATIONS,
    ROW_WAVES,
    _Busy,
    _mesh_frames,
    _wave_cell,
)
from morphogen.homogenization.coupled import CERAMICS

BEAM, MORPHOLOGY = {"geometry": "beam"}, {"geometry": "morphology"}
GEOMETRIES = (
    ("beam", "a beam along x with patches in the middle of each cell"),
    ("morphology", "a morphology of the workspace, some phases of which are ceramics"),
)
FACES = (("both", "on both faces (wired together)"), ("upper", "on the upper face"))
CIRCUITS = (
    ("parallel", "a resistance and an inductance in parallel"),
    ("series", "a resistance and an inductance in series"),
    ("resistance", "a resistance"),
    ("open", "none (open)"),
    ("short", "a short circuit"),
)
RESONANT, LOADED = ["parallel", "series"], ["parallel", "series", "resistance"]
CHOICES = [(name, name) for name in CERAMICS] + [("custom", "its constants below")]
CUSTOM = {"ceramic": "custom"}
#: The load given when the field is blank, times the impedance 1 / (ω C) of the patches: a
#: resonance about three times as sharp as it is damped, in parallel or in series
BLANK_LOAD = {"parallel": 3.0, "series": 1.0 / 3.0, "resistance": 1.0}


def _of_morphology(field: Field) -> Field:
    changes: dict = {"when": {**MORPHOLOGY, **(field.when or {})}}
    if field.name == "densities":
        words = "of the phases 0, 1, ... (the ceramics keep their own)"
        changes |= {"unit": "kg/m³", "required": True, "doc": words}
    return dataclasses.replace(field, **changes)


def _ceramic(p: dict, axis: str):
    """The ceramic of the form poled along ``axis``, in SI units."""
    from morphogen.homogenization.coupled import Ceramic, piezoelectric_ceramic

    if p["ceramic"] != "custom":
        return piezoelectric_ceramic(p["ceramic"], axis)
    for name, count in (("stiffness", 5), ("coupling", 3), ("permittivities", 2)):
        if len(p[name] or ()) != count:
            raise ValueError(f"{name} of the ceramic: {count} values")
    vacuum = 8.8541878128e-12
    return piezoelectric_ceramic(
        Ceramic(tuple(1e9 * v for v in p["stiffness"]), tuple(p["coupling"]),
                tuple(vacuum * v for v in p["permittivities"]), float(p["ceramic_density"])),
        axis,
    )  # fmt: skip


def _beam(p: dict):
    """The cell of the beam in metres: its mesh, materials, electrodes and row."""
    from morphogen.homogenization import Material, patched_beam

    both = p["faces"] == "both"
    sizes = [1e-3 * float(p[k]) for k in ("length", "thickness", "patch", "patch_thickness")]
    mesh, pair = patched_beam(*sizes, width=1e-3 * float(p["width"]), both=both)
    host = Material(young=1e9 * p["young"], poisson=p["poisson"], density=p["density"])
    ceramic = _ceramic(p, "z")
    materials = {0: host, 1: ceramic} | ({2: ceramic} if both else {})
    row = {"axis": 0, "free": "yz", "loss_factors": {0: p["beam_loss"]} if p["beam_loss"] else {}}
    motion = "P" if p["wave"] == "P" else (0.0, 0.0, 1.0)
    where = "both faces" if both else "the upper face"
    return mesh, materials, pair, row, motion, [1, 2] if both else [1], (
        f"a beam {p['thickness']:g} mm thick with patches of {p['patch']:g} mm on {where} every "
        f"{p['length']:g} mm")  # fmt: skip


def _morphology(p: dict, ctx):
    """The cell of the workspace, its lengths in metres and its moduli in Pa: the same."""
    from morphogen.homogenization import Electrodes
    from morphogen.mesh.tetra import TetMesh

    turned = list(dict.fromkeys(p["turned"] or ()))
    phases = list(dict.fromkeys([*(p["piezoelectric"] or ()), *turned]))
    known = {int(k) for k in p["source"].get("phases") or (0, 1)}
    if not phases or not known.issuperset(phases):
        raise ValueError(f"piezoelectric phases: among {sorted(known)}, got {phases or 'none'}")
    if p["materials"]:  # a ceramic needs none of the form
        filled = {str(k): {"young": 1.0, "poisson": 0.3} for k in phases}
        p = {**p, "materials": {**filled, **{str(k): v for k, v in p["materials"].items()}}}
    mesh, materials, _, words = _wave_cell(p, ctx)
    scale = 1e-3 * TO_MM[p["length_unit"]]
    mesh = TetMesh(mesh.nodes * scale, mesh.elements, mesh.phase, np.asarray(mesh.lower) * scale,
                   np.asarray(mesh.upper) * scale, periodic=True)  # fmt: skip
    materials = {k: m if m.void else dataclasses.replace(m, young=1e9 * m.young)
                 for k, m in materials.items()}  # fmt: skip
    absent = sorted(set(phases) - set(np.unique(mesh.phase).tolist()))
    if absent:
        raise ValueError(f"piezoelectric phases: void, or not in the cell: {absent}")
    axis = p["poling"]
    materials |= dict.fromkeys(phases, _ceramic(p, axis))
    sides = {k: ("-", "+") if k in turned else ("+", "-") for k in phases}
    pair = Electrodes(live=[(k, s[0] + axis) for k, s in sides.items()],
                      ground=[(k, s[1] + axis) for k, s in sides.items()])  # fmt: skip
    row = {"axis": "xyz".index(p["axis"]), "free": p["free"] or "", "order": int(p["order"]),
           "loss_factors": {i: v for i, v in enumerate(p["loss"] or ()) if v}}  # fmt: skip
    return mesh, materials, pair, row, p["wave"], phases, f"{p['source']['title']}, {words}"


def _circuit(p: dict, capacitance: float, omega: float):
    """The shunt of the form (None: open), its blanks from the ``capacitance`` of the patches at
    the frequency ``omega`` it is tuned to."""
    from morphogen.homogenization import Shunt, tuned_inductance

    kind = p["circuit"]
    if kind == "open":
        return None
    if kind == "short":
        return Shunt(resistance=0.0)
    added = 1e-9 * p["added"] if p["added"] else None
    seen = capacitance  # by the inductance: the patches with the capacitance added
    if added is not None:
        total = 1.0 / capacitance + 1.0 / added
        seen = capacitance + added if kind != "series" else 1.0 / total if total else np.inf
    coil = p["inductance"]
    if kind in RESONANT and coil is None:
        if not 0.0 < seen < np.inf:
            raise ValueError("inductance: none resonates with such a capacitance; give one")
        coil = tuned_inductance(seen, omega)
    load = p["resistance"]
    if load is None:
        load = BLANK_LOAD[kind] / (omega * abs(seen))
    return Shunt(resistance=load, inductance=coil, capacitance=added,
                 connection="series" if kind == "series" else "parallel",
                 inductor_resistance=(p["wire"] or 0.0) if kind in RESONANT else 0.0)  # fmt: skip


@tool(
    "shunted_patches",
    "stability",
    "Piezoelectric patches on a circuit",
    "A row of cells with piezoelectric patches, each wired to a circuit: a wave that comes along "
    "the row, or a shaken first face, strains the ceramics, and their charge flows through a "
    "resistance (the power harvested), with an inductance that resonates with the capacitance of "
    "the patches: a band gap without added mass. The cell is a beam with patches on its faces, "
    "or a morphology of the workspace, some phases of which are ceramics. In physical units.",
    [
        Field("geometry", "choice", "beam", label="cell", choices=GEOMETRIES),
        Field("length", "float", 60.5, unit="mm", when=BEAM, doc="of a cell, along the beam"),
        Field("thickness", "float", 2.0, unit="mm", when=BEAM, doc="of the beam"),
        Field("width", "float", 5.0, unit="mm", when=BEAM, doc="of the beam and of its patches"),
        Field("patch", "float", 25.0, label="patch length", unit="mm", when=BEAM),
        Field("patch_thickness", "float", 0.3, unit="mm", when=BEAM),
        Field("faces", "choice", "both", label="patches", choices=FACES, when=BEAM),
        Field("young", "float", 70.0, label="Young's modulus", unit="GPa", when=BEAM,
              doc="of the beam"),
        Field("poisson", "float", 0.33, label="Poisson's ratio", when=BEAM, doc="of the beam"),
        Field("density", "float", 2700.0, unit="kg/m³", when=BEAM, doc="of the beam"),
        Field("beam_loss", "float", when=BEAM, label="loss factor", doc="of the beam (blank: 0)"),
        *(_of_morphology(f) for f in _WAVE_FIELDS),
        Field("length_unit", "choice", "mm", label="unit of its lengths", choices=LENGTH_UNITS,
              when=MORPHOLOGY),
        Field("loss", "floats", when=MORPHOLOGY, label="loss factors",
              doc="of the phases 0, 1, ... (blank: none), their moduli times 1 + i η"),
        Field("piezoelectric", "ints", [1], label="piezoelectric phases", when=MORPHOLOGY,
              doc="those of the ceramic below, whatever their materials above, wired together; "
              "none may reach the end faces of the cell"),
        Field("turned", "ints", when=MORPHOLOGY, label="phases wired the other way",
              doc="piezoelectric phases whose electrodes are swapped, as the lower patch of a "
              "bimorph (blank: none)"),
        Field("poling", "choice", "z", choices=AXES, when=MORPHOLOGY,
              doc="the axis of the polarization; the electrodes are the two sides of the phases "
              "along it"),
        Field("ceramic", "choice", "PZT-5H", choices=CHOICES),
        Field("stiffness", "floats", unit="GPa", when=CUSTOM,
              doc="c11, c12, c13, c33, c44 at constant field, 3 the axis of the polarization"),
        Field("coupling", "floats", unit="C/m²", when=CUSTOM, doc="e31, e33, e15"),
        Field("permittivities", "floats", when=CUSTOM,
              doc="κ11, κ33 at constant strain, relative to the vacuum"),
        Field("ceramic_density", "float", 7500.0, unit="kg/m³", when=CUSTOM),
        Field("dielectric_loss", "float", label="dielectric loss", doc="tan δ (blank: 0)"),
        Field("circuit", "choice", "parallel", choices=CIRCUITS, doc="that of each cell"),
        Field("tuned", "float", 3200.0, unit="Hz", label="tuned at", when={"circuit": LOADED},
              doc="the frequency at which the values left blank are chosen"),
        Field("resistance", "float", unit="Ω", when={"circuit": LOADED},
              doc="the load (blank: 1/ωC of the patches; three times that beside an inductance in "
              "parallel, a third in series)"),
        Field("inductance", "float", unit="H", when={"circuit": RESONANT},
              doc="blank: in resonance with the capacitance of the patches"),
        Field("wire", "float", unit="Ω", label="resistance of the inductor",
              when={"circuit": RESONANT}, doc="blank: 0"),
        Field("added", "float", unit="nF", label="added capacitance", when={"circuit": LOADED},
              doc="connected as the others; negative: a synthetic one (blank: none)"),
        Field("excitation", "choice", "wave", choices=ROW_EXCITATIONS),
        Field("count", "int", 10, label="cells"),
        Field("axis", "choice", "x", choices=AXES, when=MORPHOLOGY, doc="that of the row"),
        Field("free", "choice", "", label="free sides", when=MORPHOLOGY,
              choices=(("", "none: a slab, periodic across the row"), ("yz", "all: a beam"),
                       ("y", "y"), ("z", "z"), ("x", "x"), ("xy", "x, y"), ("xz", "x, z")),
              doc="the sides of the cell that do not repeat across the row"),
        Field("wave", "choice", "S", choices=ROW_WAVES,
              doc="the direction of the motion, along the row (P) or across it (S: the bending of "
              "a beam)"),
        Field("lowest", "float", 2000.0, unit="Hz"),
        Field("highest", "float", 7000.0, unit="Hz"),
        Field("steps", "int", 51, label="frequencies"),
    ],
    order=7,
    groups=(("Ceramic", "ceramic"), ("Circuit", "circuit"), ("Excitation", "excitation")),
    menu="Waves",
)  # fmt: skip
def shunted_patches_tool(p: dict, ctx) -> dict:
    from matplotlib.figure import Figure

    from morphogen.homogenization import patch_capacitance
    from morphogen.homogenization.rows import row_scattering, row_transmissibility

    count, steps = int(p["count"]), int(p["steps"])
    low, high = float(p["lowest"]), float(p["highest"])
    if not 1 <= count <= 200 or not 2 <= steps <= 400:
        raise ValueError("cells: from 1 to 200; frequencies: from 2 to 400")
    if not 0 < low < high:
        raise ValueError("lowest, highest: two positive frequencies in increasing order")
    if p["tuned"] is not None and not p["tuned"] > 0:
        raise ValueError("tuned at: a positive frequency")
    beam = p["geometry"] == "beam"
    mesh, materials, pair, row, motion, phases, words = _beam(p) if beam else _morphology(p, ctx)
    ctx.figure(_mesh_frames(mesh, None, planar=False, phase=True)[0], "cell", "the cell")
    where = {k: row[k] for k in ("axis", "free", "order") if k in row}
    held = patch_capacitance(mesh, materials, pair, held="ends", **where)[0]
    clamped = patch_capacitance(mesh, materials, pair, **where)[0]
    shunt = _circuit(p, held, 2 * np.pi * (p["tuned"] or 0.0))
    hertz = np.linspace(low, high, steps)
    shaken = p["excitation"] == "base"
    solve = row_transmissibility if shaken else row_scattering
    options = {**row, "count": count, "electrodes": pair,
               "direction" if shaken else "incident": motion,
               "dielectric_losses": dict.fromkeys(phases, p["dielectric_loss"])
               if p["dielectric_loss"] else None}  # fmt: skip
    expected = 1.0 + steps * mesh.n_nodes / 2.0e4
    omega = 2 * np.pi * hertz
    with _Busy(ctx, 0.1, 0.5, "the row at each frequency", expected):
        r = solve(mesh, materials, omega, shunts=shunt, **options)
    bare = r
    if shunt is not None:
        with _Busy(ctx, 0.5, 0.9, "the row without circuits", expected):
            bare = solve(mesh, materials, omega, **options)
    fig = Figure(figsize=(5.6, 4.0), layout="constrained")
    ax = fig.subplots()
    r.plot(ax, scale=1 / (2 * np.pi), xlabel="frequency (Hz)",
           **({"label": "with the circuits"} if shaken else {}))  # fmt: skip
    if shunt is not None:
        before = bare.decibels if shaken else bare.transmitted
        ax.plot(hertz, before, "k--", lw=1.0,
                label=("" if shaken else "transmitted, ") + "circuits open")  # fmt: skip
        ax.legend(loc="best", fontsize=8)
    title = "transmissibility of the row" if shaken else "shares of the power"
    ctx.figure(fig, "row", title)
    values: dict = {"cells": count, "elements of a cell": mesh.n_elements,
                    "capacitance of the patches (nF)": 1e9 * held,
                    "capacitance, held still (nF)": 1e9 * clamped}  # fmt: skip
    if p["circuit"] in LOADED:
        values["resistance (Ω)"] = float(shunt.resistance)
        if shunt.inductance is not None:
            values["inductance (H)"] = float(shunt.inductance)
    text = [f"{count} cells of {words} ({mesh.n_elements} elements), at {steps} frequencies."]
    taken = r.harvested.sum(axis=1)
    # the harmonic motion of the base or of the wave has the amplitude of one metre: per µm
    volts = 1e-6 * np.abs(r.voltages[:, :, 0])
    rows = []
    for i, f in enumerate(hertz):
        line = {"frequency (Hz)": float(f)}
        if shaken:
            line |= {"transmissibility": float(r.transmissibility[i, -1]),
                     "decibels": float(r.decibels[i]),
                     "decibels, circuits open": float(bare.decibels[i]),
                     "harvested (µW/µm²)": 1e-6 * float(taken[i])}  # fmt: skip
        else:
            line |= {"reflected": float(r.reflected[i]), "transmitted": float(r.transmitted[i]),
                     "dissipated": round(float(r.dissipated[i].sum()), 9),
                     "harvested": float(taken[i]),
                     "transmitted, circuits open": float(bare.transmitted[i])}  # fmt: skip
        rows.append(line | {"largest voltage (V/µm)": float(volts[i].max())})
    best = int(np.argmax(taken))
    if shaken:
        least = int(np.argmin(r.decibels))
        values |= {"least transmissibility (dB)": float(r.decibels[least]),
                   "least transmissibility at (Hz)": float(hertz[least])}  # fmt: skip
        text.append(f"The end moves the least, {r.decibels[least]:.3g} dB of the base, at "
                    f"{hertz[least]:.4g} Hz.")  # fmt: skip
    else:
        least = int(np.argmin(r.transmitted))
        values |= {"least transmitted share": float(r.transmitted[least]),
                   "least transmitted at (Hz)": float(hertz[least])}  # fmt: skip
        against = ("" if shunt is None else
                   f", against {bare.transmitted[least]:.3g} with the circuits open")  # fmt: skip
        text.append(f"The least of the power passes at {hertz[least]:.4g} Hz: a share of "
                    f"{r.transmitted[least]:.3g}{against}.")  # fmt: skip
    if taken[best] > 0:
        name, factor = ("harvested (µW/µm²)", 1e-6) if shaken else ("harvested", 1.0)
        most = factor * float(taken[best])
        values |= {f"most {name}": most, "most harvested at (Hz)": float(hertz[best])}
        what = (f"{most:.3g} µW for a motion of 1 µm of the base" if shaken else
                f"a share of {most:.3g}")  # fmt: skip
        text.append(f"The resistances take the most at {hertz[best]:.4g} Hz: {what}.")
        ctx.table([{"cell": j + 1, name: factor * float(h), "voltage (V/µm)": float(v)}
                   for j, (h, v) in enumerate(zip(r.harvested[best], volts[best], strict=True))],
                  "patches", f"cell by cell at {hertz[best]:.4g} Hz")  # fmt: skip
    ctx.table(rows, "row", title)
    return {"values": values, "text": " ".join(text)}
