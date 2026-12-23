"""The tools of the tab Physics of the interface: the physics of the homogenization
module beyond mechanics, on a morphology of the workspace — the transport of a scalar
potential (heat, electricity, dielectrics, magnetism, diffusion), the flow of a fluid
through its pores with the sound absorbed by a layer of it, the dynamic moduli of a
viscoelastic composite, and the band structure of light and of sound in a periodic
morphology (photonic and sonic crystals), the magnetorheological elastomers and the
magnetic domains of ferromagnets (micromagnetics). Each runs the functions of
:mod:`morphogen.homogenization` that the guide to the physics (docs/physics.md)
describes, on the voxels of the morphology."""

from __future__ import annotations

import numpy as np

from morphogen.gui.tools import Field, given, tab, tool

tab(
    "physics",
    "Physics",
    "The other physics of a morphology of the workspace, on its voxels: its transport "
    "properties (thermal and electrical conductivities, permittivity, permeability, "
    "diffusivity) between their bounds, the flow through its pores (Darcy's permeability) "
    "with the acoustic parameters and the sound absorption of a layer of it, the "
    "storage and loss moduli of a viscoelastic composite over a range of frequencies, "
    "the band structures of light and of sound in a periodic morphology, the "
    "magnetization, magnetostriction and stiffening in a field of a magnetorheological "
    "elastomer, and the magnetic domains of a ferromagnet along a hysteresis loop.",
    order=62,
)

TRANSPORTS = (
    ("thermal", "heat conduction (conductivity)"),
    ("electrical", "electrical conduction (conductivity)"),
    ("dielectric", "dielectrics (permittivity)"),
    ("magnetic", "magnetostatics (permeability)"),
    ("diffusion", "diffusion (diffusivity)"),
)
DIRECTIONS = (
    ("mean", "the mean of the axes (an isotropic medium)"),
    ("x", "sound along x"),
    ("y", "sound along y"),
    ("z", "sound along z"),
)
WAVES = (
    ("electromagnetic", "light: electromagnetic waves (the permittivities of the phases)"),
    ("acoustic", "sound: the pressure of fluids (their densities and bulk moduli)"),
)
INCIDENCES = (
    ("normal", "normal: a plane wave across the layer"),
    ("oblique", "oblique: a plane wave at an angle from the normal"),
    ("diffuse", "diffuse field: every angle (Paris' average)"),
)


def _image(p: dict, lowest: int = 4, highest: int = 256):
    """The voxels of the morphology of the form."""
    n = p["voxels"]
    if not lowest <= n <= highest:
        raise ValueError(f"voxels per edge: from {lowest} to {highest}")
    return p["source"]["micro"].voxelize(shape=n)


def _tensor_rows(tensor) -> list[dict]:
    labels = ("1", "2", "3")
    return [
        {"": a, **{b: float(tensor[i, j]) for j, b in enumerate(labels)}}
        for i, a in enumerate(labels)
    ]


@tool(
    "transport",
    "physics",
    "Transport properties",
    "The apparent coefficient of a transport phenomenon of a scalar potential and its "
    "tensor, by FFT on the voxels of a morphology (periodic conditions): heat or electrical "
    "conduction, dielectrics, magnetostatics, diffusion — the same problem, div(a grad u) = "
    "0, with the coefficient a of each phase. A zero coefficient makes a phase inert (an "
    "insulator, an impermeable inclusion). Against the bounds of Wiener and of Hashin and "
    "Shtrikman for the phase fractions.",
    [
        Field("source", "item", label="morphology", required=True),
        Field("physics", "choice", "thermal", choices=TRANSPORTS),
        Field(
            "coefficients",
            "floats",
            [1.0, 10.0],
            label="coefficients of the phases",
            doc="one per phase of the morphology, in the order of their numbers (0: a "
            "phase inert for this physics)",
        ),
        Field("voxels", "int", 32, label="voxels per edge"),
    ],
    order=1,
    menu="Transport",
)
def transport(p: dict, ctx) -> dict:
    from morphogen.analysis.basic import phase_fractions
    from morphogen.homogenization import Material, bounds, homogenize
    from morphogen.homogenization.apparent import TRANSPORT_PROPERTIES
    from morphogen.homogenization.materials import TRANSPORT

    ctx.progress(0.05, "voxels")
    image = _image(p)
    fractions = phase_fractions(image)
    phases = sorted(fractions)
    coefficients = [float(c) for c in p["coefficients"] or []]
    if len(coefficients) != len(phases):
        raise ValueError(
            f"coefficients of the phases: one per phase (the phases {phases} of the voxels)"
        )
    if min(coefficients) < 0.0 or max(coefficients) <= 0.0:
        raise ValueError("coefficients of the phases: non-negative, one at least positive")
    physics = p["physics"]
    scalar, tensor_name = TRANSPORT_PROPERTIES[physics]
    materials = {
        k: Material(**{TRANSPORT[physics]: c}) for k, c in zip(phases, coefficients, strict=True)
    }
    ctx.progress(0.2, "solving")
    out = homogenize(image, materials, properties=[scalar, tensor_name])
    tensor = np.asarray(out[f"{tensor_name}.periodic"]["tensor"])
    ctx.table(_tensor_rows(tensor), tensor_name, f"{tensor_name.replace('_', ' ')} (periodic)")
    values = {"voxels": int(np.prod(image.shape))}
    values.update({f"fraction of phase {k}": float(f) for k, f in fractions.items()})
    values[f"apparent {scalar.replace('_', ' ')}"] = float(out[f"{scalar}.periodic"].value)
    values.update({f"along {'xyz'[a]}": float(tensor[a, a]) for a in range(3)})
    try:
        limits = bounds(fractions, materials).get(scalar, {})
    except (ValueError, KeyError):
        limits = {}
    names = {
        "reuss": "Wiener lower bound (series)",
        "hs_lower": "Hashin-Shtrikman lower bound",
        "hs_upper": "Hashin-Shtrikman upper bound",
        "voigt": "Wiener upper bound (parallel)",
    }
    values.update({names[k]: float(limits[k]) for k in names if k in limits})
    return {"values": values, "title": f"{scalar.replace('_', ' ')} of {p['source']['title']}"}


@tool(
    "sound",
    "physics",
    "Flow and sound absorption",
    "The flow of a fluid through the pores of a morphology and the sound in them: the "
    "permeability of Darcy's law (a Stokes flow, by the lattice Boltzmann method on the "
    "voxels) and the parameters of the equivalent fluid of the rigid frame — porosity, "
    "resistivity, tortuosity, viscous and thermal characteristic lengths, thermal "
    "permeability — then the absorption coefficient of a layer of the material on a rigid "
    "wall, in air (the model of Johnson, Champoux, Allard and Lafarge): at normal "
    "incidence, at an angle (the wave refracted in the layer, whose frame along it is "
    "that of the two other axes when the sound goes along one) or in a diffuse field.",
    [
        Field("source", "item", label="morphology", required=True),
        Field("pores", "int", 0, label="phase of the pores", doc="the fluid fills it"),
        Field("voxels", "int", 40, label="voxels per edge"),
        Field(
            "unit",
            "float",
            1e-3,
            label="unit of length of the morphology",
            unit="m",
            doc="in metres (1e-3: a morphology in millimetres): the parameters are given "
            "in SI units",
        ),
        Field("thickness", "float", 0.03, label="thickness of the layer", unit="m"),
        Field(
            "frequencies",
            "floats",
            [100.0, 6000.0],
            label="range of frequencies",
            unit="Hz",
            doc="the lowest and the highest; sixty between them",
        ),
        Field("direction", "choice", "mean", label="sound", choices=DIRECTIONS),
        Field("incidence", "choice", "normal", choices=INCIDENCES),
        Field(
            "angle",
            "float",
            45.0,
            unit="degree",
            when={"incidence": "oblique"},
            doc="of the wave from the normal of the layer",
        ),
    ],
    order=2,
    menu="Flow and acoustics",
)
def sound(p: dict, ctx) -> dict:
    from matplotlib.figure import Figure

    from morphogen.homogenization.acoustics import (
        AIR,
        absorption,
        acoustic_parameters,
        along_axis,
        equivalent_fluid,
    )

    scale = p["unit"]
    if not scale > 0.0:
        raise ValueError("unit of length of the morphology: positive (metres)")
    if not p["thickness"] > 0.0:
        raise ValueError("thickness of the layer: positive")
    band = sorted(float(f) for f in p["frequencies"] or [])
    if len(band) != 2 or not 0.0 < band[0] < band[1]:
        raise ValueError("range of frequencies: the lowest and the highest, positive")
    ctx.progress(0.05, "voxels")
    image = _image(p)
    if not np.any(image.data == p["pores"]):
        raise ValueError(f"phase of the pores: no voxel of the phase {p['pores']}")
    ctx.progress(0.15, "flow through the pores")
    res = acoustic_parameters(image, pores=p["pores"], tol=1e-4)
    axis = {"mean": None, "x": 0, "y": 1, "z": 2}[p["direction"]]
    six = along_axis(res, axis)
    if not (np.isfinite(six["tortuosity"]) and six["permeability"] > 0.0):
        raise ValueError(
            "the pores do not let the fluid through along this direction (no path): choose "
            "the phase of the pores, another direction or more voxels"
        )
    # in SI units: lengths times the unit, permeabilities times its square
    for name, power in (("permeability", 2), ("viscous_length", 1), ("thermal_length", 1),
                        ("thermal_permeability", 2)):  # fmt: skip
        six[name] *= scale**power
    ctx.progress(0.8, "absorption")
    f = np.geomspace(band[0], band[1], 60)
    normal = absorption(f, p["thickness"], **six)
    kind = p["incidence"] or "normal"
    if kind == "normal":
        layer, how = normal, "normal incidence"
    else:
        transverse = None
        if axis is not None:  # the frame along the layer: the mean of its two other axes
            others = [along_axis(res, a) for a in range(3) if a != axis]
            transverse = dict(six)
            for name, power in (("permeability", 2), ("viscous_length", 1)):
                transverse[name] = 0.5 * (others[0][name] + others[1][name]) * scale**power
            transverse["tortuosity"] = 0.5 * (others[0]["tortuosity"] + others[1]["tortuosity"])
            if not (np.isfinite(transverse["tortuosity"]) and transverse["permeability"] > 0.0):
                transverse = None  # no path along the layer: as across it
        if kind == "oblique":
            angle = float(p["angle"])
            if not 0.0 <= angle < 90.0:
                raise ValueError("angle: from 0 to 90 degrees from the normal")
            layer = absorption(f, p["thickness"], incidence=np.radians(angle),
                               transverse=transverse, **six)  # fmt: skip
            how = f"incidence at {angle:g}°"
        else:
            layer = absorption(f, p["thickness"], incidence="diffuse", transverse=transverse,
                               **six)  # fmt: skip
            how = "diffuse field"
    medium = equivalent_fluid(f, **six)
    rows = [
        {"axis": "xyz"[a], "permeability (m²)": res[f"permeability{a + 1}"] * scale**2,
         "tortuosity": res[f"tortuosity{a + 1}"],
         "viscous length (m)": res[f"viscous_length{a + 1}"] * scale}
        for a in range(3)
    ]  # fmt: skip
    ctx.table(rows, "parameters", "parameters along the axes")
    reduced = normal["surface_impedance"] / AIR.impedance
    ctx.table(
        [
            {"frequency (Hz)": float(x), "absorption": float(a),
             "absorption at normal incidence": float(b), "Re Zs / Z0": float(z.real),
             "Im Zs / Z0": float(z.imag)}
            for x, a, b, z in zip(f, layer["absorption"], normal["absorption"], reduced,
                                  strict=True)
        ],
        "absorption",
        f"absorption of the layer ({how}, rigid backing; Zs: at normal incidence)",
    )  # fmt: skip
    fig = Figure(figsize=(5.6, 3.8), layout="constrained")
    ax = fig.subplots()
    ax.semilogx(f, layer["absorption"], color="C0", lw=1.6, label=how)
    if kind != "normal":
        ax.semilogx(f, normal["absorption"], color="0.5", lw=1.0, ls="--",
                    label="normal incidence")  # fmt: skip
        ax.legend(fontsize=8, frameon=False)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("absorption coefficient")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(band[0], band[1])
    ax.grid(True, which="both", lw=0.4, alpha=0.5)
    ax.set_title(f"{1e3 * p['thickness']:g} mm on a rigid wall, {how}", fontsize=10)
    ctx.figure(fig, "absorption", "sound absorption of the layer")
    values = {
        "voxels": int(np.prod(image.shape)),
        "porosity": six["porosity"],
        "permeability (m²)": six["permeability"],
        "resistivity (Pa s/m²)": medium["resistivity"],
        "tortuosity": six["tortuosity"],
        "viscous length (m)": six["viscous_length"],
        "thermal length (m)": six["thermal_length"],
        "thermal permeability (m²)": six["thermal_permeability"],
        "mean absorption over the range": float(np.mean(layer["absorption"])),
        "highest absorption": float(np.max(layer["absorption"])),
        "at the frequency (Hz)": float(f[int(np.argmax(layer["absorption"]))]),
    }
    return {"values": values, "title": f"Flow and sound in {p['source']['title']}"}


@tool(
    "dynamic",
    "physics",
    "Dynamic moduli",
    "The storage and loss moduli of a composite with a viscoelastic phase over a range of "
    "frequencies, by the correspondence principle: the complex moduli of the Prony series "
    "of the phase (a generalized Maxwell model) and the elastic constants of the others "
    "give the complex stiffness of the voxels at each frequency (FFT, periodic). The "
    "elastic constants of the viscoelastic phase are its instantaneous ones. The relaxation "
    "of the composite follows: the Prony series of its bulk and shear moduli fitted to its "
    "complex moduli, its own relaxation times between those of its phases.",
    [
        Field("source", "item", label="morphology", required=True),
        Field(
            "materials",
            "materials",
            of="source",
            doc="isotropic elastic constants of the phases, or voids",
        ),
        Field(
            "phase",
            "int",
            label="viscoelastic phase",
            doc="blank: the first phase that is not a void",
        ),
        Field(
            "shear",
            "floats",
            [0.5, 0.01, 0.3, 1.0],
            label="Prony series of the shear modulus",
            doc="pairs g, τ: the relative moduli (their sum below 1) and the times",
        ),
        Field(
            "bulk",
            "floats",
            label="Prony series of the bulk modulus",
            doc="pairs k, τ (blank: an elastic bulk response)",
        ),
        Field(
            "frequencies",
            "floats",
            [0.01, 1000.0],
            label="range of angular frequencies",
            doc="the lowest and the highest (rad per unit of time)",
        ),
        Field("count", "int", 8, label="number of frequencies"),
        Field("voxels", "int", 20, label="voxels per edge"),
    ],
    order=3,
    menu="Dynamics and waves",
)
def dynamic(p: dict, ctx) -> dict:
    from matplotlib.figure import Figure

    from morphogen.gui.tools._mechanics import _elastic
    from morphogen.homogenization import homogenize
    from morphogen.homogenization.materials import materials_from_config

    def pairs(values, name):
        values = [float(v) for v in values or []]
        if len(values) % 2:
            raise ValueError(f"Prony series of the {name} modulus: pairs (modulus, time)")
        return [[values[i], values[i + 1]] for i in range(0, len(values), 2)]

    elastic = _elastic(p["source"], p.get("materials"))
    phase = p.get("phase")
    if phase is None:
        phase = next((k for k, m in elastic.items() if m != "void"), None)
    if phase not in elastic or elastic[phase] == "void":
        raise ValueError(f"viscoelastic phase: {phase} is a void or no phase of the morphology")
    series = {"shear": pairs(p.get("shear"), "shear"), "bulk": pairs(p.get("bulk"), "bulk")}
    series = {k: v for k, v in series.items() if v}
    if not series:
        raise ValueError("Prony series: at least one term (shear or bulk)")
    configs = dict(elastic)
    configs[phase] = {**elastic[phase], "viscoelasticity": series}
    materials = materials_from_config(configs)
    band = sorted(float(f) for f in p["frequencies"] or [])
    if len(band) != 2 or not 0.0 < band[0] < band[1]:
        raise ValueError("range of angular frequencies: the lowest and the highest, positive")
    count = p["count"]
    if not 2 <= count <= 60:
        raise ValueError("number of frequencies: from 2 to 60")
    ctx.progress(0.05, "voxels")
    image = _image(p, highest=128)
    omegas = np.geomspace(band[0], band[1], count)
    rows = []
    for i, omega in enumerate(omegas):
        ctx.progress(0.1 + 0.8 * i / count, f"frequency {i + 1} of {count}")
        res = homogenize(image, materials, properties=["dynamic_stiffness"],
                         frequencies=[float(omega)])["dynamic_stiffness.periodic"]  # fmt: skip
        rows.append({
            "angular frequency": float(omega),
            "bulk storage": res["bulk_storage_1"],
            "bulk loss": res["bulk_loss_1"],
            "shear storage": res["shear_storage_1"],
            "shear loss": res["shear_loss_1"],
            "tan δ (shear)": res["shear_tan_delta_1"],
            "Young storage (x)": res["young_storage_1"],
            "Young loss (x)": res["young_loss_1"],
        })  # fmt: skip
    ctx.table(rows, "moduli", "storage and loss moduli of the composite")
    from morphogen.homogenization.harmonic import prony_series

    fitted = {name: prony_series(omegas, [r[f"{name} storage"] + 1j * r[f"{name} loss"]
                                          for r in rows])
              for name in ("bulk", "shear")}  # fmt: skip
    terms = [{"modulus": name, "relaxation time": float(tau), "weight": float(w),
              "relative weight": float(w / series.instantaneous)}
             for name, series in fitted.items()
             for w, tau in zip(series.weights, series.times, strict=True)]  # fmt: skip
    if terms:
        ctx.table(terms, "relaxation", "the relaxation of the composite: the terms of the "
                  "Prony series of its bulk and shear moduli fitted to its complex moduli "
                  "(nonnegative least squares, its times then free)")  # fmt: skip
    fig = Figure(figsize=(13.0, 3.6), layout="constrained")
    left, right, relax = fig.subplots(1, 3)
    left.loglog(omegas, [r["shear storage"] for r in rows], "o-", label="storage G'")
    left.loglog(omegas, [r["shear loss"] for r in rows], "s--", label="loss G''")
    left.set_xlabel("angular frequency")
    left.set_ylabel("shear modulus")
    left.legend(frameon=False)
    right.semilogx(omegas, [r["tan δ (shear)"] for r in rows], "o-", color="C3")
    right.set_xlabel("angular frequency")
    right.set_ylabel("loss factor tan δ")
    times = np.geomspace(0.1 / band[1], 10.0 / band[0], 200)
    for name, colour in (("shear", "C0"), ("bulk", "C2")):
        relax.semilogx(times, fitted[name].relaxation(times), color=colour,
                       label=f"{name} modulus")  # fmt: skip
    relax.set_xlabel("time")
    relax.set_ylabel("relaxation modulus")
    relax.set_title("its relaxation (Prony series)", fontsize=9)
    relax.legend(frameon=False, fontsize=8)
    for ax in (left, right, relax):
        ax.grid(True, which="both", lw=0.4, alpha=0.5)
    ctx.figure(fig, "moduli", "shear moduli and loss factor of the composite")
    peak = int(np.argmax([r["tan δ (shear)"] for r in rows]))
    values = {
        "voxels": int(np.prod(image.shape)),
        "shear storage at the lowest frequency": rows[0]["shear storage"],
        "shear storage at the highest frequency": rows[-1]["shear storage"],
        "highest loss factor (shear)": rows[peak]["tan δ (shear)"],
        "at the angular frequency": rows[peak]["angular frequency"],
        "relaxed shear modulus": fitted["shear"].relaxed,
        "relaxed bulk modulus": fitted["bulk"].relaxed,
        "error of the Prony series (shear)": fitted["shear"].error,
    }
    return {"values": values, "title": f"Dynamic moduli of {p['source']['title']}"}


@tool(
    "waves",
    "physics",
    "Band structure of light and sound",
    "The Bloch waves of a periodic morphology, in three dimensions: light in a photonic "
    "crystal (the vector waves of Maxwell's equations, by plane waves on a grid whose "
    "cells cut by the interfaces take an averaged permittivity) or sound in a sonic "
    "crystal (the pressure of fluids, finite elements on the voxels; a phase of zero "
    "density is left out: rigid scatterers). The frequencies along the edges of the "
    "Brillouin zone of the cell (Γ–X–M–Γ–R; Γ–X–M–Γ in the plane of a thin one), in units "
    "of c / L (the speed of light for unit coefficients, or of the sound of the first "
    "fluid, over the edge of the cell along x), and the band gaps: the ranges of "
    "frequencies in which no wave propagates along the path.",
    [
        Field("source", "item", label="morphology", required=True),
        Field("waves", "choice", "electromagnetic", choices=WAVES),
        Field(
            "permittivity",
            "floats",
            [1.0, 11.56],
            label="permittivities of the phases",
            when={"waves": "electromagnetic"},
            doc="relative, in the order of their numbers (1: the vacuum, air)",
        ),
        Field(
            "density",
            "floats",
            [1.2, 0.0],
            label="densities of the phases",
            when={"waves": "acoustic"},
            doc="in the order of their numbers; 0: a rigid phase, which holds no sound",
        ),
        Field(
            "bulk",
            "floats",
            [1.42e5, 1.0],
            label="bulk moduli of the phases",
            when={"waves": "acoustic"},
        ),
        Field(
            "resolution",
            "int",
            12,
            label="plane waves (or voxels) per edge",
            doc="light: the plane waves; sound: the voxels, cut into tetrahedra",
        ),
        Field(
            "coarsen",
            "int",
            3,
            label="voxels per plane wave",
            when={"waves": "electromagnetic"},
            doc="the morphology is drawn that many times finer than the plane waves, and the "
            "cells that its interfaces cut are averaged (1: none)",
        ),
        Field(
            "path",
            "str",
            doc="corners of the Brillouin zone among G (Γ), X, Y, Z, M, R (blank: G X M G R; "
            "G X M G in the plane)",
        ),
        Field("points", "int", 4, doc="wave vectors per segment of the path"),
        Field("bands", "int", 8),
    ],
    order=4,
    menu="Dynamics and waves",
)
def waves(p: dict, ctx) -> dict:
    from matplotlib.figure import Figure

    from morphogen.gui.api import _planar
    from morphogen.gui.tools.stability import _corners
    from morphogen.homogenization.bloch import brillouin_path, scalar_band_structure
    from morphogen.homogenization.photonic import electromagnetic_band_structure
    from morphogen.image import VoxelImage

    item = p["source"]
    micro = item["micro"]
    if not micro.domain.periodic:
        raise ValueError(f"{item['title']} is not periodic: the Bloch waves are those of a cell")
    light = (p["waves"] or "electromagnetic") == "electromagnetic"
    n, coarsen = int(p["resolution"]), int(given(p, "coarsen", 1)) if light else 1
    points, bands = int(p["points"]), int(p["bands"])
    if not (4 <= n <= 32 and 1 <= coarsen <= 6):
        raise ValueError("plane waves per edge: from 4 to 32; voxels per plane wave: from 1 to 6")
    if not (1 <= points <= 24 and 1 <= bands <= 40):
        raise ValueError("points: from 1 to 24 per segment; bands: from 1 to 40")
    planar = _planar(micro)
    corners = _corners(p["path"], planar)
    ctx.progress(0.03, "voxels")
    lengths = np.asarray(micro.domain.lengths, dtype=float)
    edge = float(lengths[:2].min() if planar else lengths.min())
    shape = np.maximum(1, np.rint(lengths / edge * n)).astype(int) * coarsen
    if planar:
        shape[2] = 1
    data = np.asarray(micro.voxelize(shape=tuple(int(v) for v in shape)).data)
    spacing = lengths / shape
    if planar:
        spacing[2] = spacing[0]  # one layer: no wave vector across it
    image = VoxelImage(data, tuple(spacing), periodic=True)
    present = [int(k) for k in np.unique(data)]

    def per_phase(values, name):
        values = [float(v) for v in values or []]
        if len(values) <= max(present):
            raise ValueError(f"{name}: one per phase (the phases {present})")
        return {k: values[k] for k in present}

    ks, distance, labels = brillouin_path(image.size, corners, points)
    if light:
        eps = per_phase(p["permittivity"], "permittivities of the phases")
        if any(not v > 0 for v in eps.values()):
            raise ValueError("permittivities of the phases: positive (1 for the vacuum)")
        speed = 1.0
    else:
        rho = per_phase(p["density"], "densities of the phases")
        bulk = per_phase(p["bulk"], "bulk moduli of the phases")
        if any(v < 0 for v in rho.values()) or any(not v > 0 for v in bulk.values()):
            raise ValueError("densities: not negative (0: rigid); bulk moduli: positive")
        fluids = [k for k in present if rho[k] > 0]
        if not fluids:
            raise ValueError("densities of the phases: one fluid at least")
        a = {k: (1.0 / rho[k] if rho[k] > 0 else 0.0) for k in present}
        b = {k: 1.0 / bulk[k] for k in present}
        speed = float(np.sqrt(bulk[fluids[0]] / rho[fluids[0]]))
    frequencies = []
    from morphogen.homogenization.bloch import BandStructure

    for seg in range(len(corners) - 1):  # one segment at a time, for the progress
        ctx.progress(
            0.05 + 0.85 * seg / (len(corners) - 1), f"Bloch waves {corners[seg]}–{corners[seg + 1]}"
        )
        chunk = ks[(0 if seg == 0 else 1 + seg * points) : 1 + (seg + 1) * points]
        if light:
            part = electromagnetic_band_structure(image, eps, chunk, bands=bands, coarsen=coarsen)
        else:
            part = scalar_band_structure(image, a, b, chunk, bands=bands)
        frequencies.append(part.frequencies)
    result = BandStructure(ks, distance, np.vstack(frequencies), labels)
    length = float(lengths[0])
    scale = length / (2 * np.pi * speed)
    ctx.progress(0.92, "figures")
    fig = Figure(figsize=(5.6, 4.4), layout="constrained")
    ax = fig.subplots()
    result.plot(ax, scale=scale, ylabel="ω L / 2π c")
    ax.set_title("light" if light else f"sound (c of phase {fluids[0]})", fontsize=10)
    ctx.figure(fig, "bands", "band structure")
    gaps = result.gaps()
    rows = [
        {"bands": f"{k} – {k + 1}", "from": low * scale, "to": high * scale,
         "width (% of its middle)": 200.0 * (high - low) / (high + low)}
        for k, low, high in gaps
    ]  # fmt: skip
    if rows:
        ctx.table(rows, "gaps", "band gaps along the path (ω L / 2π c)")
    table = []
    for d, k, row in zip(distance, ks, result.frequencies, strict=True):
        entry = {"distance": float(d), "kx": float(k[0]), "ky": float(k[1]), "kz": float(k[2])}
        entry.update({f"band {i + 1}": float(v * scale) for i, v in enumerate(row)})
        table.append(entry)
    ctx.table(table, "bands", "the bands at the wave vectors (ω L / 2π c)")
    values = {
        "voxels": int(np.prod(shape)),
        "wave vectors": len(ks),
        "band gaps along the path": len(gaps),
        "highest frequency (ω L / 2π c)": float(result.frequencies.max() * scale),
    }
    if gaps:
        k, low, high = max(gaps, key=lambda g: (g[2] - g[1]) / (g[2] + g[1]))
        values["widest gap, above the band"] = int(k)
        values["widest gap, from (ω L / 2π c)"] = low * scale
        values["widest gap, to (ω L / 2π c)"] = high * scale
        values["widest gap (% of its middle)"] = 200.0 * (high - low) / (high + low)
    kind = "Light" if light else "Sound"
    return {"values": values, "title": f"{kind} in {item['title']}: band structure"}


ARRANGEMENTS = (
    ("both", "chains along the field and a cubic lattice"),
    ("chains", "chains along the field (cured in a field)"),
    ("cubic", "a cubic lattice (cured without a field)"),
)
#: The meshes of the cell of one sphere of radius 1: largest and least sizes, Hausdorff
FINENESS = {"coarse": (2.0, 0.4, 0.1), "fine": (1.25, 0.25, 0.05)}


def _mre_cell(arrangement: str, fraction: float, gap: float, fineness: str):
    """The tetrahedral mesh of the periodic cell of one sphere of radius 1: a lattice of
    chains along z (the spheres ``gap`` apart along them) or a cubic lattice."""
    from morphogen.domain import Domain
    from morphogen.mesh.conforming import conforming_mesh
    from morphogen.models import SphereChains

    volume = 4.0 / 3.0 * np.pi
    if arrangement == "cubic":
        size = (volume / fraction) ** (1.0 / 3.0) * np.ones(3)
        if size[0] < 2.0:
            raise ValueError("iron volume fraction: below π/6 = 0.52 on a cubic lattice")
    else:
        pitch = 2.0 + gap
        across = np.sqrt(volume / (fraction * pitch))
        if across < 2.0:
            raise ValueError(f"iron volume fraction: below {volume / (4.0 * pitch):.3f} in "
                             "chains of this gap")  # fmt: skip
        size = np.array([across, across, pitch])
    domain = Domain(size=tuple(float(s) for s in size), periodic=True)
    micro = SphereChains(radius=1.0, chains=1, gap=float(gap), min_gap=0.0).generate(domain, 1)
    largest, least, hausdorff = FINENESS[fineness]
    return conforming_mesh(micro, size=largest, min_size=least, hausdorff=hausdorff, order=2,
                           periodic=True)  # fmt: skip


@tool(
    "magnetorheological",
    "physics",
    "Magnetorheological elastomer",
    "Iron particles in an elastomer, in chains along the field (an elastomer cured in a "
    "field) or on a cubic lattice (cured without one), at the same volume fraction: the "
    "magnetization curve along the field, the magnetostriction of a free long rod along "
    "it and the stiffening of a film bonded between the plates of a rheometer — its "
    "shear modulus, its relative change (the magnetorheological effect) and the stress "
    "that pulls the plates together — at finite strains. The periodic cell of one sphere "
    "is meshed with curved 10-node elements, the displacement and the magnetic potential "
    "solved together (Newton's method on their saddle point); the iron saturates "
    "(Langevin), the elastomer is neo-Hookean. The chains magnetize more easily along "
    "the field and stiffen more in shear: their spheres, pulled together along it, resist "
    "being sheared apart.",
    [
        Field("arrangement", "choice", "both", choices=ARRANGEMENTS),
        Field("fraction", "float", 0.15, label="iron volume fraction"),
        Field(
            "gap",
            "float",
            0.25,
            label="gap in the chains",
            doc="between neighbours, over their radius",
        ),
        Field("shear", "float", 3.0e5, label="shear modulus of the elastomer", unit="Pa"),
        Field("poisson", "float", 0.49, label="Poisson's ratio of the elastomer"),
        Field("susceptibility", "float", 50.0, label="initial susceptibility of the iron"),
        Field(
            "saturation", "float", 1.6e6, label="saturation magnetization of the iron", unit="A/m"
        ),
        Field("young", "float", 2.0e11, label="Young's modulus of the iron", unit="Pa"),
        Field("field", "float", 4.0e5, label="highest applied field", unit="A/m"),
        Field("count", "int", 4, label="number of fields", doc="evenly up to the highest"),
        Field(
            "fineness", "choice", "coarse", choices=(("coarse", "coarse (fast)"), ("fine", "fine"))
        ),
    ],
    order=5,
    groups=(
        ("Microstructure", "arrangement"),
        ("Materials", "shear"),
        ("Fields and mesh", "field"),
    ),
    menu="Magnetism",
)
def magnetorheological(p: dict, ctx) -> dict:
    from matplotlib.figure import Figure

    from morphogen.homogenization import Material
    from morphogen.homogenization.magnetics import magnetization_curve
    from morphogen.homogenization.magnetoelastic import field_stiffening, magnetostriction

    fraction, gap = float(p["fraction"]), float(p["gap"])
    if not 0.0 < fraction < 0.5:
        raise ValueError("iron volume fraction: between 0 and 0.5")
    if not gap > 0.0:
        raise ValueError("gap in the chains: positive")
    shear, poisson = float(p["shear"]), float(p["poisson"])
    if not (shear > 0 and -1.0 < poisson < 0.5):
        raise ValueError("elastomer: a positive shear modulus, Poisson's ratio below 0.5")
    count, top = int(p["count"]), float(p["field"])
    if not (1 <= count <= 12 and top > 0):
        raise ValueError("fields: a positive highest field, from 1 to 12 of them")
    fields = top * np.arange(1, count + 1) / count
    materials = {
        0: Material(young=2.0 * shear * (1.0 + poisson), poisson=poisson,
                    hyperelasticity={"model": "neo_hookean"}),
        1: Material(young=float(p["young"]), poisson=0.29,
                    magnetization={"susceptibility": float(p["susceptibility"]),
                                   "saturation": float(p["saturation"])}),
    }  # fmt: skip
    names = ["chains", "cubic"] if p["arrangement"] == "both" else [p["arrangement"]]
    rows, curves, values = [], {}, {}
    for k, name in enumerate(names):
        base, end = k / len(names), (k + 1) / len(names)
        ctx.progress(base + 0.02, f"meshing the cell ({name})")
        mesh = _mre_cell(name, fraction, gap, p["fineness"])
        ctx.progress(base + 0.08 / len(names), f"magnetization curve ({name})")
        curve = magnetization_curve(mesh, materials, np.outer(fields, [0.0, 0.0, 1.0]))
        after = base + 0.6 / len(names)
        ctx.progress(base + 0.2 / len(names), f"magnetostriction ({name})", until=after)
        rod = magnetostriction(mesh, materials, fields, specimen="rod")
        ctx.progress(after, f"stiffening in the rheometer ({name})", until=end)
        stiff = field_stiffening(mesh, materials, fields, test="shear")
        curves[name] = (curve, rod, stiff)
        for i, h in enumerate(fields):
            rows.append({
                "arrangement": name,
                "applied field": float(h),
                "magnetization": float(curve.magnetizations[i, 2]),
                "strain along the field (rod)": float(rod.stretches[i, 2] - 1.0),
                "strain across the field (rod)": float(rod.stretches[i, 0] - 1.0),
                "shear modulus (rheometer)": float(stiff.modulus[i]),
                "relative change": float(stiff.relative[i]),
                "stress on the plates": float(stiff.path.cauchy[i, 2, 2]),
            })  # fmt: skip
        values[f"initial susceptibility ({name})"] = curve.susceptibility()
        values[f"shear modulus without a field ({name})"] = stiff.natural
        values[f"magnetorheological effect at the highest field ({name})"] = float(
            stiff.relative[-1])  # fmt: skip
        values[f"magnetostriction at the highest field ({name})"] = float(
            rod.stretches[-1, 2] - 1.0)  # fmt: skip
        values[f"nodes of the mesh ({name})"] = int(mesh.n_nodes)
    ctx.table(rows, "responses", "the responses of the elastomer to each applied field: its "
              "magnetization along the field, the strains of a free rod along it, the shear "
              "modulus of the film between the plates of a rheometer, its relative change "
              "and the stress that pulls the plates together")  # fmt: skip
    fig = Figure(figsize=(13.0, 3.6), layout="constrained")
    left, middle, right = fig.subplots(1, 3)
    for name, (curve, rod, stiff) in curves.items():
        style = "o-" if name == "chains" else "s--"
        h = np.concatenate([[0.0], fields]) / 1e3
        left.plot(h, np.concatenate([[0.0], curve.magnetizations[:, 2]]) / 1e3, style,
                  label=name)  # fmt: skip
        middle.plot(h, 1e3 * np.concatenate([[0.0], rod.stretches[:, 2] - 1.0]), style,
                    label=f"{name}, along")  # fmt: skip
        middle.plot(h, 1e3 * np.concatenate([[0.0], rod.stretches[:, 0] - 1.0]), style,
                    alpha=0.5, label=f"{name}, across")  # fmt: skip
        right.plot(h, 100.0 * np.concatenate([[0.0], stiff.relative]), style, label=name)
    left.set_xlabel("applied field (kA/m)")
    left.set_ylabel("magnetization (kA/m)")
    middle.set_xlabel("applied field (kA/m)")
    middle.set_ylabel("strain of the free rod (‰)")
    right.set_xlabel("applied field (kA/m)")
    right.set_ylabel("change of the shear modulus (%)")
    for ax in (left, middle, right):
        ax.grid(True, lw=0.4, alpha=0.5)
        ax.legend(frameon=False, fontsize=8)
    ctx.figure(fig, "responses", "the magnetization, the magnetostriction and the "
               "magnetorheological effect of the elastomer")  # fmt: skip
    return {"values": values, "title": "Magnetorheological elastomer"}


#: The ferromagnets of the tool of the domains: their saturation (A/m), exchange (J/m),
#: anisotropy (J/m³) and its law, and their magnetostriction (λ100, λ111; Cullity &
#: Graham 2009)
MAGNETS = {
    "ndfeb": (1.28e6, 7.7e-12, 4.3e6, "uniaxial", (0.0, 0.0)),
    "cobalt": (1.40e6, 3.0e-11, 4.5e5, "uniaxial", (0.0, 0.0)),
    "iron": (1.71e6, 2.1e-11, 4.8e4, "cubic", (20.7e-6, -21.2e-6)),
    "nickel": (4.9e5, 9.0e-12, -5.7e3, "cubic", (-45.9e-6, -24.3e-6)),
    "permalloy": (8.6e5, 1.3e-11, 0.0, "uniaxial", (0.0, 0.0)),
}
#: The elasticity (Young's modulus, Pa; Poisson's ratio) of the magnetostrictive magnets
#: of the tool of the domains, by which their domains interact
ELASTICITY = {"iron": (211e9, 0.29), "nickel": (200e9, 0.31)}
MAGNET_CHOICES = (
    ("ndfeb", "Nd2Fe14B: hard, uniaxial"),
    ("cobalt", "cobalt: uniaxial"),
    ("iron", "iron: soft, cubic, magnetostrictive"),
    ("nickel", "nickel: soft, cubic, magnetostrictive (λ < 0)"),
    ("permalloy", "permalloy: soft, no anisotropy, no magnetostriction"),
    ("custom", "the values below"),
)
SPECIMENS = (
    ("medium", "an infinite medium (or a long rod along the field)"),
    ("sphere", "a sphere (demagnetizing factors 1/3)"),
    ("film", "a thin film normal to z (its factor 1 along z)"),
)


#: The demagnetizing tensors of the specimens of the tool of the domains, and the axes
SHAPES = {"medium": None, "sphere": [1 / 3, 1 / 3, 1 / 3], "film": [0.0, 0.0, 1.0]}
DIRECTIONS = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def _domain_reversal(p: dict, ctx, magnet) -> dict:
    """The tool of the domains in time: the magnet saturated along the field (relaxed at
    the field ``field``), then the opposite field applied at once, followed by the
    Landau-Lifshitz-Gilbert equation over ``duration`` (at a ``temperature``, with the
    thermal field of Brown)."""
    from matplotlib.figure import Figure

    from morphogen.homogenization.magnetics import MU0
    from morphogen.homogenization.micromagnetics import Micromagnet, domain_colours

    top = float(p["field"]) / MU0
    duration = float(given(p, "duration", 0.5)) * 1e-9
    damping = float(given(p, "damping", 0.1))
    temperature = float(p.get("temperature") or 0.0)
    if not (top > 0 and 0.0 < duration <= 20e-9 and 0.0 < damping <= 2.0
            and temperature >= 0.0):  # fmt: skip
        raise ValueError("reversal: a positive field, a duration up to 20 ns, a damping in "
                         "(0, 2] and a temperature of zero or more")  # fmt: skip
    ctx.progress(0.05, "the voxels of the magnet")
    image, grains, orientations = _domain_cell(p)
    coupling = float(given(p, "coupling", 1.0)) if p["arrangement"] != "particles" else 1.0
    cell = Micromagnet(image, {1: magnet}, grains=grains, orientations=orientations,
                       coupling=coupling, demagnetizing=SHAPES[p["specimen"]])  # fmt: skip
    axis = np.asarray(DIRECTIONS[p["direction"]])
    ctx.progress(0.1, "the saturated domains")
    start, _ = cell.relax(cell.initial(tuple(axis)), top * axis, tol=1e-4, maxiter=20000)
    ctx.progress(0.3, "the reversal in time")
    try:
        run = cell.llg(start, -top * axis, duration, damping=damping, tol=1e-4, frames=25,
                       temperature=temperature, seed=int(p["seed"]),
                       max_steps=400000)  # fmt: skip
    except RuntimeError as exc:
        raise ValueError(f"reversal: {exc}; a shorter duration, coarser voxels or a "
                         "smaller cell") from None  # fmt: skip
    ms = float(cell.ms[cell.magnetic].mean()) * float(np.mean(cell.magnetic))
    along = run.means @ axis / ms
    crossed = np.flatnonzero(along[:-1] * along[1:] <= 0.0)
    values = {
        "M/Ms along the field at the end": float(along[-1]),
        "anisotropy field μ0HK (T)": magnet.anisotropy_field * MU0,
        "voxel (nm)": float(image.spacing[0]) * 1e9,
        "steps": len(run.times) - 1,
    }
    if crossed.size:
        values["time of the reversal (ps)"] = float(run.times[crossed[0] + 1]) * 1e12
    picked = list(range(0, len(run.times), max(1, len(run.times) // 200)))
    if picked[-1] != len(run.times) - 1:
        picked.append(len(run.times) - 1)  # (the end, always)
    rows = [{"time (ps)": float(run.times[k]) * 1e12, "M/Ms along the field": float(along[k])}
            for k in picked]  # fmt: skip
    ctx.table(rows, "reversal", "the magnetization along the field against the time")
    ctx.progress(0.9, "the figures")
    fig = Figure(figsize=(5.0, 3.6), layout="constrained")
    ax = fig.subplots()
    ax.plot(run.times * 1e9, along, lw=1.0)
    ax.axhline(0.0, color="0.6", lw=0.6)
    ax.set_xlabel("time (ns)")
    ax.set_ylabel("M / Ms along the field")
    ax.grid(True, lw=0.4, alpha=0.5)
    ctx.figure(fig, "reversal", "the magnetization along the field after the field is "
               "reversed")  # fmt: skip
    magnetic = np.asarray(image.data) == 1
    mid = image.shape[2] // 2
    count = len(run.states)
    picks = sorted({0, count // 4, count // 2, count - 1})
    fig = Figure(figsize=(3.0 * len(picks), 3.4), layout="constrained")
    for ax, k in zip(np.atleast_1d(fig.subplots(1, len(picks))), picks, strict=True):
        ax.imshow(np.transpose(domain_colours(run.states[k][:, :, mid], magnetic[:, :, mid]),
                               (1, 0, 2)), origin="lower", interpolation="nearest")  # fmt: skip
        ax.set_title(f"t = {run.frame_times[k] * 1e12:.0f} ps", fontsize=9)
        ax.set_axis_off()
    ctx.figure(fig, "domains", "the domains in the middle section normal to z as they "
               "reverse (hue: the direction in the plane; white up, black down)")  # fmt: skip
    frames = []
    for state in run.states:
        rgb = domain_colours(state[:, :, mid], magnetic[:, :, mid])
        big = np.kron(np.transpose(rgb, (1, 0, 2))[::-1], np.ones((8, 8, 1)))
        frames.append((255 * big).astype(np.uint8))
    ctx.video(frames, "domains", "the domains in time", fps=8, mode="loop",
              wanted=bool(p.get("video")))  # fmt: skip
    return {"values": values, "title": "Magnetic domains in time"}


def _domain_forc(p: dict, ctx, magnet) -> dict:
    """The tool of the domains along first-order reversal curves: from each field of the
    descending branch back up to the saturation, and their FORC diagram."""
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.figure import Figure

    from morphogen.homogenization.magnetics import MU0
    from morphogen.homogenization.micromagnetics import reversal_curves

    steps = int(p["steps"])
    top = float(p["field"]) / MU0
    if not (4 <= steps <= 30 and top > 0):
        raise ValueError("reversal curves: a positive highest field and 4 to 30 steps (the "
                         "curves take steps² / 2 relaxations)")  # fmt: skip
    ctx.progress(0.05, "the voxels of the magnet")
    image, grains, orientations = _domain_cell(p)
    coupling = float(given(p, "coupling", 1.0)) if p["arrangement"] != "particles" else 1.0
    ctx.progress(0.1, "the reversal curves")
    curves = reversal_curves(image, {1: magnet}, top, steps, direction=DIRECTIONS[p["direction"]],
                             grains=grains, orientations=orientations, coupling=coupling,
                             demagnetizing=SHAPES[p["specimen"]], tol=1e-4,
                             keep=False)  # fmt: skip
    hc, hu, rho = curves.distribution()
    peak = int(np.nanargmax(rho))
    values = {
        "coercive field of the peak μ0Hc (T)": float(hc.flat[peak]) * MU0,
        "interaction field of the peak μ0Hu (T)": float(hu.flat[peak]) * MU0,
        "irreversible share of the magnetization": float(np.nansum(rho)) * curves.step**2,
        "anisotropy field μ0HK (T)": magnet.anisotropy_field * MU0,
        "relaxations": len(curves.rows()),
    }
    rows = [{"μ0Hr (T)": r["reversal"] * MU0, "μ0H (T)": r["field"] * MU0,
             "M/Ms along the field": r["magnetization"]} for r in curves.rows()]  # fmt: skip
    ctx.table(rows, "curves", "the magnetization along the field on each reversal curve")
    ctx.progress(0.9, "the figures")
    fig = Figure(figsize=(9.6, 3.8), layout="constrained")
    left, right = fig.subplots(1, 2)
    h = curves.fields * MU0
    for k in range(1, len(h)):
        left.plot(h[k::-1], curves.magnetization[k, k::-1], lw=0.8,
                  color=_colour(k / len(h)))  # fmt: skip
    left.plot(h, curves.descending, "k-", lw=1.2)
    left.set_xlabel("applied field μ0H (T)")
    left.set_ylabel("M / Ms along the field")
    left.grid(True, lw=0.4, alpha=0.5)
    ok = np.isfinite(rho)
    scale = float(np.abs(rho[ok]).max()) or 1.0
    right.tricontourf(hc[ok] * MU0, hu[ok] * MU0, rho[ok] / scale, levels=16, cmap="RdBu_r",
                      norm=TwoSlopeNorm(0.0, -1.0, 1.0))  # fmt: skip
    right.set_xlabel("coercive field μ0Hc (T)")
    right.set_ylabel("interaction field μ0Hu (T)")
    ctx.figure(fig, "forc", "the first-order reversal curves (the descending branch in "
               "black) and their FORC diagram (ρ = −½ ∂²M/∂Ha∂Hr; red: irreversible "
               "switching)")  # fmt: skip
    return {"values": values, "title": "First-order reversal curves"}


def _colour(x: float):
    """A colour of viridis at ``x`` in [0, 1]."""
    from matplotlib import colormaps

    return colormaps["viridis"](float(x))


def _domain_cell(p: dict):
    """The voxels of the magnet of the tool of the domains, its grains and their
    orientations (none for particles)."""
    import morphogen as mg

    n = int(p["voxels"])
    if not 8 <= n <= 96:
        raise ValueError("voxels per edge: from 8 to 96")
    size = float(p["size"]) * 1e-9
    if not size > 0:
        raise ValueError("size of the cell: positive (nm)")
    domain = mg.Domain.cube(size, periodic=True)
    if p["arrangement"] == "workspace":
        item = p.get("source")
        if not item:
            raise ValueError("morphology: choose one of the workspace (its phase 1 the magnet)")
        micro = item["micro"]
        image = micro.voxelize(shape=n)
        image = type(image)(image.data, size / max(image.shape), periodic=True)
        grains = orientations = None
        if getattr(micro, "orientations", None) is not None and hasattr(micro, "labels"):
            grains = micro.labels(grid=micro.voxelize(shape=n).grid()).data
            orientations = micro.orientations
        return image, grains, orientations
    if p["arrangement"] == "grains":
        count = int(p["grains"])
        if not 1 <= count <= 200:
            raise ValueError("grains: from 1 to 200")
        model = mg.models.Voronoi(n_cells=count, crystal_orientations=True)
        micro = model.generate(domain, seed=int(p["seed"]))
        image = micro.voxelize(shape=n)
        labels = micro.labels(shape=n).data
        return image, labels, micro.orientations
    fraction = float(p["fraction"])
    if not 0.0 < fraction < 0.6:
        raise ValueError("volume fraction of the particles: between 0 and 0.6")
    radius = float(p["radius"]) * 1e-9
    model = mg.models.HardcoreSpheres(radius=radius, volume_fraction=fraction)
    micro = model.generate(domain, seed=int(p["seed"]))
    return micro.voxelize(shape=n), None, None


@tool(
    "magnetic_domains",
    "physics",
    "Magnetic domains",
    "The magnetic domains of a ferromagnetic microstructure and their evolution along a "
    "hysteresis loop, by micromagnetics on its voxels: the exchange (the Laplacian of the "
    "magnetization, between grains a share of it), the magnetocrystalline anisotropy of "
    "each grain along its orientation (uniaxial or cubic), the applied field and the "
    "demagnetizing field of the magnetization (FFT), of a specimen of a given shape. At "
    "each field the domains relax to a state of least energy (the damping of the "
    "Landau-Lifshitz-Gilbert equation, by steps of Barzilai and Borwein) from those of the "
    "field before: the loop, its coercive field and remanence, the domains at the "
    "remanence and the reversal, and their evolution along the loop. Grains of a "
    "polycrystal with random easy axes, magnetic particles in a nonmagnetic matrix, or a "
    "morphology of the workspace (its phase 1 the magnet). Or their evolution in time: "
    "saturated along the field, the domains under the opposite field applied at once, by "
    "the Landau-Lifshitz-Gilbert equation (their precession and their damping, at a "
    "temperature their thermal fluctuations): the magnetization along the field against "
    "the time, the domains as they reverse, and their video. Or first-order reversal "
    "curves: from each field of the descending branch back up to the saturation, and their "
    "FORC diagram (the switching of the parts of the magnet in coercive and interaction "
    "fields). A magnetostrictive magnet "
    "strains with its domains: the strain along the field along the loop (the butterfly), "
    "and a stress along the field turns its domains (the Villari effect).",
    [
        Field("arrangement", "choice", "grains", choices=(
            ("grains", "grains of a polycrystal, their easy axes at random"),
            ("particles", "magnetic particles in a nonmagnetic matrix"),
            ("workspace", "a morphology of the workspace (its phase 1 the magnet)"),
        )),
        Field("source", "item", label="morphology", when={"arrangement": ["workspace"]},
              none="none"),
        Field("grains", "int", 8, label="number of grains", when={"arrangement": ["grains"]}),
        Field("coupling", "float", 1.0, label="exchange between the grains",
              doc="a share of that inside a grain: 0 decouples them (a nonmagnetic boundary)",
              when={"arrangement": ["grains", "workspace"]}),
        Field("fraction", "float", 0.3, label="volume fraction of the particles",
              when={"arrangement": ["particles"]}),
        Field("radius", "float", 8.0, label="radius of the particles", unit="nm",
              when={"arrangement": ["particles"]}),
        Field("size", "float", 64.0, label="edge of the cell", unit="nm"),
        Field("voxels", "int", 24, label="voxels per edge",
              doc="finer than the exchange length of the magnet"),
        Field("magnet", "choice", "ndfeb", choices=MAGNET_CHOICES),
        Field("saturation", "float", 1.0e6, label="saturation magnetization", unit="A/m",
              when={"magnet": ["custom"]}),
        Field("exchange", "float", 1.0e-11, label="exchange stiffness", unit="J/m",
              when={"magnet": ["custom"]}),
        Field("anisotropy", "float", 1.0e5, label="anisotropy constant", unit="J/m^3",
              when={"magnet": ["custom"]}),
        Field("law", "choice", "uniaxial", choices=(("uniaxial", "uniaxial"),
                                                     ("cubic", "cubic")),
              when={"magnet": ["custom"]}),
        Field("lambda100", "float", 0.0, label="magnetostriction λ100", unit="ppm",
              doc="the strain along [100] of a crystal magnetized along it (cubic; for a "
                  "uniaxial magnet, isotropic: λs)", when={"magnet": ["custom"]}),
        Field("lambda111", "float", 0.0, label="magnetostriction λ111", unit="ppm",
              doc="along [111] magnetized along it (cubic)", when={"magnet": ["custom"]}),
        Field("evolution", "choice", "loop", choices=(
            ("loop", "a hysteresis loop: the domains at rest at each field"),
            ("reversal", "a reversal in time: saturated, then the opposite field at once"),
            ("forc", "first-order reversal curves and their FORC diagram"),
        )),
        Field("field", "float", 2.0, label="highest applied field μ0H", unit="T",
              doc="of the loop; of a reversal, the field opposite to the saturation"),
        Field("steps", "int", 16, label="steps from the highest field to its opposite",
              when={"evolution": ["loop", "forc"]}),
        Field("stress", "float", 0.0, label="uniaxial stress along the field", unit="MPa",
              doc="tension positive, on a magnetostrictive magnet: an anisotropy (3/2) λ σ "
                  "along the field, the Villari effect", when={"evolution": ["loop"]}),
        Field("interaction", "bool", False, label="the domains interact by their strains",
              doc="a magnetostrictive magnet: the stresses of the incompatibility of the free "
                  "strains of its domains (a homogeneous elasticity: that of iron or nickel, or "
                  "the Young's modulus below)", when={"evolution": ["loop"]}),
        Field("young", "float", 200.0, label="Young's modulus of the custom magnet", unit="GPa",
              when={"magnet": ["custom"]}),
        Field("duration", "float", 0.5, label="duration of the reversal", unit="ns",
              when={"evolution": ["reversal"]}),
        Field("damping", "float", 0.1, label="damping α", when={"evolution": ["reversal"]}),
        Field("temperature", "float", 0.0, label="temperature", unit="K",
              doc="0: no thermal fluctuations; above, Brown's thermal field (small steps)",
              when={"evolution": ["reversal"]}),
        Field("direction", "choice", "z", choices=(("x", "x"), ("y", "y"), ("z", "z"))),
        Field("specimen", "choice", "medium", choices=SPECIMENS),
        Field("seed", "int", 1),
        Field("video", "bool", False,
              doc="a video of the domains along the loop (the export makes it from its frames)"),
    ],
    order=6,
    groups=(("Microstructure", "arrangement"), ("Magnet", "magnet"),
            ("Loop or reversal", "evolution")),
    menu="Magnetism",
)  # fmt: skip
def magnetic_domains(p: dict, ctx) -> dict:
    from matplotlib.figure import Figure

    from morphogen.homogenization.magnetics import MU0
    from morphogen.homogenization.micromagnetics import (
        Ferromagnet,
        domain_colours,
        hysteresis,
        loop_fields,
    )

    if p["magnet"] == "custom":
        lam100 = 1e-6 * float(p.get("lambda100") or 0.0)
        lam111 = 1e-6 * float(p.get("lambda111") or 0.0) if p["law"] == "cubic" else lam100
        magnet = Ferromagnet(float(p["saturation"]), float(p["exchange"]),
                             float(p["anisotropy"]), p["law"], (lam100, lam111))  # fmt: skip
    else:
        magnet = Ferromagnet(*MAGNETS[p["magnet"]])
    if p.get("evolution", "loop") == "reversal":
        return _domain_reversal(p, ctx, magnet)
    if p.get("evolution") == "forc":
        return _domain_forc(p, ctx, magnet)
    steps = int(p["steps"])
    top = float(p["field"]) / MU0
    if not (2 <= steps <= 40 and top > 0):
        raise ValueError("loop: a positive highest field and 2 to 40 steps")
    ctx.progress(0.05, "the voxels of the magnet")
    image, grains, orientations = _domain_cell(p)
    h = float(image.spacing[0])
    if h > 2.0 * magnet.exchange_length:
        import warnings

        warnings.warn(f"voxels of {h * 1e9:.2g} nm, coarser than twice the exchange length "
                      f"of the magnet ({magnet.exchange_length * 1e9:.2g} nm): the walls are "
                      "not resolved", stacklevel=2)  # fmt: skip
    direction = np.asarray(DIRECTIONS[p["direction"]], dtype=float)
    fields = loop_fields(top, steps, direction)
    coupling = float(given(p, "coupling", 1.0)) if p["arrangement"] != "particles" else 1.0
    stress = 1e6 * float(p.get("stress") or 0.0) * np.outer(direction, direction)
    elasticity = None
    if p.get("interaction") and magnet.magnetostrictive:
        elasticity = ELASTICITY.get(p["magnet"]) or (1e9 * float(given(p, "young", 200.0)), 0.3)
    ctx.progress(0.1, "the hysteresis loop")
    # the states of the descending branch, and those of the loop back on small cells
    keep = range(len(fields)) if max(image.shape) <= 48 else range(steps + 1)
    loop = hysteresis(image, {1: magnet}, fields, grains=grains, orientations=orientations,
                      coupling=coupling, demagnetizing=SHAPES[p["specimen"]],
                      tol=1e-4, maxiter=20000, keep=list(keep), stress=stress,
                      elasticity=elasticity)  # fmt: skip
    strains = loop.magnetostriction
    rows = [{"μ0H (T)": float(b * MU0), "M/Ms along the field": float(m),
             "relaxation iterations": int(i)}
            for b, m, i in zip(loop.along, loop.magnetization, loop.iterations,
                               strict=True)]  # fmt: skip
    if strains is not None:
        for row, lam in zip(rows, strains, strict=True):
            row["strain along the field (ppm)"] = float(1e6 * lam)
    ctx.table(rows, "loop", "the magnetization along the field at each field of the loop")
    values = {
        "coercive field μ0Hc (T)": loop.coercivity * MU0,
        "remanence Mr/Ms": loop.remanence,
        "anisotropy field μ0HK (T)": magnet.anisotropy_field * MU0,
        "exchange length (nm)": magnet.exchange_length * 1e9,
        "voxel (nm)": h * 1e9,
    }
    if strains is not None:
        values["magnetostriction at the highest field (ppm)"] = float(1e6 * strains[0])
        values["magnetostriction at remanence (ppm)"] = 1e6 * loop.magnetostriction_remanence
        values["of a saturated polycrystal (ppm)"] = 1e6 * magnet.polycrystal_magnetostriction
    ctx.progress(0.9, "the figures")
    fig = Figure(figsize=(5.0 if strains is None else 9.6, 3.8), layout="constrained")
    axes = fig.subplots(1, 1 if strains is None else 2, squeeze=False)[0]
    ax = axes[0]
    ax.plot(loop.along * MU0, loop.magnetization, "o-", ms=3)
    ax.axhline(0.0, color="0.6", lw=0.6)
    ax.axvline(0.0, color="0.6", lw=0.6)
    ax.set_xlabel("applied field μ0H (T)")
    ax.set_ylabel("M / Ms along the field")
    ax.grid(True, lw=0.4, alpha=0.5)
    if strains is not None:  # the butterfly
        axes[1].plot(loop.along * MU0, 1e6 * strains, "o-", ms=3, color="C1")
        axes[1].axvline(0.0, color="0.6", lw=0.6)
        axes[1].set_xlabel("applied field μ0H (T)")
        axes[1].set_ylabel("strain along the field (ppm)")
        axes[1].grid(True, lw=0.4, alpha=0.5)
    ctx.figure(fig, "loop", "the hysteresis loop" + ("" if strains is None else
               " and the magnetostriction along it (the butterfly)"))  # fmt: skip
    magnetic = np.asarray(image.data) == 1
    mid = image.shape[2] // 2
    picks = {"saturated": 0, "remanence": steps // 2,
             "reversal": int(np.argmin(np.abs(loop.magnetization[: steps + 1])))}  # fmt: skip
    fig = Figure(figsize=(9.6, 3.4), layout="constrained")
    for ax, (name, k) in zip(fig.subplots(1, 3), picks.items(), strict=True):
        state = loop.states[loop.kept.index(k)]
        ax.imshow(np.transpose(domain_colours(state[:, :, mid], magnetic[:, :, mid]),
                               (1, 0, 2)), origin="lower", interpolation="nearest")  # fmt: skip
        ax.set_title(f"{name}: μ0H = {loop.along[k] * MU0:.2f} T", fontsize=9)
        ax.set_axis_off()
    ctx.figure(fig, "domains", "the domains in the middle section normal to z (hue: the "
               "direction in the plane; white up, black down)")  # fmt: skip
    frames = []
    for state in loop.states:
        rgb = domain_colours(state[:, :, mid], magnetic[:, :, mid])
        big = np.kron(np.transpose(rgb, (1, 0, 2))[::-1], np.ones((8, 8, 1)))
        frames.append((255 * big).astype(np.uint8))
    ctx.video(frames, "domains", "the domains along the loop", fps=6, mode="loop",
              wanted=bool(p.get("video")))  # fmt: skip
    return {"values": values, "title": "Magnetic domains"}
