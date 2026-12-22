"""Crystals: ``texture`` (orientations and their maps) and ``alloy`` (phases to grains)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import yaml

from morphogen._utils import to_jsonable

log = logging.getLogger("morphogen")


def _indices(text: str) -> tuple[int, ...]:
    """The indices of a family of planes written without spaces: 111, 10-10, 0001."""
    import re

    found = re.findall(r"-?\d", text.replace(" ", "").replace(",", ""))
    if not found or "".join(found) != text.replace(" ", "").replace(",", ""):
        raise argparse.ArgumentTypeError(
            f"expected Miller indices such as 111 or 10-10, got {text!r}"
        )
    return tuple(int(v) for v in found)


def _sample_direction(text: str) -> tuple[float, float, float]:
    """A direction of the sample: x, y, z or three numbers separated by commas."""
    named = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    if text.lower() in named:
        return named[text.lower()]
    try:
        values = tuple(float(v) for v in text.split(","))
    except ValueError:
        values = ()
    if len(values) != 3 or not any(values):
        raise argparse.ArgumentTypeError(f"expected x, y, z or three numbers a,b,c, got {text!r}")
    return values


def _fields_texture(args) -> int:
    """``morphogen texture`` on the fields of a loading path: the texture of the lattices
    of its crystals (a .vti or a .vtu file with their orientations)."""
    from morphogen import pipeline, texture

    euler, weights = pipeline.read_path_texture(args.map)
    family = {"m-3": "cubic", "6/m": "hexagonal"}.get(args.lattice, args.lattice)
    defaults = {"cubic": ((1, 0, 0), (1, 1, 0), (1, 1, 1)),
                "hexagonal": ((0, 0, 0, 1), (1, 0, -1, 0), (1, 0, -1, 1))}  # fmt: skip
    shown = [texture.pole_figure(euler, indices, family, weights=weights,
                                 halfwidth=args.halfwidth)
             for indices in args.poles or defaults[family]]  # fmt: skip
    inverse = texture.inverse_pole_figure(euler, args.direction, family, weights=weights,
                                          halfwidth=args.halfwidth)  # fmt: skip
    names = ["".join(str(int(v)) for v in f.indices) for f in shown]
    summary = {
        "file": str(args.map),
        "crystals": len(euler),
        "lattice": family,
        "pole_figures": {n: f.maximum for n, f in zip(names, shown, strict=True)},
        "inverse_pole_figure": inverse.maximum,
        "files": [],
    }
    if args.output:
        from morphogen.viz import figures
        from morphogen.viz.export import save_figure

        folder = Path(args.output)
        name = {(1.0, 0.0, 0.0): "x", (0.0, 1.0, 0.0): "y", (0.0, 0.0, 1.0): "z"}.get(
            tuple(args.direction), "d"
        )
        written = [
            save_figure(figures.pole_figures_figure(shown), folder / f"pole_figures.{args.format}"),
            save_figure(figures.inverse_pole_figure_figure(inverse),
                        folder / f"inverse_pole_figure_{name}.{args.format}"),
        ]  # fmt: skip
        summary["files"] = [str(p) for p in written]
    if args.json:
        print(json.dumps(to_jsonable(summary), indent=2))
        return 0
    print(f"{args.map}: the lattices of {len(euler)} crystals ({family})")
    maxima = ", ".join(f"{{{n}}} {f.maximum:.1f}" for n, f in zip(names, shown, strict=True))
    print(f"  pole figures, largest density in multiples of random: {maxima}")
    print(f"  inverse pole figure of the direction {tuple(args.direction)}: {inverse.maximum:.1f}")
    for path in summary["files"]:
        print(f"written: {path}")
    return 0


def alloy_options(p) -> None:
    p.description = (
        "An alloy (JSON or YAML: composition, grain size, phases with their roles, "
        "fractions, radii and elastic constants, the properties predicted; see "
        "morphogen.interop.alloys): its scales (the precipitates in the matrix, the grains), "
        "their configurations for morphogen run, and their effective elasticity by FFT."
    )
    p.add_argument("alloy", help="the alloy (.json, .yaml)")
    p.add_argument("--config", metavar="DIR", help="write the configuration of each scale here")
    p.add_argument("--homogenize", action="store_true", help="the effective elasticity by FFT")
    p.add_argument("--shape", type=int, default=32, help="voxels per edge (default 32)")
    p.add_argument("--seed", type=int, default=1, help="seed of the realizations (default 1)")
    p.add_argument("--json", help="write the results of --homogenize to this JSON file")
    p.set_defaults(func=cmd_alloy)


def cmd_alloy(args) -> int:
    """The scales of an alloy (morphogen.interop.alloys): their configurations, written
    for ``morphogen run``, and their effective elasticity."""
    from morphogen.interop import alloys

    alloy = alloys.read_alloy(args.alloy)
    scales = alloys.alloy_scales(alloy)
    print(f"{alloy.alloy}: {', '.join(s['name'] for s in scales)}")
    if args.config:
        folder = Path(args.config)
        folder.mkdir(parents=True, exist_ok=True)
        for s in scales:
            cfg = alloys.alloy_configuration(alloy, s["name"], shape=args.shape)
            path = folder / f"alloy_{s['name']}.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            print(f"written {path}")
    if args.homogenize:
        out = alloys.homogenize_alloy(alloy, shape=args.shape, seed=args.seed)
        for name, entry in out["scales"].items():
            shares = ", ".join(f"{k}: {v:.3f}" for k, v in entry["fractions"].items())
            print(f"{name}: E = {entry['young']:.6g}, nu = {entry['poisson']:.4f} ({shares})")
        if "predicted_young" in out:
            gap = 100 * out["departure"]
            print(f"predicted E = {out['predicted_young']:.6g}: departure {gap:+.2f} %")
        if args.json:
            Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


def texture_options(p) -> None:
    p.add_argument(
        "map",
        help="orientation map: an .ang (EDAX/TSL) or a .ctf (Oxford/HKL) file; or the "
        "fields of a loading path with the orientations of the lattices (.vti, .vtu)",
    )
    p.add_argument(
        "--lattice",
        default="cubic",
        choices=("cubic", "hexagonal"),
        help="lattice of the crystals of the fields of a path (a map gives its own)",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=5.0,
        help="disorientation (degrees) below which two neighbouring points are in one grain",
    )
    p.add_argument(
        "--min-size",
        type=int,
        default=5,
        help="points: smaller grains are given to their neighbours",
    )
    p.add_argument(
        "--axes",
        choices=("map", "file"),
        default="map",
        help="map: the orientations brought into the axes of the image of the map (x to "
        "the right, y upwards, z towards the viewer); file: as the file gives them",
    )
    p.add_argument(
        "--setting",
        type=int,
        choices=(1, 2, 3, 4),
        default=1,
        help="axes of the orientations of an .ang file: their first axis down the image "
        "(1, the usual setting), up (2), to the right (3) or to the left (4)",
    )
    p.add_argument(
        "--poles",
        nargs="+",
        type=_indices,
        metavar="HKL",
        help="families of planes of the pole figures: 100 110 111 (cubic), 0001 10-10 "
        "10-11 (hexagonal) by default",
    )
    p.add_argument(
        "--direction",
        type=_sample_direction,
        default=(0.0, 0.0, 1.0),
        help="direction of the sample of the inverse pole figure and of the colours of "
        "the map: x, y, z (default) or a,b,c",
    )
    p.add_argument(
        "--halfwidth",
        type=float,
        default=10.0,
        help="half-width (degrees) of the kernel that spreads each pole",
    )
    p.add_argument(
        "-o",
        "--output",
        help="folder for the tables (grains.csv, boundaries.csv), the map in the colours "
        "of its orientations and, with matplotlib, the figures",
    )
    p.add_argument(
        "--format",
        default="png",
        choices=("png", "svg", "pdf"),
        help="format of the figures",
    )
    p.add_argument(
        "--convert",
        metavar="FILE",
        help="also write the map as this .ang or .ctf file (the other format, other axes)",
    )
    p.add_argument(
        "--clean",
        action="store_true",
        help="with --convert: write the map of the grains (each point with the mean "
        "orientation of its grain, the points that were not indexed filled)",
    )
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_texture)


def cmd_texture(args) -> int:
    """The grains and the texture of an orientation map (an .ang or a .ctf file), or the
    texture of the lattices of the fields of a loading path (.vti, .vtu)."""
    from morphogen import io
    from morphogen.io import ebsd as maps
    from morphogen.viz.png import encode_png, upscale

    if Path(args.map).suffix.lower() in (".vti", ".vtu"):
        return _fields_texture(args)
    measured = maps.read_ebsd(args.map, axes=args.axes, setting=args.setting)
    grains = measured.grains(args.threshold, min_size=args.min_size)
    ny, nx = measured.shape
    summary = {
        "file": str(args.map),
        "points": [nx, ny],
        "step": list(measured.step),
        "size": list(measured.size),
        "indexed": float(measured.indexed.mean()),
        "threshold": args.threshold,
        "min_size": args.min_size,
        **grains.summary(poles=args.poles, halfwidth=args.halfwidth),
    }
    written = []
    if args.output:
        folder = Path(args.output)
        folder.mkdir(parents=True, exist_ok=True)
        written.append(io.write_table(folder / "grains.csv", grains.table()))
        pairs, lengths, angles = grains.boundaries()
        boundaries = {"grain_a": pairs[:, 0], "grain_b": pairs[:, 1], "length": lengths,
                      "disorientation": angles}  # fmt: skip
        written.append(io.write_table(folder / "boundaries.csv", boundaries))
        name = {(1.0, 0.0, 0.0): "x", (0.0, 1.0, 0.0): "y", (0.0, 0.0, 1.0): "z"}.get(
            tuple(args.direction), "d"
        )
        colours = np.rint(255.0 * measured.colours(args.direction)).astype(np.uint8)
        target = folder / f"map_ipf_{name}.png"
        target.write_bytes(encode_png(upscale(colours, max(1, 512 // max(nx, ny)))))
        written.append(target)
        written += _texture_figures(folder, measured, grains, args, name)
    if args.convert:
        cleaned = measured
        if args.clean:  # the map of the grains: their mean orientations at every point
            cleaned = maps.EBSDMap.from_grains(grains.labels, grains.orientations, grains.step,
                                               phase=grains.phase, phases=grains.phases,
                                               unit=grains.unit)  # fmt: skip
        written.append(maps.write_ebsd(args.convert, cleaned, axes=args.axes, setting=args.setting))
    summary["files"] = [str(p) for p in written]
    if args.json:
        print(json.dumps(to_jsonable(summary), indent=2))
        return 0
    print(f"{args.map}: {nx} x {ny} points every {measured.step[0]:g} x {measured.step[1]:g} "
          f"{measured.unit}, {100.0 * summary['indexed']:.1f} % indexed")  # fmt: skip
    print(f"grains (neighbouring points less than {args.threshold:g} degrees apart, "
          f"{args.min_size} points at least): {grains.count}")  # fmt: skip
    for entry in summary["phases"]:
        print(f"  {entry['name']} ({entry['lattice']}): {entry['grains']} grains, "
              f"{100.0 * entry['area_fraction']:.1f} % of the area")  # fmt: skip
        print(f"    mean diameter {entry['mean_diameter']:.3g} {measured.unit} "
              f"({entry['mean_diameter_by_area']:.3g} by area), spread inside the grains "
              f"{entry['mean_spread']:.2f} degrees")  # fmt: skip
        if "mean_disorientation" in entry:
            random = " (40.7 for crystals at random)" if entry["lattice"] == "cubic" else ""
            print(f"    {entry['boundaries']} boundaries, mean disorientation "
                  f"{entry['mean_disorientation']:.1f} degrees{random}")  # fmt: skip
        if entry.get("pole_figures"):
            maxima = ", ".join(f"{{{k}}} {v:.1f}" for k, v in entry["pole_figures"].items())
            print(f"    pole figures, largest density in multiples of random: {maxima}")
    for path in written:
        print(f"written: {path}")
    return 0


def _texture_figures(folder: Path, measured, grains, args, name: str) -> list[Path]:
    """The figures of ``morphogen texture`` (matplotlib): the map with its boundaries,
    the pole figures and the inverse pole figure of each cubic or hexagonal phase, the
    disorientations of the boundaries."""
    from morphogen import texture

    try:
        from morphogen.viz import figures
        from morphogen.viz.export import save_figure

        figures._figure()
    except ImportError:
        log.warning("no figures without matplotlib: pip install 'morphogen[plot]'")
        return []
    written = []

    def save(fig, stem: str) -> None:
        written.append(save_figure(fig, folder / f"{stem}.{args.format}"))

    save(figures.ipf_map_figure(measured, args.direction, grains=grains), f"map_ipf_{name}_grains")
    defaults = {"cubic": ((1, 0, 0), (1, 1, 0), (1, 1, 1)),
                "hexagonal": ((0, 0, 0, 1), (1, 0, -1, 0), (1, 0, -1, 1))}  # fmt: skip
    pairs, lengths, angles = grains.boundaries()
    for k, phase in enumerate(grains.phases, start=1):
        of = grains.phase == k
        if not of.any():
            continue
        suffix = f"_phase{k}" if len(grains.phases) > 1 else ""
        lattice = grains.lattice(k)
        family = {"m-3": "cubic", "6/m": "hexagonal"}.get(lattice, lattice)
        if family in defaults:
            ratio = phase.c_over_a if family == "hexagonal" else None
            shown = [texture.pole_figure(grains.orientations[of], indices, family,
                                         weights=grains.areas[of], halfwidth=args.halfwidth,
                                         c_over_a=ratio)
                     for indices in args.poles or defaults[family]]  # fmt: skip
            save(figures.pole_figures_figure(shown, title=phase.name or None),
                 f"pole_figures{suffix}")  # fmt: skip
            inverse = texture.inverse_pole_figure(grains.orientations[of], args.direction, family,
                                                  weights=grains.areas[of],
                                                  halfwidth=args.halfwidth)  # fmt: skip
            points = texture.inverse_poles(grains.orientations[of], args.direction, family)
            save(figures.inverse_pole_figure_figure(inverse, points=points),
                 f"inverse_pole_figure_{name}{suffix}")  # fmt: skip
        between = of[pairs[:, 0]] if len(pairs) else np.zeros(0, dtype=bool)
        if between.any():
            save(figures.disorientation_figure(angles[between], lengths[between], lattice=lattice),
                 f"disorientations{suffix}")  # fmt: skip
    return written
