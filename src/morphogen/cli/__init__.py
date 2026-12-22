"""The command line: ``morphogen <command>`` (see ``morphogen --help``).

Each module holds a few commands: for each, ``<command>_options`` adds its options to its
parser and ``cmd_<command>`` runs it. A new command comes with its line in :data:`COMMANDS`
and its name in :data:`morphogen.architecture.STAGES` (the stages of ``morphogen --help``);
the options of the materials, of the loadings and of a sample that several commands share
are declared in :mod:`morphogen.cli.samples`. The modules import what computes in the
functions that use it: ``morphogen --help`` and ``morphogen --version`` load no solver.
"""

from __future__ import annotations

import argparse
import codecs
import errno
import io
import logging
import os
import sys

from morphogen._version import __version__
from morphogen.cli import (
    about,
    amitex,
    applications,
    bands,
    behaviours,
    benchmark,
    cad,
    calculix,
    catalog,
    code_aster,
    contact,
    design,
    directional,
    homogenize,
    kirigami,
    measures,
    networks,
    openfoam,
    opensg,
    percolation,
    periodic,
    printability,
    radioss,
    results,
    runs,
    textures,
    views,
)

#: The commands: what adds the options of each to its parser, and what it does
COMMANDS = {
    "run": (runs.run_options, "generate realizations or run an RVE study from a config file"),
    "amitex": (
        amitex.amitex_options,
        "runs of AMITEX_FFTP on an image (export), and their results (read)",
    ),
    "code-aster": (
        code_aster.code_aster_options,
        "studies of Code_Aster of the apparent properties of a conforming mesh (export), "
        "their runs (run: run_aster, or MORPHOGEN_RUN_ASTER) and their results (read)",
    ),
    "opensg": (
        opensg.opensg_options,
        "structure genomes of OpenSG of a mesh and its materials (export): the law of a "
        "solid, a plate or a beam; their runs (run: opensg on the PATH, or MORPHOGEN_OPENSG) "
        "and their results (read)",
    ),
    "openfoam": (
        openfoam.openfoam_options,
        "cases of OpenFOAM of an image or a conforming mesh (export): the flow through the "
        "pores or the diffusion through a phase, their runs (run: OpenFOAM's environment, or "
        "MORPHOGEN_OPENFOAM naming its etc/bashrc) and their results (read); Forchheimer's law "
        "of the pores from periodic flows at finite Reynolds numbers (forchheimer)",
    ),
    "mfront": (
        behaviours.mfront_options,
        "MFront sources of the materials (von Mises, porous plasticity, "
        "crystals, learned laws; in finite strains, elasticity too)",
    ),
    "db": (results.db_options, "database of the configurations tested and their results (SQLite)"),
    "ashby": (results.ashby_options, "Ashby chart of the records of a database"),
    "merge": (runs.merge_options, "gather the results of the tasks of a split run"),
    "status": (runs.status_options, "realizations done and missing in a run directory"),
    "submit": (
        runs.submit_options,
        "job array of a configuration on a cluster (SLURM, PBS, Torque, SGE, OAR, LSF)",
    ),
    "fit": (results.fit_options, "RVE scaling-law fit of results tables (morphoGen or external)"),
    "homogenize": (
        homogenize.homogenize_options,
        "apparent elastic and thermal properties of a sample: finite elements on a "
        "conforming mesh, or FFT on a voxel image",
    ),
    "periodic": (
        periodic.periodic_options,
        "the periodic element of the mesh of one cell of any shape (a box, the cell of "
        "an oblique lattice, whole grains): its effective law, loadings in strain and stress, "
        "couplings, loading paths, and the links of its nodes",
    ),
    "compress": (
        contact.compress_options,
        "compression of a sample between two rigid platens, its walls free to close on "
        "themselves (contact and friction): nominal stress against nominal strain",
    ),
    "indent": (
        contact.indent_options,
        "indentation of the upper face of a sample by a rigid sphere or cone: force against "
        "depth, area of the contact, and the modulus that the force reads",
    ),
    "bands": (
        bands.bands_options,
        "band structure of the Bloch waves of a periodic cell: elastic waves, the "
        "scalar waves of sonic and planar photonic crystals, or light in a "
        "three-dimensional photonic crystal, and their band gaps",
    ),
    "alloy": (
        textures.alloy_options,
        "the scales of an alloy (its phases from a tool of alloy design) as microstructures",
    ),
    "analyze": (
        measures.analyze_options,
        "morphological measurements on a voxel image, or on the implicit geometry of a "
        "realization (a geometry .json: exact_* measures, beside the theory of its model)",
    ),
    "identify": (
        measures.identify_options,
        "the morphological model of an image or a volume: candidate models fitted to "
        "its measures, simulated on its voxels and ranked",
    ),
    "texture": (
        textures.texture_options,
        "grains and texture of an orientation map (EBSD): pole figures, inverse pole "
        "figure, disorientations of the boundaries; texture of the lattices of the fields "
        "of a loading path",
    ),
    "percolation": (
        percolation.percolation_options,
        "percolation threshold of the model of a configuration against a parameter",
    ),
    "frame-stiffness": (
        networks.frame_stiffness_options,
        "stiffness of the frame of beams of a fibre network, open foam or random lattice "
        "(a realization of delaunay_network, open_foam or random_lattice)",
    ),
    "printability": (
        printability.printability_options,
        "printability of a part by an additive manufacturing process: its checks, the "
        "part made printable, its surface or beams as STL or 3MF, its toolpath as 3MF",
    ),
    "fit-rule": (
        design.fit_rule_options,
        "find a cellular-automaton rule whose structures match the morphology of an "
        "image (volume fraction, interface density, correlation function)",
    ),
    "optimize": (
        design.optimize_options,
        "topology optimization of a periodic cell (inverse homogenization, FFT solver; "
        "or the fracture design of a cell of the plane)",
    ),
    "laser": (
        applications.laser_options,
        "architectured sheets by localized laser treatment: treatment, tensile test and "
        "optimization of the laser path",
    ),
    "lattice": (
        applications.lattice_options,
        "lattice structures of struts: frames of beams with stiffened joints, their "
        "decomposition into cells, the optimization of their radii",
    ),
    "kirigami": (
        kirigami.kirigami_options,
        "kirigami written in one line (KiriSMILES): a string checked, its canonical form "
        "and geometry key, the designs of the corpus, its mesh, its cut files (SVG, DXF, STL) "
        "and back, its stretching simulated",
    ),
    "learn": (
        behaviours.learn_options,
        "learn a behaviour from data: random paths, a network trained, evaluated, saved",
    ),
    "view": (
        views.view_options,
        "figures of a microstructure (sections, tiling, 3D surface, history) or "
        "animation of its formation",
    ),
    "export": (
        views.export_options,
        "convert an image, a mesh, a geometry or a table to another format, a figure or "
        "a video (mp4, gif)",
    ),
    "behaviour": (
        behaviours.behaviour_options,
        "behaviours assembled from bricks: describe, simulate tests, identify the "
        "parameters (fit) or the bricks (discover) on data, export",
    ),
    "zmat": (
        behaviours.zmat_options,
        "read a material file of Z-mat (Z-set): its translation to morphoGen, or the "
        "coverage of Z-mat's library",
    ),
    "structure": (
        applications.structure_options,
        "static analysis of a part read from its CAD file (STEP, IGES, BREP, meshes, "
        "CATIA and SolidWorks files) with the homogenized behaviour of an architecture",
    ),
    "verify": (
        applications.verify_options,
        "the analysis of parts checked on benchmarks of published reference values "
        "(NAFEMS LE1 and LE10, Cook's membrane; NAFEMS LE11 and T1 in thermal stresses, T3 "
        "and T4 in conduction, the thermal stresses of a hollow sphere): each value against "
        "its reference, or its convergence as the mesh is refined",
    ),
    "calculix": (
        calculix.calculix_options,
        "an input deck run by CalculiX (.inp: ccx on the PATH, or MORPHOGEN_CCX) or its "
        "results (.frd), turned into the files of ParaView (.vtu, .pvd) with the script of "
        "ParaView that draws the deformed part coloured by a stress and animates it",
    ),
    "benchmark": (
        benchmark.benchmark_options,
        "the benchmarks that compare codes on the apparent properties of periodic "
        "cells: their list and protocols (list, show), their inputs for any code "
        "(inputs), the results file to fill in (template), morphoGen's results (solve), a "
        "results file against the references (check), several side by side (compare)",
    ),
    "cad": (
        cad.cad_options,
        "CAD files and programs: the envelope of a part (info), its STEP file exported "
        "by CATIA or SolidWorks (convert), its tetrahedral mesh (mesh), the part filled with "
        "an architecture (fill); the add-in of Autodesk Fusion and the script of Rhino "
        "(install fusion|rhino) and the requests they write (run REQUEST.json)",
    ),
    "hops": (
        about.hops_options,
        "morphoGen's components of Grasshopper served through Hops (model, tpms, lattice, "
        "infill, strand, printability at http://HOST:PORT/morphogen/<name>; needs "
        "'morphogen[rhino]')",
    ),
    "gui": (about.gui_options, "graphical interface in the web browser (local server)"),
    "desktop": (
        about.desktop_options,
        "the graphical interface as a stand-alone application, in a window of its own "
        "(pip install 'morphogen[desktop]')",
    ),
    "radioss": (
        radioss.radioss_options,
        "explicit dynamics with OpenRadioss: its installation, the inputs of a morphology "
        "(crushing, tension, shear, impact), their runs and their results",
    ),
    "models": (catalog.models_options, "list the models or describe one"),
    "materials": (
        catalog.materials_options,
        "the library of materials: its materials and their values, a material's values "
        "and sources, a block of materials for a configuration, an Ashby chart",
    ),
    "directional": (
        directional.directional_options,
        "a property in every direction: the elastic moduli, Poisson's ratio, wave "
        "speeds, second- and third-order tensors; their extremes and directions, surfaces "
        "and polar sections",
    ),
    "template": (catalog.template_options, "print an example configuration"),
    "info": (about.info_options, "versions and settings"),
    "doctor": (
        about.doctor_options,
        "the programs and Python packages that morphoGen uses when they are installed: "
        "those found, where and their versions, how to install the others",
    ),
    "map": (
        about.map_options,
        "the map of morphoGen: its layers and packages, the modules of a package by "
        "theme, the stages of a study and their commands",
    ),
}


class _Several(argparse.Action):
    """An option that takes several values and may be repeated: each use adds its values to
    those of the uses before it, the first replaces the default."""

    def __call__(self, parser, namespace, values, option_string=None):
        given = getattr(namespace, self.dest, None)
        setattr(namespace, self.dest, values if given is self.default else [*given, *values])


class _Parser(argparse.ArgumentParser):
    """The parser of ``morphogen`` and of its commands: ``--phases 1 --phases 2`` is
    ``--phases 1 2`` (argparse keeps the last use and says nothing). An option whose values
    make one thing, the width and the height of an image, says ``action="store"``."""

    def add_argument(self, *names, **options):
        if options.get("nargs") in ("+", "*") and names[0].startswith("-"):
            options.setdefault("action", _Several)
        return super().add_argument(*names, **options)


def build_parser(command: str | None = None) -> argparse.ArgumentParser:
    """The parser of ``morphogen``: all its commands, with their options, or those of
    ``command`` alone (the options of some commands list what the solvers offer, which
    takes a second to load: a run needs only its own)."""
    parser = _Parser(
        prog="morphogen",
        description="Morphological modelling and generation of virtual microstructures.",
    )
    parser.add_argument("--version", action="version", version=f"morphogen {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="print progress")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (options, text) in COMMANDS.items():
        p = sub.add_parser(name, help=text)
        if command is None or command == name:
            options(p)
    _commands_by_stage(parser, sub)
    return parser


def _commands_by_stage(parser: argparse.ArgumentParser, sub) -> None:
    """``morphogen --help`` lists the commands by stage of a study
    (:data:`morphogen.architecture.STAGES`) instead of one long list."""
    import shutil
    import textwrap

    from morphogen.architecture import STAGES

    helps = {a.dest: a.help or "" for a in sub._choices_actions}
    width = max(min(shutil.get_terminal_size((100, 20)).columns, 110), 60)
    lines = ["commands, by stage of a study ('morphogen <command> --help' for each one):"]
    for stage in STAGES:
        lines.append("")
        lines.append(f"{stage.title}:")
        for name in stage.commands:
            text = textwrap.wrap(helps.get(name, ""), width - 22) or [""]
            lines.append(f"  {name:18s}{text[0]}")
            lines.extend(f"{'':20s}{rest}" for rest in text[1:])
    listed = {c for stage in STAGES for c in stage.commands}
    others = [name for name in helps if name not in listed]
    if others:  # a command not yet in the map
        lines += ["", "Other commands:"] + [f"  {n:18s}{helps[n]}" for n in others]
    lines += ["", "morphogen map: the layers and packages of the library; morphogen map <package>:"
              " its modules."]  # fmt: skip
    parser.epilog = "\n".join(lines)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    sub.metavar = "<command>"
    sub.help = "the command to run (below)"
    sub._choices_actions.clear()  # listed by stage in the epilog


def main(argv=None) -> int:
    """Run a command; its exit code, 2 for a wrong input."""
    _print_what_the_output_can()
    argv = sys.argv[1:] if argv is None else [str(a) for a in argv]
    command = next((a for a in argv if not a.startswith("-")), "")  # the first argument
    args = build_parser(command).parse_args(argv)

    import numpy as np
    import yaml

    from morphogen import settings
    from morphogen._platform import full_speed

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s"
    )
    if getattr(args, "threads", None):
        settings.set_num_threads(args.threads)
    full_speed()  # Windows: the long runs kept off the efficiency cores (EcoQoS)
    np.seterr(all="ignore")
    try:
        code = int(args.func(args) or 0)
        if not getattr(sys.stdout, "closed", True):  # (None: a program without a console)
            sys.stdout.flush()
        return code
    except (ValueError, OSError, RuntimeError, ImportError, KeyError, yaml.YAMLError) as exc:
        broken = isinstance(exc, OSError) and exc.errno in (errno.EPIPE, errno.EINVAL)  # (Windows)
        if broken and exc.filename is None and _reader_gone():  # (morphogen models | head)
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
            return 128 + 13  # as a command that the signal of a closed pipe stops
        if isinstance(exc, BrokenPipeError):  # that of a process of the run
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _print_what_the_output_can() -> None:
    """A sign that the output has no code for is printed ``?``. Windows gives to a file or to a
    pipe a code page of 256 signs, without σ nor ∨: ``morphogen models > models.txt`` stopped
    at the first one. (Its handler of errors is ``surrogateescape``, ``strict`` elsewhere;
    another one is a choice of the user.)"""
    out = sys.stdout
    if isinstance(out, io.TextIOWrapper) and codecs.lookup(out.encoding).name != "utf-8":
        if out.errors in ("strict", "surrogateescape"):
            out.reconfigure(errors="replace")


def _reader_gone() -> bool:
    """Whether the program that reads the output has what it wants, and has stopped: nothing
    can be written to it."""
    try:
        print(flush=True)
    except OSError:
        return True
    return False
