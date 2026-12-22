"""The program itself: ``info``, ``doctor``, ``map``, and its other front ends."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def hops_options(p) -> None:
    p.add_argument("--host", default="127.0.0.1", help="the address served (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=5000, help="the port (default 5000, Hops')")
    p.set_defaults(func=cmd_hops)


def cmd_hops(args) -> int:
    """morphoGen's components of Grasshopper served through Hops."""
    from morphogen.interop.grasshopper import serve

    serve(args.host, args.port)
    return 0


def gui_options(p) -> None:
    p.add_argument("--port", type=int, default=8765, help="port of the local server")
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")
    p.set_defaults(func=cmd_gui)


def cmd_gui(args) -> int:
    """Graphical interface in the web browser."""
    from morphogen.gui import serve

    serve(args.port, open_browser=not args.no_browser)
    return 0


def desktop_options(p) -> None:
    p.add_argument(
        "--session", help="folder of the files of the session (default: a temporary one)"
    )
    p.add_argument("--debug", action="store_true", help="the developer tools of the page")
    p.add_argument(
        "--browser",
        action="store_true",
        help="in the web browser rather than a window (as morphogen gui)",
    )
    p.set_defaults(func=cmd_desktop)


def cmd_desktop(args) -> int:
    """The graphical interface in a window of its own (the stand-alone application)."""
    from morphogen.gui.desktop import run

    return run(session_dir=args.session, debug=args.debug, browser=args.browser)


def info_options(p) -> None:
    p.set_defaults(func=cmd_info)


def cmd_info(args) -> int:
    import numba

    from morphogen import gpu, pipeline
    from morphogen.homogenization import mfront
    from morphogen.mesh.conforming import mmg_executable
    from morphogen.models.base import list_models

    for key, value in pipeline.versions().items():
        print(f"{key:>10s}: {value}")
    try:
        mmg = mmg_executable()
    except (ImportError, FileNotFoundError) as exc:
        mmg = f"not found ({exc})"
    print(f"{'mmg3d':>10s}: {mmg}")
    from morphogen.dynamics import find_openradioss

    try:
        radioss = find_openradioss()
        radioss = f"{radioss.root}" + (f" ({radioss.version})" if radioss.version else "")
    except FileNotFoundError:
        radioss = "not found (morphogen radioss install)"
    print(f"{'openradioss':>10s}: {radioss}")
    print(f"{'threads':>10s}: {numba.get_num_threads()}")
    device = gpu.info()
    if device["gpu"] is None:
        print(f"{'gpu':>10s}: not available ({device['reason']})")
    else:
        print(f"{'gpu':>10s}: {device['gpu']} ({device['memory_gb']} GB, CuPy {device['cupy']})")
    behaviours = mfront.info()
    if not behaviours["mgis"]:
        print(f"{'mfront':>10s}: not available ({behaviours['reason']})")
    elif behaviours["mfront"] is None:
        print(f"{'mfront':>10s}: MGIS without the mfront generator (compiled libraries only)")
    else:
        mode = behaviours["compatibility_mode"]
        mode = f"; compiled in the compatibility mode {mode}" if mode else ""
        print(f"{'mfront':>10s}: TFEL {behaviours['tfel']} and MGIS ({behaviours['mfront']}){mode}")
    print(f"{'rhino':>10s}: {_rhino_info()}")
    print(f"{'models':>10s}: {', '.join(list_models())}")
    print(
        f"{'programs':>10s}: morphogen doctor (the programs and packages found, how to "
        "install the others)"
    )
    return 0


def doctor_options(p) -> None:
    p.add_argument("names", nargs="*", help="only these (calculix, gmsh, mfront...); the exit "
                   "status is then 1 when one of them is missing")  # fmt: skip
    p.add_argument("--quick", action="store_true", help="look for them without running the "
                   "programs or importing the packages: no versions of the programs, and a "
                   "package that does not load is not seen")  # fmt: skip
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_doctor)


def cmd_doctor(args) -> int:
    import shutil

    from morphogen import doctor, pipeline

    try:
        findings = doctor.check(args.names or None, run=not args.quick)
    except KeyError as exc:
        print(f"error: {exc.args[0]}", file=sys.stderr)
        return 2
    if args.json:
        out = {"versions": pipeline.versions(), "items": [f.as_dict() for f in findings]}
        print(json.dumps(out, indent=2))
    else:
        width = max(min(shutil.get_terminal_size((100, 20)).columns, 110), 60)
        text = doctor.report(findings, width=width)
        encoding = sys.stdout.encoding or "utf-8"  # a path that the console cannot show
        sys.stdout.write(text.encode(encoding, "replace").decode(encoding))
    return 1 if args.names and not all(f.found for f in findings) else 0


def _rhino_info() -> str:
    """The versions of rhino3dm and ghhops-server (Rhino files, Grasshopper), or how to
    install them."""
    from importlib.metadata import PackageNotFoundError, version

    found = []
    for name in ("rhino3dm", "ghhops-server"):
        try:
            found.append(f"{name} {version(name)}")
        except PackageNotFoundError:
            pass
    return ", ".join(found) or 'not installed (pip install "morphogen[rhino]")'


def map_options(p) -> None:
    p.add_argument("package", nargs="?", help="a package whose modules are listed "
                   "(homogenization, behaviours...)")  # fmt: skip
    p.add_argument("--stages", action="store_true", help="the stages of a study, their commands")
    p.add_argument("--markdown", action="store_true", help="Markdown output")
    p.set_defaults(func=cmd_map)


def cmd_map(args) -> int:
    """The map of morphoGen (:mod:`morphogen.architecture`)."""
    from morphogen import architecture

    if args.stages:
        sys.stdout.write(architecture.stages_overview(markdown=args.markdown))
    elif args.package:
        try:
            sys.stdout.write(architecture.package_overview(args.package, markdown=args.markdown))
        except KeyError:
            folder = Path(architecture.__file__).parent
            names = [n for n in architecture.packages() if (folder / n / "__init__.py").is_file()]
            raise ValueError(f"map: {args.package!r} is not a package of morphoGen; among "
                             f"{', '.join(names)}") from None  # fmt: skip
    else:
        sys.stdout.write(architecture.overview(markdown=args.markdown))
    return 0
