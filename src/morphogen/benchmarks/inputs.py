"""The inputs of the benchmarks for any code: :func:`write_inputs` writes in a directory
the definitions of a benchmark (JSON), its protocol (``README.md``), the template of its
results, the shapes of its cases (CSV), and, on demand, voxel images, periodic conforming
meshes, and the studies of Code_Aster and the cases of OpenFOAM of its cases."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from morphogen.benchmarks.definitions import VERSION, benchmark, microstructure
from morphogen.benchmarks.results import PAGE, template_text

#: The formats of the voxel images that :func:`write_inputs` knows
IMAGE_FORMATS = ("vti", "npy", "raw")
#: The formats of the meshes that :func:`write_inputs` knows
MESH_FORMATS = ("msh", "inp", "vtu")


def _shapes(case) -> tuple[str, str] | None:
    g = case.geometry
    if g["kind"] == "spheres":
        rows = [f"{x!r},{y!r},{z!r},{g['radius']!r}" for x, y, z in g["centres"]]
        return f"{case.name}_spheres.csv", "x,y,z,radius\n" + "\n".join(rows) + "\n"
    if g["kind"] == "struts":
        nodes = g["nodes"]
        rows = [
            ",".join(repr(float(v)) for v in (*nodes[i], *nodes[j], g["radius"]))
            for i, j in g["struts"]
        ]
        return f"{case.name}_struts.csv", "x1,y1,z1,x2,y2,z2,radius\n" + "\n".join(rows) + "\n"
    return None


def protocol(name: str) -> str:
    """The protocol of the benchmark ``name`` in Markdown (the ``README.md`` of its
    inputs): its geometry, materials, conditions, quantities and how to send results."""
    bench = benchmark(name)
    lines = [
        f"# The benchmark {bench.name!r} of morphoGen: {bench.title}",
        "",
        f"Definitions version {VERSION}. {bench.summary}",
        "",
        f"The page of the benchmarks: {PAGE}",
        "",
        "## Materials",
        "",
        "| phase | material | properties |",
        "|---|---|---|",
    ]
    for phase, material in bench.materials.items():
        props = ", ".join(f"{k} {v}" for k, v in material.items() if k != "name") or "-"
        lines.append(f"| {phase} | {material['name']} | {props} |")
    lines += [
        "",
        "Moduli in GPa, conductivities in W/(m K), the viscosity in Pa s (the results do not "
        "depend on the units chosen, as long as they are consistent).",
        "",
        "## Conditions",
        "",
        bench.conditions[0].upper() + bench.conditions[1:] + ".",
        "",
        "## Cases",
    ]
    for case in bench.cases:
        g = case.geometry
        lines += ["", f"### {case.name}: {case.title}", ""]
        if g["kind"] == "spheres":
            lines.append(f"{len(g['centres'])} sphere(s) of radius {g['radius']!r} "
                         f"({g['note']}) in the periodic unit cube; their centres in "
                         f"`{case.name}_spheres.csv` and in `{bench.name}.json`.")  # fmt: skip
        elif g["kind"] == "struts":
            lines.append(f"{len(g['struts'])} struts of radius {g['radius']!r} between "
                         f"{len(g['nodes'])} nodes in the periodic unit cube, {g['note']}; "
                         f"the struts in `{case.name}_struts.csv`.")  # fmt: skip
        else:
            lines.append(f"The solid {g['solid']}, {g['function']}, in the periodic unit "
                         "cube.")  # fmt: skip
        lines += ["", "| quantity | unit | tolerance | definition |", "|---|---|---|---|"]
        for q in case.quantities:
            optional = " (optional)" if not q.required else ""
            lines.append(f"| `{q.name}` | {q.unit} | {100 * q.tolerance:g} % | "
                         f"{q.description}{optional} |")  # fmt: skip
    if bench.notes:
        lines += ["", "## Notes", ""]
        lines += [f"* {note}" for note in bench.notes]
    lines += [
        "",
        "## Results",
        "",
        "Solve the cases with the discretization of your choice, converged as far as you "
        "can (the tolerances are those of a solution converged to within a few tenths of "
        "a per cent), and fill in `results_template.yaml`. Then",
        "",
        "```bash",
        "pip install morphogen",
        "morphogen benchmark check results.yaml       # your values against the references",
        f"morphogen benchmark solve {bench.name} --quick   # morphoGen's own, in seconds",
        "```",
        "",
        "and send the file: a pull request that adds it to `benchmarks/results/"
        f"{bench.name}/` of the repository of morphoGen, or an issue that holds it.",
        "",
    ]
    return "\n".join(lines)


def write_inputs(name: str, directory, *, cases=None, voxels=(), mesh_size=None,
                 image_formats=("vti", "npy"), mesh_formats=("msh", "inp"),
                 code_aster: bool = False, openfoam: bool = False) -> list[Path]:  # fmt: skip
    """Write the inputs of the benchmark ``name`` in ``directory``: ``<name>.json`` (the
    definitions, :meth:`~morphogen.benchmarks.definitions.Benchmark.describe`),
    ``README.md`` (:func:`protocol`), ``results_template.yaml`` and the shapes of the
    cases (``<case>_spheres.csv``, ``<case>_struts.csv``); with ``voxels`` (numbers of
    voxels along an edge), the images ``<case>_<n>.<format>`` of ``image_formats``
    (:data:`IMAGE_FORMATS`: ``.raw``, ``uint8`` in the order of C, the index of ``x``
    first; voxel ``[i, j, k]`` centred at ``((i + 1/2) / n, (j + 1/2) / n, (k + 1/2) /
    n)``); with ``mesh_size``, the periodic conforming meshes of 10-node tetrahedra
    ``<case>_mesh.<format>`` (:data:`MESH_FORMATS`; the pores of the lattices left out)
    with the pairs of their facing nodes (``<case>_mesh_pairs.csv``), and with
    ``code_aster`` the studies of Code_Aster of their stiffness (spheres, lattices: in
    ``code_aster/<case>/``); with ``openfoam`` and ``voxels``, the cases of OpenFOAM of
    the flows on the largest images (``openfoam/<case>/``, the flow periodic, along
    ``x``). ``cases``: some of the cases (all by default). Returns the files written."""
    from morphogen.benchmarks.solve import _materials

    bench = benchmark(name)
    chosen = [c.name for c in bench.cases] if cases is None else list(cases)
    for c in chosen:
        bench.case(c)
    for f in image_formats:
        if f not in IMAGE_FORMATS:
            raise ValueError(f"image formats: among {IMAGE_FORMATS}, got {f!r}")
    for f in mesh_formats:
        if f not in MESH_FORMATS:
            raise ValueError(f"mesh formats: among {MESH_FORMATS}, got {f!r}")
    if openfoam and name != "flow":
        raise ValueError("openfoam: the cases of the benchmark flow")
    if code_aster and name == "flow":
        raise ValueError("code_aster: the cases of the benchmarks spheres and lattices")
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def text(path: Path, content: str) -> None:
        path.write_text(content, encoding="utf-8")
        written.append(path)

    text(out / f"{bench.name}.json", json.dumps(bench.describe(), indent=2) + "\n")
    text(out / "README.md", protocol(bench.name))
    text(out / "results_template.yaml", template_text(bench.name))
    materials = _materials(bench.name)
    for case_name in chosen:
        case = bench.case(case_name)
        shapes = _shapes(case)
        if shapes:
            text(out / shapes[0], shapes[1])
        micro = None
        if voxels or mesh_size:
            micro = microstructure(bench.name, case_name)
        for n in sorted({int(v) for v in voxels}):
            written += _write_image(
                micro.voxelize(shape=n), out / f"{case_name}_{n}", image_formats
            )
        if openfoam and voxels:
            from morphogen.io import write_openfoam

            image = micro.voxelize(shape=max(int(v) for v in voxels))
            target = out / "openfoam" / case_name
            write_openfoam(target, image, kind="flow", phases=(0,), axis=0, velocity=1e-3,
                           viscosity=1.0, lateral="cyclic")  # fmt: skip
            written += sorted(p for p in target.rglob("*") if p.is_file())
        if mesh_size:
            written += _write_mesh(bench.name, case_name, micro, float(mesh_size), out,
                                   mesh_formats, materials, code_aster)  # fmt: skip
    return written


def _write_image(image, stem: Path, formats) -> list[Path]:
    from morphogen.io import save_image

    data = np.ascontiguousarray(np.asarray(image.data, dtype=np.uint8))
    paths = []
    for f in formats:
        path = stem.with_suffix(f".{f}")
        if f == "vti":
            save_image(image, path)
        elif f == "npy":
            np.save(path, data)
        else:
            path.write_bytes(data.tobytes(order="C"))
        paths.append(path)
    return paths


def _write_mesh(name, case_name, micro, size, out, formats, materials, code_aster) -> list[Path]:
    from morphogen.benchmarks.solve import hausdorff_of
    from morphogen.io import save_mesh, write_inp_tet, write_msh_tet, write_periodic_pairs
    from morphogen.mesh import conforming_mesh

    phases = "solid" if name == "lattices" else "all"
    mesh = conforming_mesh(micro, size=size, order=2, phases=phases, sharp_edges=False,
                           hausdorff=hausdorff_of(name, case_name, size))  # fmt: skip
    stem = out / f"{case_name}_mesh"
    paths = []
    for f in formats:
        path = stem.with_suffix(f".{f}")
        if f == "msh":
            write_msh_tet(path, mesh)
        elif f == "inp":
            solid = {p: m for p, m in materials.items() if not getattr(m, "void", False)}
            write_inp_tet(path, mesh, materials=solid if name != "flow" else None)
        else:
            save_mesh(mesh, path)
        paths.append(path)
    paths.append(write_periodic_pairs(out / f"{case_name}_mesh_pairs.csv", mesh))
    if code_aster:
        from morphogen.io import write_code_aster

        target = out / "code_aster" / case_name
        solid = {p: m for p, m in materials.items() if not getattr(m, "void", False)}
        physics = ("elastic", "thermal") if name == "spheres" else ("elastic",)
        write_code_aster(target, mesh, solid, physics=physics, name=case_name)
        paths += sorted(p for p in target.rglob("*") if p.is_file())
    return paths
