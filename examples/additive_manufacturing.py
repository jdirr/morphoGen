"""Additive manufacturing of a lattice: its printability by several processes, the part
made printable, and its files for the machines.

1. A bcc lattice of cells of 2 mm and struts of 0.5 mm, checked against laser and electron
   beam powder bed fusion of metals, laser sintering of polyamide 12 and material
   extrusion: the checks that fail for each, then the build directions of laser powder
   bed fusion ranked for a cubic lattice, whose horizontal struts are bridges.
2. The same lattice with struts of 0.3 mm, too thin for laser powder bed fusion,
   thickened by make_printable and checked again.
3. Its files, in ``out/additive_manufacturing``: its surface and its struts as 3MF (a
   mesh, a beam lattice), its toolpath by laser powder bed fusion (contours and hatches,
   67 degrees from one layer to the next), each package checked by ``check_3mf``.

    python examples/additive_manufacturing.py            # about two minutes
"""

from __future__ import annotations

from pathlib import Path

import morphogen as mg

OUT = Path("out/additive_manufacturing")


def lattice(cell: str = "bcc", radius: float = 0.25, size: float = 6.0):
    model = mg.models.StrutLattice(cell=cell, cell_size=2.0, strut_radius=radius)
    return model.generate(mg.Domain(size=size, periodic=False, unit="mm"), seed=1)


def processes() -> None:
    part = lattice()
    for process in ("pbf_lb_m", "pbf_eb_m", "pbf_lb_p", "mex"):
        report = mg.printing.printability(part, process)
        failed = [f"{f.check} ({f.severity})" for f in report.findings if not f.passed]
        verdict = "printable" if report.printable else "not printable"
        print(f"  {process:9s} {verdict:14s} {', '.join(failed) or 'every check passed'}")
    cubic = lattice("cubic")
    ranked = mg.printing.build_directions(cubic, "pbf_lb_m")
    order = ", ".join(r.build for r in ranked)
    print(f"  the build directions of the cubic lattice, the best first: {order}")


def thickened() -> None:
    thin = lattice(radius=0.15)
    before = mg.printing.printability(thin, "pbf_lb_m", checks=["walls"]).finding("walls")
    image = mg.printing.make_printable(thin, "pbf_lb_m", fixes=["walls"])
    after = mg.printing.printability(image, "pbf_lb_m", checks=["walls"]).finding("walls")
    added = image.metadata["printable"]["volume_changes"]["walls"]
    print(f"  struts of 0.3 mm: {before.message}")
    print(f"  thickened ({added:.3g} mm3 added): {after.message}")


def files() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    part = lattice()
    written = [
        mg.export(part, OUT / "bcc.3mf", printability="pbf_lb_m"),
        mg.export(part, OUT / "bcc_beams.3mf", beams=True),
    ]
    path = mg.printing.toolpath(part, "pbf_lb_m")
    print(f"  {path}")
    written.append(path.write(OUT / "bcc_toolpath.3mf"))
    for item in written:
        for name in item if isinstance(item, list) else [item]:
            if Path(name).suffix == ".3mf":
                problems = mg.io.check_3mf(name)
                print(f"  {Path(name).name}: {'valid' if not problems else problems}")


if __name__ == "__main__":
    print("a bcc lattice by four processes")
    processes()
    print("struts too thin, thickened")
    thickened()
    print("its files")
    files()
