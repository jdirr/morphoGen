"""The tool of the hierarchical structures: a hierarchy of the workspace (a realization of
the model ``hierarchy``), homogenized level by level from the smallest
(:mod:`morphogen.homogenization.hierarchy`), with the sections of its levels one inside
the other and, for a hierarchy of lattices of struts, the stress at which each level
buckles (:mod:`morphogen.homogenization.hierarchy_buckling`)."""

from __future__ import annotations

import math

import numpy as np

from morphogen.gui.tools import Field, given, tool

#: The tensors that the levels pass up
TENSORS = (
    ("stiffness", "stiffness"),
    ("conductivity_tensor", "conductivity tensor"),
)


def _hierarchy(item: dict):
    micro = item.get("micro")
    if micro is None or not hasattr(micro, "levels") or not hasattr(micro, "parts"):
        raise ValueError(f"{item.get('title', 'the item')} is not a hierarchy (generate the "
                         "model 'hierarchy')")  # fmt: skip
    return micro


def _materials(micro, given, conductivities) -> dict:
    """The materials of the phases of the hierarchy (those of the form: void or isotropic
    constants; by default a void for phase 0 and E = 1, ν = 0.3 for the others), with the
    conductivity of each phase in the order of the materials."""
    from morphogen.homogenization.materials import VOID, Material

    phases = micro.implicit_phases()
    out = {}
    for k, phase in enumerate(phases):
        spec = (given or {}).get(str(phase), (given or {}).get(phase))
        if spec is None:
            spec = "void" if phase == 0 else {"young": 1.0, "poisson": 0.3}
        if spec == "void":
            out[phase] = VOID
            continue
        kwargs = {"young": float(spec["young"]), "poisson": float(spec["poisson"])}
        if conductivities:
            if len(conductivities) != len(phases):
                raise ValueError(f"conductivities: one per phase ({len(phases)})")
            kwargs["conductivity"] = float(conductivities[k])
        out[phase] = Material(**kwargs)
    if all(m.void for m in out.values()):
        raise ValueError("materials: every phase is void")
    return out


def _stability(micro, materials):
    """The buckling level by level of a hierarchy of lattices of struts under a unit
    compression along z, its struts of the material of phase 1 (tubes at its last level:
    the local buckling of their walls too); None when its levels are not all lattices of
    struts along the struts above, or phase 1 is a void."""
    from morphogen.homogenization.hierarchy_buckling import lattice_levels, level_buckling

    solid = materials.get(1)
    if solid is None or solid.void or solid.young is None:
        return None
    try:
        specs = lattice_levels(micro)
    except ValueError:
        return None
    return level_buckling(specs, float(solid.young), float(solid.poisson))


@tool(
    "hierarchy_levels",
    "mechanics",
    "Hierarchy, level by level",
    "The effective law of a hierarchical structure of the workspace (a realization of the "
    "model hierarchy: a lattice whose struts are lattices, porous walls, fibres of "
    "fibrils... four or five levels deep), homogenized level by level from the smallest: "
    "the periodic cell of each level on its own voxels (FFT), its stiffness and its "
    "conductivity the material of the phase it fills in the level above, turned along "
    "each member or grain of that level — exact for laminates of laminates and wherever "
    "the scales separate. The moduli of each level, their fall from level to level with "
    "the solid fraction, and the sections of the levels one inside the other. For a "
    "hierarchy of lattices of struts (each level along the struts above), the compression "
    "along z at which each level buckles — frames of beams whose struts have the moduli of "
    "the lattice inside them — and the weakest level; tubes at the last level buckle "
    "locally too, their walls as shells.",
    [
        Field("source", "item", label="hierarchy", required=True, needs=("hierarchy",)),
        Field("materials", "materials", of="source",
              doc="isotropic elastic constants of the phases of the hierarchy, or voids"),
        Field("tensors", "choices", ["stiffness"], choices=TENSORS),
        Field("conductivities", "floats", label="conductivities of the phases",
              doc="one per phase, in the order of the materials (the conductivity tensor)"),
        Field("voxels", "int", 32, label="voxels along the cell of each level"),
        Field("depth", "int", label="deepest level homogenized",
              doc="blank: all; the phase that the next level fills then keeps its material"),
        Field("sections", "bool", True, label="sections of the levels one inside the other"),
        Field("buckling", "bool", True, label="buckling of the levels",
              doc="a hierarchy of lattices of struts: the compression along z at which each "
                  "level buckles, its struts of the solid of phase 1 at the last level (tubes: "
                  "the local buckling of their walls too)"),
    ],
    order=6.5,  # (after the linear tensors, before the frames of beams)
    menu="Linear elasticity",
)  # fmt: skip
def hierarchy_levels(p: dict, ctx) -> dict:
    from morphogen.homogenization.hierarchy import homogenize_levels

    item = p["source"]
    micro = _hierarchy(item)
    wanted = list(p["tensors"] or ["stiffness"])
    conductivities = list(p.get("conductivities") or [])
    if "conductivity_tensor" in wanted and not conductivities:
        raise ValueError("conductivity tensor: give the conductivities of the phases")
    materials = _materials(micro, p.get("materials"), conductivities)
    voxels = int(given(p, "voxels", 32))
    if not 8 <= voxels <= 128:
        raise ValueError("voxels: from 8 to 128 along the cell of a level")
    depth = p.get("depth")
    ctx.progress(0.1, "homogenizing the levels from the smallest")
    law = homogenize_levels(micro, materials, properties=wanted, shape=voxels,
                            depth=None if depth in (None, "") else int(depth),
                            tol=1e-6)  # fmt: skip
    rows = []
    for level in law.levels:
        entries = level.entries()
        row = {"level": level.level, "voxels": "x".join(map(str, level.shape))}
        row.update({f"fraction of phase {k}": round(v, 6) for k, v in level.fractions.items()})
        for name in ("E1", "E2", "E3", "G23", "G31", "G12", "nu12"):
            if name in entries:
                row[name] = entries[name]
        for i in range(3):
            key = f"conductivity_{i + 1}{i + 1}"
            if key in entries:
                row[f"k{i + 1}{i + 1}"] = entries[key]
        rows.append(row)
    stability = _stability(micro, materials) if p.get("buckling", True) else None
    if stability is not None:
        for row, level in zip(rows, stability.levels, strict=False):
            row["buckles under"] = level.factor
    ctx.table(rows, "levels", "the effective law of each level, the first that of the whole")
    twigs = []  # the branches of a tree: the laws of the phases they fill
    for i, (branch, found) in enumerate(zip(getattr(micro, "branches", ()), law.branches,
                                            strict=False)):  # fmt: skip
        if found is None:
            continue
        top = found.effective if hasattr(found, "effective") else found
        entries = top.entries()
        row = {"branch": i, "level": branch.at, "fills phase": branch.level.fill}
        row.update({f"fraction of phase {k}": round(v, 6) for k, v in top.fractions.items()})
        row.update({name: entries[name] for name in ("E1", "E2", "E3", "G23", "G31", "G12")
                    if name in entries})  # fmt: skip
        twigs.append(row)
    if twigs:
        ctx.table(twigs, "branches", "the effective law of each branch of the tree, the "
                  "material of the phase that it fills in its level")  # fmt: skip
    top = law.effective.entries()
    values = {"levels": len(law.levels)}
    values.update({k: top[k] for k in ("E1", "E2", "E3", "G12") if k in top})
    solid = sum(v for k, v in law.effective.fractions.items()
                if k in materials and not materials[k].void)  # fmt: skip
    values["solid fraction"] = solid
    if stability is not None:
        values["critical stress (compression along z)"] = stability.factor
        values["weakest level"] = stability.weakest
        if math.isfinite(stability.shell_factor):  # (tubes at the last level)
            values["local buckling of the tubes"] = stability.shell_factor
            values["fails by"] = stability.governs
    ctx.progress(0.7, "the figures")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - matplotlib
        return {"values": values, "title": "Hierarchy, level by level"}
    if "stiffness" in wanted:
        fig, ax = plt.subplots(figsize=(5.2, 3.6), layout="constrained")
        levels = [row["level"] for row in rows]
        for name, style in (("E1", "o-"), ("E2", "s--"), ("E3", "^:")):
            ax.semilogy(levels, [row[name] for row in rows], style, label=name)
        ax.set_xlabel("level (0: the whole structure)")
        ax.set_ylabel("Young's modulus of the cell")
        ax.set_xticks(levels)
        ax.grid(True, which="both", lw=0.4, alpha=0.5)
        ax.legend(frameon=False)
        ctx.figure(fig, "moduli", "the moduli of the cell of each level")
        plt.close(fig)
    if p.get("sections", True):
        sections = micro.zoom(resolution=200)
        count = len(sections)
        fig, axes = plt.subplots(1, count, figsize=(3.2 * count, 3.4), layout="constrained")
        for ax, sec in zip(np.atleast_1d(axes), sections, strict=True):
            half = 0.5 * sec["size"]
            ax.imshow(sec["phases"].T, origin="lower", cmap="gray_r", interpolation="nearest",
                      extent=(-half, half, -half, half))  # fmt: skip
            ax.set_title(f"level {sec['level']}: {2 * half:.3g} wide", fontsize=9)
            ax.tick_params(labelsize=7)
        ctx.figure(fig, "sections", "the levels one inside the other (each along a member "
                   "of the level above, through its middle)")  # fmt: skip
        plt.close(fig)
    return {"values": values, "title": "Hierarchy, level by level"}
