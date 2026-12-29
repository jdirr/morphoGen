"""The pictures of the page of the benchmarks, ``docs/benchmarks.md``, written in
``docs/_static/benchmarks/``: the surface of the spheres or of the solid of each case in 3D, as
the gallery draws them (``docs/gallery/make_gallery.py``), a section of each structure of the
benchmark ``descriptors``, and the scores of the results files of this benchmark::

    python benchmarks/make_figures.py                 # all of them
    python benchmarks/make_figures.py structures scores
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "_static" / "benchmarks"
#: The pictures: their names and the cases they show
FIGURES = {
    "spheres_simple_cubic": ("spheres", "simple_cubic"),
    "spheres_random": ("spheres", "random"),
    "lattices_octet": ("lattices", "octet"),
    "lattices_gyroid": ("lattices", "gyroid"),
    "flow_face_centred": ("flow", "face_centred"),
}
CANVAS = (360, 306)


#: The structures of the benchmark ``descriptors`` as the picture lays them out: a structure
#: above its negative, then those that are their own negatives
LAYOUT = (
    ("spheres", "packing", "rods", "sheets", "gaussian", "waves"),
    ("spheres_negative", "packing_negative", "rods_negative", "sheets_negative", "cells", "leaves"),
)
INK, MUTED, GRID = "#191919", "#6b6b6b", "#e6e6e6"
#: The cases of the scores: their labels, colours, markers, and how far each stands from the
#: line of its descriptor, so that equal scores do not hide one another
CASES = {
    "volumes": ("volumes", "#257de0", "o", 0.24),
    "noisy": ("volumes with noise", "#f47230", "s", 0.0),
    "sections": ("sections", "#00b894", "D", -0.24),
}


def cells() -> None:
    """The cells of the benchmarks spheres, lattices and flow."""
    sys.path.insert(0, str(ROOT / "docs" / "gallery"))
    import make_gallery

    from morphogen.benchmarks import microstructure

    for name, (bench, case) in FIGURES.items():
        rgba = make_gallery.image(microstructure(bench, case), CANVAS, surface=True)
        size = make_gallery.save_png(rgba, TARGET / f"{name}.png")
        print(f"{name}.png: {size} bytes")


def structures(index: int = 2) -> None:
    """A section of each of the twelve structures, the solid in black."""
    import matplotlib.pyplot as plt
    from matplotlib import rc_context

    from morphogen.benchmarks import structures as st

    with rc_context({"font.size": 8, "text.color": INK}):
        fig, axes = plt.subplots(2, 6, figsize=(9.0, 3.45))
        for row, names in zip(axes, LAYOUT, strict=True):
            for ax, name in zip(row, names, strict=True):
                number = len(st.STRUCTURES) * index + list(st.STRUCTURES).index(name)
                solid = st.image("sections", number).data[:, :, 0].T
                ax.imshow(1 - solid, cmap="gray", interpolation="nearest", origin="lower")
                ax.set_xticks([])
                ax.set_yticks([])
                for side in ax.spines.values():
                    side.set_color(MUTED)
                    side.set_linewidth(0.6)
                ax.set_xlabel(name, labelpad=3)
        fig.subplots_adjust(0.005, 0.055, 0.995, 0.995, wspace=0.06, hspace=0.16)
        fig.savefig(TARGET / "descriptors_structures.png", dpi=160, facecolor="white",
                    pil_kwargs={"optimize": True})  # fmt: skip
        plt.close(fig)


def scores() -> None:
    """The two scores of each results file of the benchmark ``descriptors``, one line each."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import rc_context

    from morphogen.benchmarks import descriptors as bd
    from morphogen.benchmarks import structures as st

    rows = bd.ranking(sorted((ROOT / "benchmarks" / "results" / "descriptors").glob("*.yaml")))
    names = [row["descriptor"].split(":")[0] for row in rows]
    y = np.arange(len(rows))[::-1]
    structure = np.array([entry.structure for entry in st.entries("volumes")])
    known = (structure[:, None] == np.array(list(st.STRUCTURES))).astype(float)
    empty = bd.score("volumes", np.ones(len(structure)))["conductivity_error"]
    known = bd.score("volumes", known)["conductivity_error"]
    panels = (
        ("structures recognized, %", "", (0, 100),
         ((bd.CHANCE, "chance"), (200 / 3, "the limit of\nthe covariance"))),
        ("error on the conductivity, %", ", conductivity", (0, 50),
         ((known, "the structure\nalone"), (empty, "no\ndescriptor"))),
    )  # fmt: skip
    with rc_context({"font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK}):  # fmt: skip
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 0.36 * len(rows) + 1.35), sharey=True,
                                 width_ratios=(1.55, 1.0))  # fmt: skip
        for ax, (label, key, limits, marks) in zip(axes, panels, strict=True):
            ax.hlines(y[1:] + 0.5, *limits, color=GRID, lw=0.8, zorder=0)
            for value, text in marks:
                ax.axvline(value, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
                ax.text(value, len(rows) - 0.3, text, ha="center", va="bottom", color=MUTED,
                        fontsize=8, linespacing=1.05)  # fmt: skip
            for case, (_, colour, marker, shift) in CASES.items():
                values = [np.nan if row.get(case + key) is None else row[case + key]
                          for row in rows]  # fmt: skip
                ax.scatter(values, y + shift, s=34, color=colour, marker=marker,
                           edgecolor="white", linewidth=0.8, zorder=3, clip_on=False)  # fmt: skip
            ax.set_xlim(*limits)
            ax.set_ylim(-0.6, len(rows) - 0.4)
            ax.set_xlabel(label)
            ax.tick_params(length=0)
            for side in ax.spines.values():
                side.set_visible(False)
        axes[0].set_yticks(y, names, family="monospace")
        handles = [plt.Line2D([], [], ls="", marker=marker, color=colour, label=text,
                              markeredgecolor="white", markersize=7)
                   for text, colour, marker, _ in CASES.values()]  # fmt: skip
        fig.legend(handles=handles, loc="upper left", ncols=3, frameon=False,
                   bbox_to_anchor=(0.0, 1.0), handletextpad=0.2, columnspacing=1.4)  # fmt: skip
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(TARGET / "descriptors_scores.png", dpi=160, facecolor="white",
                    pil_kwargs={"optimize": True})  # fmt: skip
        plt.close(fig)


def main(argv=None) -> int:
    figures = {"cells": cells, "structures": structures, "scores": scores}
    chosen = (sys.argv[1:] if argv is None else argv) or list(figures)
    TARGET.mkdir(parents=True, exist_ok=True)
    for name in chosen:
        figures[name]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
