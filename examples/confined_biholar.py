"""A confined sheet with holes of two sizes: its four responses, its limits, its design.

The rubber sheet of Florijn, Coulais and van Hecke (2014, 2016): 5 x 5 holes of 9.5 and 7.5 mm
in turn, squeezed between lateral clamps, then pressed. The squeeze alone chooses the response:
a stress that grows, one that falls, one that snaps back and dissipates at each cycle, or one
that grows again because the pattern of the squeeze is kept.

    python confined_biholar.py            # the four responses and the figure: about two minutes
    python confined_biholar.py limits     # the limits against the published ones: about five
    python confined_biholar.py design     # holes and squeeze for an energy per cycle: about five
    python confined_biholar.py close      # pressed until its holes close: about five

The figures are those of the guide (docs/snapping.md): confined_biholar.png, the stress against
the vertical strain (dashed where a machine that imposes its displacement cannot hold the sheet,
with its snaps as arrows) and the sheets at the largest strain; confined_biholar_closed.png, the
sheet pressed until the edges of its holes touch, and the same without contact.
"""

import sys

import numpy as np

from morphogen.snapping import Biholar, Rubber, design_loop
from morphogen.validation.confined_biholar import compare, florijn_sheet

#: the lateral strains of the figure, one for each regime of the plane model
SQUEEZES = (0.10, 0.14, 0.155, 0.204)


def responses(squeezes=SQUEEZES, to=0.045, **options):
    """The sheet and its responses at these squeezes."""
    sheet = florijn_sheet(**options)
    found = []
    for squeeze in squeezes:
        r = sheet.compress(squeeze, to)
        folds = [f"{(q - r.path.q[0]) / sheet.travel:.4f}" for q, _ in r.reading.folds]
        print(f"squeeze {squeeze:.3f}: regime ({r.regime}), folds at strains {folds}, energy of a "
              f"cycle {1e3 * r.reading.loop:.3g} µJ/mm, polarization {r.polarization[0]:+.2f} "
              f"to {r.polarization[-1]:+.2f}")  # fmt: skip
        found.append(r)
    return sheet, found


def draw(ax, sheet, u, colour="#9ec5f1"):
    """The sheet moved by ``u``, the edges of its holes outlined."""
    from matplotlib.collections import PolyCollection

    x = sheet.positions(u)
    turn = np.array([0, 5, 1, 3, 2, 4])  # a triangle through the middles of its edges
    corners = x[sheet.triangles[:, turn]]
    ax.add_collection(PolyCollection(corners, facecolors=colour, edgecolors=colour, lw=0.6))
    for ring in sheet.rings:
        ax.plot(*x[np.append(ring, ring[0])].T, lw=0.8, color="#1d4f8c")
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")


def figure(sheet, found, path="confined_biholar.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.interpolate import CubicHermiteSpline

    blue, ink, soft = "#257de0", "#191919", "#666666"
    titles = {"i": "(i) monotonic", "ii": "(ii) falling", "iii": "(iii) hysteretic",
              "iv": "(iv) the squeeze wins"}  # fmt: skip
    fig, axes = plt.subplots(2, len(found), figsize=(3.0 * len(found), 6.4), squeeze=False,
                             gridspec_kw={"height_ratios": (1.0, 1.05)})  # fmt: skip
    for k, r in enumerate(found):
        ax, p, travel = axes[0, k], r.path, sheet.travel
        arc = np.linspace(p.arc[0], p.arc[-1], 1200)
        q = CubicHermiteSpline(p.arc, p.q, p.dq)
        strain = q(arc) / travel
        stress = 1e3 * sheet.stress(CubicHermiteSpline(p.arc, p.force, p.dforce)(arc))
        back = q.derivative()(arc) < 0.0
        ax.axhline(0.0, lw=0.8, color="#c8c8c8")
        ax.plot(100 * strain, np.where(back, np.nan, stress), lw=2, color=blue)
        ax.plot(100 * strain, np.where(back, stress, np.nan), lw=1.4, ls=(0, (3, 2)), color=blue)
        for snap in (*r.reading.up, *r.reading.down):
            x = 100 * snap.q / travel
            a, b = (1e3 * float(sheet.stress(f)) for f in (snap.force, snap.force_after))
            ax.annotate(
                "", (x, b), (x, a), arrowprops={"arrowstyle": "->", "color": ink, "lw": 1.2}
            )
        ax.set_title(f"{titles[r.regime]}, $\\varepsilon_x$ = {r.squeeze:g}", fontsize=10,
                     color=ink)  # fmt: skip
        ax.set_xlabel("vertical strain (%)", fontsize=9, color=soft)
        ax.tick_params(labelsize=8, colors=soft)
        ax.grid(True, lw=0.5, color="#e6e6e6")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        draw(axes[1, k], sheet.sheet, p.last.u)
    axes[0, 0].set_ylabel("scaled stress $S$ (10$^{-3}$)", fontsize=9, color=soft)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"figure: {path}")


def close(squeeze=0.10, strains=(0.1, 0.2, 0.25, 0.27, 0.29, 0.31, 0.33, 0.35), plane="stress"):
    """The sheet pressed until its holes close, with the contact of their edges and without."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {True: "#257de0", False: "#f47230"}
    names = {True: "edges in contact", False: "without contact"}
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2))
    for k, touch in enumerate((True, False)):
        sheet = florijn_sheet(plane, touch=touch)
        state, rows = sheet.squeezed(squeeze), []
        for strain in strains:
            state = sheet.loading.drive(
                state, "press", strain * sheet.travel, steps=2, jump=True
            ).last
            rows.append((strain, float(sheet.stress(state.forces["press"]))))
            print(f"{names[touch]}: strain {strain:.2f}, stress {1e3 * rows[-1][1]:.3f}e-3, "
                  f"contact {sheet.sheet.contact_force(state.u):.4f} N/mm, crossings "
                  f"{sheet.sheet.crossings(state.u)}", flush=True)  # fmt: skip
        strain, stress = np.array(rows).T
        axes[0].plot(100 * strain, 1e3 * stress, "o-", lw=2, ms=5, color=colours[touch],
                     label=names[touch], zorder=2 - k)  # fmt: skip
        draw(axes[1 + k], sheet.sheet, state.u)
        row, column = sheet.biholar.rows // 2, sheet.biholar.columns // 2 + 1
        x = column * sheet.biholar.pitch
        y = sheet.biholar.below + row * sheet.biholar.pitch * (1.0 - strains[-1])
        axes[1 + k].set_xlim(x - 9, x + 9)
        axes[1 + k].set_ylim(y - 7.5, y + 7.5)
        axes[1 + k].set_title(f"{names[touch]}, {100 * strains[-1]:.0f} %", fontsize=10)
    axes[0].set_xlabel("vertical strain (%)", fontsize=9, color="#666666")
    axes[0].set_ylabel("scaled stress $S$ (10$^{-3}$)", fontsize=9, color="#666666")
    axes[0].grid(True, lw=0.5, color="#e6e6e6")
    axes[0].legend(frameon=False, fontsize=9)
    for side in ("top", "right"):
        axes[0].spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig("confined_biholar_closed.png", dpi=130)
    print("figure: confined_biholar_closed.png")


def design(target=0.02):
    """Holes and squeeze that dissipate ``target`` mJ per mm of thickness and per cycle, and
    keep it best when the ligaments are 0.05 mm off."""
    rubber = Rubber(0.22, plane="stress")
    candidates = [Biholar.of(t, chi) for t, chi in ((0.125, 0.3), (0.15, 0.3), (0.15, 0.2))]
    found = design_loop(target, candidates, rubber, bracket=(0.07, 0.20), to=0.08, tol=0.02)
    for geometry, squeeze, error in found.tried:
        print(f"holes {geometry.large:g} and {geometry.small:g} mm: squeeze "
              f"{squeeze if squeeze is None else round(squeeze, 5)}, energy changed by "
              f"{100 * error:.0f} % at most by 0.05 mm of ligament")  # fmt: skip
    print(f"chosen: {found.biholar.large:g} and {found.biholar.small:g} mm, {found.loop:.4g} mJ/mm "
          f"({found.thin:.4g} thinner, {found.thick:.4g} thicker)")  # fmt: skip
    return found


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "responses"
    if what == "limits":
        print(compare().report())
    elif what == "design":
        design()
    elif what == "close":
        close()
    else:
        figure(*responses())
