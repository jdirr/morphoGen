"""The single cut stretched far past its threshold: the plate against the shell.

A PET sheet of 182 x 100 x 0.127 mm cut across its middle (``V80@0,0``, the benchmark of
the line notation of kirigami, Hanakata 2026, arXiv:2612.00034, Sec. V and Appendix B)
buckles out of its plane at 3 microns of stretch; stretched to 10 mm (Delta/W = 0.1) its
cut opens into a window whose lips turn by tens of degrees. The Foppl-von Karman plate
keeps the rotations to leading order only and overestimates the deflection there; the
geometrically exact Kirchhoff-Love shell follows them. Both run on the same mesh and are
compared with Table IX of the paper, and two probes follow the lips of the window: the
lift of the middle of a lip and its tilt across the cut. About ten minutes; the figure
is written to kirigami_shell.png.
"""

import numpy as np

from morphogen.kirigami import PET, Plate, Shell, mesh_sheet

LENGTH, WIDTH, DELTA = 182.0, 100.0, 10.0
# Table IX of the paper: the stretch (mm), the deflection of the plate and of the shell (mm)
TABLE = np.array([
    [0.0117, 0.674, 0.674], [0.0447, 1.595, 1.590], [0.1000, 2.476, 2.462],
    [0.1710, 3.258, 3.227], [0.2924, 4.272, 4.190], [0.5000, 5.557, 5.375],
    [1.020, 7.77, 7.23], [1.902, 10.44, 9.24], [5.366, 17.08, 12.46], [10.00, 22.93, 14.28],
])  # fmt: skip

mesh = mesh_sheet("V80@0,0", LENGTH, WIDTH, h_cut=0.8, h_far=6.0)
print(f"{mesh.n_triangles} triangles")

plate = Plate(mesh, PET)
plate_path = plate.run(DELTA, steps=24, keep=False)

shell = Shell(mesh, PET)  # the same linear analyses, its bending by the interior penalty
print({k: round(v, 6) for k, v in shell.summary().items()})
# a lip of the cut, beside its middle: the lift of a point and the tilt across the cut
probes = {"lip": ((91.5, 50.0), (96.0, 50.0))}
shell_path = shell.run(DELTA, steps=24, probes=probes)

print(f"{'Delta (mm)':>11s} {'plate':>8s} {'paper':>8s} {'shell':>8s} {'paper':>8s}")
for delta, fvk, kl in TABLE:
    p = np.interp(delta, plate_path.delta, plate_path.deflection)
    s = np.interp(delta, shell_path.delta, shell_path.deflection)
    print(f"{delta:11.4f} {p:8.3f} {fvk:8.3f} {s:8.3f} {kl:8.3f}")
lip = shell_path.probes["lip"]
print(f"at Delta = {DELTA:g} mm the lip lifts by {lip['lift'][-1]:.2f} mm and tilts by "
      f"{lip['tilt'][-1]:.1f} degrees")  # fmt: skip

try:
    from matplotlib.figure import Figure
except ImportError:  # the extra `plot`
    Figure = None
if Figure is not None:
    fig = Figure(figsize=(8.4, 3.6), layout="constrained")
    ax, bx = fig.subplots(1, 2)
    ax.plot(plate_path.delta, plate_path.deflection, color="#f47230", lw=1.8, label="plate")
    ax.plot(shell_path.delta, shell_path.deflection, color="#257de0", lw=1.8, label="shell")
    ax.plot(TABLE[:, 0], TABLE[:, 1], "o", mfc="none", color="#f47230", label="paper, plate")
    ax.plot(TABLE[:, 0], TABLE[:, 2], "s", mfc="none", color="#257de0", label="paper, shell")
    ax.set_xscale("log")
    ax.set_xlabel("stretch Delta (mm)")
    ax.set_ylabel("largest deflection (mm)")
    ax.grid(True, lw=0.4, alpha=0.5)
    ax.legend(frameon=False)
    height = shell.fields(shell_path.states[-1])["w"]  # the vertices, the lips apart
    shown = bx.tripcolor(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.triangles, height,
                         shading="gouraud", cmap="viridis")  # fmt: skip
    fig.colorbar(shown, ax=bx, label="height (mm)", shrink=0.8)
    bx.set_aspect("equal")
    bx.set_title(f"the shell at Delta = {DELTA:g} mm (flat sheet)")
    fig.savefig("kirigami_shell.png", dpi=150)
    print("figure: kirigami_shell.png")
