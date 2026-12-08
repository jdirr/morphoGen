"""Kirigami written in one line: a cut sheet from its string to its buckling.

The line notation of kirigami (Hanakata 2026, arXiv:2612.00034) writes a cut pattern as a
string: ``V80@0,0`` is a cut of 80 mm across the middle of the sheet, ``P8x16S1/2O0[H12@0,0;
V12@0,1/2]N9E4`` the rotating squares of Cho et al. (2014). The string is checked (can the
sheet be cut and clamped?), reduced to its canonical form and to the key of its geometry,
meshed with the nodes of its cuts duplicated, and the sheet pulled: a thin plate of PET
(182 x 100 x 0.127 mm) cut across its middle buckles out of its plane at a few microns of
stretch, then the cut opens into a window, the benchmark of the paper (Sec. V A): its
stiffness, its threshold and the coefficient of its post-buckling, the largest deflection
against the plate model of the paper (Table IX). Then the rotating squares as a model of
morphoGen, a prism of voxels, and the files of a laser cutter. About twenty seconds; the
figure is written to kirigami.png and the files to out/kirigami/.

Change ``STRING`` to cut another sheet, or take a design of the corpus of the literature
(``corpus.get(name)``, ``morphogen kirigami corpus``).
"""

import math
from pathlib import Path

import numpy as np

import morphogen as mg
from morphogen.kirigami import check, corpus, geometry_key, parse
from morphogen.kirigami.files import read_cut_file, write_dxf, write_svg
from morphogen.kirigami.mesh import mesh_sheet
from morphogen.kirigami.plate import PET, Plate

STRING, LENGTH, WIDTH = "V80@0,0", 182.0, 100.0  # the single cut of the paper
OUT = Path("out/kirigami")
OUT.mkdir(parents=True, exist_ok=True)

# 1. The string: its faults, its canonical form, the key of its geometry
report = check(STRING, LENGTH, WIDTH)
print(report)
print(f"canonical {parse(STRING).canonical}, key {geometry_key(STRING, LENGTH, WIDTH)}")

# 2. The mesh, the nodes of the cut duplicated, and the plate: linear analyses
mesh = mesh_sheet(STRING, LENGTH, WIDTH, h_cut=0.8, h_far=6.0)
mesh.write(OUT / "single_cut.msh")
print(f"mesh: {mesh.n_nodes} nodes, {mesh.n_triangles} triangles, {len(mesh.lips())} "
      f"nodes doubled along the cut")  # fmt: skip
plate = Plate(mesh, PET, "clamped")
s = plate.summary()
k0 = PET.stretching * WIDTH / LENGTH
print(f"stiffness   {s['stiffness'] / k0:.3f} of the uncut sheet (paper 0.51)")
print(f"buckling at {1e3 * s['threshold']:.3f} um, {s['force']:.4f} N (paper 2.908 um, 0.3624 N)")
print(f"second mode {s['second']:.3f} times the first (paper 1.60); c = {s['c']:.2f} (7.2-8.1); "
      f"beta_1 = {plate.koiter().beta1(80.0, WIDTH):.3f} (0.70)")  # fmt: skip

# 3. The post-buckling path against the plate model of the paper (Table IX, FvK)
path = plate.run(0.1, steps=12)
for delta, paper in ((0.0117, 0.674), (0.0447, 1.595), (0.1, 2.476)):
    found = math.sqrt(np.interp(delta, path.delta, path.deflection**2))
    print(f"Delta {delta:6.4f} mm: deflection {found:.3f} mm (paper {paper:.3f})")

# 4. The rotating squares as a model: the prism of a rubber sheet, its voxels
model = mg.models.Kirigami(string="P8x16S1/2O0[H12@0,0;V12@0,1/2]N9E4", cut_width=0.2)
domain = mg.Domain((72.0, 64.0, 0.1), periodic=False)
sheet = model.generate(domain)
voxels = sheet.voxelize(voxel_size=0.1, supersampling=2)
fraction = model.theory(domain)["volume_fraction"]
n_cuts = sheet.summary()["n_cuts"]
print(f"rotating squares: {n_cuts} cuts, material {fraction:.5f} (voxels {voxels.data.mean():.5f})")

# 5. The files of a laser cutter, read back to the same key
entry = corpus.get("rotating squares (orthogonal slits)")
for writer, suffix in ((write_svg, "svg"), (write_dxf, "dxf")):
    path_file = writer(entry.string, OUT / f"rotating_squares.{suffix}", entry.length, entry.width)
    back = read_cut_file(path_file)
    print(f"{path_file.name}: read back, the same key {back.key() == entry.key()}")

try:
    from matplotlib.figure import Figure
except ImportError:  # the extra `plot`
    Figure = None
if Figure is not None:
    fig = Figure(figsize=(8.4, 3.6), layout="constrained")
    ax, bx = fig.subplots(1, 2)
    w = plate.fields(path.states[-1])["w"]  # the two lips of the cut apart
    top = float(np.abs(w).max())
    shown = ax.tripcolor(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.triangles, w,
                         shading="gouraud", cmap="RdBu_r", vmin=-top, vmax=top)  # fmt: skip
    ax.triplot(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.triangles, lw=0.1, color="#444444")
    fig.colorbar(shown, ax=ax, label="deflection (mm)", shrink=0.8)
    ax.set_aspect("equal")
    ax.set_title(f"{STRING} at Delta = 0.1 mm ({mesh.n_triangles} triangles)")
    bx.plot(1e3 * path.delta, path.deflection, color="#257de0", lw=1.8, label="morphoGen")
    table = np.array([[0.0117, 0.674], [0.0447, 1.595], [0.1, 2.476]])
    bx.plot(1e3 * table[:, 0], table[:, 1], "o", color="#f47230", label="paper (FvK)")
    bx.set_xlabel("stretch Delta (um)")
    bx.set_ylabel("largest deflection (mm)")
    bx.grid(True, lw=0.4, alpha=0.5)
    bx.legend(frameon=False)
    fig.savefig("kirigami.png", dpi=150)
    print("figure: kirigami.png")
