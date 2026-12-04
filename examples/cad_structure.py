"""A part from a CAD file computed with the homogenized behaviour of an architecture.

A plate with two holes (written here as a STEP file by gmsh's OpenCascade kernel, as a CAD
program would) is read back with its faces, meshed with 10-node tetrahedra and computed as
an octet lattice of titanium at 20 % of solid: clamped along one hole, pulled at the other.
The effective stiffness of the lattice comes from one periodic cell (FFT), the local
stresses of its struts from the same cell under the strain of the most loaded points; the
fields are written for ParaView, the analysis for Abaqus, and the plate filled with the
lattice for printing.

Usage: python examples/cad_structure.py [output directory]   (about a minute; needs gmsh)
"""

import sys
from pathlib import Path

from morphogen import library
from morphogen._platform import full_speed
from morphogen.homogenization import Material
from morphogen.io.cad import mesh_cad, read_cad, shape_step
from morphogen.library import Units
from morphogen.structures import analyze, effective_material, fixed, force
from morphogen.structures.exports import write_abaqus
from morphogen.structures.run import fill_part

full_speed()
out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/cad_structure")
out.mkdir(parents=True, exist_ok=True)

# the part: 80 x 30 x 6 mm, two holes of 5 mm through its thickness
part = shape_step(out / "plate.step", {
    "box": {"size": [80.0, 30.0, 6.0]},
    "holes": [{"center": [12.0, 15.0], "radius": 5.0}, {"center": [68.0, 15.0], "radius": 5.0}],
})  # fmt: skip
body = read_cad(part)
print(f"{part.name}: volume {body.volume:.1f} mm^3, area {body.area:.1f} mm^2")
for face in body.faces.values():
    print(f"  face {face.id}: {face.kind}, area {face.area:.2f}, centre {face.centroid.round(2)}")
holes = sorted(
    (f for f in body.faces.values() if f.kind == "Cylinder"), key=lambda f: f.centroid[0]
)

# the architecture: an octet lattice of Ti-6Al-4V at 20 %, cells of 4 mm; the values of the
# library in MPa, mm and t/mm^3, so that forces are in N
titanium = Material.from_config("titanium_ti6al4v", units=Units.parse("MPa mm t/mm^3"))
octet = effective_material({"type": "strut_lattice", "cell": "octet", "cell_size": 4.0},
                           titanium, volume_fraction=0.2, voxels=40)  # fmt: skip
constants = octet.engineering()
print(f"octet at {octet.relative_density:.3f}: E1 {constants['E1']:.4g} MPa, G12 "
      f"{constants['G12']:.4g} MPa, nu12 {constants['nu12']:.3f}")  # fmt: skip

mesh = mesh_cad(body, size=3.0, order=2)
strength = library.entry("titanium_ti6al4v").value("yield_strength", "MPa")
print(f"mesh: {mesh.mesh.n_elements} tetrahedra, {mesh.mesh.n_nodes} nodes")
result = analyze(mesh, octet, [
    fixed({"faces": [holes[0].id]}, name="pin"),
    force({"faces": [holes[1].id]}, [2000.0, 0.0, 0.0], name="pull"),
], points=3, strength=strength)  # fmt: skip
print(
    f"largest displacement {result.max_displacement:.4g} mm, largest von Mises stress "
    f"{result.max_von_mises:.4g} MPa, reaction of the pin {result.reactions['pin'].round(3)} N"
)
for point in result.local:
    print(f"  local stress of the struts at {[round(v, 1) for v in point['position']]}: "
          f"{point['local_peak']:.4g} MPa (99 % {point['local_p99']:.4g}) for "
          f"{point['macro_von_mises']:.4g} MPa macroscopic, safety factor "
          f"{point['safety_factor']:.3g}")  # fmt: skip
print("written:", result.write_vtu(out / "plate.vtu"), write_abaqus(out / "plate.inp", result))

filled = fill_part(body, dict(octet.model), shell=0.6, resolution=160, formats=["stl"],
                   directory=out)  # fmt: skip
print(f"filled plate: {filled['fraction']:.3f} of the volume, {filled['files']['stl']}")
