"""The open-source chain of a structural analysis: Gmsh, CalculiX and ParaView.

Each part is drawn as a STEP file by Gmsh's OpenCascade kernel, read back with its faces
and meshed by Gmsh with 10-node tetrahedra. morphoGen solves the analysis, writes it as
the input deck of CalculiX (``<name>.inp``) and runs ``ccx`` on it; the results file of
CalculiX (``<name>.frd``) becomes the files of ParaView (``<name>.vtu``, ``<name>.pvd``)
with a script of ParaView (``<name>_paraview.py``) that draws the deformed part coloured
by its von Mises stress in bands with their isolines (``<name>.png``) and animates the
deformation (``<name>_animation.*.png``). The two solvers check each other on the same
mesh, and two classical solutions check both:

(a) a square plate of steel, 100 x 100 x 1 mm, with a central hole of 10 mm, pulled by
    10 MPa at both ends: the stress concentration factor Kt = sigma_max / sigma_inf at
    the edge of the hole, 3.10; in a strip three times as long, 3.04, against Howland's
    3.03 for an infinite strip (the ends of the square plate are near enough to the hole
    to raise it);
(b) a cantilever beam of steel, 100 x 10 x 10 mm, clamped at one end and loaded by 100 N
    at the other: the deflection of its free end against Euler-Bernoulli's
    P L^3 / (3 E I) and Timoshenko's (with the shear), and the bending stress of its
    upper face against M c / I.

Without CalculiX, morphoGen alone solves them and writes its own fields for ParaView, with
the same script.

Usage: python examples/gmsh_calculix_paraview.py [output directory]
(about two minutes; needs gmsh; CalculiX's ccx on the PATH or named by MORPHOGEN_CCX, and
ParaView's pvbatch or pvpython, or MORPHOGEN_PARAVIEW, for the pictures)
"""

import sys
from pathlib import Path

import numpy as np

from morphogen._platform import full_speed
from morphogen.io.cad import mesh_cad, shape_step
from morphogen.io.calculix import (
    ccx_executable,
    paraview_executable,
    run_paraview,
    write_paraview_script,
)
from morphogen.structures import (
    EffectiveMaterial,
    analyze,
    fixed,
    force,
    solve_with_calculix,
    traction,
)

full_speed()
out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/gmsh_calculix_paraview")
out.mkdir(parents=True, exist_ok=True)
E, NU = 210000.0, 0.3  # steel: stresses in MPa, lengths in mm, forces in N
steel = EffectiveMaterial.isotropic(E, NU, name="steel")
ccx, paraview = ccx_executable(), paraview_executable()
print(f"CalculiX: {ccx or 'not found (morphoGen alone)'}; ParaView: {paraview or 'not found'}")


def chain(result, name: str, view: str):
    """The analysis through CalculiX when it is found (else the fields of morphoGen), and
    drawn by ParaView when it is found; the check of CalculiX against morphoGen, or None."""
    folder = out / name
    folder.mkdir(exist_ok=True)
    check = None
    if ccx is not None:
        check = solve_with_calculix(result, folder, name=name, paraview={"view": view})
        script = check.files["paraview"]
        print(f"  {check.summary()['program']}, {check.run.time_s:.2f} s: displacements "
              f"within {check.displacement_difference:.1e} of morphoGen's, stresses at the "
              f"nodes within {check.stress_difference:.1e}")  # fmt: skip
        for label, reaction in check.reactions.items():
            ours = check.morphogen_reactions.get(label, np.full(3, np.nan))
            print(f"  reaction of {label}: {np.round(reaction, 4) + 0.0} N (morphoGen "
                  f"{np.round(ours, 4) + 0.0} N)")  # fmt: skip
    else:
        fields = result.write_vtu(folder / f"{name}.vtu")
        script = write_paraview_script(folder / f"{name}_paraview.py", fields,
                                       displacement="displacement", field="nodal_von_mises",
                                       view=view, picture=folder / f"{name}.png",
                                       animation=folder / f"{name}_animation.png")  # fmt: skip
    if paraview is not None:
        run_paraview(script)
        print(f"  drawn by ParaView: {folder / f'{name}.png'} and the frames of its animation")
    else:
        print(f"  to draw it: pvpython {script}")
    return check


# (a) a plate with a central hole, pulled by S at both ends; three points hold its rigid
# motions (3-2-1) and leave it free to contract
W, D, T, S = 100.0, 10.0, 1.0, 10.0


def plate(length: float, name: str, size: float):
    """The plate of a length, meshed, solved by morphoGen; its mesh, result and the
    nodes of the edge of its hole."""
    step = shape_step(out / f"{name}.step", {
        "box": {"size": [length, W, T]},
        "holes": [{"center": [length / 2, W / 2], "radius": D / 2}],
    })  # fmt: skip
    mesh = mesh_cad(step, size=size, order=2, curvature=96)
    result = analyze(mesh, steel, [
        traction({"plane": {"x": "min"}}, [-S, 0.0, 0.0], name="left"),
        traction({"plane": {"x": "max"}}, [S, 0.0, 0.0], name="right"),
        fixed({"point": [0.0, 0.0, 0.0]}, name="a"),
        fixed({"point": [length, 0.0, 0.0]}, components="yz", name="b"),
        fixed({"point": [0.0, W, 0.0]}, components="z", name="c"),
    ], local=False)  # fmt: skip
    nodes = mesh.mesh.nodes
    rim = np.abs(np.hypot(nodes[:, 0] - length / 2, nodes[:, 1] - W / 2) - D / 2) < 1e-6
    return mesh, result, rim


print(f"(a) a square plate {W:g} x {W:g} x {T:g} mm with a hole of {D:g} mm, pulled by "
      f"{S:g} MPa")  # fmt: skip
mesh, result, rim = plate(W, "plate", 3.0)
kt = result.nodal_stresses()[rim, 0].max() / S
print(f"  {mesh.mesh.n_elements} tetrahedra of 10 nodes; morphoGen: Kt = {kt:.3f}, the "
      f"largest von Mises stress {result.nodal_von_mises().max():.4g} MPa")  # fmt: skip
check = chain(result, "plate", "-z")
if check is not None:
    print(f"  CalculiX: Kt = {check.stress[rim, 0].max() / S:.3f}")
mesh, strip, rim = plate(3 * W, "strip", 4.0)
ratio = D / W
heywood = (2 + (1 - ratio) ** 3) / (1 - ratio)  # of the stress far from the hole
print(f"  a strip {3 * W:g} mm long with the same hole: Kt = "
      f"{strip.nodal_stresses()[rim, 0].max() / S:.3f}; an infinite strip, Howland's 3.03 "
      f"and Heywood's {heywood:.3f}")  # fmt: skip

# (b) a cantilever beam clamped at x = 0, loaded by P at x = L
L, B, H, P = 100.0, 10.0, 10.0, 100.0
print(f"(b) a cantilever beam {L:g} x {B:g} x {H:g} mm loaded by {P:g} N at its free end")
mesh = mesh_cad(shape_step(out / "beam.step", {"box": {"size": [L, B, H]}}), size=2.5, order=2)
result = analyze(mesh, steel, [fixed({"plane": {"x": "min"}}, name="clamp"),
                               force({"plane": {"x": "max"}}, [0.0, 0.0, -P], name="load")],
                 local=False)  # fmt: skip
inertia = B * H**3 / 12
bernoulli = P * L**3 / (3 * E * inertia)
kappa = 10 * (1 + NU) / (12 + 11 * NU)  # the shear coefficient of a rectangle (Cowper)
timoshenko = bernoulli + P * L / (kappa * E / (2 * (1 + NU)) * B * H)
nodes = mesh.mesh.nodes
tip = np.abs(nodes[:, 0] - L) < 1e-9
upper = (np.abs(nodes[:, 2] - H) < 1e-9) & (nodes[:, 0] > 0.2 * L) & (nodes[:, 0] < 0.8 * L)
beam = P * (L - nodes[upper, 0]) * (H / 2) / inertia  # the tension of the upper face


def bending(stress) -> float:
    """The largest difference of the bending stress of the upper face from M c / I,
    away from the ends (relative to its largest value there)."""
    return float(np.abs(stress[upper, 0] - beam).max() / beam.max())


print(f"  {mesh.mesh.n_elements} tetrahedra of 10 nodes; morphoGen: the deflection of the "
      f"free end {-result.displacement[tip, 2].mean():.5f} mm (Euler-Bernoulli "
      f"{bernoulli:.5f}, Timoshenko {timoshenko:.5f}); the bending stress of the upper "
      f"face within {bending(result.nodal_stresses()):.2%} of M c / I")  # fmt: skip
check = chain(result, "beam", "+y")
if check is not None:
    print(f"  CalculiX: the deflection {-check.displacement[tip, 2].mean():.5f} mm; the "
          f"bending stress within {bending(check.stress):.2%} of M c / I")  # fmt: skip
