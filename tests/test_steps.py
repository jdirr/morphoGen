"""The solvers that go by steps, along a loading path or in time: each step that they attempt is a
stop and tells the job how far they are (:func:`morphogen.stopping.step`)."""

import math
import re
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import morphogen
from helpers import box_mesh
from morphogen import stopping
from morphogen.homogenization import Material
from morphogen.homogenization.behaviours import Plasticity
from morphogen.image import VoxelImage
from morphogen.stopping import Stopped, stoppable

METAL = Material(young=200.0, poisson=0.3, plasticity=Plasticity(yield_stress=0.2, hardening=10.0))
PATH = {"times": [0.0, 1.0], "increments": 4, "strain": {"11": [0.0, 0.01]}}


def _image(shape=(3, 3, 3), spacing=1.0) -> VoxelImage:
    return VoxelImage(np.zeros(shape, np.uint8), spacing, periodic=True)


# -- a small problem of each solver: the function that builds it returns the one that runs it ----


def _material_point():
    from morphogen.homogenization import simulate_point

    return lambda: simulate_point(METAL, PATH)


def _finite_elements():
    from morphogen.homogenization import NonlinearFEProblem

    problem = NonlinearFEProblem(box_mesh((1, 1, 1)), {0: METAL}, "kubc")
    return lambda: problem.run(PATH)


def _voxels():
    from morphogen.homogenization import NonlinearFFTProblem

    problem = NonlinearFFTProblem(_image(), {0: METAL})
    return lambda: problem.run(PATH)


def _finite_phase_field():
    from morphogen.fracture import PhaseField
    from morphogen.fracture.phasefield_finite import FinitePhaseFieldProblem

    law = PhaseField({0: 0.2}, 1.0, split="volumetric")
    problem = FinitePhaseFieldProblem(_image(), {0: Material(young=1.0, poisson=0.3)}, law)
    return lambda: problem.run(PATH)


def _periodic_element():
    from morphogen.homogenization.periodic_element import PeriodicElement

    element = PeriodicElement(box_mesh((1, 1, 1)), {0: METAL})
    return lambda: element.path(PATH)


def _cohesive_cell():
    from morphogen.fracture import Bilinear, CohesiveCell

    mesh = box_mesh((1, 1, 2), upper=(1, 1, 2), phase=lambda c: (c[:, 2] > 1).astype(int))
    law = Bilinear(1e5, 5.0, 5.0, 0.5, 0.5)
    problem = CohesiveCell(mesh, {0: METAL, 1: METAL}, law)
    return lambda: problem.run(PATH)


def _reduced_model():
    from morphogen.homogenization.ntfa import train_ntfa

    image = VoxelImage(np.eye(3, dtype=np.uint8)[:, :, None].repeat(3, axis=2), 1.0, periodic=True)
    model = train_ntfa(image, {0: METAL, 1: Material(young=50.0, poisson=0.3)}, [PATH], modes=1)
    return lambda: model.run(PATH)


def _phase_field():
    from morphogen.fracture import PhaseField, PhaseFieldProblem

    law = PhaseField({0: 0.01}, 1.0)
    problem = PhaseFieldProblem(_image(), {0: Material(young=1.0, poisson=0.3)}, law)
    return lambda: problem.run(PATH)


def _bar(height=2):
    """A bar of two blocks, its interface, and its ends held apart by a unit displacement."""
    from morphogen.fracture import insert_interfaces
    from morphogen.homogenization.bloch import voxel_tet_mesh

    data = np.zeros((1, 1, height), np.uint8)
    data[:, :, height // 2 :] = 1
    mesh, interfaces = insert_interfaces(voxel_tet_mesh(VoxelImage(data)), "phases")
    z = mesh.nodes[:, 2]
    bottom, top = np.flatnonzero(z < 1e-9), np.flatnonzero(z > height - 1e-9)
    return mesh, interfaces, [(bottom, [0, 1, 2], 0.0), (top, [0, 1, 2], [0.0, 0.0, 1.0])]


def _cohesive_zones():
    from morphogen.fracture import Bilinear, CohesiveProblem

    mesh, interfaces, held = _bar()
    law = Bilinear(1e5, 5.0, 5.0, 0.5, 0.5)
    elastic = Material(young=1000.0, poisson=0.3)
    problem = CohesiveProblem(mesh, interfaces, {0: elastic, 1: elastic}, law)
    return lambda: problem.run(held, load=0.01, steps=4)


def _contact():
    from morphogen.contact import ContactProblem, Obstacle, Surface

    mesh = box_mesh((1, 1, 1), periodic=False)
    z = mesh.nodes[:, 2]
    top, bottom = np.flatnonzero(z > z.max() - 1e-9), Surface.of(mesh, lambda x: x[:, 2] < 1e-9)
    plane = Obstacle.plane(bottom, (0, 0, 0), (0, 0, 1))
    elastic = Material(young=1000.0, poisson=0.3)
    problem = ContactProblem(mesh, {0: elastic}, obstacles=[plane])
    return lambda: problem.run([(top, [0, 1, 2], [0.0, 0.0, -0.01])], steps=4)


def _dissipation_control():
    from morphogen.fracture.control import follow_path
    from morphogen.laminates.delamination import LaminatePlate
    from morphogen.laminates.plies import Ply

    ply = Ply.isotropic("steel", young=1000.0, poisson=0.3, thickness=0.1, density=1.0)
    plate = LaminatePlate(2.0, 1.0, [(ply, 0.0)], 2, 1)
    clamped = [(plate.dofs(plate.select(x=0.0), [0, 1, 2]), 0.0)]
    forces = np.zeros(plate.n_dofs)
    forces[plate.dofs(plate.select(x=2.0), 2)] = 1e-4
    return lambda: follow_path(plate, clamped, steps=4, forces=forces)


BRITTLE = {"young": 450.0, "poisson": 0.3, "strength": 1.0, "toughness": 0.004}


def _bending():
    from morphogen.fracture.bending import BendingSpecimen

    phase = np.ones((20, 6), dtype=int)
    specimen = BendingSpecimen(phase, 0.5, {1: BRITTLE}, length=1.0, span=8.0, center=5.0)
    return lambda: specimen.run(0.01, 4)


def _section():
    from morphogen.fracture.section import SectionSpecimen

    ends = np.zeros((2, 5, 5), dtype=bool)
    ends[0, :, 0] = ends[1, :, -1] = True
    drives = {"bottom": ends[0], "top": ends[1]}
    phase = np.ones((4, 4), dtype=int)
    specimen = SectionSpecimen(phase, 0.5, {1: BRITTLE}, length=1.0, drives=drives)
    motions = {"bottom": np.zeros((4, 2)), "top": np.outer(np.arange(1, 5), [0.0, 1e-4])}
    return lambda: specimen.run(motions, 4)


def _cell_of_the_plane():
    from morphogen.fracture.pfczm import CohesiveSolid, FractureCell

    cell = FractureCell((6, 6), solid=CohesiveSolid(length=0.5))
    return lambda: cell.run(np.ones((6, 6)), 0.0, steps=4, strain=1e-4)


def _generalized_plasticity():
    from morphogen.continua.elasticity import CauchyElasticity
    from morphogen.continua.plasticity import PlasticProblem, SlipCrystal
    from morphogen.mesh.triangles import rectangle_mesh

    law = SlipCrystal(CauchyElasticity.isotropic(2.0, 1.0), (0.0,), 0.01, viscosity=1e-4)
    problem = PlasticProblem(rectangle_mesh((0, 0), (1, 1), (2, 2), order=2, periodic=True), law)
    y = problem.mesh.nodes[:, 1] - 0.5
    macro = problem.space.vector(displacement=np.column_stack([y, np.zeros_like(y)]))
    return lambda: problem.run(np.linspace(0.005, 0.02, 4), macro=macro, periodic=(0, 1))


def _micromorphic():
    from morphogen.micromorphic import Microfoam, MicrofoamProblem

    law = Microfoam(young=2.6, poisson=0.0, c=1.0, F=0.5, relative=(0.0, 1.0, 1.0),
                    micro=(0.0, 0.1), length=0.5)  # fmt: skip
    problem = MicrofoamProblem(box_mesh((1, 2, 1), periodic=False, order=2), law)
    y = problem.mesh.nodes[:, 1]
    start, end = np.flatnonzero(y < 1e-9), np.flatnonzero(y > y.max() - 1e-9)
    return lambda: problem.run([(start, [0, 1, 2], 0.0), (end, 1, 0.01)], steps=4)


def _sheet(engine):
    from morphogen.kirigami import mesh_sheet
    from morphogen.kirigami.plate import PET

    model = engine(mesh_sheet("V6@0,0", 20.0, 10.0, h_cut=2.0, h_far=5.0), PET)
    return lambda: model.run(0.1, steps=4, keep=False)


def _shell():
    from morphogen.kirigami.shell import Shell

    return _sheet(Shell)


def _plate():
    from morphogen.kirigami.plate import Plate

    return _sheet(Plate)


def _membrane():
    from morphogen.kirigami.plate import Membrane

    return _sheet(Membrane)


def _strip():
    """A strip of steel and its elements."""
    from morphogen.laser.mechanics import Membrane
    from morphogen.laser.specimen import Specimen

    strip = Specimen(kind="strip", length=4.0, width=2.0, thickness=0.5, clamped=False, element=1.0)
    mesh = strip.mesh()
    flow = tuple(np.full((len(mesh.quads), 4, 1), v) for v in (2.0, 300.0, 900.0, 0.2))
    return strip, Membrane(mesh, flow, thickness=0.5)


def _tensile_test(end=0.1):
    from morphogen.laser.mechanics import tensile_test

    strip, membrane = _strip()
    return lambda: tensile_test(strip, membrane, max_strain=end)


def _structure_of_membranes(end=0.2):
    from morphogen.laser.structures import load_test

    _, membrane = _strip()
    x = membrane.mesh.nodes[:, 0]
    left, right = np.flatnonzero(x < x.min() + 1e-9), np.flatnonzero(x > x.max() - 1e-9)
    fixed = np.concatenate([2 * left, [2 * left[0] + 1]])
    return lambda: load_test(membrane, fixed, 2 * right, np.ones(len(right)), length=4.0,
                             section=1.0, max_disp=end)  # fmt: skip


def _laser_heat():
    from morphogen.laser.heat import Beam, ThermalProperties, TransientHeat

    solver = TransientHeat((4.0, 4.0), 0.5, ThermalProperties(25.0, 7700.0, 560.0), cell=1.0)
    track = (np.array([[1.0, 2.0], [3.0, 2.0]]), Beam(100.0, 10.0, 0.5, 0.42), None, 0.0)
    return lambda: solver.run([track, track], cooling=100.0)


def _diffusion():
    from morphogen.coupling import transient_diffusion

    return lambda: transient_diffusion(_image((4, 1, 1)), 1.0, [1.0, 2.0], steps=4)


def _oxidation():
    from morphogen.coupling.oxidation import ClosedLoopOxidation, oxidation_field

    image = _image((1, 1, 1), 1e-9)
    return lambda: oxidation_field(image, ClosedLoopOxidation(), [3600.0])


def _heat_species_and_forces():
    from morphogen.coupling import ThermoChemoElastic, ThermoChemoMaterial

    material = ThermoChemoMaterial(young=1.0, poisson=0.3, conductivity=1.0, diffusivity=1.0)
    problem = ThermoChemoElastic(_image((2, 2, 2)), {0: material}, supports={"x-": "clamped"},
                                 activity={"x+": 1.0})  # fmt: skip
    return lambda: problem.run([0.5, 1.0], steps=2)


def _arc_length():
    from morphogen.shells.continuation import arc_length

    def bar(x, factor):  # a truss that snaps through
        return x**3 - 3 * x**2 + 2 * x - factor, np.diag(3 * x**2 - 6 * x + 2), np.ones(1)

    return lambda: arc_length(bar, np.zeros(1), 0.0, increment=0.05, steps=4)


def _part():
    """A bar of a part meshed without its CAD, held at two temperatures."""
    from morphogen.io.cad import CadMesh
    from morphogen.mesh.tetra import TET_FACES
    from morphogen.structures import EffectiveMaterial, ThermalProblem, temperature

    mesh = box_mesh((2, 1, 1), upper=(2.0, 1.0, 1.0), periodic=False)
    faces = mesh.elements[:, TET_FACES].reshape(-1, 3)
    _, first, count = np.unique(np.sort(faces, axis=1), axis=0, return_index=True,
                                return_counts=True)  # fmt: skip
    outer = first[count == 1]
    body = SimpleNamespace(solids=[SimpleNamespace(name="bar")])
    cad = CadMesh(mesh, faces[outer], np.zeros(len(outer), int), outer // 4, outer % 4, body)
    metal = EffectiveMaterial.isotropic(1.0, 0.3, conductivity=1.0, capacity=1.0)
    ends = [temperature({"plane": {"x": side}}, value) for side, value in (("min", 0), ("max", 1))]
    problem = ThermalProblem(cad, metal, ends)
    return lambda: problem.transient(1.0, 4)


def _magnetoelastic():
    from morphogen.homogenization.magnetoelastic import magnetoelastic_response

    iron = Material(young=2e8, poisson=0.3,
                    magnetization={"susceptibility": 20.0, "saturation": 1.6e6})  # fmt: skip
    fields = [[0.0, 0.0, h] for h in (1e4, 2e4, 3e4)]
    mesh = box_mesh((1, 1, 1))
    return lambda: magnetoelastic_response(mesh, {0: iron}, [[0.0] * 6] * 3, fields)


def _tablets():
    from morphogen.models.staggered import InterfaceLaw, StaggeredComposite

    model = StaggeredComposite(tablet_length=4.0, tablet_thickness=1.0, interface_thickness=0.1)
    law = InterfaceLaw(100.0, 3.5, 6.0, 1.5, 3.0)
    return lambda: model.regular_cell().tension(law, steps=10)


#: The solvers of each module that steps
CASES = {
    "homogenization.nonlinear": (_material_point, _finite_elements, _voxels, _periodic_element,
                                 _cohesive_cell, _finite_phase_field),
    "homogenization.ntfa": (_reduced_model,),
    "homogenization.magnetoelastic": (_magnetoelastic,),
    "fracture.phasefield": (_phase_field,),
    "fracture.cohesive": (_cohesive_zones, _contact),
    "fracture.control": (_dissipation_control,),
    "fracture.bending": (_bending,),
    "fracture.section": (_section,),
    "fracture.pfczm": (_cell_of_the_plane,),
    "continua.plasticity": (_generalized_plasticity,),
    "micromorphic.space": (_micromorphic,),
    "kirigami.shell": (_shell,),
    "kirigami.plate": (_plate, _membrane),
    "laser.mechanics": (_tensile_test,),
    "laser.structures": (_structure_of_membranes,),
    "laser.heat": (_laser_heat,),
    "coupling.diffusion": (_diffusion,),
    "coupling.oxidation": (_oxidation,),
    "coupling.thermochemoelastic": (_heat_species_and_forces,),
    "shells.continuation": (_arc_length,),
    "structures.thermal": (_part,),
    "models.staggered": (_tablets,),
}  # fmt: skip


@pytest.mark.parametrize(
    ("module", "build"), [(m, build) for m, builds in CASES.items() for build in builds]
)
def test_a_solver_stops_at_its_steps_and_tells_them(module, build, monkeypatch):
    """Asked to stop beforehand, the solver stops at its first step; asked at its second, there.
    It tells the part of its path behind it, from the start."""
    run, event, told, callers = build(), threading.Event(), [], set()
    step = stopping.step

    def spied(fraction, message=""):
        callers.add(sys._getframe(1).f_globals["__name__"])
        step(fraction, message)

    def report(fraction, message):
        told.append((fraction, message))
        if len(told) == 3:
            event.set()

    monkeypatch.setattr(stopping, "step", spied)
    event.set()
    with stoppable(event, report), pytest.raises(Stopped):
        run()
    assert not told and callers == {f"morphogen.{module}"}
    event.clear()
    with stoppable(event, report), pytest.raises(Stopped):
        run()
    fractions, messages = zip(*told, strict=True)
    assert len(told) == 3 and 0.0 <= fractions[0] < 0.01 and max(fractions) < 1.0
    assert list(fractions) == sorted(fractions) and all(messages)


def test_every_module_that_steps_has_a_case():
    folder = Path(morphogen.__file__).parent
    stepping = {
        ".".join(file.relative_to(folder).with_suffix("").parts)
        for file in folder.rglob("*.py")
        if re.search(r"^\s+stopping\.step\(", file.read_text(encoding="utf-8"), re.M)
    }
    assert stepping - {"coupling.fenicsx"} == set(CASES)  # (DOLFINx is seldom installed)


def _never(*_):
    raise AssertionError("the computation went on")


def test_other_long_loops_stop():
    """The equilibrium of beams, whose Newton iterations are checkpoints, and the growth of a
    crack, at each of its advances."""
    from morphogen.beams.assembly import Assembly, Constraints, solve
    from morphogen.beams.elements import Fibre
    from morphogen.beams.elements import Material as Section
    from morphogen.fracture.lefm import Crack, propagate
    from morphogen.fracture.mixed import KinkedCrack, propagate_kinked
    from morphogen.fracture.surface import SurfaceCrack, propagate_front

    z = np.linspace(0.0, 10.0, 5)
    axes = np.tile(np.eye(3)[:2, None], (1, len(z), 1))
    nodes = np.column_stack([0 * z, 0 * z, z])
    beam = Assembly([Fibre(nodes, *axes, 0.5, Section(1.0, 0.3))])
    pull = np.zeros(beam.n_dofs)
    pull[beam.dof(0, 4, 0, 2)] = 1e-3
    ends = Constraints()
    ends.fixed = {beam.dof(0, 0, f, k): 0.0 for f in range(3) for k in range(3)}
    crack = Crack("straight", (0.0, 1.0, 0.0), (0, 1, 0), 1.0, direction=(1, 0, 0))
    penny = SurfaceCrack.ellipse((0.0, 0.0, 0.0), (0, 0, 1), 1.0)
    law = {0: Material(young=1.0, poisson=0.3)}
    loops = (
        lambda: solve(beam, ends, external=pull),
        lambda: propagate(_never, crack, young=1.0, poisson=0.3, increment=0.1, steps=2),
        lambda: propagate_kinked(_never, KinkedCrack.of(crack), law, [], increment=0.1, steps=2),
        lambda: propagate_front(_never, penny, law, [], increment=0.1, steps=2),
    )
    event = threading.Event()
    event.set()
    for loop in loops:
        with stoppable(event), pytest.raises(Stopped):
            loop()


def test_a_test_that_ends_at_zero_has_its_first_step():
    """Whose part of the path, 0 of 0, is told as nothing done."""
    told = []
    with stoppable(threading.Event(), lambda *step: told.append(step)):
        for run in (_tensile_test(0.0), _structure_of_membranes(0.0)):
            assert len(run().strain) == 2
    assert [fraction for fraction, _ in told] == [0.0, 0.0]


def test_what_a_step_tells_a_job():
    """Nothing outside a job; the innermost job in its thread, its report left with it."""
    stopping.step(0.5, "nothing")
    outer, inner, event = [], [], threading.Event()
    with stoppable(event, lambda *told: outer.append(told)):
        stopping.step(0.25, "one")
        with stoppable(event, lambda *told: inner.append(told)):
            stopping.step(0.5)
        with stoppable(event):  # stopped as the outer job, without a report
            stopping.step(0.75, "nothing")
        stopping.step(1.0, "two")
        event.set()
        with pytest.raises(Stopped):
            stopping.step(1.0, "three")
    stopping.step(1.0, "nothing")
    assert outer == [(0.25, "one"), (1.0, "two")] and inner == [(0.5, "")]


def test_the_steps_of_a_failed_path_are_kept():
    """A micromorphic problem that does not converge: the error carries the steps before it."""
    from morphogen.micromorphic.space import PathResult

    run = _micromorphic()
    problem = next(c.cell_contents for c in run.__closure__ if hasattr(c.cell_contents, "space"))
    assemble, reached = problem._assemble, 0.5

    def limited(values, state, tangent):  # no equilibrium beyond half the load
        residual, data, new = assemble(values, state, tangent)
        beyond = np.abs(values).max() > 0.01 * reached * (1 + 1e-9)
        return (residual * math.nan if beyond else residual), data, new

    problem._assemble = limited
    with pytest.raises(RuntimeError, match="no convergence at load") as failure:
        run()
    partial = failure.value.partial
    assert isinstance(partial, PathResult) and partial.loads[-1] == pytest.approx(reached, abs=1e-3)
    assert len(partial.loads) == len(partial.iterations) == len(partial.reactions) > 2
