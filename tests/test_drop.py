"""Drop tests (morphogen.dynamics.drop): the estimate against the closed forms of a mass on a
spring (elastic, under its weight), and of a relaxing spring against the integration of its
equations; many stiffnesses at once; the peak and the end of the contact; the striker and its
measures; a relaxing frame in time (one beam, large rotations, steps); the striker driving
finite elements, a body in contact and frames of struts against the estimate in small strains,
its energy balance in large rotations; the errors, the command line."""

from __future__ import annotations

import json
import math
from itertools import permutations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from morphogen.cli import main
from morphogen.contact import ContactProblem, Obstacle, Surface
from morphogen.dynamics import (
    DropResult,
    Striker,
    drop_estimate,
    drop_screen,
    drop_test,
    wave_time,
)
from morphogen.dynamics.drop import StrikerMotion
from morphogen.homogenization import Material
from morphogen.homogenization.harmonic import PronySeries
from morphogen.homogenization.laws import Viscoelasticity, relaxation_terms
from morphogen.homogenization.nonlinear import NonlinearFEProblem
from morphogen.lattices.buckling import StrutFrame
from morphogen.lattices.nonlinear import NonlinearFrame
from morphogen.mesh.tetra import TetMesh

#: A solid that loses 70 % of its modulus in about a contact
RELAXING = ((0.3, 1e-3), (0.4, 1e-2))
MEASURES = ("peak force", "impulse", "largest stroke", "time in contact", "restitution")


def test_elastic_specimen():
    k, striker = 1e5, Striker(0.2, 1.5)
    drop = drop_estimate(k, striker)
    omega = math.sqrt(k / 0.2)
    assert drop.rebounds and drop.contact_time == pytest.approx(math.pi / omega, rel=1e-10)
    assert drop.peak_force == pytest.approx(1.5 * math.sqrt(k * 0.2), rel=1e-12)
    assert drop.peak_time == pytest.approx(0.5 * math.pi / omega, rel=1e-6)
    assert drop.impulse == pytest.approx(2.0 * striker.momentum, rel=1e-10)
    assert drop.max_stroke == pytest.approx(1.5 / omega, rel=1e-8)
    assert drop.restitution == pytest.approx(1.0) and abs(drop.absorbed_energy) < 1e-12
    x = 1.5 / omega * np.sin(omega * drop.times)
    assert drop.stroke == pytest.approx(x, abs=1e-14)
    assert drop.force[1:-1] == pytest.approx(k * x[1:-1])
    # under its weight: m x'' = m g - k x
    heavy = drop_estimate(k, {"mass": 0.2, "speed": 1.5, "gravity": 9.81})
    rest = 0.2 * 9.81 / k
    swing = math.hypot(rest, 1.5 / omega)
    assert heavy.peak_force == pytest.approx(k * (rest + swing), rel=1e-10)
    assert heavy.impulse == pytest.approx(0.2 * (3.0 + 9.81 * heavy.contact_time), rel=1e-9)
    assert heavy.absorbed_energy == pytest.approx(0.0, abs=1e-10)
    # normalized: N I* = 2 for an elastic rebound, F* = l √(k / m) / (N v)
    star = drop.normalized(size=0.01, layers=4)
    assert star["impulse"] == pytest.approx(0.5)
    assert star["peak_force"] == pytest.approx(0.01 * omega / (4 * 1.5))
    assert star["transmission"] == pytest.approx(0.5 * (star["impulse"] + star["peak_force"]))


def _integrated(k, striker, relaxation):
    """The same impact by a Runge-Kutta scheme, until the force vanishes."""
    g, tau = (np.array(c) for c in zip(*relaxation, strict=True))
    force = lambda y: k * ((1.0 - g.sum()) * y[0] + g @ y[3:])  # noqa: E731

    def rates(_, y):
        f = force(y)
        return np.r_[y[1], striker.gravity - f / striker.mass, f, y[1] - y[3:] / tau]

    def over(t, y):
        return force(y) + (t < 1e-7)

    over.terminal, over.direction = True, -1
    return solve_ivp(rates, (0, 1), [0, striker.speed, 0] + [0.0] * len(g), events=over,
                     rtol=1e-11, atol=1e-14, dense_output=True), force  # fmt: skip


def test_relaxing_specimen():
    relaxation = ((0.05, 3e-2), (0.3, 2e-3), (0.6, 1.8e-4))
    striker = Striker(0.2, 1.0, 9.81)
    run, force = _integrated(2e5, striker, relaxation)
    drop = drop_estimate(2e5, striker, relaxation)
    y = run.sol(np.linspace(0, run.t[-1], 100_001))
    assert drop.contact_time == pytest.approx(run.t[-1], rel=1e-9)
    assert drop.peak_force == pytest.approx(max(force(c) for c in y.T[::50]), rel=1e-6)
    assert drop.impulse == pytest.approx(run.y[2, -1], rel=1e-9)
    assert drop.rebound_speed == pytest.approx(-run.y[1, -1], rel=1e-8)
    assert drop.max_stroke == pytest.approx(y[0].max(), rel=1e-7)
    # the energy is that of the force along the stroke
    work = np.trapezoid(drop.force, drop.stroke)
    assert drop.absorbed_energy == pytest.approx(work, rel=1e-4)
    # so fast that nothing relaxes, so slow that all has: elastic, of either stiffness
    fast = drop_estimate(1e9, Striker(1e-9, 1.0), relaxation)
    assert fast.peak_force == pytest.approx(math.sqrt(1e9 * 1e-9), rel=1e-4)
    slow = drop_estimate(1.0, Striker(1e4, 1.0), relaxation)
    assert slow.peak_force == pytest.approx(math.sqrt(0.05 * 1e4), rel=1e-3)
    # a striker on a solid that relaxes to little may stay on it
    stays = drop_estimate(50.0, Striker(1.0, 0.01, 9.81), ((0.9, 0.2),), duration=40.0)
    assert not stays.rebounds and stays.contact_time == math.inf and stays.rebound_speed == 0.0
    assert stays.force[-1] == pytest.approx(9.81, rel=0.01)


def test_many_stiffnesses_at_once():
    striker = Striker(0.2, 1.0, 9.81)
    stiffnesses = np.geomspace(1e3, 1e6, 7)
    screen = drop_screen(stiffnesses, striker, RELAXING)
    for i, k in enumerate(stiffnesses):
        one = drop_estimate(k, striker, RELAXING)
        for name, values in screen.items():
            if name == "contact_time" and not one.rebounds:
                assert values[i] == math.inf
            else:
                assert values[i] == pytest.approx(getattr(one, name), rel=1e-6, abs=1e-9)
    # the softest specimen passes on the least force
    assert np.all(np.diff(screen["peak_force"]) > 0)
    with pytest.raises(ValueError, match="stiffnesses"):
        drop_screen([1.0, 0.0], striker)


def test_terms_of_a_relaxation():
    series = PronySeries(relaxed=2.0, weights=np.array([3.0, 5.0]), times=np.array([1.0, 2.0]),
                         error=0.0)  # fmt: skip
    g, tau = relaxation_terms(series)
    assert g == pytest.approx([0.3, 0.5]) and tau == pytest.approx([1.0, 2.0])
    visco = Viscoelasticity(shear=RELAXING, bulk=RELAXING)
    assert relaxation_terms(visco)[0] == pytest.approx([0.3, 0.4])
    assert relaxation_terms([{"g": 0.3, "tau": 1.0}])[1] == pytest.approx([1.0])
    assert len(relaxation_terms(None)[0]) == 0
    with pytest.raises(ValueError, match="relax alike"):
        relaxation_terms(Viscoelasticity(shear=RELAXING))
    for bad in ([(0.0, 1.0)], [(0.3, -1.0)], [(0.7, 1.0), (0.5, 1.0)]):
        with pytest.raises(ValueError, match="relaxation"):
            relaxation_terms(bad)


def test_striker():
    striker = Striker.from_height(2.0, 0.5)
    assert striker.speed == pytest.approx(math.sqrt(9.81)) and striker.weight == 2 * 9.81
    assert striker.energy == pytest.approx(9.81) and striker.momentum == 2 * striker.speed
    assert Striker.from_config(striker.to_config()) == striker
    assert Striker.from_config({"mass": 2.0, "height": 0.5}) == striker
    for bad, words in (
        ({"mass": 1.0}, "speed or the height"),
        ({"mass": 1.0, "speed": 1.0, "height": 1.0}, "speed or the height"),
        ({"mass": 1.0, "speed": 1.0, "colour": 1}, "unknown"),
        ({"mass": 0.0, "speed": 1.0}, "mass > 0"),
        ({"mass": 1.0, "speed": 1.0, "gravity": -1.0}, "gravity"),
        (3.0, "mapping"),
    ):
        with pytest.raises(ValueError, match=words):
            Striker.from_config(bad)
    with pytest.raises(ValueError, match="height"):
        Striker.from_height(1.0, 0.0)
    with pytest.raises(ValueError, match="stiffness"):
        drop_estimate(0.0, striker)
    with pytest.raises(ValueError, match="duration"):
        drop_estimate(1.0, striker, duration=0.0)
    # a wave there and back along a steel bar of 1 m
    assert wave_time(1.0, 210e9, 7850.0) == pytest.approx(2 / 5172.2, rel=1e-4)
    with pytest.raises(ValueError, match="wave_time"):
        wave_time(1.0, 0.0, 1.0)


def test_result_from_samples():
    """The peak between the samples; the rows."""
    t = np.linspace(0, math.pi, 21)
    drop = DropResult(Striker(1.0, 1.0), t, np.sin(t), np.sin(t), np.cos(t), rebounds=True)
    assert drop.peak_force == pytest.approx(1.0) and drop.peak_time == pytest.approx(math.pi / 2)
    shifted = DropResult(Striker(1.0, 1.0), t + 0.05, np.sin(t + 0.05), t, t)
    assert shifted.peak_force == pytest.approx(1.0, abs=2e-5)
    rows = drop.rows()
    assert len(rows) == 21 and set(rows[0]) == {"time", "force", "stroke", "speed"}
    assert drop.summary()["impulse / momentum"] == pytest.approx(2.0, rel=3e-3)


def test_motion_of_the_striker():
    """Verlet's scheme on a spring: of second order, and it says when its steps are coarse."""
    exact = drop_estimate(1.0, Striker(1.0, 1.0))
    errors = []
    for steps in (20, 40, 80):
        motion = StrikerMotion(Striker(1.0, 1.0))
        dt = math.pi / steps
        t = dt
        while not motion.advance(t, motion.position(t)):
            t += dt
        drop = motion.result()
        assert drop.rebounds and "warning" not in drop.info
        errors.append(abs(drop.contact_time - exact.contact_time))
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.1)
    assert errors[1] / errors[2] == pytest.approx(4.0, rel=0.1)
    motion = StrikerMotion(Striker(1.0, 1.0))
    motion.advance(0.8, motion.position(0.8))
    motion.advance(1.6, 5.0 * motion.position(1.6))
    assert "more steps" in motion.result().info["warning"]


# -- with a model of the specimen -------------------------------------------------------------


def _bar(shape=(2, 2, 4), size=(1.0, 1.0, 2.0)):
    """A bar of tetrahedra (Kuhn's six per brick) and its mesh in a box larger across it."""
    n = np.array(shape)
    axes = [np.linspace(0, s, k + 1) for s, k in zip(size, n, strict=True)]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    bricks = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    tets = []
    for p in permutations(range(3)):
        corners = [bricks]
        for a in p:
            corners.append(corners[-1] + np.eye(3, dtype=int)[a])
        t = np.stack([(c[:, 0] * (n[1] + 1) + c[:, 1]) * (n[2] + 1) + c[:, 2] for c in corners], 1)
        tets.append(t if np.linalg.det(np.eye(3)[list(p)]) > 0 else t[:, [0, 2, 1, 3]])
    tets = np.vstack(tets)
    lower, upper = np.array([-1.0, -1.0, 0.0]), np.array([2.0, 2.0, size[2]])
    return TetMesh(nodes, tets, np.ones(len(tets), dtype=int), lower, upper)


def _close(drop, reference, rel):
    a, b = drop.summary(), reference.summary()
    for name in MEASURES:
        assert a[name] == pytest.approx(b[name], rel=rel), name


@pytest.mark.parametrize("kinematics", ["small", "finite"])
def test_finite_elements(kinematics):
    """A bar of one viscoelastic solid between frictionless platens, in small strains."""
    solid = Material(young=100.0, poisson=0.3,
                     viscoelasticity={"shear": RELAXING, "bulk": RELAXING})  # fmt: skip
    problem = NonlinearFEProblem(_bar(), {1: solid}, "mixed", kinematics=kinematics)
    striker = Striker(2e-6, 1.0)
    drop = drop_test(problem, striker, steps=40)
    assert drop.info["stiffness"] == pytest.approx(50.0, rel=1e-5) and drop.info["height"] == 2.0
    _close(drop, drop_estimate(50.0, striker, RELAXING), 2e-3)
    # the response holds the path of the box: its strain is that of the striker
    assert drop.response.strain[-1, 2] == pytest.approx(-drop.response.path.values[-1][2] * -1)
    assert -drop.response.strain[5, 2] * 2.0 == pytest.approx(drop.stroke[5], rel=1e-9)
    if kinematics == "small":  # stopped early, by the caller
        short = drop_test(problem, striker, steps=40, stop=lambda t, x, f: t > 1e-4)
        assert not short.rebounds and 1e-4 < short.times[-1] < 1.3e-4
        held = drop_test(problem, striker, steps=4, lateral="fixed", duration=5e-5)
        assert held.info["stiffness"] == pytest.approx(50.0, rel=1e-5)  # a box larger than it


def test_body_in_contact():
    """The same bar as a body with an obstacle out of its reach; glued to the platens it is
    stiffer; and pushed onto an obstacle it stiffens on the way."""
    solid = Material(young=100.0, poisson=0.3,
                     viscoelasticity={"shear": RELAXING, "bulk": RELAXING})  # fmt: skip
    mesh = _bar()
    top = Surface.of(mesh, lambda c: c[:, 2] > 2.0 - 1e-9)
    far = Obstacle.plane(top, (0, 0, 9.0), (0, 0, -1.0))
    striker = Striker(2e-6, 1.0)
    body = ContactProblem(mesh, {1: solid}, obstacles=[far])
    drop = drop_test(body, striker, steps=40, tol=1e-8)
    assert drop.info["model"] == "contact"
    _close(drop, drop_estimate(50.0, striker, RELAXING), 2e-3)
    glued = drop_test(body, striker, steps=4, lateral="fixed", duration=5e-5)
    assert glued.info["stiffness"] > 51.0


def _zigzag(pieces=6):
    nodes = np.array([[0.0, 0, 0], [1.0, 0, 1.0], [0.0, 0, 2.0]])
    frame = StrutFrame(nodes, np.array([[0, 1], [1, 2]]), 0.05, 100.0, 0.3, 1.0)
    frame = NonlinearFrame(frame, pieces, joints="none")
    fixed = {frame.dof(n, c): 0.0 for n in (0, 2) for c in (0, 1)}
    fixed.update({frame.dof(0, 2): 0.0, frame.dof(0, 5): 0.0})
    return frame, fixed, {frame.dof(2, 2): -1.0}


def test_frame_that_relaxes():
    """The force of a relaxing frame held at a large displacement falls as its solid does,
    though it turns: F(t) / F(0) = E(t) / E(0), its shape unchanged."""
    frame, fixed, driven = _zigzag()
    elastic = frame.path(fixed, driven, 0.8, steps=10)
    sudden = 1e-9
    held = frame.march(fixed, driven, lambda t: 0.8 * min(t / sudden, 1.0), duration=sudden,
                       steps=10, relaxation=RELAXING)  # fmt: skip
    assert held.force[-1] == pytest.approx(elastic.force[-1], rel=1e-5)
    assert held.translations[-1] == pytest.approx(elastic.translations[-1], abs=1e-6)
    # pushed for 2 ms, then held: against the hereditary integral of the elastic forces
    course = lambda t: 0.8 * min(t / 2e-3, 1.0)  # noqa: E731
    path = frame.march(fixed, driven, course, duration=2e-2, steps=100, relaxation=RELAXING)
    slow = frame.march(fixed, driven, course, duration=2e-2, steps=100)
    assert path.info["converged"] and path.info["terms"] == 2
    assert path.times[-1] == pytest.approx(2e-2)
    assert slow.force[-1] == pytest.approx(elastic.force[-1], rel=1e-6)
    assert path.lam == pytest.approx([course(t) for t in path.times])
    relaxed = path.force[-1] / slow.force[-1]
    assert relaxed == pytest.approx(0.3 + 0.4 * math.exp(-1.9), rel=0.02)
    assert np.all(np.diff(path.force[12:]) < 0)
    # the frame is left as it was
    assert not frame.rest.any()
    again = frame.path(fixed, driven, 0.8, steps=10)
    assert again.force == pytest.approx(elastic.force, rel=1e-12)


def test_beam_that_relaxes_in_tension():
    """One beam pulled at a constant speed: the closed form of a Maxwell solid."""
    line = StrutFrame(np.array([[0.0, 0, 0], [0, 0, 1.0]]), np.array([[0, 1]]), 0.1, 50.0, 0.3, 1.0)
    frame = NonlinearFrame(line, 2, joints="none")
    fixed = {frame.dof(0, c): 0.0 for c in range(6)}
    fixed.update({frame.dof(1, c): 0.0 for c in (0, 1, 3, 4, 5)})
    speed, area = 1e-3, math.pi * 0.01
    path = frame.march(fixed, {frame.dof(1, 2): 1.0}, lambda t: speed * t, duration=2.0,
                       steps=20, relaxation=[(0.6, 0.5)])  # fmt: skip
    t = path.times
    exact = 50.0 * area * speed * (0.4 * t + 0.6 * 0.5 * (1.0 - np.exp(-t / 0.5)))
    assert path.force == pytest.approx(exact, rel=1e-6)
    with pytest.raises(ValueError, match="march"):
        frame.march(fixed, {frame.dof(1, 2): 1.0}, lambda t: t, duration=0.0)


def test_frame_under_a_striker():
    frame, fixed, driven = _zigzag()
    tap = Striker(1e-4, 0.005)
    drop = drop_test(frame, tap, fixed=fixed, driven=driven, relaxation=RELAXING, steps=40)
    assert drop.info["model"] == "frame"
    _close(drop, drop_estimate(drop.info["stiffness"], tap, RELAXING), 4e-3)
    # in large rotations: an elastic frame gives back all the energy, less than linear forces
    blow = Striker(1e-4, 1.0)
    drop = drop_test(frame, blow, fixed=fixed, driven=driven, steps=60)
    linear = drop_estimate(drop.info["stiffness"], blow)
    assert drop.max_stroke > 0.4 and drop.peak_force < 0.9 * linear.peak_force
    assert drop.restitution == pytest.approx(1.0, abs=5e-3)
    assert drop.impulse == pytest.approx(2.0 * blow.momentum, rel=5e-3)
    assert np.trapezoid(drop.force, drop.stroke) == pytest.approx(0.0, abs=5e-3 * blow.energy)
    # the lowest nodes held, the highest ones driven by default
    default = drop_test(frame, tap, lateral="fixed", fixed={frame.dof(0, 5): 0.0}, steps=10)
    assert default.info["stiffness"] == pytest.approx(drop.info["stiffness"], rel=1e-6)


def test_errors():
    frame, fixed, driven = _zigzag(2)
    striker = Striker(1.0, 1.0)
    for options, words in (
        ({"axis": "w"}, "axis"),
        ({"lateral": "loose"}, "lateral"),
        ({"steps": 2}, "steps"),
        ({"duration": 0.0}, "duration"),
    ):
        with pytest.raises(ValueError, match=words):
            drop_test(frame, striker, fixed=fixed, driven=driven, **options)
    with pytest.raises(TypeError, match="drop test"):
        drop_test(object(), striker)


def test_command_line(tmp_path, capsys):
    table = tmp_path / "drop.csv"
    assert main(["drop", "--stiffness", "1e5", "--mass", "0.2", "--speed", "1", "--gravity", "0",
                 "--json", "-o", str(table)]) == 0  # fmt: skip
    out = json.loads(capsys.readouterr().out)
    assert out["peak force"] == pytest.approx(math.sqrt(0.2 * 1e5)) and table.is_file()
    assert main(["drop", "--modulus", "1e6", "--area", "1e-3", "--height", "1e-2", "--mass", "0.2",
                 "--fall", "0.1", "--relaxation", "0.4:2e-3", "0.3:5e-2"]) == 0  # fmt: skip
    assert "restitution" in capsys.readouterr().out
    assert main(["drop", "--mass", "0.2", "--speed", "1"]) == 2
    assert "--stiffness" in capsys.readouterr().err
    assert (
        main(["drop", "--stiffness", "1", "--mass", "1", "--speed", "1", "--relaxation", "a"]) == 2
    )
