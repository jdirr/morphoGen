"""The elastic limits of periodic plates: a homogeneous plate against its closed forms (its
membrane forces and moments to round-off, the parabolic shear converging as the square of
the layers of elements), the linear interaction of a force and a moment, Tresca's and
Rankine's criteria; a sandwich against the classical theory of laminates and Jourawski's
shear (the faces yield in bending, the core in shear); a plate with holes; the
rejections."""

import numpy as np
import pytest

from helpers import box_mesh
from morphogen.homogenization.behaviours import Plasticity
from morphogen.homogenization.materials import Material
from morphogen.homogenization.plate_strength import RESULTANTS, plate_strength
from morphogen.mesh.tetra import TetMesh

H, YIELD = 0.4, 2.0
STEEL = Material(young=10.0, poisson=0.3, plasticity=Plasticity(yield_stress=YIELD))


def _exact(h: float, s: float) -> dict[str, float]:
    """The elastic limits of a homogeneous plate of yield stress s (von Mises): the forces
    s h, the moments s h²/6, their shears over sqrt 3, and the shear forces of the
    parabolic shear (1.5 Q / h at the middle)."""
    root = np.sqrt(3.0)
    return {"N11": s * h, "N22": s * h, "N12": s * h / root, "M11": s * h * h / 6,
            "M22": s * h * h / 6, "M12": s * h * h / (6 * root), "Q1": s * h / (1.5 * root),
            "Q2": s * h / (1.5 * root)}  # fmt: skip


def test_the_elastic_limits_of_a_homogeneous_plate():
    """The limits of a homogeneous plate: its membrane forces and moments to round-off
    (the stresses linear across it, exact on 10-node elements), its shear forces within
    2 % on 8 layers of elements and 0.5 % on 16 (the parabola of the shear piecewise linear,
    above it at the nodes: the limits fall short, as the square of the layers); its
    middle yields first in shear, its faces in bending."""
    errors = []
    for layers in (8, 16):
        cell = box_mesh((2, 2, layers), upper=(0.3, 0.3, H), order=2)
        strength = plate_strength(cell, {0: STEEL})
        limits, exact = strength.limits(), _exact(H, YIELD)
        assert list(limits) == list(RESULTANTS)
        for name in RESULTANTS[:6]:
            assert limits[name] == pytest.approx(exact[name], rel=1e-10)
        assert limits["Q2"] == pytest.approx(limits["Q1"], rel=1e-10)
        errors.append(1 - limits["Q1"] / exact["Q1"])
    assert errors == pytest.approx([0.0192, 0.0051], abs=5e-4)
    shear = strength.critical({"Q1": 1.0})
    assert shear["point"][2] == pytest.approx(H / 2)  # (the middle of the plate)
    bending = strength.critical({"M11": 1.0})
    assert min(bending["point"][2], H - bending["point"][2]) == pytest.approx(0.0, abs=1e-12)
    assert np.max(np.abs(bending["stress"])) == pytest.approx(YIELD, rel=1e-10)


def test_the_interaction_of_a_force_and_a_moment():
    """The elastic domain of a homogeneous plate in the plane of N11 and M11: the stress of
    its faces |N|/h + 6|M|/h² reaches the yield stress on the rhombus |N|/N_y + |M|/M_y = 1,
    point by point to round-off; symmetric (von Mises's criterion is even)."""
    strength = plate_strength(box_mesh((2, 2, 4), upper=(0.3, 0.3, H), order=2), {0: STEEL},
                              shear=False)  # fmt: skip
    assert strength.names == RESULTANTS[:6]
    exact = _exact(H, YIELD)
    border = strength.envelope("N11", "M11", points=24)
    assert np.abs(border[:, 0]) / exact["N11"] + np.abs(border[:, 1]) / exact["M11"] == (
        pytest.approx(np.ones(24), rel=1e-10))  # fmt: skip
    assert strength.factor([-1.0]) == pytest.approx(strength.factor([1.0]), rel=1e-12)


def test_tresca_and_rankine():
    """Tresca's criterion: the in-plane shear N12 of a homogeneous plate yields at s h / 2
    (sqrt 3 / 2 of von Mises's); Rankine's, a brittle plate of tensile strength 1 and
    compressive strength 3: the tension N11 breaks it at 1 h, the compression at 3 h, the
    moment at h²/6 either way, and the negative limits are named."""
    cell = box_mesh((2, 2, 4), upper=(0.3, 0.3, H), order=2)
    tresca = plate_strength(cell, {0: STEEL}, criterion="tresca", shear=False).limits()
    assert tresca["N12"] == pytest.approx(YIELD * H / 2, rel=1e-10)
    assert tresca["N11"] == pytest.approx(YIELD * H, rel=1e-10)
    glass = Material(young=70.0, poisson=0.22)
    rankine = plate_strength(cell, {0: glass}, criterion="rankine", strengths={0: (1.0, 3.0)},
                             shear=False).limits()  # fmt: skip
    assert rankine["N11"] == pytest.approx(H, rel=1e-10)
    assert rankine["-N11"] == pytest.approx(3 * H, rel=1e-10)
    assert rankine["M11"] == pytest.approx(rankine["-M11"]) == pytest.approx(H * H / 6)


def _sandwich(tf: float, c: float, core_layers: int) -> TetMesh:
    """The cell of a sandwich, faces tf thick (two layers of elements each) over a core c
    thick (``core_layers``), phase 1 the faces."""
    h = 2 * tf + c
    levels = np.concatenate([np.linspace(0.0, tf, 3), np.linspace(tf, tf + c, core_layers + 1)[1:],
                             np.linspace(tf + c, h, 3)[1:]])  # fmt: skip
    flat = box_mesh((2, 2, len(levels) - 1), upper=(0.3, 0.3, 1.0), order=1)
    nodes = flat.nodes.copy()
    nodes[:, 2] = np.interp(nodes[:, 2], np.linspace(0.0, 1.0, len(levels)), levels)
    centres = nodes[flat.elements].mean(axis=1)
    phase = ((centres[:, 2] < tf) | (centres[:, 2] > tf + c)).astype(int)
    return TetMesh(nodes, flat.elements, phase, flat.lower, np.array([0.3, 0.3, h]),
                   periodic=True).quadratic()  # fmt: skip


def test_the_elastic_limits_of_a_sandwich():
    """A sandwich of faces of aluminium over a soft core of a low yield stress, their
    Poisson's ratios equal: in bending its faces yield first, at the moment of the
    classical theory of laminates (sigma = E z kappa) to round-off; in shear its core,
    at its middle, at Jourawski's shear force (tau = Q int E z / int E z²) within 1.5e-3
    on 4 layers of elements across the core and 5e-4 on 8."""
    tf, c = 0.05, 0.6
    h = 2 * tf + c
    face = Material(young=70.0, poisson=0.3, plasticity=Plasticity(yield_stress=0.25))
    core = Material(young=0.5, poisson=0.3, plasticity=Plasticity(yield_stress=0.004))
    inertia = 2 * 70.0 * ((h / 2) ** 3 - (c / 2) ** 3) / 3 + 0.5 * 2 * (c / 2) ** 3 / 3
    moment = min(0.25 / (70.0 * h / 2 / inertia), 0.004 / (0.5 * c / 2 / inertia))
    statics = 70.0 * ((h / 2) ** 2 - (c / 2) ** 2) / 2
    shear = min(0.004 / (np.sqrt(3) * (statics + 0.5 * (c / 2) ** 2 / 2) / inertia),
                0.25 / (np.sqrt(3) * statics / inertia))  # fmt: skip
    for layers, tol in ((4, 1.5e-3), (8, 5e-4)):
        strength = plate_strength(_sandwich(tf, c, layers), {0: core, 1: face})
        limits = strength.limits()
        assert limits["M11"] == pytest.approx(moment, rel=1e-10)
        assert strength.critical({"M11": 1.0})["phase"] == 1  # (the faces)
        assert limits["Q1"] == pytest.approx(shear, rel=tol)
        critical = strength.critical({"Q1": 1.0})
        assert critical["phase"] == 0 and critical["point"][2] == pytest.approx(h / 2)


def test_a_plate_with_holes():
    """A plate with square holes of a quarter of its area: the holes concentrate the
    stress — its limit in tension is below the solid's share (h s times the fraction of a
    section across the holes), at the corners of the holes; the strengths given override
    the plasticity of the materials."""
    hole = lambda c: ((np.abs(c[:, 0] - 0.5) < 0.25) & (np.abs(c[:, 1] - 0.5) < 0.25)).astype(int)  # noqa: E731
    cell = box_mesh((8, 8, 2), upper=(1.0, 1.0, 0.2), phase=hole, order=2)
    materials = {0: STEEL, 1: Material(void=True)}
    strength = plate_strength(cell, materials, shear=False)
    limit = strength.limits()["N11"]
    assert limit < 0.5 * YIELD * 0.2  # (the ligaments: half of the width)
    corner = strength.critical({"N11": 1.0})["point"]
    assert np.min(np.abs(corner[:2] - 0.25) % 0.5) == pytest.approx(0.0, abs=1e-12)
    doubled = plate_strength(cell, materials, strengths={0: 2 * YIELD}, shear=False)
    assert doubled.limits()["N11"] == pytest.approx(2 * limit, rel=1e-12)


def test_plate_strength_rejects():
    cell = box_mesh((2, 2, 2), upper=(0.3, 0.3, H), order=2)
    with pytest.raises(ValueError, match="criterion"):
        plate_strength(cell, {0: STEEL}, criterion="mohr")
    with pytest.raises(ValueError, match="strength of phase 0"):
        plate_strength(cell, {0: Material(young=1.0, poisson=0.3)})
    with pytest.raises(ValueError, match="positive strengths"):
        plate_strength(cell, {0: STEEL}, strengths={0: -1.0})
    strength = plate_strength(cell, {0: STEEL}, shear=False)
    with pytest.raises(ValueError, match="among"):
        strength.factor({"Q1": 1.0})
    with pytest.raises(ValueError, match="envelope"):
        strength.envelope("N11", "Q1")


def test_a_run_of_the_elastic_limits(tmp_path):
    """A random laminate of two phases meshed in space, run as configured
    (``plate_strength``, the yield stresses of the plasticity of its materials): its row has
    the elastic limit of each resultant, those of plate_strength on the cell of its
    realization; unsymmetric, its tension bends it, and yields it below the uniform strain
    of the phase whose yield strain is the least (``N11 < eps_y sum E t``); Tresca's
    criterion and the strengths given in the configuration; a phase without a strength
    refused."""
    import csv

    from morphogen.config import ConfigError, load_config
    from morphogen.mesh import conforming_mesh
    from morphogen.pipeline import run
    from morphogen.seeding import derive_seed
    from test_plates import needs_mmg

    if needs_mmg.args[0]:
        pytest.skip(needs_mmg.kwargs["reason"])
    plastic = {0: {"young": 10.0, "poisson": 0.3, "plasticity": {"yield": 0.02}},
               1: {"young": 40.0, "poisson": 0.3, "plasticity": {"yield": 0.05}}}  # fmt: skip
    data = {"model": {"type": "random_laminate", "thickness": 0.3, "spacing": 0.5, "axis": 2},
            "domain": {"size": [1.0, 1.0, 1.6], "periodic": True}, "seed": 3,
            "mesh": {"size": 0.25},
            "homogenization": {"method": "fe", "boundary_conditions": ["periodic"],
                               "properties": ["plate_strength"], "materials": plastic},
            "outputs": {"directory": str(tmp_path / "out"), "name": "laminate"}}  # fmt: skip
    run(load_config(data, base_dir=tmp_path))
    with open(tmp_path / "out" / "results.csv", encoding="utf-8", newline="") as stream:
        row = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v}
    limits = {k.removeprefix("plate_strength.periodic."): v for k, v in row.items()
              if k.startswith("plate_strength.periodic.")}  # fmt: skip
    assert set(limits) == set(RESULTANTS)
    config = load_config(data, base_dir=tmp_path)  # its realization, meshed as the run does
    micro = config.model.generate(config.domain, derive_seed(config.seed, 0))
    cell = conforming_mesh(micro, **config.mesh.kwargs(set()))
    direct = plate_strength(cell, config.homogenization.materials).limits()
    for name, value in direct.items():
        assert limits[name] == pytest.approx(value, rel=1e-9)
    strain = min(0.02 / 10.0, 0.05 / 40.0)  # (phase 1 yields first under a uniform strain)
    assert limits["N11"] < strain * (10.0 * 1.0 + 40.0 * 0.6)
    assert 0.0 < limits["Q1"] < limits["N11"]
    data["homogenization"]["strength"] = {"criterion": "tresca", "strengths": {0: 0.04, 1: 0.1}}
    config = load_config(data, base_dir=tmp_path)
    assert config.homogenization.strength == {"criterion": "tresca",
                                              "strengths": {0: 0.04, 1: 0.1}}  # fmt: skip
    data["homogenization"]["strength"] = None
    data["homogenization"]["materials"][1].pop("plasticity")
    with pytest.raises(ConfigError, match="strength of phase 1"):
        load_config(data, base_dir=tmp_path)
