"""The collapse of periodic plates: the limit loads of the cell of a plate, its phases
perfectly plastic, and the plastic moments of its yield lines
(morphogen.homogenization.plate_collapse, theory.md §133 and §134)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from helpers import box_mesh
from morphogen.homogenization.behaviours import Plasticity
from morphogen.homogenization.materials import Material
from morphogen.homogenization.plate_collapse import (
    COLLAPSE_RESULTANTS,
    collapse_entries,
    collapse_entry_names,
    plate_collapse,
)

H, YIELD = 0.4, 2.0
STEEL = Material(young=10.0, poisson=0.3, plasticity=Plasticity(yield_stress=YIELD))


def _layered_factor(levels, strengths, n: float, m: float, reference: float) -> float:
    """The exact load factor of the collapse of a layered plate (layers between ``levels``,
    of uniform ``strengths``) under the forces ``n`` along x and the moments ``m`` about x
    (about the plane ``reference``), the others zero: the least, over the plastic neutral
    axes ``z_c``, of the power of the uniaxial flow ``|z - z_c|`` over that of the loads
    (the membrane flow, ``z_c`` at infinity, included). The uniaxial stresses are statically
    admissible and the uniaxial flow kinematically: the bound is exact."""

    def power(zc: float) -> float:
        out = 0.0
        for a, b, s in zip(levels[:-1], levels[1:], strengths, strict=True):
            if zc <= a:
                out += s * ((b - zc) ** 2 - (a - zc) ** 2) / 2
            elif zc >= b:
                out += s * ((zc - a) ** 2 - (zc - b) ** 2) / 2
            else:
                out += s * ((zc - a) ** 2 + (b - zc) ** 2) / 2
        return out

    def ratio(zc: float) -> float:
        loads = abs(n * (reference - zc) + m)
        return power(zc) / loads if loads > 0 else np.inf

    h = levels[-1] - levels[0]
    grid = np.linspace(levels[0] - 20 * h, levels[-1] + 20 * h, 20001)
    values = np.array([ratio(z) for z in grid])
    k = int(np.argmin(values))
    best = minimize_scalar(ratio, bounds=(grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]),
                           method="bounded", options={"xatol": 1e-13})  # fmt: skip
    membrane = sum(s * (b - a) for a, b, s in zip(levels[:-1], levels[1:], strengths, strict=True))
    return min(best.fun, values[k], membrane / abs(n) if n else np.inf)


def test_the_collapse_of_a_homogeneous_plate():
    """A homogeneous plate (von Mises): its forces at their elastic limits, s h and s h /
    sqrt 3 (within the tolerance of Newton's iteration, the other resultants held to it),
    its moments at the plastic moments of its section, s h²/4 and s h²/(4 sqrt 3)
    (Ilyushin's), one and a half times their elastic limits; each path rises; a mesh of
    4-node elements is made of 10-node ones."""
    root = np.sqrt(3.0)
    exact = {"N11": YIELD * H, "N22": YIELD * H, "N12": YIELD * H / root,
             "M11": YIELD * H * H / 4, "M22": YIELD * H * H / 4,
             "M12": YIELD * H * H / (4 * root)}  # fmt: skip
    result = plate_collapse(box_mesh((1, 1, 8), upper=(0.3, 0.3, H), order=2), {0: STEEL})
    assert tuple(result.limits) == COLLAPSE_RESULTANTS and all(result.settled.values())
    for name, value in exact.items():
        tol = 1e-6 if name[0] == "N" else 1e-5  # (the forces: within the tolerance of Newton)
        assert result.limits[name] == pytest.approx(value, rel=tol)
        assert result.reserve[name] == pytest.approx(1.0 if name[0] == "N" else 1.5, rel=tol)
        path = result.paths[name]
        rises = np.diff(path["resultants"][:, COLLAPSE_RESULTANTS.index(name)])
        assert np.all(rises >= -1e-6 * value)  # (it rises, within the tolerance of Newton)
        others = np.delete(path["resultants"], COLLAPSE_RESULTANTS.index(name), axis=1)
        assert np.abs(others).max() < 1e-6 * value  # (the others held at zero)
    linear = plate_collapse(box_mesh((1, 1, 8), upper=(0.3, 0.3, H)), {0: STEEL},
                            resultants=("M11",))  # fmt: skip
    assert linear.limits["M11"] == pytest.approx(result.limits["M11"], rel=1e-12)


def test_the_domain_of_the_limit_loads_of_a_homogeneous_plate():
    """The boundary of the domain of the limit loads of a homogeneous plate in the plane of
    N11 and M11 (the others zero): (N / N0)² + |M| / M0 = 1 within 5e-4 on 16 layers of
    elements (the plastic neutral axis within an element: within 2e-3 on 8 layers), the
    elastic domain — the rhombus |N| / N0 + |M| / Me = 1 — within it."""
    n0, m0 = YIELD * H, YIELD * H * H / 4
    result = plate_collapse(box_mesh((1, 1, 16), upper=(0.3, 0.3, H), order=2), {0: STEEL},
                            resultants=("N11",), envelope=("N11", "M11"), points=12)  # fmt: skip
    assert result.envelope.shape == (12, 2) and result.envelope_names == ("N11", "M11")
    error = (result.envelope[:, 0] / n0) ** 2 + np.abs(result.envelope[:, 1]) / m0 - 1.0
    assert np.abs(error).max() < 5e-4
    np.testing.assert_allclose(result.envelope[6:], -result.envelope[:6])
    elastic = result.elastic_envelope
    assert np.all((elastic[:, 0] / n0) ** 2 + np.abs(elastic[:, 1]) / m0 <= 1.0 + 1e-9)
    assert np.abs(elastic[:, 0] / n0).max() == pytest.approx(1.0, rel=1e-9)
    assert np.abs(elastic[:, 1] / m0).max() == pytest.approx(2.0 / 3.0, rel=1e-9)


def test_the_collapse_of_a_sandwich_does_not_depend_on_its_elasticity():
    """A sandwich, its skins and its core perfectly plastic: its forces and moments at those
    of its skins and core fully plastic, s t (c + t) + sc c² / 4 for the moment, whatever the
    stiffness of its core — which changes its first yield, and so its reserve."""
    t, c, core_yield = 0.05, 0.3, 0.1

    def core_of(x):
        return np.where(np.abs(x[:, 2] - (t + c / 2)) < c / 2, 1, 0)

    cell = box_mesh((1, 1, 8), upper=(0.3, 0.3, c + 2 * t), order=2, phase=core_of)
    moment = YIELD * t * (c + t) + core_yield * c * c / 4
    exact = {"N11": YIELD * 2 * t + core_yield * c, "M11": moment, "M12": moment / np.sqrt(3.0)}
    reserves = []
    for core_young in (0.1, 1.0):
        core = Material(young=core_young, poisson=0.2,
                        plasticity=Plasticity(yield_stress=core_yield))  # fmt: skip
        result = plate_collapse(cell, {0: STEEL, 1: core}, resultants=tuple(exact))
        for name, value in exact.items():
            assert result.limits[name] == pytest.approx(value, rel=1e-3)
        reserves.append(result.reserve["M11"])
    assert reserves[0] == pytest.approx(1.199, abs=2e-3)
    assert reserves[1] == pytest.approx(1.742, abs=2e-3)


def test_the_collapse_of_an_unsymmetric_laminate():
    """A bilayer, its strong layer below: under a force along x alone (its moment about the
    middle zero) the lower part of the strong layer is compressed — 0.4392 rather than the
    squash load 0.6 —, under a moment alone its plastic neutral axis is at the interface;
    the rays of the plane of N11 and M11 on the boundary of the exact domain (the uniaxial
    flow of a layered plate) within 3e-3 on 8 layers of elements."""
    t1, t2, s1, s2 = 0.1, 0.3, 3.0, 1.0
    cell = box_mesh((1, 1, 8), upper=(0.3, 0.3, t1 + t2), order=2,
                    phase=lambda x: np.where(x[:, 2] < t1, 0, 1))  # fmt: skip
    materials = {
        0: Material(young=20.0, poisson=0.3, plasticity=Plasticity(yield_stress=s1)),
        1: Material(young=5.0, poisson=0.35, plasticity=Plasticity(yield_stress=s2)),
    }
    result = plate_collapse(cell, materials, resultants=("N11", "M11"),
                            envelope=("N11", "M11"), points=8)  # fmt: skip
    levels, strengths, middle = [0.0, t1, t1 + t2], [s1, s2], 0.5 * (t1 + t2)
    assert _layered_factor(levels, strengths, 1.0, 0.0, middle) == pytest.approx(0.4392, abs=1e-4)
    assert result.limits["N11"] == pytest.approx(
        _layered_factor(levels, strengths, 1.0, 0.0, middle), rel=1e-3
    )
    assert result.limits["M11"] == pytest.approx(
        _layered_factor(levels, strengths, 0.0, 1.0, middle), rel=1e-5
    )
    at_moment = result.paths["M11"]["resultants"][-1]
    assert abs(at_moment[0]) < 1e-6 * result.limits["N11"]  # (its force held at zero)
    for n, m in result.envelope:
        assert _layered_factor(levels, strengths, n, m, middle) == pytest.approx(1.0, abs=3e-3)


def test_the_collapse_of_a_plate_with_holes():
    """A plate with square holes half its period wide: its tension at collapse between the
    net section of its ligaments (a lower bound: the uniaxial stress in the strips between
    the rows of holes) and the plate without holes, 2.7 % above the first on 4 x 4 cells of
    elements across the period; its reserves above one (the corners of the holes yield
    first)."""
    cell = box_mesh((4, 4, 2), upper=(1.0, 1.0, 0.2), order=2,
                    phase=lambda x: np.where((np.abs(x[:, 0] - 0.5) < 0.25)
                                             & (np.abs(x[:, 1] - 0.5) < 0.25), 1, 0))  # fmt: skip
    result = plate_collapse(cell, {0: STEEL, 1: Material(void=True)}, resultants=("N11", "M11"))
    net = YIELD * 0.2 * 0.5
    assert net <= result.limits["N11"] <= 1.03 * net
    assert 0.5 * YIELD * 0.04 / 4 <= result.limits["M11"] <= YIELD * 0.04 / 4
    assert result.reserve["N11"] > 1.2 and result.reserve["M11"] > 1.5


def test_the_collapse_with_an_anisotropic_phase():
    """A cubic phase given its strength: its limit loads those of its strength alone (the
    collapse takes the isotropic moduli of its mean stiffness), its first yield that of its
    own stiffness."""
    cubic = Material.cubic(c11=12.0, c12=5.0, c44=4.0)
    result = plate_collapse(box_mesh((1, 1, 8), upper=(0.3, 0.3, H), order=2), {0: cubic},
                            strengths={0: YIELD}, resultants=("N11", "M11"))  # fmt: skip
    assert result.limits["N11"] == pytest.approx(YIELD * H, rel=1e-6)
    assert result.limits["M11"] == pytest.approx(YIELD * H * H / 4, rel=1e-5)


def test_the_yield_lines_of_a_homogeneous_plate():
    """The yield lines of a homogeneous plate: s h² / (2 sqrt 3) along any direction — the
    plastic moment of its section in plane strain along the line (its curvature across the
    line alone: σ_tt = σ_nn / 2), 2 / sqrt 3 times that of its moment alone — its moments
    at the hinge m (n ⊗ n + t ⊗ t / 2) (within 1e-3: the moment along the line rises toward
    its limit more slowly than that across it, whose plateau stops the path); at its first
    yield s h² / (6 sqrt(1 - ν + ν²)) (its
    stresses σ_tt = ν σ_nn); the interpolation of three angles constant; its simply
    supported square panel at 24 m / a² (panel_collapse)."""
    from morphogen.homogenization.panels import panel_collapse

    cell = box_mesh((1, 1, 8), upper=(0.3, 0.3, H), order=2)
    result = plate_collapse(cell, {0: STEEL}, resultants=(), lines=3)
    lines = result.yield_lines
    exact = YIELD * H * H / (2 * np.sqrt(3.0))
    assert result.limits == {} and lines.angles == pytest.approx(np.pi * np.arange(3) / 3)
    assert lines.moments == pytest.approx(exact, rel=1e-5) and all(lines.settled)
    assert lines(np.linspace(0.0, np.pi, 9)) == pytest.approx(exact, rel=1e-5)
    assert isinstance(lines(0.3), float)
    assert lines.elastic == pytest.approx(YIELD * H * H / (6 * np.sqrt(0.79)), rel=1e-4)
    for theta, hinge in zip(lines.angles, lines.hinges, strict=True):
        c, s = np.cos(theta), np.sin(theta)
        expected = exact * np.array([c * c + s * s / 2, s * s + c * c / 2, c * s / 2])
        assert hinge == pytest.approx(expected, abs=1e-3 * exact)
    assert panel_collapse(lines, (2.0, 2.0)).pressure == pytest.approx(6 * exact, rel=1e-5)


def test_the_yield_lines_of_a_sandwich():
    """A sandwich, its skins and its core perfectly plastic: its yield lines at 2 / sqrt 3
    times the plastic moment of its section, s t (c + t) + sc c² / 4, along x and y; its
    clamped square panel at 43.32 m / a² with the fans of its corners, 48 m / a² by
    Johansen's roof."""
    from morphogen.homogenization.panels import panel_collapse
    from test_panels import FANNED

    t, c, core_yield = 0.05, 0.3, 0.1

    def core_of(x):
        return np.where(np.abs(x[:, 2] - (t + c / 2)) < c / 2, 1, 0)

    cell = box_mesh((1, 1, 8), upper=(0.3, 0.3, c + 2 * t), order=2, phase=core_of)
    core = Material(young=0.5, poisson=0.2, plasticity=Plasticity(yield_stress=core_yield))
    lines = plate_collapse(cell, {0: STEEL, 1: core}, resultants=(), lines=2).yield_lines
    exact = 2 / np.sqrt(3.0) * (YIELD * t * (c + t) + core_yield * c * c / 4)
    assert lines.moments == pytest.approx(exact, rel=1e-4)
    assert panel_collapse(lines, (3.0, 3.0), "CCCC").pressure == pytest.approx(
        FANNED * exact / 9, rel=1e-4)  # (the fans of its corners)  # fmt: skip
    assert panel_collapse(lines, (3.0, 3.0), "CCCC", corners="roof").pressure == pytest.approx(
        48 * exact / 9, rel=1e-4)  # fmt: skip


def test_the_yield_lines_of_a_ribbed_plate():
    """A skin on ribs along x: its yield lines strongest across the ribs (normal to x), the
    weakest along them (the skin between the ribs), each the support function of the domain
    of its limit moments along n ⊗ n — the moments of the hinges of the others and the limit
    of each moment alone below it (M11 at 0°, M22 at 90°, M12 at 45°) —, even about x
    within 5e-3 (the cell is, its tetrahedra not quite); its simply supported square panel
    between those of
    isotropic plates of its weakest and strongest lines."""
    from morphogen.homogenization.panels import panel_collapse

    def ribbed(x):
        return np.where((x[:, 2] > 0.3) | (np.abs(x[:, 1] - 0.15) < 0.05), 0, 1)

    cell = box_mesh((1, 3, 4), upper=(0.3, 0.3, 0.4), order=2, phase=ribbed)
    result = plate_collapse(cell, {0: STEEL, 1: Material(void=True)},
                            resultants=("M11", "M22", "M12"), lines=4)  # fmt: skip
    lines = result.yield_lines
    m = lines.moments
    assert m[0] > 5 * m[2] and all(lines.settled)
    n = np.stack([np.cos(lines.angles), np.sin(lines.angles)], axis=1)
    directions = np.stack([n[:, 0] ** 2, n[:, 1] ** 2, 2 * n[:, 0] * n[:, 1]], axis=1)
    support = directions @ lines.hinges.T  # [i, j]: n_i · M_j n_i
    assert np.diag(support) == pytest.approx(m, rel=1e-12)
    assert np.all(support <= m[:, None] * (1 + 1e-9))
    for k, name in ((0, "M11"), (2, "M22"), (1, "M12")):
        assert m[k] >= result.limits[name] * (1 - 1e-9)
    assert m[3] == pytest.approx(m[1], rel=5e-3)
    pressure = panel_collapse(lines, (3.0, 3.0)).pressure
    assert 24 * m.min() / 9 < pressure < 24 * m.max() / 9


def test_the_entries_and_the_rejections_of_the_collapse():
    names = collapse_entry_names()
    assert names[:6] == COLLAPSE_RESULTANTS and names[6] == "reserve_N11" and len(names) == 12
    entries = collapse_entries({"limits": {"N11": 2.0}, "reserve": {"N11": 1.5}})
    assert entries == {"N11": 2.0, "reserve_N11": 1.5}
    cell = box_mesh((1, 1, 2), upper=(0.3, 0.3, H), order=2)
    with pytest.raises(ValueError, match="resultants"):
        plate_collapse(cell, {0: STEEL}, resultants=("Q1",))
    with pytest.raises(ValueError, match="envelope"):
        plate_collapse(cell, {0: STEEL}, envelope=("N11",))
    with pytest.raises(ValueError, match="points"):
        plate_collapse(cell, {0: STEEL}, envelope=("N11", "M11"), points=7)
    with pytest.raises(ValueError, match="tol"):
        plate_collapse(cell, {0: STEEL}, tol=0.0)
    with pytest.raises(ValueError, match="doublings"):
        plate_collapse(cell, {0: STEEL}, doublings=1)
    with pytest.raises(ValueError, match="strength of phase 0"):
        plate_collapse(cell, {0: Material(young=1.0, poisson=0.3)})
    with pytest.raises(TypeError, match="TetMesh"):
        plate_collapse(np.zeros((2, 2, 2)), {0: STEEL})
    with pytest.raises(ValueError, match="lines"):
        plate_collapse(cell, {0: STEEL}, lines=1)
    with pytest.raises(ValueError, match="resultants"):
        plate_collapse(cell, {0: STEEL}, resultants=())


def test_the_collapse_in_homogenize():
    """The property ``plate_collapse`` of homogenize: the limits, reserves, elastic limits
    and plateaus of the resultants asked (``collapse``), those of plate_collapse; with a
    panel, the moments of its yield lines (two angles) and its collapse pressure by yield
    lines (24 m / a² for a simply supported square of a homogeneous plate), and their
    entries."""
    from morphogen.homogenization.apparent import homogenize

    cell = box_mesh((1, 1, 8), upper=(0.3, 0.3, H), order=2)
    found = homogenize(cell, {0: STEEL}, properties=("plate_collapse",),
                       collapse={"resultants": ["N12", "M11"], "lines": 2,
                                 "panel": {"size": [3.0, 3.0], "edges": "SSSS"}})  # fmt: skip
    out = found["plate_collapse.periodic"]
    assert out["limits"] == pytest.approx({"N12": YIELD * H / np.sqrt(3.0),
                                           "M11": YIELD * H * H / 4}, rel=1e-5)  # fmt: skip
    assert out["reserve"]["M11"] == pytest.approx(1.5, rel=1e-5)
    assert out["settled"] == {"N12": True, "M11": True}
    entries = collapse_entries(out)
    assert entries["reserve_N12"] == pytest.approx(1.0, rel=1e-6)
    line = YIELD * H * H / (2 * np.sqrt(3.0))
    assert out["yield_lines"]["moments"] == pytest.approx([line, line], rel=1e-5)
    assert out["panel"]["pressure"] == pytest.approx(24 * line / 9, rel=1e-5)
    assert set(entries) == set(collapse_entry_names(("N12", "M11"), lines=True, panel=True))
    assert entries["yield_moment_y"] == pytest.approx(line, rel=1e-5)
    assert entries["panel_collapse"] == pytest.approx(24 * line / 9, rel=1e-5)


def test_the_configuration_of_the_collapse(tmp_path):
    """``homogenization.collapse``: the strengths and the resultants of the property
    'plate_collapse' (by default the yield stresses of the plasticity of the materials and
    the six resultants), its entries; a phase without a strength refused."""
    from morphogen.config import ConfigError, load_config
    from morphogen.config._studies import _entry_names

    plastic = {0: {"young": 10.0, "poisson": 0.3, "plasticity": {"yield": 0.02}},
               1: {"young": 40.0, "poisson": 0.3, "plasticity": {"yield": 0.05}}}  # fmt: skip
    data = {"model": {"type": "random_laminate", "thickness": 0.3, "spacing": 0.5, "axis": 2},
            "domain": {"size": [1.0, 1.0, 1.6], "periodic": True}, "seed": 3,
            "mesh": {"size": 0.25},
            "homogenization": {"method": "fe", "boundary_conditions": ["periodic"],
                               "properties": ["plate_collapse"], "materials": plastic},
            "outputs": {"directory": str(tmp_path / "out"), "name": "laminate"}}  # fmt: skip
    config = load_config(data, base_dir=tmp_path)
    assert config.homogenization.collapse == {"strengths": None,
                                              "resultants": list(COLLAPSE_RESULTANTS),
                                              "lines": None, "panel": None}  # fmt: skip
    data["homogenization"]["collapse"] = {"strengths": {0: 0.04, 1: 0.1}, "resultants": "M11",
                                          "panel": {"size": [10, 20], "edges": "cssf"}}  # fmt: skip
    config = load_config(data, base_dir=tmp_path)
    assert config.homogenization.collapse == {"strengths": {0: 0.04, 1: 0.1},
                                              "resultants": ["M11"], "lines": 8,
                                              "panel": {"size": [10.0, 20.0],
                                                        "edges": "CSSF"}}  # fmt: skip
    assert _entry_names("plate_collapse", config.homogenization)[-3:] == (
        "yield_moment_min", "yield_moment_max", "panel_collapse")  # fmt: skip
    for collapse, message in (({"resultants": ["Q1"]}, "resultants"),
                              ({"strengths": {0: -1.0}}, "positive"),
                              ({"criterion": "tresca"}, "unknown"),
                              ({"lines": 1}, "lines"), ({"lines": 2.5}, "lines"),
                              ({"panel": {"size": [1.0]}}, "size"),
                              ({"panel": {"size": [1, 1], "edges": "SFFF"}}, "edges"),
                              ({"panel": {"size": [1, 1], "load": 1}}, "unknown"),
                              ({"panel": [1, 1]}, "mapping")):  # fmt: skip
        data["homogenization"]["collapse"] = collapse
        with pytest.raises(ConfigError, match=message):
            load_config(data, base_dir=tmp_path)
    data["homogenization"]["collapse"] = None
    data["homogenization"]["materials"] = {0: {"young": 10.0, "poisson": 0.3}, 1: plastic[1]}
    with pytest.raises(ConfigError, match="strength of phase 0"):
        load_config(data, base_dir=tmp_path)
    data["homogenization"]["properties"] = ["plate_stiffness"]
    data["homogenization"]["collapse"] = {"strengths": {0: 1.0}}
    with pytest.raises(ConfigError, match="plate_collapse"):
        load_config(data, base_dir=tmp_path)


@pytest.mark.slow
def test_a_run_of_the_collapse(tmp_path):
    """A random laminate of two phases meshed in space, run as configured
    (``plate_collapse``, its moment alone, the yield stresses of the plasticity of its
    materials): its row has the limit and the reserve of its moment, those of
    plate_collapse on the cell of its realization."""
    import csv

    from morphogen.config import load_config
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
                               "properties": ["plate_collapse"], "materials": plastic,
                               "collapse": {"resultants": ["M11"]}},
            "outputs": {"directory": str(tmp_path / "out"), "name": "laminate"}}  # fmt: skip
    run(load_config(data, base_dir=tmp_path))
    with open(tmp_path / "out" / "results.csv", encoding="utf-8", newline="") as stream:
        row = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v}
    found = {k.removeprefix("plate_collapse.periodic."): v for k, v in row.items()
             if k.startswith("plate_collapse.periodic.")}  # fmt: skip
    assert set(found) == {"M11", "reserve_M11"}
    config = load_config(data, base_dir=tmp_path)  # its realization, meshed as the run does
    micro = config.model.generate(config.domain, derive_seed(config.seed, 0))
    cell = conforming_mesh(micro, **config.mesh.kwargs(set()))
    direct = plate_collapse(cell, config.homogenization.materials, resultants=("M11",))
    assert found["M11"] == pytest.approx(direct.limits["M11"], rel=1e-9)
    assert found["reserve_M11"] == pytest.approx(direct.reserve["M11"], rel=1e-9)
    assert found["reserve_M11"] > 1.0
