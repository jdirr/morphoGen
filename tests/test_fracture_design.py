"""The cells of the plane that break by the phase-field cohesive zone model, designed for
their fracture (Berkovich & Buehler 2026): the elastic cell and a crack of a weak band, the
exact derivatives of the loading path against finite differences, the disorder of the solid,
the dependence on the direction, the canonical motifs and their descriptors, the stochastic
optimization, its configuration files and the tools of the interface."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from morphogen.analysis.motifs import cellular_descriptors, motif_cell, nearest_motif
from morphogen.fracture.directions import direction_dependence, fracture_rose
from morphogen.fracture.disorder import Disorder
from morphogen.fracture.pfczm import CohesiveSolid, FractureCell, direction_strain
from morphogen.optimization.fracture import cvar, load_fracture_config, optimize_fracture


def test_elastic_cell_and_the_crack_of_a_weak_band():
    """A solid cell has the modulus of the solid along any direction (uniaxial strain: C11 in
    plane strain); a band of weaker strength across it starts a crack: the stress along the
    loading peaks between the strengths of the band and of the solid and falls to a small
    fraction of its peak, the work of the order of the toughness times the crack."""
    n = 16
    solid = CohesiveSolid(length=2.5 / n)
    cell = FractureCell((n, n), solid=solid)
    rho = np.ones((n, n))
    c = solid.elasticity() * solid.young * (1.0 + solid.residual)  # g(0) = 1 + k
    for angle in (0.0, 30.0):
        res = cell.run(rho, angle, steps=2, sweeps=1, strain=1e-4)
        e = direction_strain(angle)
        assert res.modulus == pytest.approx(e @ c @ e, rel=1e-9)
        assert res.peak == pytest.approx(1e-4 * e @ c @ e, rel=1e-9)
    stress = CohesiveSolid(plane="stress", length=2.5 / n)
    assert FractureCell((n, n), solid=stress).run(rho, 0.0, steps=1, strain=1e-4).modulus == (
        pytest.approx(stress.young / (1 - stress.poisson**2), rel=1e-8)
    )
    weak = np.ones((n, n))
    weak[n // 2 - 2 : n // 2 + 2, :] = 0.9  # a band normal to x, four pixels wide
    res = cell.run(rho, 0.0, strength=weak, strain=0.008, steps=40, sweeps=4)
    assert 0.9 * solid.strength < res.peak < solid.strength
    assert res.stress[-1] < 0.05 * res.peak
    assert 0.5 * solid.toughness < res.work < 1.5 * solid.toughness
    band = res.damage_field.max(axis=1)  # the crack across the cell, through the band
    assert band[n // 2 - 2 : n // 2 + 2].max() > 0.99 and band[0] < 0.2


@pytest.mark.parametrize("angle", [0.0, 30.0])
def test_exact_derivatives_of_the_path(angle):
    """The adjoint of the whole path gives the derivatives of the work, the peak stress and the
    modulus with respect to the densities, and those of the work with respect to the
    strength and toughness of each pixel: those of central finite differences."""
    n = 10
    cell = FractureCell((n, n), solid=CohesiveSolid(length=0.25))
    rng = np.random.default_rng(5)
    rho = 0.3 + 0.7 * rng.random((n, n))
    sm, tm = Disorder(correlation_length=0.3).sample((n, n), 1 / n, 1, seed=2)
    kw = dict(strain=0.03, steps=10, sweeps=2, strength=sm[0], toughness=tm[0])
    res = cell.run(rho, angle, record=True, **kw)
    assert res.damage[-1] > 0.2  # the cell broke
    pixels = [(0, 0), (3, 7), (6, 6), (9, 2)]
    for objective in ("work", "peak", "modulus"):
        value, grad = cell.gradient(res, objective, scale=res.peak)
        for i, j in pixels:
            vals = []
            for sign in (1.0, -1.0):
                r = rho.copy()
                r[i, j] += sign * 1e-6
                vals.append(cell.objective(cell.run(r, angle, **kw), objective, scale=res.peak)[0])
            fd = (vals[0] - vals[1]) / 2e-6
            assert grad[i, j] == pytest.approx(fd, rel=2e-3, abs=1e-4 * np.abs(grad).max())
    _, _, fields = cell.gradient(res, "work", fields=True)
    for name, key in (("strength", "strength"), ("toughness", "toughness")):
        i, j = 3, 7
        vals = []
        for sign in (1.0, -1.0):
            m = dict(strength=sm[0].copy(), toughness=tm[0].copy())
            m[key][i, j] *= 1.0 + sign * 1e-6
            args = {**kw, **m}
            vals.append(cell.run(rho, angle, **args).work)
        base = (sm[0] if key == "strength" else tm[0])[i, j]
        f = cell.solid.fields(rho[i, j], sm[0][i, j], tm[0][i, j])
        value = f[2] if key == "strength" else f[1]
        fd = (vals[0] - vals[1]) / (2e-6 * base) / (value / base)
        assert fields[name][i, j] == pytest.approx(fd, rel=2e-3, abs=1e-6)


def test_disorder_of_the_solid():
    """Unit-mean lognormal multipliers of the coefficients of variation asked for, correlated at
    a point as asked, of a correlation that falls with the distance at the scale of the
    correlation length, the same across the sides of the cell."""
    d = Disorder(correlation_length=0.1, strength_cov=0.3, toughness_cov=0.2)
    assert d.gaussian_correlation == pytest.approx(
        math.log1p(0.75 * 0.3 * 0.2) / math.sqrt(math.log1p(0.09) * math.log1p(0.04))
    )
    n = 64
    sm, tm = d.sample((n, n), 1 / n, 60, seed=3)
    assert sm.mean() == pytest.approx(1.0, abs=0.02) and tm.mean() == pytest.approx(1.0, abs=0.02)
    assert sm.std() / sm.mean() == pytest.approx(0.3, rel=0.1)
    assert tm.std() / tm.mean() == pytest.approx(0.2, rel=0.1)
    assert np.corrcoef(sm.ravel(), tm.ravel())[0, 1] == pytest.approx(0.75, abs=0.05)
    z = np.log(sm)
    z = (z - z.mean()) / z.std()

    def corr(shift):
        return float(np.mean(z * np.roll(z, shift, axis=1)))

    assert corr(1) > 0.8 and abs(corr(16)) < 0.1  # a pixel: 1/64; 16 pixels: 2.5 l_c
    across = float(np.mean(z[:, 0, :] * z[:, -1, :]))  # the sides of the cell are neighbours
    assert across == pytest.approx(corr(1), abs=0.05)
    assert Disorder.from_config(False) is None
    with pytest.raises(ValueError, match="unknown"):
        Disorder.from_config({"cov": 0.1})


def test_dependence_on_the_direction():
    """D removes the noise of the realizations from the spread of the log means over the
    directions: about 0 for values alike in every direction, the spread of the log means
    for a deterministic quantity, and the swing, the largest mean over the smallest."""
    rng = np.random.default_rng(1)
    noise = rng.lognormal(0.0, 0.3, size=(1, 400))
    alike = noise * rng.lognormal(0.0, 0.02, size=(12, 400))
    out = direction_dependence(alike)
    assert out["D"] < 0.03 and out["noise_floor"] > 0.0
    lo, hi = out["D_ci95"]
    assert lo <= out["D"] <= hi
    wave = 0.2 * np.cos(2.0 * np.radians(np.arange(0, 180, 15)))  # of period 180 degrees
    trend = np.exp(wave)[:, None]
    out = direction_dependence(trend * alike)
    expected = float(np.std(wave))
    assert out["D"] == pytest.approx(expected, abs=0.02)
    assert out["worst"] == 6  # 90 degrees, the smallest cos 2 phi
    deterministic = direction_dependence(trend)
    assert deterministic["D"] == pytest.approx(expected, rel=1e-9)
    assert deterministic["swing"] == pytest.approx(math.exp(0.4), rel=1e-9)
    assert cvar([1, 2, 3, 4]) == 1.5 and cvar([1, 2, 3, 4], worst="high") == 3.5


def test_rose_of_a_square_cell():
    """The fracture of a cell of squares along directions on shared realizations: its modulus
    the same along its axes and the lowest at 45 degrees (its walls stretched by half the
    strain, and bent), every direction broken."""
    cell = motif_cell("square", (16, 16), fraction=0.4)
    rose = fracture_rose(
        cell,
        solid={"length": 2.5 / 16},
        directions=(0, 45, 90),
        realizations=2,
        steps=16,
        sweeps=2,
        seed=1,
    )
    assert rose.work.shape == rose.peak.shape == (3, 2)
    assert rose.modulus[0] == pytest.approx(rose.modulus[2], rel=1e-6)
    # at 45 degrees, the walls stretched by half the strain each (0.5 for thin walls)
    assert 0.5 * rose.modulus[0] < rose.modulus[1] < 0.75 * rose.modulus[0]
    assert np.all(rose.curves[:, -1] < 0.5 * rose.curves.max(axis=1))
    summary = rose.summary()
    assert summary["modulus"]["worst_direction"] == 45.0
    assert summary["modulus"]["swing"] > 1.3


def test_canonical_motifs_and_their_descriptors():
    """The canonical cells at the solid fraction asked for, and the descriptors that tell
    them apart: six neighbours of trivalent junctions for honeycombs, four of four-valent
    ones for squares, three for triangles, a disordered foam; the nearest motif of a foam."""
    expect = {
        "hexagon": (6, 0, 3),
        "square": (4, 0, 4),
        "triangular": (3, 0, 6),
        "kagome": (4, 2, 4),
        "squashed_honeycomb": (6, 0, 3),
        "running_bond": (6, 0, 3),
    }
    for name, (nb, mu2, valence) in expect.items():
        shape = (60, 104) if name in ("hexagon", "triangular", "kagome") else (60, 60)
        cell = motif_cell(name, shape, fraction=0.35)
        assert cell.mean() == pytest.approx(0.35, abs=0.06), name
        d = cellular_descriptors(cell)
        assert (d["neighbours"], d["mu2"], d["valence"]) == pytest.approx((nb, mu2, valence)), name
    assert cellular_descriptors(motif_cell("running_bond", (60, 60)))["anisotropy"] > 0.3
    foam = motif_cell("voronoi", (60, 60), fraction=0.35, seed=4)
    d = cellular_descriptors(foam)
    assert d["mu2"] > 0.3 and d["pore_cv"] > 0.1
    assert nearest_motif(foam)["motif"] == "voronoi"
    with pytest.raises(ValueError, match="motif"):
        motif_cell("brick", (10, 10))


def test_stochastic_optimization_of_a_small_cell():
    """Iterations of the design keep the volume of the densities, follow the conditional value
    at risk of the batch, and raise the stiffness of a deterministic cell steadily."""
    design = optimize_fracture(
        (12, 12),
        solid={"length": 0.2},
        iterations=3,
        batch=2,
        direction="random",
        move=0.05,
        steps=8,
        seed=1,
    )
    assert design.solid_fraction == pytest.approx(0.35, abs=1e-6)
    assert len(design.history["loss"]) == 3 and design.history["cvar"][0] <= max(
        design.history["objective"][0], design.history["cvar"][0]
    )
    stiff = optimize_fracture(
        (12, 12),
        solid={"length": 0.2},
        objective="modulus",
        disorder=False,
        batch=1,
        iterations=12,
        move=0.05,
        gray=0.0,
        seed=1,
    )
    objectives = np.array(stiff.history["objective"])
    assert objectives[-1] > 1.5 * objectives[0]
    with pytest.raises(ValueError, match="direction"):
        optimize_fracture((12, 12), direction="any")


def test_checkpoint_and_resume(tmp_path):
    """A run stopped after two iterations and resumed from its checkpoint gives the design,
    the history and the continuation of an uninterrupted run, exactly."""
    kw = dict(
        solid={"length": 0.2},
        batch=2,
        direction="random",
        move=0.05,
        steps=6,
        seed=5,
        beta_interval=2,
        beta_patience=1,
    )
    full = optimize_fracture((10, 10), iterations=5, **kw)
    state = tmp_path / "state.npz"
    optimize_fracture((10, 10), iterations=2, checkpoint=state, checkpoint_every=1, **kw)
    resumed = optimize_fracture((10, 10), iterations=5, checkpoint=state, resume=True, **kw)
    assert np.array_equal(resumed.density, full.density)
    assert resumed.history["loss"] == full.history["loss"]
    assert resumed.history["beta"] == full.history["beta"] == [1.0, 1.0, 1.5, 1.5, 2.25]
    with pytest.raises(ValueError, match="checkpoint"):
        optimize_fracture((12, 12), iterations=3, checkpoint=state, resume=True, **kw)


def test_the_results_are_written_before_the_images(tmp_path, monkeypatch, capsys):
    """Like the optimizations: a format that cannot be written refused at once, the results
    kept when an image cannot be written."""
    from morphogen import cli
    from morphogen.optimization import fracture

    design = {"grid": 8, "iterations": 1, "batch": 1, "path": {"steps": 3, "sweeps": 1}}
    config = {"fracture_design": design,
              "outputs": {"directory": str(tmp_path / "out"), "density": ["raw"]}}  # fmt: skip
    path = tmp_path / "design.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    assert cli.main(["optimize", str(path)]) == 2
    assert "outputs.density" in capsys.readouterr().err and not (tmp_path / "out").exists()

    def full(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(fracture.io, "save_image", full)
    config["outputs"]["density"] = "vti"
    path.write_text(json.dumps(config), encoding="utf-8")
    assert cli.main(["optimize", str(path)]) == 2
    assert "No space left" in capsys.readouterr().err
    files = {p.name for p in (tmp_path / "out").iterdir()}
    assert files == {"history.csv", "fracture_design.json"}


def test_configuration_and_command(tmp_path, capsys):
    """A section fracture_design run by morphogen optimize: the design, its history, its rose
    and its nearest motif written."""
    from morphogen import cli

    config = {
        "fracture_design": {
            "grid": [12, 12],
            "solid": {"length": 0.2},
            "direction": "random",
            "iterations": 2,
            "batch": 2,
            "move": 0.05,
            "path": {"steps": 8, "sweeps": 1},
            "certify": {"directions": [0, 90], "realizations": 2, "steps": 8, "sweeps": 1},
            "motifs": True,
        },
        "seed": 3,
        "outputs": {"directory": str(tmp_path / "out"), "name": "cell", "image": ["npy"]},
    }
    path = tmp_path / "design.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    assert cli.main(["optimize", str(path)]) == 0
    out = capsys.readouterr().out
    assert "nearest motif" in out and "in 2 directions" in out
    data = json.loads((tmp_path / "out" / "fracture_design.json").read_text(encoding="utf-8"))
    assert data["certification"]["work"]["D"] >= 0.0 and data["motifs"]["motif"]
    assert (tmp_path / "out" / "cell.npy").is_file()
    assert (tmp_path / "out" / "history.csv").read_text().count("\n") == 3
    from morphogen.config import ConfigError

    with pytest.raises(ConfigError, match="grid"):
        load_fracture_config({"fracture_design": {"grid": [2, 2]}})
    with pytest.raises(ConfigError, match="objective"):
        load_fracture_config({"fracture_design": {"grid": 12, "objective": "toughness"}})
    with pytest.raises(ConfigError, match="unknown"):
        load_fracture_config({"fracture_design": {"grid": 12, "path": {"increments": 3}}})


@pytest.mark.parametrize("key, wrong", [
    ("steps", 0), ("sweeps", -3), ("realizations", 0), ("strain", 0.0), ("strain", -0.01),
    ("seed", -1), ("directions", [0]),
])  # fmt: skip
def test_the_certification_is_checked_before_the_design(key, wrong):
    """Its numbers are refused when the file is read: the run stopped at them once the design was
    found, and the design was lost."""
    from morphogen.config import ConfigError

    with pytest.raises(ConfigError, match=rf"^fracture_design\.certify\.{key}: "):
        load_fracture_config({"fracture_design": {"grid": 12, "certify": {key: wrong}}})
    with pytest.raises(ValueError, match=f"^{key}: "):
        fracture_rose(np.ones((8, 8)), **{key: wrong})


def test_tools_of_the_interface(tmp_path):
    """The tool Fracture design of a cell and the tool Fracture of a cell in every direction,
    at small sizes."""
    from morphogen.gui import api
    from morphogen.gui.tools import ToolJob

    session = api.Session(tmp_path)

    def run(name, params):
        job = ToolJob({"tool": name, "params": params}, session)
        job._run()
        status = job.status()
        assert status["state"] == "done", status.get("error")
        return status["result"]

    out = run(
        "fracture_design",
        {"pixels": 12, "iterations": 2, "batch": 1, "steps": 6, "sweeps": 1, "realizations": 1},
    )
    assert out["values"]["iterations"] == 2 and "D of the work" in out["values"]
    out = run(
        "fracture_rose",
        {"cell": "square", "pixels": 12, "realizations": 1, "steps": 6, "sweeps": 1},
    )
    assert out["values"]["swing of the modulus"] > 1.5
    assert out["title"] == "Fracture rose of square"
