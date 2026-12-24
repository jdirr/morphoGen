"""Statistical RVE analysis following Dirrenberger et al. (2014)."""

import json
import math
import re
import warnings

import numpy as np
import pytest

import morphogen as mg
from morphogen import rve
from morphogen.rve import report as rve_report

# Dirrenberger et al. (2014): Table 4 means at V = 100^3 and Table 10 (gamma = 2/3,
# eps = 5 %, n = 1): (K, Zbar, edge of V_RVE)
TABLE_10 = {
    "k KUBC": (5.0e8, 4763.0, 188),
    "k MBC": (3.5e8, 2527.0, 296),
    "mu KUBC": (4.0e8, 3270.0, 245),
    "mu MBC": (1.8e8, 1097.0, 489),
    "lambda UTG": (1.3e3, 7.07, 204),
    "lambda MTBC": (1.3e3, 6.07, 238),
}


def synthetic_rows(rng, specs, edges=(20, 30, 40, 50, 60, 80, 100), n=40):
    """Gaussian realizations with variance K V^-gamma (one row per realization)."""
    rows = []
    for (prop, bc), (mean, k, gamma) in specs.items():
        for edge in edges:
            v = float(edge) ** 3
            sd = math.sqrt(k * v**-gamma)
            for r in range(n):
                rows.append(
                    {
                        "property": prop,
                        "bc": bc,
                        "size": edge,
                        "volume": v,
                        "realization": r,
                        "value": mean + sd * rng.standard_normal(),
                    }
                )
    return rows


def test_table10_rve_sizes_and_fibre_counts():
    fibres = mg.models.PoissonFibers(radius=1.0, volume_fraction=0.16)
    for name, (k, mean, edge) in TABLE_10.items():
        vol = rve.ScalingLaw(K=k, gamma=2 / 3).rve_volume(0.05, mean)
        assert vol ** (1 / 3) == pytest.approx(edge, rel=0.01), name
        # number of fibres in V_RVE (eq. 9); Table 10 lists 2.8e3 ... 1.9e4
        count = fibres.expected_count(mg.Domain.cube(vol ** (1 / 3)))
        assert count == pytest.approx(0.0832 * vol ** (2 / 3), rel=1e-3)
    # n realizations of V reach the precision of one realization of V_RVE when
    # n = (V_RVE / V)^gamma: 14 for k (KUBC) at V = 50^3 (the paper's text says 18)
    k, mean, edge = TABLE_10["k KUBC"]
    law = rve.ScalingLaw(K=k, gamma=2 / 3)
    n = law.realizations(50.0**3, 0.05, mean)
    assert n == pytest.approx((law.rve_volume(0.05, mean) / 50.0**3) ** (2 / 3))
    assert n == pytest.approx(14.1, abs=0.1)


def test_discrepancy_between_boundary_conditions_eq69():
    rows = []
    for bc, k, mu in (("kubc", 4763.0, 3270.0), ("mixed", 2527.0, 1097.0)):
        for r in range(3):
            rows.append(
                {
                    "volume": 1e6,
                    "realization": r,
                    f"bulk_modulus.{bc}": k + r - 1,
                    f"shear_modulus.{bc}": mu + r - 1,
                }
            )
    series = rve.series_from_rows(rows)
    study = rve.analyze_study(series, rve.StudyOptions(bootstrap=0))
    d = study.discrepancy
    assert d["bulk_modulus"][0]["discrepancy"] == pytest.approx(0.88, abs=0.01)  # 88 %
    assert d["shear_modulus"][0]["discrepancy"] == pytest.approx(1.98, abs=0.01)  # 198 %


def test_relative_error_and_intervals():
    vals = np.array([1.0, 1.2, 0.8, 1.1, 0.9])
    series = rve.Series("conductivity", "kubc", np.full(5, 8.0), vals)
    a = rve.analyze_series(series, rve.StudyOptions(bootstrap=0))
    row = a.statistics_rows()[0]
    d = np.std(vals, ddof=1)
    assert row["std"] == pytest.approx(d)
    assert row["relative_error"] == pytest.approx(2 * d / (vals.mean() * math.sqrt(5)))
    assert row["low"] == pytest.approx(vals.mean() - 2 * d)
    assert a.free_fit is None and a.rve == []  # one size: no fit


def test_analysis_recovers_the_scaling_law():
    rng = np.random.default_rng(1)
    specs = {
        ("bulk_modulus", "kubc"): (4763.0, 5.0e8, 2 / 3),
        ("bulk_modulus", "mixed"): (2527.0, 3.5e8, 0.8),
    }
    rows = synthetic_rows(rng, specs, n=60)
    series = rve.series_from_rows(rows)
    assert sorted(s.key for s in series) == ["bulk_modulus.kubc", "bulk_modulus.mixed"]
    free = rve.analyze_study(series, rve.StudyOptions(bootstrap=300, seed=2))
    for a in free.analyses:
        true_gamma = specs[(a.series.property, a.series.bc)][2]
        lo, hi = a.free_fit.gamma_interval()
        assert lo < true_gamma < hi, a.key
        blo, bhi = a.bootstrap["gamma"]
        assert blo < true_gamma < bhi, a.key
    imposed = rve.analyze_study(
        series,
        rve.StudyOptions(
            gamma=2 / 3,
            relative_errors=(0.05,),
            n_realizations=(1,),
            min_volume=40**3,
            bootstrap=300,
        ),
    )
    a = imposed["bulk_modulus.kubc"]
    assert a.fit.gamma_fixed and a.fit.K == pytest.approx(5.0e8, rel=0.3)
    assert a.fit.n_points == 5  # sizes >= 40^3
    row = a.rve[0]
    assert row["edge"] == pytest.approx(188, rel=0.1)
    assert row["edge_ci"][0] < row["edge"] < row["edge_ci"][1]
    needed = {r["volume"]: r["eps=0.05"] for r in a.needed}
    assert needed[100.0**3] < needed[20.0**3]


@pytest.mark.parametrize("spread", [1.0, 1.5])
def test_a_variance_that_does_not_decrease_with_the_volume(tmp_path, spread):
    """Two sizes of the same variance (all their realizations percolate but one), or of a larger
    one: no size of an RVE, in the tables, in the figures or from the law itself."""
    values = np.array([0.7, 1.3, 0.85, 1.15])
    rows = [{"volume": edge**3, "bulk_modulus.kubc": 1.0 + scale * (v - 1.0)}
            for edge, scale in ((4.0, 1.0), (8.0, spread)) for v in values]  # fmt: skip
    study = rve.analyze_study(rve.series_from_rows(rows), rve.StudyOptions(bootstrap=50))
    a = study["bulk_modulus.kubc"]
    assert a.fit.gamma <= 0 and not a.rve
    assert np.isnan(a.fit.rve_volume([0.01, 0.05], 1.0)).all()
    assert math.isnan(a.fit.integral_range(1.0))
    assert math.isnan(rve.rve_table(a.fit, 1.0)[0]["edge"])
    names = {f.name for f in rve_report.write(study, tmp_path)}
    assert {"rve_report.json", "rve_report.md"} <= names
    if _has_matplotlib():
        assert "rve_bulk_modulus_mean.png" in names and "rve_bulk_modulus_size.png" not in names


def test_a_property_that_is_zero_in_all_the_samples(tmp_path):
    """That of samples without material: no relative error, without a warning of NumPy."""
    rows = [{"volume": edge**3, "bulk_modulus.kubc": 0.0} for edge in (4.0, 8.0) for _ in range(3)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        study = rve.analyze_study(rve.series_from_rows(rows), rve.StudyOptions(bootstrap=20))
        rve_report.write(study, tmp_path)
    statistics = study["bulk_modulus.kubc"].statistics_rows()
    assert [row["mean"] for row in statistics] == [0.0, 0.0]
    assert all(math.isnan(row["relative_error"]) for row in statistics)


def test_values_equal_to_round_off_have_no_scatter(tmp_path):
    """Three times 0.1, whose mean is another number: a variance of zero, the size left out of the
    fit, as three times 0.5; so are the replicates of the bootstrap that draw one realization
    three times, the components of tensors and the windows of shifted tilings."""
    by = {8e3: [0.12, 0.08, 0.1], 27e3: [0.11, 0.09, 0.1]}
    assert np.var([0.1] * 3, ddof=1) > 0.0
    laws = []
    for same in (0.1, 0.5):
        rows = [{"volume": v, "porosity": x} for v, values in (*by.items(), (64e3, [same] * 3))
                for x in values]  # fmt: skip
        study = rve.analyze_study(rve.series_from_rows(rows), rve.StudyOptions(bootstrap=200))
        rve_report.write(study, tmp_path / str(same))
        a = study["porosity"]
        assert a.stats.variance[-1] == 0.0 and a.stats.relative_error()[-1] == 0.0
        assert a.fit.n_points == 2 and a.bootstrap["gamma"][1] < 5.0
        laws.append((a.fit.K, a.fit.gamma))
    assert laws[0] == laws[1]
    tensors = rve.tensor_statistics([1.0] * 3, [np.diag([0.1, 0.2, 0.3])] * 3)
    assert not tensors.std.any() and tensors.components["C11"].stats.variance[0] == 0.0
    image = mg.VoxelImage(np.full((6, 6, 6), 0.1), spacing=1.0, periodic=True)
    assert not rve.window_statistics(image, [2, 3], phase=None, shifts=2).variance.any()


@pytest.mark.parametrize("unit", [1.0, 1e-6])
def test_a_law_beyond_the_floats(tmp_path, unit):
    """A variance that falls by eighteen orders of magnitude between two sizes: the bounds of its
    ``K`` are infinite, or ``K`` itself (zero for micrometres in metres), then no law. The report
    is written, without a warning of NumPy."""
    volumes = np.array([40.0, 46.0, 50.0]) ** 3
    law = rve.fit_scaling_law(volumes, [1e-4, 1e-21, 1e-21])
    assert law.gamma > 50.0 and law.k_interval() == (0.0, math.inf)
    volumes = volumes[:2] * unit**3
    assert rve.fit_scaling_law(volumes, [1e-4, 1e-22]).K == (math.inf if unit == 1.0 else 0.0)
    rows = [{"volume": v, "k": 0.3 + scale * x} for x in (-1.0, 0.0, 1.0)
            for v, scale in zip(volumes, (1e-2, 1e-11), strict=True)]  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        study = rve.analyze_study(rve.series_from_rows(rows), rve.StudyOptions(bootstrap=20))
        assert "rve_report.md" in {f.name for f in rve_report.write(study, tmp_path)}
    assert study["k"].fit is None and study["k"].rve == []


def test_isotropy_of_the_mean_response():
    rng = np.random.default_rng(3)
    n = 20
    stress = np.repeat(np.eye(3)[None], n, axis=0) * 9000.0
    stress += rng.normal(0.0, 50.0, size=(n, 3, 3))
    stress = 0.5 * (stress + stress.transpose(0, 2, 1))
    rows = []
    for i in range(n):
        row = {
            "property": "bulk_modulus",
            "bc": "kubc",
            "volume": 1000.0,
            "realization": i,
            "value": np.trace(stress[i]) / 9,
        }
        names = ("11", "22", "33", "23", "31", "12")
        pairs = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))
        for name, (a, b) in zip(names, pairs, strict=True):
            row[f"R{name}"] = stress[i, a, b]
        rows.append(row)
    a = rve.analyze_study(rve.series_from_rows(rows), rve.StudyOptions(bootstrap=0)).analyses[0]
    mean = stress.mean(axis=0)
    from morphogen.homogenization.apparent import bulk_isotropy

    assert a.isotropy[0] == pytest.approx(bulk_isotropy(mean))
    assert a.isotropy[0] < 0.01


def test_wide_tables_group_by_and_errors():
    rows = [{"size": 2.0, "bc": bc, "k_app": v} for bc, v in (("a", 1.0), ("b", 2.0))] * 3
    series = rve.series_from_rows(rows, group_by="bc")
    assert sorted(s.key for s in series) == ["k_app.a", "k_app.b"]
    assert series[0].volume[0] == 8.0  # (of a cube; of a planar sample, its area)
    assert rve.series_from_rows(rows, group_by="bc", dimension=2)[0].volume[0] == 4.0
    long = [{"property": p, "value": v, "volume": 8.0, "bc": bc}
            for p, bc, v in (("k", "a", 1.0), ("k", "b", 2.0), ("chord", "a", ""))]  # fmt: skip
    told = r"unknown result columns \['nope'\]; available: \["
    for table, asked in ((rows, {"properties": ["nope"]}), (rows, {"group_by": "nope"}),
                         (long, {"group_by": "nope"})):  # fmt: skip
        with pytest.raises(ValueError, match=told + f"{list(table[0])}"[1:-1]):
            rve.series_from_rows(table, **asked)
    # the names of a long table are the values of a column; one without a value is told later
    told = "unknown properties ['mu', 'k.c']; available: ['k', 'k.a', 'k.b', 'chord', 'chord.a']"
    with pytest.raises(ValueError, match=re.escape(told)):
        rve.series_from_rows(long, properties=["k", "mu", "k.c", "chord.a"])
    for asked, found in ((None, ["k.a", "k.b"]), (["k.b", "chord"], ["k.b", "chord.a"])):
        series = rve.series_from_rows(long, properties=asked)
        assert [s.key for s in series] == found
    assert series[1].value.size == 0
    with pytest.raises(ValueError, match="volume"):
        rve.series_from_rows([{"k_app": 1.0}])
    with pytest.raises(ValueError):
        rve.StudyOptions(weights="sqrt")
    with pytest.raises(ValueError):
        rve.StudyOptions(relative_errors=(0.0,))


def test_report_files(tmp_path):
    rng = np.random.default_rng(4)
    specs = {
        ("shear_modulus", "kubc"): (3270.0, 4.0e8, 2 / 3),
        ("shear_modulus", "mixed"): (1097.0, 1.8e8, 2 / 3),
    }
    series = rve.series_from_rows(synthetic_rows(rng, specs, edges=(10, 20, 40), n=10))
    study = rve.analyze_study(
        series,
        rve.StudyOptions(gamma=2 / 3, bootstrap=50),
        count=lambda v: 0.0832 * v ** (2 / 3),
        bounds={
            "shear_modulus": {"voigt": 12923.0, "reuss": 0.0, "hs_lower": 0.0, "hs_upper": 7328.0}
        },
    )
    files = rve_report.write(study, tmp_path)
    names = {f.name for f in files}
    assert {"rve_report.json", "rve_report.md", "rve_report.tex"} <= names
    md = (tmp_path / "rve_report.md").read_text(encoding="utf-8")
    for title in (
        "Realizations per volume",
        "Mean values",
        "Bounds",
        "Discrepancy",
        "Relative error",
        "Scaling of the variance",
        "RVE sizes",
        "Realizations needed",
    ):
        assert f"## {title}" in md
    assert "| shear_modulus (KUBC) |" in md and "20^3" in md
    tex = (tmp_path / "rve_report.tex").read_text(encoding="utf-8")
    assert tex.count("\\begin{table}") == tex.count("\\end{table}") >= 8
    assert tex.count("{") == tex.count("}")
    data = json.loads((tmp_path / "rve_report.json").read_text(encoding="utf-8"))
    assert data["options"]["gamma"] == pytest.approx(2 / 3)
    assert data["properties"]["shear_modulus.kubc"]["rve"][0]["count"] > 0
    if pytest.importorskip("matplotlib"):
        assert (tmp_path / "rve_shear_modulus_mean.png").exists()


def test_quantities_of_loading_paths():
    """A quantity of the curves of a path at its end or at the end of a step, and its
    checks against the configuration."""
    from morphogen.config import ConfigError, load_config
    from morphogen.homogenization import Material, NonlinearFFTProblem, Plasticity
    from morphogen.homogenization.paths import PathQuantity

    m = Material(young=200e3, poisson=0.3, plasticity=Plasticity(300.0, hardening=2000.0))
    image = mg.image.VoxelImage(np.zeros((2, 2, 2), dtype=np.uint8))
    path = {"times": [0, 1, 2], "increments": [2, 2], "strain": {"11": [0, 0.001, 0.01]}}
    res = NonlinearFFTProblem(image, {0: m}).run(path)
    assert res.value("S11", 1.0) == pytest.approx(200.0, rel=1e-9)  # elastic at 0.1 %
    assert res.value("S11") == res.stress[-1, 0] and res.value("p_0") == res.plastic[-1]
    with pytest.raises(ValueError, match="no step ends"):
        res.value("S11", 0.75)
    with pytest.raises(ValueError, match="unknown quantity"):
        res.value("X11")
    q = PathQuantity.parse("tension.S11@1e0.pbc")
    assert (q.name, q.key) == ("tension.S11@1", "tension.S11@1.periodic")
    assert q.of(res) == res.value("S11", 1.0)
    with pytest.raises(ValueError, match="a time after @"):
        PathQuantity.parse("tension.S11@one")
    base = {
        "model": {"type": "boolean_spheres", "radius": 0.5, "volume_fraction": 0.2},
        "domain": {"periodic": True},
        "voxels": {"voxel_size": 0.25},
        "homogenization": {
            "method": "fft",
            "materials": {0: {"young": 7e4, "poisson": 0.33, "plasticity": {"yield": 100}},
                          1: {"young": 4e5, "poisson": 0.2}},
            "paths": {"tension": path},
        },
        "rve": {"sizes": [2, 3], "realizations": [3, 2]},
    }  # fmt: skip
    data = json.loads(json.dumps(base))
    data["rve"]["properties"] = ["tension.S11@1", "tension.p_0", "tension.S11.pbc"]
    cfg = load_config(data)
    assert cfg.rve.properties == ["tension.S11@1", "tension.p_0", "tension.S11.periodic"]
    for prop, match in [
        ("compression.S11", "unknown value"),
        ("tension.X11", "unknown quantity"),
        ("tension.TS11", "unknown quantity"),  # true stresses: finite strains only
        ("tension.S11@0.75", "no step"),  # the steps end at 0.5, 1, 1.5 and 2
        ("tension.S11.kubc", "solved under"),
    ]:
        data = json.loads(json.dumps(base))
        data["rve"]["properties"] = [prop]
        with pytest.raises(ConfigError, match=match):
            load_config(data)


@pytest.mark.slow
def test_rve_study_of_loading_paths(tmp_path):
    """An ensemble study of a plastic composite on voxels: the stresses of a path at the
    end of a step and at its end are analysed like the apparent moduli, in the report of
    the run and by morphogen fit."""
    from morphogen import cli, pipeline
    from morphogen.config import load_config

    cfg = {
        "model": {"type": "boolean_spheres", "radius": 0.5, "volume_fraction": 0.25},
        "domain": {"periodic": True},
        "seed": 3,
        "voxels": {"voxel_size": 0.25},
        "homogenization": {
            "method": "fft",
            "materials": {
                0: {"young": 7e4, "poisson": 0.33, "plasticity": {"yield": 100, "hardening": 500}},
                1: {"young": 4e5, "poisson": 0.2},
            },
            "properties": ["bulk_modulus"],
            "paths": {"tension": {"times": [0, 1, 2], "increments": [1, 2],
                                  "strain": {"11": [0, 0.001, 0.004]}}},
        },
        "rve": {"sizes": [2, 3], "realizations": [4, 3], "bootstrap": 0,
                "properties": ["bulk_modulus", "tension.S11@1", "tension.S11"]},
        "outputs": {"directory": str(tmp_path / "out"), "name": "spheres"},
    }  # fmt: skip
    outdir = pipeline.run(load_config(cfg))
    rows = pipeline.read_rows(outdir / "homogenization.csv")
    at_yield = [r for r in rows if r["property"] == "tension.S11@1"]
    assert len(at_yield) == 7 and {r["bc"] for r in at_yield} == {"periodic"}
    curve = pipeline.read_rows(outdir / "spheres_L2_0000_tension_periodic.csv")
    first = next(r for r in at_yield if r["size_index"] == 0 and r["realization"] == 0)
    assert first["value"] == pytest.approx(curve[1]["S11"], rel=1e-12)  # the end of step 1
    report = json.loads((outdir / "rve_report.json").read_text(encoding="utf-8"))
    keys = set(report["properties"])
    assert keys == {"bulk_modulus.periodic", "tension.S11@1.periodic", "tension.S11.periodic"}
    assert (outdir / "rve_tension.S11@1_mean.png").exists() or not _has_matplotlib()
    assert cli.main(["fit", str(outdir), "--property", "tension.S11", "--bootstrap", "0",
                     "-o", str(tmp_path / "fit")]) == 0  # fmt: skip
    fitted = json.loads((tmp_path / "fit" / "rve_report.json").read_text(encoding="utf-8"))
    assert list(fitted["properties"]) == ["tension.S11.periodic"]
    # every series of the files, the summaries of the paths left out
    assert cli.main(["fit", str(outdir), "--bootstrap", "0"]) == 0


def test_rve_study_of_measures_of_several_columns(tmp_path):
    """``rve.properties`` names a measure for all the columns that it gives (the whole study ran,
    then stopped at its report), and a realization without a phase counts for a zero fraction of it
    (the mean was that of the others, four times too large here)."""
    from morphogen import cli, pipeline
    from morphogen.config import load_config

    cfg = {
        "model": {"type": "boolean_spheres", "radius": 0.5, "intensity": 0.008},
        "domain": {"periodic": True},
        "seed": 4,
        "voxels": {"voxel_size": 0.25},
        "rve": {"sizes": [3, 5], "realizations": [12, 8], "bootstrap": 0,
                "properties": ["phase_fractions", "volume_fraction", "chords"]},
        "analysis": ["connectivity"],
        "outputs": {"directory": str(tmp_path / "out")},
    }  # fmt: skip
    outdir = pipeline.run(load_config(cfg))
    rows = pipeline.read_rows(outdir / "results.csv")
    assert 0.0 in [row["fraction_1"] for row in rows]
    report = json.loads((outdir / "rve_report.json").read_text(encoding="utf-8"))["properties"]
    assert set(report) >= {"fraction_0", "fraction_1", "volume_fraction", "mean_chord_0"}
    # the measures of the section analysis are in the table, and not analysed (they were nowhere)
    assert {"n_components", "percolates_x"} <= set(rows[0]) and "n_components" not in report
    means = {k: [s["mean"] for s in report[k]["statistics"]] for k in report}
    assert means["fraction_1"] == pytest.approx(means["volume_fraction"], rel=1e-12)
    small = [row["fraction_1"] for row in rows if row["size"] == 3.0]
    assert means["fraction_1"][0] == pytest.approx(sum(small) / 12, rel=1e-12)
    # and by the command line
    assert cli.main(["fit", str(outdir), "--property", "phase_fractions", "--bootstrap", "0",
                     "-o", str(tmp_path / "fit")]) == 0  # fmt: skip
    fitted = json.loads((tmp_path / "fit" / "rve_report.json").read_text(encoding="utf-8"))
    assert list(fitted["properties"]) == ["fraction_0", "fraction_1"]


def test_a_measure_that_no_realization_has(caplog):
    """Of the study that computed it, its name is told and the others are reported; alone, there is
    nothing to report. A table without the name asked for is a mistake, whose columns are told."""
    from morphogen import pipeline
    from morphogen.config import RVESpec

    rows = [{"size": s, "volume": s**3, "realization": k, "volume_fraction": 0.1 * k}
            for s in (2.0, 3.0) for k in range(4)]  # fmt: skip
    spec = RVESpec(bootstrap=0)
    report = pipeline.build_report(rows, spec, ["anisotropy", "volume_fraction"], computed=True)
    (one,) = report.analyses
    assert "anisotropy: no finite value in any realization (left out)" in caplog.text
    # the same variance at both sizes: neither RVE sizes nor an integral range (a division by zero)
    assert one.key == "volume_fraction" and one.fit.gamma == 0.0
    assert one.rve == [] and one.integral_range is None and one.point_variance > 0.0
    with pytest.raises(ValueError, match=r"^anisotropy: no finite value in any realization$"):
        pipeline.build_report(rows, spec, ["anisotropy"], computed=True)
    for absent in ("porosity", "anisotropy", "chords"):
        told = rf"unknown result columns \['{absent}'\]; available: \['size', .*'volume_fraction'\]"
        with pytest.raises(ValueError, match=told):
            pipeline.build_report(rows, spec, [absent])
        with pytest.raises(ValueError, match=told):  # beside one that it has too
            pipeline.build_report(rows, spec, ["volume_fraction", absent])


def test_constants_that_no_realization_has(tmp_path, caplog):
    """Grains that void separates have no piezoelectric d33 (no column) and no expansion (NaN
    alone): the study that asks for them tells it and reports the others. In its tables read
    again, the name that they lack is a mistake."""
    from morphogen import cli, pipeline
    from morphogen.config import RVESpec, load_config

    grains = {"young": 120e9, "poisson": 0.3, "expansion": 1e-5, "permittivity": 1.2e-8,
              "coupling": {"piezoelectric": {"e31": -5.0, "e33": 15.0, "e15": 12.0}}}  # fmt: skip
    names = ["volume_fraction", "piezoelectric.d33", "thermal_expansion.A11"]
    cfg = {
        "model": {"type": "boolean_spheres", "radius": 0.6, "volume_fraction": 0.05},
        "domain": {"periodic": True},
        "seed": 3,
        "voxels": {"voxel_size": 0.5},
        "homogenization": {"method": "fft", "materials": {0: "void", 1: grains},
                           "properties": ["piezoelectric", "thermal_expansion"]},
        "rve": {"sizes": [3.0, 4.0], "realizations": 2, "bootstrap": 0, "properties": names},
        "outputs": {"directory": str(tmp_path / "out")},
    }  # fmt: skip
    outdir = pipeline.run(load_config(cfg))
    report = json.loads((outdir / "rve_report.json").read_text(encoding="utf-8"))
    assert list(report["properties"]) == ["volume_fraction"]
    (told,) = [r.getMessage() for r in caplog.records if "no finite value" in r.getMessage()]
    assert all(name in told for name in names[1:]) and "volume_fraction" not in told
    assert cli.main(["fit", str(outdir), "--bootstrap", "0"]) == 0
    # a tensor of the study likewise
    rows, spec = pipeline.read_rows(outdir / "results.csv"), RVESpec(bootstrap=0)
    names = ["volume_fraction", "stiffness.periodic"]
    (one,) = pipeline.build_report(rows, spec, names, computed=True).analyses
    assert one.key == "volume_fraction" and "stiffness.periodic: no finite value" in caplog.text
    with pytest.raises(ValueError, match=r"no stiffness in the results for \['stiffness"):
        pipeline.build_report(rows, spec, names)


def test_fit_of_a_table_with_a_column_without_a_value(tmp_path, caplog, capsys):
    """The column of NaN alone is left out and told, whether all the columns are asked for or it is
    named beside another; alone, it is an error."""
    from morphogen import cli, pipeline

    rows = [{"volume": v, "k": 1.0 + 0.1 * i / v, "chord": math.nan}
            for v in (1.0, 8.0) for i in range(3)]  # fmt: skip
    pipeline.write_rows(tmp_path / "results.csv", rows)
    fit = ["fit", str(tmp_path / "results.csv"), "--bootstrap", "0", "-o", str(tmp_path / "fit")]
    for asked in ([], ["--property", "chord", "k"]):
        caplog.clear()
        assert cli.main([*fit, *asked]) == 0
        assert "chord: no finite value in any realization (left out)" in caplog.text
        report = json.loads((tmp_path / "fit" / "rve_report.json").read_text(encoding="utf-8"))
        assert list(report["properties"]) == ["k"]
    assert cli.main([*fit, "--property", "chord"]) == 2
    assert "error: chord: no finite value in any realization" in capsys.readouterr().err
    # the column of the volumes, by its name, is none of the properties but the one asked for; it
    # may split the rows
    pipeline.write_rows(tmp_path / "results.csv", [{"V": r["volume"], "k": r["k"]} for r in rows])
    for asked, series in (([], ["k"]), (["--group-by", "V"], ["k.1.0", "k.8.0"]),
                          (["--property", "V"], ["volume"])):  # fmt: skip
        assert cli.main([*fit, "--volume-column", "V", *asked]) == 0
        report = json.loads((tmp_path / "fit" / "rve_report.json").read_text(encoding="utf-8"))
        assert list(report["properties"]) == series


PLATE = {"plate": [{"thickness": 0.1}]}
SAMPLES = {  # voxels, mesh, method, then the volume of a size of 2, where the measures are taken
    "section": ({"section": "z"}, None, "fft", 4.0, None),
    "volume": ({}, None, "fft", 8.0, None),
    "plane": (None, {"plane": True}, "fe", 4.0, None),
    "space": (None, {}, "fe", 8.0, None),
    "plate": (None, PLATE, "fe", 4.0, None),
    "section and plane": ({"section": "z"}, {"plane": True}, "fe", 4.0, None),
    "volume, solved in the plane": ({}, {"plane": True}, "fe", 4.0, "the volume"),
    "section, solved in space": ({"section": "z"}, {}, "fe", 8.0, "a section"),
    "volume, a mesh written": ({}, {"plane": True}, "fft", 8.0, None),
    "section measured": ({"section": "z"}, {}, None, 4.0, None),
    "plane measured": (None, {"plane": True}, None, 4.0, None),
    "columnar grains": ({}, {}, "fe", 4.0, None),  # meshed in the plane by default
}


@pytest.mark.parametrize("case", SAMPLES)
def test_the_sizes_of_the_samples_of_a_study(case, caplog):
    """The size of a realization is the area of the planar samples on which a study solves its
    properties, or takes its measures when it has no other; a warning tells the measures taken
    on samples of another kind, but for grains whose volume has the measures of its section."""
    from morphogen import parallel
    from morphogen.config import load_config

    voxels, mesh, method, volume, measured = SAMPLES[case]
    data = {"model": {"type": "boolean_spheres", "radius": 0.5, "volume_fraction": 0.3},
            "domain": {"periodic": True}, "rve": {"sizes": [2], "realizations": [1]}}  # fmt: skip
    if case == "columnar grains":
        data["model"] = {"type": "seeded_laguerre", "dimension": 2, "diameter": 0.5,
                         "phase_fractions": [0.7, 0.3]}  # fmt: skip
    if voxels is not None:
        data["voxels"] = {"voxel_size": 0.5, **voxels}
    if mesh is not None:
        data["mesh"] = {"size": 0.5, **mesh}
    if method is not None:
        materials = {0: {"conductivity": 1.0}, 1: {"conductivity": 5.0}}
        data["homogenization"] = {"method": method, "materials": materials,
                                  "properties": ["conductivity"]}  # fmt: skip
    (item,) = parallel.items(load_config(data))
    assert item.ident == {"size_index": 0, "size": 2.0, "volume": volume, "realization": 0}
    told = [r.getMessage() for r in caplog.records if "rve.properties" in r.getMessage()]
    if measured is None:
        assert not told
    else:
        assert len(told) == 1 and f"volume_fraction on the voxels of {measured}" in told[0]


def test_a_study_of_sections(tmp_path, monkeypatch):
    """The volumes of a study of sections (``voxels.section``) are their areas: in its tables, in
    the statistics and the RVE sizes of its report, tensors too, which leaves out what the model
    gives for a volume (the integral range, the objects of an RVE); whether it runs at once or
    in tasks, goes on from records that hold the cubes of the sizes, or is fitted from its
    tables (those with the cubes of the sizes are read as cubes)."""
    from morphogen import cli, parallel, pipeline
    from morphogen.config import load_config

    def read(folder):
        return json.loads((folder / "rve_report.json").read_text(encoding="utf-8"))

    monkeypatch.setattr(rve_report, "plot", lambda report, outdir: [])  # no figures: faster
    data = {
        "model": {"type": "boolean_spheres", "radius": 0.4, "volume_fraction": 0.3},
        "domain": {"periodic": True},
        "seed": 5,
        "voxels": {"voxel_size": 0.25, "section": "x"},
        "homogenization": {
            "method": "fft",
            "materials": {0: {"conductivity": 1.0}, 1: {"conductivity": 5.0}},
            "properties": ["conductivity", "conductivity_tensor"],
        },
        "rve": {"sizes": [2, 3], "realizations": [4, 3], "bootstrap": 0, "gamma": 1.0},
        "outputs": {"directory": str(tmp_path / "once")},
    }
    once = pipeline.run(load_config(data))
    for name in ("results.csv", "homogenization.csv"):
        sizes = {(row["size"], row["volume"]) for row in pipeline.read_rows(once / name)}
        assert sizes == {(2.0, 4.0), (3.0, 9.0)}
    report = read(once)
    tensor = report["tensors"]["conductivity_tensor.periodic"]
    for study in (*report["properties"].values(), tensor, *tensor["components"].values()):
        assert study["dimension"] == 2
        assert [s["edge"] for s in study.get("statistics", study.get("volumes"))] == [2.0, 3.0]
        for size in study.get("rve", ()):
            assert size["edge"] == math.sqrt(size["volume"]) and "count" not in size
    theory = report["properties"]["volume_fraction"]["theory"]
    assert theory["volume_fraction"] == pytest.approx(0.3)
    assert not {"integral_range", "variance_exponent"} & set(theory)
    md = (once / "rve_report.md").read_text(encoding="utf-8")
    assert "A2* = " in md and "| series | 2^2 | 3^2 |" in md and "^3" not in md
    # in tasks, a realization lost, the records of the others with the cubes of the sizes
    data["outputs"]["directory"] = str(tmp_path / "split")
    for task in (0, 1):
        split = pipeline.run(load_config(data), task_id=task, n_tasks=2)
    for path in sorted((split / "records").glob("*.json"))[1:]:
        record = json.loads(path.read_text(encoding="utf-8"))
        for row in (record["row"], *record["fe_rows"]):
            row["volume"] = row["size"] ** 3
        path.write_text(json.dumps(record), encoding="utf-8")
    parallel.merge(split)
    assert read(split) == report
    sorted((split / "records").glob("*.json"))[0].unlink()
    pipeline.run(load_config(data), resume=True)
    assert read(split) == report
    # fitted from the tables
    fit = ["fit", str(once), "--property", "volume_fraction", "conductivity_tensor", "conductivity",
           "--gamma", "1", "--bootstrap", "0", "-o", str(tmp_path / "fit")]  # fmt: skip
    assert cli.main(fit) == 0
    fitted = read(tmp_path / "fit")
    assert fitted["tensors"] == report["tensors"]
    for key, study in fitted["properties"].items():
        assert study == {k: v for k, v in report["properties"][key].items() if k != "theory"}
    for name in ("results.csv", "homogenization.csv"):
        rows = pipeline.read_rows(once / name)
        pipeline.write_rows(once / name, [{**row, "volume": row["size"] ** 3} for row in rows])
    assert cli.main(fit) == 0
    fitted = read(tmp_path / "fit")
    for study in (*fitted["properties"].values(), *fitted["tensors"].values()):
        assert "dimension" not in study
    # one size of 1, whose square is its cube
    data["rve"].update(sizes=[1], realizations=[3])
    data["outputs"]["directory"] = str(tmp_path / "unit")
    report = read(pipeline.run(load_config(data)))
    assert all(p["dimension"] == 2 for p in (*report["properties"].values(),
                                             *report["tensors"].values()))  # fmt: skip


def _has_matplotlib() -> bool:
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


def _orthotropic_stiffness() -> np.ndarray:
    """An orthotropic stiffness whose three shear moduli differ (G23 = 7, G31 = 11, G12 =
    17), as its Young's moduli and Poisson's ratios, so that an exchange of components
    shows (Voigt 11 22 33 23 31 12, engineering shears)."""
    young = (120.0, 80.0, 60.0)
    s = np.diag([*(1.0 / e for e in young), 1.0 / 7.0, 1.0 / 11.0, 1.0 / 17.0])
    for (i, j), nu in (((0, 1), 0.3), ((0, 2), 0.25), ((1, 2), 0.2)):
        s[i, j] = s[j, i] = -nu / young[i]
    return np.linalg.inv(s)


def _tensors_of_rows(rows, prefix: str = "stiffness.periodic.C") -> np.ndarray:
    """The stiffness of each row of results from its columns C11 ... C66."""
    out = np.zeros((len(rows), 6, 6))
    for k, row in enumerate(rows):
        for i in range(6):
            for j in range(i, 6):
                out[k, i, j] = out[k, j, i] = row[f"{prefix}{i + 1}{j + 1}"]
    return out


def test_a_study_of_layers_that_void_separates(tmp_path):
    """The compliance of their mean stiffness and the mean of their compliances have no value, as
    in the rows of the realizations, and the moduli across them are zero."""
    from morphogen import pipeline
    from morphogen.config import load_config

    outdir = pipeline.run(load_config({
        "model": {"type": "random_laminate", "thickness": 0.6, "spacing": 0.9, "axis": 2,
                  "hole_fraction": 0.2, "hole_radius": 0.35},
        "domain": {"periodic": True},
        "seed": 3,
        "voxels": {"voxel_size": 0.25},
        "homogenization": {"materials": {0: "void", 1: {"young": 100.0, "poisson": 0.3}},
                           "properties": ["stiffness"], "method": "fft", "tolerance": 1e-4},
        "rve": {"sizes": [2, 3], "realizations": [2, 2], "bootstrap": 0,
                "properties": ["stiffness"]},
        "outputs": {"directory": str(tmp_path)},
    }))  # fmt: skip
    rows = pipeline.read_rows(outdir / "results.csv")
    volumes = pipeline.read_rows(outdir / "rve_stiffness.csv")
    assert len(rows) == 4 and len(volumes) == 2
    for row in rows:
        assert row["stiffness.periodic.E1"] > 1.0 and row["stiffness.periodic.E3"] == 0.0
        assert np.isnan(row["stiffness.periodic.S33"])
    for row in volumes:
        assert row["C11"] > 1.0 and row["C33"] == row["C44"] == 0.0
        assert not any(isinstance(v, float) and np.isfinite(v) for k, v in row.items()
                       if k.startswith("S"))  # fmt: skip


def test_mean_stiffness_and_compliance_per_volume(tmp_path):
    """Per volume, the mean stiffness is the average of the tensors of the realizations, its
    compliance S = Cbar^-1 (S Cbar = I, the mean of the compliances apart), the standard
    deviations those of each component; the shear components keep their slots (Voigt 11 22
    33 23 31 12) in the tables, the CSV and the JSON; the components that do not vanish on
    average have RVE sizes, the couplings that do have none."""
    from morphogen import pipeline
    from morphogen.config import RVESpec
    from morphogen.homogenization.postprocess import NOTATION, matrix_entries

    c0 = _orthotropic_stiffness()
    rng = np.random.default_rng(3)
    rows = []
    for edge, n in ((10, 8), (20, 6), (40, 5)):
        for r in range(n):
            noise = rng.standard_normal((6, 6))
            c = c0 + 0.3 * (edge / 10.0) ** -1.5 * (noise + noise.T)  # D^2 ~ 1 / V
            row = {"size": float(edge), "volume": float(edge) ** 3, "realization": r}
            entries = matrix_entries(c, "C").items()
            rows.append(row | {f"stiffness.periodic.{k}": v for k, v in entries})
    (t,) = rve.tensors_from_rows(rows, options=rve.StudyOptions(bootstrap=0))
    assert t.key == "stiffness.periodic" and t.notation == NOTATION
    np.testing.assert_array_equal(t.n, [8, 6, 5])
    tensors, volumes = _tensors_of_rows(rows), np.array([r["volume"] for r in rows])
    for k, v in enumerate(t.volume):
        mine = tensors[volumes == v]
        np.testing.assert_allclose(t.mean[k], mine.mean(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(t.std[k], mine.std(axis=0, ddof=1), rtol=1e-10)
        np.testing.assert_allclose(t.compliance[k] @ t.mean[k], np.eye(6), atol=1e-12)
        inverses = np.linalg.inv(mine)
        np.testing.assert_allclose(t.mean_compliance[k], inverses.mean(axis=0), rtol=1e-10)
        np.testing.assert_allclose(t.compliance_std[k], inverses.std(axis=0, ddof=1), rtol=1e-8)
    # the shears in their slots: C44 = G23, C55 = G31, C66 = G12 and S44 = 1 / G23 ...
    for slot, g in ((3, 7.0), (4, 11.0), (5, 17.0)):
        assert t.mean[-1][slot, slot] == pytest.approx(g, rel=0.01)
        assert t.compliance[-1][slot, slot] == pytest.approx(1.0 / g, rel=0.01)
    sized = {name for name, a in t.components.items() if a.rve}
    orthotropic = {f"{x}{ij}" for x in "CS" for ij in ("11", "22", "33", "12", "13", "23")}
    assert orthotropic | {"C44", "C55", "C66", "S44", "S55", "S66"} <= sized
    assert not sized & {"C14", "C15", "C16", "C24", "S14", "S56"}
    assert t.components["C11"].fit.gamma == pytest.approx(1.0, abs=0.3)
    # the report of a study of the stiffness alone: its tables, CSV and JSON
    report = pipeline.build_report(rows, RVESpec(bootstrap=0), ["stiffness"])
    assert report.analyses == [] and [x.key for x in report.tensors] == ["stiffness.periodic"]
    files = {f.name for f in rve_report.write(report, tmp_path)}
    assert {"rve_report.json", "rve_report.md", "rve_stiffness.csv"} <= files
    table = pipeline.read_rows(tmp_path / "rve_stiffness.csv")
    assert [r["n"] for r in table] == [8, 6, 5] and table[0]["bc"] == "periodic"
    assert table[-1]["C44"] == pytest.approx(t.mean[-1][3, 3], rel=1e-12)
    assert table[-1]["S66"] == pytest.approx(t.compliance[-1][5, 5], rel=1e-12)
    assert table[-1]["C55_std"] == pytest.approx(t.std[-1][4, 4], rel=1e-12)
    data = json.loads((tmp_path / "rve_report.json").read_text(encoding="utf-8"))
    data = data["tensors"]["stiffness.periodic"]
    assert data["notation"] == NOTATION
    assert "inverse of the mean" in data["definitions"]["compliance"]
    top = data["volumes"][-1]
    s_c = np.array(top["compliance"]) @ np.array(top["stiffness"])
    np.testing.assert_allclose(s_c, np.eye(6), atol=1e-12)
    assert top["stiffness"][3][3] == pytest.approx(t.mean[-1][3, 3], rel=1e-12)
    assert data["components"]["C44"]["rve"] and not data["components"]["C14"]["rve"]
    md = (tmp_path / "rve_report.md").read_text(encoding="utf-8")
    assert "## Mean stiffness Cbar_ij +/- 2 D (PBC; Voigt 11 22 33 23 31 12" in md
    assert "## Compliance S_ij = Cbar^-1 +/- 2 D (PBC" in md
    assert "## RVE sizes per component (PBC; fitted gamma)" in md and "| C44 | 7.0" in md
    tex = (tmp_path / "rve_report.tex").read_text(encoding="utf-8")
    assert "Cbar$^{-1}$" in tex and "^-" not in tex and tex.count("{") == tex.count("}")
    if _has_matplotlib():
        assert (tmp_path / "rve_stiffness_periodic.png").exists()
    # every series asked: the tensors join; other properties named: they do not
    assert pipeline.build_report(rows, RVESpec(bootstrap=0)).tensors
    others = [r | {"k": 1.0 + 0.01 * i} for i, r in enumerate(rows)]
    assert not pipeline.build_report(others, RVESpec(bootstrap=0), ["k"]).tensors
    with pytest.raises(ValueError, match="no stiffness"):
        pipeline.build_report([{"volume": 8.0, "k": 1.0}], RVESpec(), ["stiffness"])
    assert rve.is_tensor("stiffness") and rve.is_tensor("stiffness.kubc")
    assert not rve.is_tensor("stiffness.kubc.C44") and not rve.is_tensor("bulk_modulus")


def test_mean_resistivity_of_samples_that_hardly_conduct():
    """Each sample has its resistivity, whatever the conductivity of the others: those that do not
    percolate, sixteen orders of magnitude below, make the mean of the resistivities."""
    ohms = [1.0e14, 0.8e14, 0.7e14, 1e-2]
    t = rve.tensor_statistics([8.0] * 4, [np.eye(3) / r for r in ohms],
                              prop="electrical_conductivity_tensor")  # fmt: skip
    mean = t.components["S11"].stats
    assert mean.n[0] == 4 and mean.mean[0] == pytest.approx(np.mean(ohms), rel=1e-12)
    np.testing.assert_allclose(t.mean_compliance[0], np.mean(ohms) * np.eye(3), rtol=1e-12)


def test_couplings_zero_to_round_off():
    """Exactly symmetric realizations (laminates: their couplings 1e-17 of the diagonal, of
    one sign, the round-off of the solver) have no coupling distinguished from zero, in C
    or in S, whatever its t statistic; the diagonal and the orthotropic components keep
    their RVE sizes."""
    from morphogen.homogenization.postprocess import matrix_entries

    c0 = _orthotropic_stiffness()
    rng = np.random.default_rng(5)
    coupled = np.ones((6, 6), dtype=bool)
    coupled[:3, :3] = False
    coupled[[3, 4, 5], [3, 4, 5]] = False
    rows = []
    for edge, n in ((10, 6), (20, 5), (40, 4)):
        for r in range(n):
            noise = rng.standard_normal((6, 6))
            c = c0 + 0.3 * (edge / 10.0) ** -1.5 * (noise + noise.T) * ~coupled
            off = 1e-17 * c0[0, 0] * (4.0 + 0.5 * rng.random((6, 6)))  # one sign
            c = c + np.where(coupled, off + off.T, 0.0)
            row = {"size": float(edge), "volume": float(edge) ** 3, "realization": r}
            entries = matrix_entries(c, "C").items()
            rows.append(row | {f"stiffness.periodic.{k}": v for k, v in entries})
    (t,) = rve.tensors_from_rows(rows, options=rve.StudyOptions(bootstrap=0))
    couplings = [f"{x}{i + 1}{j + 1}" for x in "CS" for i in range(6) for j in range(i, 6)
                 if coupled[i, j]]  # fmt: skip
    assert len(couplings) == 24
    assert not any(t.significant(name) for name in couplings)
    assert not any(t.components[name].rve for name in couplings)
    sized = {name for name, a in t.components.items() if a.rve}
    assert {"C11", "C12", "C44", "C66", "S11", "S23", "S55"} <= sized


def test_rve_study_of_the_stiffness(tmp_path, capsys):
    """An ensemble study of the apparent stiffness of two orthotropic phases on voxels (FFT):
    per volume, the mean C of rve_report.json and rve_stiffness.csv is the average of the
    tensors of the realizations in results.csv, S Cbar = I, the shear moduli in their slots;
    the configuration names it 'stiffness', morphogen fit analyses it again."""
    from morphogen import cli, pipeline
    from morphogen.config import load_config

    c0 = _orthotropic_stiffness()
    cfg = {
        "model": {"type": "boolean_spheres", "radius": 0.5, "volume_fraction": 0.3},
        "domain": {"periodic": True},
        "seed": 5,
        "voxels": {"voxel_size": 0.5},
        "homogenization": {
            "method": "fft",
            "materials": {0: {"stiffness": c0.tolist()}, 1: {"stiffness": (3 * c0).tolist()}},
            "properties": ["stiffness"],
        },
        "rve": {"sizes": [2, 3], "realizations": [3, 2], "bootstrap": 0,
                "properties": ["stiffness"]},
        "outputs": {"directory": str(tmp_path / "out"), "name": "ortho"},
    }  # fmt: skip
    config = load_config(cfg)
    assert config.rve.properties == ["stiffness.periodic"]
    outdir = pipeline.run(config)
    rows = pipeline.read_rows(outdir / "results.csv")
    tensors, volumes = _tensors_of_rows(rows), np.array([r["volume"] for r in rows])
    report = json.loads((outdir / "rve_report.json").read_text(encoding="utf-8"))
    assert report["properties"] == {}  # the tensors alone were asked
    study = report["tensors"]["stiffness.periodic"]
    table = pipeline.read_rows(outdir / "rve_stiffness.csv")
    assert [v["n"] for v in study["volumes"]] == [3, 2]
    for entry, row in zip(study["volumes"], table, strict=True):
        mean = tensors[volumes == entry["volume"]].mean(axis=0)
        s = np.array(entry["compliance"])
        np.testing.assert_allclose(entry["stiffness"], mean, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(s @ mean, np.eye(6), atol=1e-9)
        assert row["C44"] == pytest.approx(mean[3, 3], rel=1e-10)
        assert row["S44"] == pytest.approx(s[3, 3], rel=1e-10)
        # G23 < G31 < G12 in both phases: so in the mean, in the slots 44, 55, 66
        assert mean[3, 3] < mean[4, 4] < mean[5, 5] and s[3, 3] > s[4, 4] > s[5, 5]
        assert mean[3, 3] / mean[4, 4] == pytest.approx(7.0 / 11.0, rel=0.1)
        assert mean[5, 5] / mean[4, 4] == pytest.approx(17.0 / 11.0, rel=0.1)
    md = (outdir / "rve_report.md").read_text(encoding="utf-8")
    assert "## Mean stiffness Cbar_ij +/- 2 D (PBC" in md and "| realizations | 3 | 2 |" in md
    assert (outdir / "rve_stiffness_periodic.png").exists() or not _has_matplotlib()
    assert cli.main(["fit", str(outdir), "--property", "stiffness", "--bootstrap", "0"]) == 0
    assert "## Compliance S_ij = Cbar^-1 +/- 2 D (PBC" in capsys.readouterr().out
