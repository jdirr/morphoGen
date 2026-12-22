"""The public functions that the library itself does not call (their users do): each is called
here, so that a change that breaks one does not go unseen."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats

import morphogen as mg
from morphogen import pipeline, rve, theory
from morphogen.config import load_config
from morphogen.interop.arrays import to_torch
from morphogen.io.medit import read_sol, write_sol
from morphogen.kirigami.geometry import point_segments
from morphogen.laminates import delamination
from morphogen.orientations import euler_to_matrix, random_orientations
from morphogen.rve.report import markdown
from morphogen.validation.delamination import T300_977, T300_DCB, predict_t300
from morphogen.variants import product_orientations, variants


def test_a_tensor_of_pytorch_shares_the_buffer(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(from_dlpack=np.from_dlpack))
    image = mg.VoxelImage(np.arange(24.0).reshape(2, 3, 4))
    assert np.shares_memory(to_torch(image), image.data)
    assert np.array_equal(to_torch(image, dtype="float32"), image.data)
    assert to_torch(image, dtype="float32").dtype == np.float32


def test_solutions_of_medit(tmp_path):
    values = np.array([0.1, -2.5e-9, 3.0])
    assert np.array_equal(read_sol(write_sol(tmp_path / "sizes.sol", values)), values)
    (tmp_path / "vector.sol").write_text("Dimension 3\nSolAtVertices\n1\n1 2\n0 0 1\nEnd\n")
    with pytest.raises(ValueError, match="not a scalar"):
        read_sol(tmp_path / "vector.sol")


def test_distances_from_points_to_segments():
    a, b = np.array([[0.0, 0.0], [5.0, 5.0]]), np.array([[2.0, 0.0], [5.0, 5.0]])
    distances, closest = point_segments([[1.0, 3.0], [5.0, 1.0]], a, b)
    assert np.allclose(distances, [[3.0, np.hypot(4.0, 2.0)], [np.hypot(3.0, 1.0), 4.0]])
    assert np.allclose(closest, [[[1.0, 0.0], [5.0, 5.0]], [[2.0, 0.0], [5.0, 5.0]]])


def test_fractions_and_quantiles():
    assert theory.boolean_volume_fraction(0.2, 3.0) == pytest.approx(1.0 - np.exp(-0.6))
    assert stats.norm.cdf(theory.normal_quantile(0.975)) == pytest.approx(0.975)


def test_crystals_of_the_variants_of_a_parent():
    transforms, _ = variants("KS")
    parents = euler_to_matrix(random_orientations(np.random.default_rng(2), len(transforms)))
    crystals = product_orientations(parents, transforms)
    assert np.allclose(crystals[5], transforms[5] @ parents[5])
    of_one = product_orientations(parents[0], transforms)
    assert np.allclose(of_one[7], transforms[7] @ parents[0])


def test_forces_of_delamination():
    """The force of an end-notched flexure test is that of ``G = P²/(2 B) dC/da``; the double
    cantilever beam of a record, coarse and before its crack moves, has the stiffness of
    the corrected beam theory."""
    test = {"width": 20.0, "arm": 1.98}
    force = delamination.enf_force(T300_977, **test, crack=30.0, toughness=0.9)
    compliance = [delamination.enf_compliance(T300_977, **test, crack=a, half_span=60.0)
                  for a in (29.99, 30.01)]  # fmt: skip
    assert force**2 / (2 * 20.0) * np.diff(compliance)[0] / 0.02 == pytest.approx(0.9)
    result, peak = predict_t300(size=5.0, steps=2)
    beam = {k: T300_DCB[k] for k in ("width", "arm", "toughness")}
    of_beam, opening = delamination.dcb_force(T300_977, **beam, crack=T300_DCB["precrack"])
    assert result.force[1] / result.displacement[1] == pytest.approx(of_beam / opening, rel=0.1)
    assert peak == result.force.max()


@pytest.mark.parametrize("run", [pipeline.run_batch, pipeline.run_ensemble])
def test_the_share_of_a_task(run, tmp_path):
    batch = {"realizations": 4, "domain": {"size": 1.0}}
    study = {"rve": {"sizes": [1.0, 2.0], "realizations": 2, "bootstrap": 0}}
    cfg = load_config({
        "seed": 3, "voxels": {"voxel_size": 0.125},
        **(batch if run is pipeline.run_batch else study),
        "model": {"type": "boolean_spheres", "radius": 0.3, "volume_fraction": 0.3},
        "outputs": {"directory": str(tmp_path)}})  # fmt: skip
    for task in range(2):
        run(cfg, tmp_path, task, 2)
    rows = pipeline.collect_results(tmp_path)
    assert len({(row.get("size"), row["realization"]) for row in rows}) == len(rows) == 4


def test_the_report_of_a_study_in_markdown():
    rng = np.random.default_rng(4)
    rows = [{"edge": e, "volume": e**3, "k": rng.normal(1.0, e**-1.5)} for e in (2.0, 4.0, 8.0)
            for _ in range(6)]  # fmt: skip
    report = rve.analyze_study(
        rve.series_from_rows(rows, properties=["k"]), rve.StudyOptions(bootstrap=0)
    )
    assert pipeline.report_markdown(report) == markdown(report)
    assert "| k |" in pipeline.report_markdown(report)
