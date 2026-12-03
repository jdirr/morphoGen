"""The model ``staggered_composite``: staggered tablets in a thin compliant matrix, the
tension-shear chain of nacre and of the mineralized collagen fibril (Abid, Mirkhalaf and
Barthelat 2018; Jäger and Fratzl, after Fratzl and Weinkamer 2007): the arrangements and
their exact fractions, the statistics of the disorder (Abid et al., Eqs. 19 to 22), the
shear-lag network against the closed forms and the figures of Abid et al., and the FFT
solver against the closed forms."""

import json
import math

import numpy as np
import pytest

import morphogen as mg
import morphogen.models.staggered  # (registers the model)
from morphogen.homogenization import Material, homogenize
from morphogen.homogenization.materials import VOID
from morphogen.models import Microstructure, model_from_config
from morphogen.models.staggered import (
    FILLER,
    MATRIX,
    TABLETS,
    InterfaceLaw,
    StaggeredComposite,
    StaggeredStructure,
    ductility_ratio,
    line_offsets,
    shear_lag_modulus,
    spreads,
    strength_ratio,
    tension_shear_modulus,
)

# -- the generic checks of the models (tests/test_models_base.py) -----------------------------

CONFIGS = {
    "running_bond": {"tablet_length": 2.0, "tablet_thickness": 0.6, "interface_thickness": 0.15,
                     "disorder": 0.05},
    "columnar": {"arrangement": "columnar", "tablet_length": 2.0, "tablet_thickness": 0.6,
                 "interface_thickness": 0.15, "end_gap": 0.3, "disorder": 0.1},
    "collagen": {"arrangement": "stepped", "tablet_length": 2.64, "tablet_thickness": 0.6,
                 "interface_thickness": 0.15, "end_gap": 0.36, "fill_gaps": True},
    "sheet": {"arrangement": "sheet", "tablet_length": 1.5, "tablet_thickness": 0.5,
              "interface_thickness": 0.1, "disorder": 0.05},
    "lines_3d": {"dimension": 3, "tablet_length": 2.0, "tablet_thickness": 0.6,
                 "interface_thickness": 0.15, "tablet_width": 1.0, "disorder": 0.05},
}  # fmt: skip


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_config_and_json_round_trips(name, periodic):
    """The checks of every model; the implicit functions agree with the phases, the labels
    with the phases of their cells."""
    model = model_from_config({"type": "staggered_composite", **CONFIGS[name]})
    assert model_from_config(model.to_config()) == model
    assert json.loads(json.dumps(model.to_config())) == model.to_config()
    for p in type(model).parameters():
        assert {"name", "kind", "default", "required", "unit", "doc"} <= set(p) and p["doc"]
    domain = mg.Domain.cube(8.0, periodic=periodic)
    micro = model.generate(domain, seed=3)
    data = json.loads(json.dumps(micro.to_dict()))
    back = Microstructure.from_dict(data)
    assert isinstance(back, StaggeredStructure)
    assert back.model == model and back.seed == micro.seed
    a, b = micro.voxelize(shape=24), back.voxelize(shape=24)
    assert np.array_equal(a.data, b.data)
    assert a.metadata["model"]["type"] == "staggered_composite" and a.metadata["phases"]
    assert set(np.unique(a.data)) <= set(model.active_phases())
    # same seed, same realization
    again = model.generate(domain, seed=3).voxelize(shape=24)
    assert np.array_equal(again.data, a.data)
    # the implicit functions: negative in their phase only; the level set of the tablets
    rng = np.random.default_rng(1)
    pts = domain.lower + rng.random((20_000, 3)) * domain.lengths
    phases = micro.phases(pts)
    levels = micro.phase_level_sets_at(pts)
    implicit = micro.implicit_phases()
    which = np.array(implicit)[np.argmin(np.column_stack([levels[k] for k in implicit]), 1)]
    assert np.array_equal(which, phases)
    assert np.array_equal(micro.level_set_at(pts) < 0, micro.contains(pts))
    assert model.has_level_set == (implicit == [MATRIX, TABLETS])
    lab = micro.labels(shape=24)
    assert np.array_equal(micro.cell_phases[lab.data], a.data)


# -- 1. the exact fractions ---------------------------------------------------------------------


def test_regular_cells_whole_voxels():
    """The regular cells of the four arrangements in whole voxels (pitch, gaps and offsets
    whole numbers of voxels): the voxels give the fractions of the theory exactly, ``phi (1 -
    g / P)`` for the tablets and ``phi g / P`` for the filled gaps."""
    for arrangement, overlap, length in (("running_bond", None, 118), ("columnar", 0.25, 118),
                                         ("stepped", 0.2, 116)):  # fmt: skip
        model = StaggeredComposite(tablet_length=length, tablet_thickness=12,
                                   interface_thickness=2, end_gap=2, arrangement=arrangement,
                                   overlap=overlap, fill_gaps=True)  # fmt: skip
        cell = model.regular_cell()
        lx, ly = (round(v) for v in cell.domain.lengths[:2])
        img = cell.voxelize(shape=(lx, ly, 1)).data
        theory = model.theory(cell.domain)
        assert np.mean(img == TABLETS) == pytest.approx(theory["volume_fraction"], abs=1e-14)
        assert np.mean(img == FILLER) == pytest.approx(theory["filler_fraction"], abs=1e-14)
        assert cell.volume_fraction() == pytest.approx(theory["volume_fraction"], rel=1e-14)
        assert theory["volume_fraction"] == pytest.approx(12 / 14 * length / (length + 2))
        assert cell.lines == (model._step(), 1)
        labels = cell.labels(shape=(lx, ly, 1)).data
        assert len(np.unique(labels[img == TABLETS])) == cell.n_tablets
    with pytest.raises(ValueError, match="sheet"):
        StaggeredComposite(arrangement="sheet").regular_cell()


@pytest.mark.parametrize("dimension", [2, 3])
def test_fractions_of_disordered_boxes(dimension):
    """In a periodic box the tablets of a line take its length less one gap per tablet,
    whatever the disorder: ``phi (1 - g / P)`` exactly (times ``w / (w + t_i)`` in 3D),
    against Monte Carlo (within four standard errors), the fillers ``phi g / P``; a window
    of a larger arrangement holds the same fractions on average."""
    model = StaggeredComposite(tablet_length=2.0, tablet_thickness=0.3, interface_thickness=0.1,
                               end_gap=0.2, disorder=0.1, fill_gaps=True, dimension=dimension,
                               tablet_width=0.8)  # fmt: skip
    domain = mg.Domain(size=(12.0, 6.4, 7.2 if dimension == 3 else 1.0))  # whole rows, lines
    micro = model.generate(domain, seed=4)
    theory = model.theory(domain)
    assert micro.volume_fraction() == pytest.approx(theory["volume_fraction"], rel=1e-12)
    assert micro.filler_fraction() == pytest.approx(theory["filler_fraction"], rel=1e-12)
    section = 0.75 if dimension == 2 else 0.75 * 0.8 / 0.9
    assert theory["volume_fraction"] == pytest.approx(section * (1 - 0.2 / 2.2), rel=1e-12)
    rng = np.random.default_rng(5)
    n = 400_000
    for box in (domain, mg.Domain(size=domain.lengths, periodic=False)):
        m = micro if box.periodic else model.generate(box, seed=4)
        ph = m.phases(box.lower + rng.random((n, 3)) * box.lengths)
        for phase, key in ((TABLETS, "volume_fraction"), (FILLER, "filler_fraction")):
            f = theory[key] if box.periodic else model.theory()[key]
            se = math.sqrt(f * (1 - f) / n)
            tolerance = 4 * se if box.periodic else 0.03 * f + 4 * se
            assert float(np.mean(ph == phase)) == pytest.approx(f, abs=tolerance), (box, phase)
    # the voxels: the faces of the rows (and lines) on those of the voxels, the ends of the
    # tablets anywhere along x
    img = micro.voxelize(shape=(240, 128, 1) if dimension == 2 else (120, 64, 72))
    assert float(np.mean(img.data == TABLETS)) == pytest.approx(theory["volume_fraction"],
                                                                rel=0.01)  # fmt: skip


# -- the arrangements -----------------------------------------------------------------------------


def test_arrangements_and_the_hodge_petruska_array():
    """The offsets of the rows: 0 and P/2 (running bond), 0 and (1 - kappa) P (columnar),
    kappa P from row to row (stepped), uniform (sheet). The stepped stack of kappa = 0.2 and
    gaps of 0.12 P is the Hodge-Petruska array: molecules of 295 nm in a pitch of 5 D = 335
    nm, each row shifted by D = 67 nm, so that along the fibril each D-period holds a gap zone
    of 40 nm (one molecule in five missing) and an overlap zone of 27 nm (Buehler et al.
    2008, Fig. 44 after Landis et al.: 40 and 27 nm)."""
    rng = np.random.default_rng(0)
    assert np.array_equal(line_offsets("running_bond", 0.5, 4, 1, rng).ravel(), [0, 0.5, 0, 0.5])
    assert np.allclose(line_offsets("columnar", 0.25, 4, 1, rng).ravel(), [0, 0.75, 0, 0.75])
    assert np.allclose(line_offsets("stepped", 0.2, 5, 1, rng).ravel(), [0, 0.2, 0.4, 0.6, 0.8])
    assert np.allclose(line_offsets("running_bond", 0.5, 2, 2, rng), [[0, 0.5], [0.5, 0]])
    # the sheet: relative offsets of consecutive rows uniform (mean 1/2, variance 1/12)
    sheet = StaggeredComposite(arrangement="sheet", tablet_length=1.0, tablet_thickness=0.1,
                               interface_thickness=0.02)  # fmt: skip
    micro = sheet.generate(mg.Domain(size=(4.08, 600.0, 1.0)), seed=1)
    rel = np.mod(np.diff(micro.nominal) / micro.pitch, 1.0)
    assert rel.mean() == pytest.approx(0.5, abs=4 * math.sqrt(1 / 12 / len(rel)))
    assert rel.var() == pytest.approx(1 / 12, rel=0.1)
    # collagen: the Hodge-Petruska array
    d_period = 67.0
    pitch = 5 * d_period
    collagen = StaggeredComposite(arrangement="stepped", overlap=0.2, tablet_length=0.88 * pitch,
                                  end_gap=0.12 * pitch, tablet_thickness=1.5,
                                  interface_thickness=0.3)  # fmt: skip
    theory = collagen.theory()
    assert theory["pitch"] == pytest.approx(335.0)
    assert theory["short_overlap"] == pytest.approx(26.8) and theory["long_overlap"] == 227.8
    cell = collagen.regular_cell()
    assert cell.lines == (5, 1)
    x = (np.arange(3350) + 0.5) * pitch / 3350
    y = 0.15 + 0.75 + np.arange(5)[:, None] * 1.8  # the middle of each row
    pts = np.column_stack([np.tile(x, 5), np.repeat(y, len(x)), np.zeros(5 * len(x))])
    missing = (~cell.contains(pts)).reshape(5, -1).sum(axis=0)  # rows in their gap, by x
    assert missing.max() == 1  # one molecule in five at most
    gap_zone = missing.reshape(5, -1).mean(axis=1) * d_period  # per D-period, nm
    assert np.allclose(gap_zone, 40.2, atol=0.1)  # gap 40 nm, overlap 27 nm


# -- 2. the statistics of a realization (Abid et al., Eqs. 19 to 22) ---------------------------


def _sve(arrangement, disorder, n=60, overlap=None, gap=0.0, seed=1, rho=10.0):
    model = StaggeredComposite(tablet_length=rho, tablet_thickness=1.0, interface_thickness=0.1,
                               end_gap=gap, arrangement=arrangement, overlap=overlap,
                               disorder=disorder)  # fmt: skip
    domain = mg.Domain(size=(n * model.pitch, n * model.row_period, 1.0))
    return model.generate(domain, seed=seed)


def test_statistics_of_the_disorder():
    """Abid et al. (2018) move the nodes by Gaussian displacements of standard deviation
    ``sqrt(2) Delta rho t`` (Eq. 22), so that the aspect ratios of the tablets, ``(x_{i+1} -
    x_{i-1}) / 2t`` (Eq. 20), spread by ``Delta rho``. On 60 x 60 tablets of mean aspect ratio
    10: the mean aspect ratio is 10 exactly (the tablets of a periodic row fill it less its
    gaps), its standard deviation 0.0503 rho_bar for 0.05 and 0.1257 for 0.125; the mean
    overlap ratio (Eq. 21) 0.500, 0.249 and 0.199 for kappa = 1/2, 1/4 and 0.2 at 0.05, its
    standard deviation ``sqrt(2) Delta rho / rho_bar (1 - kappa (1 - kappa) / 2)^(1/2)`` to
    first order (0.0647 for 0.0661 in the running bond). Eq. 21 as printed, a difference of
    two nodes over twice the cell, gives kappa / 2 on the rows of offset zero."""
    for arrangement, overlap, kappa in (("running_bond", None, 0.5), ("columnar", 0.25, 0.25),
                                        ("stepped", 0.2, 0.2)):  # fmt: skip
        regular = _sve(arrangement, 0.0, overlap=overlap)
        assert np.allclose(regular.overlap_ratios(), kappa, atol=1e-12)
        nodes = regular.nodes[0]  # Eq. 21 as printed, on the row of offset zero
        printed = (nodes[2] - regular.nodes[1][1]) / (nodes[2] - nodes[0])
        if arrangement != "stepped":
            assert printed == pytest.approx(kappa / 2)
        for disorder in (0.05, 0.125):
            micro = _sve(arrangement, disorder, overlap=overlap)
            stats = micro.statistics()
            assert stats["mean_aspect_ratio"] == pytest.approx(10.0, abs=1e-9)
            assert stats["std_aspect_ratio"] / 10.0 == pytest.approx(disorder, rel=0.03)
            assert stats["mean_overlap"] == pytest.approx(kappa, abs=0.03 * disorder / 0.05 * 0.2)
            first_order = math.sqrt(2) * disorder * math.sqrt(1 - kappa * (1 - kappa) / 2)
            assert stats["std_overlap"] == pytest.approx(first_order, rel=0.05)
            assert micro.metadata["redrawn"] == 0  # no truncation at these disorders
    # the sheet: overlap ratios uniform over [0, 1/2]
    sheet = _sve("sheet", 0.0).overlap_ratios()
    assert sheet.mean() == pytest.approx(0.25, abs=0.03)
    assert sheet.std() == pytest.approx(0.5 / math.sqrt(12), rel=0.1)


def test_truncation():
    """The nodes that bound a tablet no longer than its end gaps are drawn again: no tablet is
    shorter than its gaps, the mean aspect ratio stays exact, and the spread falls below the
    one asked once the truncation bites (gaps of 0.2 L: -2 % at 0.3, -8 % at 0.4, -17 % at
    0.5; gaps of 0.3 L at 0.5: -23 %). Abid et al. crop the normal law at rho > 0 and keep
    below 0.125, where it makes no difference."""
    expected = {(0.125, 1.0): 0.0, (0.3, 2.0): 0.02, (0.4, 2.0): 0.085, (0.5, 2.0): 0.17,
                (0.5, 3.0): 0.23}  # fmt: skip
    for (disorder, gap), loss in expected.items():
        micro = _sve("running_bond", disorder, gap=gap)
        lengths = micro.tablet_lengths()
        assert lengths.min() > gap
        stats = micro.statistics()
        assert stats["mean_aspect_ratio"] == pytest.approx(10.0, abs=1e-9)
        assert 1 - stats["std_aspect_ratio"] / (10 * disorder) == pytest.approx(loss, abs=0.02)
        assert (micro.metadata["redrawn"] > 0) == (loss > 0)
    with pytest.raises(ValueError, match="disorder"):
        StaggeredComposite(disorder=0.6)


# -- 3. the shear-lag network ----------------------------------------------------------------------


def test_network_closed_forms():
    """The network of rigid tablets on regular arrangements gives the closed forms to
    round-off: Eq. 8 of Abid et al., ``[phi^2 / (1 - phi)] kappa (1 - kappa) rho^2 G`` and
    ``E / E0 = 4 kappa (1 - kappa)`` (0.75 for the columnar nacre of kappa = 1/4); with end
    gaps the two overlaps ``kappa P - g`` and ``(1 - kappa) P - g`` in series; the steps,
    whose rows cannot slide on each other in a periodic staircase (stiffer than the overlaps
    in series once there are gaps); in 3D the side faces sheared too."""
    t, ti, rho, g_m = 1.0, 0.1, 10.0, 2.5
    phi = t / (t + ti)
    for arrangement, overlap in (("running_bond", None), ("columnar", 0.25), ("columnar", 0.4),
                                 ("stepped", 0.2), ("stepped", 0.25)):  # fmt: skip
        for gap in (0.0, 1.0):
            model = StaggeredComposite(tablet_length=rho * t - gap, tablet_thickness=t,
                                       interface_thickness=ti, end_gap=gap,
                                       arrangement=arrangement, overlap=overlap)  # fmt: skip
            kappa = model.kappa
            domain = mg.Domain(size=(6 * model.pitch, 20 * model.row_period, 1.0))
            sol = model.generate(domain, seed=2).shear_lag(g_m)
            theory = model.theory(domain)
            assert sol.modulus == pytest.approx(g_m * theory["shear_lag_modulus"], rel=1e-10)
            if gap == 0.0:
                eq8 = phi**2 / (1 - phi) * kappa * (1 - kappa) * rho**2 * g_m
                assert sol.modulus == pytest.approx(eq8, rel=1e-10)
                assert sol.ratio == pytest.approx(4 * kappa * (1 - kappa), rel=1e-10)
            elif arrangement == "stepped":
                series = shear_lag_modulus(model.pitch, t, ti, gap=gap, kappa=kappa,
                                           arrangement="columnar", shear_modulus=g_m)  # fmt: skip
                assert sol.modulus > series
    assert strength_ratio(0.25) == 0.5 and strength_ratio(0.5, 10.0, 1.0) == 1.0
    # 3D: the faces t high and w wide both sheared
    model = StaggeredComposite(tablet_length=1.0, tablet_thickness=0.1, interface_thickness=0.02,
                               end_gap=0.0, dimension=3, tablet_width=0.3)  # fmt: skip
    domain = mg.Domain(size=(3.0, 4 * 0.12, 4 * 0.32))
    sol = model.generate(domain, seed=1).shear_lag()
    two_d = 0.25 * 1.0**2 / (0.02 * 0.12)
    assert sol.modulus == pytest.approx(two_d * (0.3 + 0.1) / (0.3 + 0.02), rel=1e-10)


def test_sheet_network():
    """Sheet nacre without disorder: the rows are straight and each pair of rows of relative
    offset delta P is sheared on its own; without gaps the network gives the mean of ``4
    delta' (1 - delta')`` over the pairs of rows exactly (delta' the short overlap ratio),
    whose mean over uniform offsets is 2/3 (Abid et al., Fig. 13a: about 0.67 to 0.68 at all
    disorders, read from the figure)."""
    values = []
    for seed in range(10):
        micro = _sve("sheet", 0.0, seed=seed)
        delta = np.mod(np.diff(np.append(micro.nominal, micro.nominal[0])) / micro.pitch, 1.0)
        pairs = 4 * delta * (1 - delta)
        sol = micro.shear_lag()
        assert sol.ratio == pytest.approx(pairs.mean(), rel=1e-10)
        values.append(sol.ratio)
    values = np.array(values)
    assert values.mean() == pytest.approx(2 / 3, abs=3 * 0.30 / math.sqrt(600))
    assert values.std() == pytest.approx(0.298 / math.sqrt(60), rel=0.4)  # (0.039)
    assert StaggeredComposite(arrangement="sheet").theory()["modulus_ratio"] == pytest.approx(
        2 / 3 * (1 - 2 * 0.02 / 1.02)
    )


def test_network_against_abid_figures():
    """Statistical volume elements of 60 x 60 tablets (10 realizations each; G = 1, rigid
    tablets, E / E0 with E0 the regular running bond). Abid et al., Fig. 13a (read from the
    figure): the running bond keeps 1.0 up to Delta rho / rho_bar = 0.025, 0.99 at 0.05 and
    0.88 at 0.125; the columnar nacre (kappa = 1/4) 0.75 down to 0.74 at 0.05 and 0.68 at
    0.125; the sheet 0.67 throughout. The network: 1.000, 0.999, 0.996, 0.983 and 0.887
    (spread 0.0007 at 0.05); 0.750, 0.748, 0.744, 0.725 and 0.664; the sheet 0.676 +- 0.039.
    Fig. 8 (Delta rho / rho_bar = 0.05) gives 0.88 at 60 x 60 (read from the figure; "0.9" in
    the text), decreasing from 0.93 at 5 x 5: not reproduced, the network gives 0.98 at every
    size (0.981 +- 0.005 at 5 x 5, 0.983 +- 0.0007 at 60 x 60, 20 realizations), and 0.88 at
    0.125, the value of Fig. 13a there."""
    read = {"running_bond": {0.0: 1.0, 0.025: 1.0, 0.05: 0.987, 0.125: 0.88},
            "columnar": {0.0: 0.75, 0.025: 0.741, 0.05: 0.741, 0.125: 0.68},
            "sheet": {0.0: 0.674, 0.025: 0.672, 0.05: 0.672, 0.125: 0.662}}  # fmt: skip
    for arrangement, curve in read.items():
        overlap = 0.25 if arrangement == "columnar" else None
        for disorder, value in curve.items():
            ratios = np.array([_sve(arrangement, disorder, overlap=overlap, seed=s)
                               .shear_lag().ratio for s in range(10)])  # fmt: skip
            spread = ratios.std()
            tolerance = 0.03 if arrangement != "sheet" else 0.03 + 3 * spread / math.sqrt(10)
            assert ratios.mean() == pytest.approx(value, abs=tolerance), (arrangement, disorder)
            if arrangement == "running_bond" and disorder == 0.05:
                assert ratios.mean() == pytest.approx(0.983, abs=0.002) and spread < 0.002
                assert ratios.mean() - 0.88 > 0.09  # Fig. 8: not reproduced
            if arrangement == "running_bond" and disorder == 0.125:
                assert ratios.mean() == pytest.approx(0.887, abs=0.005)
    small = np.array([_sve("running_bond", 0.05, n=5, seed=s).shear_lag().ratio
                      for s in range(20)])  # fmt: skip
    assert small.mean() == pytest.approx(0.98, abs=0.005) and small.std() < 0.01


# -- 4. the FFT solver against the closed forms -------------------------------------------------


def _fft_cell(length, thickness, interface, gap, ratio, *, gaps="void", arrangement="running_bond",
              overlap=None, poisson=0.0):  # fmt: skip
    """The modulus E1 of a regular cell in whole voxels by FFT (G_M = 1, E_P = ratio G_M, the
    end gaps void or of matrix), and its model."""
    model = StaggeredComposite(tablet_length=length, tablet_thickness=thickness,
                               interface_thickness=interface, end_gap=gap,
                               arrangement=arrangement, overlap=overlap,
                               fill_gaps=True)  # fmt: skip
    cell = model.regular_cell()
    lx, ly = (round(v) for v in cell.domain.lengths[:2])
    img = cell.voxelize(shape=(lx, ly, 1))
    matrix = Material(young=2.0 * (1 + poisson), poisson=poisson)
    materials = {MATRIX: matrix, TABLETS: Material(young=ratio, poisson=poisson),
                 FILLER: VOID if gaps == "void" else matrix}  # fmt: skip
    res = homogenize(img, materials, properties=["stiffness"], tol=1e-8)
    return res["stiffness.periodic"]["E1"], model, cell


def test_fft_rigid_tablets():
    """Rigid tablets (E_P / G_M = 1e5), void end gaps, running bond (t = 12, t_i = 2, g = 2
    voxels): the FFT exceeds the closed form (Eq. 8 with gaps) by about ``2 t_i / l`` (``l`` the
    overlap): 1.148, 1.071 and 1.028 for t_i / l = 0.069, 0.034 and 0.017, the matrix sheared
    beyond each end of an overlap over about an interface thickness; at L = 480 the tablets
    are no longer rigid (k = 43) and the tension-shear form takes over (1.010). With the gaps
    of matrix, their tension adds about ``phi E_M P / g`` in parallel: 1.88, 1.47, 1.27 and
    1.19 times the closed form for g = 2, 4, 8 and 16 (L = 120). The columnar cell (kappa =
    1/4) keeps 0.756 of the running bond by FFT (0.742 closed form, gaps included)."""
    for length, fringe in ((60, 1.148), (120, 1.071), (240, 1.028)):
        e, model, cell = _fft_cell(length, 12, 2, 2, 1e5)
        theory = model.theory(cell.domain)
        overlap = 0.5 * model.pitch - 2.0
        assert e / theory["shear_lag_modulus"] == pytest.approx(fringe, abs=0.005)
        assert e / theory["shear_lag_modulus"] - 1 == pytest.approx(2 * 2 / overlap, rel=0.25)
    for gap, excess in ((2, 1.885), (8, 1.269)):
        e, model, cell = _fft_cell(120, 12, 2, gap, 1e5, gaps="matrix")
        theory = model.theory(cell.domain)
        assert e / theory["shear_lag_modulus"] == pytest.approx(excess, abs=0.01)
        parallel = (theory["shear_lag_modulus"] * (1 + 4.0 / (0.5 * model.pitch - gap))
                    + theory["layer_fraction"] * 2.0 * model.pitch / gap)  # fmt: skip
        assert e == pytest.approx(parallel, rel=0.03)
    e_col, model, cell = _fft_cell(238, 12, 2, 2, 1e5, arrangement="columnar", overlap=0.25)
    e_run, _, _ = _fft_cell(238, 12, 2, 2, 1e5)
    assert e_col / e_run == pytest.approx(0.756, abs=0.003)
    assert model.theory(cell.domain)["modulus_ratio"] == pytest.approx(0.7415, abs=1e-4)


def test_fft_tension_shear():
    """Platelets of finite stiffness: the FFT (void gaps, t = 12, t_i = 2, g = 2 voxels, nu = 0)
    against Eq. 5 of Fratzl and Weinkamer (2007) with the end gaps. ``k - 1 = 2 (2 lambda /
    L)^2``, ``lambda = (E_P t t_i / 2 G_M)^(1/2)`` the shear-lag length: Eq. 5 assumes the shear
    uniform along the overlaps, true for k >> 1; for long platelets (k near 1) the shear
    gathers within lambda of their ends and Eq. 5 overestimates the modulus (FFT / Eq. 5 =
    0.84 to 0.88 for k = 1.1 to 1.8); for k >> 1 the fringes of the rigid limit take over
    (1.07 to 1.12 for k = 9 to 28 at rho = 5). Within about 5 % from k = 3 to 8, where the two
    errors offset each other (rho = 10, E_P / G_M = 300 and 1000: 0.947 and 1.018). The gap
    term ``2 g / P`` of k counts: at g = 16, 0.954 with it and 0.886 without."""
    cases = {(10, 100): 0.876, (10, 300): 0.947, (10, 1000): 1.018, (20, 1000): 0.917,
             (30, 100): 0.856, (5, 1000): 1.115}  # fmt: skip
    for (rho, ratio), expected in cases.items():
        e, model, cell = _fft_cell(12 * rho, 12, 2, 2, ratio)
        form = model.tension_shear(ratio, 2.0, 1.0, cell.domain)
        assert e / form["modulus"] == pytest.approx(expected, abs=0.005), (rho, ratio)
        if (rho, ratio) in ((10, 300), (10, 1000)):
            assert abs(e / form["modulus"] - 1) < 0.06 and 3 < form["k"] < 8
    e, model, cell = _fft_cell(120, 12, 2, 16, 300)
    with_gap = model.tension_shear(300, 2.0, 1.0, cell.domain)
    without = (1 - 12 / 14) * 2.0 + 12 / 14 * 300 / (with_gap["k"] - 32 / 136)
    assert e / with_gap["modulus"] == pytest.approx(0.954, abs=0.005)
    assert e / without == pytest.approx(0.886, abs=0.005)


def test_jager_fratzl_worked_example():
    """Eq. 5 of Fratzl and Weinkamer (2007), ``k = 1 + (4 / rho^2)((1 - phi) / phi)(E_P /
    G_M)``, ``E_C = (1 - phi) E_M + phi E_P / k``: their worked example (E_P = 100 GPa, E_M =
    G_M = 1 GPa, rho = 30, phi = 0.5) prints k = 5.4 and E_C = 10 GPa, but these inputs give
    k = 1.44 and E_C = 35.1 GPa; k = 5.4 needs E_P / G_M of about 1000 (G_M = 0.1 GPa: k =
    5.44, E_C = 9.7 GPa). The text's own remark is consistent with Eq. 5: rho = 30 makes up for
    a ratio of 900 (k = 5). The generalization to kappa tends to Eq. 8 for rigid platelets."""
    printed = tension_shear_modulus(100.0, 1.0, 1.0, pitch=30.0, thickness=1.0, interface=1.0)
    assert printed["k"] == pytest.approx(1 + 4 / 9) and printed["phi"] == 0.5
    assert printed["modulus"] == pytest.approx(35.115, abs=1e-3)
    fixed = tension_shear_modulus(100.0, 1.0, 0.1, pitch=30.0, thickness=1.0, interface=1.0)
    assert fixed["k"] == pytest.approx(5.444, abs=1e-3)
    assert fixed["modulus"] == pytest.approx(9.68, abs=0.01)
    assert tension_shear_modulus(900.0, 1.0, 1.0, pitch=30.0, thickness=1.0,
                                 interface=1.0)["k"] == pytest.approx(5.0)  # fmt: skip
    for kappa in (0.1, 0.25, 0.5):
        rigid = tension_shear_modulus(1e12, 0.0, 1.0, pitch=10.0, thickness=1.0, interface=0.1,
                                      kappa=kappa)["modulus"]  # fmt: skip
        phi = 1 / 1.1
        eq8 = phi**2 / (1 - phi) * kappa * (1 - kappa) * 100
        assert rigid == pytest.approx(eq8, rel=1e-9)


# -- 5. beyond the elastic limit of the interfaces -------------------------------------------

#: The law of Abid et al. (2018), Fig. 5c: G = 100 MPa, tau_y = 3.5 MPa, H = 6 MPa,
#: gamma_s = 1.5, gamma_u = 2 (H gamma_s / tau_y = 2.57)
FIG5C = InterfaceLaw(shear_modulus=100.0, yield_stress=3.5, hardening=6.0,
                     softening_strain=1.5, ultimate_strain=2.0)  # fmt: skip
#: H gamma_s / tau_y = 0.1, as in Fig. 9 (G, tau_y, gamma_s and gamma_u those of Fig. 8)
FIG9 = InterfaceLaw(shear_modulus=100.0, yield_stress=1.3, hardening=0.065,
                    softening_strain=2.0, ultimate_strain=3.0)  # fmt: skip


def test_two_row_cell_beyond_yield():
    """The two-row cell of Abid et al. (2018, Fig. 5c: rho = 4; phi = 0.9, which the yields of
    the figure imply through Eq. 1) with the law of Fig. 2b: the first yield at ``2 kappa
    sigma_0`` (Eq. 9); the peak where the short overlap starts to soften, ``phi kappa rho (tau_y
    + H gamma_s)``: 4.50, 11.25 and 18.00 MPa for kappa = 0.1, 0.25 and 0.4 (about 4.5 and 18
    MPa on Fig. 5c, read from the figure); mode 1 at kappa = 0.1 (Eq. 10: 2.57 < 8), mode 2
    beyond; the ductility ratio of the network, the mean plastic strain at the peak over
    gamma_s (Eq. 26), that of Eq. 17: 0.499, 0.537, 0.769 and 0.998 for 1/2, 0.537, 0.769 and
    1."""
    sigma0 = 0.9 * 0.5 * 4.0 * FIG5C.yield_stress
    assert FIG5C.hardening_ratio == pytest.approx(9.0 / 3.5)
    for kappa, mode2, ratio in ((0.1, False, 0.5), (0.25, True, 0.537), (0.4, True, 0.7685),
                                (0.5, True, 1.0)):  # fmt: skip
        model = StaggeredComposite(
            arrangement="columnar" if kappa < 0.5 else "running_bond",
            overlap=kappa if kappa < 0.5 else None, tablet_length=4.0, tablet_thickness=1.0,
            interface_thickness=1 / 9, end_gap=0.0,
        )  # fmt: skip
        curve = model.regular_cell().tension(FIG5C)
        assert curve.first_yield == pytest.approx(2 * kappa * sigma0, rel=1e-9)
        assert curve.peak_stress == pytest.approx(0.9 * kappa * 4 * FIG5C.peak_stress, rel=0.003)
        assert spreads(kappa, FIG5C.hardening_ratio) == mode2
        assert ductility_ratio(kappa, FIG5C.hardening_ratio) == pytest.approx(ratio, abs=5e-4)
        assert curve.ductility == pytest.approx(ratio, abs=0.005)
    # Eq. 10 at its bound; the law
    assert spreads(0.25, 2.01) and not spreads(0.25, 1.99)
    tau, slope = FIG5C.envelope(np.array([0.01, -0.5, 1.6, 1.9, 2.5]))
    assert tau[0] == pytest.approx(1.0) and tau[1] == pytest.approx(-(3.5 + 6 * 0.5) / 1.06)
    assert slope[2] == pytest.approx(6 / 1.06) and slope[3] < 0 and tau[4] == 0.0
    assert FIG5C.plastic_strain(FIG5C.softening_onset) == pytest.approx(1.5)
    with pytest.raises(ValueError, match="ultimate_strain"):
        InterfaceLaw(100.0, 3.5, 6.0, 1.5, 1.6)


def _fig9(disorder: float, seed: int = 0):
    model = StaggeredComposite(tablet_length=10.0, tablet_thickness=1.0, interface_thickness=0.1,
                               end_gap=0.0, disorder=disorder)  # fmt: skip
    domain = mg.Domain(size=(30 * model.pitch, 16 * model.row_period, 1.0))
    return model.generate(domain, seed=seed).tension(FIG9)


def test_disorder_precipitates_localization():
    """Running bonds of 30 x 16 tablets, H gamma_s / tau_y = 0.1 (Abid et al., Fig. 9, 30 x 15
    tablets): without disorder every interface yields and softens together, r = 0.994 (1 on
    Fig. 9a); at Delta rho / rho_bar = 0.125 the iterations fail at a peak of 0.67 sigma_0, the
    onset of the localization, with r = 0.047 (0.04 on Fig. 9c; 0.043 for another
    realization)."""
    regular = _fig9(0.0)
    assert regular.ductility == pytest.approx(1.0, abs=0.01) and regular.completed
    sigma0 = (1 / 1.1) * 0.5 * 10.0 * FIG9.yield_stress
    assert regular.peak_stress == pytest.approx(sigma0 * FIG9.peak_stress / 1.3, rel=0.003)
    disordered = _fig9(0.125)
    assert not disordered.completed
    assert disordered.peak_stress / sigma0 == pytest.approx(0.67, abs=0.02)
    assert disordered.ductility == pytest.approx(0.04, abs=0.015)


@pytest.mark.slow
def test_small_disorder_and_localization():
    """At Delta rho / rho_bar = 0.025 (30 x 16 tablets, H gamma_s / tau_y = 0.1) the plastic
    strains spread before the localization: r = 0.21 (0.23 for another realization; 0.26 on
    Abid et al., Fig. 9b), the peak at 0.985 sigma_0; about two minutes, the soft hardening
    asking for small steps."""
    curve = _fig9(0.025)
    sigma0 = (1 / 1.1) * 0.5 * 10.0 * FIG9.yield_stress
    assert curve.ductility == pytest.approx(0.21, abs=0.03)
    assert curve.peak_stress / sigma0 == pytest.approx(0.985, abs=0.02)
    assert 0.047 < curve.ductility < 0.994  # between the regular and the disordered bonds


# -- the configuration -----------------------------------------------------------------------


def test_configuration_errors():
    for bad, match in (
        ({"arrangement": "herringbone"}, "arrangement"),
        ({"arrangement": "sheet", "overlap": 0.3}, "uniform"),
        ({"overlap": 0.3}, "running bond"),
        ({"arrangement": "columnar", "overlap": 0.7}, "1/2"),
        ({"arrangement": "columnar", "overlap": 0.01}, "end_gap"),
        ({"end_gap": 2.0}, "shorter"),
        ({"interface_thickness": 0.0}, "interface_thickness"),
        ({"dimension": 4}, "dimension"),
        ({"tablet_width": -1.0}, "tablet_width"),
    ):
        with pytest.raises(ValueError, match=match):
            model_from_config({"type": "staggered_composite", **bad})
    with pytest.raises(ValueError, match="periodic"):
        StaggeredComposite().generate(mg.Domain.cube(2.0, periodic=False), seed=1).springs()
    with pytest.raises(ValueError, match="stepped"):
        StaggeredComposite(arrangement="stepped", overlap=1 / math.pi).generate(
            mg.Domain.cube(2.0), seed=1
        )
    with pytest.raises(ValueError, match="tension_shear"):
        StaggeredComposite(arrangement="sheet").tension_shear(100.0, 1.0, 1.0)
