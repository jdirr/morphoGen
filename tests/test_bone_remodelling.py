"""The model ``bone_remodelling``: trabecular bone shaped by stochastic, mechanically regulated
remodelling at its surface (Weinkamer et al. 2004; Dunlop et al. 2009; Hartmann et al. 2011),
against the closed forms and the simulations of the articles."""

import json
import math

import numpy as np
import pytest

import morphogen as mg
import morphogen.models.remodelling  # (registers the model)
from morphogen.analysis.anisotropy import fabric_tensor
from morphogen.models import Microstructure, model_from_config
from morphogen.models.lattice_field import lattice_shape
from morphogen.models.remodelling import (
    BONE,
    MARROW,
    BoneRemodelling,
    RemodelledBone,
    deposition_probability,
    mineral_content,
    random_bmdd,
    resorption_probability,
)

TURNOVER = 4.0  # years (Hartmann et al. 2011; Dunlop et al. 2009)
#: The probabilities of Dunlop et al. (2009, Table 1) ten times larger: the same balance
#: p_res / beta = 1000 microstrain, reached in ten times fewer steps
FAST = {"resorption": 0.1, "slope": 1e-4}
SIGMA = -3.0  # MPa: prisms of about 40 % of the volume with the sum stimulus


def steady(micro, start: int | None = None) -> float:
    """The volume fraction of the bone averaged over the second half of the run."""
    phi = micro.attributes["history"]["bone_fraction"]
    return float(np.mean(phi[len(phi) // 2 if start is None else start :]))


# -- the generic checks of the models (tests/test_models_base.py) -----------------------------

CONFIGS = {
    "dense": {"cell_size": 1.0, "steps": 6, **FAST},
    "prisms": {"dimension": 2, "cell_size": 0.5, "initial": "column", "column_diameter": 3.0,
               "rule": "step", "stress": -3.0, "steps": 8, "resorption": 0.1},
    "random": {"rule": "random", "cell_size": 0.5, "steps": 20, "resorption": 0.05,
               "initial_structure": {"type": "tpms", "surface": "gyroid", "cell_size": 4.0,
                                     "volume_fraction": 0.3}},
}  # fmt: skip


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_config_and_json_round_trips(name, periodic):
    model = model_from_config({"type": "bone_remodelling", **CONFIGS[name]})
    assert model_from_config(model.to_config()) == model
    assert json.loads(json.dumps(model.to_config())) == model.to_config()
    for p in type(model).parameters():
        assert {"name", "kind", "default", "required", "unit", "doc"} <= set(p) and p["doc"]
    micro = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3)
    data = json.loads(json.dumps(micro.to_dict()))
    back = Microstructure.from_dict(data)
    assert isinstance(back, RemodelledBone)
    assert back.model == model and back.seed == micro.seed
    a, b = micro.voxelize(shape=24), back.voxelize(shape=24)
    assert np.array_equal(a.data, b.data)
    assert a.metadata["model"]["type"] == "bone_remodelling" and a.metadata["phases"]
    assert np.array_equal(back.age, micro.age, equal_nan=True)
    assert np.array_equal(back.mineral, micro.mineral, equal_nan=True)
    assert back.attributes == micro.attributes
    # same seed, same realization
    again = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3).voxelize(shape=24)
    assert np.array_equal(again.data, a.data)
    # bone and marrow, the age and the mineral in the bone only
    assert set(np.unique(micro.phases)) == {MARROW, BONE}
    bone = micro.phases == BONE
    assert not np.isnan(micro.age[bone]).any() and np.isnan(micro.age[~bone]).all()
    assert np.all(micro.mineral[bone] >= 0) and np.isnan(micro.mineral[~bone]).all()
    assert micro.shape == lattice_shape(micro.domain, model.cell_size, model.dimension)


# -- the rules and the mineralization ---------------------------------------------------------


def test_rules_of_dunlop():
    """The remodelling rules of Dunlop et al. (2009, Table 1), the stimulus in microstrain."""
    s = np.array([0.0, 500.0, 869.0, 1000.0, 1369.0, 1999.0, 2000.0, 3000.0])
    step = BoneRemodelling(rule="step").constants()
    assert step == {"resorption": 0.01, "deposition": 0.1, "threshold": 2000.0}
    assert np.array_equal(deposition_probability("step", s, step), np.where(s >= 2000, 0.1, 0))
    frost = BoneRemodelling(rule="frost").constants()
    p = deposition_probability("frost", s, frost)
    assert np.allclose(p[:3], 1e-5 * s[:3]) and np.allclose(p[3:5], 1e-5 * 870)  # lazy zone
    assert np.allclose(p[5:], 1e-5 * (s[5:] - 500))
    linear2 = BoneRemodelling(rule="linear2").constants()
    assert np.allclose(resorption_probability("linear2", s, linear2), 0.015 - 5e-6 * s)
    assert np.allclose(deposition_probability("linear2", s, linear2), 0.005 + 5e-6 * s)
    assert np.allclose(resorption_probability("linear", s, {"resorption": 0.01}), 0.01)
    # the stimulus of the balance: p_res / beta; beyond the lazy zone of frost (p_res = 0.01
    # above beta eps_c = 0.0087); the threshold; the crossing of the two lines of linear2
    for rule, balance in (("linear", 1000), ("frost", 1500), ("step", 2000), ("linear2", 1000)):
        assert BoneRemodelling(rule=rule).equilibrium_stimulus() == pytest.approx(balance)
    assert BoneRemodelling(rule="random").equilibrium_stimulus() is None
    assert BoneRemodelling(rule="frost", resorption=0.005).equilibrium_stimulus() == pytest.approx(
        500
    )


def test_mineralization_law():
    """New bone reaches more than half of its final mineral content in about 10 days, then
    mineralizes slowly over years (Fratzl and Weinkamer 2007, section 6.2). The constants make
    the BMDD of bone renewed at random over the turnover the reference BMDD of healthy adults:
    a peak at 23.0 wt% Ca, 3.0 wt% Ca wide at half maximum (Hartmann et al. 2011, Fig. 8b, read
    from the figure); its tail is longer on the side of young bone, its mean below the peak."""
    years = np.array([0.0, 1.0, 10.0, 100.0, 365.25, 4 * 365.25, 40 * 365.25]) / 365.25
    c = mineral_content(years)
    assert c[0] == 0.0 and np.all(np.diff(c) > 0)
    assert c[2] > 0.5 * c[-1]  # after 10 days, more than half of the content at 40 years
    assert 25.0 < c[-1] < 27.0  # the upper end of the BMDD (Hartmann et al. 2011, Fig. 8b)
    theory = BoneRemodelling().theory()
    assert theory["bmdd_peak"] == pytest.approx(23.0, abs=0.05)
    assert theory["bmdd_width"] == pytest.approx(3.0, abs=0.05)
    calcium = np.linspace(10.0, 32.0, 22001)
    density = random_bmdd(calcium)
    assert np.trapezoid(density, calcium) == pytest.approx(1.0, abs=1e-4)
    assert calcium[np.argmax(density)] == pytest.approx(theory["bmdd_peak"], abs=0.002)
    half = calcium[density >= 0.5 * density.max()]
    assert half[-1] - half[0] == pytest.approx(theory["bmdd_width"], abs=0.002)
    mean = np.trapezoid(calcium * density, calcium)
    assert mean == pytest.approx(theory["bmdd_mean"], abs=0.002)
    peak = theory["bmdd_peak"]
    assert half[-1] - peak < peak - half[0] and mean < peak - 0.5  # skewed to young bone
    # a faster turnover, younger bone: the peak moves down by k ln 2 when it halves
    fast = BoneRemodelling(turnover=2.0).theory()["bmdd_peak"]
    assert peak - fast == pytest.approx(1.23 * math.log(2.0))


# -- 4. 5. the random control: exponential ages, the reference BMDD -----------------------------


def test_random_control_exponential_ages_and_bmdd():
    """Bone renewed at random (every cell with the same probability at each step, whatever its
    age: the control of Hartmann et al. 2011, Fig. 8a) has exponential ages of mean the
    turnover; with the law of mineralization its BMDD is the closed form (:func:`random_bmdd`),
    the reference BMDD of healthy adults (Hartmann et al. 2011, Fig. 8b)."""
    q = 0.02
    model = BoneRemodelling(rule="random", resorption=q, steps=800, dimension=2)
    micro = model.generate(mg.Domain(size=(128.0, 128.0, 1.0)), seed=5)
    # the structure is that of the start, the dense block of the same seed
    assert np.array_equal(model.evolution(micro.domain, seed=5, frames=1)[0], micro.phases)
    # a step lasts the turnover times the fraction renewed at a step
    assert micro.attributes["step_time"] == pytest.approx(q * TURNOVER, rel=0.01)
    bone = micro.phases == BONE
    age = micro.age[bone].astype(float)
    n = age.size  # (15,549 cells)
    assert age.mean() == pytest.approx(TURNOVER, rel=4 / math.sqrt(n))  # (0.994 T)
    assert age.std() == pytest.approx(TURNOVER, rel=0.05)  # (0.976 T)
    for k in (1, 2, 3):
        survival = math.exp(-k)
        assert abs(np.mean(age > k * TURNOVER) - survival) < 4 * math.sqrt(survival / n)
    # the BMDD: quantiles of the closed form, within 0.1 wt% Ca
    c = micro.mineral[bone].astype(float)
    ratio = model.secondary_time / (365.25 * TURNOVER)
    for quantile in (0.05, 0.25, 0.5, 0.75, 0.95):
        w = ratio - math.log(1.0 - quantile)  # F(c) = 1 - exp(ratio - w)
        expected = model.mineral_primary + model.mineral_rate * math.log(w / ratio)
        assert np.quantile(c, quantile) == pytest.approx(expected, abs=0.1)
    centres, density = micro.bmdd()
    assert np.sum(density) * 0.25 == pytest.approx(1.0)
    # the density about the peak, where the ages of the steps are closer than the bins
    near = (centres > 21.0) & (centres < 24.5)
    assert np.allclose(density[near], random_bmdd(centres[near]), rtol=0.15)
    assert micro.summary()["mean_age"] == pytest.approx(age.mean())


# -- 1. the steady state: prisms along the load ---------------------------------------------------


@pytest.fixture(scope="module")
def prisms():
    """Prisms along the load: a plane lattice of 48 x 48 cells loaded along its extrusion,
    in which every cell of bone is a prism that carries the load (its stimulus exactly K / A,
    the column of Hartmann et al. 2011, Eq. 1). From three starts, a thin column (12 cells
    across, 5 % of the volume), a thick one (40 cells, 55 %) and a dense block (95 %), and from
    the dense block under 0.8 and 1.2 times the load; 400 steps, the steady state from the
    200th."""
    domain = mg.Domain(size=(48.0, 48.0, 1.0))
    starts = {
        "thin": {"initial": "column", "column_diameter": 12.0},
        "thick": {"initial": "column", "column_diameter": 40.0},
        "dense": {},
        "low": {"stress": 0.8 * SIGMA},
        "high": {"stress": 1.2 * SIGMA},
    }
    runs = {}
    for name, options in starts.items():
        model = BoneRemodelling(dimension=2, axis=2, steps=400, mineralization=False,
                                **FAST, **({"stress": SIGMA} | options))  # fmt: skip
        runs[name] = model.generate(domain, seed=2)
    return runs


def closed_form(micro, start: int = 200) -> float:
    """A_ss = (beta / p_res) (S_dep / S_res) K (Hartmann et al. 2011, Eq. 3), the surfaces of
    the sum stimulus measured over the steady state: S_dep the faces between bone and marrow
    (a site of n bone neighbours receives n times the local stimulus), S_res the bone cells of
    the surface; the marrow, r times as stiff as the bone, carries its share."""
    h = micro.attributes["history"]
    model = micro.model
    ratio = np.mean(h["interfaces"][start:]) / np.mean(h["resorption_sites"][start:])
    c = model.constants()
    k = abs(model.stress) / model.young  # (strain)
    x = c["slope"] / c["resorption"] * 1e6 * k * ratio
    return (x - model.marrow) / (1.0 - model.marrow)


def test_steady_state_whatever_the_start(prisms):
    """Whatever the start, a thin or a thick column or a dense block, the volume fraction of the
    bone reaches the same steady value (Hartmann et al. 2011, Fig. 3: about 12 % for their
    columns; Dunlop et al. 2009, Fig. 3a: about 15 % from 95 %), that of the closed form
    A_ss = (beta / p_res) (S_dep / S_res) K (Hartmann et al. 2011, Eq. 3) with the surfaces
    measured: within 4 % of each other (0.408, 0.412, 0.407; 0.3 to 1.9 % over four seeds),
    each within 3 % of its closed form (1.0, 2.2, 0.7 %; at most 2.2 % over four seeds): the
    steady states of the steps fluctuate by 2 to 3 %, their means over 200 steps by about
    1 %. The stimulus of the bone along the runs is K / (phi + r (1 - phi)) (Eq. 1), the
    fields of prisms along the load uniform (within 8e-5)."""
    values = [steady(prisms[name]) for name in ("thin", "thick", "dense")]
    assert max(values) / min(values) - 1 < 0.04
    for name in ("thin", "thick", "dense"):
        micro = prisms[name]
        assert steady(micro) == pytest.approx(closed_form(micro), rel=0.03), name
        h = micro.attributes["history"]
        phi, stimulus = np.array(h["bone_fraction"]), np.array(h["stimulus"])
        model = micro.model
        exact = 1e6 * abs(model.stress) / model.young / (phi + model.marrow * (1 - phi))
        assert np.allclose(stimulus, exact, rtol=1e-3), name  # (8e-5)
        # the surface is rough: about two faces with the marrow per bone cell of the surface,
        # so that the volume fraction is twice that of flat surfaces
        ratio = np.mean(h["interfaces"][200:]) / np.mean(h["resorption_sites"][200:])
        assert 1.8 < ratio < 2.2  # (2.02)
        assert steady(micro) / model.theory()["steady_fraction"] == pytest.approx(ratio, rel=0.03)
    # the thin column grows, the thick one shrinks, the dense block loses most of its bone
    starts = [prisms[name].attributes["history"]["bone_fraction"][0] for name in prisms]
    assert starts[0] < 0.06 < 0.5 < starts[1] < 0.6 < 0.9 < starts[2]


def test_area_rate_linear_in_inverse_area(prisms):
    """dA/dt = beta (K / A) S_dep - p_res S_res (Hartmann et al. 2011, Eq. 2): the change of the
    bone area per bone cell of the surface at a step is linear in (S_dep / S_res) / A, of slope
    beta K N (N cells) and intercept -p_res, over the transients of the three starts (least
    squares weighted by the binomial noise of the steps, the steps whose probabilities would
    exceed one left out): within 10 % (0.02 % and 0.5 %; up to 8 % over four seeds, the few
    steps of the transients setting the slope). Its zero is the steady state, within 3 %
    (0.01 %; at most 2 % over four seeds)."""
    xs, ys, ws = [], [], []
    for name in ("thin", "thick", "dense"):
        micro = prisms[name]
        h = micro.attributes["history"]
        cells = np.prod(micro.shape)
        area = np.array(h["bone_fraction"]) * cells
        faces = np.array(h["interfaces"], dtype=float)
        sites = np.array(h["resorption_sites"], dtype=float)
        unclipped = FAST["slope"] * 4 * np.array(h["stimulus"][:-1]) <= 1.0
        xs.append((faces[:-1] / sites[:-1] / area[:-1])[unclipped])
        ys.append((np.diff(area) / sites[:-1])[unclipped])
        ws.append(np.sqrt(sites[:-1])[unclipped])
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    slope, intercept = np.polyfit(x, y, 1, w=w)
    model = prisms["dense"].model
    cells = np.prod(prisms["dense"].shape)
    k = 1e6 * abs(model.stress) / model.young
    assert slope == pytest.approx(FAST["slope"] * k * cells, rel=0.1)
    assert intercept == pytest.approx(-FAST["resorption"], rel=0.1)
    # the zero: A_ss = slope (S_dep / S_res) / p_res
    micro = prisms["dense"]
    h = micro.attributes["history"]
    ratio = np.mean(h["interfaces"][200:]) / np.mean(h["resorption_sites"][200:])
    assert slope * ratio / -intercept / cells == pytest.approx(steady(micro), rel=0.03)


# -- 2. the load -----------------------------------------------------------------------------------


def test_bone_fraction_linear_in_load(prisms):
    """The steady volume fraction grows linearly with the load: about 8 % more bone for 10 %
    more load in the simulations of Dunlop et al. (2009, Fig. 5a; 0.74 to 0.87 from 2000 to
    4000 N, read from the figure), 10 % by the closed form if the roughness S_dep / S_res did
    not change. Here 0.344, 0.407 and 0.464 under 0.8, 1 and 1.2 times the load: a straight line
    (its middle point within 0.7 %; 0.8 % at most over four seeds), 7.4 % for 10 % (7.2 to 7.6
    % over four seeds), the surface less rough under more load (S_dep / S_res 2.15, 2.02,
    1.93). Within 0.12 of 0.8: three standard errors of the elasticity (0.03) and the reading
    of the figure."""
    low, mid, high = (steady(prisms[name]) for name in ("low", "dense", "high"))
    assert low < mid < high
    assert abs(mid - 0.5 * (low + high)) < 0.02 * mid
    elasticity = (high - low) / (0.4 * mid)
    assert elasticity == pytest.approx(0.8, abs=0.12)
    for name in ("low", "high"):  # each at its closed form
        assert steady(prisms[name]) == pytest.approx(closed_form(prisms[name]), rel=0.03)


# -- 3. trabeculae along the load, old bone in their cores ---------------------------------------


@pytest.fixture(scope="module")
def plane_network():
    """A plane lattice of 40 x 40 cells loaded in its plane along y, from a dense block: the
    bone forms a band along the load (a plate through the thickness), remodelled at its
    surface only."""
    model = BoneRemodelling(dimension=2, axis=1, stress=SIGMA, steps=400, solve_every=2,
                            smoothing=1.0, **FAST)  # fmt: skip
    return model.generate(mg.Domain(size=(40.0, 40.0, 1.0)), seed=1)


def test_trabeculae_align_with_the_load(plane_network):
    """Under a uniaxial load the trabeculae align with it (Dunlop et al. 2009, Fig. 2; Hartmann
    et al. 2011, Fig. 7): in the plane, the main axis of the fabric tensor (the largest mean
    intercept length) of the structure smoothed over a cell is the direction of the load
    (|cos| 1.000; 0.998 at least over four seeds), its MIL 3.4 times the other (2.3 at least).
    The cells themselves are rough: their own fabric is weaker (MIL ratio 1.02 to 1.4)."""
    micro = plane_network
    fabric = fabric_tensor(micro.voxelize(shape=(80, 80, 1)))
    values, vectors = np.linalg.eigh(fabric.tensor[:2, :2])  # the plane (z: the extrusion)
    assert abs(vectors[1, 0]) > 0.95  # the smallest value, the largest MIL: along y
    assert math.sqrt(values[1] / values[0]) > 2.0
    assert 0.15 < steady(micro) < 0.3  # (0.22)


def test_old_bone_in_the_cores(plane_network):
    """Remodelled at its surface only, the bone is older than bone renewed at random: its ages
    lie above the exponential at old ages (Hartmann et al. 2011, Fig. 8a), here 3.9 times the
    exponential beyond three turnovers (3.9 to 6.7 over four seeds), and its BMDD has a longer
    tail of highly mineralized bone (Fig. 8b): 8 % of the bone above 25 wt% Ca (8 to 24 %), 0.5
    % for bone renewed at random. The youngest bone is at the surface (median age 1.5 years),
    the oldest in the core (6.3 years)."""
    micro = plane_network
    bone = micro.phases == BONE
    age = micro.age[bone].astype(float)
    assert np.mean(age > 3 * TURNOVER) > 2 * math.exp(-3)
    assert age.mean() > 1.5 * TURNOVER
    model = micro.model
    ratio = model.secondary_time / (365.25 * TURNOVER)
    w = ratio * math.exp((25.0 - model.mineral_primary) / model.mineral_rate)
    random = math.exp(ratio - w)  # the bone renewed at random above 25 wt% Ca (0.5 %)
    assert random < 0.01
    assert np.mean(micro.mineral[bone] > 25.0) > 4 * random
    # the oldest bone is in the core: the bone cells of the surface are the youngest
    count = sum(np.roll(bone, s, axis=a) for a in (0, 1) for s in (1, -1))
    surface = bone & (count < 4)
    assert np.median(micro.age[surface]) < np.median(micro.age[bone & ~surface])


# -- the history, the evolution, windows -----------------------------------------------------------


def test_history_and_evolution():
    """The history follows the remodelling step by step; the evolution gives its states, the
    realization last; a window of a larger periodic computation has the lattice of the
    domain."""
    model = BoneRemodelling(dimension=2, axis=1, stress=SIGMA, steps=30, **FAST)
    domain = mg.Domain(size=(24.0, 24.0, 1.0))
    micro = model.generate(domain, seed=4)
    h = micro.attributes["history"]
    assert all(len(v) == 31 for v in h.values())
    cells = 24 * 24
    area = np.array(h["bone_fraction"]) * cells
    assert np.allclose(np.diff(area), np.array(h["deposited"][1:]) - h["resorbed"][1:])
    dt = micro.attributes["step_time"]
    assert np.allclose(h["time"], dt * np.arange(31)) and micro.attributes["time"] == 30 * dt
    assert h["bone_fraction"][-1] == pytest.approx(micro.bone_fraction)
    assert np.allclose(h["bone_surface"], np.array(h["interfaces"]) / cells)  # (unit cells)
    assert micro.attributes["solves"] == 31 and len(micro.attributes["macroscopic_strain"]) == 6
    assert h["strain"][-1] < 0  # compressed along y
    frames = model.evolution(domain, seed=4, frames=5)
    assert len(frames) == 6 and np.array_equal(frames[-1], micro.phases)
    assert frames[0].mean() > 0.9  # the dense start
    # ages: the bone of the start as old as the run, the youngest deposited during the last
    # step (at a time uniform over it), the ages of each step spread over it
    bone = micro.phases == BONE
    age = micro.age[bone]
    assert age.max() == pytest.approx(micro.attributes["time"], rel=1e-6)
    assert 0 < age.min() < dt
    steps_old = age[age < 30 * dt * (1 - 1e-6)] / dt
    assert np.unique(np.floor(steps_old)).size < np.unique(steps_old).size / 2
    image = micro.age_image(shape=(48, 48, 1))
    assert np.isnan(image.data[::2, ::2][~bone]).all()
    assert np.array_equal(image.data[::2, ::2][bone], micro.age[bone])
    assert micro.mineral_image().data.shape == micro.shape
    centres, density = micro.age_distribution()
    assert np.sum(density) * (centres[1] - centres[0]) == pytest.approx(1.0)
    # a window: the lattice of the domain, cut from a larger periodic computation
    window = model.generate(mg.Domain(size=(24.0, 24.0, 1.0), periodic=False), seed=4)
    assert window.shape == (24, 24, 1)
    assert len(model.evolution(window.domain, seed=4, frames=3)[0]) == 24
    # a dense start without remodelling
    still = BoneRemodelling(steps=0).generate(mg.Domain.cube(6.0), seed=1)
    assert still.attributes["time"] == 0.0 and np.all(still.age[still.phases == BONE] == 0)


def test_structures_of_other_models_and_the_theory():
    """The bone of the start can be the phase 1 of any model; the closed forms of the model."""
    model = BoneRemodelling(
        initial_structure={"type": "strut_lattice", "cell": "bcc", "cell_size": 6.0,
                           "strut_radius": 1.0},
        rule="random", steps=5,
    )  # fmt: skip
    micro = model.generate(mg.Domain.cube(12.0), seed=2)
    lattice = mg.models.StrutLattice(cell="bcc", cell_size=6.0, strut_radius=1.0)
    voxels = lattice.generate(mg.Domain.cube(12.0), seed=0).voxelize(grid=micro.lattice)
    assert np.array_equal(micro.phases, voxels.data)  # renewed in place: unchanged
    k = 1.7 / 15000  # the strain of bone that carries 1.7 MPa alone (113 microstrain)
    theory = BoneRemodelling(stress=-1.7).theory()
    assert theory["strain_constant"] == pytest.approx(1e6 * k)
    assert theory["steady_fraction"] == pytest.approx((1e-5 / 0.01 * 1e6 * k - 1e-3) / 0.999)
    volumetric = BoneRemodelling(stimulus="volumetric", integration="total", dimension=2)
    theory = volumetric.theory()
    assert theory["strain_constant"] == pytest.approx(0.4 * 1e6 * k)  # (1 - 2 nu)
    assert theory["steady_fraction"] == pytest.approx((0.4 * 1e3 * k / 4 - 1e-3) / 0.999)
    assert "steady_fraction" not in BoneRemodelling(stress=[-1, -1.7, 0, 0, 0, 0]).theory()
    assert BoneRemodelling(rule="random").theory()["mean_age"] == TURNOVER


def test_configuration_errors():
    for bad, match in (
        ({"rule": "lazy"}, "rule"),
        ({"threshold": 100.0}, "threshold"),
        ({"rule": "step", "lazy_zone": 100.0}, "lazy_zone"),
        ({"deposition": 0.1}, "deposition"),
        ({"rule": "random", "slope": 1e-5}, "slope"),
        ({"resorption": 1.5}, "resorption"),
        ({"stimulus": "damage"}, "stimulus"),
        ({"integration": "median"}, "integration"),
        ({"axis": 3}, "axis"),
        ({"stress": [1.0, 2.0, 3.0]}, "stress"),
        ({"dimension": 2, "stress": [0, 0, -1, 1, 0, 0]}, "anti-plane"),
        ({"poisson": 0.5}, "poisson"),
        ({"marrow": 0.0}, "marrow"),
        ({"initial": "cube"}, "initial"),
        ({"column_diameter": 1.0}, "column_diameter"),
        ({"steps": -1}, "steps"),
        ({"turnover": 0.0}, "turnover"),
        ({"solve_every": 0}, "solve_every"),
        ({"dimension": 4}, "dimension"),
        ({"secondary_time": 0.0}, "secondary_time"),
    ):
        with pytest.raises(ValueError, match=match):
            model_from_config({"type": "bone_remodelling", **bad})


# -- in space (slow) -----------------------------------------------------------------------------


@pytest.mark.slow
def test_network_in_space():
    """In space, from a dense block of 20^3 cells under a uniaxial stress along z, the
    remodelling forms trabeculae along the load (Dunlop et al. 2009, Fig. 2; Hartmann et al.
    2011, Fig. 7): the fabric tensor of the structure smoothed over a cell has its main axis
    along z (|cos| 0.99 to 1), the mean intercept length three times as long along it (degree
    of anisotropy 0.67 to 0.71); the cells are rough, their own fabric weak. The volume
    fraction grows with the load (0.179, 0.207, 0.265 under 0.8, 1 and 1.2 times 1.2 MPa); the
    box holds a few trabeculae, whose number jumps from a load to another: the elasticity
    (1.04) within 0.4 of 1."""
    domain = mg.Domain.cube(20.0)
    fractions = []
    for factor in (0.8, 1.0, 1.2):
        model = BoneRemodelling(stress=-1.2 * factor, steps=400, solve_every=2, smoothing=1.0,
                                mineralization=False, **FAST)  # fmt: skip
        micro = model.generate(domain, seed=1)
        fabric = fabric_tensor(micro.voxelize(shape=40))
        assert abs(fabric.axes[2, 0]) > 0.95 and fabric.degree > 0.5, factor
        fractions.append(steady(micro))
    low, mid, high = fractions
    assert low < mid < high
    assert (high - low) / (0.4 * mid) == pytest.approx(1.0, abs=0.4)
