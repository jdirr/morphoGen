"""Sutures: interdigitated seams between bony plates (Krauss et al. 2009): exact distances
to the waveforms, the seam fraction from their arc lengths, the locking of the teeth, the
labels of the plates and of the fibres of the seam, and the compliance of thin seams
against the FFT solver."""

import json
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.spatial import cKDTree

import morphogen as mg
from morphogen.homogenization import Material, homogenize
from morphogen.homogenization.coupled import laminate
from morphogen.homogenization.materials import rotate_stiffness
from morphogen.models import Microstructure, model_from_config
from morphogen.models.sutures import (
    Profile,
    Suture,
    build_profile,
    krauss_locking,
    locking_deflection,
)
from morphogen.orientations import euler_to_matrix, matrix_to_euler

CONFIGS = {
    "triangle": {"wavelength": 1.0, "amplitude": 0.4, "seam_thickness": 0.1},
    "trapezoid": {"waveform": "trapezoid", "amplitude": 0.4, "plateau": 0.3, "spacing": 2.0},
    "sine": {"waveform": "sine", "amplitude": 0.3, "gradient_width": 0.2, "gradient_steps": 2},
    "jigsaw": {"waveform": "jigsaw", "amplitude": 0.45, "seam_thickness": 0.05},
    "hierarchical": {
        "waveform": "hierarchical", "amplitude": 0.3, "orders": 2, "teeth": 2,
        "seam_thickness": 0.03, "inclination": 30.0, "spacing": 2.0, "fiber_angle": 20.0,
    },
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(CONFIGS))
@pytest.mark.parametrize("periodic", [True, False])
def test_config_and_json_round_trips(name, periodic):
    """The checks of every model (tests/test_models_base.py)."""
    model = model_from_config({"type": "suture", **CONFIGS[name]})
    assert model_from_config(model.to_config()) == model
    assert json.loads(json.dumps(model.to_config())) == model.to_config()
    for p in type(model).parameters():
        assert {"name", "kind", "default", "required", "unit", "doc"} <= set(p) and p["doc"]
    micro = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3)
    data = json.loads(json.dumps(micro.to_dict()))
    back = Microstructure.from_dict(data)
    assert back.model == model and back.seed == micro.seed
    a, b = micro.voxelize(shape=24), back.voxelize(shape=24)
    assert np.array_equal(a.data, b.data)
    assert a.metadata["model"]["type"] == "suture" and a.metadata["phases"]
    again = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3).voxelize(shape=24)
    assert np.array_equal(again.data, a.data)
    other = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=4).voxelize(shape=48)
    assert not np.array_equal(other.data, micro.voxelize(shape=48).data)


def _dense(prof: Profile, n: int = 3000) -> np.ndarray:
    """Points along five periods of a profile, about ``n`` per period."""
    lam = prof.wavelength
    if prof.is_cosine:
        x = np.linspace(-2 * lam, 3 * lam, 5 * n + 1)
        return np.column_stack([x, prof.cosine * np.cos(2 * np.pi * x / lam)])
    pts = []
    for row in prof.prim:
        if row[0] == 0.0:
            m = max(2, round(n * float(np.linalg.norm(row[3:5] - row[1:3])) / prof.length))
            t = np.linspace(0.0, 1.0, m)[:, None]
            pts.append(row[1:3] + t * (row[3:5] - row[1:3]))
        else:
            m = max(2, round(n * row[3] * abs(row[5]) / prof.length))
            pts.append(prof._arc_points(row, m))
    period = np.vstack(pts)
    return np.vstack([period + np.array([c * lam, 0.0]) for c in range(-2, 3)])


PROFILES = {
    "triangle": build_profile("triangle", 1.0, 0.4),
    "trapezoid": build_profile("trapezoid", 1.0, 0.4, plateau=0.3),
    "sine": build_profile("sine", 1.0, 0.4),
    "jigsaw": build_profile("jigsaw", 1.0, 0.45, head_radius=0.15, neck_width=0.5),
    "hierarchical": build_profile("hierarchical", 1.0, 0.3, orders=3, teeth=2),
}


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_profile_distances_and_sides(name):
    """The distance to the waveform against a dense sampling of it (within the spacing of
    the samples), and the side of the points against the parity of the crossings of the
    waveform by a ray going up from them."""
    prof = PROFILES[name]
    prof.check_simple()
    rng = np.random.default_rng(1)
    s = rng.random(3000)
    y = (rng.random(3000) - 0.5) * 2.0 * (prof.amplitude + 0.2)
    d, side, piece = prof.distance(s, y, 1.0)
    dense = _dense(prof)
    near, _ = cKDTree(dense).query(np.column_stack([s, y]))
    step = np.linalg.norm(np.diff(dense, axis=0), axis=1).max()
    assert np.all(np.abs(d - near) <= 0.5 * step + 1e-12)
    # sides: odd crossings above a point below the waveform
    a, b = dense[:-1], dense[1:]
    lo, hi = np.minimum(a[:, 0], b[:, 0]), np.maximum(a[:, 0], b[:, 0])
    run = np.where(hi > lo, b[:, 0] - a[:, 0], 1.0)
    below = np.zeros(len(s), dtype=bool)
    for start in range(0, len(s), 200):
        ss, yy = s[start : start + 200, None], y[start : start + 200, None]
        span = (ss >= lo[None]) & (ss < hi[None])
        yc = a[None, :, 1] + (ss - a[None, :, 0]) / run[None] * (b[:, 1] - a[:, 1])[None]
        below[start : start + 200] = np.sum(span & (yc > yy), axis=1) % 2 == 1
    clear = d > 2.0 * step  # far enough from the waveform for the dense one
    assert np.array_equal(side[clear] < 0, below[clear])
    assert piece.min() >= 0 and piece.max() < prof.n_pieces


def test_arc_lengths_and_seam_areas():
    """The arc lengths in closed form (the cosine: the complete elliptic integral of the
    second kind, against a quadrature), and the area of the seam, ``w l`` corrected at the
    corners, against Monte Carlo."""
    lam, amp = 1.0, 0.4
    beta_run = (0.5 * lam) ** 2 + (2.0 * amp) ** 2
    assert PROFILES["triangle"].length == pytest.approx(2.0 * math.sqrt(beta_run), rel=1e-14)
    p = 0.3
    trap = p * lam + 2.0 * math.sqrt((0.5 * (1 - p) * lam) ** 2 + (2.0 * amp) ** 2)
    assert PROFILES["trapezoid"].length == pytest.approx(trap, rel=1e-14)
    k = 2.0 * math.pi / lam
    exact, _ = quad(lambda x: math.sqrt(1.0 + (amp * k * math.sin(k * x)) ** 2), 0.0, lam,
                    epsabs=0.0, epsrel=1e-12, limit=200)  # fmt: skip
    assert PROFILES["sine"].length == pytest.approx(exact, rel=1e-11)
    jig = PROFILES["jigsaw"]
    r, a = 0.15, 0.075
    neck = 2.0 * (0.45 - r - math.sqrt(r * r - a * a))
    arc = r * (2.0 * math.pi - 2.0 * math.asin(a / r))
    assert jig.length == pytest.approx(2.0 * (0.5 * lam - 4.0 * a + 2 * a + neck + arc),
                                       rel=1e-12)  # fmt: skip
    rng = np.random.default_rng(2)
    w = 0.03
    n = 400_000
    for name, prof in PROFILES.items():
        height = 2.0 * (prof.amplitude + w)
        s, y = rng.random(n), (rng.random(n) - 0.5) * height
        d, _, _ = prof.distance(s, y, 0.5)
        frac = float(np.mean(d <= 0.5 * w))
        se = math.sqrt(frac * (1.0 - frac) / n) * height
        assert frac * height == pytest.approx(prof.seam_area(w), abs=4.0 * se), name
    # the corners of the zigzag take w^2 / 2 (beta - tan(beta)) per period
    beta = math.atan(4.0 * amp / lam)
    zig = PROFILES["triangle"]
    assert zig.seam_area(w) - w * zig.length == pytest.approx(0.5 * w * w * (beta - math.tan(beta)))


def test_krauss_locking():
    """The locking of the teeth in three-point bending (Krauss et al. 2009, Eqs. 1-3):
    their two turtles, D = 230 um and L = 1400 um, D = 400 um and L = 1000 um, a span of
    10 mm and epsilon = 0.15, lock at 70 um and 150 um (the angles as printed: 4.7, 11
    and 0.8 degrees; 11, 25 and 1.7 degrees)."""
    one = krauss_locking(230.0, 1400.0, 0.15)
    two = krauss_locking(400.0, 1000.0, 0.15)
    assert [round(one["theta"], 1), round(one["phi"]), round(one["alpha"], 1)] == [4.7, 11, 0.8]
    assert [round(two["theta"]), round(two["phi"]), round(two["alpha"], 1)] == [11, 25, 1.7]
    d1 = locking_deflection(230.0, 1400.0, 10_000.0, 0.15)
    d2 = locking_deflection(400.0, 1000.0, 10_000.0, 0.15)
    assert round(d1, -1) == 70 and round(d2, -1) == 150
    assert d1 == pytest.approx(70.23, abs=0.01) and d2 == pytest.approx(148.32, abs=0.01)
    # the model: the pitch its wavelength, the depth twice its amplitude, w = epsilon D / 2
    turtle = Suture(wavelength=230.0, amplitude=700.0, seam_thickness=0.15 * 230.0 / 2.0)
    assert turtle.locking_deflection(10_000.0) == pytest.approx(d1, rel=1e-14)
    assert turtle.theory()["locking_deflection_per_span"] * 10_000.0 == pytest.approx(d1)
    # the lock comes later with a wider seam, never without one
    assert locking_deflection(230.0, 1400.0, 10_000.0, 0.0) == pytest.approx(0.0, abs=1e-9)
    assert locking_deflection(230.0, 1400.0, 10_000.0, 0.25) > d1


def test_periodic_sutures_inclined():
    """A periodic box of sutures inclined through the plates: whole wavelengths along the
    line, whole spacings across it, an inclination that shifts a suture by whole spacings
    over the height; the structure periodic, the labels of the plates on their sides, the
    seam fraction exact."""
    model = Suture(
        waveform="triangle", wavelength=1.0, amplitude=0.3, seam_thickness=0.06,
        spacing=1.6, inclination=35.0, line=0, axis=2,
    )  # fmt: skip
    domain = mg.Domain(size=(3.0, 3.2, 2.0))
    micro = model.generate(domain, seed=1)
    assert micro.n_sutures == 2 and micro.spacing == pytest.approx(1.6)
    b = 2.0 * math.tan(math.radians(micro.inclination)) / 1.6
    assert b == pytest.approx(round(b)) and round(b) == 1
    assert micro.inclination == pytest.approx(math.degrees(math.atan(0.8)))
    assert micro.cycles == 1 and micro.n_plates == 1  # suture 0 continues as suture 1
    rng = np.random.default_rng(3)
    pts = domain.lower + rng.random((20_000, 3)) * domain.lengths
    ph = micro.phases(pts)
    lab = micro._labels_of(*micro._nearest(pts, micro._reach()))
    for axis in range(3):
        shifted = pts + np.eye(3)[axis] * domain.lengths[axis]
        assert np.array_equal(micro.phases(shifted), ph)
        lab2 = micro._labels_of(*micro._nearest(shifted, micro._reach()))
        assert np.array_equal(lab2, lab)
    assert np.array_equal(micro.cell_phases[lab], ph)
    frac = float(np.mean(ph == 1))
    se = math.sqrt(frac * (1 - frac) / len(pts))
    assert frac == pytest.approx(micro.seam_fraction(), abs=4 * se)
    assert micro.seam_fraction() == pytest.approx(model.theory(domain)["seam_fraction"])
    # without inclination: two plates, one on each side of each suture
    flat = Suture(amplitude=0.3, seam_thickness=0.06, spacing=1.6).generate(domain, seed=1)
    assert flat.cycles == 2 and flat.n_labels == 2 + 2 * 2
    img, labels = flat.voxelize((60, 64, 1)), flat.labels((60, 64, 1))
    assert np.array_equal(flat.cell_phases[labels.data], img.data)
    y = img.grid().centers(1)
    column = labels.data[30, :, 0]
    bone = img.data[30, :, 0] == 0
    assert len(np.unique(column[bone])) == 2  # the two plates across the box
    changes = np.flatnonzero(np.diff(column[bone]) != 0)
    assert len(changes) in (1, 2)  # a plate between two sutures, the other wrapping around
    assert np.all(np.diff(y) > 0)
    # the level set of the seam: its sign that of the voxels, exact near it
    ls = flat.level_set(grid=img.grid()).data
    assert np.mean((ls <= 0) == (img.data == 1)) > 0.999
    pts = img.grid().center_points()
    d = flat.distance(pts)
    assert np.allclose(ls.ravel()[d < 0.2], (d - 0.03)[d < 0.2], atol=1e-6)


def test_single_suture_and_graded_bone():
    """A box that is not periodic holds one suture through its middle, or the sutures of a
    spacing across it; graded bands of bone take ``2 (g / k) l`` per wavelength each along a
    smooth waveform (Steiner's formula, while they are thinner than its least radius of
    curvature, here ``1 / (A k^2) = 0.17``)."""
    model = Suture(waveform="sine", amplitude=0.15, seam_thickness=0.04, gradient_width=0.12,
                   gradient_steps=3, line=0, axis=1)  # fmt: skip
    assert model.active_phases() == {0: "bone", 1: "seam", 2: "graded bone (band 1 of 3)",
                                     3: "graded bone (band 2 of 3)",
                                     4: "graded bone (band 3 of 3)"}  # fmt: skip
    assert not model.has_level_set
    domain = mg.Domain(size=(4.0, 0.5, 2.0), periodic=False)
    micro = model.generate(domain, seed=2)
    assert micro.n_sutures == 1 and micro.n_plates == 2
    assert micro.implicit_phases() == [0, 1, 2, 3, 4]
    rng = np.random.default_rng(4)
    n = 300_000
    pts = domain.lower + rng.random((n, 3)) * domain.lengths
    ph = micro.phases(pts)
    length = micro.profile.length
    area = float(np.prod(domain.lengths[[0, 2]]))
    teeth = domain.lengths[0] / micro.wavelength
    for band in (2, 3, 4):
        frac = float(np.mean(ph == band))
        se = math.sqrt(frac * (1 - frac) / n)
        assert frac == pytest.approx(2.0 * 0.04 * length * teeth / area, abs=4 * se)
    # the implicit functions: negative in their phase only
    levels = micro.phase_level_sets_at(pts[:5000])
    which = np.argmin(np.column_stack([levels[k] for k in range(5)]), axis=1)
    assert np.array_equal(which, ph[:5000])
    # several sutures across a box that is not periodic, 1.2 apart
    many = Suture(amplitude=0.25, seam_thickness=0.04, spacing=1.2, line=0, axis=1).generate(
        mg.Domain(size=(4.0, 0.5, 5.0), periodic=False), seed=1
    )
    img = many.voxelize((80, 1, 250)).data[:, 0, :]
    rows = np.flatnonzero(img.max(axis=0) > 0)
    groups = 1 + int(np.sum(np.diff(rows) > 1))
    assert many.n_sutures >= 4 and groups >= 4


def test_jigsaw_and_hierarchical_teeth():
    """The heads of the jigsaw lock under each other's plates; the hierarchical teeth are
    self-similar (the same ratio of height to base at every order)."""
    model = Suture(waveform="jigsaw", amplitude=0.45, seam_thickness=0.04, head_radius=0.15,
                   neck_width=0.5, line=0, axis=2)  # fmt: skip
    micro = model.generate(mg.Domain(size=(2.0, 2.0, 0.1), periodic=False), seed=0)
    micro.phase = 0.0
    c = 0.45 - 0.15  # the height of the centre of a head
    # under the shoulder of a head (between the neck and its rim, just above the line):
    # the plate above; in the head: the plate below
    y0 = micro.offset
    under = np.array([[0.25 + 0.12, y0 + 0.05, 0.05]])
    head = np.array([[0.25, y0 + c, 0.05]])
    dist, _, plate, _ = micro._nearest(np.vstack([under, head]), 1.0)
    assert plate.tolist() == [1, 0] and np.all(dist > 0.02)
    assert micro.profile.amplitude == pytest.approx(0.45)
    with pytest.raises(ValueError, match="heads"):
        Suture(waveform="jigsaw", amplitude=0.2, head_radius=0.15)
    with pytest.raises(ValueError, match="under the heads"):
        Suture(waveform="jigsaw", amplitude=0.45, seam_thickness=0.2)
    # self-similar teeth: every piece of the last order rises by the same fraction
    hier = Suture(waveform="hierarchical", amplitude=0.25, orders=3, teeth=2,
                  seam_thickness=0.005, wavelength=1.0)  # fmt: skip
    prof = hier.profile()
    seg = prof.prim[:, 1:5].reshape(-1, 2, 2)
    lengths = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
    assert np.allclose(lengths, lengths[0])
    assert len(seg) == 4 * (2 * 2) ** 2
    ratio = 2 * 0.25 / 1.0  # height over base of the teeth of the first order
    assert hier.smallest_tooth() == pytest.approx(ratio * lengths[0] / math.sqrt(0.25 + ratio**2))
    with pytest.raises(ValueError, match="buries"):
        Suture(waveform="hierarchical", amplitude=0.25, orders=3, teeth=2, seam_thickness=0.07)
    with pytest.raises(ValueError, match="crosses itself"):
        Suture(waveform="hierarchical", amplitude=0.6, orders=2, teeth=1, seam_thickness=0.01)
    with pytest.raises(ValueError, match="overlap"):
        Suture(amplitude=0.5, spacing=1.0)


def test_fibres_of_the_seam():
    """Each piece of the seam is a label whose third crystal axis lies along its fibres, at
    ``fiber_angle`` to the normal of the waveform, in the plane of the cross-section."""
    model = Suture(amplitude=0.3, seam_thickness=0.05, fiber_angle=30.0, line=0, axis=2)
    micro = model.generate(mg.Domain(size=(2.0, 2.0, 0.2)), seed=1)
    n_bone = micro.n_plates
    axes = euler_to_matrix(micro.orientations[n_bone:])[:, 2, :]
    normal, _ = micro.profile.piece_frames()
    along, across, extrusion = micro.frame()
    n3 = np.outer(normal[:, 0], along) + np.outer(normal[:, 1], across)
    cos = np.abs(np.einsum("ij,ij->i", axes, np.tile(n3, (micro.cycles, 1))))
    assert np.allclose(cos, math.cos(math.radians(30.0)))
    assert np.allclose(axes @ extrusion, 0.0)
    img, lab = micro.voxelize((80, 80, 1)), micro.labels((80, 80, 1))
    assert np.array_equal(micro.cell_phases[lab.data], img.data)
    assert set(np.unique(lab.data[img.data == 1])) <= set(range(n_bone, micro.n_labels))


# -- thin seams: closed forms against the FFT solver ------------------------------------

BONE = Material(young=20.0, poisson=0.3)


def _fft_compliance(micro, shape, seam):
    img = micro.voxelize(shape)
    res = homogenize(img, {0: BONE, 1: seam}, properties=["stiffness"], tol=1e-10)
    return np.linalg.inv(res["stiffness.periodic"]["tensor"])


def _laminate(micro, seam, fraction):
    """The exact compliance of the plates and flat seams, in the axes of the box."""
    c = laminate([seam.matrix("elastic"), BONE.matrix("elastic")], [fraction, 1 - fraction],
                 ["displacement"])  # fmt: skip
    along, across, extrusion = micro.frame()
    g = np.array([along, extrusion, across])  # the laminate's axes: its normal third
    return np.linalg.inv(rotate_stiffness(c, matrix_to_euler(g)[0]))


def test_thin_seam_closed_forms_are_exact_for_flat_seams():
    """A flat seam is a laminate: both closed forms (uniform stress, uniform jump) give its
    exact compliance, normal to the box or inclined, and so does the FFT solver."""
    seam = Material(young=1.0, poisson=0.3)
    flat = Suture(amplitude=0.0, seam_thickness=1 / 16, line=0, axis=1)
    micro = flat.generate(mg.Domain(size=(1.0, 1.0, 1.0)), seed=1)
    exact = _laminate(micro, seam, 1 / 16)
    forms = micro.interface_compliance(BONE, seam)
    for key in ("uniform_stress", "uniform_jump"):
        assert np.allclose(forms[key], exact, rtol=1e-10, atol=1e-14)
    assert np.allclose(_fft_compliance(micro, (8, 1, 128), seam), exact, rtol=1e-6, atol=1e-10)
    tilted = Suture(amplitude=0.0, seam_thickness=0.05, line=0, axis=1, inclination=45.0)
    micro = tilted.generate(mg.Domain(size=(1.0, 1.0, 1.0)), seed=1)
    exact = _laminate(micro, seam, micro.seam_fraction())
    forms = micro.interface_compliance(BONE, seam)
    for key in ("uniform_stress", "uniform_jump"):
        assert np.allclose(forms[key], exact, rtol=1e-10, atol=1e-14)


def _increments(micro, shape, seam):
    """The compliance of the seam, ``S - S_bone``, on the diagonal (tension across the
    suture, shear along its line, tension along it), by FFT and by the two closed forms."""
    s = _fft_compliance(micro, shape, seam)
    forms = micro.interface_compliance(BONE, seam)
    sb = forms["bone"]
    idx = [2, 4, 0]  # across (z), shear xz, along (x)
    return (np.diag(s - sb)[idx], np.diag(forms["uniform_stress"] - sb)[idx],
            np.diag(forms["uniform_jump"] - sb)[idx])  # fmt: skip


def test_thin_seam_square_teeth():
    """Square teeth (flanks along the voxels, no staircase): the compliance of the seam by
    FFT lies between the uniform-jump and uniform-stress closed forms, within 3 % (the
    corners of the seam, a fraction ``w / lambda`` of it, fit neither field: over the
    depths, contrasts and offsets of teeth tried, the FFT went beyond the forms by 2.4 % at
    most at ``w = lambda / 16``): near the first when the seam is far more compliant than
    the bone (rigid teeth), near the second when it is not."""
    teeth = Suture(waveform="trapezoid", plateau=1.0, amplitude=0.25, seam_thickness=1 / 16,
                   line=0, axis=1)  # fmt: skip
    micro = teeth.generate(mg.Domain(size=(1.0, 1.0, 1.0)), seed=1)
    micro.phase, micro.offset = 0.0, 0.0  # the faces of the seam on those of the voxels
    positions = {}
    for es in (0.2, 10.0):
        fft, stress, jump = _increments(micro, (128, 1, 128), Material(young=es, poisson=0.3))
        assert np.all(fft <= 1.03 * stress) and np.all(fft >= 0.97 * jump)
        positions[es] = (fft - jump) / (stress - jump)
    assert positions[0.2][0] < 0.35 and positions[10.0][0] > 0.8  # tension across
    assert np.all(positions[10.0] > positions[0.2])


def test_thin_seam_zigzag_anisotropy():
    """A zigzag at 45 degrees: the uniform-stress form gives the same compliance across the
    suture and along it (flanks at 45 degrees to both), the uniform-jump form almost none
    along it; the FFT lies between them in each direction, within the error of the voxel
    staircase of the flanks (measured on a flat seam at 45 degrees against its exact
    laminate: up to 10 %) and that of the corners (3 %)."""
    seam = Material(young=1.0, poisson=0.3)
    tilted = Suture(amplitude=0.0, seam_thickness=1 / 16, line=0, axis=1, inclination=45.0)
    flat = tilted.generate(mg.Domain(size=(1.0, 1.0, 1.0)), seed=1)
    s = _fft_compliance(flat, (1, 128, 128), seam)
    exact = _laminate(flat, seam, flat.seam_fraction())
    sb = np.linalg.inv(BONE.matrix("elastic"))
    stair = np.max(np.abs(np.diag(s - sb)[[1, 2, 3]] / np.diag(exact - sb)[[1, 2, 3]] - 1.0))
    assert 0.02 < stair < 0.12
    zigzag = Suture(amplitude=0.25, seam_thickness=1 / 16, line=0, axis=1)
    micro = zigzag.generate(mg.Domain(size=(1.0, 1.0, 1.0)), seed=1)
    fft, stress, jump = _increments(micro, (128, 1, 128), seam)
    assert stress[0] == pytest.approx(stress[2], rel=1e-10)
    assert jump[2] < 0.2 * jump[0]
    tol = stair + 0.03
    assert np.all(fft <= (1 + tol) * stress) and np.all(fft >= (1 - tol) * jump)
