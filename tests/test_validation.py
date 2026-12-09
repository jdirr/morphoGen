"""The validation of morphoGen against experiments (docs/theory.md §220): the notched beams of
mortar shipped with it and their processing, the comparison of a simulation with them in the
terms of ASME V&V 20, and what the bending specimen measures as the tests do (the deflection
of a yoke, the fracture energy of RILEM, the softening laws of the phase-field cohesive
zone model)."""

from __future__ import annotations

import hashlib
import io
import math

import numpy as np
import pytest

from morphogen.fracture.bending import BendingSpecimen, beam_stiffness, rilem_fracture_energy
from morphogen.fracture.pfczm import SOFTENING, _omega
from morphogen.validation import (
    MORTAR_BEAMS,
    compare,
    fetch_mortar_beams,
    input_uncertainty,
    loading_stiffness,
    mortar,
    mortar_beams,
    numerical_uncertainty,
    prepare_mortar_beams,
    read_raw_beam,
)

# -- the beams ----------------------------------------------------------------------------


def test_the_six_beams_of_mortar():
    """The curves shipped: six beams in the order of Carpiuc's tests, their peaks between 1.4
    and 1.9 kN, the two beams out of water for a week the strongest (as the thesis says),
    their fracture energies by RILEM those of the thesis less 2 to 4 %, in the same order."""
    beams = mortar_beams()
    assert [b.test for b in beams] == [1, 2, 3, 4, 5, 6]
    assert [b.name for b in beams] == ["ep4", "ep6", "ep20", "ep5", "ep3", "ep7"]
    assert [b.hours for b in beams] == [168.0] * 3 + [12.0] * 3
    assert all(2.8 < b.mass < 3.1 for b in beams)
    peaks = np.array([b.peak for b in beams])
    assert np.all((peaks > 1400.0) & (peaks < 1850.0))
    assert set(np.argsort(peaks)[-2:]) == {0, 1}
    assert peaks.mean() == pytest.approx(1605.0, abs=1.0)
    table = MORTAR_BEAMS["fracture_energies"]
    ours = np.array([b.fracture_energy() for b in beams])
    theirs = np.array([table[b.test] for b in beams])
    assert np.all((ours / theirs > 0.95) & (ours / theirs < 0.985))
    assert list(np.argsort(ours)) == list(np.argsort(theirs))
    assert theirs.mean() == pytest.approx(MORTAR_BEAMS["mortar"]["fracture_energy"][0], 1e-3)
    for beam in beams:
        k = beam.stiffness()
        assert 60e3 < k < 90e3, beam.name
        assert beam.peak_deflection == pytest.approx(beam.deflection[np.argmax(beam.force)])
        assert np.all(np.isfinite(beam.deflection)) and beam.deflection.max() > 1.5


def _raw_file(name: str, mass: float, fall: bool = False) -> str:
    """A raw file of a beam: an elastic rise to 1500 N at 0.03 mm, a linear softening to zero
    at 1 mm, sampled at 10 Hz; with ``fall``, a sensor that falls at the end."""
    number = name[2:]
    d = np.concatenate([np.linspace(0.0, 0.03, 301), np.linspace(0.03, 1.0, 2001)[1:]])
    f = np.where(d <= 0.03, 5e4 * d, 1500.0 * (1.0 - d) / 0.97)
    sensor = 0.001 - d
    if fall:
        sensor = np.append(sensor, sensor[-1] + 2.0)
        f = np.append(f, 0.0)
        d = np.append(d, d[-1])
    t = 0.1 * np.arange(len(d))
    lines = ["Time measurement;Déplacement;Primary load measurement;Capteur;;;",
             "(s);(mm);(N);(mm);m(kg);date_sorti_ep;no_ep"]  # fmt: skip
    for k in range(len(d)):
        extra = f"; {mass:.3f};171115;{number}" if k == 0 else ";;"
        lines.append(f"{t[k]:g};{-61.0 + 0.5 * d[k]:.5f};{f[k]:.5f};{sensor[k]:.5f}{extra}")
    return "\r\n".join(lines) + "\r\n"


def test_the_processing_of_the_raw_files(tmp_path):
    """The raw files read and processed: the deflection from the first reading of the sensor,
    the curve cut where the sensor falls, the peak kept, the work and the fracture energy of
    the processed curve those of the raw one, the text read back as it was written."""
    for name, (file, _) in mortar.RAW_FILES.items():
        text = _raw_file(name, 2.9, fall=name == "ep3")
        (tmp_path / file).write_bytes(text.encode("latin-1"))
    raw = read_raw_beam(tmp_path / mortar.RAW_FILES["ep3"][0])
    assert raw["name"] == "ep3" and raw["mass"] == 2.9 and raw["out_of_water"] == "171115"
    assert len(raw["time"]) == 2302 and raw["force"].max() == pytest.approx(1500.0)
    text = prepare_mortar_beams(tmp_path, tmp_path / "out.csv")
    assert (tmp_path / "out.csv").read_text(encoding="utf-8") == text
    beams = mortar._parse(text)
    assert [b.name for b in beams] == ["ep4", "ep6", "ep20", "ep5", "ep3", "ep7"]
    area = 0.5 * 1500.0 * 1.0  # N mm, the triangle
    for beam in beams:
        assert beam.mass == 2.9
        assert beam.peak == pytest.approx(1500.0) and beam.peak_deflection == pytest.approx(0.03)
        assert beam.deflection[0] == 0.0 and beam.deflection[-1] == pytest.approx(1.0)
        assert beam.work() == pytest.approx(area, rel=2e-3)
        assert beam.stiffness() == pytest.approx(5e4, rel=1e-6)
        weight = 2.9 * 210.0 / 284.0 * 9.81
        assert beam.fracture_energy() == pytest.approx((area + weight) / 2450.0, rel=2e-3)
        assert len(beam.force) < 0.45 * 2302  # two by two, ten by ten in the tail
    with pytest.raises(ValueError, match="not of ep4"):
        (tmp_path / mortar.RAW_FILES["ep4"][0]).write_bytes(
            _raw_file("ep5", 2.9).encode("latin-1"))  # fmt: skip
        prepare_mortar_beams(tmp_path)
    with pytest.raises(ValueError, match="not a raw file"):
        (tmp_path / "bad.csv").write_text("a\nb\nc;d\n", encoding="latin-1")
        read_raw_beam(tmp_path / "bad.csv")


def test_the_slope_of_the_first_loading():
    """The slope of the first loading between 20 % and 60 % of the peak, whatever cycles
    of unloading follow it; the curves and the bounds checked."""
    d = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 5.0, 6.0])
    f = 10.0 * np.array([0.0, 1.0, 2.0, 3.0, 4.0, 1.0, 4.0, 5.0, 3.0])
    assert loading_stiffness(d, f) == pytest.approx(10.0)
    assert np.polyfit(d, f, 1)[0] < 8.0  # the whole curve
    with pytest.raises(ValueError, match="same length"):
        loading_stiffness(d[:-1], f)
    with pytest.raises(ValueError, match="low < high"):
        loading_stiffness(d, f, 0.6, 0.2)
    with pytest.raises(ValueError, match="fewer than two"):
        loading_stiffness([0.0, 1.0], [0.0, 10.0])


def test_the_raw_files_fetched_and_checked(tmp_path, monkeypatch):
    """The raw files downloaded once, each checked against the MD5 sum that Zenodo publishes:
    a file of the right sum kept without a download, one of a wrong sum refused."""
    payload = {file: _raw_file(name, 3.0).encode("latin-1")
               for name, (file, _) in mortar.RAW_FILES.items()}  # fmt: skip
    sums = {name: (file, hashlib.md5(payload[file]).hexdigest())
            for name, (file, _) in mortar.RAW_FILES.items()}  # fmt: skip
    monkeypatch.setattr(mortar, "RAW_FILES", sums)
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        return io.BytesIO(payload[url.split("/")[-2]])

    monkeypatch.setattr(mortar.urllib.request, "urlopen", urlopen)
    paths = fetch_mortar_beams(tmp_path)
    assert len(paths) == 6 and len(asked) == 6 and all(p.is_file() for p in paths)
    assert "zenodo.org/api/records/3233491/files/" in asked[0]
    fetch_mortar_beams(tmp_path)
    assert len(asked) == 6  # all kept
    first = sorted(sums)[0]
    sums[first] = (sums[first][0], "0" * 32)
    with pytest.raises(OSError, match="MD5"):
        fetch_mortar_beams(tmp_path)
    assert not (tmp_path / sums[first][0]).exists()


# -- the comparison -------------------------------------------------------------------------


def test_the_comparison_of_asme_vv20():
    """E = S - D, u_val from its three parts, the interval E +- k u_val and whether it holds
    zero; repeated measurements give their mean and the deviation of their mean."""
    c = compare(110.0, 100.0, numerical=3.0, inputs=4.0, data=0.0)
    assert c.error == 10.0 and c.relative_error == pytest.approx(0.1)
    assert c.uncertainty == pytest.approx(5.0)
    assert c.interval() == pytest.approx((0.0, 20.0)) and c.consistent()
    assert not c.consistent(coverage=1.9) and c.interval(1.0) == pytest.approx((5.0, 15.0))
    tests = [95.0, 100.0, 105.0, 100.0]
    c = compare(90.0, tests, instrument=1.0)
    spread = np.std(tests, ddof=1) / 2.0
    assert c.measured == 100.0 and c.data == pytest.approx(math.hypot(spread, 1.0))
    assert c.to_dict()["model_error_interval"] == pytest.approx(list(c.interval()))
    assert c.to_dict()["consistent"] is False
    assert compare(1.0, [2.0]).data == 0.0 and compare(1.0, 2.0, data=0.5).data == 0.5
    u = input_uncertainty({"f_t": 400.0, "G_F": 2.0}, {"f_t": 0.3, "G_F": 50.0})
    assert u == pytest.approx(math.hypot(120.0, 100.0))
    assert numerical_uncertainty(0.02, -50.0) == pytest.approx(0.5)
    assert numerical_uncertainty(0.02, 50.0, coverage=1.0) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="same inputs"):
        input_uncertainty({"a": 1.0}, {"b": 1.0})
    with pytest.raises(ValueError, match="standard uncertainty"):
        compare(1.0, 2.0, numerical=-1.0)
    with pytest.raises(ValueError, match="finite"):
        compare(1.0, [2.0, math.nan])
    with pytest.raises(ValueError, match="gci"):
        numerical_uncertainty(-0.1, 1.0)


# -- the bending specimen as the tests measure it --------------------------------------------


def test_the_fracture_energy_of_rilem():
    d = np.array([0.0, 1.0, 3.0])
    f = np.array([0.0, 10.0, 0.0])
    assert rilem_fracture_energy(d, f, 5.0) == pytest.approx(3.0)
    assert rilem_fracture_energy(d, f, 5.0, weight=2.0) == pytest.approx(4.2)
    with pytest.raises(ValueError, match="ligament"):
        rilem_fracture_energy(d, f, 0.0)
    with pytest.raises(ValueError, match=r"same length|one length"):
        rilem_fracture_energy(d, f[:2], 1.0)


def test_the_yoke_measures_the_beam_without_its_indentation():
    """The deflection of a yoke on the neutral axis of a slender beam is that of Timoshenko's
    beam within 1 %, on two meshes; that of the nose, which adds the indentation of the
    nose and supports, drifts as the mesh is refined. Across a notch, the yoke reads the two
    nodes either side of it."""
    young, nu, depth, span = 1000.0, 0.25, 10.0, 100.0
    theory = beam_stiffness(young, nu, depth, span, plane="stress")
    noses = []
    for h in (1.0, 0.5):
        phases = np.ones((round(110.0 / h), round(depth / h)), dtype=int)
        spec = BendingSpecimen(phases, h, {1: {"young": young, "poisson": nu}}, length=2 * h,
                               span=span, plane="stress", gauge=0.5 * depth)  # fmt: skip
        r = spec.run(0.1, 1)
        assert r.gauge_stiffness == pytest.approx(theory, rel=0.01)
        assert r.summary()["gauge_stiffness"] == r.gauge_stiffness
        noses.append(r.stiffness)
    assert noses[1] < noses[0] - 0.004 * theory
    phases = np.ones((40, 10), dtype=int)
    phases[19:21, :5] = 0
    mats = {0: None, 1: {"young": young, "poisson": nu}}
    spec = BendingSpecimen(phases, 1.0, mats, length=2.0, span=36.0, gauge=4.0)
    assert len(spec.gauge[1]) == 2  # either side of the notch
    spec = BendingSpecimen(phases, 1.0, mats, length=2.0, span=36.0, gauge=5.0)
    assert len(spec.gauge[1]) == 1  # the tip of the notch
    r = BendingSpecimen(phases, 1.0, mats, length=2.0, span=36.0).run(0.1, 1)
    assert r.gauge is None and math.isnan(r.gauge_stiffness)
    with pytest.raises(ValueError, match="gauge"):
        BendingSpecimen(phases, 1.0, mats, length=2.0, span=36.0, gauge=20.0)


def test_the_softening_laws_of_the_degradation():
    """The degradations of the three laws: 1 sound, 0 broken, the slope -a_1 at the origin
    (the damage starts at the strength, whatever the law), decreasing; their derivatives
    against finite differences."""
    d = np.linspace(0.0, 0.995, 41)
    a1, e = 25.0, 1e-6
    for law, (p, a2, a3) in SOFTENING.items():
        om, om_d, om_dd, om_a, om_da = _omega(d, a1, p, a2, a3)
        assert om[0] == 1.0 and _omega(np.array([1.0]), a1, p, a2, a3)[0][0] == 0.0, law
        assert om_d[0] == pytest.approx(-a1) and np.all(np.diff(om) < 0.0), law
        inner = slice(1, -1)
        fd = (_omega(d + e, a1, p, a2, a3)[0] - _omega(d - e, a1, p, a2, a3)[0]) / (2 * e)
        assert np.allclose(om_d[inner], fd[inner], rtol=1e-6, atol=1e-8), law
        fd = (_omega(d + e, a1, p, a2, a3)[1] - _omega(d - e, a1, p, a2, a3)[1]) / (2 * e)
        assert np.allclose(om_dd[inner], fd[inner], rtol=1e-5, atol=1e-6), law
        fd = (_omega(d, a1 + e, p, a2, a3)[0] - _omega(d, a1 - e, p, a2, a3)[0]) / (2 * e)
        assert np.allclose(om_a, fd, rtol=1e-6, atol=1e-10), law
        fd = (_omega(d, a1 + e, p, a2, a3)[1] - _omega(d, a1 - e, p, a2, a3)[1]) / (2 * e)
        assert np.allclose(om_da, fd, rtol=1e-5, atol=1e-8), law
    linear = _omega(d, a1)
    assert all(
        np.allclose(x, y) for x, y in zip(linear, _omega(d, a1, *SOFTENING["linear"]), strict=True)
    )


def test_a_notched_beam_by_the_three_softening_laws():
    """A notched beam broken by each law at the same strength and toughness: the same elastic
    slope; the steeper the first descent of the law (linear 1/2, exponential 1, Cornelissen
    1.35 times f_t² / G_c), the lower the peak; the energy of the crack G_c times the
    ligament within the bias of the pixels (1 + h / 2l = 1.25 at most), the work along the
    yoke above it (the damage, driven by the stress, is not that of least energy)."""
    h, depth, span = 1.0, 10.0, 40.0
    phases = np.ones((44, 10), dtype=int)
    phases[21:23, :5] = 0
    peaks, slopes = {}, []
    for law in SOFTENING:
        mats = {0: None, 1: {"young": 1000.0, "poisson": 0.2, "strength": 1.0,
                             "toughness": 0.05, "softening": law}}  # fmt: skip
        spec = BendingSpecimen(phases, h, mats, length=2 * h, span=span, plane="stress",
                               gauge=0.5 * depth)  # fmt: skip
        r = spec.run(1.0, 60, stop=0.03)
        peaks[law] = r.peak
        slopes.append(r.gauge_stiffness)
        crack = r.crack_energy[-1] / (0.05 * 5.0)
        work = rilem_fracture_energy(r.gauge, r.force, 5.0) / 0.05
        assert 0.95 < crack < 1.25 and crack < work < 1.4, (law, crack, work)
    assert slopes == pytest.approx([slopes[0]] * 3, rel=1e-9)
    assert peaks["linear"] > peaks["exponential"] > peaks["cornelissen"]
    with pytest.raises(ValueError, match="softening"):
        BendingSpecimen(phases, h, {0: None, 1: {"young": 1.0, "strength": 1.0,
                                                 "toughness": 1.0, "softening": "bilinear"}},
                        length=1.0, span=span)  # fmt: skip
