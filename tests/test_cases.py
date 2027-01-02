"""The case studies of the documentation (docs/case_implant.md, docs/case_fatigue.md,
docs/case_lattices.md, docs/case_packings.md, docs/case_mortar.md,
docs/case_mixed_mode.md, docs/case_polyurethane.md, docs/case_wing_box.md,
docs/case_alsi_foam.md, docs/case_electrodes.md, docs/case_ded_walls.md,
docs/case_waam_walls.md, docs/case_pa12_lattices.md,
docs/case_learned_paths.md, docs/case_printed_polycarbonate.md,
docs/case_printed_concrete.md, docs/case_drop_tower.md, docs/case_printed_auxetics.md,
docs/case_tensegrity_lattices.md) stay correct:
the Python snippets of each run one after another in one session, at smaller sizes, and
come to the conclusions that their pages draw; the figures that the pages show are there
(docs/tutorials/make_figures.py), and the index of the case studies lists every one. The
volumes of the electrodes are fetched from the library of NLR (37 MB for the four that the
test takes); without the network, their test is skipped. The coupons of the fatigue case
are fetched from figshare (7 MB); without the network, its page is run up to them and its
test skipped there. A few loading paths of the case of the learned laws are fetched from
Zenodo (2 MB), or its test is skipped."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

import numpy as np
import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
if not DOCS.is_dir():  # an installed package without its sources
    pytest.skip("the documentation is not here", allow_module_level=True)

IMPLANT = DOCS / "case_implant.md"
FATIGUE = DOCS / "case_fatigue.md"
LATTICES = DOCS / "case_lattices.md"
PACKINGS = DOCS / "case_packings.md"
MORTAR = DOCS / "case_mortar.md"
MIXED_MODE = DOCS / "case_mixed_mode.md"
POLYURETHANE = DOCS / "case_polyurethane.md"
WING_BOX = DOCS / "case_wing_box.md"
ALSI_FOAM = DOCS / "case_alsi_foam.md"
ELECTRODES = DOCS / "case_electrodes.md"
DED_WALLS = DOCS / "case_ded_walls.md"
WAAM_WALLS = DOCS / "case_waam_walls.md"
PA12_LATTICES = DOCS / "case_pa12_lattices.md"
LEARNED_PATHS = DOCS / "case_learned_paths.md"
PRINTED_PC = DOCS / "case_printed_polycarbonate.md"
PRINTED_CONCRETE = DOCS / "case_printed_concrete.md"
DROP_TOWER = DOCS / "case_drop_tower.md"
PRINTED_AUXETICS = DOCS / "case_printed_auxetics.md"
TENSEGRITY_LATTICES = DOCS / "case_tensegrity_lattices.md"
#: The electrodes of the test of the case of the electrodes: a calendered and an uncalendered
#: one of each material, those of its sections on the anisotropy and the resolution
FOUR = ["1-UNCAL", "1-CAL", "6-UNCAL", "6-CAL"]
#: The sizes of the snippets made smaller for the tests; each text appears once in its page
PAGES = {
    IMPLANT: {
        "VOXELS = 64  # voxels along the edge of a cell": "VOXELS = 20",
        "increments=32": "increments=10",
    },
    FATIGUE: {"VOXELS = 64": "VOXELS = 20", "increments=32": "increments=10"},
    LATTICES: {
        "VOXELS = 64": "VOXELS = 20",
        "VOXELS_PLASTIC = 48": "VOXELS_PLASTIC = 16",
        "n=24 E11": "n=8 E11",
        "radii = np.geomspace(0.004, 0.12, 10)": "radii = np.geomspace(0.004, 0.12, 5)",
        "for radius in (0.01, 0.03):": "for radius in (0.01,):",
    },
    PACKINGS: {
        "PER_DIAMETER = 12": "PER_DIAMETER = 6",
        "for per_diameter in (8, 12, 16):": "for per_diameter in (6, 8):",
        "FRACTIONS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)": "FRACTIONS = (0.3, 0.5)",
        "SEEDS = (0, 1, 2)": "SEEDS = (0, 1)",
    },
    MORTAR: {
        "PIXEL = 1.0  # mm": "PIXEL = 2.5  # mm",
        "LENGTH_SCALE = 2.5  # mm": "LENGTH_SCALE = 6.0  # mm",
        "STEPS = 125": "STEPS = 40",
        "GRIDS = (1.25, 5 / 6, 5 / 9)": "GRIDS = (5.0, 10 / 3, 20 / 9)",
    },
    MIXED_MODE: {
        "RUNS = {1: np.arange(2, 668, 2), 2: np.arange(1, 228)}": "RUNS = "
        "{1: np.r_[np.arange(30, 667, 30), 666], 2: np.r_[np.arange(10, 227, 10), 227]}",
        "STRIDE = 5  # images per step, about": "STRIDE = 150  # images per step, about",
        "MORE_RUNS = {3: np.arange(1, 281), 4: np.arange(1, 92), 5: np.arange(1, 335)}  # every "
        "image": "MORE_RUNS = {3: np.array([70, 120, 280]), 4: np.array([91]), "
        "5: np.array([127, 334])}",
        "COARSER = 5  # images per step of the runs on the finer grid": "COARSER = 9",
    },
    POLYURETHANE: {"STRETCH = np.linspace(1.0, 2.0, 1001)": "STRETCH = np.linspace(1.0, 2.0, 201)"},
    WING_BOX: {
        "SIZE = 0.25  # in, the longest step of the elements along the walls": "SIZE = 1.0",
        "LEGS = (0.0, 0.5, 0.75, 0.975)  # in": "LEGS = (0.75, 0.975)",
        "for size, per_ply in ((1.0, 1), (0.5, 1), (SIZE, 2), (SIZE / 2, 1)):": "for size, "
        "per_ply in ((SIZE / 2, 1),):",
        '    ("nu23 0.3", {}, {"nu23": 0.3}),\n': "",
        '("finer", {"size": SIZE / 2, "per_ply": 2}, {})': '("finer", {}, {})',
    },
    ALSI_FOAM: {
        "specimens = {name: af.volume(DATA, name) for name in af.SPECIMENS}": "specimens = {"
        "name: af.volume(DATA, name).crop((150, 150, 0), (210, 210, 60)) "
        "for name in af.SPECIMENS}",
        "COARSE = 3": "COARSE = 4",
        "BLOCK = (slice(100, 250), slice(140, 230))": "BLOCK = (slice(10, 42), slice(10, 34))",
        "for factor in (3, 2, 1):": "for factor in (4, 2, 1):",
    },
    ELECTRODES: {"NAMES = list(be.ELECTRODES)": f"NAMES = {FOUR!r}", "EDGE = None": "EDGE = 64"},
    DED_WALLS: {
        "SPACING = 0.3  # mm": "SPACING = 0.6  # mm",
        "for n in (7, 8, 10, 11, 12, 13):\n    m = dc.crack_map(n, joined=True)": "for n in (10,):"
        "\n    m = dc.crack_map(n, joined=True)",
        "for n in (7, 10):": "for n in (10,):",
        "VOXEL = 0.1  # mm": "VOXEL = 0.25  # mm",
    },
    WAAM_WALLS: {
        'for name in ("M1_0", "M1_30", "M1_90", "M1_120", "M1_240", "M2_60"):': "for name in "
        '("M1_90",):',
        "for name, wall in walls.items() if len(wall.hardness)}": "for name, wall in walls.items() "
        'if name in ("M1_30", "M1_60", "M1_90")}',
        "GRAINS = (4, 6, 8, 10, 12, 14, 16, 20, 30)": "GRAINS = (6, 10, 30)",
    },
    PA12_LATTICES: {
        "PER_DIAMETER = 8": "PER_DIAMETER = 4",
        "VOXEL = 0.03  # mm": "VOXEL = 0.05",
    },
    LEARNED_PATHS: {
        'cp.fetch_composite_paths("composite_paths")': 'cp.fetch_composite_paths("composite_paths"'
        ", paths=50)",
        "SIZES = (300, 1000, 3000)": "SIZES = (10, 20, 30)",
        "validation=100, calibration=200": "validation=5, calibration=10",
        "UPDATES = 37500": "UPDATES = 75",
        "    epochs=10,\n": "    epochs=2,\n",
        "SIZES[1], epochs=30": "SIZES[1], epochs=10",
    },
    PRINTED_PC: {"VOXELS = 128  # across a bead": "VOXELS = 64"},
    PRINTED_CONCRETE: {
        '"pixels": 40, "width": 0.0625': '"pixels": 20, "width": 0.125',
        "for strip in (0.05, 0.2):": "for strip in (0.2,):",
    },
    DROP_TOWER: {
        '{"elements": 2}': '{"elements": 1}',
        "STEPS = 30": "STEPS = 12",
        "{10.5: 6e-3, 34.0: 6e-3, 103.0: 6e-3}": "{10.5: 4e-3, 34.0: 4e-3, 103.0: 2e-3}",
    },
    PRINTED_AUXETICS: {
        "SIZE = 0.8  # mm": "SIZE = 2.0  # mm",
        "np.linspace(0.01, 8.01, 9)": "np.linspace(0.01, 8.01, 6)",
        "np.linspace(0.01, 4.01, 6)": "np.linspace(0.01, 4.01, 4)",
    },
    TENSEGRITY_LATTICES: {
        "LAYERS, COLUMNS = 3, 4": "LAYERS, COLUMNS = 2, 4",
        "STEPS = 16": "STEPS = 8",
    },
}
#: The foam's section on its anisotropy, which reads the raw scans (12 GB, fetched only with
#: ``MORPHOGEN_ALSI_FOAM_SCANS``; otherwise its snippets stop before the first that fetches
#: them): one plate, coarser voxels, the forces of the flattening runs
ALSI_FOAM_SCANS = {
    "for name in af.SPECIMENS:\n    af.fetch_scans(DATA, name)": "for name in ['B']:\n"
    "    af.fetch_scans(DATA, name)",
    "plates = {name: af.plate(DATA, name) for name in af.SPECIMENS}": "plates = {"
    "name: af.plate(DATA, name) for name in ['B']}",
    "af.platen_test(image, axis) for axis in (0, 1)": "af.platen_test(image, axis, factor=6) "
    "for axis in (0, 1)",
    "af.platen_test(plates[key[0]], key[1], seating=seating)": "af.platen_test("
    "plates[key[0]], key[1], seating=seating, factor=6)",
    "FORCES = (80.0, 350.0)  # N, the flattening runs and the ramps to 350 N": "FORCES = (80.0,)",
}
#: The first snippet of the foam's page that reads the raw scans
ALSI_FOAM_STOP = "af.fetch_scans(DATA, name)"
#: The snippets of the case of the deposited walls that read the scan of a coupon run with
#: ``MORPHOGEN_DED_COUPONS``, the folder to fetch it into; the others need no data
DED_WALLS_STOP = "dc.fetch(DATA, COUPON)"
#: The first snippet of the fatigue case that fetches the coupons of FatigueData-AM2022
FATIGUE_STOP = "ac.fetch(DATA)"


def _blocks(page: Path) -> list[str]:
    """The Python snippets of a page, in their order."""
    text = page.read_text(encoding="utf-8")
    return re.findall(r"^```python\n(.*?)^```$", text, flags=re.M | re.S)


def _smaller(code: str, sizes: dict) -> str:
    pattern = "|".join(re.escape(k) for k in sizes)
    return re.sub(pattern, lambda m: sizes[m.group(0)], code)


def _run(
    page: Path, tmp_path, monkeypatch, more: dict | None = None, until: str | None = None
) -> dict:
    """The snippets of a page run in a session, at the smaller sizes (and the replacements
    ``more``), up to the first that holds ``until`` if given: its namespace."""
    monkeypatch.chdir(tmp_path)
    namespace: dict = {"__name__": page.stem}
    sizes = {**PAGES[page], **(more or {})}
    for block in _blocks(page):
        if until is not None and until in block:
            break
        exec(compile(_smaller(block, sizes), str(page), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("page", list(PAGES), ids=lambda p: p.stem)
def test_the_sizes_replaced_are_in_the_page(page):
    code = "\n".join(_blocks(page))
    for text in [*PAGES[page], *(ALSI_FOAM_SCANS if page == ALSI_FOAM else ())]:
        assert code.count(text) == 1, text
    if page == ALSI_FOAM:
        assert sum(ALSI_FOAM_STOP in block for block in _blocks(page)) == 1
    if page == DED_WALLS:
        assert sum(DED_WALLS_STOP in block for block in _blocks(page)) == 1
    if page == FATIGUE:
        assert sum(FATIGUE_STOP in block for block in _blocks(page)) == 1


@pytest.mark.slow
def test_learned_paths_case_snippets(tmp_path, monkeypatch):
    """The learned laws on the loading paths of Wu et al. (2020), a few of them and short
    trainings: the network of the paper has the errors that the page gives on the whole
    test sets; the laws train, are read back from their files and leave their start as it
    was; no test path leaves a domain drawn from thirty walks by much; the figures are
    there. Skipped when Zenodo cannot be reached (a record that it no longer has fails)."""
    import urllib.error

    from morphogen.validation import composite_paths as cp

    try:
        cp.fetch_composite_paths(tmp_path / "composite_paths", paths=50)
    except urllib.error.HTTPError as error:
        if error.code in (404, 410):
            raise
        pytest.skip(f"Zenodo cannot be reached: {error}")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        pytest.skip(f"Zenodo cannot be reached: {error}")
    ns = _run(LEARNED_PATHS, tmp_path, monkeypatch)
    results = ns["results"]
    for name, value in (("random", 9.42e-6), ("cyclic", 4.21e-5), ("monotonic", 5.82e-6)):
        assert results["published"][f"test, {name}"][0] == pytest.approx(value, rel=5e-3), name
    laws = ns["laws"]
    assert set(results) == {"published", *laws}
    for law in laws.values():
        assert law.ready and law.metadata["cpu_s"] > 0.0
    start, longer = laws["recurrent, 30"].params, laws["recurrent, longer"].params
    assert any(np.any(start[k] != longer[k]) for k in start)
    assert ns["band"].n == 10 and np.all(np.isfinite(ns["band"].halfwidths))
    assert 0.0 < ns["count"] < 31.0  # the thirty paths of the training, and the training
    for name in ("learned_paths_curve.png", "learned_paths_cyclic.png"):
        assert (tmp_path / name).is_file(), name


def test_the_figures_of_the_case_studies_are_there():
    """Every figure that a case study shows is in docs/_static/cases, saved by a snippet of
    its page, and no other is; the index of the case studies shows and lists them all."""
    folder = DOCS / "_static" / "cases"
    shown = set()
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        names = re.findall(r"_static/cases/([\w.-]+\.png)", text)
        saved = set(re.findall(r'savefig\(\s*"([\w.-]+\.png)"', text))
        assert names, page.name
        for name in names:
            path = folder / name
            assert path.is_file(), f"{path}: python docs/tutorials/make_figures.py {page.stem}"
            assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size < 400_000
            assert name in saved, f"{page.name}: no snippet saves {name}"
        shown.update(names)
    assert {p.name for p in folder.glob("*.png")} == shown
    index = (DOCS / "cases.md").read_text(encoding="utf-8")
    for page in PAGES:
        assert f"({page.name})" in index and f"\n{page.stem}\n" in index, page.name
    assert set(re.findall(r"_static/cases/([\w.-]+\.png)", index)) <= shown


@pytest.mark.slow
def test_implant_case_snippets(tmp_path, monkeypatch):
    """The sizing of the implant: the perfect cells are stiffer and stronger than their
    specimens; the cubic cell along its axis is the lighter and the stronger at the
    modulus asked, and the softer off its axis, where the diamond is the stiffer."""
    ns = _run(IMPLANT, tmp_path, monkeypatch)
    for kind, (modulus, strength) in ns["knockdown"].items():
        assert 0.1 < modulus < 1.0 and 0.3 < strength < 1.2, kind
    cubic, diamond = ns["design"]["cubic"], ns["design"]["diamond"]
    assert 0.1 < cubic["density"] < diamond["density"] < 0.4
    assert cubic["strength"] > 0.0 and diamond["strength"] > 0.0
    axis, diagonal = np.array([0.0, 0, 1]), np.array([1.0, 1, 1])
    assert cubic["tensor"].young(diagonal) < 0.5 * cubic["tensor"].young(axis)
    assert diamond["tensor"].young(diagonal) > diamond["tensor"].young(axis)
    assert cubic["pore"] > diamond["pore"] > 0.3 and cubic["permeability"] > 0.0
    for name in ("implant_specimens.png", "implant_anisotropy.png", "implant_design.png"):
        assert (tmp_path / name).is_file(), name


@pytest.mark.slow
def test_fatigue_case_snippets(tmp_path, monkeypatch):
    """The fatigue of the lattices: by tension the cubic lattice lasts several times longer
    than the cells that bend, by the readings of shear it does not; the rhombic
    dodecahedron is the calibration of every reading. Against the coupons of
    FatigueData-AM2022 (fetched from figshare; without the network the test stops before
    them and is skipped there): 138 tests of ten studies, the struts below the median coupon
    by every reading, the median coupon predicting the cells that bend above the calibrated
    endurance and the cubic one several times longer by tension."""
    import urllib.error

    from morphogen.validation import am_coupons as ac

    unreachable = ""
    try:
        ac.fetch(tmp_path / "am_coupons")  # where the page fetches it, run in tmp_path
    except urllib.error.HTTPError as error:
        if error.code in (404, 410):
            raise
        unreachable = str(error)
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        unreachable = str(error)
    ns = _run(FATIGUE, tmp_path, monkeypatch, until=FATIGUE_STOP if unreachable else None)
    predicted = ns["predicted"]
    for name in ns["readings"]:
        assert predicted["rhombic_dodecahedron", name] == pytest.approx(0.12)
    assert predicted["cubic", "tension"] > 2.0 * predicted["diamond", "tension"]
    assert predicted["cubic", "Crossland"] < 0.5 * predicted["cubic", "tension"]
    for name in ("fatigue_tension.png", "fatigue_endurance.png"):
        assert (tmp_path / name).is_file(), name
    if unreachable:
        pytest.skip(f"figshare cannot be reached: {unreachable}")
    pooled, struts, coupons = ns["pooled"], ns["struts"], ns["from_coupons"]
    assert len(ns["coupons"]) == 138 and len(ns["rows"]) == 11  # ten studies and the pool
    assert pooled.median == pytest.approx(228.8, abs=0.5)
    assert pooled.characteristic == pytest.approx(108.1, abs=0.5)
    for name in ns["readings"]:
        assert struts[name] < pooled.median
        assert coupons["rhombic_dodecahedron", name][0] > predicted["rhombic_dodecahedron", name]
        assert coupons["diamond", name][0] > predicted["diamond", name]
    assert coupons["cubic", "tension"][0] > 2.0 * coupons["diamond", "tension"][0]
    assert (tmp_path / "fatigue_coupons.png").is_file()


@pytest.mark.slow
def test_lattices_case_snippets(tmp_path, monkeypatch):
    """The scaling laws of lattices: twelve struts per node for the octet truss, the
    modulus rho Es / 9 and the slope 1 of its frame, the slope 2 of the Kelvin cell, its
    first yield at rho σys / 3 and its buckling near 0.06 rho² Es."""
    ns = _run(LATTICES, tmp_path, monkeypatch)
    octet, kelvin = ns["frames"]["octet"], ns["frames"]["kelvin"]
    assert octet[0, 1] / octet[0, 0] == pytest.approx(1.0 / 9.0, rel=0.02)
    slope = np.polyfit(np.log(octet[:3, 0]), np.log(octet[:3, 1]), 1)[0]
    assert slope == pytest.approx(1.0, abs=0.05)
    slope = np.polyfit(np.log(kelvin[:3, 0]), np.log(kelvin[:3, 1]), 1)[0]
    assert slope == pytest.approx(2.0, abs=0.1)
    assert ns["first_yield"] / ns["rho"] == pytest.approx(1.0 / 3.0, rel=0.03)
    assert ns["buckling"] / ns["rho"] ** 2 == pytest.approx(0.06, rel=0.05)
    assert all(value > 0.0 for value in ns["strength"].values())
    for name in ("lattices_frames.png", "lattices_strength.png"):
        assert (tmp_path / name).is_file(), name


@pytest.mark.slow
def test_packings_case_snippets(tmp_path, monkeypatch):
    """The permeability of packings: the drag grows with the fraction of the spheres and
    stays within the fits of the literature, even on coarse voxels."""
    ns = _run(PACKINGS, tmp_path, monkeypatch)
    drags = ns["drags"]
    assert drags[0.5].mean() > 2.0 * drags[0.3].mean()
    for phi, values in drags.items():
        reference = ns["van_der_hoef"](phi)
        assert 0.5 * reference < values.mean() < 2.0 * reference, phi
    for name in ("packings_section.png", "packings_drag.png"):
        assert (tmp_path / name).is_file(), name


@pytest.mark.slow
def test_mortar_case_snippets(tmp_path, monkeypatch):
    """The six beams of mortar: the prism of EN 196-1 bends to a nominal stress well above
    the tensile strength that it is computed with; the beam computed with the prisms'
    strength read as flexural falls far below the measured peaks, and above them with it
    read as tensile; the comparison of V&V 20 has all its parts, the numerical one from the
    grids, the steps and the tolerance."""
    ns = _run(MORTAR, tmp_path, monkeypatch)
    assert 1.5 < ns["STRENGTH"] / ns["tensile"] < 3.5
    assert ns["E_BEAMS"] > 1.4 * ns["E_PRISMS"]
    peak = {name: curve[1].max() for name, curve in ns["curves"].items()}
    measured = ns["peaks"].mean()
    assert peak["the prisms as measured"] < 0.8 * measured
    assert peak["the modulus of the beams"] > 0.9 * measured
    assert peak["the same, linear softening"] > peak["the modulus of the beams"]
    out = ns["comparison"].to_dict()
    assert out["u_D"] == pytest.approx(ns["peaks"].std(ddof=1) / np.sqrt(6))
    assert out["u_val"] >= max(out["u_num"], out["u_input"], out["u_D"]) > 0.0
    assert set(ns["numerics"]) == {"grids", "steps", "tolerance"}
    assert out["u_num"] == pytest.approx(np.sqrt(sum(v**2 for v in ns["numerics"].values())))
    assert abs(ns["moves"]["steps"]) < 0.05 * ns["base"]  # the steps halved move the peak little
    for name in ("mortar_curves.png", "mortar_validation.png"):
        assert (tmp_path / name).is_file(), name


@pytest.mark.slow
def test_mixed_mode_case_snippets(tmp_path, monkeypatch):
    """The mixed-mode tests of mortar driven by their measured edges, at a few steps: the
    elastic pre-tests read a modulus near that of the benchmark, the two tests run through,
    the comparison of V&V 20 of each has all its parts, the numerical one from the grids, the
    steps and the tolerance, the data one the uncertainty of the load cell; the three more
    tests are compared at their measured peaks in the same terms."""
    ns = _run(MIXED_MODE, tmp_path, monkeypatch)
    assert 15.0 < ns["together"] < 35.0 and len(ns["moduli"]) == 4
    for images, forces, result, steps in ns["curves"].values():
        assert forces.shape == (len(images) + 1, 3) and np.all(np.isfinite(forces))
        assert set(result.snapshots) == set(steps) and result.damage[-1] > 0.0
    assert ns["measured"][1] == pytest.approx(4.0838) and ns["measured"][2] == pytest.approx(4.1827)
    for _grids, _convergence, numerics, effects, comparison in ns["results"].values():
        out = comparison.to_dict()
        assert set(numerics) == {"grids", "steps", "tolerance"}
        assert set(effects) == {"f_t", "G_F", "E", "faces"}
        assert out["u_D"] == pytest.approx(0.08)
        assert out["u_val"] >= max(out["u_num"], out["u_input"], out["u_D"]) > 0.0
    peaks = {3: 6.8439, 4: 4.4918, 5: 5.6009}
    assert set(ns["checks"]) == set(ns["later"]) == set(peaks)
    for number, (numerics, effects, comparison) in ns["checks"].items():
        out = comparison.to_dict()
        assert set(numerics) == {"grid", "tolerance"}
        assert set(effects) == {"f_t", "G_F", "E", "faces"} and effects["E"] > 0.0
        assert out["measured"] == pytest.approx(peaks[number])
        images, forces, result, steps = ns["later"][number]
        assert forces.shape[0] == len(images) + 1 and np.all(np.isfinite(forces))
        assert set(result.snapshots) == set(steps)
    assert set(ns["asked"]) == set(ns["errors"]) == {1, 2, 3, 4, 5}
    for name in ("loading", "forces", "cracks", "validation", "more"):
        assert (tmp_path / f"mixed_mode_{name}.png").is_file(), name


def test_polyurethane_case_snippets(tmp_path, monkeypatch):
    """The polyurethane adhesive: every law fits the curves it was fitted to as well as a
    held-out coupon, within a point; held out by rate, the cubic law of Yeoh misses the fast
    curves beyond the range of the slow ones by far more than within it; the laws that fit
    best lose their stability within the strains of the tests, and that of the virtual
    fields method near 30 %, as the paper says; the neo-Hookean solid stays stable."""
    ns = _run(POLYURETHANE, tmp_path, monkeypatch)
    scores = ns["scores"]
    for name, law in ns["fitted"].items():
        on_all = ns["error"](law, ns["curves"])
        assert abs(scores[name]["one coupon held out"] - on_all) < 0.01, name
    assert scores["Yeoh"]["beyond"] > 5.0 * scores["Yeoh"]["within"]
    assert scores["Mooney-Rivlin"]["one coupon held out"] < 0.06
    assert scores["neo-Hookean"]["one coupon held out"] > 0.1
    stretch, nominal = ns["STRETCH"], ns["nominal"]
    virtual = ns["stable_range"](stretch, nominal(ns["virtual"], stretch))
    assert virtual == pytest.approx(1.298, abs=0.01)
    assert ns["stable_range"](stretch, nominal(ns["fitted"]["Mooney-Rivlin"], stretch)) < 1.6
    assert ns["stable_range"](stretch, nominal(ns["fitted"]["neo-Hookean"], stretch)) == 2.0
    assert (tmp_path / "polyurethane_holdout.png").is_file()


def test_printed_polycarbonate_case_snippets(tmp_path, monkeypatch):
    """The printed polycarbonate: the scan of the beads makes their pores as small as those of
    the paper; with the polymer of the test along the beads, 45 and 90 degrees are within the
    validation uncertainty, and the moulded polymer misses 0 degrees by more than three; the
    heights bonded that the two tests ask for overlap around that of the porosity."""
    ns = _run(PRINTED_PC, tmp_path, monkeypatch)
    assert 1000 * ns["width"] == pytest.approx(52, abs=1) and ns["count"] > 300
    assert 1000 * ns["height"] == pytest.approx(52, abs=1)
    assert ns["closed"][90] > 1.15 * ns["opened"][90]
    results = ns["results"]
    assert set(results["printed"]) == {45, 90}
    for item in results["printed"].values():
        assert abs(item.error) < item.uncertainty
    assert results["moulded"][0].error > 3.0 * results["moulded"][0].uncertainty
    low = max(bond[0] for bond in ns["bonds"].values())
    high = min(bond[2] for bond in ns["bonds"].values())
    assert low < ns["section"].bonded < high
    for name in ("pores", "moduli"):
        assert (tmp_path / f"printed_pc_{name}.png").is_file(), name


def test_printed_concrete_case_snippets(tmp_path, monkeypatch):
    """The printed concrete: from three-point bending, four-point bending is predicted a tenth too
    strong, cast and across the layers alike, and its interfaces rank the mixes; splitting is too
    strong everywhere, less so across the layers; the pores that the density gives do not explain
    the loss of stiffness; the bias on four-point bending does not go with the assumptions."""
    ns = _run(PRINTED_CONCRETE, tmp_path, monkeypatch)
    assert len(ns["identified"]) == 31 and len(ns["part"]) == 28
    bias = {k: ns["pc"].bias(v.values())[0] for k, v in ns["results"].items()}
    assert bias["bending4", "CAST"] == pytest.approx(1.13, abs=0.02)
    assert bias["bending4", "U.W"] == pytest.approx(1.10, abs=0.02)
    assert bias["bending3", "V.U"] == pytest.approx(0.98, abs=0.01)
    assert bias["splitting", "CAST"] == pytest.approx(1.42, abs=0.1)
    assert bias["splitting", "W/U"] == pytest.approx(1.30, abs=0.1)
    assert min(bias["splitting", c] for c in ("V/W", "U/V")) > bias["splitting", "CAST"]
    results = ns["results"]["bending4", "U.W"].values()
    assert sum(c.consistent() for c in results) < len(results) / 2
    along, across = ns["pc"].porous_moduli(ns["lost"])["gaps"]
    assert 0.97 < across < along < 1.0
    assert np.median(ns["ratios"](ns["modulus"]["W"], ns["modulus"]["CAST"])) < 0.9
    assert ns["four"] == pytest.approx(1.13, abs=0.01)
    for name in ("predictions", "interfaces"):
        assert (tmp_path / f"printed_concrete_{name}.png").is_file(), name


def test_drop_tower_case_snippets(tmp_path, monkeypatch):
    """The striker on the printed lattice: the peaks a little above the tests at every speed, their
    growth with the speed that of the tests and not that of the stiffness alone, the errors
    within twice the validation uncertainty, most of it that of the thickness of the ribs."""
    ns = _run(DROP_TOWER, tmp_path, monkeypatch)
    tests = np.array([test["peak"] for test in ns["dt"].TESTS.values()])
    peaks = np.array([drop.peak_force for drop in ns["drops"].values()])
    quick = np.array([drop.peak_force for drop in ns["quick"].values()])
    assert np.all((peaks / tests > 1.1) & (peaks / tests < 1.35))
    assert peaks[2] / peaks[0] == pytest.approx(tests[2] / tests[0], rel=0.1)
    assert quick[2] / quick[0] > 1.4 * tests[2] / tests[0]
    thin, thick = (np.array(list(ns["other"][t].values())) for t in (0.30, 0.40))
    assert np.all(thin < tests) and np.all(thick > 1.5 * tests)
    assert abs(peaks[2] - tests[2]) < 2 * ns["uncertainty"]
    assert (tmp_path / "drop_tower_impacts.png").is_file()


def test_printed_auxetics_case_snippets(tmp_path, monkeypatch):
    """The printed bow-tie cells: the ratios of the cells of 30 and 40 mm follow from the drawing
    and the marks, those of 20 mm are too small; in five rows the plain cells have the ratio between
    marks and the reinforced ones that over a period; the filament lies where it is shown."""
    ns = _run(PRINTED_AUXETICS, tmp_path, monkeypatch)
    ratios = ns["ratios"]
    held = {w: sum(c.consistent() for (cell, _), c in ratios.items() if cell[0] == w)
            for w in (20.0, 30.0, 40.0)}  # fmt: skip
    assert held[30.0] + held[40.0] >= 10 and held[20.0] <= 4
    small = [c.error for (cell, _), c in ratios.items() if cell[0] == 20.0]
    assert min(small) > 0.04
    rows = ns["rows"]
    for cell, between, period in (((30.0, 70.0), -0.10, -0.21), ((40.0, 80.0), -0.04, -0.09)):
        assert rows[cell, "plain"] == pytest.approx((between, period), abs=0.01)
    assert ns["moduli"].std(ddof=1) < 0.12 * ns["moduli"].mean()
    over = {
        name: np.mean([ns["stiffness"][name, c] / ns["tests"][c, "continuous"].stiffness[0]
                       for c in ns["CELLS"]])
        for name in ("as shown", "wide")
    }  # fmt: skip
    assert over["as shown"] == pytest.approx(1.17, abs=0.05)
    assert over["wide"] > 1.5
    for name in ("ratios", "rows"):
        assert (tmp_path / f"printed_auxetics_{name}.png").is_file(), name


def test_wing_box_case_snippets(tmp_path, monkeypatch):
    """The tailored wing box: the measured parts as the report's tables give them; the
    section of morphoGen the report's closed-form box within a few per cent; with the shear
    modulus of the report's text and brackets that fill the flanges, the beam bends and twists
    as the box did under the force at the middle of the chord, while under the torque the
    box twists ten times as much as any beam; with the modulus of Table 3-1, no bracket lifts
    the neutral axis as the gauges say; read in the axes of its plies, the box breaks a ply
    far above the 231 lb at which its bracket came off."""
    ns = _run(WING_BOX, tmp_path, monkeypatch)
    test = ns["test"][100]
    assert test["bending"] == pytest.approx(0.1175) and test["torsion"] == pytest.approx(0.01415)
    assert test["coupled twist"] == pytest.approx(-0.00265)
    s, closed = ns["beam"]["text"]["stiffness"], ns["closed"]
    assert s[1, 1] / closed["C44"] == pytest.approx(1.0, abs=0.03)
    assert s[1, 2] / closed["C45"] == pytest.approx(1.0, abs=0.03)
    assert s[2, 2] / closed["C55"] == pytest.approx(1.0, abs=0.04)
    best = ns["response"](ns["best"])[100]
    assert best["bending"] == pytest.approx(test["bending"], rel=0.1)
    assert best["coupled twist"] == pytest.approx(test["coupled twist"], rel=0.2)
    assert best["coupled bending"] == pytest.approx(test["coupled bending"], rel=0.15)
    for parts in (best, ns["bare"]["text"][100], ns["code"][100]):
        assert parts["torsion"] < 0.15 * test["torsion"]
    assert ns["shells"][100]["torsion"] == pytest.approx(test["torsion"], rel=0.05)
    assert ns["braced"]["table", 0.975][2].tension_centre()[1] < 0.1
    assert 0.12 < ns["braced"]["text", 0.975][2].tension_centre()[1] < 0.2
    assert 100 * ns["ratios"].min() > 2 * 231.0
    assert 100 * ns["held"].load_factor > 2 * 231.0
    for name in ("wing_box_section.png", "wing_box_response.png"):
        assert (tmp_path / name).is_file(), name


@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get("MORPHOGEN_ALSI_FOAM"),
    reason="MORPHOGEN_ALSI_FOAM: a folder to fetch the data of the AlSi10Mg foam into (73 MB; "
    "and its raw scans with MORPHOGEN_ALSI_FOAM_SCANS, 12 GB)",
)
def test_alsi_foam_case_snippets(tmp_path, monkeypatch):
    """The AlSi10Mg foam, on blocks of its specimens and coarse voxels: the record read (the
    paper's walls, the moduli of the ramps as its Table 9 gives them, their means as its
    Table 10, the paper's homogenization), the specimens' moduli between platens positive and
    smaller on finer voxels, the comparison and its figures."""
    folder = os.environ["MORPHOGEN_ALSI_FOAM"]
    scans = bool(os.environ.get("MORPHOGEN_ALSI_FOAM_SCANS"))
    more = {'DATA = "alsi_foam"': f"DATA = {folder!r}", **(ALSI_FOAM_SCANS if scans else {})}
    ns = _run(ALSI_FOAM, tmp_path, monkeypatch, more, until=None if scans else ALSI_FOAM_STOP)
    assert ns["ES"] == pytest.approx(64.74e3)
    paper = ns["af"].PAPER["measured"]
    for test in ns["tests"]:
        ratio = test.modulus() / (1e3 * paper[test.specimen, test.axis, int(test.peak)])
        if (test.specimen, test.axis, test.peak) != ("B", "x", 350.0):
            assert ratio == pytest.approx(1.0, abs=0.03), (test.specimen, test.axis, test.peak)
    assert ns["measured"]["A", "x"] == pytest.approx(6612.5, abs=1.0)  # the mean of two ramps
    assert ns["measured"]["B", "y"] == pytest.approx(9481.0, abs=1.0)  # to 80 N only
    assert ns["authors"]["A"][0] == pytest.approx(5.34)
    for values in ns["computed"].values():
        assert all(0.0 < value < 1.0 for value in values)
    assert ns["resolution"][1] < ns["resolution"][4] and 0.0 < ns["FINE"] < 1.0
    assert len(ns["rows"]) == 6
    for name in ("sections", "tests", "moduli"):
        assert (tmp_path / f"alsi_foam_{name}.png").is_file(), name
    if scans:  # the whole plate of B, isotropic between bonded platens, and its seatings
        x, y = ns["whole"]["B"]
        assert 0.85 < x.modulus / y.modulus < 1.15 and 0.85 < x.face["+z"] / y.face["+z"] < 1.15
        assert all(math.isfinite(test.face["+z"]) for test in ns["seated"].values())
        tests, bonded, low, high = ns["ratios"]["B"]
        assert 0.85 < bonded < 1.15
        assert tests == pytest.approx(7171.0 / 9481.0, rel=1e-3) and 0.0 < low <= high
        assert (tmp_path / "alsi_foam_anisotropy.png").is_file()


@pytest.mark.slow
def test_electrodes_case_snippets(tmp_path, monkeypatch):
    """The electrodes, on the central cubes of 64 voxels of four of them: the factors of the
    pores and the carbon and binder exceed 1, and those of the pores alone exceed them; the
    graphite is more anisotropic than the NMC; the factor falls as the carbon and binder
    let the ions through; the comparisons of V&V 20 have all their parts. Skipped when the
    library cannot be reached (a file that it no longer has fails)."""
    import urllib.error

    pytest.importorskip("tifffile")
    from morphogen.validation import battery_electrodes as be

    try:
        be.fetch(FOUR, tmp_path / "nlr_electrodes")
    except urllib.error.HTTPError as error:
        if error.code in (404, 410):
            raise
        pytest.skip(f"the library of NLR cannot be reached: {error}")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        pytest.skip(f"the library of NLR cannot be reached: {error}")
    ns = _run(ELECTRODES, tmp_path, monkeypatch)
    skeleton, pores = ns["skeleton"], ns["pores"]
    for name in FOUR:
        assert 1.0 < skeleton[name][0] < np.inf, name
        for omega in be.OMEGAS:
            assert pores[name, omega][0] > skeleton[name][0], (name, omega)
    anisotropy = ns["anisotropy"]
    assert (
        anisotropy["6-CAL"] > anisotropy["1-CAL"] and anisotropy["6-UNCAL"] > anisotropy["1-UNCAL"]
    )
    for name, taus in ns["conducting"].items():
        assert np.all(np.diff(taus) < 0.0), name
    assert set(ns["laws"]) == {(m, label) for m in ("NMC", "graphite")
                               for label in ("pores and binder", "pores, ω 0.01",
                                             "pores, ω 0.99")}  # fmt: skip
    assert set(ns["comparisons"]) == set(FOUR)
    for comparison in ns["comparisons"].values():
        out = comparison.to_dict()
        assert out["u_val"] >= max(out["u_num"], out["u_input"], out["u_D"]) > 0.0
    for name in ("electrodes_sections.png", "electrodes_tortuosity.png"):
        assert (tmp_path / name).is_file(), name


@pytest.mark.slow
def test_ded_walls_case_snippets(tmp_path, monkeypatch):
    """The walls built by laser, one cracked wall solved on coarse voxels: six coupons of
    thirteen cracked, each far denser than any other, their cracks leaning where the travel is
    always the same; most of them inside; the stiffness lost along the wall, more with the tips
    of the cracks and more still through the wall, hardly any up it; the walls thicker than
    drawn and their relief worth a few per cent; the thermocouples outside of the loop; the
    plate of the coupons predicted from one. With ``MORPHOGEN_DED_COUPONS``, a folder for
    0.4 GB, a coupon from its raw scan too: the map shipped, again."""
    folder = os.environ.get("MORPHOGEN_DED_COUPONS")
    more = {'DATA = "ded_coupons"': f"DATA = {folder!r}"} if folder else None
    ns = _run(DED_WALLS, tmp_path, monkeypatch, more, until=None if folder else DED_WALLS_STOP)
    dc, maps = ns["dc"], ns["maps"]
    cracked = {n for n, c in dc.COUPONS.items() if c.cracked}
    assert cracked == {7, 8, 10, 11, 12, 13} and all(a not in cracked for a, _ in dc.TWINS)
    densest = max(m.density for n, m in maps.items() if n not in cracked)
    lean = {}
    for n in cracked:
        assert maps[n].density > 5 * densest and len(maps[n]) > 5 * dc.MEASURED[n]["false"], n
        lean[n] = np.average(maps[n].angles, weights=maps[n].lengths)
        limits, thickness = dc.crack_depths(n)
        assert np.median(np.diff(limits, axis=1)) < 2 / 3 * thickness, n
        through = (limits[:, 0] <= -thickness / 2 + 0.15) & (limits[:, 1] >= thickness / 2 - 0.15)
        assert through.mean() < 0.1, n
        assert dc.COUPONS[n].alternate == (abs(lean[n]) < 2.0) and lean[n] > -1.0, n
    seen, whole = ns["cost"][10, 1.0], ns["cost"][10, 1.24]
    assert 0.7 < seen["young_along"] < 0.9 and whole["young_along"] < seen["young_along"] - 0.05
    assert ns["sheet"]["young_along"] < seen["young_along"] - 0.05
    assert min(seen["young_up"], whole["young_up"]) > 0.95
    assert 1.3 < min(ns["thick"]) / 2.0 and max(ns["thick"]) / 2.0 < 1.6
    closed = ns["closed"]
    assert np.all(ns["even"] < closed["mean"]) and np.all(ns["even"] > 0.93 * closed["mean"])
    for n in dc.LOGS:
        fit = ns["fits"][n, "outside"]
        assert 9.0 < fit.thickness < 14.0, n
        away = fit.distances(ns["first"][n]["path"][:, 1:3])
        assert np.all((away > 2.0) & (away < 9.0)), n
    assert 300 < ns["capacity"] < 600 and 2.0 < ns["loss"] < 4.5
    for n, most in ((4, 5.0), (5, 10.0), (10, 10.0), (11, 30.0)):
        _, read, wall = ns["plate"](n, ns["capacity"], ns["loss"])
        assert np.sqrt(np.mean((wall.plate - read)[3:] ** 2)) < most, n
    for name in ("maps", "sensors", "plate", *(["sheet"] if folder else [])):
        assert (tmp_path / f"ded_walls_{name}.png").is_file(), name
    if folder:
        assert ns["same"] < 0.05
        profile = ns["profile"]  # rounded, not a slot
        assert np.all(np.diff(profile) < 0.02) and profile[-1] < 0.8 * profile[0]


def test_waam_walls_case_snippets(tmp_path, monkeypatch):
    """The welded walls, the hardness of three of them: the temperatures of the walls with a
    dwell predicted from one of them, those of the two others missed; the hardness missed by
    the published laws (farther than the scatter of the indents), nearer with one grain
    fitted, and nearer still by the copy of another wall."""
    ns = _run(WAAM_WALLS, tmp_path, monkeypatch)
    assert ns["efficiency"] == pytest.approx(0.724, abs=0.01)
    assert ns["support"] == pytest.approx(23.05, abs=1.0)
    for name, errors in ns["errors"].items():
        if name.endswith("_0"):
            assert 40.0 < errors["interpass"] < 55.0, name
        else:
            assert errors["interpass"] < 16.0, name
    assert 0.65 < ns["p"][0] < 0.80 and max(ns["e"]) < 20.0  # calibrated on another wall
    ww, steels, copied = ns["ww"], ns["steels"], ns["steels"]["M1_60"]
    assert ns["GRAIN"] == 10
    for name, wall in steels.items():
        scatter = wall.hardness[wall.heights > 0].std()
        assert ww.hardness_error(wall, *ns["free"][name][:2])[0] > 1.5 * scatter, name
        heights, _, parts = ns["fitted"][name, 10]
        middle = abs(heights - 0.5 * wall.height) < 0.1 * wall.height
        assert (parts["ferrite"] + parts["pearlite"])[middle].mean() > 0.8, name
        assert parts["bainite"][heights < 4.0].mean() > 0.4, name
        if name != "M1_60":
            copy = ww.hardness_error(wall, *ww.transferred_profile(copied))[0]
            assert copy < ns["rms"][name, 10], name
    for name in ("waam_walls_interpass.png", "waam_walls_hardness.png", "waam_walls_shape.png"):
        assert (tmp_path / name).is_file(), name


def test_pa12_lattices_case_snippets(tmp_path, monkeypatch):
    """The lattices of sintered polyamide: the moduli of the cells fall fourfold from the
    largest to the smallest, the largest that of its design; the as-built struts have the
    diameters of the tomographies; the strengths of the struts fall with their diameter, those
    of the thickest upright ones near the bulk law; the skin of the oblique struts gives the
    moduli of the cells within a fifth of the design's; the lattices keep more than their
    cells."""
    ns = _run(PA12_LATTICES, tmp_path, monkeypatch)
    cells, struts = ns["cells"], ns["struts"]
    assert cells[5.0] / cells[0.5] == pytest.approx(4.0, abs=0.1)
    assert ns["design"] == pytest.approx(85.15, rel=0.15)  # 4 voxels across a strut
    assert np.sqrt(np.mean(np.square(ns["gaps"]))) < 0.06
    assert all(0.8 < r < 1.0 for r in struts["V", 1.5].values())
    assert max(struts["T", 0.5].values()) < 0.25
    assert 0.04 < ns["depths"]["V"][0] < 0.08 < ns["depths"]["T"][0] < 0.16
    assert np.abs(ns["oblique"] - np.array(list(cells.values())) / 85.15).max() < 0.2
    assert ns["lattice"] == pytest.approx(47.95, rel=0.06)
    assert (tmp_path / "pa12_lattices_size.png").is_file()


def test_tensegrity_lattices_case_snippets(tmp_path, monkeypatch):
    """The graded lattices of tensegrity-inspired cells: the estimate by the mean strain right on
    the cell that stretches and far off on the one that bends; the joints of the thick cells
    wider; the soft layer computed near the paper's simulation and not in the tests; one spring
    for the two lattices pressed all over, whose struts would buckle too early in a resin as soft
    as their slope; the thicker cells better than the same resin spread."""
    ns = _run(TENSEGRITY_LATTICES, tmp_path, monkeypatch)
    factors = [ns["fits"][name].factor for name in ("regular", "rotated", "rotated_thickest")]
    assert 1.0 < factors[0] < 1.2 < factors[1] < factors[2] < 1.8
    k = ns["models"]
    soft = {model: v["soft_layer"] / v["regular"] - 1.0 for model, v in k.items()}
    gain = {model: v["concentric"] / v["rotated"] for model, v in k.items()}
    assert soft["measured"] == pytest.approx(-0.06, abs=0.01)
    assert all(-0.22 < v < -0.15 for model, v in soft.items() if model != "measured")
    assert gain["plain beams"] < 2.0 < gain["fitted joints"] < gain["measured"]
    regular, layer = ns["springs"]["regular"], ns["springs"]["soft_layer"]
    assert layer[1] < regular[0] < layer[0] < regular[2]
    peak = ns["tests"]["regular"]["peak"][0]
    assert ns["critical"] * k["measured"]["regular"] < 0.7 * peak
    assert ns["critical"] * k["fitted joints"]["regular"] > 1.2 * peak
    slope = ns["load"][1] / ns["shortening"][1]
    assert ns["after"] < 0.25 * slope and slope == pytest.approx(5295.0, rel=0.03)
    for name in ("rotated", "concentric"):  # the spring does not explain them
        assert ns["with_it"][name] > 2.0 * k["measured"][name]
    assert ns["made"]((ns["evenly"],))[1] / ns["base"] < 1.4 < gain["fitted joints"]
    assert ns["stress"] == pytest.approx(34.0, abs=2.0)
    within = ns["energy"][ns["within"]].sum() / ns["energy"].sum()
    assert within == pytest.approx(0.24, abs=0.02)
    assert (tmp_path / "tensegrity_lattices_tests.png").is_file()
