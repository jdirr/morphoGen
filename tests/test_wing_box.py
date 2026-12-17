"""The tailored wing box of Wijayratne (2004), NASA/CR-2004-212650
(morphogen.validation.wing_box): the record transcribed from the report and its consistency,
the report fetched and checked, its closed-form code run again to the digits of its tables,
the plies of the section turned in the axes of each wall (a cover alone against the ABD of
its laminate), the section of the box against the closed-form box, the brackets, and the
prismatic cantilever against the formulas of a homogeneous beam."""

from __future__ import annotations

import hashlib
import io
import math

import numpy as np
import pytest

from morphogen.homogenization.beam_sections import section_stiffness
from morphogen.validation import wing_box as wb


def test_the_record_holds_together():
    """The record: the report's sum and size; the layups symmetric, the lower cover the upper
    one with its angle plies negative; the means of the coupons those of Tables 2-1 and 2-3;
    the bending and the twist of Tables 5-5 and 5-7 those of the displacements of Table 5-1;
    the report's factor of safety of ply 14 its stress limit over its stress, the limit the
    transverse strength over sin^2 35 degrees."""
    assert len(wb.REPORT_SHA256) == 64 and int(wb.REPORT_SHA256, 16) > 0
    assert wb.REPORT_SIZE == 10254467 and wb.WING_BOX["rights"] == "GOV_PUBLIC_USE_PERMITTED"
    assert wb.REPORT_URL.endswith("20040200977.pdf")
    for name, layup in wb.LAYUPS.items():
        assert tuple(layup) == tuple(layup)[::-1], name
    assert len(wb.LAYUPS["upper"]) == 14 and len(wb.LAYUPS["web"]) == 4
    assert wb.LAYUPS["lower"] == tuple(a if a == 90 else -a for a in wb.LAYUPS["upper"])
    assert round(float(np.mean(wb.MATERIAL["E11_coupons"])), -5) == wb.MATERIAL["E11"]
    assert round(float(np.mean(wb.MATERIAL["E22_coupons"])), -4) == wb.MATERIAL["E22"]
    assert wb.MATERIAL["G12"] == {"text": 0.64e6, "table": 1.53e6}
    for load, tip in wb.TIP_DISPLACEMENTS.items():
        w = {dcdt: measured for dcdt, (_, measured) in tip.items()}
        row = wb.BEND_TWIST[load][100]
        bending, twist = row["bending"][2], row["twist"][2]
        assert (w[52] + w[57]) / 2 == pytest.approx(bending, abs=6e-4)
        assert (w[57] - w[52]) / 12 == pytest.approx(twist, abs=6e-5)
    for load in ("BTE", "BLE"):
        for force in (50, 80, 100):
            for part in ("bending", "twist"):
                assert len(wb.BEND_TWIST[load][force][part]) == 3
    assert set(wb.ROOT_STRAINS["BTE"]) == set(wb.ROOT_GAUGES)
    failure = wb.FAILURE
    factor = failure["stress_limit"] / failure["ply_stress"]
    assert factor == pytest.approx(failure["factor"], abs=6e-3)
    assert failure["predicted"][0] <= 100 * failure["factor"] <= failure["predicted"][1]
    yt = wb.STRENGTHS["Yt"] / math.sin(math.radians(35.0)) ** 2
    assert yt == pytest.approx(failure["stress_limit"], abs=1.0)
    assert wb.DCDT_CHORD == {52: 0.0, 53: 4.0, 55: 8.0, 57: 12.0}


def test_the_report_fetched_and_checked(tmp_path, monkeypatch):
    """The report downloaded once and checked against its SHA-256 sum: a file of the right
    sum kept without a download, one of a wrong sum refused and removed."""
    payload = b"%PDF-1.4 a stand-in of the report"
    monkeypatch.setattr(wb, "REPORT_SHA256", hashlib.sha256(payload).hexdigest())
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(wb.urllib.request, "urlopen", urlopen)
    path = wb.fetch_wing_box_report(tmp_path)
    assert path.read_bytes() == payload and asked == [wb.REPORT_URL]
    assert wb.fetch_wing_box_report(tmp_path) == path and len(asked) == 1
    monkeypatch.setattr(wb, "REPORT_SHA256", "0" * 64)
    with pytest.raises(OSError, match="SHA-256"):
        wb.fetch_wing_box_report(tmp_path)
    assert not path.exists()


def test_the_closed_form_code_gives_its_tables():
    """The report's code run again with the shear modulus of its text and code gives the
    columns of the code of Tables 5-5 and 5-7 at every load, to their digits; that of its
    Table 3-1 does not."""
    for load, offset in (("BTE", -6.0), ("BLE", 6.0)):
        for force, row in wb.BEND_TWIST[load].items():
            out = wb.closed_form(force, offset, g12="text")
            assert abs(out["bending"] - row["bending"][0]) <= 5e-4 + 1e-9, (load, force)
            assert abs(out["twist"] - row["twist"][0]) <= 5e-5 + 1e-9, (load, force)
    other = wb.closed_form(100.0, -6.0, g12="table")
    assert abs(other["bending"] - wb.BEND_TWIST["BTE"][100]["bending"][0]) > 0.03
    out = wb.closed_form(g12="text")
    k11, k12, k22 = out["K_upper"]
    assert out["K_lower"] == pytest.approx((k11, -k12, k22))
    assert out["C45"] < 0 and 0.3 < out["beta2"] < 0.5
    # the code's own formula: the bending stiffness of the covers about the middle
    assert out["C55"] == pytest.approx(12.0 * 2.27**2 / 4 * 2 * k11)


def test_the_plies_are_turned_in_the_axes_of_their_walls():
    """Each ply's axes (fibre, across it, normal) in those of the section (chord, height,
    axis): the 35 degree plies of the upper cover and the -35 degree plies of the lower one
    run the same way seen from above (the layup asymmetric about the box), the normals point
    out of the box, the bases are right-handed."""
    section = wb.box_section(1.0)
    det = np.linalg.det(section.axes)
    assert np.allclose(det, 1.0)
    assert np.allclose(np.einsum("eij,ekj->eik", section.axes, section.axes), np.eye(3), atol=1e-12)
    s, c = math.sin(math.radians(35.0)), math.cos(math.radians(35.0))
    for wall, angle, normal in (("upper", 35.0, (0, 1, 0)), ("lower", -35.0, (0, -1, 0))):
        mine = (section.wall == wall) & (section.angle == angle)
        assert mine.any()
        assert np.allclose(section.axes[mine][:, 0], (s, 0.0, c))
        assert np.allclose(section.axes[mine][:, 2], normal)
    for wall, normal in (("LE web", (1, 0, 0)), ("TE web", (-1, 0, 0))):
        assert np.allclose(section.axes[section.wall == wall][:, 2], normal)
    # the plies counted from the inner face: ply 14 of the lower cover on its outer face
    centres = section.mesh.nodes[section.mesh.elements[:, :3]].mean(axis=1)
    lower = section.wall == "lower"
    outer = lower & (section.ply == 13)
    assert centres[outer, 1].max() < centres[lower & (section.ply == 0), 1].min()
    assert set(np.unique(section.ply[lower])) == set(range(14))
    assert np.array_equal(np.unique(section.mesh.phase), [1])


@pytest.mark.parametrize("cover", ["upper", "lower"])
def test_a_cover_alone_is_its_laminate(cover):
    """A cover alone, a strip 14 in wide with free edges, against the ABD of its laminate
    (``Laminate``): it stretches as ``b / a11`` and bends in its plane as ``b^3 / (12 a11)``,
    bends across as ``b D11*`` and twists as ``4 b D66*`` (``D*`` with the curvature across
    the strip free) within its free edges, and couples its bending and its twist as
    ``-2 b D16*`` of the upper cover: the lower cover's normal and the sign of its angle plies
    both flipped, the coupling the same."""
    width = wb.GEOMETRY["width"]
    side = 1.0 if cover == "upper" else -1.0
    strip = wb.box_section(0.5, walls=(cover,))
    s = section_stiffness(strip.mesh, strip.materials(), reference=(0.0, side * 1.135))
    s = s["stiffness"]
    laminate = wb.laminate(cover)
    a = np.linalg.inv(laminate.A)
    d = laminate.D - np.outer(laminate.D[:, 1], laminate.D[1]) / laminate.D[1, 1]
    upper = wb.laminate("upper")
    d16 = (upper.D - np.outer(upper.D[:, 1], upper.D[1]) / upper.D[1, 1])[0, 2]
    assert s[0, 0] == pytest.approx(width / a[0, 0], rel=5e-4)
    assert s[3, 3] == pytest.approx(width**3 / 12 / a[0, 0], rel=2e-3)
    assert s[2, 2] == pytest.approx(width * d[0, 0], rel=6e-3)
    assert s[1, 1] == pytest.approx(4 * width * d[2, 2], rel=1.5e-2)
    assert s[1, 2] == pytest.approx(-2 * width * d16, rel=1.5e-2)
    assert laminate.D[0, 2] == pytest.approx(side * upper.D[0, 2])


@pytest.mark.parametrize("web, sign", [("LE web", 1.0), ("TE web", -1.0)])
def test_a_web_alone_is_its_laminate(web, sign):
    """A web alone, a strip across the height: its bending out of its plane is about the
    other axis of the section, its coupling with the twist ``2 b D16*`` signed by its
    normal."""
    height = wb.GEOMETRY["height"] - wb.GEOMETRY["cover_thickness"]
    strip = wb.box_section(0.25, walls=(web,))
    s = section_stiffness(strip.mesh, strip.materials(), reference=(sign * 6.0, 0.0))
    s = s["stiffness"]
    laminate = wb.laminate("web")
    a = np.linalg.inv(laminate.A)
    d = laminate.D - np.outer(laminate.D[:, 1], laminate.D[1]) / laminate.D[1, 1]
    assert s[0, 0] == pytest.approx(height / a[0, 0], rel=2e-3)
    assert s[2, 2] == pytest.approx(height**3 / 12 / a[0, 0], rel=5e-3)
    assert s[3, 3] == pytest.approx(height * d[0, 0], rel=5e-3)
    assert s[1, 3] == pytest.approx(sign * 2 * height * d[0, 2], rel=3e-2)


def test_the_section_is_the_closed_form_box():
    """The section of the box, coarse: its stiffnesses of torsion, coupling and bending those
    of the report's closed-form box within 3 %, its shear centre and tension centre at the
    middle of the box; the shear modulus of Table 3-1 stiffer and less coupled."""
    section = wb.box_section(1.0)
    closed = wb.closed_form(g12="text")
    out = section_stiffness(section.mesh, section.materials(), shear=True, reference=(0, 0))
    s = out["stiffness"]
    assert s[1, 1] == pytest.approx(closed["C44"], rel=0.03)
    assert s[1, 2] == pytest.approx(closed["C45"], rel=0.03)
    assert s[2, 2] == pytest.approx(closed["C55"], rel=0.03)
    assert np.abs(out["shear_centre"]).max() < 1e-3
    assert np.abs(out["tension_centre"]).max() < 1e-4
    table = section_stiffness(section.mesh, section.materials("table"), reference=(0, 0))
    t = table["stiffness"]
    beta = s[1, 2] ** 2 / (s[1, 1] * s[2, 2])
    assert t[2, 2] > 1.15 * s[2, 2] and t[1, 2] ** 2 / (t[1, 1] * t[2, 2]) < beta - 0.1
    # nu23 out of the plane: no effect on the walls in plane stress
    soft = section_stiffness(section.mesh, section.materials(nu23=0.3), reference=(0, 0))
    assert soft["stiffness"][[1, 1, 2], [1, 2, 2]] == pytest.approx(s[[1, 1, 2], [1, 2, 2]],
                                                                    rel=1e-3)  # fmt: skip


def test_the_brackets_lift_the_tension_centre():
    """Angle brackets outside the webs, aluminium at the top and the composite at the bottom,
    lift the tension centre and stiffen the bending; their legs stay within the flanges."""
    bare = wb.box_section(1.0)
    braced = wb.box_section(1.0, brackets=0.975)
    assert set(np.unique(braced.mesh.phase)) == {1, 2}
    assert np.isnan(braced.angle[braced.mesh.phase == 2]).all()
    assert {"upper LE bracket", "lower TE bracket"} <= set(braced.wall)
    lower = braced.wall == "lower LE bracket"
    assert set(np.unique(braced.angle[lower])) == {45.0, -45.0}
    materials = braced.materials()
    assert materials[2].young == pytest.approx(71.7e9 / 6894.757293168, rel=1e-9)
    out = section_stiffness(braced.mesh, materials, reference=(0, 0))
    base = section_stiffness(bare.mesh, bare.materials(), reference=(0, 0))
    assert 0.12 < out["tension_centre"][1] < 0.2
    assert out["stiffness"][2, 2] > 1.2 * base["stiffness"][2, 2]
    table = section_stiffness(braced.mesh, braced.materials("table"), reference=(0, 0))
    assert table["tension_centre"][1] < 0.1
    with pytest.raises(ValueError, match="flanges"):
        wb.box_section(1.0, brackets=1.0)
    with pytest.raises(ValueError, match="walls"):
        wb.box_section(1.0, walls=("rib",))


def test_the_cantilever_of_a_homogeneous_beam():
    """The prismatic cantilever of a diagonal stiffness under a force at a point of its
    section: the deflections of Timoshenko (bending and shear), the twist of the torque of
    the force about the axis, the slope carried beyond the force, the resultants at the
    root."""
    ea, ga2, ga3, gj, ei2, ei3 = 1e7, 2e5, 3e5, 4e6, 5e6, 6e6
    k = np.diag([ea, ga2, ga3, gj, ei2, ei3])
    f, length, offset = 100.0, 30.0, -2.0
    out = wb.cantilever(k, (0.0, 0.0, f), (offset, 1.0), station=length, at=length)
    assert out["displacement"][2] == pytest.approx(f * length**3 / (3 * ei2) + f * length / ga3)
    assert out["rotation"][0] == pytest.approx(offset * f * length / gj)
    assert out["rotation"][1] == pytest.approx(-f * length**2 / (2 * ei2))
    assert np.allclose(out["displacement"][:2], 0.0) and out["rotation"][2] == 0.0
    beyond = wb.cantilever(k, (0.0, 0.0, f), (offset, 1.0), station=length, at=length + 2.0)
    slope = f * length**2 / (2 * ei2)
    assert beyond["displacement"][2] == pytest.approx(out["displacement"][2] + 2.0 * slope)
    assert beyond["rotation"] == pytest.approx(out["rotation"])
    assert out["resultants"] == pytest.approx([0.0, 0.0, f, offset * f, -f * length, 0.0])
    side = wb.cantilever(k, (0.0, f, 0.0), (0.0, 0.0), station=length, at=length)
    assert side["displacement"][1] == pytest.approx(f * length**3 / (3 * ei3) + f * length / ga2)
    axial = wb.cantilever(k, (f, 0.0, 0.0), (0.0, 0.0), station=length, at=length)
    assert axial["displacement"][0] == pytest.approx(f * length / ea)
    assert wb.corner("BTE") == (-6.0, -1.178) and wb.corner("BLE")[0] == 6.0


def test_the_ply_and_the_laminates():
    """The ply of IM7/VR56-19 in psi with the strengths of Table 3-4 and the maximum stress;
    the laminates of the walls; held from narrowing and shearing or free, a cover first
    fails in its 90 degree plies near the transverse failure strain of the ply."""
    ply = wb.ply()
    assert ply.G12 == 0.64e6 and ply.Yt == 6000.0 and ply.criterion == "max_stress"
    assert ply.thickness == pytest.approx(0.086 / 14)
    assert wb.ply("table").G12 == 1.53e6 and wb.shear_modulus(1e6) == 1e6
    cover = wb.laminate("lower")
    assert cover.thickness == pytest.approx(0.086) and len(cover) == 14
    assert wb.laminate("web").thickness == pytest.approx(0.05)
    held = cover.first_ply_failure(N=tuple(cover.A[:, 0] * 1e-3))
    assert cover.layers[held.layer].angle == 90.0 and held.mode == "matrix tension"
    assert 3.5 < held.load_factor < 4.5  # about 4000 microstrain


def test_the_fields_of_the_section_are_those_of_its_triangles():
    """The local fields of the beam, averaged over the three tetrahedra of each triangle: under
    a bending moment the axial strain of each triangle is that of the theory of beams at its
    centre (``e + z k2 - y k3``, linear over the section); the stresses of the plies, turned
    to their axes, give back the axial stress."""
    section = wb.box_section(2.0, brackets=0.5)
    problem = section.problem(section.materials())
    moment = (0.0, 0.0, -1000.0, 0.0)
    fields = section.fields(problem, moment)
    e, _, k2, k3 = np.linalg.solve(problem.stiffness(), moment)
    centres = section.mesh.nodes[section.mesh.elements[:, :3]].mean(axis=1)
    beam = e + centres[:, 1] * k2 - centres[:, 0] * k3
    assert fields["strain"][:, 2] == pytest.approx(beam, rel=1e-6, abs=1e-12)
    composite = ~np.isnan(section.angle)
    assert np.isnan(fields["ply_stress"][~composite]).all()
    plies, axes = fields["ply_stress"][composite], section.axes[composite]
    # sigma_zz from the stresses of the ply in its axes: the normal of a ply lies in the
    # plane of the section, so that its components do not enter
    fibre, across = axes[:, 0, 2], axes[:, 1, 2]
    rebuilt = fibre**2 * plies[:, 0] + across**2 * plies[:, 1] + 2 * fibre * across * plies[:, 2]
    stress = fields["stress"][composite, 2]
    assert rebuilt == pytest.approx(stress, abs=1e-6 * np.abs(stress).max())
