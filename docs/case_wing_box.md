# Case study: a tailored composite wing box, its bend–twist coupling computed and measured

A wing whose skins are laid up with unbalanced angle plies twists when it bends: aeroelastic
tailoring puts that coupling to use. NASA Langley built a small box to measure it
(Wijayratne 2004): two covers of IM7/VR56-19 made by vacuum-assisted resin transfer
moulding, `[35/90/35/(45/90)2]s` on top and the same with the angle plies negative below,
in the axes of each cover whose normal points out of the box, so that their fibres run
parallel seen from above; two webs `[±45]s`; a span of 32 in, a chord of 12 in and a height
of 2.27 in, its root potted in a frame clamped to a wall. A jack pushed up one corner of
its tip, then the other, to 100 lb, while transducers read the tip and gauges the strains.
The report set the test against two models of its own: a closed-form code of the box of
Rehfield and Cheung, which bent 25 % too much and missed the twist by 73 and 116 %, and a
finite element model of shells with the brackets, within 10 % by its account.

This case study asks what a beam knows of this box. morphoGen meshes its cross-section,
the walls and their plies, and homogenizes it into the stiffness of Timoshenko's beam with
all the couplings of an anisotropic section (`section_stiffness`, theory notes §305); the
beam then bends and twists under the force of the test, and its local fields give the
strains of the gauges and the stresses of the plies. The comparison sorts out what the
section explains from what only the walls of the box do.

NASA's Technical Reports Server publishes the report for public use (NASA/CR-2004-212650,
NTRS 20040200977). `morphogen.validation.wing_box` holds the values transcribed from it,
each with its table or page, and `fetch_wing_box_report` downloads it and checks its
SHA-256 sum. The units are the report's: inches, pounds and psi. The snippets follow each
other in one session and take about a minute.

## 1. What was measured

Four transducers read the upper cover at the tip, 4 in apart from the trailing edge
(DCDT 52) to the leading edge (DCDT 57), for the force at the bottom corner of the trailing
edge (BTE) and of the leading edge (BLE) (Table 5-1). The report's bending is the mean of
the two corners, its twist their difference over the 12 in, positive when the leading edge
rises (Tables 5-5 and 5-7). A force at a corner is the same force at the middle of the chord
plus its torque about the middle, 6 in times the force; by superposition, the mean of the
two load cases is the response to the first, and half their difference that to the second:

```python
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from morphogen.homogenization.beam_sections import section_stiffness
from morphogen.laminates.failure import strength_ratios
from morphogen.validation import compare, input_uncertainty
from morphogen.validation import wing_box as wb

LOADS = (50, 80, 100)  # lb
for load in ("BTE", "BLE"):
    w = {dcdt: measured for dcdt, (_, measured) in wb.TIP_DISPLACEMENTS[load].items()}
    print(
        f"{load}, 100 lb: bending {(w[52] + w[57]) / 2:.4f} in, "
        f"twist {(w[57] - w[52]) / 12:.5f} rad"
    )
print(
    "the far corner:",
    wb.TIP_DISPLACEMENTS["BTE"][57][1],
    "in under BTE,",
    wb.TIP_DISPLACEMENTS["BLE"][52][1],
    "in under BLE",
)


def split(bte, ble):
    """The responses (bending, twist) to a force at the two corners: those of the force at
    the middle of the chord (their means) and of its torque about it (half their
    difference)."""
    return {
        "bending": (bte[0] + ble[0]) / 2,
        "coupled twist": (bte[1] + ble[1]) / 2,
        "torsion": (ble[1] - bte[1]) / 2,
        "coupled bending": (bte[0] - ble[0]) / 2,
    }


def reported(column):
    """The parts of a column of Tables 5-5 and 5-7 (0 the code, 1 the shells, 2 the test)."""
    out = {}
    for force in LOADS:
        bte, ble = wb.BEND_TWIST["BTE"][force], wb.BEND_TWIST["BLE"][force]
        out[force] = split(
            (bte["bending"][column], bte["twist"][column]),
            (ble["bending"][column], ble["twist"][column]),
        )
    return out


test, shells, code = reported(2), reported(1), reported(0)
for force in LOADS:
    print(f"{force} lb:", {name: round(value, 5) for name, value in test[force].items()})
for load in ("BTE", "BLE"):
    (bend, *_, bent), (twist, *_, twisted) = wb.BEND_TWIST[load][100].values()
    errors = f"bending {bend / bent - 1:+.0%}, twist {twist / twisted - 1:+.0%}"
    print(f"{load}: the code against the test, {errors}")
```

The bending and the twist of Tables 5-5 and 5-7 follow from the displacements of Table 5-1
to their digits (0.1325 and 0.1020 in, −0.01675 and 0.01150 rad). The far corner rose by
0.032 in when the force pushed at the trailing edge, and the other by 0.033 in when it
pushed at the leading edge: the box is reciprocal, as a linear structure is (Maxwell and
Betti), within the 0.0025 in of a transducer (p. 46). At 100 lb the force at the middle
bends the box by 0.1175 in and twists it by −0.00265 rad: the leading edge goes down as the
box bends up, the coupling of the covers. The torque twists it by 0.01415 rad and, through
the same coupling, bends it by 0.0155 in.

## 2. The report's closed-form code, run again

The report's code (its Appendix) is the box of Rehfield and Cheung: covers that only stretch
and shear, webs that only shear. The membrane stiffness `A` of each wall gives its
stiffnesses of extension, coupling and shear with the stress across the wall free (eqs.
2-4 to 2-6), these give the stiffnesses of the box in torsion, coupling and bending, `C44`,
`C45` and `C55`, as its code writes them, and a force at the tip a twist quadratic and a
deflection cubic along the span (eqs. 3-7 and 3-8). `closed_form` runs it again:

```python
for g12 in ("text", "table"):
    for force in LOADS:
        bte = wb.closed_form(force, -6.0, g12=g12)
        ble = wb.closed_form(force, 6.0, g12=g12)
        print(
            f"G12 {wb.shear_modulus(g12) / 1e6:.2f} Msi, {force} lb: "
            f"BTE {bte['bending']:.3f} in {bte['twist']:.4f} rad, "
            f"BLE {ble['bending']:.3f} in {ble['twist']:.4f} rad"
        )
closed = wb.closed_form(g12="text")
print(
    f"C44 {closed['C44']:.4g}, C45 {closed['C45']:.4g}, C55 {closed['C55']:.4g} lb in^2, "
    f"beta^2 {closed['beta2']:.3f}, 1 / (1 - beta^2) {1 / (1 - closed['beta2']):.2f}"
)
```

With the shear modulus of the report's text and code, 0.64 Msi, it gives the columns of the
code in Tables 5-5 and 5-7 at every load, to their digits: the inputs transcribed are the
code's. With the 1.53 Msi of Table 3-1 the box bends about a quarter less (0.122 against
0.166 in at the trailing edge, 100 lb): the covers have no ply along the span, and their
35° and 45° plies owe much of their stiffness along it to their shear modulus. The coupling is strong:
`beta^2 = C45^2 / (C44 C55)` is 0.410, and the box held from twisting would be 1.69 times
stiffer in bending than the box free to twist.

## 3. The section of the box

`box_section` meshes the walls as the report draws them (Fig. 2-5, Table 3-2): the covers
14 in wide, 1 in of each beyond each web, 2.27 in apart between their middle planes, as
the report's code and shells take them; the webs 12 in apart; each ply a layer of 6-node
triangles, 0.0061 in thick in the covers and 0.0125 in in the webs, the elements along the
walls growing from the thickness of the plies next to the junctions up to 0.25 in. The ply
is transversely isotropic about its fibre: `E22`, `G12` and `nu12` across it, and `G23`
from a Poisson's ratio of 0.4 across the fibres that the report does not give (§7 shows
that it does not matter). Each element turns it to its fibre in the axes of its wall: the
first the axis of the beam, the third the outward normal, the angle from the first toward
the second. A cover alone, a strip 14 in wide, checks the turning against its laminate
(`Laminate`):

```python
upper = wb.laminate("upper")
d_upper = upper.D - np.outer(upper.D[:, 1], upper.D[1]) / upper.D[1, 1]  # curvature across free
width = wb.GEOMETRY["width"]
own = {}
for cover, side in (("upper", 1), ("lower", -1)):
    strip = wb.box_section(0.5, walls=(cover,))
    middle = (0.0, side * wb.GEOMETRY["height"] / 2)
    s = section_stiffness(strip.mesh, strip.materials(), reference=middle)["stiffness"]
    laminate = wb.laminate(cover)
    d = laminate.D - np.outer(laminate.D[:, 1], laminate.D[1]) / laminate.D[1, 1]
    own[cover] = s[1, 2]
    print(
        f"the {cover} cover alone: EA {s[0, 0] * np.linalg.inv(laminate.A)[0, 0] / width:.4f} "
        f"b / a11, EI {s[2, 2] / (width * d[0, 0]):.4f} b D11*, "
        f"GJ {s[1, 1] / (4 * width * d[2, 2]):.4f} 4 b D66*, coupling {s[1, 2]:.4g} lb in^2, "
        f"{s[1, 2] / (-2 * width * d_upper[0, 2]):.4f} times -2 b D16* of the upper cover"
    )
```

A strip with free edges stretches as `b / a11` of its laminate, with `a = A^-1`, and bends
and twists as `b D*`, `D*` its bending stiffness with the curvature across it free: the
cover meets the first within 0.01 % and the others within 0.6 %, what the free edges of a
strip of this thickness take off. The lower cover, its normal down and its angle plies
negative, couples the bending and the twist of the beam as the upper one does: the layup
asymmetric about the box that makes its bending twist it. That coupling of a cover's own
bending, −4503 lb in² (its `D16`), is the one the report suspected its code of missing.

The section of the box, then, with the two shear moduli of the report:

```python
SIZE = 0.25  # in, the longest step of the elements along the walls
section = wb.box_section(SIZE)
print(f"{section.mesh.n_elements} six-node triangles, {section.mesh.n_nodes} nodes")
beam = {
    g12: section_stiffness(section.mesh, section.materials(g12), shear=True, reference=(0, 0))
    for g12 in ("text", "table")
}
for g12, out in beam.items():
    s, k = out["stiffness"], out["timoshenko"]
    print(
        f"G12 {wb.shear_modulus(g12) / 1e6:.2f} Msi: EA {s[0, 0]:.4g} lb, GJ {s[1, 1]:.4g}, "
        f"coupling {s[1, 2]:.4g}, EI {s[2, 2]:.4g}, across {s[3, 3]:.4g} lb in^2, "
        f"GA {k[2, 2]:.4g} lb, beta^2 {s[1, 2] ** 2 / (s[1, 1] * s[2, 2]):.3f}, "
        f"shear centre {out['shear_centre'].round(4)} in"
    )
s = beam["text"]["stiffness"]
print(
    f"against the code: GJ / C44 {s[1, 1] / closed['C44']:.3f}, "
    f"coupling / C45 {s[1, 2] / closed['C45']:.3f}, EI / C55 {s[2, 2] / closed['C55']:.3f}; "
    f"the covers' own coupling {(own['upper'] + own['lower']) / s[1, 2]:.1e} of the box's"
)
for size, per_ply in ((1.0, 1), (0.5, 1), (SIZE, 2), (SIZE / 2, 1)):
    finer = wb.box_section(size, per_ply=per_ply)
    out = section_stiffness(finer.mesh, finer.materials(), shear=True, reference=(0, 0))
    change = {
        name: out[key][i, j] / beam["text"][key][i, j] - 1
        for name, key, i, j in (
            ("GJ", "stiffness", 1, 1),
            ("coupling", "stiffness", 1, 2),
            ("EI", "stiffness", 2, 2),
            ("GA", "timoshenko", 2, 2),
        )
    }
    print(size, per_ply, finer.mesh.n_elements, {k: f"{v:+.1e}" for k, v in change.items()})
```

The 5512 triangles of the section give a beam whose stiffnesses in torsion, coupling and
bending are the code's within 1.0, 1.0 and 2.6 % (`GJ` 2.422e7, the coupling −1.114e7 and
`EI` 1.245e7 lb in² with 0.64 Msi). Everything that the box of Rehfield leaves out is in
the section: the bending of the walls and their own coupling, the flanges beyond the webs,
the warping of the section, the shear of the webs (`GA`, 3.9e5 lb). Together they move these
three numbers by less than 3 %; the coupling of the covers' own bending, twice −4503
lb in², is 8.1e-4 of the box's, which comes from the coupling of stretching and shearing in
the covers. `beta^2` is 0.411 with 0.64 Msi and 0.293 with 1.53 Msi: the softer the shear,
the more the coupling weighs. The shear centre lies at the middle of the
box, 2e-4 in below it: a web `[45/−45]s` reflected about the middle plane of the box is
`[−45/45]s`, and the section is not quite symmetric about that plane. Two elements through each ply, or steps of
0.125 in, move the stiffnesses by less than 5e-4; steps of 1 in by less than 1 %.

```python
COLOURS = {35.0: "C0", -35.0: "C9", 45.0: "C1", -45.0: "C3", 90.0: "C2"}
NAMES = {35.0: "35°", -35.0: "−35°", 45.0: "45°", -45.0: "−45°", 90.0: "90°"}
drawn = wb.box_section(SIZE, brackets=0.975)
corners = drawn.mesh.nodes[drawn.mesh.elements[:, :3]]
colours = [COLOURS.get(angle, "0.6") for angle in drawn.angle]
figure = Figure(figsize=(10, 3.0), layout="constrained")
whole, zoom = figure.subplots(1, 2, width_ratios=(2.3, 1))
whole.add_collection(PolyCollection(corners, facecolors=colours, edgecolors="none"))
whole.set(
    xlim=(-7.3, 7.3),
    ylim=(-1.5, 1.5),
    aspect="equal",
    xlabel="chord (in)",
    ylabel="height (in)",
    title="the section, with brackets of 0.975 in",
)
handles = [Patch(color=colour, label=NAMES[angle]) for angle, colour in COLOURS.items()]
whole.legend(handles=[*handles, Patch(color="0.6", label="aluminium")], fontsize=8,
             loc="center", ncols=3, frameon=False)  # fmt: skip
zoom.add_collection(PolyCollection(corners, facecolors=colours, edgecolors="k", linewidths=0.15))
zoom.set(
    xlim=(-7.02, -5.6),
    ylim=(0.55, 1.2),
    aspect="equal",
    xlabel="chord (in)",
    title="the upper corner, trailing edge",
)
figure.savefig("wing_box_section.png", dpi=100)
```

```{image} _static/cases/wing_box_section.png
:alt: the cross-section of the wing box, its covers, webs and brackets coloured by the angle of their plies, and its upper corner at the trailing edge with the mesh
```

The angles are those of each wall's own axes: seen from above, the 35° plies of the upper
cover and the −35° plies of the lower one run the same way. The brackets, angles outside the
webs, are §5's.

## 4. The box as a cantilever

`cantilever` solves the prismatic beam clamped at the potting under the force at a bottom
corner, 31.6 in from the root (p. 30): its shear force, its moment and its torque about the
middle of the box through the compliance of Timoshenko (6 × 6), integrated along the span.
The transducers are at the tip, 32 in from the root (Fig. 4-2):

```python
STATION, TIP = wb.GEOMETRY["load_station"], wb.GEOMETRY["span"]


def tip(stiffness, load, force, at=TIP):
    """The deflection of the middle of the chord and the twist at ``at`` (in, rad)."""
    out = wb.cantilever(stiffness, (0.0, 0.0, force), wb.corner(load), station=STATION, at=at)
    return out["displacement"][2], out["rotation"][0]


def response(stiffness):
    return {
        force: split(tip(stiffness, "BTE", force), tip(stiffness, "BLE", force)) for force in LOADS
    }


def against(parts, force=100):
    return ", ".join(
        f"{key} {value:.5f} ({value / test[force][key] - 1:+.0%})"
        for key, value in parts[force].items()
    )


bare = {g12: response(out["timoshenko"]) for g12, out in beam.items()}
for g12 in bare:
    for load in ("BTE", "BLE"):
        w, t = tip(beam[g12]["timoshenko"], load, 100.0)
        print(f"G12 {wb.shear_modulus(g12) / 1e6:.2f} Msi, {load} 100 lb: {w:.4f} in, {t:.5f} rad")
for name, parts in (
    ("test", test),
    ("code", code),
    ("shells", shells),
    ("beam 0.64", bare["text"]),
    ("beam 1.53", bare["table"]),
):
    print(f"{name:10s}", against(parts))
```

The beam of the bare box is the code again: 0.1736 in and −0.00446 rad at the trailing edge
with 0.64 Msi. Under the force at the middle it bends 31 % more than the box did and twists
18 % more; with 1.53 Msi it bends 9 % less and twists 29 % less. Under the torque it twists
less than a tenth of what the box did, as the code does, while the report's shells twist
within 4 %.

## 5. The brackets, and which shear modulus

Two things the report names set the bare box apart: its shear modulus, 0.64 or 1.53 Msi,
and the brackets, which hold the webs to the covers and which its code leaves out. The
report gives their thicknesses — 1/16 in of aluminium 7075-T6 at the top, 0.070 in of the
composite at the bottom (pp. 10, 13 and Table 3-3) — but not their legs. The gauges of the
root bound them. Back to back, 2 in from the potting and 1 in inside each web, they read the
mean strain of each cover through its thickness; the mean of the two edges of a cover takes
out the restraint of the warping and of the distortion of the section at the potting, which
strain its two edges in opposite senses. (Table 4-1 places gauges 17 and 18 at the leading
edge of the lower cover, 19 and 20 at its trailing edge. Under the force at the trailing
edge, 17 and 18 read the more; the restraint of the warping, which strains the upper cover
more at its trailing edge, gauges 1 and 2, would strain the lower one more at its trailing
edge too: the gauges of the lower cover may be named as seen from above. The means of a
cover do not depend on it.)

```python
for load in ("BTE", "BLE"):
    means = {
        cover: np.mean(
            [d for k, (_, d) in wb.ROOT_STRAINS[load].items() if wb.ROOT_GAUGES[k][0] == cover]
        )
        for cover in ("upper", "lower")
    }
    ratio = -means["upper"] / means["lower"]
    above = wb.GEOMETRY["height"] / 2 * (1 - ratio) / (1 + ratio)
    middle = np.mean(wb.UPPER_COVER_STRAINS[load]["middle"])
    print(
        f"{load}: root {means['upper']:.1f} / {means['lower']:.1f} microstrain, ratio {ratio:.3f}, "
        f"neutral axis {above:.3f} in above the middle; middle of the span {middle:.1f}"
    )


def gauges(sec, problem, load, x, chords):
    """The mean axial strain of each cover (microstrain) at ``x`` from the potting under 100
    lb, over its outer and inner plies at the positions ``chords`` from the middle."""
    y0 = wb.corner(load)[0]
    fields = sec.fields(problem, (0.0, 100 * y0, -100 * (STATION - x), 0.0), shear=(0.0, 100.0))
    centres = sec.mesh.nodes[sec.mesh.elements[:, :3]].mean(axis=1)
    out = {}
    for cover in ("upper", "lower"):
        picked = []
        for ply in (0, len(wb.LAYUPS[cover]) - 1):
            mine = (sec.wall == cover) & (sec.ply == ply)
            for chord in chords:
                nearest = np.argmin(np.where(mine, np.abs(centres[:, 0] - chord), np.inf))
                picked.append(fields["strain"][nearest, 2])
        out[cover] = 1e6 * np.mean(picked)
    return out


LEGS = (0.0, 0.5, 0.75, 0.975)  # in
ROOT, MIDDLE = wb.GAUGE_STATIONS["root"], wb.GAUGE_STATIONS["middle"]  # (from the potting, chord)
braced = {}
for g12 in ("text", "table"):
    for legs in LEGS:
        sec = wb.box_section(SIZE, brackets=legs)
        problem = sec.problem(sec.materials(g12))
        k = problem.timoshenko()
        strains = {
            load: (
                gauges(sec, problem, load, ROOT[0], (-ROOT[1], ROOT[1])),
                gauges(sec, problem, load, MIDDLE[0], (MIDDLE[1],)),
            )
            for load in ("BTE", "BLE")
        }
        braced[g12, legs] = (k, sec, problem)
        print(
            f"{wb.shear_modulus(g12) / 1e6:.2f} Msi, legs {legs} in: tension centre "
            f"{problem.tension_centre()[1]:.3f} in; {against(response(k))}"
        )
        print(
            "   root "
            + ", ".join(
                f"{load} {r['upper']:.0f} / {r['lower']:.0f}" for load, (r, _) in strains.items()
            )
            + "; middle "
            + ", ".join(f"{load} {m['upper']:.0f}" for load, (_, m) in strains.items())
        )
```

The upper cover strains less than the lower one: the neutral axis lies 0.136 to 0.174 in
above the middle of the box, pulled up by the aluminium. In the section, four angle brackets
of equal legs outside the webs, from none to 0.975 in (the whole flange), the aluminium of
morphoGen's library (`aluminium_7075_t6`) at the top, lift the tension centre and stiffen the
bending. With 0.64 Msi, legs of 0.75 to 0.975 in put the tension centre 0.140 to 0.155 in up,
within what the gauges say, and the beam's local fields (`BeamProblem.fields`, the shear
force carried by the gradient of the moment) give the gauges their strains. With legs of
0.975 in, the upper and the lower cover strain by −319 and 419 microstrain at the root under
the force at the trailing edge, where the gauges read −306.8 and 417.5; by −264 and 347 under
the force at the leading edge (−254.5 and 324.0); and the upper cover by −181 and −126 in the
middle of the span, 16 in from the potting and far from both ends, where its gauges read
−187.5 and −127.0. With 1.53 Msi no bracket that the flanges hold lifts the neutral axis by
more than 0.073 in, and the covers strain less than the gauges read: −246 and 280
microstrain at the root, −138 in the middle, under the force at the trailing edge.

The test thus sides with the shear modulus of the report's text and code, and with brackets
whose legs fill three quarters of the flanges or all of them. Over that band the beam bends
the box under the force at the middle 1 % more to 4 % less than the test, twists it through
the coupling 7 to 12 % less, and bends it under the torque 3 to 7 % less. The braced box bends
0.1189 to 0.1128 in where the bare one bends 0.1543: the brackets account for the bending
that the bare box has too much, 31 % here and the 25 % of the report's code, as the report
said. With 1.53 Msi the braced beam bends 27 to 30 % less than the test. The legs are inferred
from the strains, not measured; the bending and the twists are then predicted, not fitted.

## 6. The twist that a beam does not see

```python
best = braced["text", 0.975][0]
models = {
    "beam, 0.64 Msi": (bare["text"], "C0", ":"),
    "beam, 1.53 Msi": (bare["table"], "C1", ":"),
    "beam, 0.64 Msi, brackets": (response(best), "C0", "-"),
    "beam, 1.53 Msi, brackets": (response(braced["table", 0.975][0]), "C1", "-"),
}
figure = Figure(figsize=(10, 7.4), layout="constrained")
axes = figure.subplots(2, 2)
titles = {
    "bending": "bending under the force at the middle (in)",
    "coupled twist": "twist under the force at the middle (rad)",
    "torsion": "twist under the torque of the force (rad)",
}
for ax, part in zip(axes.flat, titles, strict=False):
    ax.plot(LOADS, [test[f][part] for f in LOADS], "ko", label="test")
    ax.plot(LOADS, [shells[f][part] for f in LOADS], "s", color="0.5", label="report: shells")
    ax.plot(LOADS, [code[f][part] for f in LOADS], "--", color="0.3", label="report: closed form")
    for name, (parts, colour, style) in models.items():
        ax.plot(LOADS, [parts[f][part] for f in LOADS], ls=style, color=colour, label=name)
    ax.set(xlabel="force (lb)", title=titles[part])
axes[1, 0].legend(fontsize=8, loc="upper left")
ax = axes[1, 1]
chord = np.array(list(wb.DCDT_CHORD.values()))
line = np.linspace(0.0, 12.0, 25)
for load, marker in (("BTE", "o"), ("BLE", "^")):
    pairs = np.array(list(wb.TIP_DISPLACEMENTS[load].values()))
    ax.plot(chord, pairs[:, 1], marker, color="k", label=f"test, {load}")
    ax.plot(chord, pairs[:, 0], marker, color="0.5", mfc="none", label=f"shells, {load}")
    w, t = tip(best, load, 100.0)
    style = "-" if load == "BTE" else "--"
    ax.plot(line, w + t * (line - 6.0), color="C0", ls=style, lw=1.2, label=f"beam, {load}")
ax.set(
    xlabel="chord from the trailing edge (in)",
    ylabel="deflection (in)",
    title="the tip at 100 lb (beam: 0.64 Msi, brackets)",
)
ax.legend(fontsize=8)
figure.savefig("wing_box_response.png", dpi=100)

for name, parts in (("beam with brackets", response(best)), ("bare beam", bare["text"]),
                    ("code", code)):  # fmt: skip
    print(f"the test twists {test[100]['torsion'] / parts[100]['torsion']:.1f} times the {name}")
k, sec, problem = braced["text", 0.975]
centres = sec.mesh.nodes[sec.mesh.elements[:, :3]].mean(axis=1)
near, across = wb.GAUGE_STATIONS["tip"]
fields = sec.fields(problem, (0.0, -600.0, -100 * (STATION - near), 0.0), shear=(0.0, 100.0))
for position, name in ((-across, "TE tip"), (across, "LE tip")):
    faces = []
    for ply in (13, 0):  # the top and the bottom of the upper cover
        mine = (sec.wall == "upper") & (sec.ply == ply)
        nearest = np.argmin(np.where(mine, np.abs(centres[:, 0] - position), np.inf))
        faces.append(1e6 * fields["strain"][nearest, 0])
    print(
        f"{name}, BTE: strain across the chord, top / bottom: measured "
        f"{wb.TRANSVERSE_STRAINS['BTE'][name]}, beam ({faces[0]:.0f}, {faces[1]:.0f})"
    )
```

```{image} _static/cases/wing_box_response.png
:alt: the bending and the twist of the box under the force at the middle of the chord and under its torque, against the force, measured, by the report's models and by morphoGen's beams; and the tip across the chord at 100 lb
```

Under the force at the middle of the chord the braced beam falls on the test, as the report's
shells do (top). Under the torque every beam fails (bottom left): the test twists 12.4 times
as much as the braced beam, 10.6 times the bare one and 10.5 times the report's code, while
the shells twist within 4 %. No modulus, thickness or bracket makes up a factor of ten. The
report put its code's failure down to the bending of the covers and their own coupling of
bending and twist, which its box leaves out; the section of §3 has both, and twists as little.

What a beam does not have is a change of shape of its sections. A force at one corner of a
tip that has no rib is not the flow of shear around the box that a torque makes in a beam:
the rest, which pulls the box out of square, the walls carry by bending across the chord, a
far softer path. The tip shows it (bottom right): across the chord the transducers 53 and 55
lie off the straight line of a section that keeps its shape — the flattened S of the report's
Figs. 5-3 and 5-4 — and the shells, which bend, follow them. The gauges show it too: 4 in from
the tip the upper cover bends across the chord, 227 and −233 microstrain on its top and bottom
faces near the trailing edge, −257 and 276 near the leading edge (Table 5-9), where the beam's
sections strain across the chord by 15 microstrain at most. Far from the tip, where
the sections keep their shape, the beam is the box, as the strains of the middle of the span
showed; at the tip, under a force at one corner, the test measures what a beam has not.

## 7. The other idealizations

```python
base = response(best)[100]
variants = {}
for name, options, constants in (
    ("height 2.184 in", {"height": 2.27 - 0.086}, {}),
    ("covers 0.077 in", {"cover_thickness": 0.086 - 0.009}, {}),
    ("covers 0.095 in", {"cover_thickness": 0.086 + 0.009}, {}),
    ("legs 0.75 in", {"brackets": 0.75}, {}),
    ("nu23 0.3", {}, {"nu23": 0.3}),
    ("nu23 0.5", {}, {"nu23": 0.5}),
    ("finer", {"size": SIZE / 2, "per_ply": 2}, {}),
):
    options = {"size": SIZE, "brackets": 0.975, **options}
    sec = wb.box_section(options.pop("size"), **options)
    out = section_stiffness(sec.mesh, sec.materials("text", **constants), shear=True,
                            reference=(0, 0))  # fmt: skip
    variants[name] = response(out["timoshenko"])[100]
    print(
        f"{name}:", ", ".join(f"{key} {variants[name][key] / base[key] - 1:+.1%}" for key in base)
    )
for load in ("BTE", "BLE"):
    moved = tip(best, load, 100.0, at=STATION)[0] / tip(best, load, 100.0)[0] - 1
    print(f"{load}: the bending at the station of the force, {moved:+.1%}")
turn = wb.POTTING_MOTION / wb.GEOMETRY["height"]
print(
    f"the potting: {turn:.1e} rad, the tip {turn * TIP:.1e} in, {turn * TIP / base['bending']:.2%}"
)
```

* **The height.** The report's code and shells put the 2.27 in between the middle planes of
  the covers; Fig. 2-5 leaves it open. Read as the outer height, it bends the box 8.4 % more
  and twists it through the coupling 8.5 % more.
* **The covers.** Their thickness varies by ±0.009 in along the panels (p. 17); 0.009 in less
  or more bends the box 8.2 % more or 7.0 % less.
* **The brackets.** Legs of 0.75 in instead of 0.975 bend it 5.4 % more.
* **Across the fibres.** Poisson's ratio of 0.3 to 0.5 moves nothing: the walls are in plane
  stress. Nor do finer meshes.
* **The station.** The transducers at the tip read 1.9 and 1.7 % more bending than the
  station of the force, which the report's code takes.
* **The root.** The potting moved by about 1e-5 in (p. 44): turned by that over its 2.27 in,
  the root would move the tip by 1.4e-4 in, 0.13 % of the bending. The root is clamped.

## 8. In the terms of V&V 20

The braced beam is compared with the test in the terms of the page of [verification and
validation](verification.md): the uncertainty of the data from the accuracy of the
transducers, ±0.0025 in read as the bounds of a uniform law, over the four readings that each
part combines; that of the inputs from the thickness of the covers, ±0.009 in likewise; the
numerical one from the finer mesh. The legs of the brackets, which the test infers rather
than the report gives, are read twice, as two models:

```python
reading = wb.DCDT_ACCURACY / np.sqrt(3)  # a bound read as a uniform law
data = {"bending": reading / 2, "coupled twist": reading / 12, "torsion": reading / 12}
thickness = {"covers": 0.009 / np.sqrt(3)}
for legs in (0.75, 0.975):
    parts = response(braced["text", legs][0])[100]
    for part, u_data in data.items():
        thin, thick = variants["covers 0.077 in"][part], variants["covers 0.095 in"][part]
        relative = (thick - thin) / (0.018 * base[part])  # per inch of the covers
        result = compare(
            parts[part],
            test[100][part],
            numerical=abs(variants["finer"][part] / base[part] - 1) * abs(parts[part]),
            inputs=input_uncertainty({"covers": relative * parts[part]}, thickness),
            data=u_data,
        )
        low, high = result.interval(2.0)
        print(
            f"legs {legs} in, {part}: E {result.error:+.2e}, u_val {result.uncertainty:.2e}, "
            f"E +- 2 u_val ({low:+.2e}, {high:+.2e}), consistent: {result.consistent(2.0)}"
        )
```

With legs of 0.75 in, the bending and the twist through the coupling lie within twice their
uncertainty of validation: at that level the beam cannot be told from the test. With legs of
0.975 in the bending does too, and the twist through the coupling falls just outside: the
interval of the model's error, +2.39e-6 to +6.35e-4 rad, misses zero by two millionths of a
radian. The twist under the torque lies a hundred times its uncertainty away with both (an
error of −1.30e-2 rad, an uncertainty of 1.34e-4): an error of the model's form, which no
input of the comparison reaches.

## 9. The first ply failure

The report predicted that ply 14 of the lower cover, a 35° ply on its outer face, would fail
first, at 225 to 230 lb: its shells gave it an axial stress of 8020 psi at 100 lb, and the
report set that against 18237 psi, the strength of a 35° ply pulled alone along the span by
the maximum stress, `Yt / sin² 35°` (Fig. 3-7, Table 3-6). The box failed at 231 lb, by a
bracket that came off the upper cover at the leading edge of the tip; no ply was seen broken
(p. 53). morphoGen reads the stresses of each ply in its own axes against the strengths of
Table 3-4:

```python
k, sec, problem = braced["text", 0.975]
root = sec.fields(problem, (0.0, -600.0, -100 * STATION, 0.0), shear=(0.0, 100.0))
centres = sec.mesh.nodes[sec.mesh.elements[:, :3]].mean(axis=1)
clear = wb.GEOMETRY["chord"] / 2 - wb.GEOMETRY["web_thickness"] / 2 - wb.GEOMETRY["cover_thickness"]
bay = np.isin(sec.wall, ["upper", "lower"]) & (np.abs(centres[:, 0]) <= clear)
for criterion in ("max_stress", "tsai_wu", "hashin"):
    ratios, modes = strength_ratios(wb.ply("text"), root["ply_stress"][bay], criterion=criterion)
    i = np.argmin(ratios)
    e = np.flatnonzero(bay)[i]
    print(
        f"{criterion}: {100 * ratios[i]:.0f} lb, the {sec.wall[e]} cover, ply {sec.ply[e] + 1} "
        f"({sec.angle[e]:g}°), {modes[i]}"
    )
outer = bay & (sec.wall == "lower") & (sec.ply == 13)
print(f"ply 14 of the lower cover: axial stress {root['stress'][outer, 2].mean():.0f} psi")
shells_root = wb.ROOT_STRAINS["BTE"][18][0] * STATION / (STATION - ROOT[0])
print(f"the shells' gauge 18 carried to the potting: {shells_root:.0f} microstrain")
for g12 in ("text", "table"):
    cover = wb.laminate("lower", g12)
    qbar = cover.layers[13].ply.Qbar(cover.layers[13].angle)[0, 0]
    strain = wb.FAILURE["ply_stress"] / qbar  # held: neither narrowing nor shearing
    held = cover.first_ply_failure(N=tuple(cover.A[:, 0] * strain))
    free = cover.first_ply_failure(N=(strain / np.linalg.inv(cover.A)[0, 0], 0.0, 0.0))
    print(
        f"G12 {wb.shear_modulus(g12) / 1e6:.2f} Msi: Qbar11 {qbar / 1e6:.2f} Msi, 8020 psi held "
        f"at {strain * 1e6:.0f} microstrain; first failure at {100 * held.load_factor:.0f} lb "
        f"({cover.layers[held.layer].angle:g}° plies, {held.mode}); free, "
        f"{100 * free.load_factor:.0f} lb"
    )
```

In the beam's local fields at the root, under 100 lb at the trailing edge, the first ply to
fail is a 90° ply of the lower cover, its matrix in tension: at 849 lb by the maximum stress,
808 by the criterion of Tsai and Wu, 841 by Hashin's. The corners where the webs meet the
covers are left out: sharp in the section, their stresses grow without bound as its mesh is
refined. In the beam the cover narrows and shears freely, and the axial stress of ply 14 is
1716 psi. The 8020 psi of the report's shells match a cover held from narrowing and
shearing, as at the clamped edge of a model of shells: `Qbar11` of the 35° ply takes them at
741 microstrain with 1.53 Msi (799 with 0.64 Msi), and the shells' own gauge 18, carried from
2 in to the potting, reads 731. Held at that strain, the laminate's plies, each read in its own
axes, first fail at 547 lb (507 with 0.64 Msi), the 90° plies by their matrix in tension;
free, at 556 lb (520). The 225 to 230 lb of the report come from its reading of the stresses,
the strength of a ply pulled alone off its axis applied to plies that are not, more than from
its model. The test settles none of this: the bracket came off first, at 231 lb, less than
half of the least of these loads.

## 10. What the comparison establishes, and what it does not

* **morphoGen's section is the box's.** Its stiffnesses of torsion, coupling and bending are
  those of the report's closed-form box within 2.6 %, with all that the closed form leaves
  out, and a cover alone is its laminate within 0.6 %. The bending of the covers and their
  own coupling, which the report suspected, weigh 8.1e-4 of the box's coupling.
* **The test sides with 0.64 Msi.** Of the report's two shear moduli, only that of its text
  and code lets the beam bend, strain and carry its neutral axis as the box did; with the
  1.53 Msi of Table 3-1, no bracket that the flanges hold does. The report's code ran with
  0.64 Msi: its tables say so to the last digit.
* **The brackets take a quarter off the bending.** Brackets whose legs, inferred from the
  strains of the root, fill three quarters of the flanges or all of them bring the beam
  within 4 % of the bending of the test, 12 % of its twist through the coupling and 7 % of its
  bending under the torque; with legs that fill the flanges, the strains of the gauges come
  within 8 % at the root and 4 % in the middle of the span. The legs are an inference, not a
  measure: one unknown is read on the strains, the rest is predicted.
* **The twist of the torque is beyond a beam.** At the tip of an open box pushed at one
  corner the sections change their shape, and the box twists ten times as much as any beam of
  its section: the closed form's as well as morphoGen's, whatever the bending of the covers.
  A beam gives the box away from where the load comes in; the report's shells, which bend,
  give the tip. The report's code misses the twist for this reason, not for the one it gives.
* **The strength is not validated.** Read in the axes of each ply, the first ply breaks at 500
  to 850 lb, not at the 225 to 230 lb of the report's reading off the axes; the box came apart
  first, at a bond, at 231 lb.
* **What is not here:** walls that bend across the chord (shells, or a beam whose sections
  may distort), which the twist of the tip asks for; the brackets as built; the bond.
