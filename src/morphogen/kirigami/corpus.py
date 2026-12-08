"""A corpus of kirigami designs of the literature, written in the line notation.

The twenty designs of Hanakata (2026, arXiv:2612.00034, Appendix D and Table V), each
with the size of its sheet (``L x W``, mm) and the references it follows: the single
slit, the two parallel slits and the actuator cells of the kirigami actuators of Dias et
al. (2017), the staggered slits of stretchable sheets, rotating squares and triangles,
the triangular cuts of kirigami skins (Rafsanjani et al. 2018) and shells (Rafsanjani et
al. 2019), a grid of rectangular cuts of machine-learning design (Hanakata et al. 2018,
2020), hierarchical rotating squares (Cho et al. 2014), a multistable star pattern
(Yang et al. 2023), graded and random rotating squares (Choi et al. 2019; Chen et al.
2020), and precursors of compressive 3D assembly (Zhang et al. 2015). Their dimensions
are those of that corpus: close to the cited papers where those give them, otherwise
representative of each family.

::

    from morphogen.kirigami import corpus

    entry = corpus.get("rotating squares (orthogonal slits)")
    pattern = entry.pattern()                     # on its own sheet
    for entry in corpus.CORPUS:
        print(entry.name, entry.length, entry.width, len(entry.string))
"""

from __future__ import annotations

from dataclasses import dataclass

from morphogen.kirigami.notation import Design, Pattern, parse


@dataclass(frozen=True)
class Entry:
    """A design of the corpus: its name, its string, the size of its sheet (mm) and the
    references of the literature it follows."""

    name: str
    string: str
    length: float
    width: float
    references: str = ""

    def design(self) -> Design:
        return parse(self.string)

    def pattern(self) -> Pattern:
        """The pieces of the design on its own sheet."""
        return self.design().pattern(self.length, self.width)

    def key(self) -> str:
        """The geometry key of the design on its own sheet."""
        return self.pattern().key()


_LIFT = (
    "X(-31.56,-1.12;-31.56,1.13;-1.48,11.01;-1.48,9.01;-29.98,1.13;-29.98,-1.12;"
    "-1.48,-8.99;-1.48,-10.99);X(31.6,-1.12;31.6,1.13;2.05,11.01;2.05,9.01;30.02,1.13;"
    "30.02,-1.12;2.05,-8.99;2.05,-10.99);C(31.6,4.51;1.6,15.51);C(31.6,9;4.6,18);"
    "C(31.6,-4.49;1.6,-15.49);C(31.6,-8.99;4.6,-17.99);C(-4.56,-17.99;-31.56,-8.99);"
    "C(-1.56,-15.49;-31.56,-4.49);C(-1.56,15.51;-31.56,4.51);C(-31.56,9;-4.56,18)"
)
_STAR = (
    "((C(-0.63,6.33;-1.63,1.63;-6.33,0.63);C(-0.63,20.33;-1.63,15.63;-6.33,14.63);"
    "C(-0.63,7.67;-1.63,12.37;-6.33,13.37)){mx}{my}{t14x3};(D13.52@7,7;A13.52@7,7)"
    "{mx}{my};(C(2.22,16.22;7,21;11.78,16.22);C(16.22,2.22;21,7;16.22,11.78);"
    "C(16.22,16.22;21,21)){mx}{my};(H11.96@0,7){my}{t14x3};(V11.96@7,0;V11.96@21,0;"
    "V11.96@7,14;V11.96@21,14){mx}{my})k0.2"
)
_GRADED = (
    "V14@-32,-22;V14@-32,-6;V14@-32,10;K11.67@-32t;H13.5@-24,-22;H13.5@-24,-6;"
    "H13.5@-24,10;H13.5@-24,26;K6.75@-24;V13.5@-24,-14;V13.5@-24,2;V13.5@-24,18;"
    "H13@-16,-14;H13@-16,2;H13@-16,18;V13@-16,-22;V13@-16,-6;V13@-16,10;K10.83@-16t;"
    "H12.5@-8,-22;H12.5@-8,-6;H12.5@-8,10;H12.5@-8,26;K6.25@-8;V12.5@-8,-14;"
    "V12.5@-8,2;V12.5@-8,18;H12@0,-14;H12@0,2;H12@0,18;V12@0,-22;V12@0,-6;V12@0,10;"
    "K10@0t;H11.5@8,-22;H11.5@8,-6;H11.5@8,10;H11.5@8,26;K5.75@8;V11.5@8,-14;"
    "V11.5@8,2;V11.5@8,18;H11@16,-14;H11@16,2;H11@16,18;V11@16,-22;V11@16,-6;"
    "V11@16,10;K9.17@16t;H10.5@24,-22;H10.5@24,-6;H10.5@24,10;H10.5@24,26;K5.25@24;"
    "V10.5@24,-14;V10.5@24,2;V10.5@24,18;V10@32,-22;V10@32,-6;V10@32,10;K8.33@32t"
)
_RANDOM = (
    "(V14@-32,-21;V14@-32,-7;V12@-32,10;K10@-32t;H14@-25,-22;H14@-23,-6;H14@-23,10;"
    "H12@-24,26;K8@-24;V14@-24,-13;V14@-24,1;V12@-24,18;H14@-17,-14;H12@-16,2;"
    "H12@-16,18;V12@-16,-22;V12@-16,-6;V12@-16,10;K10@-16t;H14@-7,-22;H12@-8,-6;"
    "H14@-7,10;H14@-9,26;K6@-8;V16@-8,-14;V14@-8,1;V14@-8,17;H12@0,-14;H16@0,2;"
    "H12@0,18;V12@0,-22;V14@0,-7;V12@0,10;K12@0t;H12@8,-22;H12@8,-6;H14@7,10;"
    "H12@8,26;K6@8;V14@8,-13;V14@8,1;V12@8,18;H14@17,-14;H14@15,2;H14@15,18;"
    "V14@16,-21;V12@16,-6;V12@16,10;K12@16t;H14@25,-22;H16@24,-6;H16@24,10;"
    "H12@24,26;K6@24;V14@24,-13;V12@24,2;V12@24,18;V12@32,-22;V12@32,-6;V12@32,10;"
    "K10@32t)k0.5"
)

#: The designs of the corpus, in the order of Hanakata (2026), Table V
CORPUS: tuple[Entry, ...] = (
    Entry("single slit", "V80@0,0", 182.0, 100.0, "Dias et al. 2017"),
    Entry("two parallel slits", "(V40@5,0){mx}", 182.0, 100.0, "Dias et al. 2017"),
    Entry("lift cell with relief cuts", _LIFT, 100.0, 40.0, "Dias et al. 2017"),
    Entry(
        "pitch actuator cell",
        "(C(2,16;47.5,16;47.5,-16;2,-16)){mx};(K18.75@0){my}",
        180.0,
        60.0,
        "Dias et al. 2017",
    ),
    Entry(
        "pitch actuator chain",
        "P125x200S0O0[(C(0,-30;0,-11.25)){my};(C(2,16;47.5,16;47.5,-16;2,-16)){mx}]N3E0",
        415.0,
        60.0,
        "Dias et al. 2017",
    ),
    Entry(
        "roll actuator cell",
        "((K23.25@49){my};(K7.5@34.4){my};C(41.6,0;5,0);C(41.6,b+2.9;41.6,t-3.5);"
        "X(1.25,-2.9;5.5,0;1.25,2.9)){mx}k1",
        150.0,
        60.0,
        "Dias et al. 2017",
    ),
    Entry(
        "yaw actuator cell",
        "(+B(-24,t-2;-24,2;-16,14;-2,4)w3;K30@-31.5t){i};+E(14,8,20);"
        "X(-30,b+4;30,b+4;30,t-4;-30,t-4)",
        150.0,
        60.0,
        "Dias et al. 2017",
    ),
    Entry(
        "parallel slits (staggered)",
        "P5x40S1/2O0[V36@0,0]N20E4",
        120.0,
        60.0,
        "Blees et al. 2015; Shyu et al. 2015; Isobe & Okumura 2016; Yang et al. 2018; "
        "Lamoureux et al. 2015; Dias et al. 2017",
    ),
    Entry(
        "rotating squares (orthogonal slits)",
        "P8x16S1/2O0[H12@0,0;V12@0,1/2]N9E4",
        72.0,
        64.0,
        "Cho et al. 2014; Rafsanjani & Bertoldi 2017; Liu et al. 2021",
    ),
    Entry(
        "triangular cuts, kirigami skin",
        "P2.25x7.794S1/2O0[C(0.351,0.608;2.25,3.897;0.351,7.186)]N64E1",
        164.0,
        74.0,
        "Rafsanjani et al. 2018 (kirigami skins)",
    ),
    Entry(
        "triangular cuts, kirigami shell (unrolled)",
        "P6x20.785S1/2O0[C(-5.625,-9.743;0,0;-5.625,9.743)]N41E2",
        260.0,
        166.28,
        "Rafsanjani et al. 2019 (kirigami shells)",
    ),
    Entry(
        "circular-arc cuts, kirigami skin (polyline approximation)",
        "P2.25x7.794S1/2O0[C(0.351,0.608;1.138,1.212;1.741,1.998;2.121,2.914;2.25,3.897;"
        "2.121,4.88;1.741,5.796;1.138,6.583;0.351,7.186)]N64E1",
        164.0,
        74.0,
        "Rafsanjani et al. 2018 (kirigami skins)",
    ),
    Entry(
        "grid of rectangular cuts (ML design)",
        "V20@-48,-16k2;V20@0,16k2;V20@48,-16k2;(V20@24,0k2){mx}",
        120.0,
        60.0,
        "Hanakata et al. 2018, 2020",
    ),
    Entry(
        "hierarchical rotating squares, level 2",
        "P32x32S0O0[(V28@0,0;(H14@9,0){mx};(V12@8,8){mx}{my};(H12@0,8){my};"
        "(H6@13,8){mx}{my})k0.5]N3E2",
        112.0,
        96.0,
        "Cho et al. 2014",
    ),
    Entry(
        "rotating triangles (kagome, open state)",
        "P8.66x10S1/2O2.5[X(3.724,2.15;0,4.3;-3.724,2.15;-3.724,-2.15;0,-4.3;3.724,-2.15)]N11E1",
        120.0,
        60.0,
        "Liu et al. 2021; Grima & Evans 2006",
    ),
    Entry("multistable star pattern (3 x 3 cells)", _STAR, 50.0, 42.0, "Yang et al. 2023"),
    Entry(
        "graded rotating squares (one instance)",
        _GRADED,
        120.0,
        60.0,
        "Choi et al. 2019; Dang et al. 2021",
    ),
    Entry("random link pattern (one realization)", _RANDOM, 120.0, 60.0, "Chen et al. 2020"),
    Entry(
        "cross-cut square (3D pyramid precursor)",
        "H33.5@0,0;K16.5@0;K16.5@0t",
        40.0,
        40.0,
        "Zhang et al. 2015",
    ),
    Entry(
        "second-order cross cuts (3D precursor)",
        "(H33.3@0,0;K16.4@0;K16.4@0t;(H16.2@10,10){mx}{my};(V16.1@10,0){mx};"
        "(K8@10;K8@10t){mx})k0.6",
        40.0,
        40.0,
        "Zhang et al. 2015",
    ),
)


def names() -> list[str]:
    """The names of the designs of the corpus."""
    return [entry.name for entry in CORPUS]


def get(name: str) -> Entry:
    """The design of the corpus of that name, or the only one whose name contains it."""
    for entry in CORPUS:
        if entry.name == name:
            return entry
    found = [entry for entry in CORPUS if name.lower() in entry.name.lower()]
    if len(found) == 1:
        return found[0]
    raise KeyError(
        f"no design of the corpus is named {name!r}"
        + (f" (several contain it: {', '.join(e.name for e in found)})" if found else "")
    )
