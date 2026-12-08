"""The line notation of kirigami (morphogen.kirigami.notation, Hanakata 2026): the strings
parsed or refused at the place of their fault, the canonical string, the geometry key
under rewriting and symmetries, the lattice form, the slots of the kerfs, and the corpus
of the literature written in it."""

import numpy as np
import pytest

from morphogen.kirigami import corpus
from morphogen.kirigami import notation as N
from morphogen.kirigami.geometry import polygon_area


def key(text, length=100.0, width=60.0):
    return N.geometry_key(text, length, width)


@pytest.mark.parametrize(
    "a, b",
    [
        ("V20@-10,0;H10@10,5", "H10@10,5;V20@-10,0"),  # the order of the pieces
        ("V20@-10,0", "V20@10,0"),  # the mirror x -> -x of the sheet
        ("H10@0,5", "H10@0,-5"),  # the mirror y -> -y
        ("(V20@-10,0){mx}", "V20@-10,0;V20@10,0"),
        ("(H10@5,5){my}", "H10@5,5;H10@5,-5"),
        ("(H10@5,5){i}", "H10@5,5;H10@-5,-5"),
        ("(V10@0,0){t20x3}", "V10@-20,0;V10@0,0;V10@20,0"),
        ("V20@0,-10;V20@0,10", "V40@0,0"),  # cuts end to end: one cut
        ("C(0,0;10,0;10,10)", "H10@5,0;V10@10,5"),  # a polyline as its segments
        ("C(-10,0;0,0;10,0)", "H20@0,0"),  # an extra point along a straight cut
        ("X(-5,-5;5,-5;5,5;-5,5)", "X(5,5;-5,5;-5,-5;5,-5)"),  # the points of a polygon
        ("V10@0,b+5", "V10@0,-25"),  # from an edge, or from the centre line
        ("R90:8@0,0", "V8@0,0"),
        ("D10@0,0", "R45:10@0,0"),
        ("P10x20S0O0[V8@0,0]N3E1", "(V8@0,-20;V8@0,0;V8@0,20){t10x3}"),  # the lattice form
    ],
)
def test_the_key_is_that_of_the_geometry(a, b):
    assert key(a) == key(b)
    assert N.same_design(a, b, 100.0, 60.0)


def test_the_key_tells_designs_apart():
    one = "X(-5,-5;5,-5;5,5;-5,5)"
    two = "X(-5,-5;0,-5;0,5;-5,5);X(0,-5;5,-5;5,5;0,5)"  # the same hole as two
    assert key(one) != key(two)  # as in the paper: pieces, not their union
    assert key("V20@0,0") != key("V20@0.1,0")
    assert key("V20@0,0") != key("V20@0,0", 100.0, 61.0)  # the sheet is part of it
    assert key("V20@0,0") != key("V20@0,0k0.5")
    assert len(key("V20@0,0")) == 12


def test_canonical_string():
    assert N.canonical("V20@0,0;(H5@3,2){mx}") == "(H5@3,2){mx};V20@0,0"
    assert N.canonical(" V 20 @ 0.0000004 , 0 ") == "V20@0,0"  # spaces; 1 um
    assert N.canonical("P5x45S2/4O0[V42@0,0]N18E3") == "P5x45S1/2O0[V42@0,0]N18E3"
    assert N.canonical("V8@0,0;V8@0,0;H2@1,t-1") == "H2@1,t-1;V8@0,0"  # repeats dropped
    for entry in corpus.CORPUS:  # printing the canonical string again returns it
        text = N.canonical(entry.string)
        assert N.canonical(text) == text
        assert N.geometry_key(text, entry.length, entry.width) == entry.key()


@pytest.mark.parametrize(
    "text, position, words",
    [
        ("V80@0", 5, "expected ','"),
        ("V-80@0,0", 1, "positive"),
        ("Q1", 0, "expected a piece"),
        ("P10x20S1/25O0[V8@0,0]N3E1", 7, "denominator"),
        ("(V1@0,0", 7, r"expected '\)'"),
        ("V8@0,0;", 7, "expected a piece"),
        ("X(0,0;1,1)", 10, "three points"),
        ("+B(0,0;1,1;2,2)w1", 15, "four control points"),
        ("C(0,0)", 6, "two points"),
    ],
)
def test_a_string_is_refused_at_its_fault(text, position, words):
    with pytest.raises(N.NotationError, match=words) as info:
        N.parse(text)
    assert info.value.position == position
    assert isinstance(info.value, ValueError)


def test_free_form_places_pieces_from_the_middle_and_the_edges():
    p = N.expand("V80@0,0;H10@-20,b+5;K15@30t;X(-60,-30;-50,-30;-50,-20)", 182.0, 100.0)
    assert len(p.cuts) == 3 and len(p.holes) == 1
    slit, h, crack = p.cuts
    assert np.allclose(slit.points, [[91.0, 10.0], [91.0, 90.0]])
    assert np.allclose(h.points, [[66.0, 5.0], [76.0, 5.0]])
    assert np.allclose(crack.points[:, 0], 121.0) and np.isclose(crack.length, 15.0)
    assert crack.points[:, 1].max() == pytest.approx(100.0)  # from the top edge
    assert np.allclose(p.holes[0].points[0], [31.0, 20.0])
    assert p.cut_length() == pytest.approx(105.0)


def test_lattice_form():
    """The rotating squares of the corpus: columns centred in the sheet, slits of the top of
    the motif kept within the band, cracks at the free edges, short pieces trimmed."""
    entry = corpus.get("rotating squares (orthogonal slits)")
    p = entry.pattern()
    assert p.band == pytest.approx((4.0, 68.0))  # solid pads of 4 mm at the clamped ends
    assert len(p.cuts) == 65 and p.cut_length() == pytest.approx(732.0)
    ends = np.concatenate([c.points for c in p.cuts])
    assert ends[:, 0].min() >= 4.0 - 1e-9 and ends[:, 0].max() <= 68.0 + 1e-9
    assert ends[:, 1].min() == pytest.approx(0.0) and ends[:, 1].max() == pytest.approx(64.0)
    assert min(c.length for c in p.cuts) >= 4.0  # the trim E4
    # written piece by piece, the same key (the paper's check)
    free = N.freeform(p)
    assert N.geometry_key(free, 72.0, 64.0) == entry.key()


def test_slots_of_a_kerf():
    p = N.expand("V40@0,0k2", 100.0, 60.0)
    (slot,) = p.slots()
    assert polygon_area(slot) == pytest.approx(2.0 * 42.0)  # square caps of half the kerf
    # a slot that opens a free edge runs past it by the overcut
    (edge,) = N.expand("C(0,b;0,b+10)k0.5", 100.0, 60.0).slots(overcut=1.0)
    assert edge[:, 1].min() == pytest.approx(-1.0) and edge[:, 1].max() == pytest.approx(10.25)
    # a polyline: two rectangles and the mitred wedge of its corner, no overlap
    pieces = N.slot_pieces(np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]), 1.0)
    assert len(pieces) == 3
    area = sum(abs(polygon_area(q)) for q in pieces)
    assert area == pytest.approx(10.5 + 10.5 + 0.25)  # the corner square, mitred
    # a kerf after a group: every cut inside without its own
    g = N.expand("(V10@0,0;H4@10,0k1)k0.3", 100.0, 60.0)
    assert sorted(c.kerf for c in g.cuts) == [0.3, 1.0]


def test_solids_ellipses_and_strips():
    p = N.expand(
        "X(-20,-20;20,-20;20,20;-20,20);+E(5,3,30)@4,2;+B(-10,0;-5,8;5,-8;10,0)w2", 100, 60
    )
    (ellipse, strip) = p.solids
    assert ellipse.shape == "ellipse" and ellipse.params[:2] == pytest.approx((54.0, 32.0))
    # its outline: chords within 0.01 mm of the curve, the area short by less than that
    # times the perimeter (25.5 mm)
    assert np.pi * 15.0 - 0.26 < abs(polygon_area(ellipse.points)) < np.pi * 15.0
    assert strip.shape == "strip" and strip.params[-1] == 2.0
    assert key("+E(5,3,30)@4,2") == key("+E(5,3,-150)@4,2")  # an ellipse turned by 180
    assert key("+E(5,3,30)@4,2") == key("+E(5,3,150)@-4,2")  # mirrored


def test_corpus_of_the_paper():
    """The twenty designs of Table V of the paper: their names, the lengths of their strings
    and their keys (morphoGen's own hash, kept so that a change of the key shows)."""
    lengths = [7, 13, 387, 51, 78, 106, 92, 25, 34, 61, 55, 132, 54, 93, 86, 342, 674, 602, 26, 90]
    keys = {
        "single slit": "b1337470fe73",
        "two parallel slits": "a84dfdc7e51a",
        "lift cell with relief cuts": "1f273ef91f42",
        "pitch actuator cell": "790188d7537d",
        "pitch actuator chain": "27200702c1f1",
        "roll actuator cell": "02a947ba13c7",
        "yaw actuator cell": "b5282b8f0db4",
        "parallel slits (staggered)": "1131bba3ae32",
        "rotating squares (orthogonal slits)": "b1e9d354e4e5",
        "triangular cuts, kirigami skin": "96b100550ef4",
        "triangular cuts, kirigami shell (unrolled)": "bfe75f707ae4",
        "circular-arc cuts, kirigami skin (polyline approximation)": "bec7528b22d1",
        "grid of rectangular cuts (ML design)": "eb97c43e23ab",
        "hierarchical rotating squares, level 2": "81440c553831",
        "rotating triangles (kagome, open state)": "bd867b3b22e8",
        "multistable star pattern (3 x 3 cells)": "0e4b88304de5",
        "graded rotating squares (one instance)": "89005436eb89",
        "random link pattern (one realization)": "b0c76bf60e5b",
        "cross-cut square (3D pyramid precursor)": "56b068af362d",
        "second-order cross cuts (3D precursor)": "6c650c619f73",
    }
    assert corpus.names() == list(keys)
    assert [len(e.string) for e in corpus.CORPUS] == lengths
    assert {e.name: e.key() for e in corpus.CORPUS} == keys
    assert corpus.get("single slit").string == "V80@0,0"
    with pytest.raises(KeyError, match="several"):
        corpus.get("rotating squares")
    with pytest.raises(KeyError, match="no design"):
        corpus.get("origami")
