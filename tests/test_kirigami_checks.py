"""The validity of a pattern of kirigami (morphogen.kirigami.checks): each fault of the
paper's Fig. 12 found and located on a 120 x 60 mm sheet, slots that may meet, and the
corpus of the literature, whose skins and star have hinges narrower than 1 mm."""

import json

import pytest

from morphogen.kirigami import corpus
from morphogen.kirigami.checks import KINDS, check


@pytest.mark.parametrize(
    "text, kinds, where",
    [
        ("H40@-40,0", {"clamped"}, (0.0, 30.0)),
        ("V80@0,0", {"outside", "split"}, (60.0, -10.0)),
        ("V30@0,0;H30@0,0", {"crossing"}, (60.0, 30.0)),
        ("V20@0,0;V20@0.5,0", {"ligament"}, (60.25, 20.0)),
        ("V29.5@0,b+15", {"edge"}, (60.0, 0.1)),
        ("K60@0", {"split"}, None),
        ("C(-10,-10;10,-10;10,10;-10,10;-10,-10)", {"loose"}, None),
        ("X(-5,-5;5,-5;5,5;-5,5);H20@10,0", {"into_hole"}, (65.0, 30.0)),
        ("X(-5,-5;5,5;5,-5;-5,5)", {"crossing"}, (60.0, 30.0)),  # a bow tie
        ("+(-5,-5;5,5;5,-5;-5,5)", {"crossing"}, (60.0, 30.0)),  # a solid as well
    ],
)
def test_a_fault_is_found_and_located(text, kinds, where):
    report = check(text, 120.0, 60.0)
    assert not report and report.kinds() == kinds
    assert kinds <= set(KINDS)
    if where is not None:
        first = report.issues[0]
        assert first.location == pytest.approx(where, abs=0.2)
    data = json.loads(json.dumps(report.as_dict()))
    assert data["valid"] is False and {i["kind"] for i in data["issues"]} == kinds
    assert "fault" in str(report)


def test_valid_patterns():
    assert check("(V30@0,0;H30@0,0)k1", 120.0, 60.0)  # slots may meet
    report = check("P10x20S1/2O0[V16@0,0]N8E2", 120.0, 60.0)
    assert report.valid and not report.issues and "valid" in str(report)
    assert report.key and report.canonical == "P10x20S1/2O0[V16@0,0]N8E2"
    # a narrower ligament is allowed by a smaller minimum width
    assert check("V20@0,0;V20@0.5,0", 120.0, 60.0, min_width=0.4)
    with pytest.raises(ValueError, match="length and width"):
        check("V20@0,0")


def test_the_corpus_is_valid_with_its_hinges():
    """Every design of the corpus can be cut and clamped; the kirigami skins and shell and
    the star pattern have hinges of 0.43 to 0.65 mm, which the default minimum of 1 mm
    reports."""
    thin = {"triangular cuts, kirigami skin", "triangular cuts, kirigami shell (unrolled)",
            "circular-arc cuts, kirigami skin (polyline approximation)",
            "multistable star pattern (3 x 3 cells)"}  # fmt: skip
    for entry in corpus.CORPUS:
        report = check(entry.string, entry.length, entry.width)
        if entry.name in thin:
            assert report.kinds() <= {"ligament", "edge"} and not report.valid, entry.name
            assert check(entry.string, entry.length, entry.width, min_width=0.4), entry.name
        else:
            assert report.valid, (entry.name, str(report))
