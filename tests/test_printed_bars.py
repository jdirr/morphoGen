"""The bars of ULTEM 9085 of Forés-Garriga et al. (2020) (morphogen.validation.printed_bars):
the weights and the moduli of the sparse bars predicted from the beads, against the tables of
the paper; the reading of the archives (skipped where the data are not at hand)."""

import os
import zipfile

import numpy as np
import pytest

from morphogen.models.beads import PrintedBeads
from morphogen.validation import printed_bars as pb

DATA = os.environ.get("MORPHOGEN_PRINTED_BARS", "")


def test_the_modulus_of_the_beads():
    # 2242 MPa over the 97.3 % of the section that beads of rounding 0.5 fill
    assert pb.bead_modulus() == pytest.approx(2303.8, abs=0.1)
    assert pb.bead_modulus(1000.0, 0.0) == pytest.approx(1000.0)


@pytest.mark.parametrize(("orientation", "measured"), [
    ("flat", (0.725, 0.584, 0.503)), ("edge", (0.806, 0.696, 0.634)),
])  # fmt: skip
def test_the_weights_of_the_sparse_bars(orientation, measured):
    """The weights of the bars of bending (one each) over those of the solid ones."""
    size = pb.SECTIONS["D790"]
    solid = pb.solid_fraction(*pb.bar_section(orientation, 0.0, size=size, voxels=4))
    for gap, ratio in zip(pb.GAPS, measured, strict=True):
        sparse = pb.solid_fraction(*pb.bar_section(orientation, gap, size=size, voxels=4))
        assert sparse / solid == pytest.approx(ratio, abs=0.02)


def test_the_moduli_of_bars_on_their_edge():
    """Six voxels a layer: within 3 % of eight (the theory notes). In bending the walls count
    more. The model is too soft."""
    section = pb.bar_section("edge", 0.25, voxels=6)
    moduli = pb.pull(*section, tol=2e-3)
    computed = moduli["bending"] * pb.bead_modulus()
    paper = pb.PAPER[0.25]["edge"][0]
    assert computed == pytest.approx(1553.0, rel=0.03)
    assert 0.8 * paper < computed < paper
    assert moduli["tension"] < 0.75 * moduli["bending"]


@pytest.mark.slow
@pytest.mark.parametrize(("orientation", "gap", "key", "size", "expected"), [
    ("flat", 0.25, "EX", 6.0, 766.0), ("flat", 0.75, "EX", 6.0, 551.0),
    ("flat", 0.25, "flat", 10.0, 644.0), ("upright", 0.25, "EZ", 6.0, 1257.0),
])  # fmt: skip
def test_the_moduli_of_the_sparse_bars(orientation, gap, key, size, expected):
    """Those of the table of the theory notes, 11 to 37 % below the tests."""
    moduli = pb.pull(*pb.bar_section(orientation, gap, size=(size, 4.0), voxels=6), tol=2e-3)
    computed = moduli["tension"] * pb.bead_modulus()
    assert computed == pytest.approx(expected, rel=0.04)  # eight voxels a layer in the notes
    assert 0.6 < computed / pb.PAPER[gap][key][0] < 0.95


WIDE = {"rounding": 1.0, "bonded_width": 0.454, "bonded_height": 0.200}  # of theory notes 375


def test_wider_bonds_leave_the_same_voids():
    beads = PrintedBeads(width=pb.WIDTH, height=pb.LAYER, rounding=pb.ROUNDING)
    voids = 1.0 - beads.theory()["volume_fraction"]
    assert voids == pytest.approx(0.027, abs=1e-3)
    wide = PrintedBeads(width=pb.WIDTH, height=pb.LAYER, **WIDE)
    assert 1.0 - wide.theory()["volume_fraction"] == pytest.approx(voids, abs=1e-3)


@pytest.mark.slow
def test_the_modulus_of_a_bar_with_wider_bonds():
    """Upright, the load crosses the bonds between the layers: 13 % stiffer in the notes."""
    section = pb.bar_section("upright", 0.25, size=(6.0, 4.0), voxels=6, **WIDE)
    computed = pb.pull(*section, tol=2e-3)["tension"] * pb.bead_modulus()
    assert computed == pytest.approx(1416.0, rel=0.04)


def test_what_is_refused(tmp_path):
    with pytest.raises(ValueError, match="orientation"):
        pb.bar_section("aslant", 0.25)
    with pytest.raises(ValueError, match="test"):
        pb.coupons(tmp_path, "D3039")
    with pytest.raises(FileNotFoundError, match="browser"):
        pb.coupons(tmp_path)
    with zipfile.ZipFile(tmp_path / "ASTM_D638.zip", "w") as other:
        other.writestr("readme.txt", "another archive")
    assert pb.archives(tmp_path) == {}


def test_records_in_the_two_encodings_of_the_data():
    text = "70.2\r\n76\r\n\r\n82.4\r\n"
    for encoding in ("latin-1", "utf-16"):
        assert np.allclose(pb._numbers(text.encode(encoding))[:, 0], [70.2, 76.0, 82.4])


@pytest.mark.skipif(not DATA, reason="MORPHOGEN_PRINTED_BARS: the folder of the archives")
def test_the_bars_of_the_archives():
    tension = pb.coupons(DATA)
    solid = [b.modulus() for b in tension if b.gap == 0 and b.strain is not None]
    assert len(solid) == 10 and 2100 < min(solid) and max(solid) < 2520
    flat = {b.gap: b.modulus() for b in tension if b.gap and (b.axis, b.side) == ("X", "flat")}
    assert [round(flat[g]) for g in pb.GAPS] == [1046, 991, 842]
    bending = [b.modulus() for b in pb.coupons(DATA, "D790") if b.gap and b.side == "flat"]
    assert [round(v) for v in bending[:3]] == [710, 500, 436]
    shear = pb.coupons(DATA, "D5379")
    assert len(shear) == 34 and all(len(b.force) > 100 and b.force.max() > 0 for b in shear)
