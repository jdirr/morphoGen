"""The printed gyroids, diamonds and primitives of Justino Netto et al. (2024) and Saleh et al.
(2022) (morphogen.validation.printed_gyroids): their walls, and the computations kept."""

import numpy as np
import pytest

from morphogen.models.tpms import wall_fraction
from morphogen.validation import printed_gyroids as pg


def test_the_tests_and_their_walls():
    """Nine cubes and eighteen towers; the walls that give the measured density, those of the
    blocks a third thinner than drawn."""
    assert len(pg.BLOCKS) == 9 and len(pg.TOWERS) == 18
    assert [t.density for t in pg.BLOCKS[:2]] == pytest.approx([0.1653, 0.1270], abs=1e-4)
    for test in pg.BLOCKS[::3] + pg.TOWERS[::6]:
        assert wall_fraction(test.surface, test.wall, test.cell) == pytest.approx(test.density)
    thinner = [t.wall / t.drawn for t in pg.BLOCKS]
    assert 0.60 < min(thinner) and max(thinner) < 0.70


@pytest.mark.parametrize(
    ("kind", "surface", "place"),
    [("cubes", "gyroid", 3), ("filament", "schwarz_d", 1), ("filament", "schwarz_p", 1)],
)
def test_the_computations_kept(kind, surface, place):
    """The modulus, the strength and the tension across the layers of one density of each surface
    are those of the table."""
    density, modulus, strength, tension = (row[place] for row in pg.COMPUTED[kind][surface])
    solid = pg.CUBES if kind == "cubes" else pg.FILAMENT
    pressed = pg.press(surface, density, solid)
    assert pressed.strain[-1] == pytest.approx(pg.LIMIT)
    assert pressed.modulus / solid.modulus == pytest.approx(modulus, rel=2e-3)
    assert pressed.strength / solid.strength == pytest.approx(strength, rel=2e-3)
    assert pg.layer_tension(surface, density) == pytest.approx(tension, rel=5e-3)


def test_predictions():
    """Between the densities computed, power laws; a design of a density computed has its value;
    the limit loads of the gyroid are above the strengths of the cell pressed, by a tenth or so."""
    table = np.asarray(pg.COMPUTED["filament"]["gyroid"])
    test = pg.PrintedTest("gyroid", 8.0, 0.27, 250.0, 7.0, pg.FILAMENT)
    assert pg.predicted(test) == pytest.approx((2865.0 * table[1, 1], 56.0 * table[2, 1]))
    assert pg.tension_at_strength(test) == pytest.approx(7.0 * table[3, 1])
    limit = pg.GYROID.at(table[0]).plastic
    assert np.all((limit / table[2] > 1.05) & (limit / table[2] < 1.2))
    with pytest.raises(ValueError, match="share"):
        pg.layer_tension("gyroid", 0.2, share=1.0)
