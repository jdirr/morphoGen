"""The blocks of printed 316L cells (morphogen.validation.steel_blocks): the table of the paper
against itself, the offset that gives the weighed density, and the crush of the Schwarz P sheet,
free and held (theory notes, §479)."""

import numpy as np
import pytest

from morphogen.homogenization import energy_absorption
from morphogen.printing import as_built_part
from morphogen.validation import steel_blocks as sb
from morphogen.validation.printed_lattices import steel_surface


def test_the_table():
    """Thirteen blocks; the drawn densities are those of the parts within 1 % of density, the
    weighed ones are not; the densification strains that the energies give are those of a test
    to one half at most."""
    assert len(sb.BLOCKS) == 13 and set(k[0] for k in sb.BLOCKS) == set(sb.SHARES)
    for (pattern, lattice), block in sb.BLOCKS.items():
        assert 1.3 < block.surplus < 1.7
        if pattern != "uniform":
            assert sb.mixed(pattern, lattice, "drawn") == pytest.approx(block.drawn, abs=0.0085)
        end = block.energy * block.weighed * sb.DENSITY / block.plateau
        assert 0.39 < end < 0.51
    gaps = [b.weighed - sb.mixed(*k) for k, b in sb.BLOCKS.items() if k[0] != "uniform"]
    assert max(gaps) > 0.03


def test_the_offset_of_the_weighed_density():
    """The sheet drawn, moved by the offset found, has the density weighed; without the metal
    under the overhangs the offset is larger, by the mean of that metal over the surface."""
    block = sb.BLOCKS["uniform", "P"]
    with_dross, without = (sb.printed_offset(shape=48, dross=d) for d in (True, False))
    assert 0.04 < with_dross < without < 0.075
    surface = steel_surface("316L").replace(offset=with_dross)
    built = as_built_part(sb.primitive(block.drawn), surface, shape=48)
    assert built.data.mean() == pytest.approx(block.weighed, abs=2e-3)


def _crushed(density, compression, **options):
    path = sb.crush(density, compression, size=1.2, **options)
    assert path.strain[-1, 2] == pytest.approx(-compression)
    curve = energy_absorption(path.strain[:, 2], path.stress[:, 2])
    return float(curve.stress[-1]), path.strain[-1, :2]


@pytest.mark.slow
def test_the_crush_of_the_sheet():
    """At 2 % of compression on a coarse mesh: 41.7 MPa at the density weighed within 3 %, and 72.7
    held on its sides, whose lateral strains stay zero while the free sheet spreads."""
    free, across = _crushed(0.2412, 0.02)
    assert free == pytest.approx(41.7, rel=0.03) and across.min() > 0.004
    held, across = _crushed(0.2412, 0.02, held=True)
    assert held == pytest.approx(72.7, rel=0.03) and np.allclose(across, 0.0, atol=1e-12)
    with pytest.raises(ValueError, match="compression"):
        sb.crush(0.2, 1.2)


@pytest.mark.slow
def test_the_crush_at_the_density_drawn():
    """28.6 MPa at 5 % of compression within 4 %."""
    assert _crushed(0.1808, 0.05)[0] == pytest.approx(28.6, rel=0.04)


def test_the_symmetry_of_the_eighth():
    """The eighth of the cell is an eighth: the images of the two agree voxel for voxel."""
    cell = sb.primitive(0.2412).voxelize(40).data
    eighth = sb.primitive(0.2412, eighth=True).voxelize(20).data
    whole = np.concatenate([eighth, eighth[::-1]], axis=0)
    whole = np.concatenate([whole, whole[:, ::-1]], axis=1)
    whole = np.concatenate([whole, whole[:, :, ::-1]], axis=2)
    assert np.array_equal(whole, cell)
