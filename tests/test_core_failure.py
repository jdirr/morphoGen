"""The mechanisms of failure of cores of thin walls, and their maps over two sizes."""

import math

import numpy as np
import pytest

from morphogen.laminates import Laminate, Ply
from morphogen.laminates.holes import HoledPlate
from morphogen.lattices.core_failure import (
    FailureMap,
    core_mechanisms,
    failure_map,
    honeycomb_mechanisms,
)
from morphogen.lattices.cores import honeycomb_core

E, NU = 70e3, 0.3
L, H = 10.0, 20.0  # the walls of the hexagons, the height of the core
W = L * math.sqrt(3)


def metal(t):
    g = E / 2 / (1 + NU)
    return Laminate([(Ply("sheet", "metal", t, E1=E, E2=E, G12=g, nu12=NU, G13=g, G23=g,
                          density=2.7e-9, Xt=200.0), 0)])  # fmt: skip


def carbon(t):
    ply = Ply("carbon", "ud", t / 3, E1=65.4e3, E2=6.5e3, G12=3.1e3, nu12=0.3, G13=3.1e3,
              G23=2.5e3, density=1.55e-9, Xt=1527.5, Xc=1100.8, Yt=33.8, Yc=110.7, S=40.3,
              criterion="max_stress")  # fmt: skip
    return Laminate([(ply, 45), (ply, 0), (ply, -45)])


def test_honeycomb_of_sheets_by_hand():
    """Uniform stresses in the walls: the yield by the density along the cells, by the flows of
    the ribbons in shear; the walls across the ribbons buckle as plates in shear."""
    t = 0.1
    rho = 8 / 3 / math.sqrt(3) * t / L
    along = honeycomb_mechanisms(W, H, metal(t), "33")
    assert along["yield"] == pytest.approx(200 * rho, rel=1e-9)
    assert along["collapse"] == pytest.approx(math.sqrt(along["buckling"] * 200 * rho))
    # the inclined walls buckle before the ribbons, twice as thick: k = 4.00 (clamped at the
    # far faces two waves away, k a little above 4)
    plate = math.pi**2 * E / 12 / (1 - NU**2) * (t / L) ** 2 * rho
    assert 4.0 < along["buckling"] / plate < 5.0
    # the flow across the ribbons: that of the two inclined walls over their 3/2 L of cell
    across = honeycomb_mechanisms(W, H, metal(t), "31")
    assert across["yield"] == pytest.approx(200 / math.sqrt(3) * t / (1.5 * L), rel=1e-9)
    ribbons = honeycomb_mechanisms(W, H, metal(t), "23")
    assert ribbons["yield"] == pytest.approx(200 / math.sqrt(3) * 2 * t / W, rel=1e-9)
    # thick walls yield before they buckle
    thick = honeycomb_mechanisms(W, H, metal(2.0), "33")
    assert thick["buckling"] > thick["yield"] == thick["collapse"]


@pytest.mark.parametrize("component", ["33", "31", "23"])
def test_closed_forms_against_shells(component):
    """The joints hold the edges of the walls more than supports and less than clamps: the
    buckling of the shells lies between those of the two closed forms (3 % for the mesh). Along
    the ribbons, the uniform strain at the faces takes some of the flow off the inclined walls,
    which buckle that much later. The yield of the straight walls is close."""
    sign = -1.0 if component == "33" else 1.0
    core = honeycomb_core(W, H, metal(0.05), 1.0)
    shells = core_mechanisms(core, {component: sign})
    supported, clamped = (honeycomb_mechanisms(W, H, metal(0.05), component, edges=e)
                          for e in ("CSCS", "CCCC"))  # fmt: skip
    relief = 1.0
    if component == "23":  # the least flow of the inclined walls, over that of the closed form
        state = core.state({"23": 1.0})
        flow = np.abs(state.resultants.mean(axis=1)[:, 2]) / state.stress[3] / W
        near = core.shells.centres[:, 2] < 1.0
        inclined = np.array([core.wall_of(k) != "ribbon" for k in range(len(flow))])
        relief = 0.5 / flow[near & inclined].mean()
        assert 1.2 < relief < 5 / 3
    assert supported["buckling"] < shells["buckling"] < 1.03 * relief * clamped["buckling"]
    assert shells["yield"] == pytest.approx(supported["yield"], rel=0.2)


def test_holes_weaken_by_their_field():
    """The strength tested of a wall, over the stress at a distance from its hole and the factor
    of its width; the buckling does not see the hole."""
    lam = carbon(0.5)
    plain = honeycomb_mechanisms(W, H, lam, "33", strength=400.0)
    holed = honeycomb_mechanisms(W, H, lam, "33", hole=3.0, distance=1.0, strength=400.0)
    assert holed["buckling"] == plain["buckling"]
    ratio = holed["fibres break"] / plain["fibres break"]
    inclined = HoledPlate(lam, 3.0).strength(1.0, 1.0, width=L)
    # the ribbons, without holes, keep their strength: the walls are the same laminate here
    assert ratio == pytest.approx(inclined, rel=1e-6)
    shear = [honeycomb_mechanisms(W, H, lam, "31", hole=d, distance=1.0, strength=100.0)
             for d in (0.0, 2.0, 4.0)]  # fmt: skip
    breaks = [m["fibres break"] for m in shear]
    assert breaks[0] > breaks[1] > breaks[2] > breaks[0] / 4


def test_beyond_buckling():
    """Bent walls fail sooner than straight ones, and the core still carries more than at its
    buckling. A break that the buckled core has not reached by the end of its path is left out:
    the stress of the straight walls is never there."""
    core = honeycomb_core(W, H, carbon(0.09), 2.5, hole=2.5)
    straight = core_mechanisms(core, {"33": -1.0})
    bent = core_mechanisms(core, {"33": -1.0}, beyond=12)
    assert bent["buckling"] == straight["buckling"]
    for name in ("matrix cracks", "fibres break"):
        assert bent["buckling"] < bent[name] < 0.6 * straight[name]
    assert bent["matrix cracks"] < bent["fibres break"]
    short = core_mechanisms(core, {"33": -1.0}, beyond=6, reach=1.0)
    assert set(short) == {"buckling", "matrix cracks"}
    assert short["matrix cracks"] == pytest.approx(bent["matrix cracks"], rel=0.05)


def test_map_of_known_mechanisms():
    """Two mechanisms of known laws: the first, the stress and the line where they are equal."""
    x, y = np.linspace(0.1, 1.0, 10), np.linspace(1.0, 5.0, 9)

    def make(t, d):
        out = {"buckling": 100 * t**3, "fibres break": 50 * t / d}
        return out if t < 0.95 else out | {"yield": 1e-3}

    m = failure_map(make, x, y, names=("t", "d"))
    assert m.first()[0, 0] == "buckling" and m.first()[-1, 8] == "fibres break"
    assert np.all(m.first()[:, -1] == "yield") and m.shares()["yield"] == pytest.approx(0.1)
    two = ("buckling", "fibres break")
    assert sum(m.shares(two).values()) == pytest.approx(1.0)
    line = m.boundary(*two)
    exact = 0.5 / x**2
    inside = (exact > 1.0) & (exact < 5.0)
    np.testing.assert_allclose(line[inside], exact[inside], rtol=0.02)
    assert np.all(np.isnan(line[~inside]))
    np.testing.assert_allclose(m.stress(two)[2], np.minimum(100 * x**3, 25 * x))
    rows = m.rows()
    assert len(rows) == 90 and rows[0]["first"] == "buckling" and rows[0]["yield"] == math.inf
    with pytest.raises(ValueError, match="some of"):
        m.first(("creep",))
    with pytest.raises(ValueError, match="ascending"):
        failure_map(make, x[::-1], y)
    with pytest.raises(ValueError, match="no mechanism"):
        failure_map(lambda t, d: {}, x, y)
    empty = FailureMap(x[:2], y[:2], {"buckling": np.full((2, 2), np.inf)})
    assert np.all(empty.first() == "")


def test_plot_of_a_map(tmp_path):
    """Each field of the map holds the name of its mechanism; absent ones are not named."""
    pytest.importorskip("matplotlib")
    m = failure_map(lambda t, d: {"buckling": 100 * t**3, "fibres break": 50 * t / d,
                                  "crushing": 1e6},
                    np.linspace(0.1, 1.0, 8), np.linspace(1.0, 5.0, 8),
                    names=("thickness (mm)", "hole (mm)"))  # fmt: skip
    ax = m.plot(unit="MPa")
    names = {t.get_text(): t.get_position() for t in ax.texts if "MPa" not in t.get_text()}
    assert set(names) == {"buckling", "fibres break"}
    for name, (t, d) in names.items():
        assert name == ("buckling" if 100 * t**3 < 50 * t / d else "fibres break")
    assert ax.get_xlabel() == "thickness (mm)"
    ax.figure.savefig(tmp_path / "map.png")
    assert (tmp_path / "map.png").stat().st_size > 5000
    m.plot(among=("crushing",))
    # a mechanism that is first in two places has its name in each
    split = failure_map(lambda x, y: {"yield": abs(x - 0.5) + 1.0, "buckling": 1.25 * y},
                        np.linspace(0.0, 1.0, 9), np.array([0.99, 1.0, 1.01]))  # fmt: skip
    texts = [t.get_text() for t in split.plot().texts]
    assert texts.count("buckling") == 2 and texts.count("yield") == 1
