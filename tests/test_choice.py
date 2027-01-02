"""The solid and the cell chosen together: the pairs found again, against a search by hand."""

import numpy as np
import pytest

from morphogen.design import pixel_quadrants
from morphogen.homogenization import Material, any_solid, pixel_stiffness
from morphogen.library import default_library
from morphogen.optimization import CellCatalogue, choose, front

SOLIDS = {"soft": (2.0, 0.4, 1.0), "stiff": (70.0, 0.3, 2.7),
          "heavy": Material(young=200.0, poisson=0.3, density=7.8)}  # fmt: skip


@pytest.fixture(scope="module")
def cells():
    return pixel_quadrants(3)


@pytest.fixture(scope="module")
def catalogue(cells):
    return CellCatalogue.from_pixels(cells, quadrants=True, names=[f"cell {k}" for k in range(37)])


def test_target_found_again(catalogue, cells):
    """The stiffness of a cell of a solid, solved for this solid, gives back the pair, to the
    error of the mesh (the corners alone); with a free entry too."""
    for solid, index in (("soft", 12), ("stiff", 30)):
        young, poisson, _ = SOLIDS[solid]
        target = pixel_stiffness(cells[index], {1: Material(young=young, poisson=poisson)},
                                 quadrants=True)[0]  # fmt: skip
        for free in (False, True):
            if free:
                target[0, 1] = target[1, 0] = np.nan
            best = choose(catalogue, SOLIDS, target=target, count=3)
            assert (best[0].solid, best[0].index) == (solid, index)
            assert best[0].cell == f"cell {index}" and best[0].distance < 1e-6
            assert best[0].value <= best[1].value <= best[2].value
    far = choose(catalogue, SOLIDS, target=1e4 * np.eye(3), count=1)[0]
    assert far.solid == "heavy" and far.fraction == 1.0 and far.distance > 0.9


def test_least_mass(catalogue):
    """The lightest pair under limits, and stiffer than a stiffness in every strain, against every
    pair tried by hand."""
    limits = {"E1": (8.0, None), "E2": (8.0, 40.0), "nu12": (None, 0.31)}
    found = choose(catalogue, SOLIDS, limits=limits, count=500)
    by_hand = []
    for name, solid in _solids().items():
        p = catalogue.properties(*solid)
        for k in range(len(catalogue)):
            if p["E1"][k] >= 8 and 8 <= p["E2"][k] <= 40 and p["nu12"][k] <= 0.31:
                by_hand.append((p["density"][k], name, k))
    assert len(found) == len(by_hand) > 20
    assert [one.density for one in found] == pytest.approx([d for d, _, _ in sorted(by_hand)])
    least = np.diag([8.0, 8.0, 2.0])
    strong = choose(catalogue, SOLIDS, at_least=least, count=1)[0]
    assert np.linalg.eigvalsh(strong.stiffness - least)[0] >= 0
    for one in choose(
        catalogue, SOLIDS, limits={"density": (None, strong.density - 1e-9)}, count=900
    ):
        assert np.linalg.eigvalsh(one.stiffness - least)[0] < 0
    each = choose(catalogue, SOLIDS, limits={"E1": (0.1, None)}, per_solid=True)
    assert sorted(one.solid for one in each) == ["heavy", "soft", "stiff"]
    assert choose(catalogue, SOLIDS, limits={"E1": (1e3, None)}) == []
    stiffest = choose(catalogue, SOLIDS, objective="-E1", count=1)[0]
    assert stiffest.solid == "heavy" and stiffest.moduli["E1"] == pytest.approx(200.0)
    light = choose(catalogue, SOLIDS, objective=lambda p: -p["E1"] / p["density"], count=1)[0]
    assert light.solid == "stiff"  # 70/2.7 against 200/7.8 and 2


def _solids():
    heavy = SOLIDS["heavy"]
    return {**SOLIDS, "heavy": (heavy.young, heavy.poisson, heavy.density)}


def test_front(catalogue):
    """No pair of the lists is beaten by none of the front and absent from it."""
    edge = front(catalogue, SOLIDS, "density", "G12", limits={"E1": (0.01, None)})
    x = np.array([one.density for one in edge])
    y = np.array([one.moduli["G12"] for one in edge])
    assert np.all(np.diff(x) > 0) and np.all(np.diff(y) > 0)
    for solid in _solids().values():
        p = catalogue.properties(*solid)
        for d, g, e in zip(p["density"], p["G12"], p["E1"], strict=True):
            if e >= 0.01:
                assert np.any((x <= d + 1e-12) & (y >= g - 1e-12))


def test_library_and_space():
    """The materials of the library, in their units, and a catalogue of volumes."""
    metals = default_library().search(category="metal", has=("density", "young"))
    x, y, z = np.indices((12, 12, 12)) * np.pi / 6
    wavy = np.cos(x) + np.cos(y) + np.cos(z) > 0.2
    both = CellCatalogue(
        [any_solid(np.ones((4, 4, 4))), any_solid(wavy)], names=["dense", "porous"]
    )
    best = choose(both, metals, objective="-E1", units="GPa", count=1)[0]
    moduli = {e.name: e.value("young", "GPa") for e in metals}
    assert best.cell == "dense" and best.moduli["E1"] == pytest.approx(max(moduli.values()))
    assert best.stiffness.shape == (6, 6) and best.density > 1000
    assert (
        choose(both, ["epoxy"], units="GPa", limits={"fraction": (None, 0.9)})[0].cell == "porous"
    )


def test_files_and_refusals(catalogue, tmp_path):
    again = CellCatalogue.load(catalogue.save(tmp_path / "cells.npz"))
    assert again.names == catalogue.names and again.plane == "stress"
    assert again.stiffness(3.0, 0.2) == pytest.approx(catalogue.stiffness(3.0, 0.2))
    assert len(again) == 37
    for bad, words in (
        ({"target": np.eye(6)}, "3 x 3"),
        ({"at_least": np.full((3, 3), np.nan)}, "at_least"),
        ({"limits": {"E3": (0, 1)}}, "no property 'E3'"),
        ({"solids": {"a": (1.0, 0.3)}}, "density of 'a'"),
        ({"solids": {}}, "one at least"),
        ({"solids": ["silicon"], "objective": "distance"}, "distance"),
    ):
        with pytest.raises(ValueError, match=words):
            choose(catalogue, **{"solids": SOLIDS, **bad})
    with pytest.raises(ValueError, match="fraction"):
        CellCatalogue(catalogue.reference)
    with pytest.raises(ValueError, match="names"):
        CellCatalogue(catalogue.reference, fraction=0.5, names=["a"])
