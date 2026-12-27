"""Texture files of popLA (``io.popla``): a pole figure and discrete grains written here in their
fixed columns, read back."""

import numpy as np
import pytest

from morphogen.io.popla import read_grains, read_pole_figures


def _figure(plane, density, *, ring=1, first=1, axes=(1, 2, 3), scale=100, last=90.0):
    head = f"{plane:^5s}{5.0:5.1f}{last:5.1f}{5.0:5.1f}{360.0:5.1f}"
    head += "".join(f"{v:2d}" for v in (ring, first, *axes)) + f"{scale:5d}{0:5d}"
    lines = ["a sheet, 1st of January", head]
    for values in np.round(density * scale).astype(int):
        lines += [" " + "".join(f"{v:4d}" for v in values[k : k + 18]) for k in range(0, 72, 18)]
    return "\n".join(lines) + "\n\n"


@pytest.mark.parametrize("end", ["\n", "\r\n", "\r"])
def test_pole_figures(tmp_path, end):
    rng = np.random.default_rng(0)
    first, second = rng.integers(0, 999, (2, 19, 72)) / 100
    second[3, 4] = 12.34  # four digits, touching their neighbour
    text = (_figure("110", first) + _figure("200", second)).replace("\n", end)
    path = tmp_path / "sheet.epf"
    path.write_bytes(text.encode())
    a, b = read_pole_figures(path)
    assert a.indices == (1, 1, 0) and b.indices == (2, 0, 0) and a.title.startswith("a sheet")
    np.testing.assert_allclose(a.density, first)
    np.testing.assert_allclose(b.density, second)
    assert a.polar[[0, -1]].tolist() == [0, 90] and a.azimuth[[0, -1]].tolist() == [0, 355]
    d = a.directions()
    np.testing.assert_allclose(d[0, 5], (0, 0, 1), atol=1e-15)
    np.testing.assert_allclose(d[18, 18], (0, 1, 0), atol=1e-15)  # the azimuth from 1 to 2
    # the areas integrate over the hemisphere: the mean of cos^2 is a third
    assert a.areas().sum() == pytest.approx(1.0)
    assert (a.areas() * d[..., 2] ** 2).sum() == pytest.approx(1 / 3, rel=2e-3)
    assert read_pole_figures(path.read_bytes())[1].indices == (2, 0, 0)


def test_the_marks_of_a_pole_figure():
    density = np.ones((18, 72))
    (figure,) = read_pole_figures(_figure("211", density, ring=0, first=0, last=80.0).encode())
    assert figure.polar[0] == 2.5 and figure.polar[-1] == 77.5 and figure.azimuth[0] == 2.5
    (figure,) = read_pole_figures(_figure("211", np.ones((19, 72)), scale=50).encode())
    assert figure.density[0, 0] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="axes"):
        read_pole_figures(_figure("211", np.ones((19, 72)), axes=(2, 1, 3)).encode())
    with pytest.raises(ValueError, match="no pole figure"):
        read_pole_figures(b"\n\n")
    with pytest.raises(ValueError, match="three digits"):
        read_pole_figures(b"title\nno plane\n")


def test_discrete_grains():
    text = "title\ndummy\ndummy\nB\t3\n10 20 30 1.0\n-40.5 50 60 2.0\n1 2 3 1.0\n"
    angles, shares = read_grains(text.encode())
    np.testing.assert_allclose(angles[1], (-40.5, 50, 60))
    np.testing.assert_allclose(shares, (0.25, 0.5, 0.25))
    with pytest.raises(ValueError, match="announced"):
        read_grains(text.replace("\t3", "\t4").encode())
    with pytest.raises(ValueError, match="Bunge"):
        read_grains(text.replace("B\t3", "K\t3").encode())
