"""Toolpaths read from AutomationML (morphogen.io.automationml): files written here as the
planners of three machines lay them out (elements named by their class or by their name,
the names of the parameters in either case, with and without a namespace), read back to
the points, speeds, powers and dwells written, in mm, mm/s, W and s; and the files
refused."""

import numpy as np
import pytest

from morphogen.io import read_automationml

SQUARE = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 5.0], [0.0, 5.0], [0.0, 0.0]])


def attribute(name, value, unit=None) -> str:
    unit = f' Unit="{unit}"' if unit else ""
    return f'<Attribute Name="{name}"{unit}><Value>{value}</Value></Attribute>'


def element(name, *inside, ref=None) -> str:
    ref = f' RefBaseSystemUnitPath="SystemUnitClassLib/{ref}"' if ref else ""
    return f'<InternalElement Name="{name}"{ref}>{"".join(inside)}</InternalElement>'


def track(k, points, z, *attributes, classes=True, unit="mm", angles=(0, 0, 0)) -> str:
    rows = [
        element(f"Point{i}", attribute("X", x, unit), attribute("Y", y, unit),
                attribute("Z", z, unit), *(attribute(a, v, "º") for a, v in
                                           zip(("Rx", "Ry", "Rz"), angles, strict=True)),
                ref="PointSystemUnitClass" if classes else None)
        for i, (x, y) in enumerate(points)
    ]  # fmt: skip
    return element(f"Track{k}", element("Geometry", *rows),
                   element("Track Process Parameters", element("Track Laser Powder", *attributes)),
                   ref="TrackSystemUnitClass" if classes else None)  # fmt: skip


def caex(*inside, namespace="") -> str:
    library = ('<SystemUnitClassLib Name="SystemUnitClassLib"><SystemUnitClass '
               'Name="LayerSystemUnitClass"><InternalElement Name="Tracks"/></SystemUnitClass>'
               "</SystemUnitClassLib>")  # fmt: skip
    return (f'<?xml version="1.0" encoding="UTF-8"?><CAEXFile{namespace} FileName="a.aml">'
            f'<InstanceHierarchy Name="hierarchy">{"".join(inside)}</InstanceHierarchy>'
            f"{library}</CAEXFile>")  # fmt: skip


def test_layers_tracks_and_parameters(tmp_path):
    """Two layers of one and two tracks: their points, heights and orientations, the
    speeds and powers of the tracks, the dwells and parameters of the layers."""
    layers = []
    for k, z in enumerate((0.0, 0.7)):
        tracks = [track(1, SQUARE, z, attribute("Laser Power", 850, "W"),
                        attribute("Velocity", 6, "mm/s"), angles=(0, 5, 90))]  # fmt: skip
        if k:
            tracks.append(track(2, SQUARE[:2] + 1.0, z + 0.1, attribute("Laser Power", 650, "W")))
        layers.append(element(f"Layer{k + 1}", element("Layer Process Parameters", element(
            "Layer Laser Powder", attribute("Dwell Time", 2 * k, "s"),
            attribute("Powder Feed Rate", 8, "g/min"))), element("Tracks", *tracks),
            ref="LayerSystemUnitClass"))  # fmt: skip
    path = tmp_path / "wall.aml"
    path.write_text(caex(*layers), encoding="utf-8-sig")  # with a byte order mark, as met
    data = read_automationml(path)
    low, high = data["layers"]
    assert data["unit"] == "mm" and data["dwells"] == [0.0, 2.0] and data["parameters"] == {}
    assert low["z"] == 0.0 and high["z"] == pytest.approx(0.8)
    assert len(low["paths"]) == 1 and len(high["paths"]) == 2
    np.testing.assert_array_equal(low["paths"][0], SQUARE)
    np.testing.assert_array_equal(high["paths"][1], SQUARE[:2] + 1.0)
    np.testing.assert_array_equal(high["heights"][0], [0.7] * 5)
    np.testing.assert_array_equal(low["orientations"][0], [[0, 5, 90]] * 5)
    assert high["speeds"] == [6.0, None] and high["powers"] == [850.0, 650.0]
    assert low["layer_parameters"]["powder feed rate"] == (8.0, "g/min")
    assert low["parameters"][0]["laser power"] == (850.0, "W")


def test_other_programs(tmp_path):
    """The layers below another element, parameters of the whole file, elements known by
    their names alone, a namespace, empty and text values, and other units."""
    general = element("Generic WAAM Parameters", element(
        "Process Parameters", attribute("Transfer method", "SA"), attribute("Dwell time", 5, "s"),
        '<Attribute Name="Torch"><Value/></Attribute>'))  # fmt: skip
    current = '<Attribute Name="Current" Unit="A"><Value/></Attribute>'
    velocity = attribute("Velocity", 36, "cm/min")
    metres = track(1, SQUARE / 1e3, 0.002, velocity, current, classes=False, unit="m")
    layers = element("Layers", element("Layer1", element("Tracks", metres)))
    path = tmp_path / "arc.aml"
    path.write_text(
        caex(general, layers, namespace=' xmlns="http://www.dke.de/CAEX"'), encoding="utf-8"
    )
    data = read_automationml(path)
    (only,) = data["layers"]
    assert data["parameters"] == {"transfer method": ("SA", None), "dwell time": (5.0, "s"),
                                  "torch": (None, None)}  # fmt: skip
    np.testing.assert_allclose(only["paths"][0], SQUARE)
    assert only["z"] == pytest.approx(2.0)
    assert only["speeds"] == [pytest.approx(6.0)] and only["powers"] == [None]
    assert only["parameters"][0]["current"] == (None, "A") and data["dwells"] == [None]


def test_files_refused(tmp_path):
    path = tmp_path / "bad.aml"
    good = element("Layer1", element("Tracks", track(1, SQUARE, 0.0)), ref="LayerSystemUnitClass")
    for text, message in (
        ("<CAEXFile><Instance", "not well-formed"),
        ("<html/>", "not an AutomationML file"),
        ('<!DOCTYPE a [<!ENTITY b "c">]><CAEXFile/>', "document type"),
        (caex(element("Layer1", ref="LayerSystemUnitClass")), "no layer with a track"),
        (caex(good.replace('<Attribute Name="Y" Unit="mm"><Value>5.0</Value></Attribute>', "", 1)),
         "'Point2' has no number Y"),
        (caex(good.replace('Unit="mm"', 'Unit="ell"')), "unit 'ell'"),
    ):  # fmt: skip
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            read_automationml(path)
