"""Grain structures of ExaCA (:mod:`morphogen.io.exaca`): files laid out as ExaCA and Myna
write them, the orientations of the grains by their numbers and their axes, the parts of a
volume and its statistics against counts made voxel by voxel, and, where the dataset of
Oak Ridge National Laboratory is at hand, its volumes against their own colours.
"""

import base64
import os
import struct
import tracemalloc
import zlib
from pathlib import Path

import numpy as np
import pytest

from morphogen.homogenization.apparent import homogenize
from morphogen.homogenization.materials import Material
from morphogen.image import VoxelImage
from morphogen.io import exaca, read_exaca, read_vti, write_table, write_vti
from morphogen.io.vtk import vti_names
from morphogen.orientations import euler_to_matrix
from morphogen.texture import inverse_poles, pole_figure, poles

CELL = 2.5e-6  # m
CORNER = (0.1303, 0.0595, -0.0001425)  # m, the centre of the first voxel
VTI_TYPES = {"int32": "Int32", "float32": "Float32"}


def _rotations(n, seed=0):
    """Random proper rotations, by the QR decomposition of Gaussian matrices."""
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(n, 3, 3)))
    q *= np.sign(np.einsum("nii->ni", r))[:, None, :]
    q[np.linalg.det(q) < 0] *= -1
    return q


def _write_table(path, g):
    rows = "\n".join(",".join(f"{v:.9g}" for v in m.ravel()) for m in g)
    path.write_text(f"{len(g)}\n{rows}\n", encoding="ascii")
    return path


def _write_vtk(path, ids, binary=True):
    """The legacy file of ExaCA (CAprint.hpp): point data, big-endian, two arrays."""
    nx, ny, nz = ids.shape
    head = (
        "# vtk DataFile Version 3.0\nvtk output\n" + ("BINARY\n" if binary else "ASCII\n")
        + f"DATASET STRUCTURED_POINTS\nDIMENSIONS {nx} {ny} {nz}\n"
        + "ORIGIN " + " ".join(map(repr, CORNER)) + f"\nSPACING {CELL} {CELL} {CELL}\n"
        + f"POINT_DATA {ids.size}\n"
    )  # fmt: skip
    layers = np.broadcast_to(np.arange(nz), ids.shape)
    with open(path, "wb") as f:
        f.write(head.encode())
        for name, kind, dtype, values in (("LayerID", "short", ">i2", layers),
                                          ("GrainID", "int", ">i4", ids)):  # fmt: skip
            f.write(f"SCALARS {name} {kind} 1\nLOOKUP_TABLE default\n".encode())
            flat = values.ravel(order="F")
            f.write(flat.astype(dtype).tobytes() if binary else
                    " ".join(map(str, flat)).encode())  # fmt: skip
            f.write(b"\n")
    return path


def _inline(values, block=32768):
    """An array as VTK writes it in the text of a tag: its header of 64-bit integers and
    its compressed blocks, each of the two in base 64."""
    raw = values.tobytes()
    blocks = [zlib.compress(raw[k : k + block]) for k in range(0, len(raw), block)]
    head = struct.pack(f"<{3 + len(blocks)}Q", len(blocks), block, len(raw) % block,
                       *map(len, blocks))  # fmt: skip
    return (base64.b64encode(head) + base64.b64encode(b"".join(blocks))).decode()


def _write_vti(path, ids, name="Grain ID"):
    """The file of Myna: point data in the text of the tags, the numbers and the colours."""
    nx, ny, nz = ids.shape
    extent = f"0 {nx - 1} 0 {ny - 1} 0 {nz - 1}"
    rgb = np.random.default_rng(1).random((ids.size, 3), dtype=np.float32)
    path.write_text(
        '<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64"'
        ' compressor="vtkZLibDataCompressor">\n'
        f'  <ImageData WholeExtent="{extent}" Origin="{" ".join(map(repr, CORNER))}" '
        f'Spacing="{CELL:.7f} {CELL:.7f} {CELL:.7f}" Direction="1 0 0 0 1 0 0 0 1">\n'
        f'  <Piece Extent="{extent}">\n    <PointData>\n'
        f'      <DataArray type="Int32" Name="{name}" format="binary">\n'
        f"        {_inline(ids.ravel(order='F').astype('<i4'))}\n      </DataArray>\n"
        '      <DataArray type="Float32" Name="rgbZ" NumberOfComponents="3" format="binary">\n'
        f"        {_inline(rgb)}\n      </DataArray>\n"
        "    </PointData>\n    <CellData>\n    </CellData>\n"
        "  </Piece>\n  </ImageData>\n</VTKFile>\n",
        encoding="ascii",
    )
    return path


@pytest.fixture(scope="module")
def ids():
    """Grains of known numbers: from the substrate, nucleated, without material."""
    rng = np.random.default_rng(3)
    numbers = np.array([1, 2, 7, 8, 14, 15, 700, -1, -3, -7, -8, -4001, 0])
    blocks = rng.choice(numbers, size=(6, 5, 7))
    return blocks.repeat(2, 0).repeat(2, 1).repeat(2, 2).astype(np.int32)


@pytest.fixture(scope="module")
def volume(ids, tmp_path_factory):
    folder = tmp_path_factory.mktemp("exaca")
    table = _write_table(folder / "CrystalOrientationVectors.csv", _rotations(7))
    return read_exaca(_write_vti(folder / "r1.vti", ids), table)


# -- files ---------------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["vti", "vtk", "vtk in text", "vti with ExaCA's name"])
def test_files_as_exaca_and_myna_write_them(tmp_path, ids, layout):
    g = _rotations(7)
    table = _write_table(tmp_path / "vectors.csv", g)
    if layout.startswith("vti"):
        name = "GrainID" if "name" in layout else "Grain ID"
        path = _write_vti(tmp_path / "grains.vti", ids, name)
    else:
        path = _write_vtk(tmp_path / "grains.vtk", ids, binary="text" not in layout)
    v = read_exaca(path, table)
    assert v.shape == ids.shape and v.unit == "um"
    np.testing.assert_allclose(v.spacing, 2.5, rtol=1e-12)
    # the first voxel is centred on the origin of the file, in micrometres
    np.testing.assert_allclose(np.array(v.origin) + 1.25, np.array(CORNER) * 1e6, atol=1e-6)
    np.testing.assert_allclose(v.heights[[0, -1]], [-142.5, -142.5 + 2.5 * 13], atol=1e-6)
    # every voxel has its number back, none where there is no material
    np.testing.assert_array_equal(np.where(v.labels < 0, 0, v.numbers[v.labels]), ids)
    kept, size = np.unique(ids[ids != 0], return_counts=True)
    np.testing.assert_array_equal(v.numbers, kept)
    np.testing.assert_array_equal(v.size, size)
    np.testing.assert_array_equal(v.nucleated, kept < 0)
    # the orientation i of the table for the grains i, i + 7, i + 14... and -i (from 1)
    row = {1: 0, 2: 1, 7: 6, 8: 0, 14: 6, 15: 0, 700: 6, -1: 0, -3: 2, -7: 6, -8: 0, -4001: 3}
    for number, euler in zip(v.numbers, v.orientations, strict=True):
        np.testing.assert_allclose(euler_to_matrix(euler)[0], g[row[int(number)]], atol=1e-7)


def test_other_units_and_tables_given(tmp_path, ids):
    path = _write_vti(tmp_path / "grains.vti", ids)
    euler = np.array([[10.0, 20.0, 30.0], [200.0, 40.0, 50.0]])
    v = read_exaca(path, euler, unit="mm")
    np.testing.assert_allclose(v.spacing, 0.0025, rtol=1e-12)
    np.testing.assert_array_equal(v.orientations, euler[(np.abs(v.numbers) - 1) % 2])
    table = tmp_path / "CrystalOrientationEulerAnglesBungeZXZ.csv"
    table.write_text("2\n10.0 , 20.0 , 30.0 \n200.0 , 40.0 , 50.0 \n", encoding="ascii")
    np.testing.assert_array_equal(exaca.read_orientations(table), euler)


def test_the_rows_of_the_table_are_the_cube_axes_in_the_sample(tmp_path):
    """The three directions of a line are ⟨100⟩ axes of the crystal seen in the sample: poles
    of {100}, and the directions of the modulus ``1 / S11`` of a cubic crystal."""
    g = _rotations(1, seed=5)
    table = _write_table(tmp_path / "one.csv", g)
    v = read_exaca(_write_vtk(tmp_path / "one.vtk", np.ones((4, 4, 4), np.int32)), table)
    found = poles(v.orientations, (1, 0, 0))[0]
    for axis in g[0]:
        assert np.abs(found @ axis).max() == pytest.approx(1.0, abs=1e-8)
    c = np.zeros((6, 6))
    c[:3, :3] = 138.0
    c[[0, 1, 2], [0, 1, 2]] = 205.0
    c[[3, 4, 5], [3, 4, 5]] = 126.0
    cell = v.microstructure(periodic=True)
    out = homogenize(cell.voxelize(), {1: Material(stiffness=c)}, properties=("stiffness",),
                     grains=cell.labels().data, orientations=v.orientations)  # fmt: skip
    s = np.linalg.inv(np.asarray(out["stiffness.periodic"]["tensor"]))
    softest = 1.0 / np.linalg.inv(c)[0, 0]
    for x, y, z in g[0]:
        n = np.array([x * x, y * y, z * z, y * z, x * z, x * y])  # (stress; engineering shears)
        assert 1.0 / (n @ s @ n) == pytest.approx(softest, rel=1e-6)
    assert 1.0 / s[2, 2] > 1.05 * softest  # (another direction of the sample is stiffer)


def test_tables_and_files_that_are_not_those_of_exaca(tmp_path, ids):
    path = _write_vti(tmp_path / "grains.vti", ids)
    good = _write_table(tmp_path / "good.csv", _rotations(3))

    def table(text):
        out = tmp_path / "table.csv"
        out.write_text(text, encoding="ascii")
        return out

    for text, message in (("2\n1,0,0,0,1,0,0,0,1\n", "2 orientations announced, 1 read"),
                          ("1\n1,0,0,0,1,0,0,0,-1\n", "right-handed"),
                          ("1\n1,0,0,0,1,0,0,0,2\n", "right-handed"),
                          ("1\n0.2,0.3,1.0\n", "colours"),
                          ("1\n1,2\n", "9 .directions. or 3"),
                          ("phi1,Phi,phi2\n1,2,3\n", "not a table")):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            read_exaca(path, table(text))
    with pytest.raises(ValueError, match="no array 'PhaseID'"):
        read_exaca(path, good, name="PhaseID")
    with pytest.raises(ValueError, match="unit"):
        read_exaca(path, good, unit="nm")
    with pytest.raises(ValueError, match=r"\.vtk or \.vti"):
        read_exaca(tmp_path / "grains.mhd", good)
    image = VoxelImage(np.ones((3, 3, 3), np.float32), name="GrainID")
    with pytest.raises(ValueError, match="numbers of grains"):
        read_exaca(write_vti(tmp_path / "real.vti", image), good)
    with pytest.raises(ValueError, match="Bunge angles"):
        read_exaca(path, np.ones((4, 2)))


def test_numbers_spread_far_apart():
    """The two ways of labelling (a table of the numbers, a sort) give the same."""
    rng = np.random.default_rng(0)
    few = rng.choice([-42_218_748, -5, 0, 3, 80_478_408], size=(9, 8, 7)).astype(np.int32)
    dense = rng.integers(-20, 20, size=(9, 8, 7), dtype=np.int32)
    for ids in (few, dense, dense[dense > 0].reshape(1, 1, -1), np.zeros((2, 2, 2), np.int32)):
        labels, numbers, size = exaca._relabel(ids)
        kept, counts = np.unique(ids[ids != 0], return_counts=True)
        np.testing.assert_array_equal(numbers, kept)
        np.testing.assert_array_equal(size, counts)
        assert labels.dtype == np.int32 and labels.shape == ids.shape
        assert np.array_equal(labels < 0, ids == 0)
        np.testing.assert_array_equal(numbers[labels[labels >= 0]], ids[ids != 0])


# -- parts and statistics --------------------------------------------------------------------


def test_parts_of_a_volume(volume, ids):
    x0, y0, z0 = volume.origin
    part = volume.crop(x=(x0 + 5.0, x0 + 15.0), z=(z0 + 8.75, z0 + 21.25))
    # the voxels 2 to 5 along x; 3 to 8 along z, whose first and last centres are on the bounds
    inside = ids[2:6, :, 3:9]
    np.testing.assert_array_equal(np.where(part.labels < 0, 0, part.numbers[part.labels]), inside)
    np.testing.assert_allclose(part.origin, (x0 + 5.0, y0, z0 + 7.5), atol=1e-9)
    kept, size = np.unique(inside[inside != 0], return_counts=True)
    np.testing.assert_array_equal(part.numbers, kept)
    np.testing.assert_array_equal(part.size, size)
    of = {int(n): e for n, e in zip(volume.numbers, volume.orientations, strict=True)}
    np.testing.assert_array_equal(part.orientations, [of[int(n)] for n in kept])
    trimmed = volume.trim(sides=5.0, bottom=2.5, top=7.4)
    np.testing.assert_array_equal(
        np.where(trimmed.labels < 0, 0, trimmed.numbers[trimmed.labels]), ids[2:-2, 2:-2, 1:-3]
    )
    np.testing.assert_allclose(trimmed.origin, (x0 + 5.0, y0 + 5.0, z0 + 2.5), atol=1e-9)
    assert volume.crop().count == volume.count
    with pytest.raises(ValueError, match="no voxel for z"):
        volume.crop(z=(1000.0, 2000.0))
    with pytest.raises(ValueError, match="nothing left"):
        volume.trim(sides=20.0)
    with pytest.raises(ValueError, match="zero or more"):
        volume.trim(top=-1.0)


def test_statistics_against_counts(volume, ids, tmp_path):
    voxel = 2.5**3
    kept, size = np.unique(ids[ids != 0], return_counts=True)
    d = (6.0 * size * voxel / np.pi) ** (1.0 / 3.0)
    out = volume.summary()
    assert out["grains"] == len(kept) and out["unit"] == "um"
    np.testing.assert_allclose(out["extent"], np.array(ids.shape) * 2.5)
    assert out["mean_diameter"] == pytest.approx(d.mean(), rel=1e-12)
    assert out["mean_diameter_by_volume"] == pytest.approx(np.average(d, weights=size), rel=1e-12)
    assert out["nucleated_grains"] == pytest.approx(np.mean(kept < 0), rel=1e-12)
    share = np.sum(ids < 0) / np.sum(ids != 0)
    assert out["nucleated_fraction"] == pytest.approx(share, rel=1e-12)
    # the grains that share an orientation weigh together: the figure of all of them
    assert len(np.unique(volume.orientations, axis=0)) < volume.count
    one = pole_figure(volume.orientations, (1, 1, 0), weights=volume.volumes)
    assert out["pole_figures"]["110"] == pytest.approx(one.maximum, rel=1e-9)
    table = volume.table()
    assert len({len(column) for column in table.values()}) == 1
    assert table["volume"].sum() == pytest.approx(np.sum(ids != 0) * voxel)
    lines = write_table(tmp_path / "grains.csv", table).read_text().splitlines()
    assert lines[0].split(",") == list(table) and len(lines) == 1 + len(kept)
    assert [int(float(line.split(",")[0])) for line in lines[1:]] == kept.tolist()
    profile = volume.profile()
    for k in range(ids.shape[2]):
        layer = ids[:, :, k][ids[:, :, k] != 0]
        assert profile["grains"][k] == len(np.unique(layer))
        assert profile["mean_area"][k] == pytest.approx(len(layer) * 6.25 / len(np.unique(layer)))
        assert profile["nucleated"][k] == pytest.approx(np.mean(layer < 0))
    np.testing.assert_allclose(profile["z"], volume.heights)


def test_layers_without_material(tmp_path):
    ids = np.ones((3, 3, 4), np.int32)
    ids[:, :, 3] = 0
    v = read_exaca(_write_vtk(tmp_path / "top.vtk", ids), np.array([[0.0, 0.0, 0.0]]))
    profile = v.profile()
    assert profile["grains"].tolist() == [1, 1, 1, 0]
    assert np.isnan(profile["mean_area"][3]) and np.isnan(profile["nucleated"][3])
    empty = v.crop(z=(v.heights[3], v.heights[3]))
    assert empty.count == 0 and empty.nucleated_fraction == 0.0
    with pytest.raises(ValueError, match="without grains"):
        empty.summary()
    assert v.microstructure().voxelize().data.sum() == 27


def test_section_as_a_map_of_grains(volume, ids):
    z = volume.heights[5]
    grains = volume.section(z)
    layer = ids[:, :, 5]
    # seen from above: the first axis to the right, the second upwards
    numbers = np.unique(layer[layer != 0])
    image = np.where(grains.labels < 0, 0, numbers[grains.labels])
    np.testing.assert_array_equal(image, layer.T[::-1])
    assert image[-1, 0] == layer[0, 0] and image[0, 0] == layer[0, -1]
    assert grains.areas.sum() == pytest.approx(np.sum(layer != 0) * 6.25)
    assert volume.profile()["mean_area"][5] == pytest.approx(grains.areas.mean())
    # the polycrystal of the section is the layer of that of the volume, in the same axes
    flat = grains.microstructure()
    of = {int(n): e for n, e in zip(volume.numbers, volume.orientations, strict=True)}
    for i, j in ((0, 0), (11, 0), (4, 7), (9, 9)):
        label = flat.cell_labels[i, j, 0]
        if layer[i, j] == 0:
            assert label == -1
        else:
            np.testing.assert_array_equal(flat.orientations[label], of[int(layer[i, j])])
    summary = grains.summary()
    assert summary["phases"][0]["grains"] == len(numbers)
    with pytest.raises(ValueError, match="a height from"):
        volume.section(1e4)


def test_polycrystal_for_the_solvers(volume, ids):
    cell = volume.microstructure()
    assert not cell.domain.periodic and cell.domain.unit == "um"
    np.testing.assert_allclose(cell.domain.lower, volume.origin)
    np.testing.assert_array_equal(cell.voxelize().data, ids != 0)
    np.testing.assert_array_equal(cell.labels().data, volume.labels)
    coarse = cell.labels((6, 5, 7)).data  # (the blocks of the fixture, one voxel each)
    np.testing.assert_array_equal(coarse, volume.labels[1::2, 1::2, 1::2])


# -- names of the arrays of a .vti file ----------------------------------------------------


def test_names_of_the_arrays(tmp_path, ids):
    assert vti_names(_write_vti(tmp_path / "text.vti", ids)) == ["Grain ID"]
    images = [VoxelImage(np.random.default_rng(k).random((40, 40, 40)), name=name)
              for k, name in enumerate(("phase", "s_11", "grain"))]  # fmt: skip
    for compress in (True, False):
        path = write_vti(tmp_path / f"appended_{compress}.vti", images, compress=compress)
        assert vti_names(path) == ["phase", "s_11", "grain"]
        assert [image.name for image in read_vti(path)] == vti_names(path)
    both = tmp_path / "both.vti"
    array = '<DataArray type="Int8" Name="{}" {} format="ascii">1</DataArray>'
    both.write_text(
        '<VTKFile type="ImageData"><ImageData WholeExtent="0 1 0 1 0 1">'
        f"<FieldData>{array.format('time', '')}</FieldData><Piece Extent='0 1 0 1 0 1'>"
        f"<PointData>{array.format('point', '')}</PointData><CellData>"
        f"{array.format('vector', 'NumberOfComponents=' + chr(34) + '3' + chr(34))}"
        f"{array.format('cell', '')}</CellData></Piece></ImageData></VTKFile>",
        encoding="ascii",
    )
    assert vti_names(both) == ["cell", "point"]  # (the cells first, scalars alone)
    for text in ("<VTKFile><PolyData></PolyData></VTKFile>", "<VTKFile><ImageData>", "# vtk"):
        both.write_text(text, encoding="ascii")
        with pytest.raises(ValueError, match="not a VTK XML"):
            vti_names(both)


def test_names_without_keeping_the_values(tmp_path):
    """The values in the text of a file of several megabytes are read past, not kept (each
    piece read used to be joined to those before it and the whole searched again)."""
    ids = np.random.default_rng(0).integers(1, 2**31 - 1, size=(110, 110, 110), dtype=np.int32)
    path = _write_vti(tmp_path / "large.vti", ids)
    size = path.stat().st_size
    assert size > 1.5e7
    tracemalloc.start()
    try:
        assert vti_names(path) == ["Grain ID"]
        assert tracemalloc.get_traced_memory()[1] < 1e6 < size / 10
    finally:
        tracemalloc.stop()


# -- the dataset of Oak Ridge National Laboratory --------------------------------------------


@pytest.mark.skipif(not os.environ.get("MORPHOGEN_EXACA_DATA"),
                    reason="the folder of the dataset 10.13139/ORNLNCCS/2526204")  # fmt: skip
@pytest.mark.parametrize(
    "name, grains, in_section, nucleated",
    [("r1_P22", 425, 106, 110_207), ("r1_P61", 1360, 225, 1_114_030), ("r1_P63", 384, 135, 54),
     ("r2_P22", 176_949, 2150, 21_844_129), ("r2_P61", 506_852, 6129, 23_003_748),
     ("r2_P63", 241_489, 4144, 22_917_202)],
)  # fmt: skip
def test_dataset(name, grains, in_section, nucleated):
    """The volumes of the dataset: their grains in a window (the central 0.75 mm, 0.25 to
    0.95 mm above the substrate), counted beforehand with NumPy alone, and their orientations
    against the colours of the file (the direction of the crystal along the build direction),
    whatever the key of the colours: two crystals of neighbouring directions have
    neighbouring colours."""
    from scipy.spatial import cKDTree

    from morphogen.io.vtk import _array_values, _read_xml_arrays

    folder = Path(os.environ["MORPHOGEN_EXACA_DATA"])
    path = folder / f"{name}_grainid_rgbz.vti"
    v = read_exaca(path, folder / "GrainOrientationVectors.csv")
    x, y, _ = v.origin
    part = v.crop(x=(x + 126, x + 877.6), y=(y + 126, y + 877.6), z=(250, 950))
    assert part.shape == (301, 301, 281) and part.count == grains
    assert part.section(897.5).count == in_section
    assert part.size[part.nucleated].sum() == nucleated

    root, *how = _read_xml_arrays(path)
    colours = next(a for a in root.iter("DataArray") if a.get("Name") == "rgbZ")
    rgb = _array_values(colours, v.labels.size, *how).reshape(-1, 3)
    picked = np.random.default_rng(0).integers(0, v.labels.size, 200_000)
    grain = v.labels.transpose(2, 1, 0).reshape(-1)[picked]
    directions = inverse_poles(v.orientations[grain], (0, 0, 1))
    directions, first = np.unique(np.round(directions, 9), axis=0, return_index=True)
    rgb = rgb[picked][first]
    nearest = cKDTree(directions).query(directions, k=2)[1][:, 1]
    gap = np.abs(rgb - rgb[nearest]).max(axis=1)
    assert len(rgb) > 1000 and np.median(gap) < 0.02 and np.quantile(gap, 0.95) < 0.06
