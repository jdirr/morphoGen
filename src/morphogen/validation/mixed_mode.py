"""The five mixed-mode crack propagation tests of the CARPIUC benchmark (Poncelet 2018, 2019),
shipped with their source, their licence and how they were processed.

**The tests.** Two blocks of mortar 200 × 200 × 50 mm, of the batch of the notched beams of
:mod:`morphogen.validation.mortar`, glued between the plates of a hexapod: the lower plate is
fixed and the upper one moves in the plane of the faces by combinations of a vertical
translation (tension), a horizontal one (shear) and a rotation (a gradient of the vertical
displacement), at about 0.01 µm/s, changed by hand when the crack has run far enough. The
first block has one notch 25 mm long and 5 mm wide sawn at mid-height in one side: its crack
starts in tension and shear, is turned three times by changing the sign of the shear at a
constant tension, and branches. The second has two notches 40 mm long, one in each side: a
crack starts from one notch, then (the loading unloaded and reversed) one from the other, and
the two link up. Two cameras film the two faces every 5 s, and the digital image correlation
of every 10th image (every 20th in the second test) gives the displacements of its nodes, in
particular those on two lines 150 mm apart, the upper and lower edges of a section 200 ×
150 mm on which the benchmark asks the simulations to prescribe them (the "resized sample").
A passive hexapod measures the forces and the torques, within 80 N and 20 N m, the torques
about the centre of the upper face of the block. :data:`MIXED_MODE_TESTS` holds the geometry,
the mortar and these uncertainties, with the pages of the description where they are.

Poncelet (2019) published three more blocks of the same mortar, tested on the same machine and
measured in the same way, each with two notches, one in each side. Test 3 (IT1 of the record)
has notches 25 mm long: a rotation with a shear starts a crack, which jumps, the shear is
reversed to turn it, then the centre of the rotation moves to one side. Test 4 (P4) has
notches 40 mm long and pulls and shears the block in proportion up to its failure, as the
test 6a of Nooru-Mohamed (1992). Test 5 (NP2), same notches, shears the block first, then
pulls it at a constant shear displacement, up to its failure, close to his test 5. Tests 1
and 2 are IT3 and IT2 of the same records, whose files of them are the same to the byte.

**The data shipped** (``data/mixed_mode_tests.csv``): every correlated image of the five
tests, 668, 228, 281, 92 and 335, none left out. For each, its number and time, the motion
of the two edges seen on each face, the shear and tensile forces and the torque about the
normal to the faces:

* the edges: each file of boundary conditions gives, image after image, the two displacements
  (in mm: p. 7 and the values say so, against the "micrometre" of p. 8) of 49 to 66 nodes of
  the correlation along the edge, from about -95 to 94 mm (44 to 65 in the tests 3 to 5).
  morphoGen reduces them by least squares to an affine field along the edge, ``u_y = a + b y``
  and ``u_z = c + t y`` (``y`` from the middle of the edge): a translation, a stretch and a
  rotation, whose root mean square residual over the nodes is kept. In the first test it is
  below the correlation's noise (1.3 and 2.4 µm along z and y, p. 3, 2.7 µm together): a median
  of 1.7 to 2.1 µm, at most 5.3 µm, the two displacements together. The files of the second test
  are already affine (residuals below 0.01 µm), and those of the last three leave 4.7 µm at
  most. A rigid motion alone would leave out stretches of up to 129 µm/m, 12 µm at the ends of
  the edge, above the noise; prescribing the nodes themselves would load the edges with their
  noise, which the benchmark warns may localize damage there (p. 8);
* the forces: ``Test1_Forces.txt`` (kN, decimal commas) and ``Test2_Forces.mat`` (variable
  ``cons``) give the shear force F_Y and the tensile force F_Z for the images from the
  first, 666 of the 668 of the first test and 225 of the 228 of the second; the last images
  have none (empty fields, NaN). Their first row is the unloaded reference, zero. The forces of
  the last three tests are in ``IT1_forces.rtf``, ``P4_forces.txt`` and ``NP2_Forces.txt``
  (decimal points), for 280 of 281, 92 of 92 and 334 of 335 images. The two columns of
  ``NP2_Forces.txt`` are the same: it repeats the shear force where the tensile force should
  be, which is therefore left out (NaN). Its description draws it against the displacement
  (Fig. 8b), with a largest value of 16.8 kN, too loosely tied to the images to be read back;
* the torque M_X (kN m), about the normal to the faces at the centre of the upper face, at
  the time of the image, linearly interpolated in ``Test*_Torques.txt`` (about one sample a
  second, as recorded, not set to zero at the start). The time of the image ``n`` is
  5 (n - 1) s, that of the reference (the first image, unloaded) 0; the files of the test 4
  start from the image 760, after an elastic loading that they leave out, and that image is
  its reference. No torque was published for the tests 3 to 5 (NaN).

The description (``benchmark_long _description_ZENODO_2ndpart_corrected.pdf``) and the
crack paths (raster maps of the correlation, ``Test*_DIC_paths_face*.pdf``) are not shipped.
The raw files are on Zenodo (doi:10.5281/zenodo.3233491, licence CC BY 4.0, M. Poncelet,
LMT, ENS Paris-Saclay/CNRS), those of the tests 3 to 5 in two more records of the same author
and licence (doi:10.5281/zenodo.2625006 and doi:10.5281/zenodo.2624327);
:func:`fetch_mixed_mode_tests` downloads them (their MD5 sums
checked against those that Zenodo publishes) and :func:`prepare_mixed_mode_tests` processes
them again.
"""

from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np

from morphogen.validation.mortar import _md5

#: The tests of the CARPIUC benchmark: the names of the tests in their records, the block and
#: the section between the measured edges (mm), the notches of each test (the sides of the
#: section seen on face 1, their length and width, mm), the mortar (mean and standard deviation:
#: MPa, the fracture energy in N/mm), the uncertainties of the measurements (kN, kN m, mm), the
#: time between two images (s), the point of the torques in the section (mm, from its centre),
#: the pages of the description of the first two tests for each item, and the sources
MIXED_MODE_TESTS = {
    "names": {1: "IT3", 2: "IT2", 3: "IT1", 4: "P4", 5: "NP2"},
    "block": {"width": 200.0, "height": 200.0, "thickness": 50.0},
    "section": {"width": 200.0, "height": 150.0},
    "notches": {1: {"sides": ("right",), "length": 25.0, "width": 5.0},
                2: {"sides": ("left", "right"), "length": 40.0, "width": 5.0},
                3: {"sides": ("left", "right"), "length": 25.0, "width": 5.0},
                4: {"sides": ("left", "right"), "length": 40.0, "width": 5.0},
                5: {"sides": ("left", "right"), "length": 40.0, "width": 5.0}},
    "mortar": {
        "young": (20.03e3, 0.005e3),
        "flexural_strength": (4.1, 0.4),
        "compressive_strength": (79.94, 2.9),
        "fracture_energy": (114.6e-3, 18.8e-3),
    },
    "uncertainties": {"force": 0.08, "torque": 0.02, "correlation_z": 1.3e-3,
                      "correlation_y": 2.4e-3},
    "image_period": 5.0,
    "torque_point": (0.0, 100.0),
    "pages": {"block": 1, "notches": 1, "mortar": 2, "loading": 2, "uncertainties": 3,
              "image_period": 3, "test 1": 4, "test 2": 5, "section": 7, "edges": 7,
              "torque_point": 8},
    "sources": (
        "M. Poncelet (2018), Data for mixed mode fracture test 1 (CARPIUC Benchmark), Zenodo, "
        "doi:10.5281/zenodo.3233491, version V2, CC BY 4.0; its description "
        "'benchmark_long _description_ZENODO_2ndpart_corrected.pdf' (8 pages)",
        "A. Carpiuc (2015), Innovative tests for characterizing mixed-mode fracture of "
        "concrete: from pre-defined to interactive and hybrid tests, PhD thesis, Université "
        "Paris-Saclay (ENS Cachan), HAL tel-01272985",
        "M. Poncelet (2019), Concrete mixed mode fracture test CARPIUC Benchmark 'Interactive "
        "loadings' IT1, IT2 & IT3, Zenodo, doi:10.5281/zenodo.2625006, CC BY 4.0 (test 3)",
        "M. Poncelet (2019), Concrete mixed mode fracture test CARPIUC Benchmark 'Predefined "
        "loadings' NP2 & P4, Zenodo, doi:10.5281/zenodo.2624327, CC BY 4.0 (tests 4 and 5)",
    ),
}  # fmt: skip

FACES = (1, 2)
EDGES = ("top", "bottom")
#: The records of Zenodo that hold the raw files of each test
RAW_RECORDS = {1: 3233491, 2: 3233491, 3: 2625006, 4: 2624327, 5: 2624327}
_RAW_URL = "https://zenodo.org/api/records/{}/files/{}/content"
#: The raw files of the tests on Zenodo and their MD5 sums
RAW_FILES = {
    "test1_face1_top": ("Test1_Face_1_BC_top.txt", "fbb59c9815669eb002f8130d9ceb5e61"),
    "test1_face1_bottom": ("Test1_Face_1_BC_bottom.txt", "1570734ac4702990ee73a8fa5a5a0c42"),
    "test1_face2_top": ("Test1_Face_2_BC_top.txt", "490656ac68d2892f91c867eb78076c7f"),
    "test1_face2_bottom": ("Test1_Face_2_BC_bottom.txt", "9bdd0a146fde27315a660be1d9b92ebf"),
    "test1_forces": ("Test1_Forces.txt", "74ad2d561075a83ad3de9b0525b91e3b"),
    "test1_torques": ("Test1_Torques.txt", "4a04b5fab8620959330bb2f2b37f59c8"),
    "test2_face1_top": ("Test2_Face_1_BC_top.txt", "c22e1b0e5bc838e9956154ff09d5d680"),
    "test2_face1_bottom": ("Test2_Face_1_BC_bottom.txt", "7f86bc79a0eb0a80f4280b3a0f72a860"),
    "test2_face2_top": ("Test2_Face_2_BC_top.txt", "33d3f9516dfa419d89bca3bde1cddd52"),
    "test2_face2_bottom": ("Test2_Face_2_BC_bottom.txt", "ad90d32d6df6abf475b2e194dd9bb585"),
    "test2_forces": ("Test2_Forces.mat", "0d7d6d114f70e69ebee1db28984cb6ae"),
    "test2_torques": ("Test2_Torques.txt", "b712794bfa9407bb086a536a58ce8320"),
    "test3_face1_top": ("IT1_Face_1_BC_top_I3.txt", "566d1bbf8e113ae759a9c28901ad0c31"),
    "test3_face1_bottom": ("IT1_Face_1_BC_bottom_I3.txt", "c9407afcff91fedbe6092ba871dcf847"),
    "test3_face2_top": ("IT1_Face_2_BC_top_I3.txt", "c56e54c7c8a8445ca7563eaba6658656"),
    "test3_face2_bottom": ("IT1_Face_2_BC_bottom_I3.txt", "cbff6f753a4a073681af509efdc281a3"),
    "test3_forces": ("IT1_forces.rtf", "76084ef5315f83fd987839f224bdd360"),
    "test4_face1_top": ("P4_Face_1_BC_top.txt", "a1010ddfed9b08a3fae081629cf5bfd8"),
    "test4_face1_bottom": ("P4_Face_1_BC_bottom.txt", "7a27d835cf133451de1df28e1f3bc4dd"),
    "test4_face2_top": ("P4_Face_2_BC_top.txt", "92942535285fc1e002ee831663afd588"),
    "test4_face2_bottom": ("P4_Face_2_BC_bottom.txt", "af9240f7364fd0a4e52d7eb626ca0a43"),
    "test4_forces": ("P4_forces.txt", "da8ad1fb2490883eb6541b14aa77e09a"),
    "test5_face1_top": ("NP2_Face1_BC_top.txt", "351dcf568a0490a979d1ec1162b95cd2"),
    "test5_face1_bottom": ("NP2_Face1_BC_bottom.txt", "b7de670bc65100768e453fafa95c6382"),
    "test5_face2_top": ("NP2_Face2_BC_top.txt", "62c3af10788e8d97aae7caae885beac0"),
    "test5_face2_bottom": ("NP2_Face2_BC_bottom.txt", "5dc8a261cf82e63fce8569c46d78974b"),
    "test5_forces": ("NP2_Forces.txt", "23df3f8f139706c8f81317f3a7f31a1c"),
}
_DATA = "mixed_mode_tests.csv"
_PHOTO = re.compile(r"f?photo_(\d+)")
_NUMBER = r"[+-]?\d[\d.,]*(?:[eE][+-]?\d+)?"
_ROW = re.compile(rf"{_NUMBER}(\s+{_NUMBER})*")


@dataclass(frozen=True)
class MixedModeTest:
    """One test of the benchmark (:func:`mixed_mode_tests`): its ``number`` (1 to 5), and for
    each correlated image its number ``image`` (0 for the unloaded reference, but 760 in the
    test 4) and its ``time`` (s); the affine motion of each edge (``"top"``, ``"bottom"``)
    seen on each face (1, 2): ``edges[face, edge]`` of shape (images, 4), the displacements
    ``u_y``, ``u_z`` (mm) of the middle of the edge and their gradients ``du_y/dy``, ``du_z/dy``
    along it, and ``residuals[face, edge]``, the root mean square residual of the affine fit
    over the nodes (mm); the measured ``force`` (kN, the shear F_Y and the tension F_Z, NaN
    where none was recorded) and ``torque`` (kN m, M_X about the centre of the upper face, NaN
    in the tests 3 to 5, which have none). The coordinates are those of the benchmark: y
    horizontal along the edges, z vertical, from the centre of the section, as seen on face
    1."""

    number: int
    image: np.ndarray
    time: np.ndarray
    edges: dict = field(repr=False)
    residuals: dict = field(repr=False)
    force: np.ndarray = field(repr=False)
    torque: np.ndarray = field(repr=False)

    @property
    def steps(self) -> int:
        """The number of loaded images, after the reference."""
        return len(self.time) - 1

    @property
    def name(self) -> str:
        """The name of the test in the records of the benchmark (``"IT3"``, …)."""
        return MIXED_MODE_TESTS["names"][self.number]

    @property
    def notches(self) -> dict:
        """The notches of the test (:data:`MIXED_MODE_TESTS`)."""
        return MIXED_MODE_TESTS["notches"][self.number]

    def edge(self, edge: str, face="mean") -> np.ndarray:
        """The affine motion of an edge (images, 4) seen on one face, or the mean of the two
        faces (``"mean"``), the motion of the mid-plane of the block if it moves linearly
        through its thickness."""
        if edge not in EDGES:
            raise ValueError(f"edge: one of {EDGES}, not {edge!r}")
        if face == "mean":
            return 0.5 * (self.edges[1, edge] + self.edges[2, edge])
        if face not in FACES:
            raise ValueError(f"face: 1, 2 or 'mean', not {face!r}")
        return self.edges[face, edge]

    def motion(self, edge: str, face="mean", images=None):
        """The motion of an edge as :class:`~morphogen.fracture.section.SectionSpecimen`
        prescribes it (:func:`~morphogen.fracture.section.affine_motion`): the step ``k`` of
        the run takes the image ``images[k - 1]`` (by default every image after the
        reference, so that the step ``k`` is the image ``k``)."""
        from morphogen.fracture.section import affine_motion

        table = self.edge(edge, face)
        rows = np.arange(1, len(table)) if images is None else np.asarray(images, dtype=int)
        if rows.ndim != 1 or rows.size == 0 or rows.min() < 0 or rows.max() >= len(table):
            raise ValueError(f"images: indices between 0 and {len(table) - 1}")
        return affine_motion(table[rows])

    def phases(self, pixel: float) -> np.ndarray:
        """The section 200 × 150 mm on pixels of side ``pixel`` (mm): 1 for the mortar, 0 for
        the notches (the pixels whose centres fall in them), shape (width, height) / pixel.
        The pixel must divide the half-width of the notches (2.5 mm), so that every notch
        falls on whole pixels."""
        section, notch = MIXED_MODE_TESTS["section"], self.notches
        half = 0.5 * notch["width"]
        sizes = (section["width"], section["height"], half, notch["length"])
        if pixel <= 0.0 or any(abs(s / pixel - round(s / pixel)) > 1e-9 for s in sizes):
            raise ValueError(
                f"pixel: {pixel} mm does not divide the section, the notch length and the "
                f"half-width of the notches ({sizes} mm)"
            )
        nx, ny = round(section["width"] / pixel), round(section["height"] / pixel)
        x = (np.arange(nx) + 0.5) * pixel - 0.5 * section["width"]
        y = (np.arange(ny) + 0.5) * pixel - 0.5 * section["height"]
        phases = np.ones((nx, ny), dtype=np.int64)
        band = np.abs(y) < half
        reach = 0.5 * section["width"] - notch["length"]
        for side in notch["sides"]:
            cut = x > reach if side == "right" else x < -reach
            phases[np.ix_(cut, band)] = 0
        return phases


def mixed_mode_tests() -> dict[int, MixedModeTest]:
    """The five tests of the benchmark (see the module), by their number."""
    text = (resources.files("morphogen.validation") / "data" / _DATA).read_text(encoding="utf-8")
    return _parse(text)


def _columns() -> list[str]:
    names = ["test", "image", "time_s"]
    for face in FACES:
        for edge in EDGES:
            stem = f"f{face}_{edge}"
            names += [f"{stem}_uy_um", f"{stem}_uz_um", f"{stem}_duy_dy_e6", f"{stem}_duz_dy_e6",
                      f"{stem}_rms_um"]  # fmt: skip
    return [*names, "shear_kN", "tension_kN", "torque_kNm"]


def _parse(text: str) -> dict[int, MixedModeTest]:
    header, rows = None, []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if header is None:
            header = line.split(",")
            if header != _columns():
                raise ValueError("mixed-mode tests: the columns are not those of the module")
            continue
        rows.append([float(v) if v else np.nan for v in line.split(",")])
    if header is None or not rows:
        raise ValueError("mixed-mode tests: no rows")
    data = np.asarray(rows)
    tests = {}
    for number in np.unique(data[:, 0]).astype(int):
        block = data[data[:, 0] == number]
        edges, residuals = {}, {}
        for i, (face, edge) in enumerate((f, e) for f in FACES for e in EDGES):
            values = block[:, 3 + 5 * i : 8 + 5 * i]
            edges[face, edge] = np.column_stack([values[:, :2] * 1e-3, values[:, 2:4] * 1e-6])
            residuals[face, edge] = values[:, 4] * 1e-3
        tests[int(number)] = MixedModeTest(
            int(number),
            block[:, 1].astype(int),
            block[:, 2],
            edges,
            residuals,
            block[:, -3:-1],
            block[:, -1],
        )
    return tests


# -- the raw files ------------------------------------------------------------------------------


def fetch_mixed_mode_tests(directory, *, timeout: float = 60.0) -> list[Path]:
    """Download the raw files of the five tests (edges, forces and torques, 14 MB) from Zenodo
    into ``directory`` (those already there with the right MD5 sum are kept), each checked
    against the MD5 sum that Zenodo publishes; their paths."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, (file, md5) in RAW_FILES.items():
        path = folder / file
        if not (path.is_file() and _md5(path) == md5):
            record = RAW_RECORDS[int(name[len("test") : name.index("_")])]
            with urllib.request.urlopen(_RAW_URL.format(record, file), timeout=timeout) as response:
                path.write_bytes(response.read())
            if _md5(path) != md5:
                path.unlink()
                raise OSError(f"{file}: its MD5 sum is not the one Zenodo publishes")
        paths.append(path)
    return paths


def read_raw_edge(path) -> dict:
    """A raw file of the boundary conditions of an edge: blocks headed by the image
    (``photo_<n>``, the first ``Etat initial``, the unloaded reference, or a ``photo_<n>``
    without any displacement), each with a line of titles and the rows ``y`` (mm), ``u_y``,
    ``u_z`` (mm) of the nodes; its ``image`` (0 for ``Etat initial``), ``y`` (nodes) and
    ``u`` (images, nodes, 2). Every block must hold the same nodes."""
    blocks: list[tuple[int, list[list[float]]]] = []
    for line in Path(path).read_text(encoding="latin-1").splitlines():
        text = line.strip()
        if not text or text.startswith("Coord"):
            continue
        if text.startswith("Etat"):
            blocks.append((0, []))
        elif text.startswith(("photo", "fphoto")):
            match = _PHOTO.match(text)
            blocks.append((int(match.group(1)) if match else -1, []))
        elif blocks:
            blocks[-1][1].append([float(v) for v in text.split()])
        else:
            raise ValueError(f"{path}: a row before the first block")
    arrays = [np.asarray(rows) for _, rows in blocks]
    if not blocks or any(a.size == 0 for a in arrays) or np.any(arrays[0][:, 1:] != 0.0):
        raise ValueError(f"{path}: not a file of boundary conditions (Etat initial, photo_<n>)")
    y = arrays[0][:, 0]
    if any(a.shape != arrays[0].shape or not np.allclose(a[:, 0], y) for a in arrays):
        raise ValueError(f"{path}: the blocks do not hold the same nodes")
    return {"image": np.array([n for n, _ in blocks]), "y": y,
            "u": np.stack([a[:, 1:3] for a in arrays])}  # fmt: skip


def read_raw_forces(path) -> np.ndarray:
    """The forces of a test (kN), the shear F_Y and the tension F_Z, one row per image from
    the first: a text file with a line of titles, decimal commas or points, the same in rich
    text (the rows of numbers are kept, the titles and the commands of the format are not), or
    a MATLAB file with the variable ``cons``. A tensile force that repeats the shear force row
    after row was not recorded: NaN."""
    path = Path(path)
    if path.suffix == ".mat":
        from scipy.io import loadmat

        forces = np.asarray(loadmat(path)["cons"], dtype=float)
    else:
        lines = (line.strip().rstrip("\\}").strip()
                 for line in path.read_text(encoding="latin-1").splitlines())  # fmt: skip
        rows = [[float(v.replace(",", ".")) for v in line.split()]
                for line in lines if _ROW.fullmatch(line)]  # fmt: skip
        if len({len(row) for row in rows}) != 1:
            raise ValueError(f"{path}: not the two forces of a test (shear, tension)")
        forces = np.asarray(rows)
    if forces.ndim != 2 or forces.shape[1] != 2 or len(forces) == 0:
        raise ValueError(f"{path}: not the two forces of a test (shear, tension)")
    if np.any(forces) and np.array_equal(forces[:, 0], forces[:, 1]):
        forces[:, 1] = np.nan
    return forces


def read_raw_torques(path) -> np.ndarray:
    """The torques of a test: the time (s) and M_X, M_Y, M_Z (kN m) about the centre of the
    upper face, about one sample a second (rows, 4)."""
    torques = np.loadtxt(path)
    if torques.ndim != 2 or torques.shape[1] != 4 or np.any(np.diff(torques[:, 0]) <= 0.0):
        raise ValueError(f"{path}: not the time and the three torques of a test")
    return torques


def affine_edge(y, u) -> tuple[np.ndarray, np.ndarray]:
    """The affine fields ``u_y = a + b y``, ``u_z = c + t y`` that fit the nodes of an edge
    at ``y`` (mm) moving by ``u`` (images, nodes, 2) best in the least squares sense: the
    table (images, 4) of ``a, c, b, t`` and the root mean square residual of each image over
    the nodes (both displacements)."""
    y = np.asarray(y, dtype=float)
    u = np.asarray(u, dtype=float)
    matrix = np.column_stack([np.ones_like(y), y])
    fit_y, *_ = np.linalg.lstsq(matrix, u[:, :, 0].T, rcond=None)
    fit_z, *_ = np.linalg.lstsq(matrix, u[:, :, 1].T, rcond=None)
    table = np.column_stack([fit_y[0], fit_z[0], fit_y[1], fit_z[1]])
    residual = u - np.stack([matrix @ fit_y, matrix @ fit_z], axis=-1).transpose(1, 0, 2)
    return table, np.sqrt(np.mean(np.sum(residual**2, axis=-1), axis=-1))


def _number(value: float, digits: int) -> str:
    """A value with ``digits`` decimals, without the sign of a zero; nothing for a NaN."""
    if np.isnan(value):
        return ""
    text = f"{value:.{digits}f}"
    return text[1:] if text.startswith("-") and float(text) == 0.0 else text


def prepare_mixed_mode_tests(directory, output=None) -> str:
    """The processed tests (the text of ``data/mixed_mode_tests.csv``) from their raw files in
    ``directory`` (:func:`fetch_mixed_mode_tests`), written to ``output`` if given."""
    folder = Path(directory)
    meta = MIXED_MODE_TESTS
    lines = [
        "# The mixed-mode crack propagation tests of the CARPIUC benchmark: for every correlated",
        "# image of each test, its number (0: the unloaded reference) and time (s); the affine",
        "# motion u_y = a + b y, u_z = c + t y of the upper (top) and lower (bottom) edges of the",
        "# section 200 x 150 mm seen on each face (f1, f2), y along the edge from its middle:",
        "# a, c (um), b, t (1e-6), and the rms residual of the fit over the nodes (um); the shear",
        "# force F_Y and the tensile force F_Z (kN, empty where none was recorded) and the",
        "# torque M_X about the centre of the upper face (kN m, empty where none was published).",
        "# Coordinates as seen on face 1.",
        f"# Source of the tests 1 and 2: {meta['sources'][0]};",
        "# files Test*_Face_*_BC_*.txt, Test1_Forces.txt, Test2_Forces.mat, Test*_Torques.txt.",
        f"# Source of the test 3: {meta['sources'][2]};",
        "# files IT1_Face_*_BC_*_I3.txt, IT1_forces.rtf.",
        f"# Source of the tests 4 and 5: {meta['sources'][3]};",
        "# files P4_Face_*_BC_*.txt, P4_forces.txt, NP2_Face*_BC_*.txt, NP2_Forces.txt (which",
        "# repeats the shear force as the tensile one: left empty here). They have no torques.",
        "# Processed by morphoGen (morphogen.validation.mixed_mode.prepare_mixed_mode_tests):",
        "# every image kept; the nodes of each edge reduced to their least squares affine field;",
        "# the time of the image n is 5 (n - 1) s, that of the reference 0 (but the image 760 in",
        "# the test 4); the torque linearly interpolated at that time.",
        ",".join(_columns()),
    ]
    for number in RAW_RECORDS:
        stem = f"test{number}"
        tables, images = [], None
        for face in FACES:
            for edge in EDGES:
                raw = read_raw_edge(folder / RAW_FILES[f"{stem}_face{face}_{edge}"][0])
                if images is None:
                    images = raw["image"]
                elif len(raw["image"]) != len(images) or np.any(raw["image"] != images):
                    raise ValueError(f"test {number}: the edges do not hold the same images")
                tables.append(affine_edge(raw["y"], raw["u"]))
        forces = read_raw_forces(folder / RAW_FILES[f"{stem}_forces"][0])
        if len(forces) > len(images):
            raise ValueError(f"test {number}: more forces than images")
        time = np.where(images > 0, meta["image_period"] * (images - 1.0), 0.0)
        torque = np.full(len(time), np.nan)
        if f"{stem}_torques" in RAW_FILES:
            torques = read_raw_torques(folder / RAW_FILES[f"{stem}_torques"][0])
            torque = np.interp(time, torques[:, 0], torques[:, 1])
        for k in range(len(images)):
            values = [f"{number}", f"{images[k]}", f"{time[k]:g}"]
            for table, residual in tables:
                a, c, b, t = table[k]
                values += [_number(1e3 * a, 2), _number(1e3 * c, 2), _number(1e6 * b, 2),
                           _number(1e6 * t, 2), _number(1e3 * residual[k], 2)]  # fmt: skip
            row = forces[k] if k < len(forces) else (np.nan, np.nan)
            values += [_number(row[0], 4), _number(row[1], 4), _number(torque[k], 4)]
            lines.append(",".join(values))
    text = "\n".join(lines) + "\n"
    if output is not None:
        Path(output).write_text(text, encoding="utf-8", newline="\n")
    return text


__all__ = [
    "EDGES",
    "FACES",
    "MIXED_MODE_TESTS",
    "RAW_FILES",
    "RAW_RECORDS",
    "MixedModeTest",
    "affine_edge",
    "fetch_mixed_mode_tests",
    "mixed_mode_tests",
    "prepare_mixed_mode_tests",
    "read_raw_edge",
    "read_raw_forces",
    "read_raw_torques",
]
