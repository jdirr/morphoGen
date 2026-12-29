"""Steel strips crossed by a laser weld, pulled under two cameras: the laws of the metal melted
by the laser and of the metal beside it, from measured fields.

The dataset (Harte 2020, Zenodo, doi:10.5281/zenodo.3696794, Apache 2.0) holds four tensile
tests at room temperature on Eurofer-97, the ferritic-martensitic steel of fusion reactors:
the plate, and the plate welded by a laser without filler, each before and after a heat
treatment. The strips (60 mm long, their gauge 26 mm long and 2.9 mm wide, 0.73 to 0.95 mm
thick) are cut across the weld, which so lies across the pull, and pulled at 0.005 mm/s; the
displacements of their surface were measured by stereo image correlation every 0.09 mm
(subsets of 0.28 mm) at some thousand images each, with the force.

They are the real counterpart of the simulated tests of
:mod:`morphogen.laser.identification`: a metal that a laser has treated and the base metal
strained in one test, and beside it the base metal alone, whose law is known by
itself. :func:`fetch` reads the archive (6.5 GB) by ranges of bytes and keeps of each test 31
images (1 MB each on the way, 2 MB a test on the disk), :func:`welded_test` gives them as a
:class:`~morphogen.behaviours.virtual_fields.FieldTest` with the zones of the weld as its
phases, and :func:`identified` finds their laws; :data:`IDENTIFIED` holds what morphoGen finds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from morphogen.behaviours.virtual_fields import FieldTest, identify_fields
from morphogen.validation._remote import members

#: The record and its references
DOI = "10.5281/zenodo.3696794"
LICENCE = "Apache 2.0"
URL = "https://zenodo.org/api/records/3696794/files/LW_E97_paper_data.zip/content"
SOURCES = (
    "A. Harte (2020), Full field deformation data: Laser welded Eurofer-97, Zenodo, "
    "doi:10.5281/zenodo.3696794, Apache 2.0",
    "A. Harte, H. Dawson, D. Bowden, R. Spencer, S. Kirk, M. Gorley (2020), Deformation "
    "heterogeneity in laser-welded Eurofer, Fusion Engineering and Design 161, 111860, "
    "doi:10.1016/j.fusengdes.2020.111860",
)
#: The tests: the folder of the archive, the thickness (mm) and the images kept: the first six,
#: before the load, then ten at even steps of force to 85 % of the largest, thirteen at even
#: steps of strain to the largest force, and two beyond
TESTS = {
    "plate": ("Bulk_AR", 0.950, (
        1, 2, 3, 4, 5, 6, 23, 34, 46, 63, 87, 112, 140, 173, 213, 291, 373, 450, 524, 597, 667,
        735, 802, 867, 930, 992, 1052, 1110, 1168, 1197, 1247)),
    "plate, treated": ("Bulk_HT", 0.759, (
        1, 2, 3, 4, 5, 6, 18, 23, 32, 42, 53, 67, 82, 99, 120, 150, 180, 207, 233, 258, 283, 307,
        331, 355, 378, 401, 423, 446, 467, 496, 546)),
    "weld": ("LW_AR", 0.734, (
        1, 2, 3, 4, 5, 6, 16, 23, 32, 42, 53, 65, 82, 102, 130, 184, 242, 295, 345, 394, 440, 486,
        530, 572, 614, 655, 694, 732, 770, 799, 849)),
    "weld, treated": ("LW_HT", 0.754, (
        1, 2, 3, 4, 5, 6, 19, 24, 32, 41, 51, 67, 91, 118, 148, 204, 255, 301, 346, 390, 434, 477,
        519, 560, 601, 642, 681, 720, 758, 788, 838)),
}  # fmt: skip
#: The images before the load, whose mean is the undeformed state
STILL = 6
#: The spacing of the points (mm), and the part of the gauge kept (mm along the pull): the
#: correlation has data on one side only beyond it
SPACING = 0.0895377
GAUGE = (-9.6, 13.7)
#: The borders of the zones of the weld (mm along the pull) and the phase between them: 0 the
#: plate, 1 the metal softened by the heat, 2 the metal melted or hardened. Read on the strain
#: at the largest force, which jumps from 0.004 to 0.1 at the borders of the phase 2. After the
#: treatment nothing sets the weld apart: one phase.
ZONES = {"weld": ((-3.6, -0.45, 5.45, 8.6), (0, 1, 2, 1, 0))}
YOUNG, POISSON = 210000.0, 0.3
#: The laws ``K (e0 + p)^n`` (MPa) that :func:`identified` finds, by phase, computed on
#: 2026-12-29. That of the plate beside the weld is the one of the plate alone within 1.5 %, over
#: plastic strains of 0.002 to 0.05. The phase 2 of the weld is left out: it stays elastic but
#: for 0.0006 at the largest force (680 MPa), and its law changes several times over with the
#: virtual fields.
IDENTIFIED = {
    "plate": ((942.5, 0.0827),),
    "plate, treated": ((804.5, 0.0736),),
    "weld": ((943.2, 0.0803), (981.6, 0.1159)),
    "weld, treated": ((752.8, 0.0761),),
}


def fetch(directory, name: str) -> Path:
    """The test ``name`` (:data:`TESTS`) in ``directory``, as a file of numpy arrays: ``points``
    (mm), ``displacements`` ``(images, points, 2)`` (mm), ``force`` (N) and ``strain`` (that of
    the video extensometer of 20 mm). Read from Zenodo, some 35 MB in a minute or two, unless
    it is there; the archive holds the sum of each image, which is checked."""
    folder, _, images = _test(name)
    path = Path(directory) / f"{folder}.npz"
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    root = f"LW_E97_paper_data/{folder}"
    table, *files = members(URL, [
        f"{root}/virtual_extensometry_20mmGL/data_1.csv",
        *(f"{root}/fullField_ss25_sumDif/data_{k:04d}.dat" for k in images),
    ])  # fmt: skip
    fields = [read_field(data) for data in files]
    curve = np.array([
        [float(v) for v in line.split(";")[:6]]
        for line in table.decode("latin-1").splitlines()[2:] if line
    ])  # fmt: skip
    rows = np.array(images) - 1  # an image a row
    if not np.array_equal(curve[rows, 4], images):
        raise OSError(f"{name}: the images and the rows of the force do not match")
    used = np.all([valid for _, _, valid in fields], axis=0)
    part = path.with_name(f"{folder}.part.npz")  # whole, or not there
    np.savez_compressed(
        part, points=fields[0][0][used], force=curve[rows, 5], strain=curve[rows, 3],
        displacements=np.stack([u[used] for _, u, _ in fields]).astype(np.float32),
    )  # fmt: skip
    return part.replace(path)


def _test(name: str) -> tuple:
    if name not in TESTS:
        raise ValueError(f"welded sheets: one of {tuple(TESTS)}")
    return TESTS[name]


def read_field(data: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An image of the correlation as its program exports it (a text of the Tecplot form: four
    lines of header, then a line per point): the positions along x and y (mm), the
    displacements (mm), and whether each point was found."""
    lines = data.decode("latin-1").splitlines()
    names = [v.strip().strip('"') for v in lines[1].split("=", 1)[1].split(",")]
    columns = [names.index(v) for v in ("x [mm]", "y [mm]", "Vx", "Vy", "isValid")]
    values = np.array([line.split() for line in lines[4:] if line.strip()])[:, columns]
    values = values.astype(float)
    return values[:, :2], values[:, 2:4], values[:, 4] > 0


def welded_test(directory, name: str, *, window: float = 0.6, beyond: bool = False,
                **options) -> FieldTest:  # fmt: skip
    """The test ``name`` of ``directory`` (:func:`fetch`), its gradients over windows of
    ``window`` (mm) that keep to each of its zones (:data:`ZONES`, the ``labels``), up to the
    largest force, or ``beyond``; ``options``: those of
    :class:`~morphogen.behaviours.virtual_fields.FieldTest`."""
    thickness = _test(name)[1]
    with np.load(Path(directory) / f"{TESTS[name][0]}.npz") as file:
        points, force = file["points"], file["force"]
        moves = file["displacements"].astype(float)
    kept = (points[:, 1] > GAUGE[0]) & (points[:, 1] < GAUGE[1])
    steps = slice(STILL, None if beyond else int(force.argmax()) + 1)
    borders, phases = ZONES.get(name, ((), (0,)))
    zone = np.searchsorted(borders, points[kept, 1])
    options = {"axis": 1, "labels": np.array(phases)[zone], "mesh": (2, 24), "name": name,
               **options}  # fmt: skip
    return FieldTest.from_displacements(
        points[kept], (moves[steps] - moves[:STILL].mean(axis=0))[:, kept], force[steps],
        SPACING**2, thickness, window=window, regions=zone, **options,
    )  # fmt: skip


def identified(directory, name: str, *, start=None, window: float = 0.6, **options):
    """The laws of the zones of a test by
    :func:`~morphogen.behaviours.virtual_fields.identify_fields` (its ``options``), from
    ``start`` (by default Swift's law ``K (e0 + p)^n``, von Mises, ``K`` and ``n`` free: these
    steels yield without a plateau)."""
    from morphogen.laser.identification import PlasticSheet
    from morphogen.laser.materials import FlowLaw

    test = welded_test(directory, name, window=window)
    if start is None:
        start = PlasticSheet(FlowLaw("swift", 300.0, 900.0, 0.08), young=YOUNG, poisson=POISSON,
                             free=("K", "n"))  # fmt: skip
        start = [start] * (int(test.labels.max()) + 1)
    return identify_fields(start, test, **options)
