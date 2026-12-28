"""Notched steel sheets pulled in simulation and measured as an experiment would, their
parameters known: the public virtual tests of A. Marek for the virtual fields method.

The dataset (Marek 2026, *Virtual tests for the Virtual Fields Method*, version 1.0,
Zenodo, doi:10.5281/zenodo.25641009, CC BY 4.0) holds finite element tests of a sheet of
45 x 1.5 mm with a round notch of 11 mm on each side, pulled in 50 steps; from the
deformed meshes its author drew the images of two cameras, added their noise and measured the
displacements by stereo image correlation, so that the errors of the measured fields are
those of a real test and the answer is known:

* ``von_mises/exact`` and ``von_mises/noisy``: a von Mises steel, the fields of the finite
  elements and those measured in the images;
* ``yld2000/30``, ``45`` and ``60``: a rolled sheet of Yld2000-2d of exponent 6, pulled at
  30°, 45° and 60° from its rolling direction, measured in the images.

They are independent of morphoGen: another finite element code, another constitutive
update, another identification program, whose published errors :data:`PUBLISHED` keeps.
:func:`fetch` downloads the two archives (95 and 102 MB) at run time, :func:`notched_test`
reads a test as a :class:`~morphogen.behaviours.virtual_fields.FieldTest`, and
:func:`identified` finds the law again (one to three minutes); :data:`IDENTIFIED` holds the
errors that morphoGen makes.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np

from morphogen.behaviours.virtual_fields import FieldTest, displacement_gradient, identify_fields
from morphogen.validation._remote import request

#: The record, its files (bytes, MD5 sums that Zenodo publishes) and its reference
DOI = "10.5281/zenodo.25641009"
LICENCE = "CC BY 4.0"
URL = "https://zenodo.org/api/records/25641009/files/{}/content"
ARCHIVES = {
    "von_mises.zip": (95304657, "e821e4d2ef23eedd599e7fe951312394"),
    "yld2000.zip": (101995420, "4b60783e290008fcb0f8fa627f1a80f9"),
}
SOURCES = (
    "A. Marek (2026), Virtual tests for the Virtual Fields Method, version 1.0, Zenodo, "
    "doi:10.5281/zenodo.25641009, CC BY 4.0",
)
#: The tests: the angle from the x axis to the rolling direction (degrees; the pull is
#: along y, so 90° less that of the pull from the rolling direction) and, for the measured
#: ones, the rows left out at each loaded end, where the correlation has data on one side only
#: (the author's advice)
TESTS = {
    "von_mises/exact": (0.0, 0),
    "von_mises/noisy": (0.0, 8),
    "yld2000/30": (60.0, 8),
    "yld2000/45": (45.0, 8),
    "yld2000/60": (30.0, 8),
}
#: The elasticity (MPa) and the thickness (mm) of every test
YOUNG, POISSON, THICKNESS = 200000.0, 0.3, 1.5
#: The parameters of the simulations: Ludwik's ``Y0 + K p^n`` (MPa), Yld2000-2d
TRUTH = {
    "von_mises": {"sigma0": 174.0, "K": 504.0, "n": 0.51},
    "yld2000": {
        "sigma0": 164.0, "K": 459.0, "n": 0.43, "exponent": 6.0,
        "alpha": (1.071, 1.000, 0.774, 0.899, 0.923, 0.880, 0.975, 1.010),
    },
}  # fmt: skip
#: The errors that the author publishes for his program: the root mean square over the
#: plastic strains 0.001 to 0.18 of the error of the flow curve of the von Mises steel
PUBLISHED = {
    ("von_mises/exact", "uniform"): 0.0003,
    ("von_mises/exact", "sensitivity"): 0.0002,
    ("von_mises/noisy", "uniform"): 0.0050,
    ("von_mises/noisy", "sensitivity"): 0.0034,
}
#: The same errors of :func:`identified` and of the same fit on the exact fields, computed on
#: 2026-12-28 with the default options. The Yld2000-2d sheet, from its three tests together by
#: the sensitivity fields: its yield stress within 0.4 % at every angle and 0.6 % in
#: equibiaxial tension, its Lankford coefficients within 0.1; the uniform field follows the
#: three forces as well (0.2 %) with an equibiaxial yield stress 42 % too low.
IDENTIFIED = {
    ("von_mises/exact", "uniform"): 0.0003,
    ("von_mises/exact", "sensitivity"): 0.0010,
    ("von_mises/noisy", "uniform"): 0.0050,
    ("von_mises/noisy", "sensitivity"): 0.0018,
}


def fetch(directory, *, timeout: float = 600.0) -> dict[str, Path]:
    """The two archives of the tests in ``directory``, downloaded where they are missing or
    their MD5 sum is not the one that Zenodo publishes; their paths by name."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, (size, md5) in ARCHIVES.items():
        path = out[name] = folder / name
        if path.is_file() and path.stat().st_size == size and _md5(path) == md5:
            continue
        with request(URL.format(name), timeout=timeout) as reply:
            data = reply.read()
        if hashlib.md5(data, usedforsecurity=False).hexdigest() != md5:
            raise OSError(f"{name}: its MD5 sum is not the one Zenodo publishes")
        path.write_bytes(data)
    return out


def _md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes(), usedforsecurity=False).hexdigest()


def _grid(archive: zipfile.ZipFile, member: str) -> np.ndarray:
    """A table of comma-separated numbers, an empty cell a missing value."""
    text = archive.read(f"vfm_dataset_1.0/{member}").decode("ascii")
    rows = [line.split(",") for line in text.splitlines() if line]
    return np.array([[v if v.strip() else "nan" for v in row] for row in rows], dtype=float)


def notched_test(directory, name: str, *, window: float | None = None, order: int = 1, every=1,
                 **options) -> FieldTest:  # fmt: skip
    """The test ``name`` (:data:`TESTS`) of the archives in ``directory`` (:func:`fetch`), one
    load step out of ``every``. The gradients are those of the dataset (for the measured
    tests a plane fitted around each point, Gaussian weights of 2.65 points), or, with a
    ``window`` (mm), those of its displacements
    (:func:`~morphogen.behaviours.virtual_fields.displacement_gradient`)."""
    if name not in TESTS:
        raise ValueError(f"notched sheets: one of {tuple(TESTS)}")
    angle, trim = TESTS[name]
    path = Path(directory) / f"{name.split('/')[0]}.zip"
    with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as archive:
        x, y, volume = (_grid(archive, f"{name}/{q}.csv") for q in ("X", "Y", "area"))
        force = _grid(archive, f"{name}/FGlob.csv").ravel()
        steps = np.arange(len(force) - 1, -1, -int(every))[::-1]
        folders = ("Ux", "Uy") if window else ("F/c11", "F/c12", "F/c21", "F/c22")
        fields = np.stack(
            [[_grid(archive, f"{name}/{q}/{k}.csv") for q in folders] for k in steps]
        )  # fmt: skip
    rows = slice(trim, len(x) - trim)
    used = np.isfinite(volume) & np.isfinite(fields).all(axis=(0, 1))
    points = np.column_stack([x[used], y[used]])
    values = np.moveaxis(fields[:, :, used], 1, 2)
    if window:
        F = displacement_gradient(points, values, window, order=order)
    else:
        F = values.reshape(*values.shape[:2], 2, 2)
    row = np.broadcast_to(np.arange(len(x))[:, None], x.shape)[used]
    kept = (row >= rows.start) & (row < rows.stop)
    levels = np.nanmedian(y, axis=1)
    pitch = float(np.median(np.abs(np.diff(levels))))
    ends = np.sort(levels[[rows.start, rows.stop - 1]]) + 0.5 * pitch * np.array([-1.0, 1.0])
    return FieldTest(
        points[kept], F[:, kept], force[steps], volume[used][kept] / THICKNESS, THICKNESS,
        axis=1, ends=tuple(ends), angle=angle, name=name, **options,
    )  # fmt: skip


def truth(material: str):
    """The law of the simulations, ``"von_mises"`` or ``"yld2000"``
    (:class:`~morphogen.laser.identification.PlasticSheet`)."""
    from morphogen.laser.identification import PlasticSheet
    from morphogen.laser.materials import FlowLaw

    values = TRUTH[material]
    flow = FlowLaw("ludwik", values["sigma0"], values["K"], values["n"])
    elastic = {"young": YOUNG, "poisson": POISSON}
    if material == "von_mises":
        return PlasticSheet(flow, **elastic)
    return PlasticSheet.from_alpha(flow, values["alpha"], values["exponent"], **elastic)


def identified(directory, material: str, *, start=None, **options):
    """The law of a ``material`` found from its measured tests (``von_mises``: the noisy one;
    ``yld2000``: its three tests together) by
    :func:`~morphogen.behaviours.virtual_fields.identify_fields` (its ``options``), from
    ``start`` (by default an isotropic steel far from the answer)."""
    from morphogen.laser.identification import YLD_NAMES, PlasticSheet
    from morphogen.laser.materials import FlowLaw

    names = [n for n in TESTS if n.startswith(material) and not n.endswith("exact")]
    tests = [notched_test(directory, n) for n in names]
    if start is None:
        ratios = {k: 1.0 for k in YLD_NAMES} if material == "yld2000" else None
        start = PlasticSheet(
            FlowLaw("ludwik", 120.0, 300.0, 0.3), ratios, young=YOUNG, poisson=POISSON
        )
    return identify_fields(start, tests, **options)
