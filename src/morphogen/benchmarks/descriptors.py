"""The benchmark ``descriptors``: how much the numbers measured on an image say of its
structure.

A *descriptor* is a list of numbers computed from an image alone, as many as wanted, the same
for every image. It is judged on the images of :mod:`morphogen.benchmarks.structures`: twelve
random structures of one volume fraction and one specific surface, as volumes, as the same
volumes with noise, and as plane sections. Two scores, for each case:

* ``recognition``: the share of the images whose structure, one of the twelve, is found from
  the numbers (:func:`recognize`); chance finds one in twelve;
* ``conductivity_error``: the error on the effective conductivity of the volumes, predicted
  from the numbers (:func:`predict`).

Every descriptor is read by the same statistics, without a setting to choose, so that the scores
compare the descriptors and not the learning machines. Each number is replaced by its rank among
the training images (:func:`normal_scores`); a linear discriminant finds the structure, a kernel
regression the conductivity. Each fifth of the images is read with the four others.

:func:`score` gives the scores of a table of numbers, from any code. :func:`solve` computes the
descriptors of morphoGen (:data:`DESCRIPTORS`). See the page ``docs/benchmarks.md``.
"""

from __future__ import annotations

import csv
import math
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from morphogen.benchmarks.structures import (
    CASES,
    COUNT,
    EDGE,
    FOLDS,
    NOISE,
    PARAMETERS,
    STRUCTURES,
    SURFACE,
    entries,
    image,
)

#: The version of the benchmark: its images, their folds and the two scores
VERSION = 1

_PAGE = "https://jdirr.github.io/morphoGen/benchmarks.html"

#: The recognition of a descriptor that says nothing, in %
CHANCE = 100.0 / len(STRUCTURES)

_WIDTHS = 2.0 ** np.arange(-1.0, 3.0)
_RIDGES = 10.0 ** np.arange(-6.0, 1.1)


# -- the reading of a table of numbers ----------------------------------------------------------


def normal_scores(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each column by the rank of its values among those of ``train``, turned into a quantile of
    the normal law, then scaled to a unit variance in ``train``. The unit of a number, its
    logarithm, any increasing function of it change nothing. The columns that are constant in
    ``train`` are left out."""
    n = len(train)
    out = np.empty(train.shape), np.empty(test.shape)
    for j in range(train.shape[1]):
        order = np.sort(train[:, j])
        for values, scores in zip((train, test), out, strict=True):
            below = np.searchsorted(order, values[:, j], side="left")
            upto = np.searchsorted(order, values[:, j], side="right")
            scores[:, j] = ndtri((0.5 * (below + upto) + 0.5) / (n + 1.0))
    spread = out[0].std(axis=0)
    kept = spread > 1e-9
    return out[0][:, kept] / spread[kept], out[1][:, kept] / spread[kept]


def _discriminant(x: np.ndarray, labels: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Linear discriminant analysis with equal priors, the covariance within the classes shrunk
    towards a multiple of the identity (Ledoit & Wolf 2004)."""
    classes, which = np.unique(labels, return_inverse=True)
    if not x.shape[1]:
        return np.full(len(new), classes[0])
    means = np.stack([x[which == k].mean(axis=0) for k in range(len(classes))])
    rest = x - means[which]
    n, d = rest.shape
    s = rest.T @ rest / n
    mu = float(np.trace(s)) / d
    distance = float(((s - mu * np.eye(d)) ** 2).sum()) / d
    noise = float(((rest**2).sum(axis=1) ** 2).sum() / n**2 - (s**2).sum() / n) / d
    w = min(noise, distance) / distance if distance > 0.0 else 1.0
    shrunk = (1.0 - w) * s + (w + 1e-10) * mu * np.eye(d)
    axes = np.linalg.solve(shrunk, means.T)
    return classes[np.argmax(new @ axes - 0.5 * np.einsum("kd,dk->k", means, axes), axis=1)]


def _kernel(a: np.ndarray, b: np.ndarray, width: float) -> np.ndarray:
    """``exp(-d^2 / (2 width^2))`` between the rows of ``a`` and of ``b``, ``d^2`` the mean over
    the columns of the squares of the differences."""
    square = (a**2).sum(axis=1)[:, None] + (b**2).sum(axis=1)[None, :] - 2.0 * a @ b.T
    return np.exp(-np.maximum(square, 0.0) / (2.0 * width**2 * a.shape[1]))


def _regression(x: np.ndarray, y: np.ndarray, folds: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Kernel ridge regression. The width of the kernel and the ridge, among :data:`_WIDTHS` and
    :data:`_RIDGES`, are those that predict best each of the ``folds`` of ``x`` from the others:
    with ``G`` the inverse of the kernel matrix and its ridge, and ``c = G y``, the errors of a
    fold ``f`` left out are ``G_ff^-1 c_f``."""
    mean = y.mean()
    if not x.shape[1]:
        return np.full(len(new), mean)
    best, chosen = np.inf, (1.0, np.zeros(len(x)))
    for width in _WIDTHS:
        values, axes = np.linalg.eigh(_kernel(x, x, width))
        projected = axes.T @ (y - mean)
        for ridge in _RIDGES * len(x):
            inverse = 1.0 / (np.maximum(values, 0.0) + ridge)
            weights = axes @ (inverse * projected)
            error = 0.0
            for fold in np.unique(folds):
                own = folds == fold
                block = (axes[own] * inverse) @ axes[own].T
                error += float((np.linalg.solve(block, weights[own]) ** 2).sum())
            if error < best:
                best, chosen = error, (width, weights)
    return mean + _kernel(new, x, chosen[0]) @ chosen[1]


def _numbers(case: str, numbers) -> np.ndarray:
    table = np.asarray(numbers, dtype=float)
    if table.ndim == 1:
        table = table[:, None]
    count = len(entries(case))
    if table.ndim != 2 or len(table) != count or not table.shape[1]:
        raise ValueError(
            f"{case}: a table of {count} rows, one per image in their order, and one column per "
            f"number, got the shape {table.shape}"
        )
    if np.isnan(table).any():
        row, column = np.argwhere(np.isnan(table))[0]
        raise ValueError(f"{case}: no number for the image {row}, column {column}")
    return table


def recognize(case: str, numbers) -> np.ndarray:
    """The structure found for each image of a case from its ``numbers`` (one row per image, in
    their order), by a linear discriminant fitted on four fifths of the images and applied to
    the last fifth, five times over (the folds of
    :class:`~morphogen.benchmarks.structures.Entry`)."""
    table = _numbers(case, numbers)
    labels = np.array([e.structure for e in entries(case)])
    folds = np.array([e.fold for e in entries(case)])
    found = np.empty_like(labels)
    for fold in range(FOLDS):
        train, test = folds != fold, folds == fold
        a, b = normal_scores(table[train], table[test])
        found[test] = _discriminant(a, labels[train], b)
    return found


def predict(case: str, numbers) -> np.ndarray:
    """The effective conductivity of each volume predicted from its ``numbers``, by a kernel
    regression of its logarithm fitted on the four other fifths of the images (the folds of
    :func:`recognize`). From the noisy volumes, the conductivity is that of the volume without
    noise."""
    if case == "sections":
        raise ValueError("sections: the conductivities are those of the volumes")
    table = _numbers(case, numbers)
    values = np.log([e.conductivity for e in entries(case)])
    folds = np.array([e.fold for e in entries(case)])
    found = np.empty(len(values))
    for fold in range(FOLDS):
        train, test = folds != fold, folds == fold
        a, b = normal_scores(table[train], table[test])
        found[test] = _regression(a, values[train], folds[train], b)
    return np.exp(found)


def score(case: str, numbers) -> dict[str, float | int]:
    """The scores of a descriptor on a case: ``numbers``, how many it has; ``recognition``, the
    share of the images whose structure is found (:func:`recognize`), in %; and for the volumes
    ``conductivity_error``, the root mean square of the logarithm of the predicted conductivity
    over the true one (:func:`predict`), in %."""
    table = _numbers(case, numbers)
    labels = np.array([e.structure for e in entries(case)])
    out: dict[str, float | int] = {
        "numbers": table.shape[1],
        "recognition": 100.0 * float(np.mean(recognize(case, table) == labels)),
    }
    if case != "sections":
        true = np.array([e.conductivity for e in entries(case)])
        gap = np.log(predict(case, table) / true)
        out["conductivity_error"] = 100.0 * float(np.sqrt(np.mean(gap**2)))
    return out


def by_structure(case: str, numbers) -> list[dict]:
    """The recognition of each structure (:func:`recognize`): the share of its images found, in
    %, and the structure most often found in its place, with its share."""
    labels = np.array([e.structure for e in entries(case)])
    found = recognize(case, numbers)
    rows = []
    for name in STRUCTURES:
        own = found[labels == name]
        others, counts = np.unique(own[own != name], return_counts=True)
        rows.append(
            {
                "structure": name,
                "recognition": 100.0 * float(np.mean(own == name)),
                "mistaken for": str(others[counts.argmax()]) if len(others) else "",
                "share": 100.0 * float(counts.max()) / len(own) if len(others) else 0.0,
            }
        )
    return rows


def standard_error(recognition: float, count: int = COUNT * len(STRUCTURES)) -> float:
    """The standard error of a recognition over ``count`` images, in %."""
    p = recognition / 100.0
    return 100.0 * math.sqrt(p * (1.0 - p) / count)


# -- the descriptors of morphoGen ---------------------------------------------------------------

#: The radii of the erosions (below zero) and dilations of the solid, in voxels
RADII = np.arange(-10.0, 10.01, 0.5)
#: The lags of the correlation functions, in voxels
LAGS = np.arange(1, 25)
#: The radii of the openings of the granulometry, in voxels
OPENINGS = np.arange(1.0, 12.01, 0.5)

_TIMED = 2 * len(STRUCTURES)  # the images that give the times, two of each structure


def _along(function, planar: bool) -> np.ndarray:
    """The mean over the axes of a function of the lag, without its value at zero."""
    return np.mean([function.values[a][1:] for a in ("xy" if planar else "xyz")], axis=0)


def _densities(im, planar) -> dict[str, np.ndarray]:
    from morphogen.analysis import parallel_sets

    at = parallel_sets(im, 1, [0.0])
    values = [at[k][0] for k in ("volume_fraction", "specific_surface")]
    values += [at["euler_density"][0]] if planar else [at["mean_curvature"][0],
                                                       at["euler_density"][0]]  # fmt: skip
    return {"fraction_surface": np.array(values[:2]), "minkowski": np.array(values)}


def _betti(im, planar) -> dict[str, np.ndarray]:
    from morphogen.analysis import betti_numbers

    b = betti_numbers(im)
    return {"betti_numbers": np.array([b.b0, b.b1, b.b2], dtype=float)}


def _covariance(im, planar) -> dict[str, np.ndarray]:
    from morphogen.analysis import covariance

    return {"covariance": _along(covariance(im, max_lag=int(LAGS[-1])), planar)}


def _lineal_path(im, planar) -> dict[str, np.ndarray]:
    from morphogen.analysis import lineal_path

    paths = [_along(lineal_path(im, phase, max_lag=int(LAGS[-1])), planar) for phase in (1, 0)]
    return {"lineal_path": np.concatenate(paths)}


def _cluster(im, planar) -> dict[str, np.ndarray]:
    from morphogen.analysis import two_point_cluster

    both = [_along(two_point_cluster(im, phase, max_lag=int(LAGS[-1])), planar) for phase in (1, 0)]
    return {"cluster_function": np.concatenate(both)}


def _granulometry(im, planar) -> dict[str, np.ndarray]:
    from morphogen.analysis import granulometry

    return {
        "granulometry": np.concatenate(
            [granulometry(im, phase, OPENINGS).fractions for phase in (1, 0)]
        )
    }


def _parallel(im, planar) -> dict[str, np.ndarray]:
    from morphogen.analysis import parallel_sets

    c = parallel_sets(im, 1, RADII)
    out = {
        "volume_curve": c["volume_fraction"],
        "surface_curve": c["specific_surface"],
        "curvature_curve": c["mean_curvature"],
        "euler_curve": c["euler_density"],
    }
    if planar:  # the curvature of a section is its Euler characteristic
        del out["curvature_curve"]
    return {**out, "minkowski_curves": np.concatenate(list(out.values()))}


def _homology(im, planar) -> dict[str, np.ndarray]:
    from morphogen.analysis import persistence

    diagrams = persistence(im, phase=1)
    size = float(RADII[-1])
    curves, pictures = [], []
    for k in range(2 if planar else 3):
        curves.append(diagrams.betti_curve(k, RADII))
        pictures.append(diagrams.image(k, births=(-size, size), lifetimes=(0.0, size),
                                       resolution=(10, 5)).ravel())  # fmt: skip
    return {"betti_curves": np.concatenate(curves), "persistence_images": np.concatenate(pictures)}


#: The descriptors of morphoGen, by their names: what they are
DESCRIPTORS = {
    "fraction_surface": "the volume fraction and the specific surface",
    "minkowski": "the four Minkowski densities: volume, surface, mean curvature, Euler "
                 "characteristic (three in a section)",
    "betti_numbers": "the three Betti numbers: pieces, tunnels, cavities",
    "covariance": "the covariance (two-point probability function), lags of 1 to 24 voxels",
    "lineal_path": "the lineal-path functions of the two phases, lags of 1 to 24 voxels",
    "cluster_function": "the two-point cluster functions of the two phases, lags of 1 to 24 voxels",
    "granulometry": "the openings of the two phases by balls of 1 to 12 voxels",
    "volume_curve": "the volume of the solid eroded and dilated by up to 10 voxels (the "
                    "distribution of the distances to the interface)",
    "surface_curve": "the surface of the solid eroded and dilated by up to 10 voxels",
    "curvature_curve": "the mean curvature of the solid eroded and dilated by up to 10 voxels",
    "euler_curve": "the Euler characteristic of the solid eroded and dilated by up to 10 voxels",
    "minkowski_curves": "the volume, the surface, the mean curvature and the Euler characteristic "
                        "of the solid eroded and dilated by up to 10 voxels (three in a section)",
    "betti_curves": "the Betti numbers of the solid eroded and dilated by up to 10 voxels, by "
                    "persistent homology",
    "persistence_images": "the persistence images of the solid eroded and dilated by up to 10 "
                          "voxels",
}  # fmt: skip

_MEASURES: tuple[tuple[Callable, tuple[str, ...]], ...] = (
    (_densities, ("fraction_surface", "minkowski")),
    (_betti, ("betti_numbers",)),
    (_covariance, ("covariance",)),
    (_lineal_path, ("lineal_path",)),
    (_cluster, ("cluster_function",)),
    (_granulometry, ("granulometry",)),
    (_parallel, ("volume_curve", "surface_curve", "curvature_curve", "euler_curve",
                 "minkowski_curves")),
    (_homology, ("betti_curves", "persistence_images")),
)  # fmt: skip


def measure(im, names=None) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """The numbers of the descriptors ``names`` (all of :data:`DESCRIPTORS` by default) on an
    image, and the time of each (seconds, that of the measure that gives it alone)."""
    names = _chosen(names)
    planar = im.data.shape[2] == 1
    numbers, times = {}, {}
    for function, gives in _MEASURES:
        if not set(gives) & set(names):
            continue
        start = time.perf_counter()
        found = function(im, planar)
        spent = time.perf_counter() - start
        for name in names:
            if name in found:
                numbers[name], times[name] = np.asarray(found[name], dtype=float), spent
    return numbers, times


def _chosen(names) -> list[str]:
    if names is None:
        return list(DESCRIPTORS)
    names = [names] if isinstance(names, str) else list(names)
    for name in names:
        if name not in DESCRIPTORS:
            raise ValueError(f"descriptor: among {list(DESCRIPTORS)}, got {name!r}")
    return names


def _measure(job) -> tuple[dict, dict]:
    case, number, names = job
    return measure(image(case, number), names)


@contextmanager
def _one_thread() -> Iterator[None]:
    """Within the block, the kernels, SciPy and the linear algebra on one thread."""
    import numba

    from morphogen import settings

    before, kernels = settings._threads, numba.get_num_threads()
    settings.set_num_threads(1)
    try:
        with settings.blas_on_one_thread():
            yield
    finally:
        settings._threads = before
        numba.set_num_threads(kernels)


def tables(case: str, names=None, *, processes: int = 1, progress=None) -> tuple[dict, dict]:
    """The tables of numbers of the descriptors ``names`` of morphoGen on a case (one row per
    image, what :func:`score` reads), and their times for one image, in seconds: the medians
    over the first images, two of each structure, measured alone and on one thread. The other
    images are shared by ``processes`` processes; ``progress(done, count)`` is called on the
    way."""
    from morphogen.parallel import process_pool

    names = _chosen(names)
    jobs = [(case, k, names) for k in range(len(entries(case)))]
    rows = []

    def add(row) -> None:
        rows.append(row)
        if progress is not None:
            progress(len(rows), len(jobs))

    with _one_thread():
        _measure(jobs[0])  # compiled, or read from the cache, before any time is taken
        for job in jobs[: len(jobs) if processes <= 1 else _TIMED]:
            add(_measure(job))
    if len(rows) < len(jobs):
        with process_pool(processes, 1) as pool:
            for row in pool.map(_measure, jobs[len(rows) :], chunksize=4):
                add(row)
    given = [name for name in names if name in rows[0][0]]
    return (
        {name: np.stack([row[0][name] for row in rows]) for name in given},
        {name: float(np.median([row[1][name] for row in rows[:_TIMED]])) for name in given},
    )


def solve(names=None, *, cases=CASES, processes: int = 1, progress=None) -> dict[str, dict]:
    """The results documents (:func:`read_results`) of descriptors of morphoGen: their tables
    on ``cases`` (:func:`tables`), scored."""
    import datetime

    import morphogen

    documents = {}
    for name in _chosen(names):
        documents[name] = {
            **dict.fromkeys(_FIELDS, ""),
            "benchmark": "descriptors",
            "version": VERSION,
            "descriptor": f"{name}: {DESCRIPTORS[name]}",
            "code": "morphoGen",
            "code_version": morphogen.__version__,
            "date": datetime.date.today().isoformat(),
            "cases": {},
        }
    for case in cases:
        numbers, times = tables(case, names, processes=processes, progress=progress)
        for name, table in numbers.items():
            documents[name]["cases"][case] = {**score(case, table),
                                              "time_ms": 1000.0 * times[name]}  # fmt: skip
    return documents


# -- the results files --------------------------------------------------------------------------

# the keys of a results file besides "cases", and what they hold
_FIELDS = {
    "benchmark": "",
    "version": "",
    "descriptor": "what the numbers are, in a line",
    "code": "the name of the code that computes them",
    "code_version": "its version",
    "contributor": "a name, an affiliation (optional)",
    "date": "YYYY-MM-DD",
    "notes": "anything worth knowing (optional)",
}

# the values of a case in a results file, with their formats and what they are
_VALUES = {
    "numbers": ("d", "how many numbers"),
    "recognition": (".1f", "%, the images whose structure is found"),
    "conductivity_error": (".1f", "%, the error on the conductivity"),
    "time_ms": (".3g", "ms for one image on one core (optional)"),
}


def _text(document: dict) -> str:
    """A results document (:func:`read_results` checks it first) as commented YAML."""
    doc = read_results(document)

    def quoted(text) -> str:
        return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"') + '"'

    lines = [
        f"# Results of the benchmark 'descriptors' of morphoGen (version {VERSION}). The scores",
        "# are those of `morphogen benchmark score`: complete the first lines and send the",
        f"# file (see the page {_PAGE}).",
        "benchmark: descriptors",
        f"version: {doc['version']}",
    ]
    for key, comment in _FIELDS.items():
        if comment:
            lines.append(f"{key}: {quoted(doc[key])}  # {comment}")
    lines.append("cases:")
    for case, values in doc["cases"].items():
        lines.append(f"  {case}:")
        for key, (form, comment) in _VALUES.items():
            if key in values:
                value = values[key]
                text = "null" if value is None else format(value, form)
                lines.append(f"    {key}: {text}  # {comment}")
    return "\n".join(lines) + "\n"


def write_results(path, document: dict) -> Path:
    """Write a results document in a file, as commented YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_text(document), encoding="utf-8")
    return path


def is_results(path) -> bool:
    """Whether a YAML file holds results of this benchmark."""
    import yaml

    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return isinstance(doc, dict) and doc.get("benchmark") == "descriptors"


def read_results(source) -> dict:
    """A results document read from a YAML file (or given as a mapping) and checked. Raises
    :class:`ValueError` with the list of what is wrong."""
    import yaml

    doc = source
    if not isinstance(source, dict):
        doc = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("benchmark") != "descriptors":
        raise ValueError("not a results file of the benchmark descriptors")
    errors = []
    if doc.get("version") != VERSION:
        errors.append(f"version: that of the benchmark is {VERSION}, got {doc.get('version')!r}")
    unknown = sorted(set(doc) - {*_FIELDS, "cases"})
    if unknown:
        errors.append(f"unknown keys: {unknown}")
    cases = doc.get("cases")
    if not isinstance(cases, dict) or not cases:
        errors.append("cases: a mapping of the cases scored")
        cases = {}
    clean = {key: doc.get(key, "") for key in _FIELDS} | {"cases": {}}
    for case, values in cases.items():
        if case not in CASES or not isinstance(values, dict):
            errors.append(f"cases: among {list(CASES)}, each a mapping, got {case!r}")
            continue
        needed = [k for k in _VALUES if k != "time_ms"]
        if case == "sections":
            needed.remove("conductivity_error")
        for key in sorted(set(values) - {*needed, "time_ms"}):
            errors.append(f"{case}: unknown value {key!r}")
        out = {}
        for key in (*needed, "time_ms"):
            value = values.get(key)
            number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if number and math.isfinite(value) and value >= 0:
                out[key] = value
            elif value is None and key == "time_ms":
                out[key] = None
            else:
                errors.append(f"{case}.{key}: a positive number, got {value!r}")
        if out.get("recognition", 0.0) > 100.0:
            errors.append(f"{case}.recognition: at most 100 %, got {out['recognition']!r}")
        clean["cases"][case] = out
    if errors:
        raise ValueError("results of the benchmark descriptors:\n  " + "\n  ".join(errors))
    return clean


def ranking(documents) -> list[dict]:
    """Results documents (or files) side by side, one row each: the descriptor, its code, how
    many numbers it has, its recognition and its error on the conductivity in each case (%),
    its time on a volume and on a section (ms). The best recognition comes first, in the mean
    over the cases that a document has."""
    rows = []
    for source in documents:
        doc = read_results(source)
        cases = doc["cases"]
        row = {
            "descriptor": str(doc["descriptor"]),
            "code": doc["code"],
            "numbers": "/".join(
                str(n) for n in dict.fromkeys(values["numbers"] for values in cases.values())
            ),
        }
        for case in CASES:
            row[case] = cases.get(case, {}).get("recognition")
        for case in CASES[:2]:
            row[f"{case}, conductivity"] = cases.get(case, {}).get("conductivity_error")
        row["ms, volume"] = cases.get("volumes", {}).get("time_ms")
        row["ms, section"] = cases.get("sections", {}).get("time_ms")
        rows.append(row)

    def mean(row) -> float:
        return float(np.mean([row[case] for case in CASES if row[case] is not None]))

    return sorted(rows, key=mean, reverse=True)


# -- the inputs of any code ---------------------------------------------------------------------


def read_numbers(path) -> np.ndarray:
    """A table of numbers from a file: ``.npy``, or text with one line per image in their
    order, the numbers separated by commas, semicolons, tabs or spaces. A first line of names
    is allowed; a column named ``image`` holds the number of each image, and may be in any
    order."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{path}: no number")
    mark = next((c for c in ",;\t" if c in lines[0]), None)
    rows = [[v.strip() for v in ln.split(mark)] for ln in lines]
    names = None
    try:
        [float(v) for v in rows[0]]
    except ValueError:
        names = [v.strip('"').lower() for v in rows.pop(0)]
    if len({len(row) for row in rows}) != 1 or (names and len(names) != len(rows[0])):
        raise ValueError(f"{path}: every line must have as many numbers")
    try:
        table = np.array([[float(v) for v in row] for row in rows])
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None
    if names and "image" in names:
        column = names.index("image")
        order = table[:, column]
        if not np.array_equal(np.sort(order), np.arange(len(order))):
            raise ValueError(f"{path}: the column image holds each number once, from 0 on")
        table = np.delete(table, column, axis=1)[np.argsort(order)]
    return table


def describe() -> dict:
    """The benchmark as data: its cases, its structures, its scores."""
    count = COUNT * len(STRUCTURES)
    return {
        "benchmark": "descriptors",
        "version": VERSION,
        "title": "the structure and the conductivity of random media read from the numbers "
        "measured on their images",
        "cases": {
            case: {
                "images": count,
                "voxels": [EDGE[case]] * (2 if case == "sections" else 3),
                "volume_fraction": 0.5,
                "specific_surface": SURFACE[case],
                "noise": NOISE if case == "noisy" else 0.0,
                "scores": [k for k in ("recognition", "conductivity_error")
                           if case != "sections" or k == "recognition"],
            }
            for case in CASES
        },
        "structures": dict(STRUCTURES),
        "parameters": dict(PARAMETERS),
        "folds": FOLDS,
    }  # fmt: skip


def protocol() -> str:
    """The protocol of the benchmark in Markdown (the ``README.md`` of its inputs)."""
    count = COUNT * len(STRUCTURES)
    lines = [
        "# The benchmark 'descriptors' of morphoGen",
        "",
        f"Version {VERSION}. How much do the numbers measured on an image say of its structure? "
        "Twelve random structures have the same volume fraction and the same specific surface. "
        "A descriptor (any list of numbers computed from the image alone) is judged on what it "
        "finds beyond these two.",
        "",
        f"The page of the benchmarks: {_PAGE}",
        "",
        "## Images",
        "",
        f"{count} images in each case, {COUNT} of each structure, periodic, of 0 (pores) and 1 "
        "(solid); half of each is solid:",
        "",
        "| case | voxels | specific surface, 1/voxel | |",
        "|---|---|---|---|",
        f"| `volumes` | {EDGE['volumes']} x {EDGE['volumes']} x {EDGE['volumes']} | "
        f"{SURFACE['volumes']:g} | |",
        f"| `noisy` | the same | | the same volumes, {100 * NOISE:g} % of the voxels of each "
        "phase changed at random |",
        f"| `sections` | {EDGE['sections']} x {EDGE['sections']} | {SURFACE['sections']:g} | "
        "plane sections of other volumes |",
        "",
        "| structure | |",
        "|---|---|",
        *(f"| `{name}` | {text} |" for name, text in STRUCTURES.items()),
        "",
        "Each image draws a parameter between 0 and 1 that varies its structure:",
        "",
        "| structure | parameter |",
        "|---|---|",
        *(f"| `{name}` | {text} |" for name, text in PARAMETERS.items()),
        "",
        "`morphogen benchmark inputs descriptors -o DIRECTORY` writes one file per case, "
        f"`<case>.npy` or `<case>.raw` (`uint8`, in the order of C, {count} images one after "
        "the other, the index of x before that of y and z), and `images.csv`: the case, the "
        "number of the image, its structure, its fold, its parameter and its conductivity.",
        "",
        "## Scores",
        "",
        "Compute the descriptor on every image, the same numbers with the same settings, and "
        "write one line per image, in their order (`.csv` or `.npy`). Then",
        "",
        "```bash",
        "pip install morphogen",
        "morphogen benchmark score volumes=volumes.csv noisy=noisy.csv sections=sections.csv "
        "-o results.yaml",
        "```",
        "",
        "One case is enough. The scores are read from the numbers in the same way for every "
        "descriptor:",
        "",
        "* each number is replaced by its rank among the training images, as a quantile of the "
        "normal law: units and logarithms do not matter;",
        f"* `recognition`: the share of the images whose structure is found by a linear "
        f"discriminant (its covariance shrunk by the rule of Ledoit and Wolf) fitted on the "
        f"other folds, {FOLDS} folds in all. Chance gives {CHANCE:.1f} %;",
        "* `conductivity_error` (volumes): the effective conductivity, the solid a hundred "
        "times more conductive than the pores, is predicted by a kernel regression of its "
        "logarithm fitted on the other folds (Gaussian kernel, its width and its ridge chosen "
        "within these folds); the score is the root mean square of the logarithm of the "
        "predicted value over the true one. For the noisy volumes, the true value is that of "
        "the volume without noise.",
        "",
        "Settings (sizes, filters) may be chosen on these images, as long as they are the same "
        "for all, and said in the file. A descriptor learnt on images must have been learnt on "
        "others.",
        "",
        "## Results",
        "",
        "Fill in the first lines of `results.yaml` and send it: a pull request that adds it to "
        "`benchmarks/results/descriptors/` of the repository of morphoGen, or an issue that "
        "holds it, with the tables of numbers.",
        "",
    ]
    return "\n".join(lines)


def write_inputs(directory, *, cases=None, formats=("npy",)) -> list[Path]:
    """Write the inputs of the benchmark in ``directory``: ``README.md`` (:func:`protocol`),
    ``images.csv`` and the images of ``cases`` (all by default), one file per case in each of
    ``formats``, ``<case>.npy`` or ``<case>.raw``. Returns the files written."""
    chosen = list(CASES) if cases is None else list(cases)
    for case in chosen:
        entries(case)
    for form in formats:
        if form not in ("npy", "raw"):
            raise ValueError(f"image formats: npy, raw, got {form!r}")
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    written = [out / "README.md", out / "images.csv"]
    written[0].write_text(protocol(), encoding="utf-8")
    with written[1].open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("case", "image", "structure", "fold", "parameter", "conductivity"))
        for case in chosen:
            for e in entries(case):
                k = "" if math.isnan(e.conductivity) else f"{e.conductivity:.5g}"
                writer.writerow((case, e.number, e.structure, e.fold, f"{e.parameter:.4f}", k))
    for case in chosen:
        count, n = len(entries(case)), EDGE[case]
        data = np.empty((count, n, n) if case == "sections" else (count, n, n, n), np.uint8)
        for k in range(count):
            data[k] = image(case, k).data.reshape(data.shape[1:])
        for form in formats:
            path = out / f"{case}.{form}"
            if form == "npy":
                np.save(path, data)
            else:
                path.write_bytes(data.tobytes())
            written.append(path)
    return written
