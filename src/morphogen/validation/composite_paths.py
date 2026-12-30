"""The random loading paths of an elasto-plastic fibre composite of Wu, Nguyen, Kilingar &
Noels (2020), fetched at run time, and the recurrent network that its authors trained on
them: an outside benchmark of the learned laws of :mod:`morphogen.learning`, whose own data
come from morphoGen's solvers.

**The cell.** A square of 0.02 x 0.02 mm of a matrix with 39.9 % of circular fibres along
``z`` (their mesh is in the archive), in plane strain and finite strains, periodic. The
fibres are hyperelastic (a potential of ``ln C``), the matrix elasto-plastic (J2, a
multiplicative split, isotropic hardening ``R = Y (1 - exp(-k gamma))``): :data:`MATERIALS`,
Table 1 of the paper.

**The paths** (:data:`SETS`). 9,957 random walks of the right stretch ``U``: from ``U = I``,
increments of random directions and of a norm of about 0.005, until the principal
stretches leave a ball of radius 0.1. Each is a table of the Green-Lagrange strain and of the
second Piola-Kirchhoff stress (MPa), homogenized, point after point; 58 to 2,578 points. 12
cyclic paths, in files of their own, join them for the training, and 46 more paths, kept out
of it, test the network: 6 random walks, 20 cyclic paths and 20 monotonic ones. The strain
in the plane is driven, the stress ``S33`` is a response too; ``S23 = S31 = 0``.

**The network of the paper** (:func:`published_network`): the strain in the plane through a
layer of 60 units, a gated recurrent unit of 100 hidden variables started at -1, two layers
of 100 units and the four stresses, 69,444 parameters; trained with PyTorch for 3 days of
one processor on 30 % of the paths (the archive does not say which). The archive holds its
trained parameters, read here as arrays of numbers: nothing is unpickled, and PyTorch is not
needed.

**The measure of the paper** (:func:`mean_squared_error`, its eq. 36): the mean square of
the gaps of the four stresses, each normalized by the half range of its values in the data
(:data:`STRESS_BOUNDS`), over paths brought to one length of 200 or 1000 points: the long
ones trimmed at their end, the short ones preceded by their natural state and followed by
their last point repeated (:meth:`PathSet.dataset`, ``padding="centre"``). The values of the
paper are in :data:`PAPER`.

The data are on Zenodo (doi:10.5281/zenodo.3902663) under the licence CC BY 4.0; morphoGen
ships none of them. :func:`fetch_composite_paths` downloads the archive (298 MB) and checks
its MD5 sum, or, for a try, only the test paths, the network and the first random walks, by
range requests.

L. Wu, V. D. Nguyen, N. G. Kilingar, L. Noels, "A recurrent neural network-accelerated
multi-scale model for elasto-plastic heterogeneous materials subjected to random cyclic and
non-proportional loading paths", Comput. Methods Appl. Mech. Engrg. 369 (2020) 113234,
doi:10.1016/j.cma.2020.113234 (the authors' version, whose pages are cited here:
https://hdl.handle.net/2268/248920).
"""

from __future__ import annotations

import hashlib
import io
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from morphogen.learning.data import Dataset

#: The archive of the record: its name, address, size in bytes and MD5 sum (Zenodo's)
ARCHIVE = "moammmpublic-master-publicationsData-2020_CMAME_RNN.zip"
URL = f"https://zenodo.org/api/records/3902663/files/{ARCHIVE}/content"
SIZE = 298040235
MD5 = "1ce4bfa0056278863f9d511906c4058f"
#: The SHA-256 sum of the list of its members (names, sizes and CRC-32 sums), which checks
#: the archive whose members are read by range requests
MEMBERS_SHA256 = "4ef8461a2edada500a4038ec82c3b235378f4dc8a1f401d575202f8a3607f557"
#: The dataset, the paper and the licence of the data
SOURCES = (
    "L. Wu, V. D. Nguyen, N. G. Kilingar, L. Noels, Data of 'A recurrent neural "
    "network-accelerated multi-scale model for elasto-plastic heterogeneous materials "
    "subjected to random cyclic and non-proportional loading paths', Zenodo (2020), "
    "doi:10.5281/zenodo.3902663",
    "L. Wu, V. D. Nguyen, N. G. Kilingar, L. Noels, Comput. Methods Appl. Mech. Engrg. 369 "
    "(2020) 113234, doi:10.1016/j.cma.2020.113234",
)
LICENCE = "CC BY 4.0"

_ROOT = ARCHIVE.removesuffix(".zip") + "/publicationsData/2020_CMAME_RNN/"
#: The sets of paths and their folders in the archive: those of the training of the paper
#: (``random``, ``cyclic``) and those that it kept to test its network
SETS = {
    "random": "torchTraining/allPaths/",
    "cyclic": "torchTraining/cyclicPaths/",
    "test random": "torchTesting/test_randomPath_noIn/",
    "test cyclic": "torchTesting/test_cyclicPath_stepConst/",
    "test monotonic": "torchTesting/test_monotonicPath_noIn/",
}
_NETWORK = "Fig7Fig8Fig9/model.pt"
_HEADER = "GL_XX;GL_XY;GL_XZ;GL_YY;GL_YZ;GL_ZZ;S_XX;S_XY;S_XZ;S_YY;S_YZ;S_ZZ"
#: The columns of the Voigt components (11, 22, 33, 23, 31, 12) among the six of a tensor
_VOIGT = [0, 3, 5, 4, 2, 1]
_ENGINEERING = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])

#: The stresses that the paper's network gives and that its measure reads: indices of Voigt
#: components (11, 22, 33, 12)
STRESSES = (0, 1, 2, 5)
#: The strains that the paper's network takes: indices of Voigt components (11, 22, 12)
STRAINS = (0, 1, 5)
#: The least and the largest strain (engineering shear) of the 9,969 training paths in the
#: components of :data:`STRAINS` (the archive's ``Bounds.dat``; the paper, eq. 38, prints those
#: of the tensor components)
STRAIN_BOUNDS = np.array([
    [-0.0984498925579178, -0.09852533512406443, 2.0 * -0.07426774449034497],
    [0.108808804206888, 0.10909585530603916, 2.0 * 0.0734263692135345],
])  # fmt: skip
#: The least and the largest stress (MPa) of the 9,969 training paths in the components of
#: :data:`STRESSES` (the archive's ``Bounds.dat``)
STRESS_BOUNDS = np.array([
    [-873.7377770332198, -893.8522554929774, -460.411, -151.17216402012832],
    [494.2546854021562, 502.4529620193684, 371.3288, 141.37446251413945],
])  # fmt: skip

#: The properties of the phases (MPa): Table 1 of the paper, p. 17
MATERIALS = {
    "fibre": {"bulk": 16670.0, "shear": 12500.0, "fraction": 0.399},
    "matrix": {"bulk": 2500.0, "shear": 1150.0, "yield": 100.0, "Y": 20.0, "k": 30.0},
}
#: What the paper gives of its network, and where (pages of the authors' version): the mean
#: squared errors of the paths that did not train it, by their length (sec. 4.2, p. 17), the
#: share of the paths that trained it (sec. 3.3, p. 15), its hidden variables and their first
#: value (sec. 3.1, p. 11; sec. 3.3, p. 15), the time of its training and of the
#: computation of one path (processor hours: Table 2, p. 23)
PAPER = {
    "mse": {200: 4.3e-6, 1000: 1.5e-5},
    "training": 0.3,
    "hidden": 100,
    "start": -1.0,
    "training_hours": 72.0,
    "path_hours": 2.0,
}


# -- fetching --------------------------------------------------------------------------------


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _number(member: str) -> int:
    return int(re.search(r"(\d+)\.csv$", member).group(1))


def _members(names, folder: str) -> list[str]:
    """The tables of a folder among the ``names`` of the members, by their numbers."""
    return sorted((n for n in names if n.startswith(folder) and n.endswith(".csv")), key=_number)


def _listing(archive: zipfile.ZipFile) -> str:
    text = "\n".join(f"{i.filename} {i.file_size} {i.CRC:08x}" for i in archive.infolist())
    return hashlib.sha256(text.encode()).hexdigest()


def fetch_composite_paths(directory, *, paths: int | None = None, timeout: float = 600.0) -> Path:
    """The archive of the record in ``directory``: downloaded whole (298 MB) and checked
    against its MD5 sum, or kept if it is there. With ``paths``, a small archive of the same
    members instead: ``paths`` random walks, the first that the archive stores, the 12 cyclic
    paths, the test paths and the trained network, read out of the record's archive by range
    requests (about 27 kB a path), its list of members checked against its SHA-256 sum and
    each member against its CRC-32 sum. The path of the archive, which the readers of this
    module take."""
    from morphogen.validation._remote import opened
    from morphogen.validation.alsi_foam import USER_AGENT, RemoteFile

    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    whole = folder / ARCHIVE
    if paths is None:
        if not (whole.is_file() and _md5(whole) == MD5):
            part = whole.with_suffix(".part")
            request = urllib.request.Request(URL, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                with open(part, "wb") as handle:
                    for block in iter(lambda: reply.read(1 << 22), b""):
                        handle.write(block)
            if _md5(part) != MD5:
                part.unlink()
                raise OSError(f"{ARCHIVE}: its MD5 sum is not the one Zenodo publishes")
            part.replace(whole)
        return whole
    if int(paths) < 1:
        raise ValueError("paths: at least one, or None for the whole archive")
    small = folder / f"composite_paths_{int(paths)}.zip"
    if small.is_file():
        return small
    part = small.with_suffix(".part")
    with opened(RemoteFile(URL, SIZE, block=1 << 20, timeout=timeout)) as remote:
        if _listing(remote) != MEMBERS_SHA256:
            raise OSError(f"{ARCHIVE}: its members are not those of the record")
        stored = sorted(remote.infolist(), key=lambda i: i.header_offset)
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as out:
            walks = 0
            for name in (i.filename for i in stored):  # neighbours come in one request
                if name.startswith(_ROOT + SETS["random"]) and name.endswith(".csv"):
                    walks += 1
                    wanted = walks <= int(paths)
                else:
                    wanted = name == _ROOT + _NETWORK or any(
                        name.startswith(_ROOT + sub) and name.endswith(".csv")
                        for sub in SETS.values()
                    )
                if wanted:
                    out.writestr(name, remote.read(name))
    return part.replace(small)


# -- the paths -------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PathSet:
    """Paths of the record: the ``name`` of their set (:data:`SETS`), the numbers of their
    files (``ids``), and for each its ``strain`` (Green-Lagrange, points x 6, Voigt 11, 22,
    33, 23, 31, 12, engineering shears) and its ``stress`` (second Piola-Kirchhoff, MPa),
    the first point the natural state."""

    name: str
    ids: np.ndarray
    strain: tuple[np.ndarray, ...]
    stress: tuple[np.ndarray, ...]

    def __len__(self) -> int:
        return len(self.strain)

    @property
    def lengths(self) -> np.ndarray:
        """The numbers of points of the paths."""
        return np.array([len(e) for e in self.strain])

    def subset(self, index) -> PathSet:
        """The paths of ``index``."""
        index = np.arange(len(self))[np.asarray(index)]
        return PathSet(self.name, self.ids[index], tuple(self.strain[k] for k in index),
                       tuple(self.stress[k] for k in index))  # fmt: skip

    def _rows(self, points: int, padding: str) -> tuple[np.ndarray, np.ndarray]:
        """The points of each path that the rows of a table of ``points`` hold (paths x
        points), and whether each is a point of the path after its natural state, met for
        the first time."""
        if padding not in ("end", "centre"):
            raise ValueError(f"padding: 'end' or 'centre', got {padding!r}")
        if int(points) < 3:
            raise ValueError("points: at least three")
        lengths, steps = self.lengths[:, None], np.arange(int(points))[None, :]
        before = np.zeros_like(lengths)
        if padding == "centre":  # one natural state more, and half of what is missing
            before = 1 + np.maximum(int(points) - lengths - 1, 0) // 2
        rows = steps - before
        return np.clip(rows, 0, lengths - 1), (rows > 0) & (rows < lengths)

    def dataset(self, points: int | None = None, *, padding: str = "end") -> Dataset:
        """The paths at one number of ``points``, as the learned laws take them (by default
        that of the longest): the first ones of the longer paths; the shorter ones followed
        by their last point repeated (a strain that is held, a stress that must not move),
        with ``padding="centre"`` also preceded by their natural state repeated, as many
        points as follow (the paper's sec. 3.3 and the archive's scripts). A unit time a
        step: the paths have no time, the materials no viscosity. No path is interpolated:
        their stresses between two points are not known."""
        points = int(self.lengths.max()) if points is None else int(points)
        rows, _ = self._rows(points, padding)
        strain = np.stack([e[r] for e, r in zip(self.strain, rows, strict=True)])
        stress = np.stack([s[r] for s, r in zip(self.stress, rows, strict=True)])
        times = np.broadcast_to(np.arange(points, dtype=float), rows.shape)
        return Dataset(times, strain, stress, "green-lagrange",
                       {"source": SOURCES[0], "licence": LICENCE, "set": self.name})  # fmt: skip

    def mask(self, points: int | None = None, *, padding: str = "end") -> np.ndarray:
        """Which points of :meth:`dataset` (paths x points) are those of the paths, neither
        their natural state nor repeated."""
        points = int(self.lengths.max()) if points is None else int(points)
        return self._rows(points, padding)[1]


def read_paths(archive, name: str = "random", *, number: int | None = None) -> PathSet:
    """The paths of a set of :data:`SETS`, read from the archive without extracting it, in
    the order of the numbers of their files (the first ``number`` of them)."""
    if name not in SETS:
        raise ValueError(f"set: one of {', '.join(SETS)}, got {name!r}")
    ids, strain, stress = [], [], []
    with zipfile.ZipFile(archive) as z:
        for member in _members(z.namelist(), _ROOT + SETS[name])[:number]:
            header, _, body = z.read(member).partition(b"\n")
            if header.decode("ascii", "replace").strip() != _HEADER:
                raise ValueError(f"{member}: not the columns of the record")
            table = np.loadtxt(io.BytesIO(body), delimiter=";", ndmin=2)
            ids.append(_number(member))
            strain.append(table[:, _VOIGT] * _ENGINEERING)
            stress.append(table[:, 6:][:, _VOIGT])
    if not ids:
        raise ValueError(f"{archive}: no path of the set {name!r}")
    return PathSet(name, np.array(ids), tuple(strain), tuple(stress))


def split(n: int, *, training: float | int = PAPER["training"], validation: float | int = 0.05,
          calibration: float | int = 0.0, seed: int = 0) -> dict[str, np.ndarray]:  # fmt: skip
    """The random walks shared out as in the paper: a share of ``training`` of the ``n``
    paths, drawn at random (30 %; the archive does not say which ones it drew), and the rest
    to ``test`` it. The paths of the early stopping (``validation``) and of the conformal band
    (``calibration``), which the paper has not, are drawn next, out of the test. Shares, or
    numbers of paths; the indices of each set, in increasing order. The training paths come
    first in the draw: those of a smaller number are among those of a larger one, and the
    other sets are the last ones, the same whatever the training."""
    n = int(n)
    sizes = {}
    for name, size in (("training", training), ("validation", validation),
                       ("calibration", calibration)):  # fmt: skip
        sizes[name] = int(size) if isinstance(size, (int, np.integer)) else round(size * n)
        if sizes[name] < 0:
            raise ValueError(f"{name}: a share or a number of paths")
    if sizes["training"] < 1 or sum(sizes.values()) >= n:
        raise ValueError(f"split: {n} paths leave some to train and some to test")
    order = np.random.default_rng(seed).permutation(n)
    stop = n - sizes["validation"]
    out = {"training": order[: sizes["training"]], "validation": order[stop:],
           "calibration": order[stop - sizes["calibration"] : stop],
           "test": order[sizes["training"] : stop - sizes["calibration"]]}  # fmt: skip
    return {name: np.sort(index) for name, index in out.items()}


# -- the measure and the network of the paper ------------------------------------------------


def mean_squared_error(predicted, stress, mask=None) -> float:
    """The measure of the paper (its eq. 36): the mean square of the gaps of the stresses
    11, 22, 33 and 12 (arrays ..., 6; MPa), each over the half range of its values in the
    data (:data:`STRESS_BOUNDS`); of the points of ``mask`` only, if given."""
    half = 0.5 * (STRESS_BOUNDS[1] - STRESS_BOUNDS[0])
    gap = (np.asarray(predicted, dtype=float) - np.asarray(stress, dtype=float))[..., STRESSES]
    square = np.mean((gap / half) ** 2, axis=-1)
    return float(np.mean(square if mask is None else square[np.asarray(mask)]))


def relative_errors(predicted, stress, mask) -> np.ndarray:
    """The gaps of the stresses along each path (paths x points x 6) relative to the root
    mean square of its stresses, over its points in ``mask`` (paths): the measure of
    :func:`morphogen.learning.errors`, the repeated points left out."""
    mask = np.asarray(mask)[..., None]
    gap = np.sum(((np.asarray(predicted) - np.asarray(stress)) * mask) ** 2, axis=(1, 2))
    return np.sqrt(gap / np.sum((np.asarray(stress) * mask) ** 2, axis=(1, 2)))


def _logistic(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _leaky(x):
    return np.where(x > 0.0, x, 0.1 * x)


@dataclass(frozen=True, eq=False)
class PublishedNetwork:
    """The network that the authors trained, from its parameters (``layers``: the matrix and
    the bias of the input layer, the two pairs of the gated recurrent unit, those of the two
    hidden layers and of the output). The normalized strains go through ``leaky(W x + b)``
    (a slope of 0.1 below zero) into the unit of ``hidden`` variables, started at ``start``:
    ``r, z = sigmoid(...)``, ``n = tanh(W u + b + r (H h + c))``, ``h' = (1 - z) n + z h``;
    two layers and a linear one give the normalized stresses."""

    layers: tuple[tuple[np.ndarray, np.ndarray], ...]
    start: float = PAPER["start"]

    @property
    def hidden(self) -> int:
        return self.layers[2][0].shape[1]

    @property
    def n_parameters(self) -> int:
        return sum(w.size + b.size for w, b in self.layers)

    def predict(self, strain, times=None) -> np.ndarray:
        """The second Piola-Kirchhoff stresses (paths x points x 6, MPa) of Green-Lagrange
        strains (paths x points x 6, or one path), from their first point; ``times`` is not
        used (that of the models of :mod:`morphogen.learning`)."""
        strain = np.asarray(strain, dtype=float)
        single = strain.ndim == 2
        strain = strain[None] if single else strain
        middle, half = 0.5 * STRAIN_BOUNDS.sum(0), 0.5 * np.diff(STRAIN_BOUNDS, axis=0)[0]
        entry, (wi, bi), (wh, bh), first, second, last = self.layers
        x = (strain[..., STRAINS] - middle) / half
        gi = _leaky(x @ entry[0].T + entry[1]) @ wi.T + bi
        n, points, h = *strain.shape[:2], self.hidden
        state = np.full((n, h), self.start)
        states = np.empty((n, points, h))
        for t in range(points):
            gh = state @ wh.T + bh
            gates = _logistic(gi[:, t, : 2 * h] + gh[:, : 2 * h])
            new = np.tanh(gi[:, t, 2 * h :] + gates[:, :h] * gh[:, 2 * h :])
            state = new + gates[:, h:] * (state - new)
            states[:, t] = state
        y = _leaky(states @ first[0].T + first[1])
        y = _leaky(y @ second[0].T + second[1]) @ last[0].T + last[1]
        out = np.zeros_like(strain)
        out[..., STRESSES] = (0.5 * STRESS_BOUNDS.sum(0)
                              + 0.5 * np.diff(STRESS_BOUNDS, axis=0)[0] * y)  # fmt: skip
        return out[0] if single else out


#: The components of the strain and of the stress in the order of the network's file (11, 12,
#: 22 and 11, 12, 22, 33) that give those of :data:`STRAINS` and :data:`STRESSES`
_STRAIN_ORDER, _STRESS_ORDER = [0, 2, 1], [0, 2, 3, 1]
#: The arrays of the trained network in its file (single precision, by rows): of each layer,
#: the matrix and the bias, their numbers in the file and the shape of the matrix
_ARRAYS = ((4, 5, (60, 3)), (2, 1, (300, 60)), (3, 0, (300, 100)), (6, 7, (100, 100)),
           (8, 9, (100, 100)), (10, 11, (4, 100)))  # fmt: skip


def published_network(archive) -> PublishedNetwork:
    """The network of the paper with its trained parameters, read from the archive of the
    record: the raw arrays of its TorchScript file, without unpickling anything."""
    with zipfile.ZipFile(archive) as z:
        raw = z.read(_ROOT + _NETWORK)
    layers = []
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for matrix, bias, shape in _ARRAYS:
            w, b = (np.frombuffer(z.read(f"model/data/{k}"), dtype="<f4").astype(float)
                    for k in (matrix, bias))  # fmt: skip
            if w.size != shape[0] * shape[1] or b.size != shape[0]:
                raise ValueError(f"{_NETWORK}: not the arrays of the network of the paper")
            layers.append((w.reshape(shape), b))
    (entry, shift), (last, constant) = layers[0], layers[-1]
    layers[0] = (entry[:, _STRAIN_ORDER], shift)
    layers[-1] = (last[_STRESS_ORDER], constant[_STRESS_ORDER])
    return PublishedNetwork(tuple(layers))
