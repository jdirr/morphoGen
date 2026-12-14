"""The patchy square tiles of Lin et al. (2026): the 10,430 coarse-grained simulations of their
dataset, the descriptors and the splits that their code computed from them, fetched at run
time, read without their code, and the values of the paper beside them.

**The record.** Lin et al. simulated every design of a square tile of 3 x 3 beads with
patches at up to 12 sites (3 per edge; 1043 designs that differ by more than a rotation)
and 10 protrusion ratios ``p = 0.1, 0.2, ..., 1.0``: 400 tiles annealed by Langevin dynamics
in a periodic square of ``80 sqrt(2)`` bead diameters. The final configurations are on
Figshare (doi:10.6084/m9.figshare.33456571, ``square_dataset.zip``: 2.8 GB, 6.7 GB unpacked,
one LAMMPS data file per run); the descriptors that their code computed from them (RDF, BO
and VC: 193 values per run), their split into 8,344 runs for training and 2,086 for the
test, and the descriptors of their ideal targets are in their code's repository
(github.com/popolin522/dNA, read at the commit :data:`COMMIT`). Neither states a licence:
morphoGen ships none of it. :func:`fetch` downloads what is asked for into a folder, each
file checked against its SHA-256 sum (those already there with the right sum are kept).

**The designs.** A file is named ``abcde.fg.data``: the codes ``a b c d`` (0 to 7) of the
four edges and the protrusion ratio ``e.fg``. Read from the snapshots (the paper does not
say it): the edges run clockwise around the tile, and the three bits of a code, from the
most significant, are the sites of the edge met clockwise; so the twelve bits of the four
codes are the sites read clockwise around the tile (:func:`design_of`), and a design is the
same tile under the cyclic shifts of three bits (its rotations), while its mirror image is
another design. The patch beads' centres lie at ``(1 + p) D`` from the tile's centre.

**The snapshots** (:func:`read_snapshot`): the beads of each tile (type 1 the core, 3 its
central bead, 2 the patches), unwrapped about the tile's centre, the centres of the tiles
(the points whose descriptors the paper computes) and the orientations of their squares.

**The checks** (theory notes §300). :func:`paper_descriptors` computes the 193 values of a
snapshot by the published definitions (:mod:`morphogen.analysis.order`), to set against the
authors' (:func:`processed`, :class:`Processed`); :func:`exact_targets` gives those of the
paper's targets on exact periodic tilings, against the authors' finite patches
(:func:`targets`). The record holds every design, so the true loss of a candidate of an
inverse design (:mod:`morphogen.design.adjoint`; :func:`design_space`, :func:`rotations`) is
that of its run (:func:`true_losses`, :meth:`Processed.rows`), and the best run of the record
for a target (:func:`oracle`) bounds what any inverse design over the record can reach.
:data:`PAPER` holds the paper's values, :data:`TARGETS` the names of its targets.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: The commit of the authors' code whose processed data are read.
COMMIT = "1cba67ca861af382f0491ed9dd831c2161bcb218"
_CODE = f"https://raw.githubusercontent.com/popolin522/dNA/{COMMIT}/data/"
_ARCHIVE = "https://ndownloader.figshare.com/files/68283715"

#: The files: url, size in bytes, SHA-256 sum.
FILES = {
    "simulations": (
        _ARCHIVE,
        2811123487,
        "a489261a305cce52e6629ca380759ac977a98fe3bb00913015deb9622de170e7",
    ),
    "x_train": (
        _CODE + "datasets/dataset_x_RDF%2BBO%2BVC_train.csv",
        550959,
        "8057fbb397f0b9468264470258543de17b479add851cec5e1e08a72a1a9425eb",
    ),
    "x_test": (
        _CODE + "datasets/dataset_x_RDF%2BBO%2BVC_test.csv",
        137931,
        "837cc7701162db26d37d3b7915bce8b24201b857d81f158d1ed0cb32d2fe143a",
    ),
    "y_train": (
        _CODE + "datasets/dataset_y_RDF%2BBO%2BVC_train.csv",
        14976076,
        "1046a9c0bfd854c5240dfa8dfb37e256abe5b1bef980ad71032d9ba2a19c4942",
    ),
    "y_test": (
        _CODE + "datasets/dataset_y_RDF%2BBO%2BVC_test.csv",
        3747441,
        "d4b49280dd319070fd7db1228fc446a52f10cd72e7d35159ef19990814e9a414",
    ),
    "targets": (
        _CODE + "targets/target_y_RDF%2BBO%2BVC.csv",
        18277,
        "ef9dd99eaa4e7273c8110f9190c83c471108ccb1431b19457364cff32219cb7f",
    ),
}
_NAMES = {"simulations": "square_dataset.zip"}


def _local_name(key: str) -> str:
    if key in _NAMES:
        return _NAMES[key]
    return urllib.request.url2pathname(FILES[key][0].rsplit("/", 1)[-1]).replace("%2B", "+")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(names, directory, *, timeout: float = 600.0, largest: float = 1e9) -> dict[str, Path]:
    """Download the files ``names`` (keys of :data:`FILES`: ``simulations``, the archive of
    the snapshots; ``x_train``, ``x_test``, ``y_train``, ``y_test``, the designs and
    descriptors of the authors' split; ``targets``, the descriptors of their ideal targets)
    into ``directory``, each checked against its SHA-256 sum (those already there with the
    right sum are kept); their paths by name. Files larger than ``largest`` bytes (the
    archive: 2.8 GB) are refused unless it is raised."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    names = [names] if isinstance(names, str) else list(names)
    out = {}
    for name in names:
        if name not in FILES:
            raise ValueError(f"{name}: not a file of the record ({', '.join(FILES)})")
        url, size, sha = FILES[name]
        if size > largest:
            raise ValueError(f"{name}: {size / 1e9:.1f} GB; raise 'largest' to fetch it")
        path = folder / _local_name(name)
        if not (path.is_file() and _sha256(path) == sha):
            tmp = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(url, timeout=timeout) as response:
                with open(tmp, "wb") as handle:
                    for block in iter(lambda: response.read(1 << 22), b""):
                        handle.write(block)
            tmp.replace(path)
            if _sha256(path) != sha:
                path.unlink()
                raise OSError(
                    f"{name}: its SHA-256 sum is not that of the record (a page of the "
                    "server in its place?)"
                )
        out[name] = path
    return out


# -- the designs -------------------------------------------------------------------------------


def design_of(name: str) -> tuple[np.ndarray, float]:
    """The twelve bits of a run's design, the sites read clockwise around the tile, and its
    protrusion ratio, from its file name ``abcde.fg[.data]``."""
    stem = Path(name).name
    if stem.endswith(".data"):
        stem = stem[:-5]
    left, _, right = stem.partition(".")
    if len(left) != 5 or not left.isdigit() or not right.isdigit():
        raise ValueError(f"{name}: not a name abcde.fg of the record")
    codes = [int(c) for c in left[:4]]
    if max(codes) > 7:
        raise ValueError(f"{name}: edge codes are 0 to 7")
    bits = np.array([(c >> s) & 1 for c in codes for s in (2, 1, 0)], dtype=np.int8)
    return bits, float(f"{left[4]}.{right}")


def name_of(bits, protrusion: float) -> str:
    """The file name (without ``.data``) of a design: the inverse of :func:`design_of`."""
    b = np.asarray(bits, dtype=int).reshape(4, 3)
    codes = "".join(str(int(4 * r[0] + 2 * r[1] + r[2])) for r in b)
    whole, frac = f"{protrusion:.2f}".split(".")
    return f"{codes}{whole}.{frac}"


def canonical(bits) -> np.ndarray:
    """The rotation of a design (cyclic shifts of three bits) of least value read as a binary
    number, the first bit most significant: the representative of its class."""
    b = np.asarray(bits, dtype=np.int8).ravel()
    if b.size != 12:
        raise ValueError("a design has 12 bits")
    turns = [np.roll(b, -3 * k) for k in range(4)]
    return min(turns, key=lambda t: tuple(t.tolist()))


# -- the snapshots -----------------------------------------------------------------------------


@dataclass
class Snapshot:
    """The final configuration of a run: its design (``bits``, ``protrusion``), the side of
    its periodic square ``box`` (bead diameters; the square ``[lo, lo + box)``, ``lo`` its
    corner), the ``centres`` of its tiles (n x 2, their central beads), the orientation of
    their squares ``angles`` (radians in ``[0, pi/2)``: the direction of the nearest edge
    normal from the x axis), and its beads: ``positions`` (m x 2, unwrapped about the centre
    of their tile), ``tile`` (the index of their tile) and ``kind`` (1 core, 2 patch, 3 the
    central bead), and the time step at which it was written."""

    name: str
    bits: np.ndarray
    protrusion: float
    box: float
    lo: float
    centres: np.ndarray
    angles: np.ndarray
    positions: np.ndarray
    tile: np.ndarray
    kind: np.ndarray
    timestep: int

    @property
    def n_tiles(self) -> int:
        return len(self.centres)

    def patches(self, i: int) -> np.ndarray:
        """The patch beads of tile ``i`` in its own frame: its centre at the origin and its
        nearest edge normal along x."""
        sel = (self.tile == i) & (self.kind == 2)
        d = self.positions[sel] - self.centres[i]
        a = self.angles[i]
        rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        return d @ rot.T


def read_snapshot(source, name: str | None = None) -> Snapshot:
    """A LAMMPS data file of the record (a path, or its bytes with its ``name``) as a
    :class:`Snapshot`."""
    if isinstance(source, (bytes, bytearray)):
        text = source.decode("utf-8")
        if name is None:
            raise ValueError("the bytes of a snapshot need its name")
    else:
        path = Path(source)
        text = path.read_text(encoding="utf-8")
        name = name or path.name
    lines = text.splitlines()
    timestep = 0
    if "timestep =" in lines[0]:
        timestep = int(lines[0].rsplit("=", 1)[1])
    lo = hi = None
    start = stop = None
    for i, line in enumerate(lines):
        if line.endswith("xlo xhi"):
            lo, hi = (float(v) for v in line.split()[:2])
        elif line.startswith("Atoms"):
            start = i + 1
        elif start is not None and stop is None and line[:1].isalpha():
            stop = i
    if lo is None or start is None:
        raise ValueError(f"{name}: not a LAMMPS data file with a box and atoms")
    rows = [line.split() for line in lines[start:stop] if line.strip()]
    data = np.array([[float(v) for v in r[:6]] for r in rows])
    box = hi - lo
    molecule = data[:, 1].astype(np.int64)
    kind = data[:, 2].astype(np.int8)
    xy = data[:, 3:5]
    order = np.argsort(molecule, kind="stable")
    molecule, kind, xy = molecule[order], kind[order], xy[order]
    ids, tile = np.unique(molecule, return_inverse=True)
    centres = np.empty((len(ids), 2))
    central = kind == 3
    if np.bincount(tile[central], minlength=len(ids)).min() != 1:
        raise ValueError(f"{name}: a tile without its central bead (type 3)")
    centres[tile[central]] = xy[central]
    d = xy - centres[tile]
    d -= box * np.round(d / box)
    positions = centres[tile] + d
    # the orientation of each square: the core beads next to the centre (at one diameter)
    near = (kind == 1) & (np.abs(np.hypot(d[:, 0], d[:, 1]) - 1.0) < 0.25)
    phi = np.mod(np.arctan2(d[near, 1], d[near, 0]), np.pi / 2)
    # the mean of the four on the circle of period pi/2
    s = np.bincount(tile[near], weights=np.sin(4 * phi), minlength=len(ids))
    c = np.bincount(tile[near], weights=np.cos(4 * phi), minlength=len(ids))
    angles = np.mod(np.arctan2(s, c) / 4.0, np.pi / 2)
    bits, protrusion = design_of(name)
    return Snapshot(
        name=Path(name).name,
        bits=bits,
        protrusion=protrusion,
        box=float(box),
        lo=float(lo),
        centres=np.mod(centres - lo, box) + lo,
        angles=angles,
        positions=positions,
        tile=tile.astype(np.int64),
        kind=kind,
        timestep=timestep,
    )


def snapshots(archive, names=None) -> Iterator[Snapshot]:
    """The snapshots of the archive ``square_dataset.zip`` (all, or those of the file names
    ``names``), read one at a time."""
    with zipfile.ZipFile(archive) as z:
        members = {Path(m).name: m for m in z.namelist() if m.endswith(".data")}
        wanted = sorted(members) if names is None else [Path(n).name for n in names]
        for n in wanted:
            key = n if n.endswith(".data") else n + ".data"
            if key not in members:
                raise KeyError(f"{n}: not a run of the archive")
            yield read_snapshot(z.read(members[key]), key)


# -- the authors' processed data ---------------------------------------------------------------


def _csv(path) -> tuple[list[str], list[list[str]]]:
    text = Path(path).read_text(encoding="utf-8") if not hasattr(path, "read") else path.read()
    rows = [line.split(",") for line in io.StringIO(text).read().splitlines() if line]
    return rows[0], rows[1:]


#: The columns of the three descriptors in the authors' vectors of 193 values
BLOCKS = {"RDF": slice(0, 18), "BO": slice(18, 158), "VC": slice(158, 193)}


@dataclass
class Processed:
    """The authors' split: the ``names`` of the runs, their designs (``bits``: n x 12, the
    sites clockwise; ``protrusion``) and their descriptors ``y`` (n x 193: 18 of the RDF,
    140 of the BO, 35 of the VC, in the authors' columns ``columns``)."""

    names: list[str]
    bits: np.ndarray
    protrusion: np.ndarray
    y: np.ndarray
    columns: list[str]

    @property
    def x(self) -> np.ndarray:
        """The designs as the authors' inputs: the 12 bits, then ``p``."""
        return np.column_stack([self.bits.astype(float), self.protrusion])

    def block(self, family: str) -> np.ndarray:
        """The columns of one descriptor: ``RDF``, ``BO`` or ``VC``."""
        return self.y[:, BLOCKS[family]]

    def __add__(self, other: Processed) -> Processed:
        """Both parts of the split in one (the training runs then the test runs)."""
        if self.columns != other.columns:
            raise ValueError("the parts have different descriptors")
        return Processed(
            names=self.names + other.names,
            bits=np.vstack([self.bits, other.bits]),
            protrusion=np.concatenate([self.protrusion, other.protrusion]),
            y=np.vstack([self.y, other.y]),
            columns=list(self.columns),
        )

    def rows(self, designs) -> np.ndarray:
        """The row of the run of each design (12 bits then ``p``; any rotation of the
        bits, ``p`` to the nearest tenth), -1 where there is none."""
        d = np.atleast_2d(np.asarray(designs, dtype=float))
        if d.shape[1] != 13:
            raise ValueError("a design is 12 bits then the protrusion ratio")
        index = {
            (tuple(canonical(b).tolist()), round(float(p), 1)): k
            for k, (b, p) in enumerate(zip(self.bits, self.protrusion, strict=True))
        }
        out = np.empty(len(d), dtype=np.int64)
        for k, row in enumerate(d):
            bits = np.rint(row[:12]).astype(np.int8)
            key = (tuple(canonical(bits).tolist()), round(float(row[12]), 1))
            out[k] = index.get(key, -1)
        return out


def processed(x_path, y_path) -> Processed:
    """The designs and descriptors of one part of the authors' split (the files ``x_train``
    and ``y_train``, or ``x_test`` and ``y_test``, of :func:`fetch`)."""
    hx, rx = _csv(x_path)
    hy, ry = _csv(y_path)
    if len(rx) != len(ry):
        raise ValueError("the designs and the descriptors have different numbers of rows")
    col = hx.index("source_filename")
    names = [r[col] for r in rx]
    x = np.array([[float(v) for i, v in enumerate(r) if i != col] for r in rx])
    bits = np.array([design_of(n)[0] for n in names])
    if not np.array_equal(bits, x[:, :12].astype(np.int8)):
        raise ValueError("the bits of the designs differ from their file names")
    return Processed(
        names=names,
        bits=bits,
        protrusion=np.round(x[:, 12], 6),
        y=np.array([[float(v) for v in r] for r in ry]),
        columns=hy,
    )


def targets(path) -> dict[str, np.ndarray]:
    """The authors' descriptors of their ideal targets (the file ``targets``), by their names
    (``square_lattice``, ``Pythagorean_lattice``...)."""
    header, rows = _csv(path)
    if header[0] != "lattice_name":
        raise ValueError(f"{path}: not the file of the targets")
    return {r[0]: np.array([float(v) for v in r[1:]]) for r in rows}


# -- the paper's descriptors, its targets and the checks of its inverse design -----------------

#: The authors' names of their targets and morphoGen's reference tilings
#: (:func:`morphogen.analysis.order.reference_tiling`); their ``gyrated_hexagonal_lattice`` has
#: the vertices of the snub hexagonal tiling 3.3.3.3.6.
TARGETS = {
    "square_lattice": "4.4.4.4",
    "triangular_lattice": "3.3.3.3.3.3",
    "3_4_6_4_lattice": "3.4.6.4",
    "4_8_8_lattice": "4.8.8",
    "3_12_2_lattice": "3.12.12",
    "4_6_12_lattice": "4.6.12",
    "kagome_lattice": "3.6.3.6",
    "hexagonal_lattice": "6.6.6",
    "3_4_6_lattice": "3.3.3.3.6",
    "32434_lattice": "3.3.4.3.4",
    "3342_lattice": "3.3.3.4.4",
    "Pythagorean_lattice": "pythagorean",
    "gyrated_truncated_hexagonal_lattice": "gyrated_truncated_hexagonal",
    "gyrated_hexagonal_lattice": "gyrated_hexagonal",
}

#: Values of the paper (Lin et al. 2026): the record, the error of its surrogate of BO + VC
#: on the test runs (mean squares of the min-max scaled gaps, Fig. 5), the protrusion ratio
#: and the rank among the top 20 of the design shown for each target (Fig. 6), the targets
#: it found absent from the record, and the rates at which the designs of a tiling left out
#: of the training were found again among the top K (Fig. 7d, 20 trials).
PAPER = {
    "runs": 10430,
    "designs": 1043,
    "tiles": 400,
    "steps": (1_000_000, 1_000_000, 50_000_000),
    "test_mse": 2.33e-3,
    "test_mse_best": 4.31e-4,
    "test_mse_worst": 5.69e-2,
    "shown": {
        "4.4.4.4": (0.126, 1),
        "3.3.3.3.3.3": (0.899, 1),
        "3.6.3.6": (0.565, 1),
        "gyrated_truncated_hexagonal": (0.204, 7),
        "3.3.4.3.4": (0.406, 1),
        "3.3.3.4.4": (0.178, 1),
        "3.3.3.3.6": (0.696, 1),
        "pythagorean": (0.135, 2),
    },
    "absent": ("6.6.6", "4.6.12", "4.8.8", "3.4.6.4", "3.12.12"),
    "recovered": {
        "pythagorean": {5: 7, 20: 8, 50: 11, 100: 11},
        "gyrated_truncated_hexagonal": {5: 1, 20: 2, 50: 6, 100: 9},
        "3.3.3.4.4": {5: 11, 20: 11, 50: 11, 100: 11},
    },
}


def design_space():
    """The designs of the record for :mod:`morphogen.design.adjoint`: 12 bits and the
    protrusion ratio in ``[0.1, 1]``."""
    from morphogen.design.adjoint import DesignSpace

    return DesignSpace.binary(12, bounds=[(0.1, 1.0)])


def rotations():
    """The rotations of a tile for :mod:`morphogen.design.adjoint`: the cyclic shifts of its
    four edges of three bits."""
    from morphogen.design.adjoint import CyclicBlocks

    return CyclicBlocks(blocks=4, size=3)


def paper_descriptors(centres, box, *, which=("RDF", "BO", "VC")) -> np.ndarray:
    """The descriptors of Lin et al. of the centres of tiles in a periodic square of side
    ``box``, by their published definitions (:func:`morphogen.analysis.order.order_descriptors`):
    RDF, the peaks of ``g(r)`` in rings 1.5 diameters wide, the positions of the 2nd to 10th
    over the first further divided by 9, then the heights over the first; BO, the laws of
    ``|psi_k|`` over the ``k`` nearest neighbours for ``k = 2..8``; VC, the law of the Voronoi
    areas over the disc of the median distance to the nearest neighbour, in 35 bins on
    ``[1, 3]``."""
    from morphogen.analysis.order import order_descriptors

    names = {"RDF": "rdf", "BO": "bo", "VC": "vc"}
    which = tuple(which)
    if not which or any(w not in names for w in which):
        raise ValueError(f"which: among {tuple(names)}")
    d = order_descriptors(
        centres, (box, box), which=tuple(names[w] for w in which), rdf_bin_width=1.5
    )
    if "rdf" in d:
        d["rdf"] = d["rdf"].copy()
        d["rdf"][:9] /= 9.0
    return np.concatenate([d[names[w]] for w in which])


def exact_targets(*, which=("BO", "VC")) -> dict[str, np.ndarray]:
    """The descriptors of the paper's targets on morphoGen's exact periodic tilings (their
    tied neighbours averaged), by the authors' names (:data:`TARGETS`)."""
    from morphogen.analysis.order import reference_descriptors

    names = {"BO": "bo", "VC": "vc"}
    if not which or any(w not in names for w in which):
        raise ValueError("which: BO and VC (the RDF of an ideal tiling has no width)")
    return {
        k: reference_descriptors(v, which=tuple(names[w] for w in which))
        for k, v in TARGETS.items()
    }


def true_losses(data: Processed, designs, target, scale, *, family=("BO", "VC")) -> np.ndarray:
    """The ground truth of candidate designs: the mean squares of the gaps between the
    descriptors of their runs in ``data`` (the columns of ``family``) and ``target``, both
    through ``scale`` (e.g. a surrogate's :meth:`~morphogen.design.adjoint.Surrogate.scale`);
    NaN for a design without a run."""
    cols = np.concatenate([np.arange(193)[BLOCKS[f]] for f in family])
    rows = data.rows(designs)
    goal = scale(np.asarray(target, dtype=float))
    out = np.full(len(rows), np.nan)
    have = rows >= 0
    if have.any():
        out[have] = np.mean((scale(data.y[rows[have]][:, cols]) - goal) ** 2, axis=1)
    return out


def oracle(data: Processed, target, scale, *, family=("BO", "VC")) -> tuple[np.ndarray, np.ndarray]:
    """Every run of ``data`` ranked by its loss to ``target`` (as :func:`true_losses`): their
    rows and losses, the best first. The record holds every design, so its best run bounds
    what an inverse design over the record can reach."""
    cols = np.concatenate([np.arange(193)[BLOCKS[f]] for f in family])
    goal = scale(np.asarray(target, dtype=float))
    loss = np.mean((scale(data.y[:, cols]) - goal) ** 2, axis=1)
    order = np.argsort(loss, kind="stable")
    return order, loss[order]
