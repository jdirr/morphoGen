"""The published results of PRISMS-Fatigue on the aluminium 7075-T6: the slips of polycrystals
cycled by its crystal plasticity finite elements, against which
:mod:`morphogen.homogenization.fatigue_indicators` and morphoGen's own cycles are set.

Dataset 161 of Materials Commons (Yaghoobi et al. 2021, doi:10.13011/m3-rcyy-gx13, Open Data
Commons Attribution License) holds, for three textures (:data:`TEXTURES`: random, cubic,
rolled), thirty periodic volumes of 29³ voxels of 2.5 µm and some 250 equiaxed grains, cycled
at ±0.7 % of axial strain. Of each it gives the grains and their orientations, and at every
element the net plastic shears of the twelve octahedral slip systems and the stresses
normal to their planes at the last peak and the last valley. :func:`fetch` downloads one
volume (17 MB) and :func:`read` reads it into an :class:`Instantiation`, whose
:meth:`~Instantiation.sub_bands` are the largest indicators of its grains. The pickled files of
the dataset are left alone: loading them would run the code that they hold.

Two comparisons:

**The post-processing alone.** The indicators of the 30 volumes of a texture, from their
slips and stresses, against the 50 highest grains that Stopka et al. (2021, Fig. 3a)
plot (:data:`HIGHEST_GRAINS`, read on the figure)::

    volumes = [read("random", number, "data") for number in range(30)]
    highest([v.sub_bands() for v in volumes], 10) / HIGHEST_GRAINS["random"]

**The cycles as well.** :func:`simulate` takes a volume through the same path with
morphoGen's FFT solver, and :func:`compare_grains` sets its grains against the published
ones. What is the same: the grains, the lattices, the elastic moduli, the slip systems, the
macroscopic path (axial strain imposed, no lateral mean stress, no mean shear, periodic
fluctuations, compression first, 1 %/s). What is not:

* *the law* (:func:`aluminium`). In both, ``dγ/dt = (|τ - x| - r)^n / K^n`` with ``n = 75``. In
  PRISMS-Fatigue ``r = 0``, ``K = g γ0^(-1/n)`` (``g`` 35 MPa, ``γ0`` 1e-3 /s) and two
  backstresses of Ohno and Wang, ``dx = h dγ - r_x (|x| r_x / h)^70 x |dγ|``, linear until they
  saturate at ``h / r_x``: 100 MPa after a slip of 5e-5, and 95 MPa after 7e-4. morphoGen
  has one backstress per system. The first of the two, saturated within the elastic
  transition, becomes the threshold ``r`` = 100 MPa; the second keeps its modulus ``h`` and is
  linear, as it is until it saturates: the few grains whose slip goes beyond 7e-4 are too
  stiff here. With ``recovery=True`` it is that of Armstrong and Frederick, ``dx = h dγ - r_x x
  |dγ|``, of the same modulus and saturation, but bent from the start: too soft below. No
  value is fitted;
* *the elements*: trilinear hexahedra with one integration point there, with eight and a
  constant volume change (B-bar) here;
* *the kinematics*: finite strains there; here small ones, or finite ones by
  ``kinematics="finite"``."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

from morphogen.homogenization.crystal import slip_systems
from morphogen.homogenization.fatigue_indicators import (
    GrainIndicators,
    SlipBands,
    SlipHistory,
    SlipState,
    cycle_indicators,
)
from morphogen.homogenization.fft_nonlinear import NonlinearFFTProblem
from morphogen.homogenization.materials import Material
from morphogen.image import VoxelImage
from morphogen.orientations import matrix_to_euler
from morphogen.validation import materials_commons

DATASET = 161
LICENCE = "Attribution License (ODC-By)"
SOURCES = (
    "M. Yaghoobi, K.S. Stopka, A. Lakshmanan, V. Sundararaghavan, J.E. Allison, D.L. McDowell "
    "(2021), PRISMS-Fatigue computational framework for fatigue analysis in polycrystalline "
    "metals and alloys, npj Computational Materials 7, 38, doi:10.1038/s41524-021-00506-8",
    "The dataset of the same: Materials Commons, doi:10.13011/m3-rcyy-gx13, ODC-By",
    "K.S. Stopka, M. Yaghoobi, J.E. Allison, D.L. McDowell (2021), Simulated effects of sample "
    "size and grain neighborhood on the modeling of extreme value fatigue response, "
    "Acta Materialia 217, 117524, doi:10.1016/j.actamat.2021.117524",
)
_ROOT = "/Texture_Effect_Al7075T6"
#: The folder of the thirty volumes of each texture in the dataset
TEXTURES = {name: f"{_ROOT}/{name}_equiaxed_periodic" for name in ("random", "cubic", "rolled")}
#: The input file of the simulations of the three textures
PARAMETERS = f"{_ROOT}/simulation_files/prm_0.prm"
VOLUMES = 30
#: The voxels of a volume, and their side (mm)
SHAPE = (29, 29, 29)
VOXEL = 0.0025
#: The slip systems of the tables: the normals of their planes, three systems on each, and
#: their directions
NORMALS = np.repeat([[1, 1, 1], [1, -1, -1], [-1, -1, 1], [-1, 1, -1]], 3, axis=0) / np.sqrt(3.0)
DIRECTIONS = np.array(
    [[0, 1, -1], [-1, 0, 1], [1, -1, 0], [0, -1, 1], [-1, 0, -1], [1, 1, 0],
     [0, -1, -1], [1, 0, 1], [-1, 1, 0], [0, 1, 1], [1, 0, -1], [-1, -1, 0]]
) / np.sqrt(2.0)  # fmt: skip
#: The yield stress (MPa) and the weight of the normal stress in the indicators
YIELD = 517.0
WEIGHT = 10.0
#: The constitutive parameters of the input file: elastic moduli (MPa), slip resistance (MPa),
#: reference rate (1/s), exponent, and modulus (MPa), recovery and exponent of the backstresses
ALUMINIUM = {
    "cubic": (107.3e3, 60.9e3, 28.3e3),
    "resistance": 35.0,
    "rate": 1e-3,
    "exponent": 75.0,
    "backstresses": ((2.0e6, 2.0e4, 70.0), (1.35e5, 1421.0, 70.0)),
}
#: The amplitude of the axial strain and the time of half a reversal (s)
AMPLITUDE = 0.007
REVERSAL = 0.7
#: The highest indicators over the sub-bands of the grains of the 30 volumes of each texture,
#: the ten highest, read on the plot of the paper (Fig. 3a) to 0.02e-3 (to 0.05e-3 for the
#: cubic texture, whose markers overlap)
HIGHEST_GRAINS = {
    "random": 1e-3 * np.array([6.86, 6.51, 6.29, 6.16, 6.09, 6.02, 5.94, 5.87, 5.80, 5.75]),
    "cubic": 1e-3 * np.array([4.10, 3.96, 3.91, 3.90, 3.89, 3.88, 3.86, 3.86, 3.85, 3.85]),
    "rolled": 1e-3 * np.array([8.70, 8.29, 7.50, 7.46, 7.31, 6.99, 6.95, 6.88, 6.85, 6.79]),
}
#: One volume of 160³ voxels and some 41 000 grains (Fig. 3c): its highest grain and its
#: 50th, read to 0.03e-3; what the thirty volumes of 7 400 grains should extrapolate to
LARGE_VOLUME_GRAINS = 41_000
LARGE_VOLUME = {
    "random": (9.43e-3, 6.20e-3),
    "cubic": (4.50e-3, 3.77e-3),
    "rolled": (9.82e-3, 7.00e-3),
}


# -- the published volumes ----------------------------------------------------------------------


@dataclass(frozen=True)
class Instantiation:
    """A volume of the dataset: the ``grains`` of its voxels (labels from 1), the
    ``rotations`` of the labels (labels x 3 x 3, from the axes of the sample to those of the
    crystal; the identity for the label 0, which no voxel has), and the slip systems at the
    ``peak`` and at the ``valley`` of its last cycle, by voxel."""

    grains: np.ndarray
    rotations: np.ndarray
    peak: SlipState
    valley: SlipState

    def bands(self) -> SlipBands:
        """The bands of its grains, one voxel thick, along the planes of the tables."""
        return SlipBands(self.grains, self.rotations, NORMALS)

    def indicators(self, k: float = WEIGHT) -> np.ndarray:
        """The indicator of each voxel and slip system."""
        return cycle_indicators(self.peak, self.valley, YIELD, k=k)

    def sub_bands(self, k: float = WEIGHT) -> GrainIndicators:
        """The largest indicator of each grain over its sub-bands of 8 voxels."""
        return self.bands().sub_band_maxima(self.indicators(k))


def read_table(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The labels (an image), the slips and the normal stresses (voxels x 12, in the order of
    the image) of a table ``MaxTen_*.csv`` or ``MaxComp_*.csv``: a row per element, its grain,
    its centre (mm), the net plastic shears of the twelve systems and the stresses (MPa)
    normal to their planes; the columns after them are left out."""
    lines = text.splitlines()
    first = 0 if lines and lines[0].lstrip()[:1].isdigit() else 1
    rows = np.loadtxt(lines[first:], delimiter=",", usecols=range(28), ndmin=2)
    index = np.rint(rows[:, 1:4] / VOXEL - 0.5).astype(int)
    if index.min() < 0 or not np.allclose((index + 0.5) * VOXEL, rows[:, 1:4], atol=1e-6):
        raise ValueError("read_table: elements that are not the voxels of a grid of 2.5 µm")
    shape = tuple(int(n) for n in index.max(axis=0) + 1)
    place = np.ravel_multi_index(tuple(index.T), shape)
    if place.size != np.prod(shape) or np.unique(place).size != place.size:
        raise ValueError("read_table: one element for each voxel of the image")
    ordered = np.empty_like(rows)
    ordered[place] = rows
    return ordered[:, 0].astype(int).reshape(shape), ordered[:, 4:16], ordered[:, 16:28]


def read_rotations(text: str) -> np.ndarray:
    """The rotations from the axes of the sample to those of the crystal of the grains of a
    table ``orientations_*.txt``: a row per grain, its label and its Rodrigues vector, that of the
    inverse rotation. The labels without a row have the identity."""
    rows = np.atleast_2d(np.loadtxt(text.splitlines()))
    rows = rows[rows[:, 0] > 0]
    r = rows[:, 1:4]
    cross = np.zeros((len(r), 3, 3))
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        cross[:, j, i], cross[:, i, j] = r[:, k], -r[:, k]
    square = np.einsum("ij,ij->i", r, r)[:, None, None]
    turn = (1.0 - square) * np.eye(3) + 2.0 * (r[:, :, None] * r[:, None, :] + cross)
    out = np.tile(np.eye(3), (int(rows[:, 0].max()) + 1, 1, 1))
    out[rows[:, 0].astype(int)] = np.swapaxes(turn / (1.0 + square), 1, 2)
    return out


def read_parameters(text: str) -> dict:
    """The constants of :data:`ALUMINIUM`, the amplitude of the axial strain and the instants
    of the reversals, from an input file ``.prm`` of PRISMS-Plasticity."""
    found = dict(re.findall(r"^\s*set\s+(.+?)\s*=\s*(.*?)\s*$", text, flags=re.MULTILINE))

    def numbers(name: str) -> list[float]:
        return [float(v) for v in found[name].split(",")]

    law = numbers("User Material Constants 1")
    imposed = numbers("Vertices Periodic BCs row 2")
    row = numbers("Elastic Stiffness row 1")
    return {
        "cubic": (row[0], row[1], numbers("Elastic Stiffness row 4")[3]),
        "resistance": numbers("Initial Slip Resistance")[0],
        "rate": law[0],
        "exponent": 1.0 / law[1],
        "backstresses": ((law[6], law[8], law[10]), (law[7], law[9], law[11])),
        "amplitude": imposed[3] / float(found["Domain size X"]),
        "times": numbers("Tabular Periodic Time Table"),
    }


def fetch(texture: str, number: int, directory) -> Path:
    """The three files of the volume ``number`` (0 to 29) of a ``texture`` (:data:`TEXTURES`),
    downloaded where they are missing in a folder of ``directory`` that bears its name: this
    folder. 17 MB."""
    if texture not in TEXTURES:
        raise ValueError(f"prisms_fatigue: one of {tuple(TEXTURES)}, got {texture!r}")
    target = Path(directory) / texture
    names = _names(number)
    if any(not (target / name).is_file() for name in names):
        listed = {f.name: f for f in materials_commons.folder(DATASET, TEXTURES[texture])}
        for name in names:
            materials_commons.fetch(DATASET, listed[name], target)
    return target


def _names(number: int) -> tuple[str, str, str]:
    if not 0 <= number < VOLUMES:
        raise ValueError(f"prisms_fatigue: the volumes 0 to {VOLUMES - 1}, got {number}")
    return f"MaxTen_{number}.csv", f"MaxComp_{number}.csv", f"orientations_{number}.txt"


def read(texture: str, number: int, directory) -> Instantiation:
    """The volume ``number`` of a ``texture``, fetched into ``directory`` at need."""
    target = fetch(texture, number, directory)
    tension, compression, turns = ((target / n).read_text() for n in _names(number))
    labels, *peak = read_table(tension)
    again, *valley = read_table(compression)
    if not np.array_equal(labels, again):
        raise ValueError(f"prisms_fatigue: the two tables of {texture} {number} disagree")
    last = REVERSAL * np.array([11.0, 13.0])
    return Instantiation(
        labels, read_rotations(turns), SlipState(last[0], *peak), SlipState(last[1], *valley)
    )


# -- the same volumes by morphoGen ----------------------------------------------------------------


def aluminium(parameters: Mapping = ALUMINIUM, *, recovery: bool = False) -> Material:
    """The aluminium of the published simulations in the crystal plasticity of morphoGen (the
    module says what the translation keeps): threshold, viscosity and one backstress, linear
    or, with ``recovery``, saturating by the law of Armstrong and Frederick."""
    first, second = parameters["backstresses"]
    n = parameters["exponent"]
    law = {
        "tau0": first[0] / first[1],
        "K": parameters["resistance"] * parameters["rate"] ** (-1.0 / n),
        "n": n,
        "C": second[0],
        "D": second[1] if recovery else 0.0,
    }
    return Material.from_config(
        {
            "cubic": list(parameters["cubic"]),
            "crystal_plasticity": {"families": {"octahedral": law}},
        }
    )


def strain_path(cycles: int = 1, steps: int = 20) -> dict:
    """The published path: the axial strain between -0.7 % and +0.7 %, compression first, one
    reversal in 1.4 s, in ``steps`` steps (half of them for the first ramp); the mean
    lateral stresses and the mean shear strains are zero. Three ``cycles`` were published; with
    a linear backstress the first is already the stabilized one."""
    if cycles < 1 or steps < 2:
        raise ValueError("strain_path: one cycle and two steps or more")
    ends = 2 * cycles + 1
    times = [0.0] + [REVERSAL * (2 * i + 1) for i in range(ends)]
    axial = [0.0] + [AMPLITUDE * (-1.0 if i % 2 == 0 else 1.0) for i in range(ends)]
    return {
        "times": times,
        "increments": [steps // 2] + [steps] * (ends - 1),
        "strain": {"11": axial, "23": 0.0, "31": 0.0, "12": 0.0},
    }


@dataclass(frozen=True)
class SimulatedCycle:
    """A volume cycled by morphoGen: the :class:`Instantiation` of its last cycle (the
    systems in the order of the tables) and the axial ``strain`` and ``stress`` (MPa) of the
    path, by step, with the ``result`` of the solver."""

    volume: Instantiation
    strain: np.ndarray
    stress: np.ndarray
    result: object


def simulate(volume: Instantiation, *, cycles: int = 1, steps: int = 20, material=None,
             **options) -> SimulatedCycle:  # fmt: skip
    """The grains of a ``volume`` through :func:`strain_path` by the FFT solver, of a
    ``material`` (:func:`aluminium` by default); ``options`` of
    :class:`~morphogen.homogenization.fft_nonlinear.NonlinearFFTProblem`
    (``kinematics="finite"``)."""
    image = VoxelImage(np.ones(volume.grains.shape, dtype=np.uint8), (VOXEL,) * 3)
    problem = NonlinearFFTProblem(
        image, {1: aluminium() if material is None else material}, grains=volume.grains,
        orientations=matrix_to_euler(volume.rotations), **options,
    )  # fmt: skip
    path = strain_path(cycles, steps)
    history = SlipHistory(problem, times=path["times"][-2:])
    result = problem.run(path, monitor=history)
    # the systems of the solver in the order and the senses of the tables
    normals, directions = slip_systems("octahedral")
    same = (NORMALS @ normals.T) * (DIRECTIONS @ directions.T)
    order = np.argmax(np.abs(same), axis=1)
    sense = np.sign(same[np.arange(12), order])
    peak, valley = (
        SlipState(s.time, sense * s.slips[:, order], s.normal_stress[:, order])
        for s in (history[t] for t in path["times"][-2:])
    )
    cycled = Instantiation(volume.grains, volume.rotations, peak, valley)
    return SimulatedCycle(cycled, result.strain[:, 0], result.stress[:, 0], result)


def axial_stress(state: SlipState) -> float:
    """The mean axial stress of a volume without mean lateral stress, from the stresses normal
    to the four {111} planes: their sum is 4/3 of the trace."""
    return float(3.0 * state.normal_stress.mean())


def compare_grains(published: GrainIndicators, computed: GrainIndicators, count: int = 10) -> dict:
    """The indicators of the same grains by two computations: the ``rank_correlation``
    (Spearman) and the ``correlation`` of the grains, the median ``ratio`` computed over
    published and its 5 % and 95 % quantiles (``ratios``), the ratio of the ``highest``
    grains, how many of the ``count`` highest are ``shared`` and the ``rank`` that the published
    highest grain has in the computed ones."""
    if not np.array_equal(published.grains, computed.grains):
        raise ValueError("compare_grains: the same grains")
    a, b = published.values, computed.values
    ratio = b / a
    top = [set(np.argsort(-v, kind="stable")[:count]) for v in (a, b)]
    return {
        "rank_correlation": float(stats.spearmanr(a, b).statistic),
        "correlation": float(np.corrcoef(a, b)[0, 1]),
        "ratio": float(np.median(ratio)),
        "ratios": tuple(float(q) for q in np.quantile(ratio, [0.05, 0.95])),
        "highest": float(b.max() / a.max()),
        "shared": len(top[0] & top[1]),
        "rank": int(1 + np.sum(b > b[np.argmax(a)])),
    }
