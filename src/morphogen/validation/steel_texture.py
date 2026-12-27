"""The texture of a sheet of 1008 steel stretched along five paths, measured by neutron
diffraction, against the polycrystal computed from its texture as received.

**The data.** Creuziger et al. (2014) stretched a sheet of low-carbon steel (body-centred cubic)
along five paths, to about 10, 20 and 30 % of true strain: uniaxial tension along its rolling
and its transverse direction (``RD``, ``TD``), plane strain along each (``PSRD``, ``PSTD``) and
balanced biaxial tension (``BB``). They measured the pole figures {110}, {200} and {211} of the
sheet as received and of the fifteen others, and predicted these with the self-consistent code
VPSC from 24 938 weighted orientations fitted to the first. The record on NIST's Materials Data
Repository (CC0, 11 MB) holds the figures, the orientations of start and those of VPSC, and the
inputs of VPSC: :func:`fetch` downloads it and :func:`read` reads it.

**The model.** :func:`stretch` gives an orientation drawn from those of start to each voxel of a
periodic cube and stretches it along the path (:data:`PATHS`) in finite strains with morphoGen's
crystal plasticity: the velocity gradient, the slip systems {110}<111> and {112}<111>, the
elasticity, the strengths, the hardening and the exponent of the rate are those of the inputs of
VPSC, so that the two models differ by the neighbours of the grains alone (each grain in the mean
medium there, among its own neighbours here). Nothing is fitted.

**The comparison.** :func:`pole_figures` gives the figures of a set of orientations on the points
of those measured, each pole spread by a kernel of 4 degrees, the width that best gives back the
figures of the sheet as received from its orientations. :func:`compare` compares the changes from
the sheet as received, predicted and measured: how alike their patterns are (``correlation``) and
the share of the change predicted that took place (``pace``: below one, the model turns the
texture too fast). The pace depends on the width of the kernel, the correlation hardly.

Creuziger, A., Hu, L., Gnäupel-Herold, T., Rollett, A. D. (2014). Crystallographic texture
evolution in 1008 steel sheet during multi-axial tensile strain paths. *Integr. Mater. Manuf.
Innov.* 3, 1-19.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from morphogen.io.popla import MeasuredPoleFigure, read_grains, read_pole_figures

#: The archive of the record hdl:11115/231: its address, its size in bytes and its SHA-256 sum (of
#: 2026-12-25; the record gives none)
RECORD = ("https://materialsdata.nist.gov/pid/rest/local/cdcs/Repository_Data.zip", 10610537,
          "75958716fb0d2a0d58c4e59294abfe2cd1fd1e82e5dcdd521bc7e474646389cf")  # fmt: skip
#: The rates of stretching along the rolling, transverse and normal directions of each path, as
#: the inputs of VPSC give them
PATHS = {"RD": (1.0, -0.64, -0.36), "TD": (-0.63, 1.0, -0.37), "PSRD": (1.0, -0.1, -0.9),
         "PSTD": (-0.1, 1.0, -0.9), "BB": (1.0, 1.0, -2.0)}  # fmt: skip
#: The nominal strains of the sheets (%)
LEVELS = (10, 20, 30)
#: The crystal of the inputs of VPSC: C11, C12 and C44 (GPa); the Voce law of the strength of the
#: slip systems, ``tau0 + tau1 (1 - exp(-theta0 G / tau1))`` (MPa) for the slip ``G`` of all the
#: systems; the exponent of the rate
CRYSTAL = {"elastic": (233.0, 135.0, 117.0), "tau0": 111.0, "tau1": 137.0, "theta0": 389.0,
           "exponent": 20.0}  # fmt: skip


@dataclass(frozen=True)
class SheetTextures:
    """The record of Creuziger et al. (:func:`read`): the sheets are named by their path and
    level (``"RD20"``)."""

    #: The pole figures of the sheet as received, and of the others
    start: list[MeasuredPoleFigure]
    figures: dict[str, list[MeasuredPoleFigure]]
    #: Bunge angles (degrees) and shares of the orientations fitted to the sheet as received
    orientations: np.ndarray
    weights: np.ndarray
    #: The true strain along the first stretch of the path that VPSC gave to each sheet
    strains: dict[str, float]
    #: The orientations and shares that VPSC predicted
    vpsc: dict[str, tuple[np.ndarray, np.ndarray]]


def fetch(directory, *, timeout: float = 600.0) -> Path:
    """The archive of the record in ``directory``, downloaded (11 MB) unless it is there already,
    and checked against its size and SHA-256 sum."""
    from morphogen.validation.fibre_scans import _fetch

    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    url, size, sha = RECORD
    return _fetch(url, folder / url.rsplit("/", 1)[1], size, sha, "sha256", timeout)


def read(path) -> SheetTextures:
    """The record, from its archive."""
    with zipfile.ZipFile(path) as archive:
        root = "Repository_Data/"

        def figures(name):
            return read_pole_figures(archive.read(f"{root}Experimental_epf_files/1008{name}.epf"))

        names = [f"{p}{level}" for p in PATHS for level in LEVELS]
        predicted = {n: archive.read(f"{root}VPSC_weights/1008{n}_VPSC.tex") for n in names}
        orientations, weights = read_grains(archive.read(f"{root}VPSC_weights/1008AR.wts"))
        return SheetTextures(
            start=figures("UNDEFsym"),
            figures={n: figures(f"{n}sym") for n in names},
            orientations=orientations,
            weights=weights,
            strains={n: float(raw.split(b"\n")[0].split(b"=")[1]) for n, raw in predicted.items()},
            vpsc={n: read_grains(raw) for n, raw in predicted.items()},
        )


def material(active: float = 4.0):
    """The crystal of the inputs of VPSC (:data:`CRYSTAL`), its slip a power law of the stress.
    morphoGen's isotropic hardening sums a saturating term over the systems, where Voce's law
    takes the slip of all of them together: the two are the same when ``active`` systems share
    the slip equally."""
    from morphogen.homogenization.crystal import CrystalPlasticity
    from morphogen.homogenization.materials import Material

    tau1, slope = CRYSTAL["tau1"], CRYSTAL["theta0"] / CRYSTAL["tau1"]
    family = (0.0, tau1 / active, active * slope, 0.0, 0.0, CRYSTAL["tau0"], CRYSTAL["exponent"])
    return replace(Material.cubic(*(1e3 * c for c in CRYSTAL["elastic"])),
                   crystal_plasticity=CrystalPlasticity((("bcc110", family),
                                                         ("bcc112", family))))  # fmt: skip


def deformation(path: str, strains, steps: int):
    """The loading path of a sheet: its displacement gradient ``exp(e r) - 1`` along each axis,
    ``r`` the rates of :data:`PATHS`, in ``steps`` equal steps of true strain ``e`` to the
    largest of ``strains``, each of which is reached at the end of a step (a time is a strain)."""
    from morphogen.homogenization.paths import LoadingPath

    goals = np.unique(np.asarray(strains, dtype=float))
    if goals[0] <= 0:
        raise ValueError("deformation: positive strains")
    even = np.linspace(0.0, goals[-1], steps + 1)
    apart = np.abs(even[:, None] - goals).min(axis=1) > 0.3 * even[1]
    times = np.unique(np.r_[0.0, even[1:][apart[1:]], goals])
    values = np.zeros((len(times), 6))
    values[:, :3] = np.expm1(times[:, None] * np.array(PATHS[path]))
    return LoadingPath(tuple(times), tuple(map(tuple, values)), (True,) * 6, increments=(1,))


def stretch(data: SheetTextures, path: str, strains, *, n: int = 10, steps: int = 16,
            seed: int = 0, tol: float = 1e-3) -> dict:  # fmt: skip
    """A periodic cube of ``n**3`` grains, a voxel each, their orientations drawn from those of
    the sheet as received, stretched along ``path``: its orientations at the ``start`` and at
    each of the ``strains`` (``orientations``, a mapping), and its mean Cauchy ``stress`` there
    (MPa; 11, 22, 33, 23, 31, 12)."""
    from morphogen.homogenization.fft_nonlinear import NonlinearFFTProblem
    from morphogen.image import VoxelImage
    from morphogen.texture import sample_texture

    drawn = sample_texture(np.random.default_rng(seed), data.orientations, n**3,
                           weights=data.weights)  # fmt: skip
    cube = VoxelImage(np.zeros((n, n, n), dtype=np.uint8), spacing=(1.0 / n,) * 3, periodic=True)
    problem = NonlinearFFTProblem(cube, {0: material()}, grains=np.arange(n**3).reshape(n, n, n),
                                  orientations=drawn, kinematics="finite", tol=tol,
                                  newton_tol=tol)  # fmt: skip
    strains = [float(e) for e in strains]
    result = problem.run(deformation(path, strains, steps), fields=strains)
    at = {e: int(np.argmin(np.abs(result.times - e))) for e in strains}
    return {"start": drawn, "orientations": {e: result.texture(e)[0] for e in strains},
            "stress": {e: result.cauchy[k] for e, k in at.items()}}  # fmt: skip


def pole_figures(orientations, like: list[MeasuredPoleFigure], *, weights=None,
                 halfwidth: float = 4.0, symmetric: bool = True) -> list[np.ndarray]:  # fmt: skip
    """The densities of the poles of ``orientations`` on the points of the measured figures
    ``like``, each pole spread by a kernel of ``halfwidth`` degrees; ``symmetric``: with the
    mirrors of a rolled sheet, as the measured figures were given."""
    from morphogen.texture import axis_density, poles

    count = len(orientations)
    w = np.ones(count) / count if weights is None else np.asarray(weights, float) / np.sum(weights)
    out = []
    for figure in like:
        directions = poles(orientations, figure.indices)
        axes, each = directions.reshape(-1, 3), directions.shape[1]
        density = axis_density(figure.directions().reshape(-1, 3), axes, np.repeat(w, each) / each,
                               halfwidth).reshape(figure.density.shape)  # fmt: skip
        if symmetric:  # the mean over the points and their mirrors, which are on the rings too
            a = figure.azimuth
            apart = [
                np.abs((b[:, None] - a + 180.0) % 360.0 - 180.0) for b in (180.0 - a, -a, a + 180.0)
            ]
            if max(d.min(axis=1).max() for d in apart) > 1e-6:
                raise ValueError("pole_figures: azimuths without their mirrors")
            density = (density + sum(density[:, d.argmin(axis=1)] for d in apart)) / 4.0
        out.append(density)
    return out


def compare(predicted, before, figures: list[MeasuredPoleFigure],
            start: list[MeasuredPoleFigure]) -> dict[str, float]:  # fmt: skip
    """The change of the pole figures of a model, from the densities ``before`` to those
    ``predicted``, against that measured from ``start`` to ``figures``, weighted by the areas
    of the points: their ``correlation``; the ``pace``, the least-squares factor from the change
    predicted to the one measured; the root mean squares of both changes (``change``,
    ``measured``) and of the difference of the figures themselves (``error``), in multiples of a
    random texture; ``explained``, the share of the square of the measured change that the
    prediction accounts for."""
    p, m, d, w = [], [], [], []
    for new, old, figure, first in zip(predicted, before, figures, start, strict=True):
        p.append((new - old).ravel())
        m.append((figure.density - first.density).ravel())
        d.append((new - figure.density).ravel())
        w.append(figure.areas().ravel() / len(figures))
    p, m, d, w = (np.concatenate(v) for v in (p, m, d, w))

    def mean(v):
        return float((w * v).sum())

    a, b = p - mean(p), m - mean(m)
    return {"correlation": mean(a * b) / np.sqrt(mean(a * a) * mean(b * b)),
            "pace": mean(p * m) / mean(p * p), "change": np.sqrt(mean(p * p)),
            "measured": np.sqrt(mean(m * m)), "error": np.sqrt(mean(d * d)),
            "explained": 1.0 - mean((m - p) ** 2) / mean(m * m)}  # fmt: skip


__all__ = [
    "CRYSTAL",
    "LEVELS",
    "PATHS",
    "RECORD",
    "SheetTextures",
    "compare",
    "deformation",
    "fetch",
    "material",
    "pole_figures",
    "read",
    "stretch",
]
