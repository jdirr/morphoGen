"""Named measurements used by configuration files and the command line.

Each measure maps a phase image (and the label image of tessellations and grain
structures) to a flat dictionary of numbers, so that results can be written as table
columns.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping

import numpy as np

from morphogen._utils import as_phase
from morphogen.analysis.anisotropy import covariance_minima, fabric_tensor
from morphogen.analysis.basic import phase_fractions, volume_fraction
from morphogen.analysis.cells import cell_neighbors, cell_volumes
from morphogen.analysis.connectivity import connected_components, wrapping
from morphogen.analysis.fractal import box_dimension
from morphogen.analysis.morphology import (
    euler_characteristic,
    geometric_tortuosity,
    granulometry,
    mean_chord_length,
    minkowski,
)
from morphogen.analysis.particles import particle_sizes
from morphogen.analysis.percolation import _LATTICE_2D, directional_percolation
from morphogen.analysis.surface import DIRECTIONS_13, boundary_density, specific_surface
from morphogen.analysis.topology import betti_numbers
from morphogen.image import VoxelImage


def _volume_fraction(image: VoxelImage, labels=None) -> dict[str, float]:
    return {"volume_fraction": volume_fraction(image, 1)}


def _phase_fractions(image: VoxelImage, labels=None) -> dict[str, float]:
    """That of each phase of the image, and zero for a phase of its structure (the ``phases`` of its
    metadata) that it does not have: such a realization counts in the mean of a study."""
    names = image.metadata.get("phases") if isinstance(image, VoxelImage) else None
    known = [as_phase(k) for k in names] if isinstance(names, Mapping) else []
    absent = dict.fromkeys((k for k in known if k is not None), 0.0)
    fractions = absent | phase_fractions(image)
    return {f"fraction_{k}": fractions[k] for k in sorted(fractions)}


def _specific_surface(image: VoxelImage, labels=None) -> dict[str, float]:
    return {"specific_surface": specific_surface(image, 1)}


def _connectivity(image: VoxelImage, labels=None) -> dict[str, float]:
    comp = connected_components(image, 1)
    out = {"n_components": float(comp.n_components), "spanning_fraction": comp.spanning_fraction}
    axes = "xy" if image.shape[2] == 1 else "xyz"  # a planar image: not along z, trivially
    for axis in axes:
        out[f"percolates_{axis}"] = float(comp.percolating[axis])
    if isinstance(image, VoxelImage) and image.periodic:  # around the box, not face to face
        flags = wrapping(image, 1)
        for axis in axes:
            out[f"wraps_{axis}"] = float(flags[axis])
    return out


def _directional_percolation(image: VoxelImage, labels=None) -> dict[str, float]:
    """Along the axes and the diagonals of the grid, across the core of the image along each
    (4 directions in 2-D, 13 in 3-D, named by their indices: ``percolates_1-10``)."""
    planar = image.shape[2] == 1
    lattice = [d[:2] for d in _LATTICE_2D] if planar else DIRECTIONS_13
    result = directional_percolation(image, "lattice")
    out = {}
    for d, crossed, tortuosity in zip(lattice, result.percolates, result.tortuosity, strict=True):
        name = "".join(str(int(c)) for c in d)
        out[f"percolates_{name}"] = float(crossed)
        out[f"tortuosity_{name}"] = float(tortuosity)  # inf, then dropped: no crossing
    return out


def _fractal_dimension(image: VoxelImage, labels=None) -> dict[str, float]:
    return {"box_dimension": box_dimension(image, 1)}


def _numbered(labels: VoxelImage) -> VoxelImage:
    """The labels present renumbered from 0 (the negative ones, outside every cell, as they
    are) where they are keys, of up to 31 bits, rather than the numbers of the cells: those of
    the classes of superposed tessellations."""
    data = labels.data
    if int(data.max(initial=-1)) < data.size:
        return labels
    keys, numbers = np.unique(data, return_inverse=True)
    numbers = numbers.reshape(data.shape) - np.count_nonzero(keys < 0)
    return labels.with_data(np.maximum(numbers, -1))


def _cells(image: VoxelImage, labels=None) -> dict[str, float]:
    if labels is None:
        raise ValueError("the 'cells' measure needs cell labels (tessellations, grains)")
    labels = _numbered(labels)
    vol = cell_volumes(labels)
    present = vol[vol > 0]
    nb = cell_neighbors(labels)[vol > 0]
    return {
        "n_cells_present": float(len(present)),
        "mean_cell_volume": float(present.mean()),
        "cell_volume_cv2": float(present.var() / present.mean() ** 2),
        "mean_neighbors": float(nb.mean()),
        "boundary_density": boundary_density(labels),
    }


def _chords(image: VoxelImage, labels=None) -> dict[str, float]:
    return {f"mean_chord_{p}": mean_chord_length(image, p) for p in (0, 1)}


def _thickness(image: VoxelImage, labels=None) -> dict[str, float]:
    out = {}
    for p, name in ((1, "thickness"), (0, "pore_size")):
        g = granulometry(image, p)
        t = g.thickness[g.thickness > 0]
        out[f"mean_{name}"] = float(t.mean()) if t.size else float("nan")
        out[f"granulometry_radius_{p}"] = g.mean_radius
    return out


def _euler(image: VoxelImage, labels=None) -> dict[str, float]:
    volume = float(np.prod(np.asarray(image.shape) * np.asarray(image.spacing)))
    return {f"euler_density_{p}": euler_characteristic(image, p) / volume for p in (0, 1)}


def _minkowski(image: VoxelImage, labels=None) -> dict[str, float]:
    m = minkowski(image, 1)
    return {
        "V_V": m.volume_fraction,
        "S_V": m.specific_surface,
        "M_V": m.mean_curvature,
        "chi_V": m.euler_density,
    }


def _betti(image: VoxelImage, labels=None) -> dict[str, float]:
    b = betti_numbers(image, 1)
    volume = float(np.prod(np.asarray(image.shape) * np.asarray(image.spacing)))
    return {
        "betti_0": b.b0,
        "betti_1": b.b1,
        "betti_2": b.b2,
        "connectivity_density": b.b1 / volume,
    }


def _persistence(image: VoxelImage, labels=None) -> dict[str, float]:
    """The persistent homology of phase 1 filtered by its signed distance
    (:mod:`morphogen.analysis.persistence`): for its components, tunnels and, in a volume,
    cavities, the pairs that last longer than a voxel, their number per unit volume, their
    mean and longest lifetimes and their persistent entropy."""
    from morphogen.analysis.persistence import persistence

    try:
        return persistence(image, phase=1).summary()
    except ValueError:  # phase 1 absent, or filling the image: no distance
        return {}


def _of_one_phase(image: VoxelImage) -> bool:
    """Whether the phase 1 is absent from the image, or alone in it."""
    return np.count_nonzero(np.asarray(image.data) == 1) in (0, image.data.size)


def _anisotropy(image: VoxelImage, labels=None) -> dict[str, float]:
    if _of_one_phase(image):  # (no line leaves the phase: it has no mean intercept lengths)
        return {}
    f = fabric_tensor(image, 1)
    out = {f"mil_{k + 1}": float(v) for k, v in enumerate(f.principal)}
    out["degree_of_anisotropy"] = f.degree
    return out


def _scattering(image: VoxelImage, labels=None) -> dict[str, float]:
    """The small-angle scattering of phase 1: its invariant, Porod's specific surface and
    the T parameter (Fratzl 2003), from the curve and from the measures of the image."""
    from morphogen.analysis.scattering import scattering

    if _of_one_phase(image):  # (nothing scatters)
        return {"invariant": 0.0, "porod_surface": 0.0}
    s = scattering(image, 1)
    return {"invariant": s.invariant, "porod_surface": s.porod_surface, "T": s.T,
            "T_surface": s.T_surface}  # fmt: skip


def _fibre_orientation(image: VoxelImage, labels=None) -> dict[str, float]:
    """The fibre directions of phase 1 by the structure tensor of its indicator (a voxel
    for the noise, two for the window): the mean direction, the RMS, median and 95th
    percentile of the misalignment, the spreads of its two tilts, the eigenvalues of the
    orientation tensor ``a2``."""
    from morphogen.analysis.fibre_orientation import fibre_orientation

    data = np.asarray(image.data) == 1
    if not data.any():
        return {"orientation_voxels": 0.0}
    h = float(min(image.spacing))
    o = fibre_orientation(image.with_data(data.astype(np.float32)), mask=data,
                          noise_scale=h, integration_scale=2.0 * h)  # fmt: skip
    return o.summary()


def _covariance_minima(image: VoxelImage, labels=None) -> dict[str, float]:
    hole = covariance_minima(image, 1)
    return {f"covariance_minimum_{'xyz'[a]}": float(hole.lags[a]) for a in range(3)}


def _particles(image: VoxelImage, labels=None) -> dict[str, float]:
    """The particles of phase 1 in the volume (those that touch split by the watershed
    of their distance map): their number per unit volume and the mean and the coefficient
    of variation of their equivalent radii."""
    p = particle_sizes(image, 1)
    if not p.weights.sum() > 0:
        return {"particle_density": 0.0}
    return {
        "particle_density": p.density(),
        "particle_mean_radius": p.mean_radius(),
        "particle_radius_cv": p.radius_cv(),
    }


def _tortuosity(image: VoxelImage, labels=None) -> dict[str, float]:
    return {f"tortuosity_{'xyz'[a]}": geometric_tortuosity(image, 1, a) for a in range(3)}


MEASURES: dict[str, Callable[..., dict[str, float]]] = {
    "volume_fraction": _volume_fraction,
    "phase_fractions": _phase_fractions,
    "specific_surface": _specific_surface,
    "connectivity": _connectivity,
    "directional_percolation": _directional_percolation,
    "fractal_dimension": _fractal_dimension,
    "cells": _cells,
    "chords": _chords,
    "thickness": _thickness,
    "euler": _euler,
    "tortuosity": _tortuosity,
    "particles": _particles,
    "minkowski": _minkowski,
    "betti": _betti,
    "persistence": _persistence,
    "anisotropy": _anisotropy,
    "covariance_minima": _covariance_minima,
    "scattering": _scattering,
    "fibre_orientation": _fibre_orientation,
}


#: The columns of the measures that do not give one of their own name (patterns of whole names),
#: those of the implicit geometry included (:data:`morphogen.morphology.measures.EXACT_MEASURES`)
_COLUMNS: dict[str, str] = {
    "phase_fractions": r"fraction_\d+",
    "connectivity": r"n_components|spanning_fraction|(percolates|wraps)_[xyz]",
    "directional_percolation": r"(percolates|tortuosity)_[-01]+",
    "fractal_dimension": r"box_dimension",
    "cells": r"n_cells_present|(mean_)?cell_volume(_cv2)?|mean_neighbors|boundary_density",
    "chords": r"mean_chord_\d",
    "thickness": r"mean_(thickness|pore_size)|granulometry_radius_\d",
    "euler": r"euler_density_\d",
    "tortuosity": r"tortuosity_[xyz]",
    "particles": r"particle_(density|mean_radius|radius_cv)",
    "minkowski": r"(V|S|M|chi)_V",
    "betti": r"betti_\d|connectivity_density",
    "persistence": r"persistence_(density|mean|max|entropy)_\d",
    "anisotropy": r"mil_\d|degree_of_anisotropy",
    "covariance_minima": r"covariance_minimum_[xyz]",
    "scattering": r"invariant|porod_surface|T|T_surface",
    "fibre_orientation": r"a2_\d|mean_direction_[xyz]|misalignment_(rms|median|p95)|tilt_sd_\d"
                         r"|orientation_voxels",
    "exact_surface": r"exact_specific_surface",
    "exact_chords": r"exact_mean_chord_\d",
    "exact_minkowski": r"exact_(V|S|M|chi)_V",
    "exact_grains": r"grains|grain_(diameter_(mean|cv)|(aspect_ratio|flatness)_median|fraction_\d+)"
                    r"|seed_(axis_angle|(diameter|aspect_ratio|flatness)_(error|ks))",
}  # fmt: skip


def columns_of(name: str, columns: Iterable[str]) -> list[str]:
    """The columns, among those of a table, that hold the measure ``name``: the one of its name, or
    all that it gives (``mean_neighbors``, ``mean_cell_volume``... for ``cells``)."""
    return [c for c in columns if c == name or re.fullmatch(_COLUMNS.get(name, "(?!)"), c)]


def measure(image: VoxelImage, names, labels: VoxelImage | None = None) -> dict[str, float]:
    """Evaluate the named measures and merge their results."""
    out: dict[str, float] = {}
    for name in names:
        if name not in MEASURES:
            raise ValueError(f"unknown measure {name!r}; available: {', '.join(MEASURES)}")
        out.update(MEASURES[name](image, labels))
    return {k: float(v) for k, v in out.items() if np.isfinite(v)}
