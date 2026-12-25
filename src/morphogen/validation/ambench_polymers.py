"""The stiffness of two printed polymers against that of their pores (AM Bench 2018).

**Extruded polycarbonate** (AMB2018-03; Cole et al. 2020). Sheets of 15 layers of parallel
beads, pulled at 0, 45 and 90° from the beads (:data:`POLYCARBONATE`), have 6.9 % of pores by
tomography, channels that run along the beads, one between each two neighbours in each layer:
:func:`beads` draws their section as a rectangular array of triangles, :func:`bead_moduli` gives
Young's moduli in the plane of the sheet by FFT.

**Sintered polyamide 12** (AMB2018-04; Bain et al. 2019). Bars built in four orientations
(:data:`POLYAMIDE`) have 5.6 to 7.4 % of pores, flat and parallel to the layers:
:func:`flat_pore_moduli` takes them as aligned spheroids by the estimate of Mori and Tanaka.

Each is computed from the modulus of the same polymer moulded without pores: nothing is fitted
(theory notes §356).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from morphogen.homogenization.directional import directional_tensor
from morphogen.homogenization.materials import isotropic_matrix
from morphogen.homogenization.polycrystal import polarization_tensor

#: Young's modulus of the polycarbonate moulded by injection and of the sheets pulled at an
#: angle (degrees) from their beads, GPa: mean and standard deviation (Table 2 of Cole et al.)
POLYCARBONATE = {"moulded": (2.73, 0.13), 0: (2.04, 0.07), 45: (1.44, 0.21), 90: (1.51, 0.20)}
#: The porosity of the sheets, and the distance between beads and between layers (mm): 58
#: channels across the 13 mm of a specimen, 15 layers in 1.91 mm
BEADS = {"porosity": 0.069, "pitch": 0.22, "layer": 0.127}


@dataclass(frozen=True)
class Sintered:
    """Bars of polyamide 12: the angle (degrees) between their axis and the layers' normal, the
    volume fraction of their pores, the mean ratios of the length and of the width of the pores
    to their thickness (Table 4 of Bain et al.), and Young's modulus (GPa, mean and standard
    deviation, read on their figure 16 within 0.01)."""

    angle: float
    porosity: float
    length: float
    width: float
    modulus: tuple[float, float]

    @property
    def aspect(self) -> float:
        """The thickness of the pores over the geometric mean of their two other sides."""
        return 1.0 / math.sqrt(self.length * self.width)


#: The bars of polyamide 12, by the names of their orientations (their axis, then their width)
POLYAMIDE = {
    "Z-Y": Sintered(0.0, 0.074, 2.95, 1.91, (2.26, 0.04)),
    "45": Sintered(45.0, 0.068, 2.74, 1.76, (2.215, 0.025)),
    "Y-X": Sintered(90.0, 0.060, 2.56, 1.62, (2.315, 0.10)),
    "Y-Z": Sintered(90.0, 0.056, 2.63, 1.62, (2.29, 0.06)),
}
#: Young's modulus of the melt-pressed polyamide 12 (GPa, mean and standard deviation, read on
#: the same figure)
PRESSED = (2.375, 0.165)


def beads(shape: str = "triangle", *, porosity: float = BEADS["porosity"],
          points: int = 176) -> tuple[np.ndarray, float]:  # fmt: skip
    """The section of a bead and of its channel, across the beads and across the layers (1: the
    polymer, 0: the pore), and the side of its pixels (mm): an equilateral ``triangle`` that
    points down, as on the scans, or a ``circle`` of the same area."""
    side = BEADS["pitch"] / points
    layers = round(BEADS["layer"] / side)
    x = (np.arange(points) + 0.5) * side - BEADS["pitch"] / 2
    y = (np.arange(layers) + 0.5) * side - layers * side / 2
    x, y = np.meshgrid(x, y, indexing="ij")
    if shape == "circle":
        depth = np.hypot(x, y)
    elif shape == "triangle":  # the largest of the distances to the centre along the normals
        depth = np.max([y, -0.5 * y + 0.75**0.5 * x, -0.5 * y - 0.75**0.5 * x], axis=0)
    else:
        raise ValueError(f"beads: a triangle or a circle, got {shape!r}")
    # the pixels nearest to the centre, as many as the porosity asks
    pores = np.zeros(depth.size, dtype=bool)
    pores[np.argsort(depth, axis=None, kind="stable")[: round(porosity * depth.size)]] = True
    return np.where(pores.reshape(depth.shape), 0, 1).astype(np.uint8), side


def bead_moduli(angles=(0.0, 45.0, 90.0), *, modulus: float = POLYCARBONATE["moulded"][0],
                poisson: float = 0.4, **section) -> tuple[float, ...]:  # fmt: skip
    """Young's moduli of a sheet at ``angles`` (degrees) from its beads, in its plane, from the
    moduli of its polymer, by the FFT solver; ``section``: see :func:`beads`."""
    from morphogen.homogenization import FFTElasticProblem, Material
    from morphogen.homogenization.apparent import stiffness_tensor
    from morphogen.image import VoxelImage

    cells, side = beads(**section)
    image = VoxelImage(cells[:, :, None], spacing=(side,) * 3)
    polymer = Material(young=modulus, poisson=poisson)
    problem = FFTElasticProblem(image, {0: Material(void=True), 1: polymer}, tol=1e-6)
    sheet = directional_tensor(stiffness_tensor(problem)[0])
    turn = np.radians(np.asarray(angles, dtype=float))
    along = np.stack([np.sin(turn), np.zeros_like(turn), np.cos(turn)], axis=-1)  # z: the beads
    return tuple(np.atleast_1d(sheet.young(along)).tolist())


def flat_pore_moduli(
    porosity: float,
    aspect: float,
    angles=(0.0, 45.0, 90.0),
    *,
    modulus: float = PRESSED[0],
    poisson: float = 0.4,
) -> tuple[float, ...]:
    """Young's moduli at ``angles`` (degrees) from the normal of the layers of a polymer whose
    pores are spheroids, of thickness over diameter ``aspect``, flat in the layers: the estimate
    of Mori and Tanaka, ``C = (1 - f) C0 [(1 - f) I + f (I - P C0)^-1]^-1``."""
    shear = modulus / (2.0 * (1.0 + poisson))
    solid = isotropic_matrix(2.0 * shear * poisson / (1.0 - 2.0 * poisson), shear)
    pore = np.linalg.inv(np.eye(6) - polarization_tensor(solid, aspect) @ solid)
    mean = (1.0 - porosity) * np.eye(6) + porosity * pore
    stiffness = (1.0 - porosity) * solid @ np.linalg.inv(mean)
    part = directional_tensor(0.5 * (stiffness + stiffness.T))
    turn = np.radians(np.asarray(angles, dtype=float))
    along = np.stack([np.sin(turn), np.zeros_like(turn), np.cos(turn)], axis=-1)
    return tuple(np.atleast_1d(part.young(along)).tolist())
