"""The stiffness of sintered polyamide 12 against that of its pores (AM Bench 2018).

Bars of polyamide 12 built in four orientations (AMB2018-04; Bain et al. 2019;
:data:`POLYAMIDE`) have 5.6 to 7.4 % of pores by tomography, flat and parallel to the layers.
:func:`flat_pore_moduli` takes them as aligned spheroids by the estimate of Mori and Tanaka, in
the polymer of a melt-pressed sheet without pores (:data:`PRESSED`): nothing is fitted (theory
notes §356).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from morphogen.homogenization.directional import directional_tensor
from morphogen.homogenization.materials import isotropic_matrix
from morphogen.homogenization.polycrystal import polarization_tensor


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
