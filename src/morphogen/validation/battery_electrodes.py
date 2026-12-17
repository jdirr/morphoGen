"""Fourteen electrodes of lithium-ion cells, imaged by X-ray tomography and completed with a
carbon-binder domain, and their tortuosity factors measured, fitted and computed by
Usseglio-Viretta et al. (2018).

The electrodes were made by the Cell Analysis, Modeling and Prototyping facility of Argonne
National Laboratory: seven positive electrodes of NMC532 (90 wt% NMC532, 5 wt% carbon black
C45, 5 wt% PVDF, on aluminium) and seven negative electrodes of graphite (91.8 wt% CGP-A12
graphite, 2 wt% C45, 6 wt% PVDF, 0.17 wt% oxalic acid, on copper), four loadings each,
calendered (``CAL``) or not (``UNCAL``): 1 to 4 the NMC, 5 to 8 the graphite (Table I of
the paper, :data:`ELECTRODES`). University College London imaged them, the NMC at 398 nm
(micro-CT), the graphite at 126 nm (nano-CT); the tomography resolves the active particles
but not the carbon and binder, which Purdue University generated in the pores numerically,
to the volume fraction of the recipe, by a model of its deposition as the slurry dries: its
morphology parameter ω from 0 (films on the particles) to 1 (fingers grown on the carbon
and binder already there), each volume at the two extremes ω = 0.01 and 0.99.

The battery microstructure library of the National Laboratory of the Rockies (NLR, formerly
the National Renewable Energy Laboratory, NREL) publishes the volumes (:data:`LIBRARY`):
for each electrode its grey levels (0.25 to 1 GB) and its segmentations, among them the 28
used here (:data:`FILES`, 3 to 6 MB each, 119 MB in all), the volumes with the carbon and
binder of the two ω: uint8 TIFF stacks, 0 the pores, 1 the active material, 2 the carbon
and binder (:data:`PHASES`), cubes of about 100 µm (NMC; 4-CAL, 34 µm thick: 188 x 188 x
28 µm) and 32 µm (graphite). Their active skeletons are those of the paper: the volume
fraction of their pores and carbon and binder together is the porosity that the paper
segmented (Table III, ``segmented``), to 0.1 %. They are never shipped with morphoGen:
:func:`fetch` downloads them into a folder of the user's (those already there with the
right sum are kept), each checked against the SHA-256 sum computed when the record was made
(2026-12-16), and :func:`read_volume` reads one into a voxel image, in µm, turned so that
its z axis is the through-plane direction (normal to the current collector).

The volumes are not all stored alike: the pages of a stack are through-plane for nine of
the fourteen skeletons, its columns for the five others (:data:`COLUMNS_THROUGH_PLANE`).
Along that axis, and only along it, the tortuosity factor of the pores and the carbon and
binder together, computed as TauFactor computes it
(:func:`~morphogen.homogenization.tortuosity.tortuosity_factor`), is the one that TauFactor
gave in Table III, within 0.01 for all fourteen; it is also the axis across the flakes of
the graphite, along which the factor is 1.7 to 2.5 times those along the others. The
library's table
of dimensions (in-plane 1 x in-plane 2 x through-plane) agrees wherever the edges of a
volume differ, and leaves the cubes open.

The values of the paper: :data:`ELECTRODES` holds, for each electrode, its thickness and
the volume fractions of its recipe (Table I), the porosity of its segmentation, the
through-plane tortuosity factors of its pores and carbon and binder together computed by
TauFactor and by finite elements (FEniCS) and their bounds, the corrective factor of the
carbon and binder ``k(ω)``, the tortuosity factor of the pores that follows (``micro``),
the one fitted by a pseudo-2D model to discharges (``macro``) and the one measured
(``measured``: by impedance spectroscopy on symmetric cells with a blocking electrolyte,
20 mM TBAPF6 in EC:DMC, fitted by a transmission line, its porosity measured; Table III),
the number of cells measured (p. A3405) and the footnotes of Table III. The tortuosity
factor is ``tau = eps D0 / D_eff``, ``eps`` the porosity (eq. 1,
:mod:`morphogen.homogenization.tortuosity`).

Usseglio-Viretta, F. L. E., Colclasure, A., Mistry, A. N., Claver, K. P. Y., Pouraghajan,
F., Finegan, D. P., Heenan, T. M. M., Abraham, D., Mukherjee, P. P., Wheeler, D.,
Shearing, P., Cooper, S. J., Smith, K. (2018). Resolving the discrepancy in tortuosity
factor estimation for Li-ion battery electrodes through micro-macro modeling and experiment.
Journal of The Electrochemical Society 165 (14), A3403–A3426, doi:10.1149/2.0731814jes
(CC BY-NC-ND 4.0).
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np

#: The page of the library
LIBRARY = "https://www.nlr.gov/transportation/battery-microstructure-library-data"
#: A file of the library is ``URL + file``
URL = "https://www.nlr.gov/media/docs/libraries/tsdc/caebat/"
#: The terms of use of the data, on NLR's disclaimer (https://www.nlr.gov/disclaimer, its
#: section "Data and Software", as read on 2026-12-16)
LICENCE = (
    'Access to or use of any data or software made available on this server ("Data") shall '
    "impose the following obligations on the user, and use of the Data constitutes user's "
    "agreement to these terms. The user is granted the right, without any fee or cost, to "
    "use or copy the Data, provided that this entire notice appears in all copies of the "
    "Data. Further, the user agrees to credit the U.S. Department of Energy (DOE)/NLR/"
    "ALLIANCE in any publication that results from the use of the Data. The names "
    "DOE/NLR/ALLIANCE, however, may not be used in any advertising or publicity to endorse "
    "or promote any products or commercial entities unless specific written permission is "
    "obtained from DOE/NLR/ ALLIANCE. The user also understands that DOE/NLR/ALLIANCE are "
    "not obligated to provide the user with any support, consulting, training or assistance "
    "of any kind with regard to the use of the Data or to provide the user with any "
    "updates, revisions or new versions thereof. DOE, NLR, and ALLIANCE do not guarantee "
    "or endorse any results generated by use of the Data, and user is entirely responsible "
    "for the results and any reliance on the results or the Data in general. USER AGREES TO "
    "INDEMNIFY DOE/NLR/ALLIANCE AND ITS SUBSIDIARIES, AFFILIATES, OFFICERS, AGENTS, AND "
    "EMPLOYEES AGAINST ANY CLAIM OR DEMAND, INCLUDING REASONABLE ATTORNEYS' FEES, RELATED TO "
    'USER’S USE OF THE DATA. THE DATA ARE PROVIDED BY DOE/NLR/ALLIANCE "AS IS," AND ANY '
    "EXPRESS OR IMPLIED WARRANTIES, INCLUDING BUT NOT LIMITED TO THE IMPLIED WARRANTIES OF "
    "MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL "
    "DOE/NLR/ALLIANCE BE LIABLE FOR ANY SPECIAL, INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY "
    "DAMAGES WHATSOEVER, INCLUDING BUT NOT LIMITED TO CLAIMS ASSOCIATED WITH THE LOSS OF "
    "DATA OR PROFITS, THAT MAY RESULT FROM AN ACTION IN CONTRACT, NEGLIGENCE OR OTHER "
    "TORTIOUS CLAIM THAT ARISES OUT OF OR IN CONNECTION WITH THE ACCESS, USE OR PERFORMANCE "
    "OF THE DATA."
)
#: The sources: the paper and the library, as they are to be credited
SOURCES = (
    "F. L. E. Usseglio-Viretta, A. Colclasure, A. N. Mistry, K. P. Y. Claver, F. "
    "Pouraghajan, D. P. Finegan, T. M. M. Heenan, D. Abraham, P. P. Mukherjee, D. Wheeler, "
    "P. Shearing, S. J. Cooper, K. Smith (2018), Resolving the discrepancy in tortuosity "
    "factor estimation for Li-ion battery electrodes through micro-macro modeling and "
    "experiment, Journal of The Electrochemical Society 165 (14), A3403-A3426, "
    "doi:10.1149/2.0731814jes, CC BY-NC-ND 4.0",
    "Battery Microstructure Li-Ion Cathode and Anode Data Samples, U.S. Department of "
    "Energy (DOE)/National Laboratory of the Rockies (NLR, formerly NREL)/Alliance for "
    "Energy Innovation; electrodes by Argonne National Laboratory's CAMP facility, "
    "tomography by University College London, carbon-binder domain by Purdue University "
    "(CAEBAT program), " + LIBRARY,
)
#: The labels of the volumes
PHASES = {"pore": 0, "active": 1, "cbd": 2}
#: The edge of the voxels (µm) of each material, as the library gives it (the paper: 398 nm
#: and 126.2 nm)
VOXEL = {"NMC": 0.398, "graphite": 0.126}
#: The morphology parameters of the carbon-binder domains of the library
OMEGAS = (0.01, 0.99)
#: The volumes with the carbon and binder: by electrode and ω, the file (with the query of
#: its version on the server), its size in bytes and its SHA-256 sum
FILES = {
    ("1-UNCAL", 0.01): (
        "nmc-1-uncal-withcbd-w001-binarized.tif?sfvrsn=1aed4310_1",
        3819484,
        "f0a0232ed8a380615911b7fe8eabc4c0fe6d75070b101153bf88beeb60900c03",
    ),
    ("1-UNCAL", 0.99): (
        "nmc-1-uncal-withcbd-w099-binarized.tif?sfvrsn=e7c3b3f0_1",
        4112398,
        "f935125370c1f943cee3e723cf7c95e07ca7be3aefb32fb198c3daa836e289cf",
    ),
    ("1-CAL", 0.01): (
        "nmc-1-cal-withcbd-w001-binarized.tif?sfvrsn=2779b020_1",
        4393902,
        "9014de2d868787c63d3e2fdc5a2ac00558311f9956325ba9ec63c60c0d02bc49",
    ),
    ("1-CAL", 0.99): (
        "nmc-1-cal-withcbd-w099-binarized.tif?sfvrsn=f1e196d9_1",
        4553482,
        "39ac6fdf95674613ac78f23a965dda84e515bf97eddc166154ae16d2b6736590",
    ),
    ("2-UNCAL", 0.01): (
        "nmc-2-uncal-withcbd-w001-binarized.tif?sfvrsn=f7188a84_1",
        3493810,
        "e4bba1bae6118c007a6273f6d08edb017a4ffeb141d5fb0845dcf30469d5211d",
    ),
    ("2-UNCAL", 0.99): (
        "nmc-2-uncal-withcbd-w099-binarized.tif?sfvrsn=52a3aef9_1",
        3839130,
        "7793fd09c5d93f1a2c4def163b192f3f5bedfbdba16a38ba5fc2be32515d74a9",
    ),
    ("2-CAL", 0.01): (
        "nmc-2-cal-withcbd-w001-binarized.tif?sfvrsn=bb0564d4_1",
        3815694,
        "6a21739b4a839160e6866888e2605ac1db22e79378eb593faaec0bdabae880c0",
    ),
    ("2-CAL", 0.99): (
        "nmc-2-cal-withcbd-w099-binarized.tif?sfvrsn=2fca8f75_1",
        4217392,
        "bb2dae4de09627f3b412b226d924fcbcdb970ade00ba9edad3ee35711e5597fd",
    ),
    ("3-UNCAL", 0.01): (
        "nmc-3-uncal-withcbd-w001-binarized.tif?sfvrsn=7758667d_1",
        3191798,
        "33066eee374975aeb8a1d1619003392998dc9bf37b74b75f82112dac2d278952",
    ),
    ("3-UNCAL", 0.99): (
        "nmc-3-uncal-withcbd-w099-binarized.tif?sfvrsn=13701e19_1",
        3703912,
        "92ce6ac3c1322db4d6ffc8a901356dc023ebd62fd31af133d68f7dce5dfab8e6",
    ),
    ("3-CAL", 0.01): (
        "nmc-3-cal-withcbd-w001-binarized.tif?sfvrsn=b33e2761_1",
        3882082,
        "5540b139be17047ffa80fc2d7ae35ec26528b59f91023066ada080793f387c19",
    ),
    ("3-CAL", 0.99): (
        "nmc-3-cal-withcbd-w099-binarized.tif?sfvrsn=2fa1aa8e_1",
        4236976,
        "886f2358d2389cc8b78ca79ed7f052fcf5a5d78a07f1fb0e46731a5f59eced77",
    ),
    ("4-CAL", 0.01): (
        "nmc-4-cal-withcbd-w001-binarized.tif?sfvrsn=56ae29b7_1",
        3766830,
        "4b1707482692b593c99aadc39789263a332404fa684e14391d9f4d09ca8fd06a",
    ),
    ("4-CAL", 0.99): (
        "nmc-4-cal-withcbd-w099-binarized.tif?sfvrsn=d60b1ec5_1",
        4191118,
        "b9762d0a3e998da7c8cc75c88f6c1214f0f06ff85be3a8e2c786a86f27cdfe00",
    ),
    ("5-UNCAL", 0.01): (
        "graphite-5-uncal-withcbd-w001-binarized.tif?sfvrsn=328c224b_1",
        5552300,
        "8b1b0f808690ff3e2e5c79f0208a5edc807ad6e578a2bde9f4563859f52e70b3",
    ),
    ("5-UNCAL", 0.99): (
        "graphite-5-uncal-withcbd-w099-binarized.tif?sfvrsn=4875ccbe_1",
        5547738,
        "0515bc0ab23460f6694b02a5da36d0d9c63842ba3c27514458c017e57b177cb7",
    ),
    ("5-CAL", 0.01): (
        "graphite-5-cal-withcbd-w001-binarized.tif?sfvrsn=9b48123a_1",
        4110238,
        "d6b1e6fb4a0a48b3ef97b84bce36ff6793f5b978b7f86f9c5f77ea89b58a8e88",
    ),
    ("5-CAL", 0.99): (
        "graphite-5-cal-withcbd-w099-binarized.tif?sfvrsn=cf37c168_1",
        3921066,
        "a1fa3cd0f82d5725a9c0ef6ea0f659a5301a5d69a92a4af7a35ab5af21913368",
    ),
    ("6-UNCAL", 0.01): (
        "graphite-6-uncal-withcbd-w001-binarized.tif?sfvrsn=e9c43905_1",
        4954546,
        "19f56a36429eb5b707ccc3942ee04cf073d333eb3b405adf41d1641c5cfbc6ef",
    ),
    ("6-UNCAL", 0.99): (
        "graphite-6-uncal-withcbd-w099-binarized.tif?sfvrsn=3bb0cf73_1",
        4932496,
        "8da514dd963a426e4e0efb28f71d58ac6f9b1ea0716b2647ea1b8f5885857743",
    ),
    ("6-CAL", 0.01): (
        "graphite-6-cal-withcbd-w001-binarized.tif?sfvrsn=993088b6_1",
        5529232,
        "e929d3944cafe9f736bb5f8fe253077483dfbfe6375e2e6dc8a30dd3ecb0399c",
    ),
    ("6-CAL", 0.99): (
        "graphite-6-cal-withcbd-w099-binarized.tif?sfvrsn=383bfd21_1",
        5226310,
        "8f97edd874d967ccea62b835be5501a9d0bfe7277be6b84d708a743d31156a62",
    ),
    ("7-UNCAL", 0.01): (
        "graphite-7-uncal-withcbd-w001-binarized.tif?sfvrsn=83f33524_1",
        3883354,
        "a80666dbfe183f6be70b2442a678959d7199b8c05be8cc52cb609a4025d2c27d",
    ),
    ("7-UNCAL", 0.99): (
        "graphite-7-uncal-withcbd-w099-binarized.tif?sfvrsn=7b0f250d_1",
        3883312,
        "7f4f53bff6e82652035a6b570833b2b090d5d8cf922a965c266b4ebada9072e5",
    ),
    ("7-CAL", 0.01): (
        "graphite-7-cal-withcbd-w001-binarized.tif?sfvrsn=623e16c8_1",
        4045332,
        "ebbdd60d957574d90a23e905523badd2f563aa289f191c68bc150420ea25720a",
    ),
    ("7-CAL", 0.99): (
        "graphite-7-cal-withcbd-w099-binarized.tif?sfvrsn=32ea9e42_1",
        3882386,
        "d10f01cf648e16d079fb741f6a0bdaaee28a948da841404c48e78b2ded7510a2",
    ),
    ("8-CAL", 0.01): (
        "graphite-8-cal-withcbd-w001-binarized.tif?sfvrsn=949f90f4_1",
        4062682,
        "0b8b99448b4c1a39b7c7420828889b92d260e911caba60eb26c637265befc9ef",
    ),
    ("8-CAL", 0.99): (
        "graphite-8-cal-withcbd-w099-binarized.tif?sfvrsn=469bb9a9_1",
        3867554,
        "302216a7138445db92507f096422a9706104f11f1bed7aaab29a60748a320280",
    ),
}
#: The skeletons whose TIFF columns, not their pages, are through-plane
COLUMNS_THROUGH_PLANE = ("1-UNCAL", "1-CAL", "5-UNCAL", "6-CAL", "6-UNCAL")


def _row(material, calendered, thickness, recipe, segmented, taufactor, fenics, bounds,
         micro, macro, measured, cells, notes=()) -> dict:  # fmt: skip
    pore, active, cbd = recipe
    return {
        "material": material,
        "calendered": calendered,
        "thickness": thickness,
        "porosity": pore,
        "active": active,
        "cbd": cbd,
        "segmented": segmented,
        "taufactor": taufactor,
        "fenics": fenics,
        "bounds": bounds,
        "corrective": (1.42, 1.81) if material == "NMC" else (1.35, 1.60),
        "micro": micro,
        "macro": macro,
        "measured": measured,
        "cells": cells,
        "notes": tuple(notes),
    }


#: The footnotes of Table III
FOOTNOTES = {
    "a": "Macromodel not sensitive enough to provide an error estimation.",
    "b": "Relatively poor electrochemical performance of this electrode likely induced an "
    "overfitting of the tortuosity factor.",
    "c": "Observation reveals the sample was cracked prior to the experimental measure, "
    "biasing the result.",
    "d": "Experimental measure appeared to be less reliable possibly due to sample-to-sample "
    "variation. Polarization interrupt method applied to two additional samples of this "
    "electrode provided higher value (4.7 and 5.3) more in agreement with τmicro.",
}

#: The electrodes of the paper: thickness (µm) and recipe (volume fractions of the pores,
#: the active material and the carbon and binder; Table I, p. A3406); the porosity of the
#: segmentation, pores and carbon and binder together (Table III, p. A3412); through-plane
#: tortuosity factors (Table III): of the pores and carbon and binder together by TauFactor
#: and by FEniCS, their bounds, the corrective factor k(ω) of the carbon and binder, the
#: factor of the pores (``micro``), the one fitted by the macro-homogeneous model
#: (``macro``, None: not available) and the one measured (``measured``, None: not tested);
#: the number of cells measured (p. A3405) and the footnotes of Table III (:data:`FOOTNOTES`)
ELECTRODES = {
    "1-UNCAL": _row("NMC", False, 160.0, (0.491, 0.397, 0.112), 0.587, 1.47, (1.45, 1.48),
                    (1.45, 1.48), (2.06, 2.68), (2.1, 2.1), (2.07, 2.27), 1, "a"),
    "1-CAL": _row("NMC", True, 129.0, (0.368, 0.493, 0.139), 0.499, 1.87, (1.81, 1.86),
                  (1.81, 1.87), (2.57, 3.38), (2.7, 3.7), (2.92, 3.06), 2),
    "2-UNCAL": _row("NMC", False, 140.0, (0.518, 0.376, 0.106), 0.617, 1.43, (1.42, 1.43),
                    (1.42, 1.43), (2.02, 2.59), (2.1, 2.1), None, 0, "a"),
    "2-CAL": _row("NMC", True, 108.0, (0.375, 0.488, 0.137), 0.506, 1.72, (1.71, 1.75),
                  (1.71, 1.75), (2.43, 3.17), (5.0, 6.0), None, 0, "b"),
    "3-UNCAL": _row("NMC", False, 106.0, (0.474, 0.410, 0.116), 0.587, 1.45, (1.45, 1.46),
                    (1.45, 1.46), (2.06, 2.64), (2.1, 2.1), (2.24, 2.38), 2, "a"),
    "3-CAL": _row("NMC", True, 88.0, (0.366, 0.495, 0.139), 0.506, 1.69, (1.63, 1.68),
                  (1.63, 1.69), (2.31, 3.06), (1.7, 4.5), (3.69, 3.83), 2),
    "4-CAL": _row("NMC", True, 34.0, (0.335, 0.519, 0.146), 0.467, 1.91, (1.82, 2.52),
                  (1.82, 2.52), (2.58, 4.56), None, (2.47, 2.61), 2, "a"),
    "5-UNCAL": _row("graphite", False, 205.0, (0.507, 0.446, 0.047), 0.540, 3.62, (3.73, 4.01),
                    (3.62, 4.01), (4.89, 6.42), (5.1, 5.8), (6.24, 6.38), 2),
    "5-CAL": _row("graphite", True, 165.0, (0.388, 0.554, 0.058), 0.462, 4.62, (4.44, 4.85),
                  (4.44, 4.85), (5.99, 7.76), (6.6, 8.0), (5.40, 5.54), 1, "c"),
    "6-UNCAL": _row("graphite", False, 173.0, (0.518, 0.436, 0.046), 0.567, 3.26, (3.21, 3.30),
                    (3.21, 3.30), (4.33, 5.28), (4.8, 5.5), (6.56, 6.70), 2),
    "6-CAL": _row("graphite", True, 131.0, (0.363, 0.577, 0.060), 0.415, 4.73, (4.49, 4.76),
                  (4.49, 4.76), (6.06, 7.62), (7.5, 9.3), (7.98, 8.12), 1),
    "7-UNCAL": _row("graphite", False, 140.0, (0.514, 0.440, 0.046), 0.544, 3.14, (3.00, 3.27),
                    (3.00, 3.27), (4.05, 5.23), (6.5, 7.5), (5.89, 6.03), 2),
    "7-CAL": _row("graphite", True, 110.0, (0.380, 0.561, 0.059), 0.435, 4.11, (4.01, 4.53),
                  (4.01, 4.53), (5.41, 7.25), (7.5, 9.0), (5.85, 5.99), 2),
    "8-CAL": _row("graphite", True, 44.0, (0.384, 0.558, 0.058), 0.440, 4.88, (4.60, 5.18),
                  (4.60, 5.18), (6.21, 8.29), None, (4.08, 4.22), 2, ("a", "d")),
}  # fmt: skip

#: Other values of the paper: the corrective factors k(ω) = τ_pore / τ_pore+CBD that it
#: found on these volumes for the calendered electrodes (from ω = 0.01 to 0.99, p. A3418,
#: Fig. 7b; Table III uses those of generated skeletons, 1.42-1.81 and 1.35-1.60); the
#: error of the tortuosity factor of a calendered electrode for an error of 0.01 on its
#: porosity (p. A3419-A3420, Fig. 11); the edge of the representative volume element of the
#: volume fractions and the tortuosity factor (µm, p. A3407); the tortuosity factors
#: measured by polarization interrupt on two more cells of 8-CAL (Table III, footnote d)
PAPER = {
    "corrective_volumes": {"NMC": (1.39, 1.83), "graphite": (1.21, 1.41)},
    "porosity_error": {"NMC": 0.1, "graphite": 0.35},
    "rve": {"NMC": 50.0, "graphite": 30.0},
    "polarization_interrupt": {"8-CAL": (4.7, 5.3)},
}


def material(electrode: str) -> str:
    """The material of an electrode: ``"NMC"`` or ``"graphite"``."""
    if electrode not in ELECTRODES:
        raise ValueError(
            f"{electrode!r}: not an electrode of the library ({', '.join(ELECTRODES)})"
        )
    return ELECTRODES[electrode]["material"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _keys(electrodes, omegas) -> list[tuple[str, float]]:
    names = [electrodes] if isinstance(electrodes, str) else list(electrodes)
    omegas = [omegas] if np.isscalar(omegas) else list(omegas)
    keys = []
    for name in names:
        material(name)
        for omega in omegas:
            if float(omega) not in OMEGAS:
                raise ValueError(f"omega: one of {OMEGAS}, got {omega!r}")
            keys.append((name, float(omega)))
    return keys


def _client() -> str:
    """The name that :func:`fetch` gives the server: NLR's refuses the default client of
    Python (``Python-urllib``, HTTP 403) and serves a named one."""
    from morphogen._version import __version__

    return f"morphoGen/{__version__}"


def fetch(electrodes, directory, *, omegas=OMEGAS, timeout: float = 120.0) -> dict:
    """Download the volumes of the ``electrodes`` (names of :data:`ELECTRODES`, or one name)
    with the carbon-binder domains of the ``omegas`` into ``directory``, each checked against
    its SHA-256 sum (those already there with the right sum are kept); their paths by
    ``(electrode, omega)``. The requests name their client ``morphoGen/<version>``: the
    server refuses Python's default one."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for key in _keys(electrodes, omegas):
        file, _, sha = FILES[key]
        path = folder / file.split("?")[0]
        if not (path.is_file() and _sha256(path) == sha):
            tmp = path.with_suffix(path.suffix + ".part")
            request = urllib.request.Request(URL + file, headers={"User-Agent": _client()})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                with open(tmp, "wb") as handle:
                    for block in iter(lambda: response.read(1 << 22), b""):
                        handle.write(block)
            tmp.replace(path)
            if _sha256(path) != sha:
                path.unlink()
                raise OSError(
                    f"{path.name}: its SHA-256 sum is not that of the record (a page of the "
                    "server in its place, or a new version of the file?)"
                )
        out[key] = path
    return out


def read_volume(path, electrode: str | None = None):
    """A volume of the library (a TIFF stack of :func:`fetch`) as a voxel image of its
    phases (:data:`PHASES`), in µm, its z axis through-plane: the pages, rows and columns of
    the stack are its z, y and x, or its x, y and z for the skeletons whose columns are
    through-plane (:data:`COLUMNS_THROUGH_PLANE`). ``electrode`` is read from the name of
    the file of the library when not given. Needs the optional ``tifffile``."""
    from morphogen.image import VoxelImage
    from morphogen.io.tiff import _tifffile

    path = Path(path)
    if electrode is None:
        for (name, _omega), (file, _, _) in FILES.items():
            if file.split("?")[0] == path.name:
                electrode = name
                break
        else:
            raise ValueError(f"{path.name}: not a file of the library; name its electrode")
    h = VOXEL[material(electrode)]
    stack = _tifffile().imread(path)
    if stack.ndim != 3:
        raise ValueError(f"{path.name}: a stack of pages, not {stack.shape}")
    data = stack if electrode in COLUMNS_THROUGH_PLANE else stack.transpose(2, 1, 0)
    return VoxelImage(
        np.ascontiguousarray(data),
        spacing=(h, h, h),
        name="phase",
        metadata={"electrode": electrode, "file": path.name, "unit": "µm"},
    )


__all__ = [
    "COLUMNS_THROUGH_PLANE",
    "ELECTRODES",
    "FILES",
    "FOOTNOTES",
    "LIBRARY",
    "LICENCE",
    "OMEGAS",
    "PAPER",
    "PHASES",
    "SOURCES",
    "URL",
    "VOXEL",
    "fetch",
    "material",
    "read_volume",
]
