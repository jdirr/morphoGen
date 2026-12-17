"""A closed-cell AlSi10Mg foam: its tomography, the nanoindentation of its walls, its
compression tests and its authors' homogenization (Schlüter et al. 2026), fetched at run
time from Zenodo, a few megabytes read out of archives of gigabytes, and the values of the
paper (:data:`PAPER`).

**The record.** Zenodo record 16980358 (doi:10.5281/zenodo.16980358, CC BY 4.0) holds the
data of the paper of Schlüter et al. (2026): three specimens, A, B and C (the authors'
``JM-25-19``, ``JM-25-24`` and ``JM-25-33``), of an AlSi10Mg foam made by powder metallurgy
with TiH2 as the foaming agent. morphoGen reads four of its files (:data:`ARCHIVES`; the
27 archives of the scans, 20 GB of DICOM slices of 15.1 µm, are not read):

* ``compression_experiment.zip`` (1.9 GB): for each specimen, its segmented volume
  (``segmented_3D_volume.npy``: 0 the solid, 1 the pores and the air around it, the same
  file in the folders of both directions) and the force of the authors' linear elastic
  simulation of its compression along x and along y
  (``linearelastic_pressure_test_graphs.txt``: the applied displacement, a column that the
  record does not describe, and the reactions along x and y, N); the meshes and fields of
  those simulations (0.8 to 1.2 GB each) are not read;
* ``numerical_homogenization.zip`` (197 MB): the authors' homogenization of each specimen,
  whole (``1-part``) and in quarters (``4-part``): its stiffness (``Chom.json``, MPa), its
  Young's moduli along the axes and their extremes (``E_moduli.json``) and its shear moduli
  (``G_moduli.json``); the meshes are not read. This run is not the paper's: its moduli
  are 11 to 25 % above those of the paper's Table 5, and its simulated compressions are
  stiffer than those of its Table 8 (:func:`homogenization`,
  :func:`simulated_compression`); the later record of the paper's numerical results,
  doi:10.5281/zenodo.17661589, holds Table 5 to the digit;
* ``Microstructural_characterization.zip`` (22 MB): the nanoindentation of the walls, two
  patterns of 153 indents at 30 and 50 mN, drift corrected (``Circle3_153_corr.xlsx``,
  ``Circle4_153_corr.xlsx``: the position, the force, the depth, the hardness and the
  indentation modulus of each indent, the latter with a Poisson's ratio of 0.33), and its
  ``readme.txt``;
* ``Data_compression_tests.xlsx`` (4 MB): the quasistatic compression tests along x and y,
  loading ramps to 80 N and to 350 N (B along y: to 80 N only) at 0.001 mm/s, the strains of
  six line extensometers of 3-D digital image correlation (mstrain) and the nominal stress,
  the force over a section of 110 mm² given at the head of each sheet; and the force and
  the displacement of the machine.

:func:`fetch` reads the central directory of each archive by HTTP range requests
(:class:`RemoteFile`) and extracts only the members that morphoGen reads (:data:`FILES`),
each checked against the SHA-256 sum that morphoGen computed when it was written: when this
module was written, some sixty requests and 5.5 MB out of the 2.2 GB of the three archives,
and the workbook of the tests (4 MB) whole. Where the server ignores ranges it downloads
the whole archive (up to ``largest`` bytes), checks it against the MD5 sum that Zenodo
publishes and extracts the same members. Zenodo refuses some clients by their User-Agent
(curl's default answered 403 in December 2026): the requests carry a descriptive one,
:data:`USER_AGENT`.

**The volumes.** The voxels of the segmented volumes are four times those of the scans:
the authors' meshes of them (read once to write this module, not by it) span 60.56 µm per
voxel along the three axes (:data:`VOXEL`; A, whole: 22.224 x 25.433 x 3.028 mm for its
box of 367 x 420 x 50 voxels, as the paper's Table 4 gives them; its text gives four times
15.1 µm, 60.4 µm). The axes of the arrays are the x, y and z of the meshes, of the
tests and of the authors' tensors (the ``subvolume_x81_y90`` of A starts at the voxel
81 along the first axis and 90 along the second), z the thickness of the specimens.
:data:`BOXES` holds the box of each specimen, :data:`AUTHORS_BOXES` the authors' (their
``1-part``, the box of all the solid of the volume, which for A takes in specks 3.1 mm
beyond it); their ``4-part`` cut it in two along x and y (:func:`quarters`). Their meshes
are not voxels: that of A holds 440.1 mm³ of solid where its voxels hold 383.6 mm³
(:data:`AUTHORS_MESH`). The volumes are cores of the specimens: the paper cut them
22 x 22 x 5 mm, and the raw scans show plates 4.7 to 5.1 mm thick lying tilted by a few
degrees in the stack (:data:`SCANS`, :func:`scan_thickness`), of which the segmented
volumes keep the slab, 3.03 to 3.63 mm thick, in which every slice holds their whole
section (the paper's "slightly smaller subdomain", cropped "to form a perfect cuboid").

**The tests.** :func:`compression_tests` reads the workbook without a spreadsheet library
(:func:`read_xlsx`); :meth:`CompressionTest.modulus` fits the slope of the nominal stress
(the force over the cut section, 22 x 5 mm) against the mean strain of the extensometers on
the loading ramp between the nominal stresses of the paper (0.2 to 0.6 MPa to 80 N, 0.2 to
3.2 MPa to 350 N), :meth:`CompressionTest.moduli` that of each extensometer.

Schlüter, A., Harbusch, S., Mevert, J., Triebe, A., Kerscher, E., Schäfke, F. P.,
Klose, C., Maier, H. J., Blinn, B., Beck, T., Müller, R. (2026). Experimental and
simulation-based characterization of the elastic material behavior of powder
metallurgically produced AlSi10Mg foams. Production Engineering 20, 24 (published online
19 December 2025), doi:10.1007/s11740-025-01403-5 (CC BY).
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from morphogen._version import __version__

#: The Zenodo record, its DOI and its licence
RECORD = 16980358
DOI = "10.5281/zenodo.16980358"
LICENCE = "CC BY 4.0"
#: A file of the record is ``URL.format(name)``
URL = "https://zenodo.org/api/records/16980358/files/{}/content"
#: The User-Agent of the requests, which tells Zenodo what asks
USER_AGENT = f"morphoGen/{__version__} (scientific data)"
#: The paper and the dataset
SOURCES = (
    "A. Schlüter, S. Harbusch, J. Mevert, A. Triebe, E. Kerscher, F. P. Schäfke, C. Klose, "
    "H. J. Maier, B. Blinn, T. Beck, R. Müller (2026), Experimental and simulation-based "
    "characterization of the elastic material behavior of powder metallurgically produced "
    "AlSi10Mg foams, Production Engineering 20, 24 (published online 19 December 2025), "
    "doi:10.1007/s11740-025-01403-5, CC BY 4.0",
    "A. Schlüter, J. Mevert, S. Harbusch, A. Triebe (2025), Numerical homogenization and "
    "directional stiffness of powder metallurgically produced AlSi10Mg foams, Zenodo, "
    "doi:10.5281/zenodo.16980358, CC BY 4.0",
    "Directional elastic properties and numerical homogenization of metal foams manufactured "
    "from AlSi10Mg, Zenodo (2025), doi:10.5281/zenodo.17661589, CC BY 4.0 (the numerical "
    "results of the paper, not read by morphoGen)",
)

#: The files of the record that morphoGen reads: their size in bytes and the MD5 sum that
#: Zenodo publishes
ARCHIVES = {
    "compression_experiment.zip": (1941310845, "210619bf8feac4b5dbf6cb418200cb62"),
    "numerical_homogenization.zip": (196991934, "8444bf306e9842bfdbc38cbe7c9fa235"),
    "Microstructural_characterization.zip": (22434052, "0ec6239215516fc404d8c17e2173c0a7"),
    "Data_compression_tests.xlsx": (3971586, "e32a39eff0fbf29e002d4c3f4a7459e6"),
}

#: The specimens: the authors' name of each, and the corner (voxels along x and y) of its
#: box in its volume, which names the authors' ``1-part`` sub-volume
SPECIMENS = {
    "A": ("JM-25-19", (81, 90)),
    "B": ("JM-25-24", (93, 70)),
    "C": ("JM-25-33", (81, 79)),
}
#: The box of each specimen in its volume, that of the largest 26-connected part of its
#: solid (its other parts, 126 to 241 voxels of specks, left out): (start, stop) of the
#: voxels along x, y and z
BOXES = {
    "A": ((81, 448), (90, 455), (10, 60)),
    "B": ((93, 461), (70, 439), (15, 65)),
    "C": ((81, 451), (79, 450), (10, 70)),
}
#: The authors' boxes (their ``1-part``): that of all the solid of the volume, which for A
#: reaches four voxels of specks 3.1 mm beyond the specimen along y (the extent of their
#: mesh of A, 25.433 mm, is that of 420 voxels)
AUTHORS_BOXES = {
    "A": ((81, 448), (90, 510), (10, 60)),
    "B": ((93, 461), (70, 439), (15, 65)),
    "C": ((81, 451), (79, 450), (10, 70)),
}
#: The size of a voxel of the volumes (mm): that of the authors' meshes of them, four voxels
#: of the scans (15.1 µm)
VOXEL = 0.060555
#: The section (mm²) that divides the force into the nominal stress in the workbook of the
#: tests, the same for every specimen and both directions: 22 x 5 mm, the section of the
#: specimens as the paper cut them (its section 2.1)
SECTION = 110.0

#: The values of the paper (Schlüter et al. 2026), each with its table or section: the
#: specimens as cut (mm, section 2.1); the voxel of its meshes as its text gives it (mm,
#: four of 15.1 µm, section 2.3.1; the extents of its Table 4 give 0.060555); the modulus
#: of the walls that its computations took (MPa, the mean of the two patterns of Table 2 after
#: it removed the outlying indents) and their Poisson's ratio (section 3.2); the means and
#: standard deviations of the indents of each pattern (GPa, Table 2); the relative density
#: of each specimen (Table 3); the boxes of its meshes (mm, Tables 4 and 7) and their sections
#: normal to x and y (mm², Table 7); its homogenization, under linear displacements on the
#: boundary of the box and averages over the box (section 2.3.2): E_x, E_y, E_z of the whole
#: specimen and of its quarters (GPa, Table 5); its simulated tests, solid cuboids attached
#: to the loaded faces, one fixed and the other moved by 0.02 mm along the axis
#: (section 2.3.3): the reaction (N) and the modulus ``R l / (A u)`` (GPa) along x and y
#: (Table 8); the moduli measured by the tests (GPa, Table 9, by the peak load of the ramp, N;
#: B along y to 350 N not analysed), with the windows of nominal stress over which they are
#: the slopes (MPa, section 2.4), and their means over the two ramps (Table 10)
PAPER = {
    "cut": (22.0, 22.0, 5.0),
    "voxel": 0.0604,
    "wall_modulus": 64.74e3,
    "wall_poisson": 0.35,
    "indents": {"I": (65.99, 5.76), "II": (63.49, 5.70)},
    "density": {"A": 0.22, "B": 0.28, "C": 0.28},
    "boxes": {"A": (22.22, 25.43, 3.03), "B": (22.29, 22.35, 3.03), "C": (22.41, 22.47, 3.63)},
    "sections": {"A": (77.55, 67.33), "B": (67.72, 67.54), "C": (81.57, 81.35)},
    "homogenized": {
        "A": (5.34, 6.32, 5.31), "B": (6.01, 6.30, 6.57), "C": (6.62, 6.70, 6.35),
        "A(x-y-)": (6.21, 5.91, 6.37), "A(x-y+)": (5.20, 7.42, 5.00),
        "A(x+y-)": (6.13, 6.17, 5.40), "A(x+y+)": (4.76, 6.84, 4.55),
        "B(x-y-)": (7.42, 7.21, 8.02), "B(x-y+)": (5.90, 6.15, 5.70),
        "B(x+y-)": (6.97, 7.53, 7.51), "B(x+y+)": (5.00, 5.23, 5.95),
        "C(x-y-)": (7.59, 7.92, 5.82), "C(x-y+)": (8.74, 8.74, 8.45),
        "C(x+y-)": (4.76, 4.88, 4.73), "C(x+y+)": (7.44, 7.43, 7.05),
    },
    "simulated": {
        "A": {"x": (-280.04, 4.01), "y": (-247.07, 4.67)},
        "B": {"x": (-282.82, 4.65), "y": (-286.90, 4.75)},
        "C": {"x": (-307.16, 4.22), "y": (-302.03, 4.17)},
    },
    "measured": {
        ("A", "x", 80): 7.06, ("A", "x", 350): 6.20, ("A", "y", 80): 4.28, ("A", "y", 350): 5.09,
        ("B", "x", 80): 9.08, ("B", "x", 350): 6.30, ("B", "y", 80): 9.51,
        ("C", "x", 80): 6.38, ("C", "x", 350): 6.54, ("C", "y", 80): 4.78, ("C", "y", 350): 5.06,
    },
    "windows": {80.0: (0.2, 0.6), 350.0: (0.2, 3.2)},
    "means": {"A": (6.63, 4.69), "B": (7.69, 9.51), "C": (6.46, 4.92)},
}  # fmt: skip

#: The scans, read through: for each specimen the grey level above which a voxel of its raw
#: scan is metal (Otsu's threshold of a slice in its middle) and, slice by slice of the stack
#: (15.1 µm each, the stack along z), the share of metal and the least of the two extents of
#: the metal (mm, between the 2nd and 98th percentiles of its positions). Measured on
#: 2026-12-17 with :func:`scan_slice`, every 20 to 100 slices, the slices thinned by four in
#: their plane. The plates lie tilted by a few degrees in the stack: their metal spans 5.3 to
#: 6.8 mm of it, their whole section a part of that. The integral of the share over the stack,
#: divided by the share of a whole section, is the thickness of a plate, 4.7 to 5.1 mm
#: (:func:`scan_thickness`): the segmented volumes, 3.03 to 3.63 mm thick, are cores of
#: the plates, the slab in which every slice holds their whole section
SCANS = {
    "A": {"threshold": 15075, "profile": (
        (100, 0.01, 0.0), (200, 0.01, 0.0), (220, 0.01, 0.0), (240, 0.0, 0.0),
        (260, 0.58, 7.5), (280, 2.64, 12.4), (300, 4.97, 17.2), (400, 9.31, 22.3),
        (500, 11.53, 22.7), (600, 10.65, 16.7), (620, 6.98, 11.5), (640, 1.57, 6.8),
        (660, 0.02, 20.6), (680, 0.0, 0.0), (700, 0.02, 0.0))},
    "B": {"threshold": 13534, "profile": (
        (50, 0.01, 0.0), (100, 0.03, 16.2), (150, 0.01, 0.0), (200, 0.02, 21.0),
        (250, 0.02, 0.0), (300, 0.15, 6.0), (350, 3.18, 16.0), (400, 8.79, 21.3),
        (450, 11.11, 22.4), (500, 11.29, 22.2), (550, 12.56, 22.5), (600, 13.83, 22.9),
        (650, 13.89, 20.5), (700, 5.63, 15.0), (750, 0.07, 16.5), (800, 0.05, 20.6),
        (850, 0.05, 24.8), (900, 0.02, 16.2), (950, 0.04, 20.7))},
    "C": {"threshold": 10606, "profile": (
        (50, 0.04, 25.0), (100, 0.04, 15.7), (150, 0.22, 21.1), (200, 2.5, 10.7),
        (250, 7.31, 19.4), (300, 9.65, 20.7), (350, 11.48, 21.6), (400, 12.91, 21.1),
        (450, 14.37, 21.2), (500, 13.86, 20.5), (550, 8.52, 17.5), (600, 1.71, 8.6),
        (650, 0.0, 0.0), (700, 0.0, 0.0), (750, 0.0, 0.0))},
}  # fmt: skip
#: The size of a voxel of the raw scans (mm)
SCAN_VOXEL = 0.0151
#: The authors' mesh of A, whole (``write_e33_to_mesh.h5`` of its ``1-part``, 203491520
#: bytes, SHA-256 below), read once to write this module: the extent of its nodes (mm), the
#: volume of its tetrahedra (mm³) and the number of its nodes and tetrahedra
AUTHORS_MESH = {
    "A": {
        "extent": (22.2238, 25.4333, 3.0278),
        "solid": 440.148,
        "nodes": 659435,
        "tetrahedra": 2236564,
        "sha256": "d5cd98e038e02ec738decee2c6df8b4461dff159fa927b99b84f1b2105a04200",
    },
}

#: The members that morphoGen reads, by their path in the folder of :func:`fetch`: their
#: size in bytes and SHA-256 sum (computed when this module was written). ``<specimen>/``:
#: its volume, the authors' simulated compressions along x and y, and their homogenization
#: of the specimen (``whole/``) and of its quarters (``x<i>_y<j>/``, the corner of each);
#: ``nanoindentation/``; the workbook of the tests is a file of the record itself
FILES = {
    "A/segmented_3D_volume.npy": (
        21439168,
        "679a81785cb87cedcff6ec5b2e929565090ef751dab147aebcd41e3e02d3aa7c",
    ),
    "A/compression_x.txt": (
        211,
        "1b563e0361961b6e8524ab4d60729b1ec8914b723f9220d86fb46e726a44af38",
    ),
    "A/compression_y.txt": (
        211,
        "122a5c1df13dc5612670a0fdf8192559167f7d964b9a1e6310143755ba524858",
    ),
    "A/whole/Chom.json": (1075, "7c02a91db72bc48a06384634d095dfc71048cd0ea598c00fa519277248a06640"),
    "A/whole/E_moduli.json": (
        471,
        "4b939116361e5e8ba934706be8574c36fbfd24ce2b20cc948b91bdf5450ede6b",
    ),
    "A/whole/G_moduli.json": (
        471,
        "f66800c873c1e34d9f84327513464d8891c328c882ad689248f221dd6cac6bd7",
    ),
    "A/x81_y90/Chom.json": (
        1060,
        "24998e1317b9994f2891e4acf1cf26ac8f71a170b215eba23624f4f6c9f542e4",
    ),
    "A/x81_y90/E_moduli.json": (
        464,
        "101675402b0c196d277420767efadedcfc00b4b46a54a44d905012e22d63127c",
    ),
    "A/x81_y90/G_moduli.json": (
        464,
        "1807bd98bda0b91d18fff612f9a11a41cf416fc27eb577cb5b7de3abde08026f",
    ),
    "A/x264_y90/Chom.json": (
        1078,
        "d8b5bcc4ef175ee948dc15a1c5548dc833958977244a5424aef515a332117e2f",
    ),
    "A/x264_y90/E_moduli.json": (
        469,
        "ba07c9933c2a58c81bd339e8b3952e466355b67c6658d03136743bafd2711296",
    ),
    "A/x264_y90/G_moduli.json": (
        474,
        "dfa66875cc524cb8267998596672f8dbe80d2cbaf9f95c20c14caa6b5c60e5df",
    ),
    "A/x81_y300/Chom.json": (
        1077,
        "7046b65074b0759cbeedcde6feda587e2b09377eddfa2c134689d8fdc9a2b910",
    ),
    "A/x81_y300/E_moduli.json": (
        470,
        "9e51838835ad9f7da4f6152fadd694f8db1b17fd0ba8f4216697ea7963cf9464",
    ),
    "A/x81_y300/G_moduli.json": (
        470,
        "80fcc8713d7249f6912dbc6eac69cc91adc9926ee19020fe91b5346bce8a4d1b",
    ),
    "A/x264_y300/Chom.json": (
        1071,
        "ccf085adf2c6cf091f38d3e1b07eabe5b2352d81f3eea1f9a1949ac3725fe7cb",
    ),
    "A/x264_y300/E_moduli.json": (
        465,
        "9cfd327579583016b8f1d0acfb2bfdfb522209cf98ef958a1d535e90179ae157",
    ),
    "A/x264_y300/G_moduli.json": (
        469,
        "2a138587cd55663f8d3adcbae27a888de46522a524c56be62ecc365c64cadb34",
    ),
    "B/segmented_3D_volume.npy": (
        24110928,
        "33c09bc7e3edf628c7170491716be862583a0bec5579b568a0bc9423ee1a12a2",
    ),
    "B/compression_x.txt": (
        211,
        "77b9c4ac88eaee58fb9b5f442b9777fce609a1dd658432d376c64747e00042b1",
    ),
    "B/compression_y.txt": (
        211,
        "50d0192cf2574fea48e28b8ed33e821bf809a5c98b444c475bcc06c3e6d958d0",
    ),
    "B/whole/Chom.json": (1077, "6340e72967d9ac34533318fcfd1941ef96dda35cba53b824d5f117c11bcaa6a1"),
    "B/whole/E_moduli.json": (
        467,
        "e788b2f81ba6fddbe15f4f81c04405ef8f0e7c3e7d2142fef5cf6e93e09fe735",
    ),
    "B/whole/G_moduli.json": (
        467,
        "3f87692d7384249a89d3b1d5c8f276e38a6d9b6b8336c78ebf676fd74f4c911b",
    ),
    "B/x93_y70/Chom.json": (
        1078,
        "dd699e29fcbfb59a178f6e920db1bff849854a49ea16ff1b4476067b0463e449",
    ),
    "B/x93_y70/E_moduli.json": (
        468,
        "1abca48abc543b3fbd4a18d486da5b1c6527c6c51fbf5a40c96d9dac87229614",
    ),
    "B/x93_y70/G_moduli.json": (
        473,
        "08d70ddc78053f391aea29f8cc6a758d5030c46f4d3ca81164c59643dee821e3",
    ),
    "B/x277_y70/Chom.json": (
        1081,
        "da221ffd2ba8a5f9d70e0d273f33584dd82d8d390534b9a36bbeec47f2944836",
    ),
    "B/x277_y70/E_moduli.json": (
        460,
        "75bd267bf3acb3efe5a6d8a19edde14f9319af2b6b87c97b007da8c68cab1b74",
    ),
    "B/x277_y70/G_moduli.json": (
        469,
        "fdecb85a6b9590b19cc69928f11e52f967937651b43e90fdf3dc50eef31ae9b8",
    ),
    "B/x93_y254/Chom.json": (
        1072,
        "9b90374b75f3bdd8571b81adcbee4db015087a06897cfaad528f79b48d1a423f",
    ),
    "B/x93_y254/E_moduli.json": (
        467,
        "960de41206f0d12db26da30ecb386b76a5809e976fb2079b63f6959756e96524",
    ),
    "B/x93_y254/G_moduli.json": (
        467,
        "c7144bdc91dcb319b3ceef728b9b8190e78bad033790527eb65261892c0f7160",
    ),
    "B/x277_y254/Chom.json": (
        1070,
        "95ac0cff253b274970de18f8466a997df275e79b5ac0cf772b04fae32a7c6ef8",
    ),
    "B/x277_y254/E_moduli.json": (
        468,
        "8d2a67f8f14d36ac8b2dcd13eacf894a6df88063b53695236d8a34405ae5f894",
    ),
    "B/x277_y254/G_moduli.json": (
        467,
        "8d5c55fb15aeff404bb996c4d0e2c75a356e960ee9b15e6301f8b5b2ac5664b2",
    ),
    "C/segmented_3D_volume.npy": (
        23543648,
        "e23e15c5175b138cac316901192fd87341bd1c10eab341d9cfc8c8573b3b5c94",
    ),
    "C/compression_x.txt": (
        211,
        "1c7412460b63599a8a4d1e8a320dc200028ef734fdbc87213fdd84e4aa0ae488",
    ),
    "C/compression_y.txt": (
        211,
        "0e58ce86ade418f3eeb0c73bf0e3610cdaf4edddc79dc2da44a1e7820d04a41e",
    ),
    "C/whole/Chom.json": (1062, "bed12982302cf9a49d3e4548b2d2a08e7ab6f2a0053259b9db036af46ad093c6"),
    "C/whole/E_moduli.json": (
        470,
        "f171fdd23854e198b3e7dc14e337c83368ccbe82210b23efd262e6c4d42db34a",
    ),
    "C/whole/G_moduli.json": (
        473,
        "c76dbacecb34f2349e08f6de7ba7c478b3f57e8164aaa8c5e7aa34655dde54df",
    ),
    "C/x81_y79/Chom.json": (
        1062,
        "f6fe6c0823be5bbf59e31bb0a8b46a39c535d28993a57960955f37d9a3c207b7",
    ),
    "C/x81_y79/E_moduli.json": (
        465,
        "5ad45f618ec14568292647e9b02a93ab05ce9d4ae85de9fb0ca000245c0fec82",
    ),
    "C/x81_y79/G_moduli.json": (
        465,
        "cb7399a42c7b118d935bf78fb47765a7668a5e6c2a6a3a5a354295f054a1bb4d",
    ),
    "C/x266_y79/Chom.json": (
        1073,
        "ef9c6fa982d5801171d9d3ae5b6c6bfed014e7b9dd717817a0d6a064e61b2c1d",
    ),
    "C/x266_y79/E_moduli.json": (
        467,
        "3038d6cb56b8b09d199367058b3acde1745a359138854107f9169909f9dc19c3",
    ),
    "C/x266_y79/G_moduli.json": (
        472,
        "2ff235bf776ca9ee61e25e4c56bef85e52c689a242244e26a493ef838243eea9",
    ),
    "C/x81_y264/Chom.json": (
        1070,
        "d73838d7b6f9f04e96e57ea0442883e36f155b9d33b5e4844836665f76d306f7",
    ),
    "C/x81_y264/E_moduli.json": (
        466,
        "99b682ec76227809de617555729cbd51ea510b07215e3c32df02b90e22c3ac4b",
    ),
    "C/x81_y264/G_moduli.json": (
        471,
        "d351110a85bda171d51f3bae568237fd418a1c017948ed8ee69f3fbcfa3e3970",
    ),
    "C/x266_y264/Chom.json": (
        1078,
        "8c9170f6cc80332452945b1b006b6419db94bde7f150c3254f18c97d28c4d85a",
    ),
    "C/x266_y264/E_moduli.json": (
        463,
        "585affe78af4cbecb92743f1b84dd27f17848fc1d6ff714e72ed583b76c4bfc3",
    ),
    "C/x266_y264/G_moduli.json": (
        456,
        "5acb0ecc42eb45864fd1ffc89fd975f477736c35316eb1239831feda26472446",
    ),
    "nanoindentation/Circle3_153_corr.xlsx": (
        27926,
        "4d0e58781bac94b41b614ab6d8efcbf4df749817973056f89b673db7aefa6b8d",
    ),
    "nanoindentation/Circle4_153_corr.xlsx": (
        27917,
        "e7c0391739d1af73c0bd002afeb3845c73aa0a0f3b4ad1d1ff3f7cfda47f802f",
    ),
    "nanoindentation/readme.txt": (
        790,
        "c12e2be3772329331233876d86a3e215c47690afd4dcaa8270b5874fabcafa84",
    ),
    "Data_compression_tests.xlsx": (
        3971586,
        "e239b122ef2dac4c069c4e7986d571df618215c76000aee3f09f726629a1622b",
    ),
}
#: The patterns of the nanoindentation: the folder of each in the archive and its force (mN)
PATTERNS = {"Circle3": ("S_Pos1_153points_30mN", 30.0), "Circle4": ("S_Pos2_153points_50mN", 50.0)}


def source(name: str) -> tuple[str, str | None]:
    """The file of the record and the member of its archive (None: the file itself) that a
    path of :data:`FILES` comes from."""
    if name not in FILES:
        raise ValueError(f"{name}: not a file that morphoGen reads from the record")
    if name == "Data_compression_tests.xlsx":
        return name, None
    head, _, rest = name.partition("/")
    if head == "nanoindentation":
        stem = rest.split("_")[0]
        folder = f"{PATTERNS[stem][0]}/" if stem in PATTERNS else ""
        return (
            "Microstructural_characterization.zip",
            f"Microstructural_characterization/{folder}{rest}",
        )
    label, (x0, y0) = SPECIMENS[head]
    if rest == "segmented_3D_volume.npy" or rest.startswith("compression_"):
        axis = "x" if rest == "segmented_3D_volume.npy" else rest[-5]
        folder = (
            f"compression_experiment/Specimen_{head}_compression_experiment/{label}-std-{axis}/"
            f"{label}_segmented_3D"
        )
        if rest == "segmented_3D_volume.npy":
            return "compression_experiment.zip", f"{folder}/{rest}"
        return "compression_experiment.zip", (
            f"{folder}/subvolume_x{x0}_y{y0}/linearelastic_pressure_test_graphs.txt"
        )
    part, file = rest.split("/")
    sub = f"x{x0}_y{y0}" if part == "whole" else part
    parts = "1-part" if part == "whole" else "4-part"
    return "numerical_homogenization.zip", (
        f"numerical_homogenization/Specimen_{head}_ebody/{parts}/{label}-std-x/"
        f"{label}_segmented_3D/subvolume_{sub}/{file}"
    )


# -- fetching --------------------------------------------------------------------------------


def _digest(data: bytes | Path, kind: str = "sha256") -> str:
    digest = hashlib.new(kind, usedforsecurity=False) if kind == "md5" else hashlib.sha256()
    if isinstance(data, Path):
        with open(data, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 22), b""):
                digest.update(block)
    else:
        digest.update(data)
    return digest.hexdigest()


def _request(url: str, *, start: int | None = None, stop: int | None = None):
    headers = {"User-Agent": USER_AGENT}
    if start is not None:
        headers["Range"] = f"bytes={start}-{stop - 1}"
    return urllib.request.Request(url, headers=headers)


class RangesRefused(RuntimeError):
    """The server answered a range request with something else than the range (not an
    ``OSError``, which :mod:`zipfile` would take for a file that is not an archive)."""


class RemoteFile(io.RawIOBase):
    """A file on a server read by HTTP range requests, as a seekable file (for
    :class:`zipfile.ZipFile`): blocks of ``block`` bytes, kept once read; reads longer than
    four blocks are requested at once. ``requests`` counts the requests made, ``received``
    the bytes received."""

    def __init__(self, url: str, size: int, *, block: int = 1 << 16, timeout: float = 120.0):
        super().__init__()
        self.url, self.size, self.block, self.timeout = url, int(size), int(block), timeout
        self.position = 0
        self.requests = 0
        self.received = 0
        self._blocks: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.position, 2: self.size}[whence]
        self.position = max(0, base + int(offset))
        return self.position

    def _range(self, start: int, stop: int) -> bytes:
        self.requests += 1
        request = _request(self.url, start=start, stop=stop)
        with urllib.request.urlopen(request, timeout=self.timeout) as reply:
            status = getattr(reply, "status", None)
            span = reply.headers.get("Content-Range", "") if reply.headers else ""
            data = reply.read()
        expected = f"bytes {start}-{stop - 1}/"
        if status != 206 or not span.startswith(expected) or len(data) != stop - start:
            raise RangesRefused(f"{self.url}: no range {start}-{stop - 1} in the answer")
        self.received += len(data)
        return data

    def read(self, size: int = -1) -> bytes:
        stop = self.size if size is None or size < 0 else min(self.size, self.position + size)
        if stop <= self.position:
            return b""
        start = self.position
        if stop - start > 4 * self.block:
            data = self._range(start, stop)
        else:
            pieces = []
            for k in range(start // self.block, (stop - 1) // self.block + 1):
                if k not in self._blocks:
                    low = k * self.block
                    self._blocks[k] = self._range(low, min(low + self.block, self.size))
                low = k * self.block
                pieces.append(self._blocks[k][max(start - low, 0) : stop - low])
            data = b"".join(pieces)
        self.position = stop
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _write(path: Path, data: bytes, sha: str, what: str) -> Path:
    if _digest(data) != sha:
        raise OSError(f"{what}: its SHA-256 sum is not that of the record (a page of the "
                      "server in its place?)")  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def _whole(url: str, path: Path, size: int, md5: str, timeout: float) -> Path:
    """A file of the record downloaded whole and checked against Zenodo's MD5 sum."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(_request(url), timeout=timeout) as reply:
        with open(tmp, "wb") as handle:
            for block in iter(lambda: reply.read(1 << 22), b""):
                handle.write(block)
    if tmp.stat().st_size != size or _digest(tmp, "md5") != md5:
        tmp.unlink()
        raise OSError(f"{path.name}: its MD5 sum is not the one Zenodo publishes")
    return tmp.replace(path)


def fetch(
    directory, names=None, *, timeout: float = 120.0, largest: float = 3e8
) -> dict[str, Path]:
    """The files ``names`` (paths of :data:`FILES`; by default all) in ``directory``,
    fetched from the record where they are missing or their SHA-256 sum is not the
    recorded one: the members of an archive read out of it by range requests, or, if the
    server refuses ranges, from the whole archive downloaded (refused above ``largest``
    bytes), checked against Zenodo's MD5 sum and removed once read. Their paths by name."""
    folder = Path(directory)
    names = list(FILES) if names is None else ([names] if isinstance(names, str) else list(names))
    out, missing = {}, {}
    for name in names:
        size, sha = FILES[name] if name in FILES else (None, None)
        if size is None:
            raise ValueError(f"{name}: not a file that morphoGen reads from the record")
        path = folder / name
        out[name] = path
        if not (path.is_file() and path.stat().st_size == size and _digest(path) == sha):
            archive, member = source(name)
            missing.setdefault(archive, []).append((name, member))
    for archive, wanted in missing.items():
        size, md5 = ARCHIVES[archive]
        url = URL.format(archive)
        if wanted[0][1] is None:  # a file of the record itself
            name = wanted[0][0]
            _whole(url, folder / f".{name}.download", size, md5, timeout)
            data = (folder / f".{name}.download").read_bytes()
            (folder / f".{name}.download").unlink()
            _write(folder / name, data, FILES[name][1], name)
            continue
        try:
            with zipfile.ZipFile(RemoteFile(url, size, timeout=timeout)) as zipped:
                for name, member in wanted:
                    _write(folder / name, zipped.read(member), FILES[name][1], name)
        except (RangesRefused, urllib.error.HTTPError) as error:
            if size > largest:
                raise OSError(f"{archive}: the server refuses ranges ({error}), and the whole "
                              f"archive is {size / 1e9:.2f} GB; raise 'largest' to download "
                              "it") from error  # fmt: skip
            whole = _whole(url, folder / f".{archive}.download", size, md5, timeout)
            try:
                with zipfile.ZipFile(whole) as zipped:
                    for name, member in wanted:
                        _write(folder / name, zipped.read(member), FILES[name][1], name)
            finally:
                whole.unlink()
    return out


# -- reading ---------------------------------------------------------------------------------

_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_RELATIONS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PACKAGE = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def _column(reference: str) -> int:
    letters = re.match(r"[A-Z]+", reference).group(0)
    index = 0
    for letter in letters:
        index = 26 * index + ord(letter) - 64
    return index - 1


def read_xlsx(path) -> dict[str, list[list]]:
    """The sheets of an Office Open XML workbook (``.xlsx``), by name, in their order: each
    a list of rows, each a list of the values of its cells (floats, strings, booleans; None
    where a cell is empty; the cached values of formulas), without a spreadsheet library."""
    with zipfile.ZipFile(path) as book:
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            root = ET.fromstring(book.read("xl/sharedStrings.xml"))
            for item in root.iter(f"{_MAIN}si"):
                strings.append("".join(t.text or "" for t in item.iter(f"{_MAIN}t")))
        targets = {
            rel.get("Id"): rel.get("Target")
            for rel in ET.fromstring(book.read("xl/_rels/workbook.xml.rels")).iter(
                f"{_PACKAGE}Relationship"
            )
        }
        sheets = {}
        for sheet in ET.fromstring(book.read("xl/workbook.xml")).iter(f"{_MAIN}sheet"):
            target = targets[sheet.get(f"{_RELATIONS}id")].lstrip("/")
            member = target if target.startswith("xl/") else f"xl/{target}"
            rows: list[list] = []
            with book.open(member) as handle:
                for _, element in ET.iterparse(handle):
                    if element.tag != f"{_MAIN}row":
                        continue
                    index = int(element.get("r", len(rows) + 1)) - 1
                    while len(rows) < index:
                        rows.append([])
                    row: list = []
                    for cell in element.iter(f"{_MAIN}c"):
                        column = _column(cell.get("r")) if cell.get("r") else len(row)
                        row.extend([None] * (column - len(row) + 1))
                        row[column] = _cell(cell, strings)
                    rows.append(row)
                    element.clear()
            sheets[sheet.get("name")] = rows
    return sheets


def _cell(cell, strings: list[str]):
    kind = cell.get("t", "n")
    if kind == "inlineStr":
        return "".join(t.text or "" for t in cell.iter(f"{_MAIN}t"))
    value = cell.find(f"{_MAIN}v")
    if value is None or value.text is None:
        return None
    text = value.text
    if kind == "s":
        return strings[int(text)]
    if kind == "b":
        return text == "1"
    if kind in ("str", "e"):
        return text
    return float(text)


def _number(value) -> float:
    return (
        float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else np.nan
    )


def volume(directory, specimen: str, *, box: str | None = "specimen"):
    """The segmented volume of a specimen (``"A"``, ``"B"`` or ``"C"``) fetched into
    ``directory``: a voxel image of the solid (1) and of the pores (0), its voxels of
    :data:`VOXEL` mm, the axes x, y and z of the tests; cut to the box of the specimen
    (``box="specimen"``, :data:`BOXES`) or to the authors' (``"authors"``,
    :data:`AUTHORS_BOXES`), its origin at the corner of the box; whole with ``box=None``."""
    from morphogen.image import VoxelImage

    data = np.load(Path(directory) / specimen / "segmented_3D_volume.npy", allow_pickle=False)
    solid = (np.asarray(data) == 0).astype(np.uint8)
    if box is not None:
        boxes = {"specimen": BOXES, "authors": AUTHORS_BOXES}
        if box not in boxes:
            raise ValueError(f"box: 'specimen', 'authors' or None, not {box!r}")
        (x0, x1), (y0, y1), (z0, z1) = boxes[box][specimen]
        solid = np.ascontiguousarray(solid[x0:x1, y0:y1, z0:z1])
    return VoxelImage(solid, spacing=(VOXEL,) * 3, name="solid",
                      metadata={"specimen": specimen, "name": SPECIMENS[specimen][0],
                                "box": box})  # fmt: skip


def quarters(image) -> dict[str, object]:
    """The authors' ``4-part`` sub-volumes of the authors' box of a specimen
    (``volume(..., box="authors")``): its halves along x and y, ``n // 2`` voxels each from
    the corner of the box, by the name of their corner in the volume (``"x264_y300"``)."""
    if image.metadata.get("box") != "authors":
        raise ValueError("quarters: the authors' box of a specimen (volume(..., box='authors'))")
    specimen = image.metadata["specimen"]
    (x0, _), (y0, _), _ = AUTHORS_BOXES[specimen]
    nx, ny = image.shape[0] // 2, image.shape[1] // 2
    out = {}
    for j in range(2):
        for i in range(2):
            name = f"x{x0 + i * nx}_y{y0 + j * ny}"
            out[name] = image.crop(
                (i * nx, j * ny, 0), ((i + 1) * nx, (j + 1) * ny, image.shape[2])
            )
    return out


def homogenization(directory, specimen: str) -> dict[str, dict]:
    """The authors' homogenization of a specimen as this record holds it: for the whole box
    (``"whole"``) and each quarter (by the name of its corner), the ``stiffness`` (6 x 6,
    MPa, as written), the Young's moduli along x, y and z (``young``), their least and
    largest values over the directions (``young_min``, ``young_max``) and the shear moduli
    (``shear``). Not the paper's: these moduli are 11 to 25 % above those of its Table 5
    (:data:`PAPER`), which the later record of its numerical results
    (doi:10.5281/zenodo.17661589, meshes of the paper's settings) holds to the digit; the
    paper reports no run whose moduli these are."""
    folder = Path(directory) / specimen
    out = {}
    for name in sorted({key.split("/")[1] for key in FILES if key.startswith(f"{specimen}/")
                        and key.count("/") == 2}, key=lambda n: (n != "whole", n)):  # fmt: skip
        sub = folder / name
        young = json.loads((sub / "E_moduli.json").read_text(encoding="utf-8"))
        shear = json.loads((sub / "G_moduli.json").read_text(encoding="utf-8"))
        out[name] = {
            "stiffness": np.array(json.loads((sub / "Chom.json").read_text(encoding="utf-8"))),
            "young": np.array([young["E11"], young["E22"], young["E33"]]),
            "young_min": float(young["Emin"]["value"]),
            "young_max": float(young["Emax"]["value"]),
            "shear": np.array([shear["G11"], shear["G22"], shear["G33"]]),
        }
    return out


def simulated_compression(directory, specimen: str) -> dict[str, tuple[float, float, float]]:
    """The authors' linear elastic simulation of the compression of a specimen along x and
    along y as this record holds it: the applied displacement (mm) and the reactions along
    x and y (N) of its last step, by direction. Not the paper's either: these reactions are
    2 to 32 % above those of its Table 8 (:data:`PAPER`); the later record of its numerical
    results holds Table 8's for A and B, and others again for C."""
    out = {}
    for axis in "xy":
        text = (Path(directory) / specimen / f"compression_{axis}.txt").read_text(encoding="utf-8")
        rows = [
            line.split() for line in text.splitlines() if line.strip() and not line.startswith("#")
        ]
        last = [float(v) for v in rows[-1]]
        out[axis] = (last[0], last[2], last[3])
    return out


def nanoindentation(directory) -> dict[str, dict[str, np.ndarray]]:
    """The two patterns of indents of the walls (``"Circle3"`` at 30 mN, ``"Circle4"`` at
    50 mN), drift corrected: by column, the position ``x``, ``y`` (µm), the force ``F``
    (mN), the largest depth ``h`` (µm), the indentation hardness ``H`` (GPa), the modulus
    ``E`` and the reduced modulus ``Er`` (GPa) and the Poisson's ratio ``nu`` assumed."""
    columns = {"x": "X", "y": "Y", "F": "F", "h": "h", "H": "H", "E": "E", "Er": "Er", "nu": "ns"}
    out = {}
    for name in PATTERNS:
        sheet = next(
            iter(read_xlsx(Path(directory) / "nanoindentation" / f"{name}_153_corr.xlsx").values())
        )
        head = sheet[0]
        rows = [row for row in sheet[2:] if row and isinstance(row[0], float)]
        out[name] = {key: np.array([_number(row[head.index(title)]) for row in rows])
                     for key, title in columns.items()}  # fmt: skip
    return out


def _record_sizes(timeout: float) -> dict[str, int]:
    """The sizes of the files of the record, from Zenodo's API."""
    url = f"https://zenodo.org/api/records/{RECORD}"
    with urllib.request.urlopen(_request(url), timeout=timeout) as reply:
        record = json.loads(reply.read().decode("utf-8"))
    return {item["key"]: int(item["size"]) for item in record["files"]}


def _dicom_pixels(raw: bytes) -> np.ndarray:
    """The pixels of an uncompressed DICOM file of 16-bit grey levels, explicit little endian
    (those of the scans of the record): its rows and columns from the tags (0028,0010) and
    (0028,0011), its pixels the last ``2 rows columns`` bytes."""
    shape = []
    for element in (0x0010, 0x0011):
        key = (0x0028).to_bytes(2, "little") + element.to_bytes(2, "little") + b"US"
        k = raw.find(key)
        if k < 0:
            raise ValueError("not a DICOM file of the scans: no rows or columns")
        # the tag, its VR, the length of its value (2 bytes each), then the value
        shape.append(int.from_bytes(raw[k + 8 : k + 10], "little"))
    rows, columns = shape
    if len(raw) < 2 * rows * columns:
        raise ValueError("not a DICOM file of the scans: fewer pixels than its rows and columns")
    return np.frombuffer(raw[len(raw) - 2 * rows * columns :], dtype="<u2").reshape(rows, columns)


def scan_slice(specimen: str, index: int, *, timeout: float = 120.0) -> np.ndarray:
    """A slice of the raw scan of a specimen (``XRM_Specimen_<s>_part_<k>.zip``, 100 slices
    a part, 15.1 µm voxels, the stack along z), read out of its archive by HTTP range
    requests (about 10 MB): its grey levels, uint16. Not checked by a sum: the profiles of
    :data:`SCANS` were measured with it."""
    if specimen not in SPECIMENS:
        raise ValueError(f"{specimen}: one of {', '.join(SPECIMENS)}")
    part = f"XRM_Specimen_{specimen}_part_{int(index) // 100 + 1}.zip"
    sizes = _record_sizes(timeout)
    if part not in sizes:
        raise ValueError(f"{specimen}: no slice {index} in the record")
    with zipfile.ZipFile(RemoteFile(URL.format(part), sizes[part], timeout=timeout)) as archive:
        name = f"I{int(index):04d}"
        member = next((m for m in archive.namelist() if m.rsplit("/", 1)[-1] == name), None)
        if member is None:
            raise ValueError(f"{specimen}: no slice {name} in {part}")
        return _dicom_pixels(archive.read(member))


def scan_thickness(specimen: str, *, full: float = 20.0) -> dict[str, float]:
    """The thickness of a plate from the profile of its scan (:data:`SCANS`): the integral of
    its share of metal over the stack (by trapezoids between the slices measured) over the
    mean share of the slices that hold its whole section (more than 1 % of metal, both of
    its extents at least ``full`` mm): the volume of its metal over that of a slice, whatever
    the tilt of the plate. Returns the ``thickness`` (mm), the ``integral`` (mm),
    ``whole``, the mean share of a whole section, and ``metal``, the extent of the stack
    whose slices hold more than 0.2 % of metal (mm, at the spacing of the slices measured)."""
    rows = np.array(SCANS[specimen]["profile"], dtype=float)
    z, share, extent = rows[:, 0] * SCAN_VOXEL, rows[:, 1] / 100.0, rows[:, 2]
    integral = float(np.trapezoid(share, z))
    whole = float(share[(share > 0.01) & (extent >= full)].mean())
    holding = z[share > 0.002]
    return {"thickness": integral / whole, "integral": integral, "whole": whole,
            "metal": float(holding.max() - holding.min())}  # fmt: skip


@dataclass(frozen=True)
class CompressionTest:
    """A loading ramp of a specimen along an axis of its plane: the ``specimen``, the
    ``axis`` (``"x"`` or ``"y"``), the ``peak`` load (N) and the ``section`` (mm²) of the
    nominal stress; the ``time`` of the images of the correlation (s), the strains of its
    six line extensometers (``lines``, n x 6, the sign of the workbook, compression
    negative), the absolute value of their mean (``strain``) and the nominal ``stress``
    (MPa), both as the workbook gives them; the ``machine`` time (s), ``force`` (N) and
    ``displacement`` (mm)."""

    specimen: str
    axis: str
    peak: float
    section: float
    time: np.ndarray
    lines: np.ndarray
    strain: np.ndarray
    stress: np.ndarray
    machine: np.ndarray
    force: np.ndarray
    displacement: np.ndarray

    def _ramp(self, stresses, window) -> np.ndarray:
        top = int(np.argmax(self.stress >= np.nanmax(self.stress)))
        if window is not None:
            low, high = (f * np.nanmax(self.stress) for f in window)
        else:
            low, high = PAPER["windows"][self.peak] if stresses is None else stresses
        k = np.arange(top + 1)
        return k[(self.stress[: top + 1] >= low) & (self.stress[: top + 1] <= high)]

    def modulus(self, stresses=None, *, window=None) -> float:
        """The slope (MPa) of the nominal stress against the mean strain of the
        extensometers, by least squares on the loading ramp, between the nominal stresses
        ``stresses`` (MPa; by default the paper's, 0.2 to 0.6 MPa for the ramps to 80 N and
        0.2 to 3.2 MPa for those to 350 N, :data:`PAPER`), or between the fractions
        ``window`` of the peak stress of the ramp."""
        k = self._ramp(stresses, window)
        ok = np.isfinite(self.strain[k])
        return float(np.polyfit(self.strain[k][ok], self.stress[k][ok], 1)[0])

    def moduli(self, stresses=None, *, window=None) -> np.ndarray:
        """The same slope for each of the six extensometers (MPa)."""
        k = self._ramp(stresses, window)
        out = []
        for j in range(self.lines.shape[1]):
            e = -self.lines[k, j]
            ok = np.isfinite(e)
            out.append(np.polyfit(e[ok], self.stress[k][ok], 1)[0] if ok.sum() > 2 else np.nan)
        return np.array(out)


def compression_tests(directory) -> list[CompressionTest]:
    """The loading ramps of the workbook of the tests, in its order (A, B, C; along x then
    y; to 80 N then 350 N): strains in the units of 1 (the workbook's mstrain / 1000)."""
    out = []
    for title, rows in read_xlsx(Path(directory) / "Data_compression_tests.xlsx").items():
        match = re.match(r"Specimen ([ABC]), ([xy]), (\d+)N", title.strip())
        if match is None:
            continue
        section = float(rows[0][2])
        table = np.array([[_number(v) for v in (row + [None] * 15)[:15]] for row in rows[5:]])
        images = table[np.isfinite(table[:, 0])]
        machine = table[np.isfinite(table[:, 11])]
        out.append(CompressionTest(
            match.group(1), match.group(2), float(match.group(3)), section,
            images[:, 1], images[:, 2:8] * 1e-3, images[:, 8] * 1e-3, images[:, 9],
            machine[:, 11], machine[:, 12], machine[:, 13],
        ))  # fmt: skip
    return out


__all__ = [
    "ARCHIVES",
    "AUTHORS_BOXES",
    "AUTHORS_MESH",
    "BOXES",
    "DOI",
    "FILES",
    "LICENCE",
    "PAPER",
    "PATTERNS",
    "RECORD",
    "SCANS",
    "SCAN_VOXEL",
    "SECTION",
    "SOURCES",
    "SPECIMENS",
    "URL",
    "USER_AGENT",
    "VOXEL",
    "CompressionTest",
    "RangesRefused",
    "RemoteFile",
    "compression_tests",
    "fetch",
    "homogenization",
    "nanoindentation",
    "quarters",
    "read_xlsx",
    "scan_slice",
    "scan_thickness",
    "simulated_compression",
    "source",
    "volume",
]
