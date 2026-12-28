"""A closed-cell AlSi10Mg foam: its tomography, the nanoindentation of its walls, its
compression tests and its authors' homogenization (Schlüter et al. 2026), fetched at run
time from Zenodo, a few megabytes read out of archives of gigabytes, and the values of the
paper (:data:`PAPER`).

**The record.** Zenodo record 16980358 (doi:10.5281/zenodo.16980358, CC BY 4.0) holds the
data of the paper of Schlüter et al. (2026): three specimens, A, B and C (the authors'
``JM-25-19``, ``JM-25-24`` and ``JM-25-33``), of an AlSi10Mg foam made by powder metallurgy
with TiH2 as the foaming agent. morphoGen reads four of its files (:data:`ARCHIVES`), and
16 of the 27 archives of the scans (DICOM slices of 15.1 µm), those that hold the plates
(:data:`SCAN_ARCHIVES`, :func:`fetch_scans`):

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

**The whole plates.** The segmented volumes are cores, and the archives of the scans hold
the plates whole. :func:`fetch_scans` downloads those that hold a plate (by parallel range
requests, each checked against Zenodo's MD5 sum) and reduces each slice to its grey levels
over blocks of 4 x 4 pixels and its metal at 15.1 µm; :func:`plate` turns the binned scan
(60.4 µm) into the frame of the plate (:data:`PLATES`, measured by :func:`plate_frame`: its
edges turned by 6 to 18° in the plane of the slices, its faces tilted by 2.6 to 5.3°), whose
x and y are the authors' (its core overlaps theirs); :func:`plate_ends` reads its ends at
15.1 µm, :func:`seat` stands it on one of them between parallel platens and crushes the walls
they touch until these carry the load, and :func:`platen_test` compresses it between
platens bonded to its ends, or to the walls that touch them, and reads the strain of its
faces by six virtual extensometers placed as the paper's (:data:`EXTENSOMETERS`). The
paper's photograph of B (its Fig. 1, the face the cameras of the tests saw) is the face +z
of B's plate.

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
        from morphogen.validation._remote import request

        self.requests += 1
        with request(self.url, timeout=self.timeout, span=(start, stop - 1)) as reply:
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
    from morphogen.validation._remote import opened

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
            with opened(RemoteFile(url, size, timeout=timeout)) as zipped:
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
    from morphogen.validation._remote import opened

    if specimen not in SPECIMENS:
        raise ValueError(f"{specimen}: one of {', '.join(SPECIMENS)}")
    part = f"XRM_Specimen_{specimen}_part_{int(index) // 100 + 1}.zip"
    sizes = _record_sizes(timeout)
    if part not in sizes:
        raise ValueError(f"{specimen}: no slice {index} in the record")
    with opened(RemoteFile(URL.format(part), sizes[part], timeout=timeout)) as archive:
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


# -- the raw scans: whole plates and their ends ----------------------------------------------

#: The archives of the raw scans that hold the plates (slices of 15.1 µm, 100 an archive,
#: slice ``k`` in ``XRM_Specimen_<s>_part_<k // 100 + 1>.zip``; those before and after them
#: hold air): their size (bytes) and the MD5 sum that Zenodo publishes
SCAN_ARCHIVES = {
    "XRM_Specimen_A_part_3.zip": (751448085, "e598edd85ce238c35aca4b93e28d23d7"),
    "XRM_Specimen_A_part_4.zip": (800611394, "ea958fcfd35c55aa12030ad537650bef"),
    "XRM_Specimen_A_part_5.zip": (807842680, "bb0e872a02b7974797332c76bab57055"),
    "XRM_Specimen_A_part_6.zip": (819123299, "109b56f410b87b8b8e598dd383135c56"),
    "XRM_Specimen_A_part_7.zip": (769679399, "ba6d94c7b262859e2bb7d55d35882de4"),
    "XRM_Specimen_B_part_4.zip": (762037811, "9eca7471deddcd161b0eabc5b1dd25c2"),
    "XRM_Specimen_B_part_5.zip": (802213735, "1e57e92b186d2f152b903e7eb2b8db67"),
    "XRM_Specimen_B_part_6.zip": (807050660, "8ed369fcfd327971b9335c82942ceb8a"),
    "XRM_Specimen_B_part_7.zip": (805978907, "af4ce16479dfd0ce55809980ed509e86"),
    "XRM_Specimen_B_part_8.zip": (753997119, "776222785411922f216ae0bda429b46d"),
    "XRM_Specimen_C_part_2.zip": (705295917, "eca2ac4999b3fbf7abb0567f98622033"),
    "XRM_Specimen_C_part_3.zip": (744938121, "4711d456309ae523152c7caf48724834"),
    "XRM_Specimen_C_part_4.zip": (768566252, "2d5dc0eb73d0c87c89053eb7eda6203b"),
    "XRM_Specimen_C_part_5.zip": (775530499, "c8110e55eff3b8b84d105ce0169ba19f"),
    "XRM_Specimen_C_part_6.zip": (744373166, "45c25cff9e5a9bf25d62f00e8d3dfddb"),
    "XRM_Specimen_C_part_7.zip": (700225049, "6ff5f0ee402bf9bf71474517fb34ade0"),
}
#: The voxel of the whole plates (mm): four of the scans
PLATE_VOXEL = 4 * SCAN_VOXEL
#: The grid of the whole plates in their frame (voxels of :data:`PLATE_VOXEL`): 24.5 x 24.5
#: x 6.5 mm about the centre of each plate
PLATE_GRID = (406, 406, 108)
#: The frame of each plate in its scan, measured by :func:`plate_frame` on 2026-12-17: the
#: first slice of its first archive (``first``), the angle of its edges in the plane of the
#: slices (``angle``, degrees from the rows of the scan toward its columns), the normal of its
#: faces (``normal``, along the rows, the columns and the slices), the centre of its box
#: (``centre``, voxels of the binned scan from the first slice), the grey level of the binned
#: scan above which a voxel is metal (``threshold``: the authors' core then holds its share of
#: solid), the voxel of the grid of the plate where the authors' box of the core starts
#: (``core``) and the overlap of the two cores (``dice``, Sørensen–Dice; 0.26 to 0.28 between
#: unrelated volumes of this foam). The x and y of the plates are those of the authors'
#: volumes, of the tests and of their tensors, and z the normal of their faces in the
#: direction of the slices: no turn or mirror of the plate lies closer to the authors' core
PLATES = {
    "A": {"first": 200, "angle": 17.8, "normal": (0.0438, 0.0077, 0.999),
          "centre": (266.4, 269.7, 62.2), "threshold": 14863, "core": (20, 21, 32),
          "dice": 0.721},
    "B": {"first": 300, "angle": 13.05, "normal": (0.0521, 0.0524, 0.9973),
          "centre": (279.9, 255.2, 55.3), "threshold": 13452, "core": (19, 18, 34),
          "dice": 0.856},
    "C": {"first": 100, "angle": 5.9, "normal": (-0.0605, 0.0703, 0.9957),
          "centre": (265.8, 263.4, 72.9), "threshold": 10534, "core": (19, 17, 26),
          "dice": 0.691},
}  # fmt: skip
#: The flow stress of the walls (MPa) that crushes the ends of a plate where the platens
#: first touch them, until they carry the load (:func:`seat`): that of cast AlSi10Mg, 140 to
#: 180 MPa, which the paper does not measure
FLOW_STRESS = 160.0
#: The six virtual line extensometers of the tests (the paper's Fig. 4, specimen C): their
#: places across the face as fractions of its width (``across``), the length of the specimen
#: they leave clear at each end (``clear``, mm: the masked bands of 2 mm and the margins to
#: the first points of the correlation) and the half width of the square of the face whose
#: mean displacement is that of an end (``subset``, mm)
EXTENSOMETERS = {"across": (0.12, 0.26, 0.43, 0.56, 0.72, 0.86), "clear": 3.0, "subset": 0.5}


def _scan_parts(specimen: str) -> list[str]:
    if specimen not in SPECIMENS:
        raise ValueError(f"{specimen}: one of {', '.join(SPECIMENS)}")
    names = [name for name in SCAN_ARCHIVES if name.startswith(f"XRM_Specimen_{specimen}_")]
    return sorted(names, key=lambda name: int(name.rsplit("_", 1)[1].split(".")[0]))


def _download(url: str, path: Path, size: int, md5: str, *, workers: int, chunk: int,
              timeout: float) -> Path:  # fmt: skip
    """A file downloaded by ``workers`` parallel range requests of ``chunk`` bytes (each
    retried on a failure of the network or the gateway), checked against its MD5 sum."""
    import concurrent.futures
    import time

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with open(tmp, "wb") as handle:
        handle.truncate(size)

    def piece(start: int) -> None:
        stop = min(start + chunk, size)
        for attempt in range(6):
            try:
                with urllib.request.urlopen(_request(url, start=start, stop=stop),
                                            timeout=timeout) as reply:  # fmt: skip
                    status, data = getattr(reply, "status", None), reply.read()
                break
            except OSError:  # 5xx of a gateway, a reset, a timeout
                if attempt == 5:
                    raise
                time.sleep(2.0 * (attempt + 1))
        if status != 206 or len(data) != stop - start:
            raise RangesRefused(f"{url}: no range {start}-{stop - 1} in the answer")
        with open(tmp, "r+b") as handle:
            handle.seek(start)
            handle.write(data)

    with concurrent.futures.ThreadPoolExecutor(max(1, int(workers))) as pool:
        list(pool.map(piece, range(0, size, chunk)))
    if _digest(tmp, "md5") != md5:
        tmp.unlink()
        raise OSError(f"{path.name}: its MD5 sum is not the one Zenodo publishes")
    return tmp.replace(path)


def fetch_scans(
    directory, specimen: str, *, workers: int = 6, chunk: int = 1 << 25, timeout: float = 300.0
) -> list[Path]:
    """The raw scan of a specimen, reduced: each archive of :data:`SCAN_ARCHIVES` that holds
    its plate (five or six, 3.8 to 4.4 GB a specimen; about 20 minutes at 3 to 4 MB/s, which
    Zenodo gave in December 2026) downloaded by ``workers`` parallel range requests, checked
    against Zenodo's MD5 sum and reduced, slice by slice, to its grey levels averaged over
    blocks of 4 x 4 pixels (``binned``, uint16) and its metal at 15.1 µm (``metal``: above
    the threshold of :data:`SCANS`, bits along the columns), with the numbers of the slices
    (``index``) and the columns of a slice (``columns``): ``scans/<specimen>/<archive>.npz``
    in ``directory``, 40 to 55 MB each. The archive is deleted once reduced; the reduced
    ones are kept. Their paths, in the order of the slices."""
    folder = Path(directory) / "scans" / specimen
    out = []
    for name in _scan_parts(specimen):
        target = folder / name.replace(".zip", ".npz")
        out.append(target)
        if target.is_file():
            continue
        size, md5 = SCAN_ARCHIVES[name]
        archive = _download(URL.format(name), folder / name, size, md5, workers=workers,
                            chunk=chunk, timeout=timeout)  # fmt: skip
        try:
            index, binned, metal, columns = [], [], [], 0
            with zipfile.ZipFile(archive) as zipped:
                for member in zipped.infolist():
                    base = member.filename.rsplit("/", 1)[-1]
                    if not re.fullmatch(r"I\d{4}", base):
                        continue
                    pixels = _dicom_pixels(zipped.read(member))
                    r, c = pixels.shape
                    blocks = pixels[: r // 4 * 4, : c // 4 * 4].reshape(r // 4, 4, c // 4, 4)
                    index.append(int(base[1:]))
                    binned.append(np.rint(blocks.mean(axis=(1, 3))).astype(np.uint16))
                    metal.append(np.packbits(pixels > SCANS[specimen]["threshold"], axis=1))
                    columns = c
            order = np.argsort(index)
            tmp = target.with_suffix(".part.npz")
            np.savez_compressed(tmp, index=np.array(index)[order],
                                binned=np.stack(binned)[order], metal=np.stack(metal)[order],
                                columns=np.array(columns))  # fmt: skip
            tmp.replace(target)
        finally:
            archive.unlink()
    return out


def scan_grey(directory, specimen: str) -> tuple[np.ndarray, int]:
    """The grey levels of the scan of a specimen (:func:`fetch_scans`) averaged over blocks
    of 4 x 4 x 4 voxels (60.4 µm, :data:`PLATE_VOXEL`) along its rows, columns and slices,
    from the first slice of its first archive, which is returned with it (float32)."""
    parts = [np.load(path) for path in _reduced(directory, specimen)]
    index = np.concatenate([part["index"] for part in parts])
    if np.any(np.diff(index) != 1):
        raise ValueError(f"{specimen}: the slices of its archives do not follow each other")
    binned = np.concatenate([part["binned"] for part in parts]).astype(np.float32)
    n = binned.shape[0] // 4 * 4
    grey = binned[:n].reshape(n // 4, 4, *binned.shape[1:]).mean(axis=1)
    return np.ascontiguousarray(np.moveaxis(grey, 0, 2)), int(index[0])


def _reduced(directory, specimen: str) -> list[Path]:
    """The reduced archives of a specimen in ``directory`` (:func:`fetch_scans`), which must
    have been fetched, in the order of their slices."""
    folder = Path(directory) / "scans" / specimen
    paths = [folder / name.replace(".zip", ".npz") for name in _scan_parts(specimen)]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{specimen}: {', '.join(missing)} not reduced yet: fetch_scans")
    return paths


def _largest(mask: np.ndarray) -> np.ndarray:
    """The largest 26-connected part of a mask."""
    from scipy import ndimage

    labels, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    if n == 0:
        return mask.astype(bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def bearing_plane(u, w, h, below: bool) -> np.ndarray:
    """The plane ``a + b u + c w`` that bears on the heights ``h`` from below (``h`` above
    it everywhere) or from above, of the largest (smallest) mean over the points: a linear
    program. Its coefficients ``(a, b, c)``."""
    from scipy.optimize import linprog

    sign = 1.0 if below else -1.0
    u, w, h = (np.asarray(v, dtype=float) for v in (u, w, h))
    rows = sign * np.column_stack([np.ones_like(u), u, w])
    result = linprog(-sign * np.array([u.size, u.sum(), w.sum()]), A_ub=rows, b_ub=sign * h,
                     bounds=[(None, None)] * 3, method="highs")  # fmt: skip
    if not result.success:
        raise RuntimeError(f"no plane bears on the points: {result.message}")
    return np.asarray(result.x)


def _rotation(angle: float, normal) -> np.ndarray:
    """The axes of a plate in its scan (columns: x, y, z of the plate): z the normal of its
    faces, x the direction ``angle`` (degrees) in the plane of the slices, made normal to z."""
    e3 = np.asarray(normal, dtype=float)
    e3 = e3 / np.linalg.norm(e3)
    a = np.radians(angle)
    e1 = np.array([np.cos(a), np.sin(a), 0.0])
    e1 = e1 - (e1 @ e3) * e3
    e1 /= np.linalg.norm(e1)
    return np.column_stack([e1, np.cross(e3, e1), e3])


def _resampled(grey: np.ndarray, rotation: np.ndarray, centre) -> np.ndarray:
    """The grey levels on the grid of a plate (:data:`PLATE_GRID`, its frame), interpolated
    (trilinear) in the binned scan."""
    from scipy import ndimage

    shape = PLATE_GRID
    out = np.empty(shape, dtype=np.float32)
    gx, gy = (np.arange(n) - (n - 1) / 2 for n in shape[:2])
    px, py = np.meshgrid(gx, gy, indexing="ij")
    centre = np.asarray(centre, dtype=float)
    for k in range(shape[2]):
        points = np.stack([px.ravel(), py.ravel(), np.full(px.size, k - (shape[2] - 1) / 2)])
        coordinates = rotation @ points + centre[:, None]
        out[:, :, k] = ndimage.map_coordinates(grey, coordinates, order=1,
                                               cval=0.0).reshape(shape[:2])  # fmt: skip
    return out


def plate_frame(directory, specimen: str, *, step: float = 0.05) -> dict:
    """The frame of the plate of a specimen in its scan, measured (:data:`PLATES` holds it):
    the metal of the binned scan (the threshold of :data:`SCANS`, its largest part); the
    angle of its edges in the plane of the slices (degrees, by steps of ``step``), that of
    the rectangle of least area that holds its footprint (between the 0.1 and 99.9
    percentiles of its points); the normal of its faces, the mean of those of the planes that
    bear on its top and on its bottom; the centre of its box in that frame; then, on the grid
    of the plate, the voxel where the authors' box of its core (:func:`volume`, which must be
    fetched) starts, by the largest correlation of the metal with the authors' solid, and the
    grey level above which the core holds the authors' share of solid, with the overlap of the
    two (Sørensen–Dice)."""
    from scipy import ndimage

    grey, first = scan_grey(directory, specimen)
    metal = _largest(grey > SCANS[specimen]["threshold"])
    footprint = metal.any(axis=2)
    points = np.argwhere(footprint).astype(float)
    points -= points.mean(axis=0)
    best = None
    for angle in np.arange(-45.0, 45.0, step):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        turned = points @ np.array([[c, -s], [s, c]])
        extent = np.percentile(turned, 99.9, axis=0) - np.percentile(turned, 0.1, axis=0)
        if best is None or extent.prod() < best[0]:
            best = (extent.prod(), float(angle))
    angle = best[1]
    inner = ndimage.binary_erosion(footprint, iterations=10)
    u, w = np.nonzero(inner)
    nz = metal.shape[2]
    top = (nz - np.argmax(metal[:, :, ::-1], axis=2))[inner]
    bottom = np.argmax(metal, axis=2)[inner]
    above, below = bearing_plane(u, w, top, False), bearing_plane(u, w, bottom, True)
    normal = np.array([-(above[1] + below[1]) / 2, -(above[2] + below[2]) / 2, 1.0])
    normal /= np.linalg.norm(normal)
    rotation = _rotation(angle, normal)
    cloud = np.argwhere(metal)[::7].astype(float)
    mean = cloud.mean(axis=0)
    local = (cloud - mean) @ rotation
    middle = (np.percentile(local, 99.9, axis=0) + np.percentile(local, 0.1, axis=0)) / 2
    centre = mean + rotation @ middle
    resampled = _resampled(grey, rotation, centre)
    core = volume(directory, specimen).data.astype(bool)
    share = core.mean()
    solid = (resampled > SCANS[specimen]["threshold"]).astype(np.float32) - share
    pattern = core.astype(np.float32) - share
    size = [a + b for a, b in zip(solid.shape, pattern.shape, strict=True)]
    axes = (0, 1, 2)
    product = np.fft.rfftn(solid, size, axes) * np.conj(np.fft.rfftn(pattern, size, axes))
    correlation = np.fft.irfftn(product, size, axes)
    start = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    start = tuple(int(i) for i in start)
    box = resampled[tuple(slice(i, i + n) for i, n in zip(start, core.shape, strict=True))]
    threshold = float(np.quantile(box, 1.0 - share))
    found = box > threshold
    dice = 2.0 * (found & core).sum() / (found.sum() + core.sum())
    return {"first": first, "angle": round(angle, 2),
            "normal": tuple(round(float(v), 4) for v in normal),
            "centre": tuple(round(float(v), 1) for v in centre), "threshold": round(threshold),
            "core": start, "dice": round(float(dice), 3)}  # fmt: skip


def plate(directory, specimen: str):
    """The whole plate of a specimen from its raw scan (:func:`fetch_scans`), the slabs that
    the segmented volumes leave out included: the scan binned to 60.4 µm, interpolated on the
    grid of the plate in its frame (:data:`PLATES`: the axes of the tests and of the authors'
    volumes, z the normal of its faces), above the threshold that gives the authors' core its
    share of solid, its largest part, cut to its box. A voxel image of the solid (1) and the
    pores (0), its origin the lower corner of its box in the frame of the plate (mm, the
    centre of the grid at 0); its ``metadata`` hold the voxel where the authors' core box
    starts (``core``)."""
    from morphogen.image import VoxelImage

    frame = PLATES[specimen]
    grey, first = scan_grey(directory, specimen)
    if first != frame["first"]:
        raise ValueError(f"{specimen}: the scan starts at slice {first}, not {frame['first']}")
    rotation = _rotation(frame["angle"], frame["normal"])
    solid = _largest(_resampled(grey, rotation, frame["centre"]) > frame["threshold"])
    found = np.argwhere(solid)
    low, high = found.min(axis=0), found.max(axis=0) + 1
    data = solid[tuple(slice(a, b) for a, b in zip(low, high, strict=True))]
    origin = tuple(float((a - (n - 1) / 2 - 0.5) * PLATE_VOXEL)
                   for a, n in zip(low, PLATE_GRID, strict=True))  # fmt: skip
    core = tuple(int(c - a) for c, a in zip(frame["core"], low, strict=True))
    return VoxelImage(data.astype(np.uint8), spacing=(PLATE_VOXEL,) * 3, origin=origin,
                      name="solid", metadata={"specimen": specimen, "frame": "plate",
                                              "core": core})  # fmt: skip


def plate_ends(directory, specimen: str, *, image=None, depth: float = 0.5) -> dict:
    """The ends of the plate of a specimen at 15.1 µm (:func:`fetch_scans`): the metal of
    every slice of its scan in the frame of the plate (mm), the specks outside the plate
    (:func:`plate`, ``image`` if given, dilated by two voxels) left out; for each end (its
    axis, 0 or 1, and 0 at its low end or 1 at its high end), in bins of 15.1 µm of the two
    other coordinates within ``depth`` mm of the end, the farthest point along the axis.
    By ``(axis, end)``: the coordinates ``(u, w)`` of the bins (mm; u the other axis of the
    plane, w along z) and ``h``, the coordinate of the end along the axis (mm)."""
    from scipy import ndimage

    image = plate(directory, specimen) if image is None else image
    frame = PLATES[specimen]
    rotation = _rotation(frame["angle"], frame["normal"])
    centre = np.asarray(frame["centre"], dtype=float)
    origin, h = np.asarray(image.origin), PLATE_VOXEL
    roi = ndimage.binary_dilation(image.data.astype(bool), iterations=2)
    low, high = origin, origin + np.asarray(image.shape) * h
    near = {key: [] for key in ((a, e) for a in (0, 1) for e in (0, 1))}
    for path in _reduced(directory, specimen):
        with np.load(path) as part:
            index, metal, columns = part["index"], part["metal"], int(part["columns"])
        for k, bits in zip(index, metal, strict=True):
            rows, cols = np.nonzero(np.unpackbits(bits, axis=1)[:, :columns])
            scan = np.stack([(rows - 1.5) / 4, (cols - 1.5) / 4,
                             np.full(rows.size, (k - frame["first"] - 1.5) / 4)])  # fmt: skip
            points = (rotation.T @ (scan - centre[:, None])) * h
            voxel = np.floor((points - origin[:, None]) / h).astype(int)
            inside = np.all((voxel >= 0) & (voxel < np.asarray(image.shape)[:, None]), axis=0)
            inside[inside] = roi[voxel[0, inside], voxel[1, inside], voxel[2, inside]]
            points = points[:, inside]
            for a in (0, 1):
                near[a, 0].append(points[:, points[a] < low[a] + depth].astype(np.float32))
                near[a, 1].append(points[:, points[a] > high[a] - depth].astype(np.float32))
    out = {}
    for (a, end), pieces in near.items():
        points = np.concatenate(pieces, axis=1)
        other = 1 - a
        u = np.floor(points[other] / SCAN_VOXEL).astype(np.int64)
        w = np.floor(points[2] / SCAN_VOXEL).astype(np.int64)
        key = (u - u.min()) * (w.max() - w.min() + 1) + (w - w.min())
        value = points[a] if end == 1 else -points[a]
        order = np.lexsort((value, key))
        key, value = key[order], value[order]
        last = np.r_[key[1:] != key[:-1], True]
        span = w.max() - w.min() + 1
        out[a, end] = {"u": ((key[last] // span) + u.min() + 0.5) * SCAN_VOXEL,
                       "w": ((key[last] % span) + w.min() + 0.5) * SCAN_VOXEL,
                       "h": value[last] if end == 1 else -value[last]}  # fmt: skip
    return out


@dataclass(frozen=True)
class Seating:
    """A plate between two parallel platens: the ``axis`` of the test (0 or 1), the end it
    stands on (``seated``, 0 its low end along the axis), the ``force`` (N), the depth
    (``crush``, mm) by which the platens crushed each end (0 and 1) where they first touched
    it, until the walls they touch carry the force at :data:`FLOW_STRESS`, and the bins of
    15.1 µm of each end in contact (``contact``: arrays of (u, w), mm, as
    :func:`plate_ends`)."""

    axis: int
    seated: int
    force: float
    crush: tuple[float, float]
    contact: tuple[np.ndarray, np.ndarray]


def seat(ends: dict, axis: int, seated: int, force: float, *,
         flow_stress: float = FLOW_STRESS) -> Seating:  # fmt: skip
    """A plate of :func:`plate_ends` stood on its end ``seated`` along ``axis`` and loaded
    to ``force`` (N) between parallel platens: the lower platen is the plane that bears on
    that end (its largest mean, :func:`bearing_plane`), the upper one parallel to it where it
    first touches the other end; each end is crushed, from the platen, until the bins within
    the depth crushed, ``force / flow_stress`` mm² of them, carry the force at the flow
    stress of the walls. The flattening run of the tests (80 N) and the ramps to 350 N crush
    the ends so; between them the contacts are those of the last force reached."""
    if axis not in (0, 1) or seated not in (0, 1):
        raise ValueError("axis and seated: 0 or 1")
    if not (force > 0.0 and flow_stress > 0.0):
        raise ValueError("force and flow_stress: positive")
    low, high = ends[axis, 0], ends[axis, 1]
    count = int(np.ceil(force / flow_stress / SCAN_VOXEL**2))
    if seated == 0:
        a, b, c = bearing_plane(low["u"], low["w"], low["h"], True)
        length = high["h"] - (a + b * high["u"] + c * high["w"])
        gaps = (low["h"] - (a + b * low["u"] + c * low["w"]), length.max() - length)
    else:
        a, b, c = bearing_plane(high["u"], high["w"], high["h"], False)
        length = (a + b * low["u"] + c * low["w"]) - low["h"]
        gaps = (length.max() - length, (a + b * high["u"] + c * high["w"]) - high["h"])
    crush, contact = [], []
    for gap, side in zip(gaps, (low, high), strict=True):
        depth = float(np.sort(gap)[min(count, gap.size) - 1])
        touching = gap <= depth
        crush.append(depth)
        contact.append(np.column_stack([side["u"][touching], side["w"][touching]]))
    return Seating(axis, seated, float(force), (crush[0], crush[1]), (contact[0], contact[1]))


@dataclass(frozen=True)
class PlatenTest:
    """A specimen compressed between platens (:func:`platen_test`): the ``axis``, its
    ``modulus`` (over that of the walls: the force over the ``section`` of its box, mm², over
    the strain between the platens, their displacement over its ``length``, mm), the strains
    of the six virtual extensometers of each face (``lines``: ``"+z"`` and ``"-z"``, over the
    strain between the platens) and the modulus that each face reads (``face``, over that of
    the walls: the force over the section over the mean strain of its extensometers, as the
    tests read it)."""

    axis: int
    modulus: float
    section: float
    length: float
    lines: dict
    face: dict


def _coarse_phases(solid: np.ndarray, factor: int) -> np.ndarray:
    """Blocks of ``factor``³ voxels: their count of solid voxels (the phase of the walls'
    fraction k / factor³; 0 void)."""
    n = [s // factor * factor for s in solid.shape]
    blocks = solid[: n[0], : n[1], : n[2]].reshape(n[0] // factor, factor, n[1] // factor,
                                                    factor, n[2] // factor, factor)  # fmt: skip
    return np.rint(blocks.sum(axis=(1, 3, 5))).astype(np.int32)


def platen_test(image, axis: int, *, factor: int = 3, trim: int = 5, seating=None,
                platen: float = 10.0, poisson: float | None = None,
                tol: float = 1e-4) -> PlatenTest:  # fmt: skip
    """A specimen (voxel image of its solid, 1, and pores, 0, in the axes of the test)
    compressed along ``axis`` (0 or 1) between two platens ``platen`` times as stiff as its
    walls, its sides free, by the FFT solver of a periodic cell: a layer of void on its sides
    and the platens joined across the cell, which a mean strain along the axis moves apart
    without turning them; the voxels coarsened by ``factor`` (blocks of ``factor``³ voxels,
    each a phase as stiff as its fraction of walls), the walls of the Poisson's ratio
    ``poisson`` (the paper's 0.35 by default).

    Without ``seating`` the platens are bonded to the whole of each end, cut by ``trim``
    voxels as if ground flat (the cell of section 5 of the case study). With a
    :class:`Seating` (of a plate of :func:`plate`, whose origin places it in the frame of
    :func:`plate_ends`) they are bonded to the columns of voxels whose ends touch them, and
    kept four coarse voxels clear of the others.

    The six virtual extensometers of :data:`EXTENSOMETERS` read each face normal to z: the
    displacement along the axis of the surface that the face shows (the first voxel of solid
    of each column seen from the face) averaged over a square of the face at each end of a
    line, their difference over the length between them. The modulus of the specimen is over
    the strain between the platens, which their contacts add to where they are partial."""
    from morphogen.homogenization import VOID, Loading, Material, make_problem
    from morphogen.image import VoxelImage

    if axis not in (0, 1):
        raise ValueError("axis: 0 or 1, a direction of the plane of the plate")
    nu = PAPER["wall_poisson"] if poisson is None else float(poisson)
    solid = np.asarray(image.data).astype(bool)
    h = float(image.spacing[0])
    f = int(factor)
    moved = np.moveaxis(solid, axis, 0)
    n = moved.shape[0]
    if seating is None:
        phases = _coarse_phases(moved[trim : n - trim], f)
        cell = np.pad(phases, [(2, 0), (0, 1), (0, 1)])
        top = f**3 + 1
        cell[:2] = top
        length_voxels = (n - 2 * trim) // f * f
    else:
        if seating.axis != axis:
            raise ValueError("seating: a seating of the plate along the same axis")
        labels, length_voxels = _platen_labels(moved, image, axis, seating, f)
        cn = [s // f * f for s in labels.shape]
        labels = labels[: cn[0], : cn[1], : cn[2]]

        def blocks(mask):
            return mask.reshape(cn[0] // f, f, cn[1] // f, f, cn[2] // f, f).sum(axis=(1, 3, 5))

        top = f**3 + 1
        phases = blocks(labels == 1).astype(np.int32)
        phases[2 * blocks(labels == 2) >= f**3] = top
        cell = np.pad(phases, [(0, 0), (0, 1), (0, 1)])
        cell[(phases == top).all(axis=(1, 2))] = top
    materials = {0: VOID, top: Material(young=float(platen), poisson=nu)}
    materials.update({k: Material(young=k / f**3, poisson=nu) for k in range(1, top)})
    spacing = h * f
    shape = cell.shape
    problem = make_problem(VoxelImage(cell, spacing=(spacing,) * 3, periodic=True), materials,
                           "elastic", tol=tol)  # fmt: skip
    strain = np.zeros(6)
    strain[0] = 1.0
    solution = problem.solve(Loading.strain(strain))
    force = float(solution.stress[0, 0]) * shape[1] * shape[2] * spacing**2
    section = phases.shape[1] * phases.shape[2] * spacing**2
    length = length_voxels * h
    modulus = force / section / (shape[0] * spacing / length)
    fluctuation = problem.fluctuation(strain)
    u = (np.arange(shape[0]) * spacing)[:, None, None] + fluctuation[..., 0]
    specimen = (cell > 0) & (cell != top)
    rows = np.flatnonzero(specimen.any(axis=(1, 2)))
    cols = np.flatnonzero(specimen.any(axis=(0, 2)))
    a0, a1 = rows.min() * spacing, (rows.max() + 1) * spacing
    u0, u1 = cols.min() * spacing, (cols.max() + 1) * spacing
    lines, face = {}, {}
    gauge = (a1 - a0) - 2.0 * EXTENSOMETERS["clear"]
    for name in ("+z", "-z"):
        seen = specimen.any(axis=2)
        if name == "+z":
            node = shape[2] - np.argmax(specimen[:, :, ::-1], axis=2)
        else:
            node = np.argmax(specimen, axis=2)
        i, j = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
        surface = sum(u[(i + di) % shape[0], (j + dj) % shape[1], node % shape[2]]
                      for di in (0, 1) for dj in (0, 1)) / 4.0  # fmt: skip
        surface = np.where(seen, surface, np.nan)
        centres_a = (np.arange(shape[0]) + 0.5) * spacing
        centres_u = (np.arange(shape[1]) + 0.5) * spacing
        half = EXTENSOMETERS["subset"]
        strains = []
        for fraction in EXTENSOMETERS["across"]:
            across = np.abs(centres_u - (u0 + fraction * (u1 - u0))) <= half
            ends = []
            for at in (a0 + EXTENSOMETERS["clear"], a1 - EXTENSOMETERS["clear"]):
                along = np.abs(centres_a - at) <= half
                square = surface[np.ix_(along, across)]
                ends.append(np.nanmean(square) if np.isfinite(square).any() else np.nan)
            strains.append((ends[1] - ends[0]) / gauge)
        strains = np.array(strains)
        reference = shape[0] * spacing / length
        lines[name] = strains / reference
        face[name] = float(force / section / np.nanmean(strains))
    return PlatenTest(axis, float(modulus), float(section), float(length), lines, face)


def _platen_labels(moved: np.ndarray, image, axis: int, seating: Seating, factor: int):
    """The voxels of a plate along the axis of a test (void 0, solid 1, platen 2), the
    platens bonded to the columns whose ends touch them (:class:`Seating`) and two coarse
    voxels clear of the others; and the length of the plate (voxels) between its ends."""
    h = PLATE_VOXEL
    n = moved.shape[0]
    has = moved.any(axis=0)
    first = np.where(has, np.argmax(moved, axis=0), -1)
    last = np.where(has, n - np.argmax(moved[::-1], axis=0), -1)
    origin = np.asarray(image.origin)
    other = 1 - axis
    touching = []
    for points in seating.contact:
        mask = np.zeros(moved.shape[1:], dtype=bool)
        iu = np.floor((points[:, 0] - origin[other]) / h).astype(int)
        iw = np.floor((points[:, 1] - origin[2]) / h).astype(int)
        ok = (iu >= 0) & (iu < mask.shape[0]) & (iw >= 0) & (iw < mask.shape[1])
        mask[iu[ok], iw[ok]] = True
        touching.append(mask & has)
    clear = 4 * factor
    free = (has & ~touching[0], has & ~touching[1])
    low = min(first[touching[0]].min(), first[free[0]].min() - clear)
    high = max(last[touching[1]].max(), last[free[1]].max() + clear)
    start = np.where(touching[0], first, low)
    stop = np.where(touching[1], last, high)
    shift = int(2 * factor - start.min())
    start, stop = start + shift, stop + shift
    size = -(-(int(stop.max()) + 2 * factor) // factor) * factor
    labels = np.zeros((size, *moved.shape[1:]), dtype=np.uint8)
    labels[shift : shift + n][moved] = 1
    index = np.arange(size)[:, None, None]
    labels[(index < start[None]) | (index >= stop[None])] = 2
    length = round(float(np.mean(last[has]) - np.mean(first[has])))
    return labels, length


__all__ = [
    "ARCHIVES",
    "AUTHORS_BOXES",
    "AUTHORS_MESH",
    "BOXES",
    "DOI",
    "EXTENSOMETERS",
    "FILES",
    "FLOW_STRESS",
    "LICENCE",
    "PAPER",
    "PATTERNS",
    "PLATES",
    "PLATE_GRID",
    "PLATE_VOXEL",
    "RECORD",
    "SCANS",
    "SCAN_ARCHIVES",
    "SCAN_VOXEL",
    "SECTION",
    "SOURCES",
    "SPECIMENS",
    "URL",
    "USER_AGENT",
    "VOXEL",
    "CompressionTest",
    "PlatenTest",
    "RangesRefused",
    "RemoteFile",
    "Seating",
    "bearing_plane",
    "compression_tests",
    "fetch",
    "fetch_scans",
    "homogenization",
    "nanoindentation",
    "plate",
    "plate_ends",
    "plate_frame",
    "platen_test",
    "quarters",
    "read_xlsx",
    "scan_grey",
    "scan_slice",
    "scan_thickness",
    "seat",
    "simulated_compression",
    "source",
    "volume",
]
