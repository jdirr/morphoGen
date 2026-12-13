"""The DVC Challenge 2.0 of Tong et al. (2026): its volumes on the NIST Public Data
Repository (doi:10.18434/mds2-4129), fetched at run time and checked against their SHA-256
sums, read from their archives, and the values of the paper's tables beside them.

The repository holds 37 datasets in zip archives of 9 MB to 44 GB (205 GB in all): XCT,
neutron, confocal and synthetic volumes, each with its TIFF stacks (one page per z slice),
the same volumes as MATLAB files, its ``metadata.json`` and ``data_summary.md``; and the
noise floors of the paper as computed by its authors (``noise_analyses/``: the displacement
fields of its local DVC, their means and deviations). They are never shipped with morphoGen:
:func:`fetch` downloads the archives asked for into a folder (those already there with the
right sum are kept), :func:`volumes` reads the TIFF stacks of an archive into voxel images
(arrays ``[x, y, z]``, the voxel sizes in µm of its metadata), :func:`noise_results` the
noise floors of the authors. The paper's analysis scripts (MATLAB and Python) are on the
same record behind a check of the server that refuses automated downloads; morphoGen does
not need them (:mod:`morphogen.imaging`).

:data:`TABLE` holds, for each dataset of the paper, what its tables give (Tables 2 to 15,
S1 and S2): the section, the modality, the bit depth, the shape, the voxel size (µm), the
lengths of the autocorrelation at ``1/e`` and 0.10 (voxels), the subset and the step of its
noise floor (voxels), the systematic bias (the pairs of repeated scans only), the noise
floor of each component (voxels) and the representative regions of the texture at the two
thresholds (Table S1, edges in voxels; None where the paper found none). The noise floors
printed ``< 0.001`` are kept as 0.001 and listed in :data:`BELOW`. The components are the
paper's: its MATLAB reads the TIFF pages as arrays of rows (y) then columns (x), so that its
``x`` and ``y`` are morphoGen's ``y`` and ``x`` (:func:`paper_axes`), as the noise floors of
its birch S2 and spruce show when computed again (theory notes §246).

Tong, Z., Zhang, Y., Andò, E., et al. (2026). Digital volume correlation challenge 2.0: a
comprehensive dataset for digital volume correlation benchmarking. NIST Public Data
Repository, doi:10.18434/mds2-4129.
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

#: The record of the data: a file of it is ``RECORD + path``
RECORD = "https://data.nist.gov/od/ds/ark:/88434/mds2-4129/"

#: The archives of the record: their path, size in bytes and SHA-256 sum
FILES = {
    "DVC1_S1": (
        "xct_data/DVC1_S1.zip",
        3489283877,
        "3d2dee2065496a1607875cd1dd915ab1d9ad2ec15fa68abfb6396de66e315eeb",
    ),
    "DVC1_S2": (
        "xct_data/DVC1_S2.zip",
        763835119,
        "7cd66ed5e2a124e25a67f10a3ef17c361061c7b8cba2234fb226815375735da6",
    ),
    "DVC1_S3": (
        "xct_data/DVC1_S3.zip",
        2901688962,
        "a877bad8613f0abefe511167efc4c506fb89c0fc6441819a1a4c47e0fd698678",
    ),
    "DVC1_S4": (
        "xct_data/DVC1_S4.zip",
        4640659173,
        "eb27408ebf13a292b1ba23cfdf94cb2e2b662d47af054cd7c3ef87c0a5248f35",
    ),
    "DVC1_S5a": (
        "xct_data/DVC1_S5a.zip",
        1175089022,
        "04605e9fe53ad5267aed972858bac73feda731f67510fe3d753504480f5ee85d",
    ),
    "DVC1_S5b": (
        "xct_data/DVC1_S5b.zip",
        1175088976,
        "921e04eba1af9e61c89ad48dbe30e79bd9c23e4c82d41d8677b8639d4129f1c8",
    ),
    "DVC1_S6": (
        "xct_data/DVC1_S6.zip",
        5165049427,
        "2292621cfbdd42e93f8cb5654802557d2ac0ae961792c3d2f1932ad2cfb195b7",
    ),
    "Landauer_Foam": (
        "xct_data/Landauer_Foam.zip",
        31147651580,
        "441385968f8fad13eba81998a1a47a915d1fde86d90c6f5c04da28db6875ab3a",
    ),
    "Sriram_Foam_S1": (
        "xct_data/Sriram_Foam_S1.zip",
        404236865,
        "ebf55f46027022a47e8e9352cb60027f9827a9b00cd930a42ae475c8dde0de0d",
    ),
    "Sriram_Foam_S2": (
        "xct_data/Sriram_Foam_S2.zip",
        554191474,
        "387fae9a5c3695583e2391c8df8a6046ff91cd204a59462363a456cf014401fc",
    ),
    "Sriram_Foam_S3": (
        "xct_data/Sriram_Foam_S3.zip",
        857982313,
        "a0a7cfae8b1e0d1e3e49f49ac513498a6d287ea9dbde8cc95d5d60050a237a55",
    ),
    "Chen_Balsa": (
        "synthetic_data/Chen_Balsa.zip",
        10424104,
        "34a89b05a58d3a917881a5f6cf41e5375c5f948188fc2889507aa01a6803d52a",
    ),
    "Chen_Birch_S1": (
        "synthetic_data/Chen_Birch_S1.zip",
        35228993,
        "ef493454cb82adc60aa285bd2008f99e59425042791f477a58eea49b4158c849",
    ),
    "Chen_Birch_S2": (
        "synthetic_data/Chen_Birch_S2.zip",
        8853624,
        "ec19909e4d247b95df26b83d14edce9f7bc73cb113dce96f55705e1c70b6c7d4",
    ),
    "Chen_Spruce": (
        "synthetic_data/Chen_Spruce.zip",
        26562755,
        "6be24fa13b5bc596e0c2970f5307c53123d6919b820a9dac2fb232c336968e9a",
    ),
    "SPAM_Sandstone": (
        "xct_data/SPAM_Sandstone.zip",
        1742273926,
        "abe40e8dfbfaeca53a0646ef9d89924a0a2298f032fa196d0e4758d724f9c10a",
    ),
    "SPAM_Soil": (
        "xct_data/SPAM_Soil.zip",
        8624907079,
        "13d94be191e15a5eb499196fa959fd6cde02623f30b485f7ace175aaa49bea8e",
    ),
    "SPAM_Concrete_S1": (
        "xct_data/SPAM_Concrete_S1.zip",
        70206661,
        "bd98bd01b2c1e192614a46decd958c8b261924d985ac08314f4dd1a383cfcab5",
    ),
    "SPAM_Sand_S1": (
        "xct_data/SPAM_Sand_S1.zip",
        783737835,
        "ccbb671e41315ae0c5161763e3afa9ddb36d274f42437e544d7da8a49181e562",
    ),
    "SPAM_Sand_S2": (
        "nct_data/SPAM_Sand_S2.zip",
        811230641,
        "432cac05b263baffcc08b2ad1a48faeea6ec08983cbfa9c50b7003ccab3dd0d1",
    ),
    "SPAM_Concrete_S2": (
        "xct_data/SPAM_Concrete_S2.zip",
        251871612,
        "6d482a190afdc96cc27b5459b477112e72f9edfb5651801a73f7c87eb45b726c",
    ),
    "SPAM_Concrete_S3": (
        "nct_data/SPAM_Concrete_S3.zip",
        259614219,
        "66168813e47d8a0babf9c15746ffc8827ac137fefd333597a8f9d57c0442a25c",
    ),
    "Kafka_Polymer_S1": (
        "xct_data/Kafka_Polymer_S1.zip",
        21900933568,
        "b1c1b125ee26ee9a2fcf0970b17a7b93c1623d725217b8ed9aef7463163e68b7",
    ),
    "Kafka_Polymer_S2": (
        "xct_data/Kafka_Polymer_S2.zip",
        7546786953,
        "dccba11845d862f7e6b843844fc20ee4b8daaf2a914a0cb05ea234e0077f6bd2",
    ),
    "Shaikeea_Polymer": (
        "xct_data/Shaikeea_Polymer.zip",
        43869434010,
        "78b946d83392947c71659f2d5449a3ad284401f87505a7afbecdb3191b6ea80c",
    ),
    "Patel_Beads": (
        "synthetic_data/Patel_Beads.zip",
        109868279,
        "46a5594050d8fbee7f17d298a466a48355c3596002ecc98d93e8c021e8dc573a",
    ),
    "Yang_Beads_S1": (
        "synthetic_data/Yang_Beads_S1.zip",
        627014854,
        "b8d7b494790f42d899535b15d245b20ccf6afd60763c1b4d0efe632ee774d42b",
    ),
    "Yang_Beads_S2": (
        "synthetic_data/Yang_Beads_S2.zip",
        1106703303,
        "dd05a382c3d1e1cf1c77041f6d4641d241b6d2a1d16f471717cc12c9c3a7fe0c",
    ),
    "Yang_Beads_S3": (
        "synthetic_data/Yang_Beads_S3.zip",
        630731495,
        "2da27f6c3af346d4e599d592f5e96be843eadd822423ed11e5e95893b4aa941b",
    ),
    "Franck_Polyacrylamide": (
        "optical_data/Franck_Polyacrylamide.zip",
        11575032299,
        "7731a107758ba663e80ffa52eb433d4699318e71c157d40358631f49d6d17745",
    ),
    "Yang_Hydrogel": (
        "optical_data/Yang_Hydrogel.zip",
        744187624,
        "3c0b3cecfa16033d27ad8fb1dc01780d7a21393011835d06df94cf9697ae6d6c",
    ),
    "Notbohm_Fibrous_S2": (
        "synthetic_data/Notbohm_Fibrous_S2.zip",
        133875923,
        "293a299714433f1f91c62816e4eb0a67e9c5877c9acdd22883fccc72c707c0b4",
    ),
    "Notbohm_Fibrous_S1": (
        "optical_data/Notbohm_Fibrous_S1.zip",
        1483787647,
        "8b02a4e6ae885bd64278c1c7fe0fb010ce00198f6c3fa1a63cf3fa16aed9f2cc",
    ),
    "Nguyen_LaminaCribrosa": (
        "optical_data/Nguyen_LaminaCribrosa.zip",
        6375376342,
        "cc997d0a8aae4d3967f3b20d0f8d0df22ddb66411b3ffcdb269be8379fd45f59",
    ),
    "Fu_Shrimp_S1": (
        "optical_data/Fu_Shrimp_S1.zip",
        25502012818,
        "906f4ff6d1d1c751ae1379bdfe33771dc783ab99b26084baf0f75073fa138d48",
    ),
    "Fu_Shrimp_S2": (
        "optical_data/Fu_Shrimp_S2.zip",
        15119899399,
        "aa4446705cedd7a0f6594308c8376a782133769bb423b10b15ff497d761e118c",
    ),
    "Fu_Jellyfish": (
        "optical_data/Fu_Jellyfish.zip",
        2900691759,
        "b82983547370539866f273ec948d62e7e16daca2e76ef77a6e684f8e1e79c8fe",
    ),
    "noise_xct": (
        "noise_analyses/xct_data.zip",
        5071400,
        "b4ad6d86cf48006a46403643e7cd9ef5fe9bf079eab345aa2d4eea3bcf75048b",
    ),
    "noise_nct": (
        "noise_analyses/nct_data.zip",
        55584,
        "7015adad2dd0a61d049af2ed97aa75814dacf346cc15de5b6998e3073822b102",
    ),
    "noise_optical": (
        "noise_analyses/optical_data.zip",
        3894546,
        "c43f73ffb12e15bc9fdf5a823da2d099d7ce99c5748a492094f8cdb8b9a132fc",
    ),
    "noise_synthetic": (
        "noise_analyses/synthetic_data.zip",
        668402,
        "251e82b4690be2d9a5e0c1b71865d8cc385cb656415f62757f3a8cac07fa36cf",
    ),
}


def _row(
    *,
    section,
    modality,
    bits,
    shape,
    voxel,
    feature,
    mesoscale,
    subset,
    step,
    noise_floor,
    rve,
    bias=None,
) -> dict:
    return {
        "section": section,
        "modality": modality,
        "bits": bits,
        "shape": shape,
        "voxel": voxel,
        "feature": feature,
        "mesoscale": mesoscale,
        "subset": subset,
        "step": step,
        "bias": bias,
        "noise_floor": noise_floor,
        "rve": rve,
    }


#: The values of the paper's tables for each dataset (see the module; voxels in µm, None
#: where the paper gives none)
TABLE = {
    "DVC1_S1": _row(
        section="3.1.1",
        modality="XCT",
        bits=16,
        shape=(350, 300, 504),
        voxel=17.86,
        feature=1.4,
        mesoscale=3.4,
        subset=17,
        step=30,
        noise_floor=(0.013, 0.012, 0.013),
        rve=(20, 20),
        bias=(0.009, 0.048, -0.001),
    ),
    "DVC1_S2": _row(
        section="3.1.1",
        modality="XCT",
        bits=8,
        shape=(404, 385, 666),
        voxel=12.74,
        feature=1.9,
        mesoscale=3.0,
        subset=17,
        step=15,
        noise_floor=(0.029, 0.030, 0.027),
        rve=(34, 20),
        bias=(-1.196, 0.168, -0.290),
    ),
    "DVC1_S3": _row(
        section="3.1.1",
        modality="XCT",
        bits=8,
        shape=(724, 716, 996),
        voxel=7.02,
        feature=2.5,
        mesoscale=4.3,
        subset=25,
        step=60,
        noise_floor=(0.022, 0.116, 0.020),
        rve=(50, 20),
        bias=(13.670, 10.540, -0.866),
    ),
    "DVC1_S4": _row(
        section="3.1.1",
        modality="XCT",
        bits=8,
        shape=(500, 500, 856),
        voxel=10.0,
        feature=2.2,
        mesoscale=4.2,
        subset=25,
        step=12,
        noise_floor=(0.021, 0.020, 0.019),
        rve=(20, 20),
        bias=(-0.039, 0.056, -0.048),
    ),
    "DVC1_S5a": _row(
        section="3.1.1",
        modality="XCT",
        bits=16,
        shape=(350, 350, 512),
        voxel=9.2,
        feature=1.6,
        mesoscale=2.7,
        subset=17,
        step=16,
        noise_floor=(0.022, 0.020, 0.019),
        rve=(20, 20),
        bias=(-0.062, -0.022, 0.020),
    ),
    "DVC1_S5b": _row(
        section="3.1.1",
        modality="XCT",
        bits=16,
        shape=(350, 350, 512),
        voxel=15.04,
        feature=1.6,
        mesoscale=2.7,
        subset=17,
        step=32,
        noise_floor=(0.023, 0.023, 0.020),
        rve=(20, 20),
        bias=(-0.064, -0.023, 0.012),
    ),
    "DVC1_S6": _row(
        section="3.1.1",
        modality="XCT",
        bits=16,
        shape=(485, 530, 769),
        voxel=10.2,
        feature=1.8,
        mesoscale=3.3,
        subset=17,
        step=16,
        noise_floor=(0.038, 0.032, 0.029),
        rve=(60, 40),
        bias=(5.722, 2.118, -0.234),
    ),
    "Landauer_Foam": _row(
        section="3.1.2",
        modality="XCT",
        bits=16,
        shape=(987, 1009, 1856),
        voxel=4.0,
        feature=2.3,
        mesoscale=5.0,
        subset=65,
        step=20,
        noise_floor=(0.001, 0.001, 0.001),
        rve=(40, 40),
    ),
    "Sriram_Foam_S1": _row(
        section="3.1.3",
        modality="XCT",
        bits=8,
        shape=(607, 667, 600),
        voxel=24.0,
        feature=16.7,
        mesoscale=34.8,
        subset=151,
        step=40,
        noise_floor=(0.006, 0.008, 0.006),
        rve=(110, 80),
    ),
    "Sriram_Foam_S2": _row(
        section="3.1.3",
        modality="XCT",
        bits=8,
        shape=(571, 557, 600),
        voxel=24.0,
        feature=13.4,
        mesoscale=29.6,
        subset=151,
        step=40,
        noise_floor=(0.007, 0.007, 0.007),
        rve=(110, 80),
    ),
    "Sriram_Foam_S3": _row(
        section="3.1.3",
        modality="XCT",
        bits=8,
        shape=(578, 610, 600),
        voxel=24.0,
        feature=15.1,
        mesoscale=32.9,
        subset=151,
        step=40,
        noise_floor=(0.012, 0.007, 0.006),
        rve=(200, 140),
    ),
    "Chen_Balsa": _row(
        section="3.1.4",
        modality="synthetic",
        bits=8,
        shape=(512, 512, 512),
        voxel=0.24,
        feature=20.2,
        mesoscale=42.5,
        subset=181,
        step=30,
        noise_floor=(0.007, 0.007, 0.007),
        rve=(240, 160),
    ),
    "Chen_Birch_S1": _row(
        section="3.1.4",
        modality="synthetic",
        bits=8,
        shape=(512, 512, 512),
        voxel=0.51,
        feature=9.9,
        mesoscale=15.1,
        subset=81,
        step=80,
        noise_floor=(0.005, 0.004, 0.005),
        rve=(70, 40),
    ),
    "Chen_Birch_S2": _row(
        section="3.1.4",
        modality="synthetic",
        bits=8,
        shape=(384, 384, 384),
        voxel=0.51,
        feature=3.1,
        mesoscale=5.3,
        subset=61,
        step=60,
        noise_floor=(0.001, 0.001, 0.001),
        rve=(70, 40),
    ),
    "Chen_Spruce": _row(
        section="3.1.4",
        modality="synthetic",
        bits=8,
        shape=(512, 512, 512),
        voxel=0.48,
        feature=11.9,
        mesoscale=22.1,
        subset=121,
        step=60,
        noise_floor=(0.001, 0.001, 0.003),
        rve=(200, 80),
    ),
    "SPAM_Sandstone": _row(
        section="3.1.5",
        modality="XCT",
        bits=16,
        shape=(551, 551, 760),
        voxel=30.0,
        feature=1.3,
        mesoscale=4.1,
        subset=25,
        step=12,
        noise_floor=(0.021, 0.019, 0.017),
        rve=(20, 34),
    ),
    "SPAM_Soil": _row(
        section="3.1.5",
        modality="XCT",
        bits=16,
        shape=(500, 500, 800),
        voxel=15.5,
        feature=5.5,
        mesoscale=10.0,
        subset=65,
        step=16,
        noise_floor=(0.027, 0.025, 0.009),
        rve=(54, 40),
    ),
    "SPAM_Concrete_S1": _row(
        section="3.1.5",
        modality="XCT",
        bits=16,
        shape=(250, 250, 400),
        voxel=13.0,
        feature=7.0,
        mesoscale=17.7,
        subset=65,
        step=64,
        noise_floor=(0.022, 0.021, 0.019),
        rve=(40, 40),
    ),
    "SPAM_Sand_S1": _row(
        section="3.1.5",
        modality="XCT",
        bits=16,
        shape=(550, 550, 610),
        voxel=22.8,
        feature=3.6,
        mesoscale=8.1,
        subset=65,
        step=64,
        noise_floor=(0.016, 0.024, 0.031),
        rve=(100, 60),
    ),
    "SPAM_Sand_S2": _row(
        section="3.1.5",
        modality="NCT",
        bits=16,
        shape=(550, 550, 610),
        voxel=21.7,
        feature=4.9,
        mesoscale=9.3,
        subset=65,
        step=64,
        noise_floor=(0.004, 0.005, 0.004),
        rve=(140, 40),
    ),
    "SPAM_Concrete_S2": _row(
        section="3.1.5",
        modality="XCT",
        bits=16,
        shape=(400, 400, 375),
        voxel=52.2,
        feature=6.2,
        mesoscale=35.6,
        subset=65,
        step=64,
        noise_floor=(0.058, 0.031, 0.064),
        rve=(14, None),
    ),
    "SPAM_Concrete_S3": _row(
        section="3.1.5",
        modality="NCT",
        bits=16,
        shape=(400, 400, 375),
        voxel=48.5,
        feature=4.6,
        mesoscale=9.7,
        subset=65,
        step=64,
        noise_floor=(0.027, 0.031, 0.010),
        rve=(74, 74),
    ),
    "Kafka_Polymer_S1": _row(
        section="3.1.6",
        modality="XCT",
        bits=16,
        shape=(1024, 1004, 1016),
        voxel=9.0,
        feature=9.5,
        mesoscale=25.0,
        subset=121,
        step=120,
        noise_floor=(0.024, 0.021, 0.064),
        rve=(120, 80),
    ),
    "Kafka_Polymer_S2": _row(
        section="3.1.6",
        modality="XCT",
        bits=16,
        shape=(1024, 1004, 1016),
        voxel=8.25,
        feature=4.0,
        mesoscale=17.2,
        subset=121,
        step=120,
        noise_floor=(0.059, 0.081, 0.136),
        rve=(100, 80),
    ),
    "Shaikeea_Polymer": _row(
        section="3.1.7",
        modality="XCT",
        bits=8,
        shape=(1470, 1379, 2000),
        voxel=40.0,
        feature=11.3,
        mesoscale=19.2,
        subset=65,
        step=64,
        noise_floor=(0.010, 0.016, 0.015),
        rve=(None, 70),
    ),
    "Patel_Beads": _row(
        section="3.2.1",
        modality="synthetic",
        bits=8,
        shape=(512, 512, 192),
        voxel=None,
        feature=2.2,
        mesoscale=3.4,
        subset=41,
        step=20,
        noise_floor=(0.004, 0.005, 0.005),
        rve=(20, 20),
    ),
    "Yang_Beads_S1": _row(
        section="3.2.1",
        modality="synthetic",
        bits=8,
        shape=(512, 512, 192),
        voxel=None,
        feature=2.4,
        mesoscale=3.9,
        subset=31,
        step=60,
        noise_floor=(0.002, 0.002, 0.002),
        rve=(18, 12),
    ),
    "Yang_Beads_S2": _row(
        section="3.2.1",
        modality="synthetic",
        bits=8,
        shape=(512, 512, 192),
        voxel=None,
        feature=2.4,
        mesoscale=3.9,
        subset=31,
        step=60,
        noise_floor=(0.002, 0.002, 0.002),
        rve=(18, 18),
    ),
    "Yang_Beads_S3": _row(
        section="3.2.1",
        modality="synthetic",
        bits=8,
        shape=(512, 512, 192),
        voxel=None,
        feature=2.4,
        mesoscale=3.9,
        subset=31,
        step=60,
        noise_floor=(0.002, 0.002, 0.002),
        rve=(12, 12),
    ),
    "Franck_Polyacrylamide": _row(
        section="3.2.2",
        modality="confocal",
        bits=16,
        shape=(1024, 1024, 126),
        voxel=(0.2, 0.2, 1.075),
        feature=1.7,
        mesoscale=8.0,
        subset=31,
        step=10,
        noise_floor=(0.007, 0.007, 0.007),
        rve=(16, None),
    ),
    "Yang_Hydrogel": _row(
        section="3.2.3",
        modality="confocal",
        bits=8,
        shape=(1024, 1024, 306),
        voxel=(0.42, 0.42, 0.425),
        feature=1.9,
        mesoscale=3.9,
        subset=51,
        step=20,
        noise_floor=(0.007, 0.007, 0.021),
        rve=(12, 6),
    ),
    "Notbohm_Fibrous_S2": _row(
        section="3.2.4",
        modality="synthetic",
        bits=16,
        shape=(383, 383, 133),
        voxel=(0.325, 0.325, 0.75),
        feature=2.9,
        mesoscale=29.0,
        subset=25,
        step=12,
        noise_floor=(0.008, 0.007, 0.005),
        rve=(20, None),
    ),
    "Notbohm_Fibrous_S1": _row(
        section="3.2.5",
        modality="confocal",
        bits=16,
        shape=(1100, 1100, 101),
        voxel=(0.325, 0.325, 0.5),
        feature=7.8,
        mesoscale=36.6,
        subset=(65, 65, 17),
        step=10,
        noise_floor=(0.016, 0.018, 0.084),
        rve=(120, 100),
    ),
    "Nguyen_LaminaCribrosa": _row(
        section="3.2.6",
        modality="SHG",
        bits=8,
        shape=(947, 947, 52),
        voxel=(2.55, 2.55, 3.0),
        feature=11.4,
        mesoscale=24.6,
        subset=(41, 41, 11),
        step=10,
        noise_floor=(0.136, 0.233, 0.508),
        rve=(94, 70),
        bias=(0.107, -0.179, -0.051),
    ),
    "Fu_Shrimp_S1": _row(
        section="3.3.1",
        modality="scanning PIV",
        bits=16,
        shape=(1024, 1024, 757),
        voxel=40.0,
        feature=1.3,
        mesoscale=3.2,
        subset=65,
        step=16,
        noise_floor=(0.012, 0.014, 0.109),
        rve=(20, 20),
    ),
    "Fu_Shrimp_S2": _row(
        section="3.3.1",
        modality="scanning PIV",
        bits=16,
        shape=(1024, 1024, 757),
        voxel=40.0,
        feature=1.1,
        mesoscale=2.8,
        subset=65,
        step=32,
        noise_floor=(0.017, 0.020, 0.123),
        rve=(30, 30),
    ),
    "Fu_Jellyfish": _row(
        section="3.3.1",
        modality="scanning PIV",
        bits=16,
        shape=(1024, 1024, 491),
        voxel=(105.0, 105.0, 97.0),
        feature=0.8,
        mesoscale=1.6,
        subset=41,
        step=20,
        noise_floor=(0.045, 0.045, 0.157),
        rve=(20, 20),
    ),
}

#: The noise floors printed ``< 0.001``: (dataset, component)
BELOW = {
    ("Landauer_Foam", 1),
    ("Landauer_Foam", 2),
    ("Chen_Birch_S2", 0),
    ("Chen_Birch_S2", 2),
    ("Chen_Spruce", 0),
}


def paper_axes(vector) -> np.ndarray:
    """A vector (or rows of vectors) of morphoGen's components x, y, z in the paper's order:
    its x is morphoGen's y and its y morphoGen's x."""
    v = np.asarray(vector, dtype=float)
    return v[..., [1, 0, 2]]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(names, directory, *, timeout: float = 600.0, largest: float = 2e9) -> dict[str, Path]:
    """Download the archives ``names`` (keys of :data:`FILES`) into ``directory``, each checked
    against its SHA-256 sum (those already there with the right sum are kept); their paths by
    name. Archives larger than ``largest`` bytes are refused unless it is raised."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    names = [names] if isinstance(names, str) else list(names)
    out = {}
    for name in names:
        if name not in FILES:
            raise ValueError(f"{name}: not a dataset of the record ({', '.join(FILES)})")
        file, size, sha = FILES[name]
        if size > largest:
            raise ValueError(f"{name}: {size / 1e9:.1f} GB; raise 'largest' to fetch it")
        path = folder / Path(file).name
        if not (path.is_file() and _sha256(path) == sha):
            tmp = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(RECORD + file, timeout=timeout) as response:
                with open(tmp, "wb") as handle:
                    for block in iter(lambda: response.read(1 << 22), b""):
                        handle.write(block)
            tmp.replace(path)
            if _sha256(path) != sha:
                path.unlink()
                raise OSError(
                    f"{file}: its SHA-256 sum is not that of the record (a page of "
                    "the server in its place?)"
                )
        out[name] = path
    return out


def _metadata(archive: zipfile.ZipFile) -> dict:
    for member in archive.namelist():
        if member.endswith("metadata.json"):
            return json.loads(archive.read(member).decode("utf-8"))
    return {}


def volumes(path, *, names=None) -> dict:
    """The volumes of an archive of the record, by the name of their TIFF file (``names``:
    those only): voxel images of the grey levels as stored (8 or 16 bits), arrays ``[x, y,
    z]`` from the pages ``(z, y, x)``, their voxels of the sizes of the metadata (µm; 1 when
    it gives none). Needs the optional ``tifffile``."""
    from morphogen.image import VoxelImage
    from morphogen.io.tiff import _tifffile

    tifffile = _tifffile()
    with zipfile.ZipFile(path) as archive:
        meta = _metadata(archive)
        voxel = meta.get("voxel_size_um") or (1.0, 1.0, 1.0)
        out = {}
        for member in sorted(archive.namelist()):
            if not member.lower().endswith((".tif", ".tiff")):
                continue
            stem = Path(member).stem
            if names is not None and stem not in names:
                continue
            stack = tifffile.imread(io.BytesIO(archive.read(member)))
            if stack.ndim != 3:
                raise ValueError(f"{member}: a stack of pages, not {stack.shape}")
            data = np.ascontiguousarray(stack.transpose(2, 1, 0))
            out[stem] = VoxelImage(
                data,
                spacing=tuple(float(v) for v in voxel),
                name="grey",
                metadata={"dataset": meta.get("dataset_name", ""), "file": member},
            )
    return out


def noise_results(path) -> dict:
    """The noise floors computed by the authors (an archive of ``noise_analyses/``): for each
    of its results, by ``dataset/file``, the subset and step of its DVC, the number of its
    points, the means and the standard deviations of the three components (voxels, in the
    paper's axes)."""
    from scipy import io as sio

    out = {}
    with zipfile.ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            if not member.endswith(".mat"):
                continue
            m = sio.loadmat(
                io.BytesIO(archive.read(member)), squeeze_me=True, struct_as_record=False
            )
            para = m["DVCpara"]
            parts = Path(member).parts
            key = "/".join(parts[-2:])
            out[key] = {
                "subset": [int(2 * (int(w) // 2) + 1) for w in np.atleast_1d(para.winsize)],
                "step": [int(s) for s in np.atleast_1d(para.winstepsize)],
                "points": int(np.asarray(m["ResultDisp"].U).size // 3),
                "mean": [float(m[f"mean_u{c}"]) for c in "xyz"],
                "std": [float(m[f"std_u{c}"]) for c in "xyz"],
            }
    return out
