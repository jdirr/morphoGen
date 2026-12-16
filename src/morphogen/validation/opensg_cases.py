"""OpenSG's test suite as a benchmark of morphoGen: the structure genomes of solid elements
of OpenSG's tests (https://github.com/wenbinyugroup/OpenSG, Apache-2.0) with the reference
values stored beside them, fetched at run time, solved by morphoGen's own solvers and
compared; and a cross-check of morphoGen against OpenSG itself on a cell that morphoGen
writes (theory notes §307).

**The record.** OpenSG's repository, read at the commit :data:`COMMIT`, keeps in
``tests/solid`` a manifest (``manifest.json``: each case, its SG file, its reference files
and the blocks of them that its tests compare, with their signs and the parts of the law
they cover) and the files of 36 cases. morphoGen ships none of them: :func:`fetch`
downloads the manifest and the files of the cases asked for from
``raw.githubusercontent.com``, each checked against its SHA-256 sum (:data:`MANIFEST`,
:data:`FILES`; those already there with the right sum are kept). The reference values are
those of OpenSG's test suite, printed with eight significant digits.

**morphoGen's problems** (:func:`solve`), from the SG read by :mod:`morphogen.io.opensg`, in
OpenSG's axes and orders:

* a solid (``n_model: 3``): the periodic stiffness, thermal expansion and conductivity of
  :func:`~morphogen.homogenization.apparent.make_problem` on the sample of
  :meth:`~morphogen.io.opensg.StructureGenome.to_morphogen` (the tetrahedra of a 3-D SG,
  the triangles of a 2-D SG by the finite elements of the plane, a strip of triangles for a
  1-D SG, the voxels of a regular grid of quadrilaterals or hexahedra; the other
  quadrilaterals cut into triangles);
* a plate (``n_model: 2``): a 1-D SG by the classical theory of laminates
  (:class:`~morphogen.laminates.Laminate`, its stiffness moved to OpenSG's reference plane,
  ``y3 = 0``), a 2-D SG by :func:`~morphogen.homogenization.plates.plate_stiffness` on its
  triangles extruded by one layer of 4-node tetrahedra
  (:meth:`~morphogen.io.opensg.StructureGenome.plate_cell`), a 3-D SG on its tetrahedra,
  the reference plane ``z = 0``. The references of the plates of Reissner and Mindlin hold
  their classical part ``A, B, D`` only; their shear stiffness is compared with OpenSG's in
  :func:`cross_check` (another theory: see below);
* a beam (``n_model: 1``): the stiffness of Euler and Bernoulli (4 x 4) or of Timoshenko
  (6 x 6) and the thermal resultants of :mod:`morphogen.homogenization.beam_sections` about
  OpenSG's reference axis (``x2 = x3 = 0``), a 2-D SG by
  :func:`~morphogen.homogenization.beam_sections.section_stiffness` on its triangles (the
  quadrilaterals cut), a 3-D SG by
  :func:`~morphogen.homogenization.beam_sections.beam_stiffness` on its tetrahedra, periodic
  along ``x1`` (a segment without periodic ends is not solved); :func:`beam_case` gives
  their meshes, materials, axis and references for another beam solver.

**The comparison** (:func:`compare`): for each block of the references, OpenSG's own
measure (its tests pass below ``1e-6``), ``max |a_ij - b_ij| / sqrt(b_ii b_jj)`` for a square
matrix of positive diagonal, ``max |a_i - b_i| / max |b_i|`` otherwise (``scaled``), and the
largest relative difference of the entries larger than ``1e-6`` of that scale
(``relative``). :data:`DIFFERENCES` explains each case where the two differ.

**The cross-check** (:func:`cross_check`, as :mod:`morphogen.validation.notched_bar` checks
Code_Aster): a cell of a plate (:func:`cross_check_cell`: two skins of orthotropic plies
turned by +30 and -60 degrees about ``z`` over a core of two isotropic phases, 10-node
tetrahedra, with expansions, conductivities and densities) written by
:func:`~morphogen.io.opensg.write_opensg` as the SG of a Reissner-Mindlin plate and of a
solid, and a section of a fibre composite (6-node triangles, the fibre's crystal turned out
of the plane) as a 2-D solid SG and as the section of a beam (of Euler and Bernoulli, and of
Timoshenko), run by OpenSG when it is installed: the same discrete problems, morphoGen's
``A, B, D``, thermal resultants, stiffness, expansion, conductivity, the stiffness, thermal
resultants and mass of the beam against OpenSG's. The transverse shear stiffness of the
plate is morphoGen's of the bending-gradient theory of Lebee and Sab (its Reissner-Mindlin
part), OpenSG's the least-squares fit of Yu's variational-asymptotic plate: two theories,
compared as such; that of the beam is the same in both (theory notes §305).
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen.io.opensg import (
    IDENTITY,
    StructureGenome,
    moved_stiffness,
    read_blocks,
    read_opensg,
)

#: The commit of OpenSG whose test suite is read.
COMMIT = "61a9dacdd54354df651b789bb42ce9a0c68ec3ee"
_RAW = f"https://raw.githubusercontent.com/wenbinyugroup/OpenSG/{COMMIT}/tests/solid/"
#: The manifest of the cases: its path in ``tests/solid``, its size and SHA-256 sum
MANIFEST = ("manifest.json", 40051,
            "f7252c53864aaaa0eb5da6dba4210bff86b120deacbb5fc774653f242951e81b")  # fmt: skip
#: The SHA-256 sums of the files of each case: its SG, then its reference files in the order
#: of the manifest
FILES = {
    "beam_prism_quad4_r0": ("3150914286cc2e6d1b1061d7cf2173613ed49b054ace5881e29e7f10f666f414",
                            "f71be38958f3070f869615e6bd120bbbbaba4bcf388908b97420c24c10473505"),
    "beam_isorect_quad9_r1": ("38b6fd1ca33b016554d409e6b7838902d8cd3f023129947fd57f5f91f4fb3575",
                              "e67124efc67df5928cdecdb920b3c885a43199840fab49f10e38944e8c9f5156"),
    "beam_rhc_tri3_r1": ("66374cf6e4756ade003dbf5fd2cd19022b7eb21b3d46bc6b9c9290c9f519beb5",
                         "3684630a4412afe5c1729d6b871dd0071c039edc00c2e1ef85ec00d8ec7f2585"),
    "beam_prism_hex8_periodic": (
        "4291755e17d149568f3d3d9c41301e3c7f684f1179817482cd2492e7242050dd",
        "e11bee2291755b9e158f02f098e04ca07cfb7209b5684d7d2dcee96976f7e10e"),
    "seg_taper_bar_urc_segment12": (
        "a0c72cb9c7d641f86224f7a3c13fe3a6aa8ed47459e45837f664fc9a6da053b0",
        "4c83c28e15c69e944d74c33b4a9e14b80000ec1e31da0b745c5facb32fe46c60"),
    "plate_layup_line5_r0": ("339a5edb86c312db863227800f0f5f9f765bbb289f7e05d15c962ca468b87f48",
                             "17539a647830cb3e456c6cb05f566e097a49134340e82f4d719eeffbb1b533c6"),
    "plate_layup_line5_r1": ("903a02ce7ab639103cab3f9727663aa9c2ff1fe26d84e1ddfdec36e2c4cc2b0a",
                             "17539a647830cb3e456c6cb05f566e097a49134340e82f4d719eeffbb1b533c6"),
    "plate_rhc_tri3_r1": ("ef4a89ab7034b9595e4e5f23590b8df7850288081cc194986ee59a2392ea3f04",
                          "cd3ccd2b29d29f14541a1429ed5952be08da9fe0a6e9bda462be3abedd141cdd"),
    "plate_rhc_tri3_r0": ("126ac74cf6fa8b157c1b6501c58a6201080aa9bc63bf75d0dc80f6d6363e1ac4",
                          "cd3ccd2b29d29f14541a1429ed5952be08da9fe0a6e9bda462be3abedd141cdd"),
    "plate_cube_tet10_r1": ("73df30af106ac4e0263e3366387e0f2e97f238a7d351f37e61e16dc739c22ae6",
                            "b1502fdf09a26df9411bc321a5440455e22f28b3c848127eba46c30f613debc0"),
    "solid_udcomp_frames_tri3": (
        "c722fa0b415fd75a7339af4ff468af1d4d3735fb08964c1689385096fbdb5e2d",
        "e725bd120efececf35e47eaca813dbb34320b1150d6b8b12a06d4451d1c5b9b7"),
    "solid_cube_bilayer_tet10": (
        "a0225c0e35778949eac6af1012972658da7fdd213fbc8c4a6d56dcb55390e007",
        "851dd82047c3b17f39db65c462e7c6b8303e0de4dbe71272081307214dc23e2a"),
    "solid_cube_bilayer_tet10_large": (
        "2ceffb1ede6ceeefc4235ffafb2024c6b1f9d6db7edeb8ec29b8b3ff0b8866bc",
        "5e4c8ac382726146daed22ba2da23dfed80e440e9594d74405a49d35a399fb0c"),
    "thermal_solid_qi_laminate_line2": (
        "7057f1cfdea87f92095c315d15e0e53cf4e455d3da8ba3c7fb1d810a3ab9c78a",
        "51f9465d88714eaf073bbcda9776d1ff0ef6a93effeaaab1333b074052bcadf0"),
    "thermal_solid_two_phase_quad4": (
        "7c1b1ea511f906a0661d9766dbfbf1ab3477de4c49371c6d4eadcb8c6896cf48",
        "4138fe32683028f05f1d853759ea5c0f9fce7483cecea6b29d8d59dc1b689d56"),
    "thermal_solid_two_phase_hex8": (
        "ff36941fe604317796ff189a8d7b25f79481aeecd82127f9dd8399504531cdc5",
        "3e165eba3a75e2c2ca47e54485688e63bee30e3bc3e8e1cbd9e59513f66164df"),
    "thermal_plate_bimetal_kl": (
        "ab18acce0af02e99575368c32ddc4f982fef5bca57e5ba3772b3a8dcaba51865",
        "afe527669e736d08f18553df09c469cb0ba7d6c05524c32cfd083e5484eca827"),
    "thermal_plate_sandwich_rm": (
        "d6d8403edc634c2cec9a95808fbf26ccbffcfc806efe2dd3b73b070dbb2b348b",
        "c3826308f4916621ee5e45b4fb09d8e1d49116ee1bf39d5df2aa7b9a11c38bc5"),
    "thermal_beam_two_material_eb": (
        "c11f7cdad74287a700fc2c743fa37e440aa193ae0c1ba04237dda9c3a9e108e7",
        "d6440f535ffafd8f6727f4d87cf0dfda195580df90c7f556d32b0ffd697539a1"),
    "thermal_beam_box_spar_timo": (
        "79788e4b53bf62cb2030bf44ade54c8f13e33f8ba5d72792e141b561bd6ee5f6",
        "18a9630ac389d3751d95c237ddc827779d7bdc23cd675a8641144d5bda29efd9"),
    "thermal_plate_crossply_unsym_kl": (
        "eb3eefbc98a85824de760a1b1f07b883100f0f2e95638a7aea7d97b59b6eae04",
        "9329d76949a2d4e750d625eca90cc025a934a46dd7afbbeb1e5111c83d486cc6"),
    "thermal_solid_ud_frames_tri3": (
        "0e2932953caa6ccfab13a6e13769705bb2dff16700ebf6c2d789e5f649e36680",
        "a5d541b4c57abf7f9df4f3b93aab1a9804cce2079996d02f0040068a6db8d27d"),
    "cond_two_layer_line2": ("a049f48f42be291170174efb9dd4913a9bbac56668ec5310babdf692dc522847",
                             "7f140aba97f9f27d9d06ff7710355ba303c6688efe3d1222c8f3b1b1f5bed66f"),
    "cond_square_pack_quad4": ("282811809da00a40bdf6facad561d6f96717a7fc9864456e246e3c6034bff070",
                               "751822d469d0ca73d5efb401019c7884dc3c5fbf071a2fe5b35e79573b948585"),
    "cond_two_phase_tri6": ("069d3b62d3eb3602ab7b8f967ddf2a835afbe24c3df6c2a8951fb950e7b09906",
                            "5cd289256eaf4ce68a506dbcb20ce3f39522ce875611f8a220ec454dc237e5e9"),
    "cond_two_phase_tet10": ("bd87c91d84cb76602673d0f7b9907529d529582d8328317ecbc6980f8f400037",
                             "3d00c6e7d1604df9086918bbb00952ed7b8a5f1c458d3408a9d4a34a1f19271b"),
    "cond_yarn_frames_tri3": ("3a15e77c816fb418c5f6b3d41fa9d46bf80a504672736fbb21785bd254fdf809",
                              "0c4e89e48b6671116ca47e05060a1bb16eac331590ba3e87e4587706ac78b3e7"),
    "cond_two_phase_tet4": ("b7829ff79968766652ee22182f449293d200bf82de0ce2526fb156388e991c72",
                            "fbd36ffa0e720ea34d6abaaf740cdf44c480894c7dfb2640a7f68e26a6907845"),
    "cond_frames_hex8_k_only": (
        "9260169a691bd993a14a6aea705b77f633cfc628bfef26450c1d99c16971f30c",
        "de93045270bbbd57bd2dfd6d6f047ff45ff303dcee5fbd054ef7fa7d262d13f8"),
    "cond_elastic_frames_hex8": (
        "3eba947f9c71f86892508caa0d39bd2d807455e4450a8abf820c0f6e35afbb46",
        "de93045270bbbd57bd2dfd6d6f047ff45ff303dcee5fbd054ef7fa7d262d13f8",
        "e87c23ec8d261fe62017e42689217eb1d9bdb297c2faba131f9af2a7527891c9"),
    "beam_void_quad4_2d": ("a3a85aa5339183ff5b1d4ec6b5d24c5d5d92b6529c62db462b45d6bd931dc60f",
                           "236745a529209f7b6e86bc871cb7c5ff2b20f7d76b1661c89c1c0a475f0846ee"),
    "plate_void_quad4_2d": ("b765350ec347d148b7e29ab9ff38067734c7e02ce0bc87fd9f8d212e710c8df0",
                            "512095dec8c783d97b7650c7c2efe3905733b9003d03b6bc880758a2a5df201b"),
    "thermal_void_quad4_2d": ("2d8446becfb1ca74e04e14f4996e72b6edc306adbfa2359b79c4c6be83034df5",
                              "d33298d10b4a824b2231d70f7512b0be4dc5da757a9654ac372a6bfa25e15d57"),
    "cond_void_line2_1d": ("4d2ebdb904d52753407c7c2efdb56ebbe3a1c437892cf40cc5ec39b6c33fb9b6",
                           "847b042fca8ad739261e5a91cea9d40ab226e7a90f659bfd7d94753de3338475"),
    "cond_void_quad4_2d": ("7fdee3c41e5b107d3876c31b23b07c63ec081c1321486f3758101019e3d2b08c",
                           "91ce42f4f53cd8054221841fcf187efb81da639cfd17d737bfc07af0ea702a51"),
    "cond_void_hex8_3d": ("251fba228efe179f90192afce809284ea24cecfd4dd5a0d243ea233d61ef9227",
                          "3a9210c782d61c064143c205d2bb176ad503ba1b0561703a92e34bffb3f3c8d4"),
}  # fmt: skip
#: The beam cases (their SGs of a beam, ``n_model: 1``), for :func:`beam_case`
BEAMS = ("beam_prism_quad4_r0", "beam_isorect_quad9_r1", "beam_rhc_tri3_r1",
         "beam_prism_hex8_periodic", "beam_void_quad4_2d", "thermal_beam_two_material_eb",
         "thermal_beam_box_spar_timo", "seg_taper_bar_urc_segment12")  # fmt: skip
#: The large cases (a 2.8 MB SG of a cube of 16 divisions; a 14 MB tapered segment)
SLOW = ("solid_cube_bilayer_tet10_large", "seg_taper_bar_urc_segment12")
#: The cases that :func:`compare_cases` solves by default: all but the slow
CASES = tuple(c for c in FILES if c not in SLOW)
#: OpenSG's tolerance of its tests (the scaled difference)
TOLERANCE = 1e-6
#: Why morphoGen and the references differ where they do (measured, theory notes §307)
DIFFERENCES = {
    "plate_rhc_tri3_r0": (
        "the plate cell of 4-node tetrahedra interpolates the displacements of the unit "
        "curvatures (quadratic) at its nodes, OpenSG applies the curvatures at the "
        "integration points: A agrees to the printed digits, D is 6e-5 to 1.2e-4 higher (on "
        "10-node tetrahedra, whose space holds the quadratic displacements and more, D is "
        "0.2 to 0.3 % lower: the discretization error of the 3-node triangles)"
    ),
    "plate_rhc_tri3_r1": (
        "as plate_rhc_tri3_r0 (the classical part A, B, D of the Reissner-Mindlin law)"
    ),
    "plate_void_quad4_2d": (
        "bilinear quadrilaterals in the reference, cut into 3-node triangles here (morphoGen "
        "has no plate of quadrilaterals): another discretization of a coarse mesh of 42 "
        "elements, A up to 7 % and D 10 to 13 % higher (with 10-node tetrahedra, A 3 % and "
        "D 1.3 % from it)"
    ),
    "cond_square_pack_quad4": (
        "an O-grid of bilinear quadrilaterals in the reference, cut into 3-node triangles here "
        "(no regular grid for voxels): the transverse conductivity 1.0 % higher, the axial "
        "one, the mean, exact (6-node triangles on the same nodes: 0.23 % lower)"
    ),
    # the beams: their sections of quadrilaterals cut into triangles, coarse meshes whose
    # discretizations differ; against the converged values (6-node triangles, 8 x 8 of them
    # in each quadrilateral, within 1e-3 of 4 x 4), both are off by the same order
    "beam_prism_quad4_r0": (
        "a rectangle of 4 x 2 bilinear quadrilaterals in the reference, cut into 3-node "
        "triangles here: EA exact; GJ, EI2, EI3 7.5, 4.4 and 0.9 % above their converged "
        "values in the reference, 26, 9.4 and 2.4 % here"
    ),
    "beam_isorect_quad9_r1": (
        "a rectangle of two 9-node quadrilaterals in the reference, cut into 6-node "
        "triangles here: EA, EI2, EI3 exact; the shear stiffnesses 17 and 1.0 % and GJ 5.7 % "
        "above their converged values in the reference, 14, 0.7 and 9.3 % here"
    ),
    "beam_prism_hex8_periodic": (
        "the prism of beam_prism_quad4_r0 in a periodic cell of 4 x 2 x 3 hexahedra in the "
        "reference, cut into 4-node tetrahedra here: Euler-Bernoulli's part as "
        "beam_prism_quad4_r0's, the shear stiffnesses 5.3 and 16 % above their converged "
        "values in the reference, 5.2 and 27 % here"
    ),
    "beam_void_quad4_2d": (
        "a hollow square of 64 bilinear quadrilaterals in the reference, cut into 3-node "
        "triangles here: GJ and EI 1.5 and 0.11 % above their converged values in the "
        "reference, 2.4 and 0.32 % here"
    ),
    "thermal_beam_two_material_eb": (
        "a square of two materials, 4 x 4 bilinear quadrilaterals in the reference, cut into "
        "3-node triangles here: GJ and EI 11 and 0.6 % above their converged values in the "
        "reference, 13 and 1.5 % here; the thermal moments 3 % and 10 % off theirs"
    ),
    "thermal_beam_box_spar_timo": (
        "a box of plies at +-45 degrees, 224 bilinear quadrilaterals in the reference, cut "
        "into 3-node triangles here: the shear stiffness across the box and GJ 2.1 and 0.8 % "
        "above their converged values in the reference, 4.9 and 1.7 % here; the thermal "
        "axial force 1.4 and 2.2 % off its converged value"
    ),
}


# -- the record --------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, path: Path, sha: str, timeout: float, what: str) -> Path:
    """A file fetched once and checked against its SHA-256 sum."""
    if path.is_file() and _sha256(path) == sha:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as response:
        with open(tmp, "wb") as handle:
            for block in iter(lambda: response.read(1 << 22), b""):
                handle.write(block)
    tmp.replace(path)
    if _sha256(path) != sha:
        path.unlink()
        raise OSError(f"{what}: its SHA-256 sum is not that of OpenSG's test suite at "
                      f"{COMMIT[:7]} (a page of the server in its place?)")  # fmt: skip
    return path


@dataclass
class CaseFiles:
    """The files of a case fetched (:func:`fetch`): its ``name``, its ``entry`` of the
    manifest, its ``sg`` file and its ``references`` (in the order of the manifest)."""

    name: str
    entry: dict
    sg: Path
    references: list[Path]

    def read(self) -> StructureGenome:
        return read_opensg(self.sg)


def manifest(directory, *, timeout: float = 120.0) -> dict[str, dict]:
    """The cases of the manifest of OpenSG's test suite (fetched into ``directory`` and
    checked), by name."""
    name, _, sha = MANIFEST
    path = _download(_RAW + name, Path(directory) / name, sha, timeout, "the manifest")
    return {c["case"]: c for c in json.loads(path.read_text(encoding="utf-8"))["cases"]}


def fetch(directory, cases=None, *, timeout: float = 120.0) -> dict[str, CaseFiles]:
    """Download the manifest and the files of ``cases`` (names of :data:`FILES`; by default
    :data:`CASES`) into ``directory``: ``<case>/`` the SG file of each, under its own name,
    and its references (``reference.k``, ``reference_2.k``..., ``reference.txt`` for a
    matrix), each checked against its SHA-256 sum (those already there with the right sum
    are kept); the files of each case by name."""
    folder = Path(directory)
    entries = manifest(folder, timeout=timeout)
    names = CASES if cases is None else ([cases] if isinstance(cases, str) else list(cases))
    out = {}
    for name in names:
        if name not in FILES or name not in entries:
            raise ValueError(f"{name}: not a case of OpenSG's test suite at {COMMIT[:7]}")
        entry, sums = entries[name], FILES[name]
        sources = [entry["yaml"]] + [b.get("k") or b["file"] for b in entry["benchmark"]]
        if len(sources) != len(sums):
            raise ValueError(f"{name}: the manifest lists {len(sources)} files, not {len(sums)}")
        case = folder / name
        sg = _download(_RAW + sources[0], case / Path(sources[0]).name, sums[0], timeout,
                       f"{name}: its SG")  # fmt: skip
        references = []
        for k, (source, sha) in enumerate(zip(sources[1:], sums[1:], strict=True)):
            suffix = ".txt" if source.endswith(".txt") else ".k"
            local = case / (f"reference{'' if k == 0 else f'_{k + 1}'}{suffix}")
            references.append(_download(_RAW + source, local, sha, timeout,
                                        f"{name}: its reference"))  # fmt: skip
        out[name] = CaseFiles(name, entry, sg, references)
    return out


# -- the references ----------------------------------------------------------------------------


@dataclass
class Reference:
    """A block of the references of a case: the ``key`` of OpenSG's result it is compared
    with (``const_law``, ``cte_eff``, ``k_eff``, ``thermal.resultants``), its ``values``
    (signed as OpenSG's), the ``part`` (rows and columns ``[r0, r1, c0, c1]``) or the
    ``index`` of the result they cover (None: all of it), and the ``title`` of its block."""

    key: str
    values: np.ndarray
    part: tuple | None = None
    index: tuple | None = None
    title: str = ""

    def select(self, result: np.ndarray) -> np.ndarray:
        """The part of a result (OpenSG's layout) that the reference covers."""
        v = np.asarray(result, dtype=float)
        if self.part is not None:
            r0, r1, c0, c1 = self.part
            v = v[r0:r1, c0:c1]
        if self.index is not None:
            idx = list(self.index)
            v = v[np.ix_(idx, idx)] if v.ndim == 2 else v[idx]
        return v


def references(files: CaseFiles) -> list[Reference]:
    """The reference blocks of a case, as the manifest maps them onto OpenSG's results."""
    out = []
    for bench, path in zip(files.entry["benchmark"], files.references, strict=True):
        if bench["kind"] == "text" or "blocks" not in bench:
            out.append(Reference(bench["key"], np.loadtxt(path), title=path.name))
            continue
        blocks, _, _ = read_blocks(path.read_text(encoding="utf-8", errors="replace"))
        for spec in bench["blocks"]:
            titles = [t for t in blocks if t.startswith(spec["title"])]
            if not titles:
                raise ValueError(f"{files.name}: no block {spec['title']!r} in {path.name}")
            block = blocks[titles[0]]
            values = np.array(list(block.values())) if isinstance(block, dict) else block
            part, index = spec.get("part"), spec.get("index")
            out.append(Reference(spec["key"], float(spec["sign"]) * np.asarray(values, float),
                                 None if part is None else tuple(part),
                                 None if index is None else tuple(index), titles[0]))  # fmt: skip
    return out


# -- morphoGen's values ------------------------------------------------------------------------

_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def _voigt_index(i: int, j: int) -> int:
    return next(k for k, (a, b) in enumerate(_VOIGT) if {a, b} == {i, j})


def to_opensg_axes(value, axes) -> np.ndarray:
    """A stiffness (6 x 6, Voigt), a second-order tensor (3 x 3) or the strain of a 3 x 3
    tensor in morphoGen's axes, in OpenSG's axes ``(y1, y2, y3)``, ``axes`` giving
    morphoGen's axis of each (:data:`~morphogen.io.opensg.IDENTITY` or
    :data:`~morphogen.io.opensg.CYCLIC`)."""
    v = np.asarray(value, dtype=float)
    m = list(axes)
    if v.shape == (6, 6):
        p = [_voigt_index(m[i], m[j]) for i, j in _VOIGT]
        return v[np.ix_(p, p)]
    if v.shape == (3, 3):
        return v[np.ix_(m, m)]
    raise ValueError("a 6 x 6 stiffness or a 3 x 3 tensor")


def _strain(t) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    return np.array([t[0, 0], t[1, 1], t[2, 2], 2 * t[1, 2], 2 * t[0, 2], 2 * t[0, 1]])


def _measure(sg: StructureGenome, sample) -> float:
    """The measure of the SG over which morphoGen averages, in OpenSG's terms (that of
    ``omega``): the length of a 1-D SG, the area of a 2-D SG, the volume of a 3-D SG."""
    from morphogen.image import VoxelImage

    if isinstance(sample, VoxelImage):
        size = np.array(sample.data.shape) * np.array(sample.spacing)
    else:
        size = np.asarray(sample.upper, dtype=float) - np.asarray(sample.lower, dtype=float)
    if sg.dim == 1:
        return float(size[1])  # (the strip: its height, along y3)
    return float(np.prod(size[: sg.dim]))


@dataclass
class Solution:
    """morphoGen's values of an SG in OpenSG's layout (``values``: ``const_law``,
    ``cte_eff``, ``k_eff``, ``thermal.resultants``), the ``route`` that computed them and
    its ``seconds``."""

    values: dict[str, np.ndarray]
    route: str
    seconds: float
    details: dict = field(default_factory=dict)


def solve(sg: StructureGenome, *, tol: float = 1e-12) -> Solution:
    """morphoGen's values of a structure genome of a solid, a plate or a beam, in OpenSG's
    axes and orders (see the module)."""
    start = time.perf_counter()
    if sg.model == "solid":
        values, route = _solve_solid(sg, tol)
    elif sg.model == "plate":
        values, route = _solve_plate(sg, tol)
    else:
        values, route = _solve_beam(sg, tol)
    return Solution(values, route, time.perf_counter() - start)


def _solve_solid(sg: StructureGenome, tol: float) -> tuple[dict, str]:
    from morphogen.homogenization.apparent import (
        conductivity_tensor,
        make_problem,
        stiffness_tensor,
        thermal_expansion,
    )
    from morphogen.image import VoxelImage
    from morphogen.mesh.tetra import TetMesh

    sample, materials = sg.to_morphogen(split=True)
    m = sg.axes
    scale = 1.0 if sg.omega is None else _measure(sg, sample) / sg.omega
    elastic = all(mat.elastic for mat in sg.materials.values())
    conducts = all(mat.conductivity is not None for mat in sg.materials.values())
    values = {}
    if elastic:
        problem = make_problem(sample, materials, "elastic", "periodic", tol=tol)
        c, _ = stiffness_tensor(problem)
        values["const_law"] = scale * to_opensg_axes(c, m)
        if any(mat.expansion is not None for mat in sg.materials.values()):
            a, _ = thermal_expansion(problem)
            values["cte_eff"] = _strain(to_opensg_axes(a, m))
    if conducts:
        problem = make_problem(sample, materials, "thermal", "periodic", tol=tol)
        k, _ = conductivity_tensor(problem)
        values["k_eff"] = scale * to_opensg_axes(k, m)
    kind = sorted(set(sg.element_types()))
    if isinstance(sample, VoxelImage):
        route = f"voxel FE, trilinear ({', '.join(kind)}: a regular grid)"
    elif isinstance(sample, TetMesh):
        route = f"periodic FE ({sample.elements.shape[1]}-node tetrahedra)"
    elif sg.dim == 1:
        route = "FE of the plane (a strip of 3-node triangles over the line elements)"
    else:
        cut = [k for k in kind if k.startswith("quad")]
        nodes = sample.elements.shape[1]
        route = (f"FE of the plane ({', '.join(cut)} cut into {nodes}-node triangles)" if cut
                 else f"FE of the plane ({nodes}-node triangles)")  # fmt: skip
    return values, route


def _solve_plate(sg: StructureGenome, tol: float) -> tuple[dict, str]:
    values = {}
    if sg.dim == 1:
        laminate, middle = sg.laminate()
        abd, thermal = moved_stiffness(laminate.abd, middle, laminate.thermal_resultants)
        shear = laminate.shear_stiffness
        route = "classical laminate theory (morphogen.laminates)"
    else:
        from morphogen.homogenization.plates import plate_stiffness

        if sg.dim == 2:
            split = any(k.startswith("quad") for k in sg.element_types())
            mesh, materials = sg.plate_cell(split=split)
            route = ("plate cell, one layer of 4-node tetrahedra over the "
                     f"{'quadrilaterals cut into ' if split else ''}3-node triangles")  # fmt: skip
        else:
            mesh, materials = sg.to_morphogen(split=True, axes=IDENTITY, voxels=False)
            route = f"plate cell ({mesh.elements.shape[1]}-node tetrahedra)"
        result = plate_stiffness(mesh, materials, reference=0.0, shear=sg.refined, tol=tol)
        abd = result["tensor"]
        thermal = result.get("thermal_resultants")
        thermal = None if thermal is None else -np.asarray(thermal)  # OpenSG's: N held flat, -
        shear = result.get("shear_stiffness")
    law = abd
    if sg.refined:
        law = np.zeros((8, 8))
        law[:6, :6] = abd
        law[6:, 6:] = shear
    values["const_law"] = law
    if thermal is not None and np.any(thermal):
        values["thermal.resultants"] = np.concatenate([thermal, np.zeros(2 if sg.refined else 0)])
    return values, route


def _solve_beam(sg: StructureGenome, tol: float) -> tuple[dict, str]:
    from morphogen.homogenization.beam_sections import beam_stiffness, section_stiffness
    from morphogen.mesh.triangles import TriMesh

    if sg.aperiodic:
        raise ValueError("solve: a segment of a beam without periodic ends (aperiodic) is not "
                         "a cell of morphoGen's beams")  # fmt: skip
    mesh, materials = sg.to_morphogen(split=True, voxels=False)
    cut = sorted(k for k in set(sg.element_types()) if k.startswith(("quad", "hex")))
    nodes = mesh.elements.shape[1]
    if isinstance(mesh, TriMesh):
        result = section_stiffness(mesh, materials, shear=sg.refined, reference=(0.0, 0.0),
                                   tol=tol)  # fmt: skip
        route = (f"beam section ({', '.join(cut)} cut into {nodes}-node triangles)" if cut
                 else f"beam section ({nodes}-node triangles)")  # fmt: skip
    else:
        result = beam_stiffness(mesh, materials, axis=2, shear=sg.refined, reference=(0.0, 0.0),
                                tol=tol)  # fmt: skip
        route = (f"periodic beam cell ({', '.join(cut)} cut into {nodes}-node tetrahedra)"
                 if cut else f"periodic beam cell ({nodes}-node tetrahedra)")  # fmt: skip
    values = {"const_law": result["timoshenko"] if sg.refined else result["stiffness"]}
    thermal = result.get("thermal_resultants")
    if thermal is not None and np.any(thermal):
        thermal = -np.asarray(thermal)  # OpenSG's: the beam held straight, -
        if sg.refined:  # (F1, F2, F3, M1, M2, M3): no thermal shear force
            thermal = np.concatenate([thermal[:1], np.zeros(2), thermal[1:]])
        values["thermal.resultants"] = thermal
    return values, route


# -- the comparison ----------------------------------------------------------------------------


def differences(new, ref) -> tuple[float, float]:
    """OpenSG's scaled difference of two arrays (``max |a_ij - b_ij| / sqrt(b_ii b_jj)`` for
    a square matrix of positive diagonal, ``max |a - b| / max |b|`` otherwise) and the
    largest relative difference of the entries larger than ``1e-6`` of that scale."""
    a, b = np.asarray(new, dtype=float), np.asarray(ref, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"shapes {a.shape} and {b.shape}")
    d = np.abs(a - b)
    if b.ndim == 2 and b.shape[0] == b.shape[1] and np.all(np.diag(b) > 0):
        g = np.sqrt(np.diag(b))
        scale = np.outer(g, g)
    else:
        scale = np.full(b.shape, float(np.abs(b).max()) or 1.0)
    big = np.abs(b) > 1e-6 * scale
    relative = float(np.max(d[big] / np.abs(b[big]))) if big.any() else 0.0
    return float(np.max(d / scale)), relative


@dataclass
class Comparison:
    """morphoGen against the references of a case: its ``name``, the ``route`` of
    morphoGen, one row per reference block (``rows``: the key, the number of entries, the
    scaled and the relative differences), its largest ``scaled`` and ``relative``
    differences, whether it ``agrees`` (``scaled`` within :data:`TOLERANCE`), the ``note``
    that explains a difference (:data:`DIFFERENCES`) and the ``seconds`` of morphoGen."""

    name: str
    route: str
    rows: list[tuple[str, int, float, float]]
    seconds: float
    note: str = ""

    @property
    def scaled(self) -> float:
        return max((r[2] for r in self.rows), default=float("nan"))

    @property
    def relative(self) -> float:
        return max((r[3] for r in self.rows), default=float("nan"))

    @property
    def entries(self) -> int:
        return sum(r[1] for r in self.rows)

    @property
    def agrees(self) -> bool:
        return bool(self.scaled <= TOLERANCE)


def compare(files: CaseFiles, *, tol: float = 1e-12) -> Comparison:
    """morphoGen's values of a case (:func:`solve`) against its references
    (:func:`references`)."""
    sg = files.read()
    solution = solve(sg, tol=tol)
    rows = []
    for ref in references(files):
        value = solution.values.get(ref.key)
        if value is None:
            raise ValueError(f"{files.name}: morphoGen gives no {ref.key}")
        new = ref.select(value)
        if new.size != ref.values.size:
            new = new.reshape(-1)[: ref.values.size]
        new = new.reshape(ref.values.shape)
        scaled, relative = differences(new, ref.values)
        rows.append((ref.key, int(ref.values.size), scaled, relative))
    return Comparison(files.name, solution.route, rows, solution.seconds,
                      DIFFERENCES.get(files.name, ""))  # fmt: skip


def compare_cases(directory, cases=None, *, timeout: float = 120.0,
                  tol: float = 1e-12) -> list[Comparison]:  # fmt: skip
    """Fetch ``cases`` (by default :data:`CASES`) into ``directory`` and compare each
    (:func:`compare`)."""
    return [compare(f, tol=tol) for f in fetch(directory, cases, timeout=timeout).values()]


def table(comparisons: list[Comparison]) -> str:
    """The comparisons as a table of Markdown: the case, morphoGen's route, the entries
    compared, the scaled and relative differences, and the explanation of a difference."""
    lines = ["| case | morphoGen | entries | scaled | relative | |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    for c in comparisons:
        lines.append(f"| `{c.name}` | {c.route} | {c.entries} | {c.scaled:.1e} | "
                     f"{c.relative:.1e} | {'' if c.agrees else c.note} |")  # fmt: skip
    return "\n".join(lines)


# -- the beams ---------------------------------------------------------------------------------


@dataclass
class BeamCase:
    """A beam case of OpenSG's test suite for a beam solver (:func:`beam_case`): its
    ``name``, its SG (``sg``), ``refined`` (Timoshenko) and its element types; ``mesh``, a
    :class:`~morphogen.mesh.triangles.TriMesh` of its cross-section (a 2-D SG) or a
    :class:`~morphogen.mesh.tetra.TetMesh` of its segment (a 3-D SG), and ``split``, whether
    quadrilaterals or hexahedra were cut into triangles or tetrahedra for it (another
    discretization than the reference's); ``image``, the voxel image of a regular grid of
    quadrilaterals or hexahedra (the reference's discretization: one voxel along the axis
    of a cross-section), or None; the ``materials`` of the phases of both; the beam
    ``axis`` (2: ``z`` of the mesh, ``x1`` of OpenSG; the cross-section coordinates
    ``(x, y)`` are OpenSG's ``(x2, x3)``, the reference axis through ``x = y = 0``);
    ``aperiodic`` (a segment solved with its end sections as boundaries); ``reference``,
    the reference matrix (OpenSG's order: ``eps11 kappa1 kappa2 kappa3`` for
    Euler-Bernoulli, ``eps11 gamma12 gamma13 kappa1 kappa2 kappa3`` for Timoshenko,
    :data:`~morphogen.io.opensg.LAWS`), and ``thermal``, the reference thermal resultants
    with their ``thermal_index`` in OpenSG's order of the law (None without)."""

    name: str
    sg: StructureGenome
    refined: bool
    element_types: list[str]
    mesh: object
    split: bool
    image: object | None
    materials: dict
    reference: np.ndarray
    axis: int = 2
    aperiodic: bool = False
    thermal: np.ndarray | None = None
    thermal_index: tuple | None = None


def beam_case(name: str, directory, *, timeout: float = 120.0) -> BeamCase:
    """A beam case of OpenSG's test suite (:data:`BEAMS`), fetched into ``directory``, with
    morphoGen's meshes and materials of its SG and its reference (see :class:`BeamCase`)."""
    if name not in BEAMS:
        raise ValueError(f"{name}: not a beam case ({', '.join(BEAMS)})")
    files = fetch(directory, [name], timeout=timeout)[name]
    sg = files.read()
    if sg.model != "beam":
        raise ValueError(f"{name}: not the SG of a beam")
    types = sg.element_types()
    image = None
    mesh, materials = sg.to_morphogen(split=True, voxels=False)
    if set(types) <= {"quad4", "hex8"} and sg.regular():
        image, with_void = sg.to_morphogen()
        materials = {**materials, **with_void}  # (the same phases, and a void)
    split = any(t.startswith(("quad", "hex")) for t in types)
    law = thermal = index = None
    for ref in references(files):
        if ref.key == "const_law":
            law = ref.values
        elif ref.key == "thermal.resultants":
            thermal, index = ref.values, ref.index
    return BeamCase(name=name, sg=sg, refined=sg.refined, element_types=types, mesh=mesh,
                    split=split, image=image, materials=materials, reference=law,
                    aperiodic=sg.aperiodic, thermal=thermal, thermal_index=index)  # fmt: skip


# -- the cross-check ---------------------------------------------------------------------------


def cross_check_cell(order: int = 2):
    """The cell of the cross-check (see the module): the square ``[0, 1]^2`` of 4 x 4
    squares (two triangles each), three layers between ``z = -0.5, -0.4, 0.4, 0.5``: a
    bottom skin of an orthotropic ply turned by 30 degrees about ``z``, a core of an
    isotropic matrix (phase 2) with a stiff square insert (phase 3) in its middle, a top
    skin of the ply turned by -60 degrees; 10-node tetrahedra (``order`` 2) or 4-node. The
    materials (MPa, mm, W/(mm K), t/mm^3) have densities, expansions and conductivities, the
    ply's orthotropic. Returns the mesh and the materials."""
    from morphogen.homogenization.materials import Material
    from morphogen.homogenization.plates import plate_cell
    from morphogen.io.opensg import _engineering_stiffness
    from morphogen.mesh.triangles import rectangle_mesh

    plane = rectangle_mesh((0.0, 0.0), (1.0, 1.0), (4, 4), phase=1, order=order)
    centre = plane.nodes[plane.elements[:, :3]].mean(axis=1)
    insert = np.all(np.abs(centre - 0.5) < 0.25, axis=1)
    core = np.where(insert, 3, 2)
    mesh = plate_cell(plane, [-0.5, -0.4, 0.4, 0.5], phases=[1, core, 1],
                      orientations=[30.0, None, -60.0])  # fmt: skip
    ply = _engineering_stiffness([140e3, 10e3, 10e3, 5e3, 5e3, 3.5e3, 0.3, 0.3, 0.45])
    materials = {
        1: Material(stiffness=ply, conductivities=np.diag([5.0, 0.5, 0.5]),
                    expansion=(-1e-6, 3e-5, 3e-5), density=1.6e-9),
        2: Material(young=3.5e3, poisson=0.35, conductivity=0.2, expansion=6e-5,
                    density=1.2e-9),
        3: Material(young=70e3, poisson=0.3, conductivity=150.0, expansion=2.3e-5,
                    density=2.7e-9),
    }  # fmt: skip
    return mesh, materials


def cross_check_section(order: int = 2):
    """The section of the cross-check: the square ``[0, 1]^2`` of 6 x 6 squares (two
    triangles each), a fibre of the ply of :func:`cross_check_cell` (its crystal turned by
    the Bunge angles (20, 35, 10) degrees, out of the plane) where the centres of the
    triangles are within 0.3 of the middle, in the matrix; 6-node triangles (``order`` 2)
    or 3-node. Returns the mesh of the plane and the materials."""
    from morphogen.mesh.triangles import TriMesh, rectangle_mesh

    _, materials = cross_check_cell(order)
    plane = rectangle_mesh((0.0, 0.0), (1.0, 1.0), (6, 6), phase=2, order=order)
    centre = plane.nodes[plane.elements[:, :3]].mean(axis=1)
    fibre = np.hypot(centre[:, 0] - 0.5, centre[:, 1] - 0.5) < 0.3
    mesh = TriMesh(plane.nodes, plane.elements, np.where(fibre, 1, 2), plane.lower, plane.upper,
                   periodic=True, cell=fibre.astype(np.int64),
                   orientations=np.array([[0.0, 0.0, 0.0], [20.0, 35.0, 10.0]]))  # fmt: skip
    return mesh, {1: materials[1], 2: materials[2]}


@dataclass
class CrossCheck:
    """morphoGen against OpenSG on the same SGs (:func:`cross_check`): by quantity
    (``plate_ABD``, ``plate_thermal``, ``plate_shear``, ``solid_C``, ``solid_expansion``,
    ``solid_conductivity``, ``section_C``..., ``beam_classical``, ``beam_timoshenko``,
    ``beam_thermal``, ``beam_mass``), the scaled and the relative differences
    (:func:`differences`), morphoGen's and OpenSG's values, OpenSG's ``version`` and the
    ``seconds`` of each code."""

    rows: dict[str, tuple[float, float]]
    values: dict[str, tuple[np.ndarray, np.ndarray]]
    seconds: dict[str, float]
    version: str = ""


def cross_check(directory, *, opensg=None, timeout: float | None = None,
                tol: float = 1e-12) -> CrossCheck:  # fmt: skip
    """morphoGen and OpenSG on the cell of :func:`cross_check_cell` (a Reissner-Mindlin
    plate and a solid) and the section of :func:`cross_check_section` (a solid, and the
    section of a beam of Euler and Bernoulli and of Timoshenko), written into ``directory``
    by :func:`~morphogen.io.opensg.write_opensg` and run by OpenSG
    (:func:`~morphogen.io.opensg.run_opensg`; ``opensg``: the program, by default the one
    found)."""
    from morphogen.homogenization.apparent import (
        conductivity_tensor,
        make_problem,
        stiffness_tensor,
        thermal_expansion,
    )
    from morphogen.homogenization.beam_sections import section_stiffness
    from morphogen.homogenization.plates import plate_stiffness
    from morphogen.io.opensg import CYCLIC, opensg_version, run_opensg, write_opensg

    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    rows: dict[str, tuple[float, float]] = {}
    values: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    seconds: dict[str, float] = {}

    def put(name, mine, theirs):
        rows[name] = differences(mine, theirs)
        values[name] = (np.asarray(mine), np.asarray(theirs))

    mesh, materials = cross_check_cell()
    start = time.perf_counter()
    plate = plate_stiffness(mesh, materials, shear=True, tol=tol)
    seconds["morphogen_plate"] = time.perf_counter() - start
    path = write_opensg(folder / "plate.yaml", mesh, materials, model="plate", refined=True)
    start = time.perf_counter()
    out = run_opensg(path, opensg=opensg, timeout=timeout)
    seconds["opensg_plate"] = time.perf_counter() - start
    put("plate_ABD", plate["tensor"], out.stiffness[:6, :6])
    put("plate_thermal", -plate["thermal_resultants"], out.thermal_resultants[:6])
    put("plate_shear", plate["shear_stiffness"], out.stiffness[6:, 6:])
    put("plate_mass", np.array([plate["mass"]]), np.array([out.values["Mass per unit area"]]))

    for name, (sample, mats, axes) in {
        "solid": (mesh, materials, IDENTITY),
        "section": (*cross_check_section(), CYCLIC),
    }.items():  # fmt: skip
        start = time.perf_counter()
        problem = make_problem(sample, mats, "elastic", "periodic", tol=tol)
        c, _ = stiffness_tensor(problem)
        a, _ = thermal_expansion(problem)
        k, _ = conductivity_tensor(make_problem(sample, mats, "thermal", "periodic", tol=tol))
        seconds[f"morphogen_{name}"] = time.perf_counter() - start
        path = write_opensg(folder / f"{name}.yaml", sample, mats, model="solid")
        start = time.perf_counter()
        out = run_opensg(path, opensg=opensg, timeout=timeout)
        seconds[f"opensg_{name}"] = time.perf_counter() - start
        put(f"{name}_C", to_opensg_axes(c, axes), out.stiffness)
        put(f"{name}_expansion", _strain(to_opensg_axes(a, axes)), out.expansion)
        put(f"{name}_conductivity", to_opensg_axes(k, axes), out.conductivity)

    # the section as that of a beam, its reference axis through its middle
    sample, mats = cross_check_section()
    start = time.perf_counter()
    beam = section_stiffness(sample, mats, shear=True, reference=(0.5, 0.5), tol=tol)
    seconds["morphogen_beam"] = time.perf_counter() - start
    for refined, name in ((False, "classical"), (True, "timoshenko")):
        path = write_opensg(folder / f"beam_{name}.yaml", sample, mats, model="beam",
                            refined=refined, origin=(0.5, 0.5))  # fmt: skip
        start = time.perf_counter()
        out = run_opensg(path, opensg=opensg, timeout=timeout)
        seconds[f"opensg_beam_{name}"] = time.perf_counter() - start
        put(f"beam_{name}", beam[name if refined else "stiffness"], out.stiffness)
    thermal = -beam["thermal_resultants"]  # (OpenSG's sign, its F2 and F3 left out)
    put("beam_thermal", thermal, out.thermal_resultants[[0, 3, 4, 5]])
    put("beam_mass", beam["mass"], out.mass)
    return CrossCheck(rows, values, seconds, opensg_version(opensg))


__all__ = [
    "BEAMS",
    "CASES",
    "COMMIT",
    "DIFFERENCES",
    "FILES",
    "MANIFEST",
    "SLOW",
    "TOLERANCE",
    "BeamCase",
    "CaseFiles",
    "Comparison",
    "CrossCheck",
    "Reference",
    "Solution",
    "beam_case",
    "compare",
    "compare_cases",
    "cross_check",
    "cross_check_cell",
    "cross_check_section",
    "differences",
    "fetch",
    "manifest",
    "references",
    "solve",
    "table",
    "to_opensg_axes",
]
