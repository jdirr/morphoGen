"""Temporary diagnostic (to be removed): where the realization of the defects test (seed 2)
departs between machines, and the overlapping pairs if any, with their bodies in full."""

from __future__ import annotations

import hashlib
import math
import os
import platform
import sys

import numpy as np

import morphogen as mg
from morphogen.kernels import convex as K
from morphogen.models import defects as D

BOX = mg.Domain.cube(50.0, periodic=True)
DEFECTS = [
    {"kind": "pores", "site": "faces", "diameter": 1.5, "fraction": 0.004, "dihedral_angle": 120},
    {"kind": "pores", "site": "edges", "diameter": 1.0, "fraction": 0.001, "aspect_ratio": 4},
    {"kind": "pores", "site": "vertices", "diameter": 1.2, "number_density": 0.0005},
]


def h(*arrays) -> str:
    m = hashlib.sha256()
    for a in arrays:
        m.update(np.ascontiguousarray(a).tobytes())
    return m.hexdigest()[:16]


def main(out: str) -> None:
    print("platform", platform.platform(), platform.processor(), os.cpu_count())
    print("python", sys.version.replace("\n", " "))
    print("numpy", np.__version__, np.show_runtime() if False else "")
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as f

        print("cpu features", " ".join(k for k, v in f.items() if v))
    except Exception as exc:  # noqa: BLE001
        print("cpu features: n/a", exc)
    calls = []
    orig = K.accept_bodies

    def spy(*a):
        calls.append([x.copy() if isinstance(x, np.ndarray) else x for x in a])
        r = orig(*a)
        calls[-1].append(a[21].copy())  # accepted
        return r

    K.accept_bodies = spy
    sites_seen = []
    orig_of = D._Sites.of.__func__

    def of(cls, tess):
        s = orig_of(cls, tess)
        sites_seen.append((tess, s))
        return s

    D._Sites.of = classmethod(of)
    model = mg.models.DefectivePolycrystalModel(grain_size=12.0, defects=DEFECTS)
    s = model.generate(BOX, seed=2)
    K.accept_bodies = orig
    tess, sites = sites_seen[0]
    print("summary", s.summary())
    print("hash germs", h(tess.germs), "weights", h(tess.weights))
    print("hash sites vertices", h(sites.vertices), "n", len(sites.vertices))
    print("hash faces", h(np.concatenate(sites.faces)), "n", len(sites.faces))
    print("hash areas", h(sites.areas), "normals", h(sites.normals))
    print("hash edges", h(sites.edges), "n", len(sites.edges))
    print("hash corners", h(sites.corners), "n", len(sites.corners))
    for k, c in enumerate(calls):
        pos, rot = c[0], c[1]
        print(
            f"accept {k}: n {len(pos)} pos {h(pos)} rot {h(rot)} params {h(c[8])} "
            f"order {h(c[20])} accepted {h(c[-1])} kept {int(c[-1].sum())}"
        )
    b = s.particles.bodies
    box = np.asarray(BOX.lengths, float)
    print("final", len(b), h(b.centers), h(b.rotations), h(b.params))
    bad = mg.models.particles.overlapping(b, BOX.lengths, True)
    print("overlapping", bad)
    pos = np.mod(b.centers, box)
    brad = b.body_radii()
    args = b.kernel_args()
    targs = b.table.kernel_args()[:3]
    pairs = []
    for i in range(len(b)):
        d = pos - pos[i]
        d -= box * np.floor(d / box + 0.5)
        for j in np.nonzero(np.linalg.norm(d, axis=1) < brad + brad[i])[0]:
            if j == i:
                continue
            dd = pos[j] - pos[i]
            dd -= box * np.floor(dd / box + 0.5)
            dist = K.bodies_distance(
                pos[i], b.rotations[i], 1.0, pos[i] + dd, b.rotations[j], 1.0, i, j,
                *args, 0.0, False, *targs,
            )  # fmt: skip
            if dist <= 0.0:
                pairs.append((i, int(j)))
    print("overlapping pairs (i tested against j)", pairs)
    for i, j in pairs:
        for k in (i, j):
            print(
                f"  body {k}: code {b.codes[k]} params {b.params[k].tolist()}\n"
                f"    centre {[float.hex(float(x)) for x in b.centers[k]]}\n"
                f"    axes {[float.hex(float(x)) for x in b.rotations[k].ravel()]}"
            )
    np.savez_compressed(
        out,
        germs=tess.germs,
        weights=tess.weights,
        vertices=sites.vertices,
        faces=np.concatenate(sites.faces),
        face_len=np.array([len(f) for f in sites.faces]),
        areas=sites.areas,
        normals=sites.normals,
        edges=sites.edges,
        corners=sites.corners,
        centers=b.centers,
        rotations=b.rotations,
        codes=b.codes,
        params=b.params,
        **{f"call{k}_{n}": v for k, c in enumerate(calls) for n, v in zip(
            ("pos", "rot", "brad", "start", "count", "poff", "prot", "pcode", "ppar", "ppoly",
             "prad", "pin", "box", "periodic", "lo", "h", "nc", "head", "nxt", "gap", "order",
             "accepted_in", "wanted", "verts", "vstart", "vcount", "accepted"), c, strict=True)},
    )  # fmt: skip
    print("math checks", math.tan(math.radians(120) / 4).hex(), math.sin(1.0).hex())


if __name__ == "__main__":
    main(sys.argv[1])
