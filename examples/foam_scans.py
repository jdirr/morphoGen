"""A polyurethane foam compressed under the scanner (Ruf & Steeb 2023): its struts measured in the
scan at rest, compressed as a frame, against its load curve and its later scans
(:mod:`morphogen.validation.foam_scans`).

1. The polymer in the scan: the gray levels against the segmented image and the data sheet.
2. The network of struts: their number, sizes and coordination.
3. The foam compressed between the two end faces of the image, its struts elastic in large
   rotations: the shape of the load curve, and the Young's modulus of the polymer that would
   give the measured loads.
4. Where the foam is crushed: the solid in ten parts of its height, in the frame and in the scans.
5. The modulus at small strains of a core of 12 mm, its struts with the sections of the scan, then
   with the shape that Gong et al. (2005) measured on the ligaments of such foams, against the
   Kelvin cells of their model and with the modulus of the polymer that they measured.

The files (0.86 GB, the gray image the most of it) are fetched at run time into the data directory
and checked against their SHA-256 sums; the network is kept in the output directory, and the results
go there as JSON.

Usage: python examples/foam_scans.py [data directory] [output directory] [radius] [pieces] [strain]
       radius: that of the core kept (mm; 0, the default, for the whole foam, which the test
       compresses: a core is softer, its sides cut); pieces: the pieces of a strut (1); strain: the
       nominal compression reached (0.1; beyond about 0.17 the struts snap one after the other,
       and the steps become very short)
       (about five minutes for the network and an hour for the whole foam, two minutes for a core
       of 12 mm, two for the last part, 6 GB)
"""

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from morphogen.validation import foam_scans as fs

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/foam_scans")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "out/foam_scans")
radius = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
pieces = int(sys.argv[4]) if len(sys.argv) > 4 else 1
strain = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
out.mkdir(parents=True, exist_ok=True)
start = time.time()
PARTS = 10

kept = out / "network.pkl"
if kept.is_file():
    struts = pickle.loads(kept.read_bytes())  # written by this script
else:
    paths = fs.fetch(["t0", "gray"], folder, largest=9e8)
    scan = fs.read_scan(paths["t0"])
    content = fs.solid_content(fs.read_gray(paths["gray"], scan.shape))
    sheet = fs.DENSITY["foam"] / fs.DENSITY["polyurethane"]
    print(f"polymer: {100 * fs.solid_profile(content).mean():.2f} % by the gray levels, "
          f"{100 * fs.solid_profile(scan).mean():.2f} % of the segmented image, {100 * sheet:.2f} "
          "% by the density of the data sheet", flush=True)  # fmt: skip
    struts = fs.network(scan, content)
    kept.write_bytes(pickle.dumps(struts))
    del scan, content
inner = (struts.nodes[:, 0] > 3) & (struts.nodes[:, 0] < struts.nodes[:, 0].max() - 3)
middle = 0.5 * (struts.nodes[:, 1:].min(axis=0) + struts.nodes[:, 1:].max(axis=0))
inner &= np.hypot(*(struts.nodes[:, 1:] - middle).T) < 22
met = np.bincount(struts.coordination()[inner], minlength=6) / inner.sum()
print(f"{struts.n_nodes} nodes, {struts.n_struts} struts: radius {np.median(struts.radii):.3f} mm, "
      f"length {np.median(struts.lengths):.2f} mm (medians); {100 * met[4]:.0f} % of the inner "
      f"nodes join four struts, {100 * met[3]:.0f} % three", flush=True)  # fmt: skip

frame = fs.core_frame(struts, radius=radius or None, pieces=pieces)
ends = frame.metadata
print(f"foam of {ends['radius']:.1f} x {ends['height']:.1f} mm: {frame.n_struts} beams", flush=True)
found = fs.compress(
    frame, strain, steps=max(int(500 * strain), 1), grow=8.0, max_newton=40,
    monitor=lambda lam, force, iterations: print(
        f"  strain {lam:.4f}: {force / ends['height'] / np.pi / ends['radius'] ** 2:.3e} of the "
        f"modulus ({iterations} iterations, {time.time() - start:.0f} s)", flush=True),
)  # fmt: skip
paths = fs.fetch(["curve", *fs.SCANS], folder)
curve = fs.load_curve(paths["curve"])
measured = np.interp(found["strain"], curve["strain"], curve["stress"])
with np.errstate(divide="ignore", invalid="ignore"):
    modulus = 1e-3 * measured / found["stress"]  # MPa
print("strain, measured stress (kPa), modulus of the polymer that gives it (MPa):")
for at in (0.002, 0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
    if at <= found["strain"][-1] * 1.001:
        print(f"  {at:.3f}  {np.interp(at, curve['strain'], curve['stress']):.2f}  "
              f"{np.interp(at, found['strain'][1:], modulus[1:]):.0f}")  # fmt: skip

profiles = {}
print(f"the solid in {PARTS} parts of the height over their mean, the scans and the frame:")
for name, displacement in fs.SCANS.items():
    nominal = displacement / fs.HEIGHT
    if name == "t6" or nominal > found["strain"][-1] * 1.001:
        continue
    slices = fs.solid_profile(fs.read_scan(paths[name]))
    scanned = np.array([part.mean() for part in np.array_split(slices, PARTS)])
    step = int(np.argmin(np.abs(found["strain"] - nominal)))
    moved = found["path"].translations[step][: frame.n_nodes]
    computed = fs.strut_profile(frame, moved, PARTS)
    profiles[name] = {"scan": scanned.tolist(), "frame": computed.tolist(),
                      "strain": [nominal, float(found["strain"][step])]}  # fmt: skip
    for what, values in (("scan", scanned), ("frame", computed)):
        shown = " ".join(f"{v:.2f}" for v in values / values.mean())
        print(f"  {name} at {nominal:.1f}, {what:5s}: {shown}")
(out / f"foam_scans_{ends['radius']:.0f}_{pieces}.json").write_text(json.dumps({
    "strain": found["strain"].tolist(), "stress over modulus": found["stress"].tolist(),
    "measured (kPa)": measured.tolist(), "profiles": profiles, "beams": frame.n_struts,
}, indent=1))  # fmt: skip

print("a core of 12 mm at a strain of 0.001, its struts in 6 pieces, modulus over the polymer's:")
span = np.abs(struts.nodes[struts.struts[:, 1]] - struts.nodes[struts.struts[:, 0]]).mean(axis=0)
elongation = 2 * span[0] / (span[1] + span[2])
small = {}
for name, crossing in (("sections of the scan", None), ("shape of Gong et al.", fs.CROSSING)):
    core = fs.core_frame(struts, radius=12.0, pieces=6, crossing=crossing)
    small[name] = float(fs.compress(core, 1e-3, steps=1)["stress"][-1] / 1e-3)
    print(f"  {name}: {100 * small[name]:.4f} %", flush=True)
stiffer = fs.THREE_POINTED * small["shape of Gong et al."] / small["sections of the scan"]
cells = fs.kelvin_modulus(fs.DENSITY["foam"] / fs.DENSITY["polyurethane"], elongation)
print(f"with a three-pointed section, {stiffer:.1f} times stiffer than the scan's; Kelvin cells "
      f"{elongation:.2f} times as high as wide: {100 * cells:.3f} %")  # fmt: skip
print("strain, stress of the foam (kPa) with that factor and the modulus of a ligament, measured:")
for at in (0.002, 0.01, 0.02, 0.03, 0.05, 0.1):
    if at <= found["strain"][-1] * 1.001:
        frame_stress = 1e3 * fs.LIGAMENT * stiffer * np.interp(at, found["strain"], found["stress"])
        print(f"  {at:.3f}  {frame_stress:.2f}  "
              f"{np.interp(at, curve['strain'], curve['stress']):.2f}")  # fmt: skip
(out / "foam_scans_small.json").write_text(json.dumps(
    {**small, "stiffer": stiffer, "elongation": float(elongation), "Kelvin cells": cells},
    indent=1))  # fmt: skip
print(f"done in {time.time() - start:.0f} s; results in {out}")
