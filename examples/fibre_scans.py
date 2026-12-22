"""The fibres of two public sets of scans measured by morphoGen, against what their authors
published (:mod:`morphogen.validation.fibre_scans`).

1. **Jeppesen et al. (2021)**: the orientation of the fibres of a pultruded and a pre-preg
   carbon fibre composite (2.87 µm), by the structure tensor
   (:func:`~morphogen.analysis.fibre_orientation.fibre_orientation`) on the crop, scales
   and mask of their notebooks; the median angle to the axis, the means and spreads of the
   two projected angles and the orientation efficiency, against section 4 of the paper.
2. **Emerson et al. (2017)**, carbon fibres (0.964 µm, 7 pixels across a fibre):
   * the centres found in their hand-marked test slice by the sections of a threshold and
     by templates (:func:`~morphogen.morphology.fibre_tracking.track_fibres`), against
     their 1184 marks;
   * their Table 2 computed again from their own centre lines;
   * the fibres of their analysed region (600 x 600 pixels, 900 slices) tracked by
     templates, processed and turned as they do theirs, and the angles of Table 2.

The data (about 5.3 GB) are fetched at run time and checked against their sums into the
data directory; the results go to the output directory as JSON (those of earlier runs kept,
so that parts can be run apart).

Usage: python examples/fibre_scans.py [data directory] [output directory] [--skip-jeppesen]
       [--skip-emerson-tracking]
       (about 35 minutes: 12 and 8 minutes for the scans of Jeppesen et al., 13 for the
       tracking of Emerson et al.'s region; the data fetched once)
"""

import json
import sys
import time
from pathlib import Path

from morphogen.morphology.fibre_tracking import track_fibres
from morphogen.validation import fibre_scans as fs

args = [a for a in sys.argv[1:] if not a.startswith("--")]
data = Path(args[0] if args else "data/fibre_scans")
out = Path(args[1] if len(args) > 1 else "out/fibre_scans")
out.mkdir(parents=True, exist_ok=True)
saved = out / "fibre_scans.json"
results: dict = json.loads(saved.read_text()) if saved.is_file() else {}  # earlier runs kept
start = time.time()


def save() -> None:
    saved.write_text(json.dumps(results, indent=1, default=float))


def show(title: str, ours: dict, paper: dict) -> None:
    print(title)
    for key, theirs in paper.items():
        mine = ours.get(key)
        if mine is None:
            continue
        their = "-" if theirs is None else f"{theirs:.4g}"
        print(f"  {key:20s} morphoGen {mine:9.4g}   paper {their}")


if "--skip-jeppesen" not in sys.argv:
    paths = fs.fetch_jeppesen(data / "jeppesen")
    for sample, path in paths.items():
        t = time.time()
        volume = fs.jeppesen_volume(path, sample)
        mask, threshold = fs.jeppesen_mask(volume)
        found = fs.jeppesen_orientation(volume, mask, sample)
        found["threshold"] = threshold
        found["threshold_notebook"] = fs.JEPPESEN[sample]["threshold"]
        found["seconds"] = time.time() - t
        results[f"jeppesen_{sample}"] = found
        show(
            f"Jeppesen et al. (2021), {sample} ({found['voxels']} voxels, Otsu {threshold:.0f}"
            f" against the notebook's {found['threshold_notebook']})",
            found,
            found["paper"],
        )
        save()
        del volume, mask

paths = fs.fetch_emerson(data / "emerson")
image, marks = fs.emerson_test_slice(paths["scans"])
v = fs.EMERSON["voxel"]
r = 0.5 * fs.EMERSON["diameter"]
from morphogen.image import VoxelImage  # noqa: E402

slice_image = VoxelImage(image[:, :, None], spacing=(v, v, v))
rates = {}
for label, kwargs in (("sections", {}), ("templates", {"detect": "templates"}),
                      ("templates, radius given", {"detect": "templates", "radius": r}),
                      ("likelihood", {"detect": "templates", "score": "likelihood",
                                      "radius": r})):  # fmt: skip
    tracks = track_fibres(slice_image, **kwargs)
    rates[label] = fs.detection_rate(tracks.centre / v - 0.5, marks, tolerance=0.5 * r / v,
                                     margin=2.0 * r / v, shape=image.shape)  # fmt: skip
    print(f"Emerson et al. (2017), test slice, {label}: {rates[label]}")
results["emerson_test_slice"] = rates
save()

theirs = fs.emerson_orientation(fs.emerson_centre_lines(paths["centre_lines"]), processed=True)
results["emerson_their_lines"] = theirs
show("Emerson et al. (2017), Table 2 from their centre lines", theirs, theirs["paper"])
save()

if "--skip-emerson-tracking" not in sys.argv:
    t = time.time()
    scan = fs.emerson_scan(paths["scans"])
    tracks = track_fibres(scan, axis=2, detect="templates")
    ours = fs.emerson_orientation(tracks)
    ours["tracks"] = tracks.count
    ours["stitches"] = tracks.stitches
    ours["seconds"] = time.time() - t
    results["emerson_tracked"] = ours
    show(
        f"Emerson et al. (2017), Table 2 from morphoGen's tracks ({tracks.count} tracks)",
        ours,
        ours["paper"],
    )
    save()

print(f"done in {time.time() - start:.0f} s; results in {out / 'fibre_scans.json'}")
