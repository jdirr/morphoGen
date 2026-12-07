"""The pictures of the geometries of the benchmarks on their page, ``docs/benchmarks.md``:
the surface of the spheres or of the solid of each case in 3D, as the gallery draws them
(``docs/gallery/make_gallery.py``), written in ``docs/_static/benchmarks/``::

    python benchmarks/make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "_static" / "benchmarks"
#: The pictures: their names and the cases they show
FIGURES = {
    "spheres_simple_cubic": ("spheres", "simple_cubic"),
    "spheres_random": ("spheres", "random"),
    "lattices_octet": ("lattices", "octet"),
    "lattices_gyroid": ("lattices", "gyroid"),
    "flow_face_centred": ("flow", "face_centred"),
}
CANVAS = (360, 306)


def main() -> int:
    sys.path.insert(0, str(ROOT / "docs" / "gallery"))
    import make_gallery

    from morphogen.benchmarks import microstructure

    TARGET.mkdir(parents=True, exist_ok=True)
    for name, (bench, case) in FIGURES.items():
        rgba = make_gallery.image(microstructure(bench, case), CANVAS, surface=True)
        size = make_gallery.save_png(rgba, TARGET / f"{name}.png")
        print(f"{name}.png: {size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
