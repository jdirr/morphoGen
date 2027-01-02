"""The figures of the tutorials of the documentation (docs/_static/tutorial/), and of
the other pages whose snippets draw them (the introduction, the case studies).

    python docs/tutorials/make_figures.py                    # every page
    python docs/tutorials/make_figures.py tutorial_rubber    # that one

The Python snippets of a tutorial page are run one after another, as they are written,
in a temporary folder (as tests/test_tutorial.py runs them at smaller sizes): the
figures that they save there (``fig.savefig("name.png")``), or that a run of theirs
writes in a folder below (the report of an RVE study), and that the page shows
(``_static/tutorial/name.png``) are copied to docs/_static/tutorial/ (or to the folder of
the page, :data:`FOLDERS`), reduced to a palette of colours. A page thus shows the
figures of its own snippets; run this script again when they change. The tutorials take
from ten seconds to a few minutes each; the case studies from ten to forty minutes.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
FIGURES = DOCS / "_static" / "tutorial"
#: The pages of the tutorials whose snippets save figures
PAGES = ("tutorial", "tutorial_rubber", "tutorial_geometry", "tutorial_rve", "tutorial_iga",
         "tutorial_contact", "tutorial_fracture", "tutorial_texture",
         "tutorial_morphology", "tutorial_plane", "tutorial_fibres",
         "tutorial_honeycombs", "tutorial_plates", "tutorial_mre",
         "tutorial_hierarchy", "tutorial_domains", "tutorial_steel",
         "tutorial_resin", "tutorial_battery", "tutorial_acoustics", "tutorial_thermal",
         "tutorial_images",
         "introduction", "case_implant", "case_fatigue", "case_lattices",
         "case_packings", "case_mortar", "case_mixed_mode", "case_polyurethane",
         "case_wing_box", "case_alsi_foam", "case_electrodes",
         "case_ded_walls", "case_waam_walls",
         "case_pa12_lattices", "case_learned_paths",
         "case_printed_polycarbonate", "case_printed_concrete", "case_drop_tower",
         "case_printed_auxetics", "case_printed_interpenetrating")  # fmt: skip
#: The folders of docs/_static of the figures of the pages that are not tutorials
FOLDERS = {"introduction": "intro", "case_implant": "cases", "case_fatigue": "cases",
           "case_lattices": "cases", "case_packings": "cases", "case_mortar": "cases",
           "case_mixed_mode": "cases", "case_polyurethane": "cases",
           "case_wing_box": "cases", "case_alsi_foam": "cases",
           "case_electrodes": "cases", "case_ded_walls": "cases",
           "case_waam_walls": "cases", "case_pa12_lattices": "cases",
           "case_learned_paths": "cases", "case_printed_polycarbonate": "cases",
           "case_printed_concrete": "cases", "case_drop_tower": "cases",
           "case_printed_auxetics": "cases",
           "case_printed_interpenetrating": "cases"}  # fmt: skip
#: Largest number of colours of a figure
COLOURS = 96


def snippets(page: str) -> list[str]:
    """The Python snippets of a page, in their order."""
    text = (DOCS / f"{page}.md").read_text(encoding="utf-8")
    return re.findall(r"^```python\n(.*?)^```$", text, flags=re.M | re.S)


def folder_of(page: str) -> str:
    """The folder of docs/_static of the figures of a page."""
    return FOLDERS.get(page, "tutorial")


def shown(page: str) -> list[str]:
    """The names of the figures that a page shows (in its own folder)."""
    text = (DOCS / f"{page}.md").read_text(encoding="utf-8")
    return re.findall(rf"_static/{folder_of(page)}/([\w.-]+\.png)", text)


def run(page: str, folder: Path) -> dict:
    """The snippets of a page run in ``folder``: their namespace."""
    namespace: dict = {"__name__": page}
    here = Path.cwd()
    os.chdir(folder)
    try:
        for block in snippets(page):
            exec(compile(block, f"{page}.md", "exec"), namespace)
    finally:
        os.chdir(here)
    return namespace


def keep(source: Path, target: Path) -> int:
    """A figure copied with a palette of at most :data:`COLOURS` colours; its size."""
    from PIL import Image

    picture = Image.open(source).convert("RGB")
    picture = picture.quantize(COLOURS, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    target.parent.mkdir(parents=True, exist_ok=True)
    picture.save(target, optimize=True)
    return target.stat().st_size


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pages", nargs="*", help="the pages whose figures to write (all)")
    args = parser.parse_args(argv)
    unknown = sorted(set(args.pages) - set(PAGES))
    if unknown:
        print(f"unknown pages: {unknown} (among {', '.join(PAGES)})", file=sys.stderr)
        return 1
    for page in args.pages or PAGES:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as folder:
            run(page, Path(folder))
            for name in shown(page):
                found = sorted(Path(folder).rglob(name), key=lambda path: len(path.parts))
                if not found:
                    print(f"{page}: its snippets do not save {name}", file=sys.stderr)
                    return 1
                target = DOCS / "_static" / folder_of(page) / name  # the one nearest to the folder
                size = keep(found[0], target)
                print(f"{page:20s} {name:28s} {size / 1024:6.1f} kB")
        print(f"{page}: {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
