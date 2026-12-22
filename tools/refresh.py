"""The files that are written from the code, written again: after a change of the packages, of
the public interface or of the templates, and after a merge (what a command writes is not
merged by hand).

    python tools/refresh.py            # writes those that are behind
    python tools/refresh.py --check    # names them, and fails if there is one

They are the public interface (tests/public_api.txt), the map of the packages (its drawing and
its tables in docs/architecture.md), the page of the gallery (docs/gallery.md; its images are
drawn by docs/gallery/make_gallery.py) and the packages that the recipe of conda-forge
imports. The package read is that of this copy of the repository.
"""

import argparse
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from morphogen import architecture  # noqa: E402
from morphogen._public import public_interface, public_modules  # noqa: E402


def replaced(text: str, pattern: str, block: str) -> str:
    """``text`` with ``block`` in place of the one block of lines that matches."""
    if re.search(r"(?m)^(<{7}|>{7}) ", text):  # it may cut the block, of which a part would stay
        raise ValueError("a conflict of a merge: take either side of it, then run this again")
    text, n = re.subn(rf"(?m)^{pattern}", lambda _: block, text)
    if n != 1:
        raise ValueError(f"{n} blocks of lines match {pattern!r}, for one expected")
    return text


def map_page(text: str) -> str:
    """The page of the architecture, with its two tables and its list of the stages."""
    for block in (architecture.layers_table(), architecture.exceptions_table()):
        header = re.escape(block.split("\n", 1)[0])
        text = replaced(text, header + r"\n(?:\|.*\n)+", block)
    stages = architecture.stages_overview(markdown=True)
    first = re.escape(f"* **{architecture.STAGES[0].title}**")
    return replaced(text, first + r".*\n(?:\* .*\n)+", stages)


def recipe(text: str) -> str:
    """The recipe of conda-forge, with the packages that its first test imports."""
    names = [name for name, is_package in public_modules() if is_package]
    block = "      imports:\n" + "".join(f"        - {name}\n" for name in names)
    return replaced(text, r"      imports:\n(?:        - .*\n)+", block)


def gallery(text: str) -> str:
    """The page of the gallery, by its own script."""
    path = ROOT / "docs/gallery/make_gallery.py"
    spec = importlib.util.spec_from_file_location("make_gallery", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.page()


#: The files, and what gives the text of each from the text that it has
FILES = {
    "tests/public_api.txt": lambda text: "\n".join(public_interface()) + "\n",
    "docs/_static/architecture_map.svg": lambda text: architecture.map_svg(),
    "docs/architecture.md": map_page,
    "docs/gallery.md": gallery,
    "packaging/conda-forge/recipe.yaml": recipe,
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="write nothing, fail if one is behind")
    check = parser.parse_args(argv).check
    behind = []
    for name, now in FILES.items():
        path = ROOT / name
        kept = path.read_text(encoding="utf-8") if path.exists() else ""
        try:
            text = now(kept)
        except ValueError as error:
            sys.exit(f"{name}: {error}")
        if text != kept:
            behind.append(name)
            print(f"{name}: {'behind the code' if check else 'written'}")
            if not check:
                path.write_text(text, encoding="utf-8", newline="\n")
    return int(check and bool(behind))


if __name__ == "__main__":
    sys.exit(main())
