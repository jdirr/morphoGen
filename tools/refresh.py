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
GALLERY = ROOT / "docs/gallery/make_gallery.py"
sys.path.insert(0, str(ROOT / "src"))


def unsettled() -> list[str]:
    """The files read or run here that a merge has left with a conflict."""
    package = ROOT / "src/morphogen"
    read = (GALLERY, *package.rglob("*.py"), *package.glob("templates/*.yaml"))
    left = (p for p in read if re.search(r"(?m)^[<>]{7} ", p.read_text(encoding="utf-8")))
    return sorted(p.relative_to(ROOT).as_posix() for p in left)


if __name__ == "__main__" and (left := unsettled()):  # (nothing could be imported)
    for name in left:
        print(f"{name}: a conflict of a merge, to settle by hand first")
    sys.exit(1)

from morphogen import architecture  # noqa: E402
from morphogen._public import public_interface, public_modules  # noqa: E402

#: A line that a merge puts around the two sides of a conflict
MARK = r"(?:<{7}|\|{7}|={7}|>{7})(?: .*)?\n"


def replaced(text: str, first: str, line: str, block: str) -> str:
    """``text`` with ``block`` in place of the one block of lines that starts with ``first`` and
    goes on with lines like ``line``, the conflicts that a merge left in it included."""
    found = rf"(?m)^(?:{MARK})?{first}(?:{line}|{MARK})+"
    text, n = re.subn(found, lambda _: block, text)
    if n != 1:
        raise ValueError(f"{n} blocks of lines start with {first!r}, for one expected")
    return text


def map_page(text: str) -> str:
    """The page of the architecture, with its two tables and its list of the stages."""
    for block in (architecture.layers_table(), architecture.exceptions_table()):
        header = re.escape(block.split("\n", 1)[0])
        text = replaced(text, header + r"\n", r"\|.*\n", block)
    stages = architecture.stages_overview(markdown=True)
    first = re.escape(f"* **{architecture.STAGES[0].title}**")
    return replaced(text, first + r".*\n", r"\* .*\n", stages)


def recipe(text: str) -> str:
    """The recipe of conda-forge, with the packages that its first test imports."""
    names = [name for name, is_package in public_modules() if is_package]
    block = "      imports:\n" + "".join(f"        - {name}\n" for name in names)
    return replaced(text, r"      imports:\n", r"        - .*\n", block)


def gallery(text: str) -> str:
    """The page of the gallery, by its own script."""
    spec = importlib.util.spec_from_file_location("make_gallery", GALLERY)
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
    behind, conflicts = [], []
    for name, now in FILES.items():
        path = ROOT / name
        kept = path.read_text(encoding="utf-8") if path.exists() else ""
        text = now(kept)
        if re.search(r"(?m)^[<>]{7} ", text):
            conflicts.append(name)
            print(f"{name}: a conflict of a merge in the text around, to settle by hand first")
        elif text != kept:
            behind.append(name)
            print(f"{name}: {'behind the code' if check else 'written'}")
            if not check:
                path.write_text(text, encoding="utf-8", newline="\n")
    return int(bool(conflicts) or (check and bool(behind)))


if __name__ == "__main__":
    sys.exit(main())
