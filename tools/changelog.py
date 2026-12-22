"""The change log, written one file per change: changes/ holds those since the last version,
which a release gathers in CHANGELOG.md.

    python tools/changelog.py               # print the changes since the last version
    python tools/changelog.py 1.5.0         # move them to CHANGELOG.md, under 1.5.0 and today

Two branches that each add a file merge without a conflict, where two entries at the top of
one file never do. changes/README.md says how to write one; tests/test_changelog.py checks
them, and docs/conf.py shows them in the page of the change log.
"""

import argparse
import datetime
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
#: The kinds of changes in the order of the change log; the name of a file begins with one
KINDS = ("added", "changed", "deprecated", "removed", "fixed")


def changes(root: Path = ROOT) -> dict[str, list[Path]]:
    """The files of the changes since the last version: those of each kind, by name."""
    found: dict[str, list[Path]] = {kind: [] for kind in KINDS}
    for path in sorted((Path(root) / "changes").glob("[!.]*")):  # (not those of a system)
        if path.name == "README.md" or path.name.endswith("~"):  # (nor those of an editor)
            continue
        kind = path.name.split("-")[0]
        if kind not in KINDS or not re.fullmatch(r"[a-z]+(-[a-z0-9]+)+\.md", path.name):
            raise ValueError(
                f"changes/{path.name}: a change is named <kind>-<a few words>.md, in lower "
                f"case, its kind one of {', '.join(KINDS)}"
            )
        found[kind].append(path)
    return found


def unreleased(root: Path = ROOT, docs: str = "docs/") -> str:
    """The changes since the last version as a part of the change log: a section per kind, an
    item per file. The links to the documentation, written ``../docs/<page>`` in the files,
    begin by ``docs``: ``docs/`` in CHANGELOG.md, nothing in the page of the site."""
    sections = []
    for kind, paths in changes(root).items():
        items = []
        for path in paths:
            lines = path.read_text(encoding="utf-8").strip().replace("](../docs/", f"]({docs}")
            items.append("* " + "\n".join(f"  {k}" if k else "" for k in lines.split("\n"))[2:])
        if items:
            sections.append(f"### {kind.capitalize()}\n\n" + "\n".join(items) + "\n")
    return "\n".join(sections)


def release(version: str, date: str, root: Path = ROOT) -> None:
    """Move the changes since the last version to CHANGELOG.md, in the section of ``version``
    above that of the version before, and remove their files."""
    log = Path(root) / "CHANGELOG.md"
    text, new = log.read_text(encoding="utf-8"), unreleased(root)
    if not new:
        raise SystemExit("no change since the last version in changes/")
    if re.search(rf"(?m)^## {re.escape(version)}\b", text):
        raise SystemExit(f"CHANGELOG.md has a section {version} already")
    head, versions = re.split(r"(?m)^(?=## )", text, maxsplit=1)
    log.write_text(f"{head}## {version} ({date})\n\n{new}\n{versions}", "utf-8", newline="\n")
    for paths in changes(root).values():
        for path in paths:
            path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("version", nargs="?", help="the version released, such as 1.5.0")
    parser.add_argument("--date", default=str(datetime.date.today()), help="its date (today)")
    args = parser.parse_args()
    if args.version is None:
        print(unreleased(), end="")
    else:
        release(args.version, args.date)


if __name__ == "__main__":
    main()
