"""The change log: one file per change in changes/, gathered in CHANGELOG.md by
tools/changelog.py at a release."""

import re
import runpy
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
changelog = runpy.run_path(str(ROOT / "tools" / "changelog.py"))
KINDS, changes = changelog["KINDS"], changelog["changes"]


def test_every_change_is_a_file_that_the_change_log_can_hold():
    assert "## Unreleased" not in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), (
        "a change is a file of changes/, not an entry of CHANGELOG.md (changes/README.md)"
    )
    for path in (path for paths in changes().values() for path in paths):
        text = path.read_text(encoding="utf-8")
        assert text.strip() and text.endswith("\n"), path.name
        assert not re.match(r"[*-] |#", text), f"{path.name}: the text of an entry, no bullet"
        for link in re.findall(r"\]\(([^)\s]+)\)", text):
            page = link.split("#")[0]
            ok = link.startswith("https://") or (
                page.startswith("../docs/") and (path.parent / page).is_file()
            )
            assert ok, f"{path.name}: {link} is no page of ../docs/ nor an address"


def test_a_release_gathers_the_changes(tmp_path):
    shutil.copy(ROOT / "CHANGELOG.md", tmp_path)
    folder = tmp_path / "changes"
    folder.mkdir()
    (folder / "README.md").write_text("How to write a change.\n")
    (folder / "fixed-status.md").write_text("`status` finds the files\nof a run.\n")
    (folder / "added-b.md").write_text("B ([page](../docs/models.md)):\n\n- one\n- two\n")
    (folder / "added-a.md").write_text("A.\n")
    assert changelog["unreleased"](tmp_path, docs="") == (
        "### Added\n\n* A.\n* B ([page](models.md)):\n\n  - one\n  - two\n\n"
        "### Fixed\n\n* `status` finds the files\n  of a run.\n"
    )
    before = (tmp_path / "CHANGELOG.md").read_text(encoding="utf-8")
    changelog["release"]("99.0.0", "2031-02-03", tmp_path)
    after = (tmp_path / "CHANGELOG.md").read_text(encoding="utf-8")
    head, versions = re.split(r"(?m)^(?=## )", before, maxsplit=1)
    assert after.startswith(f"{head}## 99.0.0 (2031-02-03)\n\n### Added\n\n* A.\n")
    assert "([page](docs/models.md))" in after and after.endswith("\n\n" + versions)
    assert [p.name for p in folder.iterdir()] == ["README.md"]
    with pytest.raises(SystemExit, match="no change"):
        changelog["release"]("99.1.0", "2031-02-04", tmp_path)
    (folder / "added-c.md").write_text("C.\n")
    with pytest.raises(SystemExit, match=re.escape("99.0.0")):
        changelog["release"]("99.0.0", "2031-02-04", tmp_path)


def test_the_files_of_a_system_or_an_editor_are_no_changes(tmp_path):
    (tmp_path / "changes").mkdir()
    for name in ("README.md", ".DS_Store", ".added-a.md.swp", "added-a.md~", "added-a.md"):
        (tmp_path / "changes" / name).write_text("A.\n")
    assert [p.name for paths in changes(tmp_path).values() for p in paths] == ["added-a.md"]


@pytest.mark.parametrize("name", ["kinking.md", "new-kinking.md", "added.md", "Added-a.md"])
def test_a_change_is_named_after_its_kind(tmp_path, name):
    (tmp_path / "changes").mkdir()
    (tmp_path / "changes" / name).write_text("A change.\n")
    with pytest.raises(ValueError, match=re.escape(f"changes/{name}")):
        changes(tmp_path)
    assert KINDS == ("added", "changed", "deprecated", "removed", "fixed")
