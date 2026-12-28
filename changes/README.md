# The changes since the last version

One file per change, `<kind>-<a few words>.md`, such as `added-printed-beads.md` or
`fixed-ritz-panels.md`: the text of its entry in the [change log](../CHANGELOG.md), without
its bullet.

* The kind is one of `added`, `changed`, `deprecated`, `removed` and `fixed`.
* Say what a user can do now, or what gives another result and why; name the modules, and
  link the pages of the documentation as `[theory notes](../docs/theory.md)`.
* Entries that follow from one another share their first words and take a number:
  `added-cracked-plies-1-stiffness.md`, `added-cracked-plies-2-growth.md`.
* A branch adds its files and leaves those of the others alone: nothing to resolve when two
  branches are merged.

`python tools/changelog.py` prints them all, and the page of the change log on the site shows
them under "Unreleased". A release moves them to `CHANGELOG.md` and removes the files
([docs/release.md](../docs/release.md)).

Only the change log works by files: the sections of the theory notes, the requirements and the
rows of the specification keep their numbers.
