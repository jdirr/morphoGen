# The changes since the last version

One file per change, `<kind>-<a few words>.md`, such as `added-kinking-of-plies.md` or
`fixed-status-of-job-arrays.md`: the text of its entry in the [change log](../CHANGELOG.md),
without its bullet.

* The kind is one of `added`, `changed`, `deprecated`, `removed` and `fixed`.
* Say what a user can do now, or what gives another result and why; name the modules, and
  link the page of the documentation, as `[laminates](../docs/laminates.md)`.
* A branch adds its files and leaves those of the others alone: nothing to resolve when two
  are merged.

`python tools/changelog.py` prints the whole; the page of the change log on the site shows it
under "Unreleased". A release moves the texts to `CHANGELOG.md` and removes the files
(`python tools/changelog.py X.Y.Z`, see [the releases](../docs/release.md)).
