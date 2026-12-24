# Releases

The steps of a public release. The author carries them out; the files they use are in
the repository (`CITATION.cff`, `paper/`, `packaging/conda-forge/`, `.readthedocs.yaml`).

## Before the first public release

These steps were done once, before version 1.0.0.

1. **Rights.** Confirm with the institution who holds the rights and the licence: in
   France, the economic rights to software written by employees in the course of their
   duties belong to the employer (Code de la propriété intellectuelle, art. L113-9,
   extended to people with research missions). Done on 2026-11-17: the author holds the
   rights, and the institution confirmed it (decision D1 of the
   [specification](specification.md)). Done on 2026-11-18: the copyright lines
   (`README.md`, `docs/conf.py`) name the holder, Justin Dirrenberger, as do
   `CITATION.cff` and the authors of `pyproject.toml`.
2. **Identifiers.** The ORCID of each author in `CITATION.cff` (`orcid:`) and in
   `paper/paper.md`, and if wished the ROR identifier of the affiliation. Done on
   2026-11-18: 0000-0002-3964-305X (Justin Dirrenberger); no ROR identifier.
3. **Branch.** Merge the development branch into `main`. Done on 2026-11-01: pull
   request #2 merged the development line, up to `91d8987`, into `main` (merge commit
   `9a6b660`, morphoGen 0.6).
4. **Repository.** Make it public, with its issue tracker open: JOSS asks that anyone can
   read the code and file issues without registering for anything else. Done on
   2026-11-18.

## Each release

1. **Version.** Set the version in `src/morphogen/_version.py` and in `version` and
   `date-released` of `CITATION.cff`. `python tools/changelog.py X.Y.Z` moves the changes
   of `changes/` to their section of `CHANGELOG.md` (`## X.Y.Z (date)`): read it again
   there, the main changes first. For 1.0, the classifier
   `Development Status :: 5 - Production/Stable` was set in `pyproject.toml`, and the
   classifier `Private :: Do Not Upload` removed (PyPI refuses any upload while it is
   there).
2. **Checks.** `tools/ci_local.sh` and the GitHub workflow pass; `python -m build` writes
   the source archive and the wheel, and `python -m twine check dist/*` accepts them. When
   the parts of the tests no longer take the same time, deal them again: the artifacts
   `durations-*` of a run of the workflow, put together in one file
   (`jq -cSs add durations-*/durations.json | sed 's/},/},\n/g' > tests/durations.json`).
3. **Tag.** `git tag -a vX.Y.Z -m "morphoGen X.Y.Z"`, `git push origin vX.Y.Z`, and a
   GitHub release of the tag with the section of the change log.
4. **DOI.** Zenodo's GitHub integration, switched on for the repository before the
   release (zenodo.org, GitHub, the repository), archives each GitHub release with the
   metadata of `CITATION.cff` and gives it a DOI. Put the DOI of all versions (the concept
   DOI) in `CITATION.cff` (`doi:`), in the README and in [](citing.md); put the DOI of the
   version in the comment of `doi:` and in [](citing.md). All versions:
   10.5281/zenodo.24340315; 1.0.0 (2026-11-18): 10.5281/zenodo.24340316; 1.0.1
   (2026-11-18): 10.5281/zenodo.24350608; 1.0.2 (2026-11-19): 10.5281/zenodo.24380802;
   1.1.0 (2026-11-25): 10.5281/zenodo.24533154; 1.2.0 (2026-12-01):
   10.5281/zenodo.24715723; 1.3.0 (2026-12-08): 10.5281/zenodo.24988324; 1.4.0
   (2026-12-14): 10.5281/zenodo.25199666; 1.5.0 (2026-12-24): 10.5281/zenodo.25597627.
5. **PyPI.** The workflow `.github/workflows/release.yml` builds the archives of each
   published GitHub release, checks them and uploads them by trusted publishing. The
   publisher is declared once on pypi.org for the project `morphogen` (owner `jdirr`,
   repository `morphoGen`, workflow `release.yml`); no token is kept in the repository.
   By hand otherwise: `python -m twine upload dist/*` with an API token of the project.
6. **conda-forge.** For the first release, a pull request to
   `conda-forge/staged-recipes` that adds `recipes/morphogen/recipe.yaml`, copied from
   `packaging/conda-forge/recipe.yaml` with the version and the sha256 of the source
   archive on PyPI. The bot of the feedstock then follows the next releases on PyPI.
7. **Documentation site.** GitHub Pages publishes the site of `main` at each push
   (`.github/workflows/docs.yml`, https://jdirr.github.io/morphoGen/), since 2026-11-18.
   Read the Docs would also build `docs/` with `.readthedocs.yaml` for each version, once
   the repository is imported there.

## Paper for JOSS

`paper/paper.md` and `paper/paper.bib` are a draft for the
[Journal of Open Source Software](https://joss.theoj.org), in the form its guidelines
ask: 750 to 1750 words; Summary, Statement of need, State of the field, Software design,
Research impact statement, AI usage disclosure.

* JOSS reviews software whose repository has been public for more than six months, with
  active development over that period, that is used for research, ideally by others.
* With a single author, the software must show its open practice: public history,
  releases and change log, tests and continuous integration, documentation, contribution
  guide, stated support.
* The submission therefore comes six months after the repository was made public, at the
  earliest. Meanwhile, the research impact statement grows with the papers that use
  morphoGen.
* The AI usage disclosure names the tools and their versions, where and how they were
  used, and states that the human authors reviewed and validated what they produced and
  made the design decisions. A disclosure found incomplete may lead to a rejection.
* JOSS's Docker image (`openjournals/inara`) checks that the paper compiles, and the
  accepted paper needs the DOI of the reviewed version (step 4 above).
