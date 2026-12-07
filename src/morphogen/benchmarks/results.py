"""The results files of the benchmarks: their template (:func:`template_text`), their
reading and validation (:func:`read_results`), their check against the references
(:func:`references`, :func:`check`) and the comparison of several codes
(:func:`compare`).

A results file is a YAML mapping::

    benchmark: spheres          # the name of the benchmark
    version: 1                  # the version of its definitions
    code: ...                   # the code, its version, the contributor, the date
    method: ...                 # the method and its options
    cases:
      simple_cubic:
        discretization: ...     # the mesh or the image
        time_s: 12.0            # optional
        values: {C11: ..., C12: ..., ...}

with a value for each quantity of each case solved (``null`` for those not computed).
"""

from __future__ import annotations

import math
import numbers
from functools import cache
from importlib import resources
from pathlib import Path

from morphogen.benchmarks.definitions import NAMES, VERSION, benchmark

#: The keys of a results file besides ``cases``
FIELDS = ("benchmark", "version", "code", "code_version", "contributor", "date", "method", "notes")

#: The page of the benchmarks
PAGE = "https://jdirr.github.io/morphoGen/benchmarks.html"


def template(name: str, *, code: str = "") -> dict:
    """An empty results document of the benchmark ``name`` (every value ``None``)."""
    bench = benchmark(name)
    return {
        "benchmark": bench.name,
        "version": VERSION,
        "code": code,
        "code_version": "",
        "contributor": "",
        "date": "",
        "method": "",
        "notes": "",
        "cases": {
            c.name: {
                "discretization": "",
                "time_s": None,
                "values": {q.name: None for q in c.quantities},
            }
            for c in bench.cases
        },
    }


def _scalar(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, int):
        return str(value)
    text = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def template_text(name: str, document: dict | None = None) -> str:
    """The results file of the benchmark ``name`` as YAML, each quantity commented with
    its unit and its definition: empty, or holding the values of ``document``."""
    bench = benchmark(name)
    doc = document or template(name)
    head = {
        "code": "the name of the code",
        "code_version": "its version",
        "contributor": "a name, an affiliation (optional)",
        "date": "YYYY-MM-DD",
        "method": "the method: finite elements (which elements), FFT (which scheme)...",
        "notes": "anything worth knowing (optional)",
    }
    lines = [
        f"# Results of the benchmark {bench.name!r} of morphoGen (definitions version {VERSION}):",
        f"# {bench.title}. Fill in the values (null for those not computed), then check",
        "# the file with `morphogen benchmark check <file>` and send it (see the page",
        f"# {PAGE}).",
        f"benchmark: {bench.name}",
        f"version: {int(doc.get('version', VERSION))}",
    ]
    for key, comment in head.items():
        lines.append(f"{key}: {_scalar(doc.get(key, ''))}  # {comment}")
    lines.append("cases:")
    for case in bench.cases:
        entry = (doc.get("cases") or {}).get(case.name) or {}
        lines.append(f"  {case.name}:  # {case.title}")
        lines.append(f"    discretization: {_scalar(entry.get('discretization', ''))}"
                     "  # the mesh or the image: its size, its elements or voxels")  # fmt: skip
        lines.append(f"    time_s: {_scalar(entry.get('time_s'))}  # the time of the solution, s")
        lines.append("    values:")
        values = entry.get("values") or {}
        for q in case.quantities:
            optional = "" if q.required else " (optional)"
            lines.append(f"      {q.name}: {_scalar(values.get(q.name))}"
                         f"  # {q.unit}: {q.description}{optional}")  # fmt: skip
    return "\n".join(lines) + "\n"


def write_results(path, document: dict) -> Path:
    """Write a results document (:func:`read_results` checks it first) as commented YAML."""
    doc = read_results(document)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template_text(doc["benchmark"], doc), encoding="utf-8")
    return path


def read_results(source) -> dict:
    """A results document read from a YAML file (or given as a mapping) and checked: a
    known benchmark, known cases and quantities, numbers or ``None`` for the values.
    Raises :class:`ValueError` with the list of what is wrong."""
    import yaml

    if isinstance(source, dict):
        doc = source
    else:
        doc = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("a results file is a mapping (see morphogen benchmark template)")
    errors = []
    name = doc.get("benchmark")
    if name not in NAMES:
        raise ValueError(f"benchmark: one of {list(NAMES)}, got {name!r}")
    bench = benchmark(name)
    version = doc.get("version", VERSION)
    if not isinstance(version, int) or version != VERSION:
        errors.append(f"version: the results are of the definitions {VERSION}, got {version!r}")
    unknown = sorted(set(doc) - {*FIELDS, "cases"})
    if unknown:
        errors.append(f"unknown keys: {unknown}")
    cases = doc.get("cases") or {}
    if not isinstance(cases, dict) or not cases:
        errors.append("cases: a mapping of the cases solved")
        cases = {}
    clean = {key: doc.get(key, "") for key in FIELDS}
    clean["benchmark"], clean["version"] = name, version
    clean["cases"] = {}
    known = [c.name for c in bench.cases]
    for case_name, entry in cases.items():
        if case_name not in known:
            errors.append(f"cases: {case_name!r} is not a case of {name} ({known})")
            continue
        case = bench.case(case_name)
        entry = entry or {}
        values = entry.get("values") or {}
        if not isinstance(values, dict):
            errors.append(f"{case_name}: values, a mapping of the quantities")
            values = {}
        names = [q.name for q in case.quantities]
        for q in sorted(set(values) - set(names)):
            errors.append(f"{case_name}: {q!r} is not a quantity of the case ({names})")
        out = {}
        for q in names:
            v = values.get(q)
            if v is not None and (isinstance(v, bool) or not isinstance(v, numbers.Real)
                                  or not math.isfinite(float(v))):  # fmt: skip
                errors.append(f"{case_name}.{q}: a finite number or null, got {v!r}")
                continue
            out[q] = None if v is None else float(v)
        time_s = entry.get("time_s")
        if time_s is not None and (
            isinstance(time_s, bool) or not isinstance(time_s, numbers.Real)
        ):
            errors.append(f"{case_name}.time_s: a number of seconds or null, got {time_s!r}")
            time_s = None
        clean["cases"][case_name] = {
            "discretization": entry.get("discretization", ""),
            "time_s": time_s,
            "values": out,
        }
    if errors:
        raise ValueError("results of the benchmark " + name + ":\n  " + "\n  ".join(errors))
    return clean


@cache
def _references() -> dict:
    import yaml

    text = resources.files("morphogen.benchmarks").joinpath("references.yaml").read_text()
    return yaml.safe_load(text)


def references(name: str | None = None) -> dict:
    """The reference values of the benchmarks (``references.yaml`` of this package):
    ``{benchmark: {case: {quantity: {"value", "uncertainty"}}}}``, or those of the
    benchmark ``name``; the ``"sources"`` say how each was obtained."""
    refs = _references()
    if name is None:
        return refs
    benchmark(name)
    return refs.get(name, {})


def check(results, refs: dict | None = None) -> list[dict]:
    """The values of a results document (or file) against the references: one row per
    quantity of each case solved, ``case``, ``quantity``, ``unit``, ``value``,
    ``reference``, ``uncertainty`` (of the reference), ``deviation`` (relative to the
    reference), ``tolerance`` and ``status``: ``"pass"`` (the deviation within the
    tolerance), ``"fail"``, ``"missing"`` (a required quantity without a value),
    ``"skipped"`` (an optional one) or ``"no reference"``."""
    doc = read_results(results)
    bench = benchmark(doc["benchmark"])
    refs = references(bench.name) if refs is None else refs
    rows = []
    for case_name, entry in doc["cases"].items():
        case = bench.case(case_name)
        for q in case.quantities:
            value = entry["values"].get(q.name)
            ref = (refs.get(case_name) or {}).get(q.name)
            row = {"case": case_name, "quantity": q.name, "unit": q.unit, "value": value,
                   "reference": None, "uncertainty": None, "deviation": None,
                   "tolerance": q.tolerance}  # fmt: skip
            if ref is not None:
                row["reference"] = float(ref["value"])
                row["uncertainty"] = float(ref.get("uncertainty", 0.0))
            if value is None:
                row["status"] = "missing" if q.required else "skipped"
            elif row["reference"] is None:
                row["status"] = "no reference"
            else:
                deviation = (value - row["reference"]) / abs(row["reference"])
                row["deviation"] = deviation
                row["status"] = "pass" if abs(deviation) <= q.tolerance else "fail"
            rows.append(row)
    return rows


def summary(rows: list[dict]) -> dict[str, int]:
    """The number of rows of :func:`check` of each status."""
    out: dict[str, int] = {}
    for row in rows:
        out[row["status"]] = out.get(row["status"], 0) + 1
    return out


def compare(documents, refs: dict | None = None) -> list[dict]:
    """Several results documents (or files) of the same benchmark side by side: one row
    per quantity, the reference and, for each code, its value and its deviation
    (``"<code>"`` and ``"<code> deviation"``)."""
    docs = [read_results(d) for d in documents]
    if not docs:
        return []
    names = {d["benchmark"] for d in docs}
    if len(names) != 1:
        raise ValueError(f"compare: results of one benchmark, got {sorted(names)}")
    bench = benchmark(names.pop())
    refs = references(bench.name) if refs is None else refs
    labels = []
    for d in docs:
        label = str(d.get("code") or "code")
        if d.get("method"):
            label += f" ({d['method']})"
        while label in labels:
            label += "'"
        labels.append(label)
    rows = []
    for case in bench.cases:
        for q in case.quantities:
            ref = (refs.get(case.name) or {}).get(q.name)
            row = {"case": case.name, "quantity": q.name, "unit": q.unit,
                   "reference": None if ref is None else float(ref["value"])}  # fmt: skip
            present = False
            for label, d in zip(labels, docs, strict=True):
                value = (d["cases"].get(case.name) or {}).get("values", {}).get(q.name)
                row[label] = value
                deviation = None
                if value is not None and row["reference"]:
                    deviation = (value - row["reference"]) / abs(row["reference"])
                row[f"{label} deviation"] = deviation
                present = present or value is not None
            if present:
                rows.append(row)
    return rows


def format_rows(rows: list[dict], *, markdown: bool = False) -> str:
    """Rows of :func:`check` or :func:`compare` as an aligned text table (or Markdown)."""
    if not rows:
        return "(nothing)"
    columns = list(rows[0])

    def cell(key, value) -> str:
        if value is None:
            return "-"
        if key == "deviation" or key.endswith(" deviation"):
            return f"{100 * value:+.2f} %"
        if key == "tolerance":
            return f"{100 * value:g} %"
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    table = [[cell(k, r.get(k)) for k in columns] for r in rows]
    if markdown:
        lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        lines += ["| " + " | ".join(r) + " |" for r in table]
        return "\n".join(lines)
    widths = [max(len(c), *(len(r[i]) for r in table)) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True))]
    lines += ["  ".join(v.ljust(w) for v, w in zip(r, widths, strict=True)) for r in table]
    return "\n".join(line.rstrip() for line in lines)
