"""The tools of the tab Behaviours of the interface: behaviours assembled from elementary
bricks (:mod:`morphogen.behaviours`) — an elasticity, inelastic mechanisms (a criterion,
a yield stress, isotropic and kinematic hardenings, a flow rule), Kelvin units and
dashpots — the catalogue of the bricks (:func:`brick_catalogue`), a behaviour assembled
and put to the tests of a material point (:func:`brick_law`: from a behaviour to start
from, a rheological formula of springs, dashpots and sliders, the configuration of its
bricks or a behaviour of the workspace) and the identification
of a behaviour on curves (:func:`brick_identify`: the parameters of an assembly, or the
bricks themselves with their parameters). Each behaviour joins the workspace (B), where
the tools of the other tabs give it to the phases of a morphology; its runs keep the
curves of its tests for the comparisons."""

from __future__ import annotations

import json
import math

from morphogen.gui.tools import Field, tab, tool

tab(
    "behaviours",
    "Behaviours",
    "Behaviours assembled from elementary bricks, those of the books of Lemaitre and "
    "Chaboche and of Besson, Cailletaud, Chaboche, Forest and Blétry: an elasticity, "
    "inelastic mechanisms (criterion, yield stress, isotropic and kinematic hardenings, "
    "flow rule), Kelvin units and dashpots, written as rheological formulas of springs, "
    "dashpots and sliders or as configurations of their bricks; their responses to "
    "tension, cycles, creep and relaxation; their identification "
    "on curves, of their parameters or of the bricks themselves. Each behaviour joins the "
    "workspace, for the phases of the other tabs.",
    order=37,
)

#: The behaviours to start from (stresses in MPa, times in s)
PRESETS = (
    ("chaboche", "Chaboche (viscoplastic, Voce, Armstrong-Frederick)"),
    ("voce", "Voce (isotropic hardening)"),
    ("prager", "Prager (linear kinematic hardening)"),
    ("perfect", "perfectly plastic (Prandtl-Reuss)"),
    ("iwan", "Iwan (two sliders, Masing)"),
    ("bingham", "Bingham (viscoplastic)"),
    ("norton", "Norton (creep)"),
    ("maxwell", "Maxwell (viscoelastic)"),
    ("zener", "Zener (standard linear solid)"),
    ("burgers", "Burgers (viscoelastic)"),
)
#: The rheological formulas of the presets that are networks of springs, dashpots, sliders
PRESET_FORMULAS = {
    "prager": "spring(200e3) - (slider(250) | spring(2e3))",
    "perfect": "spring(200e3) - slider(250)",
    "iwan": "spring(200e3) - (slider(150) | spring(5e4)) - (slider(300) | spring(1e4))",
    "bingham": "spring(200e3) - (slider(100) | dashpot(1e5))",
    "norton": "spring(200e3) - norton(2000, 5)",
    "maxwell": "spring(3e3) - dashpot(3e5)",
    "zener": "spring(1e3) | spring(2e3) - dashpot(2e5)",
    "burgers": "spring(3e3) - dashpot(1e7) - (spring(1e3) | dashpot(1e5))",
}
#: Where the behaviour of the form comes from
SOURCES = (
    ("preset", "a classic behaviour"),
    ("formula", "a rheological formula"),
    ("bricks", "its bricks (YAML or JSON)"),
    ("workspace", "a behaviour of the workspace"),
)
#: The configuration of the bricks of the preset chaboche, the example of the form
BRICKS_EXAMPLE = """\
elasticity:
  young: 200000.0
  poisson: 0.3
mechanisms:
- yield: 200
  criterion: mises
  flow:
    norton: {K: 120, n: 6}
  isotropic:
  - voce: {Q: 80, b: 12}
  kinematic:
  - armstrong_frederick: {C: 40000.0, D: 300}
name: Chaboche
"""
#: The tests of a material point
TESTS = (
    ("tension", "tension (a compression with a negative strain)"),
    ("cyclic", "cycles of strain"),
    ("creep", "creep (a stress held)"),
    ("relaxation", "relaxation (a strain held)"),
    ("shear", "simple shear"),
)
#: The bricks that the search of the bricks may add
MOVES = (
    ("plasticity", "a plastic mechanism (a yield stress)"),
    ("linear", "a linear isotropic hardening"),
    ("voce", "an isotropic hardening of Voce"),
    ("armstrong_frederick", "a kinematic hardening of Armstrong and Frederick"),
    ("prager", "a linear kinematic hardening (Prager)"),
    ("norton", "a viscous flow of Norton"),
    ("creep", "a creep mechanism of Norton (no yield stress)"),
    ("dashpot", "a linear dashpot in series (Maxwell)"),
    ("kelvin", "a Kelvin unit (a delayed elasticity)"),
)
#: The demonstrations of the identification: synthetic tests of a known behaviour
DEMOS = (
    ("voce", "tension and cycles of the preset voce (seconds)"),
    ("norton", "creep at two stresses of the preset norton (seconds)"),
    ("burgers", "creep at two stresses and a relaxation of the preset burgers (a minute)"),
)
#: The components of the tables of curves (those of the comparisons)
COMPONENTS = ("11", "22", "33", "23", "31", "12")


def preset(name: str):
    """The behaviour of bricks of a preset (:data:`PRESETS`)."""
    from morphogen.behaviours import (
        ArmstrongFrederick,
        Behaviour,
        Isotropic,
        Mechanism,
        Norton,
        Voce,
    )

    if name in PRESET_FORMULAS:
        return Behaviour.from_formula(PRESET_FORMULAS[name], name=name)
    elastic = Isotropic(200e3, 0.3)
    if name == "voce":
        return Behaviour.chain(elastic, [Mechanism(250, isotropic=[Voce(150, 15)])], name="voce")
    if name == "chaboche":
        mechanism = Mechanism(200, flow=Norton(120, 6), isotropic=[Voce(80, 12)],
                              kinematic=[ArmstrongFrederick(40e3, 300)])  # fmt: skip
        return Behaviour.chain(elastic, [mechanism], name="chaboche")
    raise ValueError(f"preset: among {', '.join(n for n, _ in PRESETS)}")


def _law_fields(when: dict | None = None) -> list[Field]:
    """The fields of the behaviour of a form (shown when the fields of ``when`` have the
    values given)."""
    when = dict(when or {})

    def on(source):
        return {**when, "source": source}

    return [
        Field("source", "choice", "preset", label="behaviour", choices=SOURCES, when=when or None),
        Field(
            "preset",
            "choice",
            "chaboche",
            label="classic behaviour",
            choices=PRESETS,
            when=on("preset"),
            doc="stresses in MPa, times in s",
        ),
        Field(
            "formula",
            "str",
            "spring(200e3) - (slider(250) | spring(2e3))",
            label="rheological formula",
            when=on("formula"),
            doc="spring(E), dashpot(eta), slider(sy), norton(K, n); '-' in series, '|' in "
            "parallel, parentheses (spring(3e3) - dashpot(1e5): Maxwell)",
        ),
        Field(
            "config",
            "text",
            BRICKS_EXAMPLE,
            label="bricks",
            when=on("bricks"),
            doc="elasticity, mechanisms (yield, criterion, flow, isotropic, kinematic), kelvin, "
            "branches, expansion; or {rheology: formula, poisson}",
        ),
        Field(
            "kept",
            "item",
            label="behaviour of the workspace",
            items=("behaviour",),
            when=on("workspace"),
            doc="assembled or identified in this tab",
        ),
    ]


def _parse_mapping(text: str):
    import yaml

    try:
        return yaml.safe_load(str(text or ""))
    except yaml.YAMLError as exc:
        raise ValueError(f"bricks: not YAML nor JSON ({exc})") from exc


def law_of(p: dict, poisson: float = 0.3):
    """The behaviour of bricks of a form (:func:`_law_fields`)."""
    from morphogen.behaviours import Behaviour

    source = p.get("source") or "preset"
    if source == "preset":
        return preset(p["preset"])
    if source == "formula":
        if not str(p.get("formula") or "").strip():
            raise ValueError("rheological formula: required")
        return Behaviour.from_formula(p["formula"], poisson=poisson)
    if source == "bricks":
        spec = _parse_mapping(p.get("config"))
        for key in ("bricks", "behaviour", "law"):
            if isinstance(spec, dict) and key in spec:
                spec = spec[key]
        if spec is None:
            raise ValueError("bricks: required")
        return Behaviour.from_config(spec)
    if source == "workspace":
        item = p.get("kept")
        if not item:
            raise ValueError("behaviour of the workspace: required")
        material = item.get("material")
        if not isinstance(material, dict) or "bricks" not in material:
            raise ValueError(
                f"{item['title']}: not a behaviour of bricks (one assembled or identified in "
                "the tab Behaviours)"
            )
        return Behaviour.from_config(material["bricks"])
    raise ValueError(f"behaviour: among {', '.join(s for s, _ in SOURCES)}")


def _test_fields() -> list[Field]:
    return [
        Field("tests", "choices", ["tension", "cyclic"], choices=TESTS),
        Field("strain", "float", 0.05, doc="of the tension and of the shear"),
        Field("rate", "float", 1e-3, label="strain rate", unit="1/s"),
        Field("amplitude", "float", 0.01, label="amplitude of the cycles", doc="a strain"),
        Field("cycles", "int", 3),
        Field("stress", "float", 250.0, label="stress of the creep"),
        Field("hold", "float", 0.01, label="strain of the relaxation"),
        Field(
            "duration",
            "float",
            1e4,
            label="duration of the creep and relaxation",
            unit="s",
            doc="the load reached in a thousandth of it",
        ),
    ]


def tests_of(p: dict) -> list:
    """The tests of a form (:func:`_test_fields`)."""
    from morphogen.behaviours import creep, cyclic, relaxation, shear, tension

    out = []
    for name in p.get("tests") or ["tension"]:
        if name == "tension":
            out.append(tension(p["strain"], p["rate"]))
        elif name == "shear":
            out.append(shear(p["strain"], p["rate"]))
        elif name == "cyclic":
            out.append(cyclic(p["amplitude"], p["rate"], p["cycles"]))
        elif name == "creep":
            out.append(creep(p["stress"], p["duration"]))
        elif name == "relaxation":
            out.append(relaxation(p["hold"], p["duration"]))
    return out


def _slug(text: str) -> str:
    import re

    return re.sub(r"[^\w]+", "_", str(text)).strip("_").lower() or "test"


def _curves(ctx, responses, stem: str = "curves") -> None:
    """The curves of the responses, a table per test (``<stem>_<k>_<test>.csv``): the
    time, the strains and stresses (those of the comparisons: ``E11``..., ``S11``...) and
    the cumulated inelastic strain ``p``."""
    from morphogen.pipeline import write_rows

    for k, r in enumerate(responses):
        plastic = r.plastic
        rows = []
        for i, t in enumerate(r.times):
            row = {"time": float(t)}
            row.update({f"E{c}": float(r.strain[i, j]) for j, c in enumerate(COMPONENTS)})
            row.update({f"S{c}": float(r.stress[i, j]) for j, c in enumerate(COMPONENTS)})
            row["p"] = float(plastic[i])
            rows.append(row)
        write_rows(ctx.path(f"{stem}_{k + 1}_{_slug(r.experiment.label())}.csv"), rows)


def _parameter_rows(law) -> list[dict]:
    rows = []
    for name, (brick, attribute) in law.parameter_bricks().items():
        value = law.parameters()[name]
        kind = "expansion" if brick is None else type(brick).__name__
        rows.append({"parameter": name, "value": value, "brick": kind, "field": attribute})
    return rows


def _network(ctx, law, title: str) -> str:
    """The drawing of the behaviour as a network of springs, dashpots and sliders (a
    figure of the result) and its rheological formula when the formula builds it back."""
    from morphogen.behaviours import rheology

    try:
        drawing = rheology.svg(law, title=title, scale=1.8)
    except (ValueError, TypeError, KeyError):  # not drawn
        return ""
    ctx.path("network.svg").write_text(drawing, encoding="utf-8")
    ctx.figures.append({"title": "the bricks as a rheological network",
                        "url": ctx.url("network.svg")})  # fmt: skip
    return rheology.exact_formula(law) or ""


def _write_law(ctx, law, title: str) -> tuple[dict, list[str]]:
    """The behaviour written in the folder of the result: ``law.yaml`` (its bricks, the
    material of a configuration); returns its material and lines of text."""
    import yaml

    from morphogen._utils import to_jsonable

    config = to_jsonable(law.to_config())
    material = {"bricks": config}
    text = yaml.safe_dump({"materials": {1: material}}, sort_keys=False, allow_unicode=True)
    ctx.path("law.yaml").write_text(f"# {title}\n{text}", encoding="utf-8")
    lines = ["law.yaml, the material of a configuration (here, of phase 1):", "",
             *[f"    {line}" for line in text.splitlines()]]  # fmt: skip
    return material, lines


def _add_behaviour(ctx, law, material: dict, title: str) -> dict:
    """The behaviour joins the workspace (B): the folder of the result is its item."""
    from morphogen.gui.api import behaviour_summary

    _, info = behaviour_summary(material)
    item = ctx.session.add(ctx.key, "behaviour", title, material=material, info=info)
    return ctx.session.public(item)


def _assembly(law) -> str:
    from morphogen.behaviours.calibration import structure

    return structure(law)


@tool(
    "brick_catalogue",
    "behaviours",
    "Catalogue of the bricks",
    "The bricks of which the behaviours are assembled, with their parameters and what they "
    "do: the elasticities, the criteria, the flow rules, the isotropic and kinematic "
    "hardenings, the Kelvin units and the dashpots, and the elements of the rheological "
    "formulas (spring, dashpot, slider, norton) with the bricks they make.",
    [
        Field(
            "kind",
            "choice",
            "all",
            label="bricks",
            choices=(
                ("all", "all of them"),
                ("elasticity", "elasticities"),
                ("criterion", "criteria"),
                ("flow", "flow rules"),
                ("isotropic", "isotropic hardenings"),
                ("kinematic", "kinematic hardenings"),
                ("other", "Kelvin units, dashpots and the elements of the formulas"),
            ),
        )
    ],
    order=1,
    menu="Assemble",
)
def brick_catalogue(p: dict, ctx) -> dict:
    rows = [r for r in catalogue() if p["kind"] in ("all", r["kind"])]
    ctx.table(rows, "bricks", "the bricks", shown=len(rows))
    counts: dict = {}
    for r in rows:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    return {"values": {"bricks": len(rows), **counts}, "title": "Catalogue of the bricks"}


def catalogue() -> list[dict]:
    """The bricks: their ``kind``, ``name`` (the key of their configuration), ``class``,
    ``parameters`` (the names of :meth:`~morphogen.behaviours.Behaviour.parameters`), what
    they do (the first sentence of their documentation)."""
    import inspect

    from morphogen.behaviours import bricks as bk
    from morphogen.behaviours import rheology

    def sentence(obj) -> str:
        doc = " ".join(inspect.getdoc(obj).split()) if inspect.getdoc(obj) else ""
        return doc.split(". ")[0].rstrip(".") if doc else ""

    def params(cls) -> str:
        symbols = getattr(cls, "SYMBOLS", {}) or {}
        return ", ".join(symbols.get(n, n) for n in getattr(cls, "PARAMS", ()))

    out = []
    elastic = [bk.Isotropic, bk.ShearBulk, bk.Cubic, bk.Anisotropic]
    groups = (("elasticity", {c.__name__.lower(): c for c in elastic}), ("criterion", bk.CRITERIA),
              ("flow", bk.FLOWS), ("isotropic", bk.ISOTROPIC), ("kinematic", bk.KINEMATIC),
              ("other", {"kelvin": bk.Kelvin, "dashpot": bk.Dashpot}))  # fmt: skip
    for kind, table in groups:
        for key, cls in table.items():
            out.append({"kind": kind, "name": key, "class": cls.__name__,
                        "parameters": params(cls), "what": sentence(cls)})  # fmt: skip
    out.append({"kind": "other", "name": "mechanism", "class": "Mechanism",
                "parameters": "R0 (and those of its bricks)",
                "what": sentence(bk.Mechanism)})  # fmt: skip
    for name, names in rheology.ELEMENTS.items():
        out.append({"kind": "other", "name": f"{name}({', '.join(names)})",
                    "class": "formula element", "parameters": ", ".join(names),
                    "what": _ELEMENTS[name]})  # fmt: skip
    return out


_ELEMENTS = {
    "spring": "an elasticity in series, or a backstress (Prager) beside a slider",
    "dashpot": "a viscous flow in series, a Kelvin unit beside a spring, a viscous flow "
    "beside a slider",
    "slider": "a plastic mechanism of yield stress sy (Saint-Venant)",
    "norton": "a nonlinear dashpot, deps/dt = (sigma / K)^n: a creep mechanism",
}


@tool(
    "brick_law",
    "behaviours",
    "A behaviour of bricks",
    "A behaviour assembled from bricks — a behaviour to start from, a rheological formula "
    "of springs, dashpots and sliders, the configuration of its bricks or a behaviour of "
    "the workspace — with its equations, its parameters, "
    "its drawing as a network and its responses to the tests of a material point "
    "(tension, cycles, creep, relaxation, shear). It joins the workspace (B) for the phases "
    "of the other tabs, written as the material of a configuration (law.yaml).",
    [
        *_law_fields(),
        Field(
            "poisson",
            "float",
            0.3,
            label="Poisson's ratio",
            doc="of the springs and linear dashpots of a formula",
        ),
        Field("name", "str", "", doc="of the behaviour (blank: that of its bricks)"),
        *_test_fields(),
    ],
    order=2,
    groups=(("Behaviour", "source"), ("Tests of a material point", "tests")),
    menu="Assemble",
)
def brick_law(p: dict, ctx) -> dict:
    from dataclasses import replace

    from morphogen.behaviours.experiments import plot_responses

    law = law_of(p, poisson=p["poisson"])
    if p.get("name"):
        law = replace(law, name=str(p["name"]))
    title = law.name or _assembly(law)
    ctx.progress(0.05, "the bricks")
    formula = _network(ctx, law, title)
    tests = tests_of(p)
    responses = []
    for k, test in enumerate(tests):
        ctx.progress(0.1 + 0.8 * k / max(len(tests), 1), test.label())
        responses.append(test.run(law))
    if responses:
        ctx.figure(plot_responses(responses, title=title), "responses", "responses to the tests")
        _curves(ctx, responses)
    ctx.table(_parameter_rows(law), "parameters", "the parameters of the bricks", shown=60)
    material, lines = _write_law(ctx, law, title)
    young, poisson = law.elastic_constants()
    values = {
        "assembly": _assembly(law),
        "parameters": law.count(),
        "E (instantaneous)": young,
        "ν (instantaneous)": round(poisson, 6),
        "rate-dependent": "yes" if law.viscous else "no",
    }
    failed = [r.experiment.label() for r in responses if r.failed]
    if failed:
        values["tests not completed"] = ", ".join(failed)
    for r in responses:
        _x, y, _, yl = r.axes()
        if len(y) and math.isfinite(float(y[-1])):
            values[f"{r.experiment.label()}: final {yl}"] = float(y[-1])
    text = "\n".join([f"# {title}", "", "Equations:", "",
                      *[f"    {line}" for line in law.describe()], "",
                      *([f"Rheological formula: {formula}", ""] if formula else []),
                      *lines]) + "\n"  # fmt: skip
    ctx.path("README.md").write_text(text, encoding="utf-8")
    item = _add_behaviour(ctx, law, material, f"bricks: {title}")
    return {"values": values, "text": text, "items": [item], "title": title}


@tool(
    "brick_identify",
    "behaviours",
    "Identification on curves",
    "A behaviour of bricks identified on curves (one or several tests: tension, cycles, "
    "creep, relaxation, any history): the parameters of a given assembly (least squares on "
    "the curves, with their standard errors and correlations), or the bricks themselves "
    "with their parameters (a search that adds, brick after brick, the one that explains "
    "the curves best, an information criterion weighing the error against the number of "
    "parameters). The data: files of columns (time, strain, stress), columns pasted, or "
    "the synthetic tests of a known behaviour. It joins the workspace (B).",
    [
        Field(
            "data",
            "choice",
            "demo",
            choices=(
                ("files", "data files"),
                ("pasted", "the columns of a test, pasted"),
                ("demo", "the synthetic tests of a known behaviour (a demonstration)"),
            ),
        ),
        Field(
            "files",
            "text",
            "",
            label="data files",
            when={"data": "files"},
            doc="their paths, one per line: CSV (or columns separated by blanks or "
            "semicolons) of a header naming time, strain, stress (temperature)",
        ),
        Field(
            "pasted",
            "text",
            "",
            label="columns",
            when={"data": "pasted"},
            doc="a header line (time, strain, stress) and the rows of numbers of one test",
        ),
        Field(
            "demo",
            "choice",
            "voce",
            label="demonstration",
            choices=DEMOS,
            when={"data": "demo"},
        ),
        Field(
            "noise",
            "float",
            0.01,
            when={"data": "demo"},
            doc="of the synthetic measures, relative to their largest value",
        ),
        Field(
            "control",
            "choice",
            "auto",
            when={"data": ["files", "pasted"]},
            choices=(
                ("auto", "the strain, unless the test is a creep"),
                ("strain", "the strain (the stress measured)"),
                ("stress", "the stress (the strain measured)"),
            ),
        ),
        Field(
            "kind",
            "choice",
            "auto",
            label="kind of test",
            when={"data": ["files", "pasted"]},
            choices=(
                ("auto", "from the columns"),
                *((k, k) for k in ("tension", "cyclic", "creep", "relaxation", "history")),
            ),
        ),
        Field(
            "rate",
            "float",
            1e-3,
            label="strain rate",
            unit="1/s",
            when={"data": ["files", "pasted"]},
            doc="of the data without times",
        ),
        Field("component", "choice", "11", choices=COMPONENTS, when={"data": ["files", "pasted"]}),
        Field(
            "scale_strain",
            "float",
            1.0,
            label="factor of the strains",
            when={"data": ["files", "pasted"]},
            doc="0.01 for strains in percent",
        ),
        Field(
            "scale_stress",
            "float",
            1.0,
            label="factor of the stresses",
            when={"data": ["files", "pasted"]},
        ),
        Field(
            "mode",
            "choice",
            "discover",
            label="identify",
            choices=(
                ("discover", "the bricks and their parameters"),
                ("fit", "the parameters of a behaviour"),
            ),
        ),
        *_law_fields({"mode": "fit"}),
        Field(
            "free",
            "str",
            "",
            label="parameters identified",
            when={"mode": "fit"},
            doc="their names, separated by commas (E, R0, K, n, Q1, b1, C1, D1...; blank: "
            "those of the inelastic bricks)",
        ),
        Field(
            "moves",
            "choices",
            [],
            label="bricks that may be added",
            choices=MOVES,
            when={"mode": "discover"},
            doc="none chosen: all of them, the viscous ones when the tests tell a time",
        ),
        Field(
            "criterion",
            "choice",
            "bic",
            when={"mode": "discover"},
            choices=(
                ("bic", "Bayesian information criterion (Schwarz)"),
                ("aicc", "Akaike's criterion corrected for small samples"),
                ("aic", "Akaike's criterion"),
            ),
        ),
        Field(
            "poisson",
            "float",
            0.3,
            label="Poisson's ratio",
            doc="of the elasticity found, and of the springs of a formula",
        ),
        Field(
            "method",
            "choice",
            "trust_region",
            label="optimizer",
            when={"mode": "fit"},
            choices=(
                ("trust_region", "trust region (Levenberg-Marquardt within bounds)"),
                ("nelder_mead", "simplex of Nelder and Mead (no derivatives)"),
                ("evolution", "differential evolution (global), then the trust region"),
            ),
        ),
        Field(
            "max_evaluations",
            "int",
            0,
            label="simulations at most",
            doc="0: the default of the optimizer (100; 200 per parameter for the simplex, "
            "500 for the evolution; 40 for each candidate of the search)",
        ),
    ],
    order=3,
    groups=(
        ("Data", "data"),
        ("Reading the data", "control", True),
        ("Identification", "mode"),
    ),
    menu="Identify",
)
def brick_identify(p: dict, ctx) -> dict:
    from morphogen.behaviours import calibrate, discover
    from morphogen.behaviours.calibration import default_free, structure
    from morphogen.behaviours.calibration import plot as plot_fit

    experiments, origin = _data(p, ctx)
    for k, e in enumerate(experiments):  # the data as read, beside the result
        e.to_csv(ctx.path(f"data_{k + 1}_{_slug(e.label())}.csv"))
    if p["mode"] == "fit":
        law = law_of(p, poisson=p["poisson"])
        free = [n.strip() for n in str(p.get("free") or "").replace(";", ",").split(",")]
        free = [n for n in free if n] or None
        ctx.progress(0.02, f"the parameters of {structure(law)}")
        method = p.get("method") or "trust_region"
        given = int(p.get("max_evaluations") or 0)
        k = len(free) if free else len(default_free(law))
        limit = max(given or {"nelder_mead": 200 * k, "evolution": 500 * k}.get(method, 100), 2)

        def report(evaluation, error):
            ctx.progress(min(0.05 + 0.9 * evaluation / limit, 0.95),
                         f"simulation {evaluation}: error {error:.4g}")  # fmt: skip

        fit = calibrate(law, experiments, free, method=method, max_evaluations=given or None,
                        callback=report)  # fmt: skip
        found = None
    else:
        count = [0]

        def report(text):
            count[0] += 1
            ctx.progress(min(0.03 + 0.02 * count[0], 0.95), text)

        found = discover(experiments, moves=list(p.get("moves") or []) or None,
                         poisson=p["poisson"], criterion=p["criterion"],
                         callback=report)  # fmt: skip
        fit = found.best
    law = fit.law
    assembly = structure(law)
    ctx.figure(plot_fit(found if found is not None else fit, title=assembly), "fit",
               "the curves and the responses identified")  # fmt: skip
    _curves(ctx, fit.responses)
    rows = []
    for name in fit.free:
        se = fit.standard_errors.get(name, math.nan)
        value = fit.values[name]
        relative = abs(se / value) if value and math.isfinite(se) else math.nan
        rows.append({"parameter": name, "start": fit.start[name], "found": value,
                     "standard error": se, "relative": relative})  # fmt: skip
    ctx.table(rows, "parameters", "the parameters identified", shown=len(rows))
    if found is not None:
        tried = [{k: r[k] for k in ("round", "brick", "assembly", "parameters", "error",
                                    "criterion")} | {"path": "yes" if r.get("kept") else ""}
                 for r in found.tried]  # fmt: skip
        ctx.table(tried, "search", "the assemblies tried", shown=len(tried))
    formula = _network(ctx, law, assembly)
    title = f"{assembly} (identified)"
    material, lines = _write_law(ctx, law, title)
    summary = found.summary() if found is not None else fit.summary()
    ctx.path("identification.json").write_text(json.dumps(_jsonable(summary), indent=1),
                                               encoding="utf-8")  # fmt: skip
    values = {
        "data": origin,
        "tests": len(experiments),
        "points": fit.n_points,
        "assembly": assembly,
        "parameters identified": fit.k,
    }
    if found is not None:  # the error of the elasticity the search starts from
        values["relative error of the elastic start"] = found.path[0].error
        values["assemblies tried"] = len(found.tried)
    else:
        values["relative error at the start"] = fit.initial_error
    criterion = found.criterion if found is not None else "bic"
    values.update({"relative error": fit.error, f"criterion {criterion}": fit.criterion(criterion),
                   "simulations": fit.evaluations})  # fmt: skip
    bad = fit.poorly_determined()
    if bad:
        values["poorly determined"] = ", ".join(bad)
    pairs = fit.correlated()
    if pairs:
        values["correlated"] = ", ".join(f"{a}-{b} ({c:+.2f})" for a, b, c in pairs)
    text = "\n".join([f"# {title}", "", "Parameters:", "",
                      *[f"    {line}" for line in fit.table().splitlines()], "",
                      *(["The search of the bricks:", "",
                         *[f"    {line}" for line in found.table().splitlines()], ""]
                        if found is not None else []),
                      "Equations:", "", *[f"    {line}" for line in law.describe()], "",
                      *([f"Rheological formula: {formula}", ""] if formula else []),
                      *lines]) + "\n"  # fmt: skip
    ctx.path("README.md").write_text(text, encoding="utf-8")
    item = _add_behaviour(ctx, law, material, f"bricks: {title}")
    return {"values": values, "text": text, "items": [item], "title": title}


@tool(
    "dynamic_test",
    "behaviours",
    "Viscoelasticity from a dynamic test",
    "The storage and loss moduli of a dynamic mechanical analysis (DMA) at one temperature: "
    "whether they agree, as those of any linear viscoelastic solid do (the relations of Kramers "
    "and Kronig), then the isotropic viscoelastic material that they give, a Prony series, at a "
    "constant Poisson's ratio or a constant bulk modulus (theory notes §494). It joins the "
    "workspace (B).",
    [
        Field("table", "text", label="table (CSV)", required=True,
              doc="columns named frequency (Hz; or omega, in rad/s), storage and loss (or tan "
                  "delta)"),
        Field("modulus", "choice", "young", label="modulus measured", choices=(
            ("young", "Young's (tension, bending)"), ("shear", "shear (shear, torsion)"))),
        Field("hypothesis", "choice", "poisson", label="lateral strain", choices=(
            ("poisson", "a constant Poisson's ratio"), ("bulk", "a constant bulk modulus"))),
        Field("poisson", "float", 0.4, label="Poisson's ratio", when={"hypothesis": "poisson"}),
        Field("bulk", "float", label="bulk modulus", when={"hypothesis": "bulk"},
              doc="in the unit of the moduli of the table"),
        Field("tolerance", "float", 0.05, doc="the relative accuracy of the moduli"),
    ],
    order=4,
    menu="Identify",
)  # fmt: skip
def dynamic_test(p: dict, ctx) -> dict:
    import numpy as np
    import yaml
    from matplotlib.figure import Figure

    from morphogen._utils import to_jsonable
    from morphogen.homogenization.dynamic_tests import parse_dynamic_test

    test = parse_dynamic_test(p["table"], modulus=p["modulus"])
    check = test.check(p["tolerance"])
    if p["hypothesis"] == "bulk" and p["bulk"] is None:
        raise ValueError("bulk: the bulk modulus")
    law = test.material(**{p["hypothesis"]: p[p["hypothesis"]]})
    series, omega = test.series(), test.omega
    fit = series.complex(omega)
    ctx.table([{"frequency (Hz)": f, "storage modulus": a, "loss modulus": b, "storage, fitted":
                c.real, "loss, fitted": c.imag, "local ratio": r} for f, a, b, c, r in
               zip(test.frequencies, test.storage, test.loss, fit, check.local, strict=True)],
              "moduli", "the moduli and the series")  # fmt: skip
    ctx.table([{"modulus": name, "weight": w, "time (s)": tau} for name in ("shear", "bulk")
               for w, tau in getattr(law.viscoelasticity, name, ())],
              "series", "the terms of the series over the instantaneous moduli")  # fmt: skip
    fig = Figure(figsize=(5.8, 4.0), layout="constrained")
    ax = fig.subplots()
    fine = np.geomspace(omega[0], omega[-1], 200)
    for k, (name, values, part) in enumerate(
        (("storage", test.storage, np.real), ("loss", test.loss, np.imag))
    ):
        ax.loglog(test.frequencies, values, "o", color=f"C{k}", label=name)
        ax.loglog(fine / (2.0 * np.pi), part(series.complex(fine)), color=f"C{k}", lw=1.2)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("modulus")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, frameon=False)
    ctx.figure(fig, "moduli", "the moduli measured and the series")
    config = to_jsonable(law.to_config())
    lines = yaml.safe_dump({"materials": {1: config}}, sort_keys=False, allow_unicode=True)
    ctx.path("law.yaml").write_text(lines, encoding="utf-8")
    low, high = test.times
    values = {
        "the moduli agree": "yes" if check.consistent else "no",
        "largest error on the storage modulus": check.storage,
        "largest error on the loss modulus": check.loss,
        "E (instantaneous)": law.young,
        "ν (instantaneous)": law.poisson,
        "relaxation known from (s)": low,
        "to (s)": high,
    }
    item = _add_behaviour(ctx, law, config, "viscoelasticity of a dynamic test")
    text = f"{check.text()}\n\nlaw.yaml, the material of a configuration (phase 1):\n\n{lines}"
    return {"values": values, "text": text, "items": [item]}


def _jsonable(value):
    """Numbers that are not finite as None (the JSON of the identification)."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item") and callable(value.item):  # numpy scalars
        return _jsonable(value.item())
    return value


def _data(p: dict, ctx) -> tuple[list, str]:
    """The tests of the identification: from data files, from the columns pasted, or the
    synthetic tests of a demonstration (:data:`DEMOS`); and where they come from."""
    from pathlib import Path

    from morphogen.behaviours import Experiment

    options = {
        "control": None if p.get("control") in (None, "auto") else p["control"],
        "kind": None if p.get("kind") in (None, "auto") else p["kind"],
        "rate": p.get("rate"),
        "component": p.get("component") or "11",
        "scale_strain": p.get("scale_strain") or 1.0,
        "scale_stress": p.get("scale_stress") or 1.0,
    }
    data = p.get("data") or "demo"
    if data == "files":
        paths = [line.strip().strip('"') for line in str(p.get("files") or "").splitlines()]
        paths = [Path(s).expanduser() for s in paths if s]
        if not paths:
            raise ValueError("data files: their paths, one per line")
        missing = [str(s) for s in paths if not s.is_file()]
        if missing:
            raise ValueError(f"data files: not found {', '.join(missing)}")
        return [Experiment.from_csv(s, **options) for s in paths], f"{len(paths)} files"
    if data == "pasted":
        text = str(p.get("pasted") or "").strip()
        if not text:
            raise ValueError("columns: a header line and the rows of numbers")
        target = ctx.path("pasted.csv")
        target.write_text(text + "\n", encoding="utf-8")
        return [Experiment.from_csv(target, name="pasted", **options)], "columns pasted"
    name = p.get("demo") or "voce"
    return demo_tests(name, p.get("noise") or 0.0), f"demonstration {name}"


def demo_tests(name: str, noise: float = 0.01, seed: int = 0) -> list:
    """The synthetic tests of a demonstration (:data:`DEMOS`): the responses of a preset
    with a noise of ``noise`` times their largest value."""
    from dataclasses import replace

    import numpy as np

    from morphogen.behaviours import creep, cyclic, relaxation, tension

    if name == "norton":
        law = preset("norton")
        tests = [creep(250.0, 1e4, points=30), creep(300.0, 1e4, points=30)]
    elif name == "voce":
        law = preset("voce")
        tests = [tension(0.04, 1e-3, points=30), cyclic(0.008, 1e-3, cycles=2, points=6)]
    elif name == "burgers":
        law = preset("burgers")
        tests = [creep(20.0, 2e3, points=30), creep(40.0, 2e3, points=30),
                 relaxation(0.01, 2e3, points=30)]  # fmt: skip
    else:
        raise ValueError(f"demonstration: among {', '.join(n for n, _ in DEMOS)}")
    # a hundred steps a test: the measures are those of the same integration
    tests = [replace(t, substeps=max(1, math.ceil(100 / (t.n_points - 1)))) for t in tests]
    rng = np.random.default_rng(seed)
    out = []
    for test in tests:
        measured = np.asarray(test.run(law).response, dtype=float)
        scale = float(np.nanmax(np.abs(measured))) or 1.0
        measured = measured + float(noise) * scale * rng.standard_normal(measured.size)
        measured[0] = 0.0 if test.values[0] == 0 else measured[0]
        out.append(test.with_measured(tuple(measured)))
    return out
