"""Material files of Z-mat (the material library of Z-set: ARMINES, ONERA, Transvalor) read
into morphoGen's materials, and what of that library morphoGen covers (:data:`COVERAGE`).

A material file of Z-mat assembles a behaviour from bricks (Besson, Cailletaud, Chaboche &
Forest, *Non-linear mechanics of materials*, 2010)::

    ***behavior gen_evp
     **elasticity isotropic
        young 200000.
        poisson 0.3
     **thermal_strain isotropic
        alpha 1.2e-5
     **potential gen_evp ev
       *criterion mises
       *flow norton
          n 7.
          K 400.
       *kinematic nonlinear
          C 15000.
          D 300.
       *isotropic constant
          R0 130.
    ***return

:func:`write_zmat` writes the elastic, von Mises and porous materials of morphoGen as such
files (a behaviour identified on the response of a morphology, for Z-set).

:func:`read_zmat` reads the behaviours ``gen_evp`` and ``reduced_plastic`` (an elasticity,
a thermal strain, potentials with their criterion, flow, isotropic and kinematic
hardening), ``porous_plastic`` (porous potentials: a porous criterion, a flow, an isotropic
hardening, a nucleation; coefficients that depend on the porosity as tables, ``fs = f``;
the initial porosity from ``*initialize_variable``) and ``linear_elastic``; comments start
with ``%``. :func:`zmat_material` turns one into a
:class:`~morphogen.homogenization.materials.Material`:

* integrated by morphoGen's own kernels (finite elements, FFT, GPU), as
  :class:`~morphogen.homogenization.behaviours.Plasticity`, when it is one potential with
  the von Mises criterion, a Norton flow or time-independent plasticity, an isotropic
  hardening ``constant``, ``linear``, ``nonlinear``, ``linear_nonlinear`` or
  ``nonlinear_sum`` (three saturating terms at most, without softening) and kinematic
  hardening ``linear`` (Prager) or ``nonlinear`` (Armstrong-Frederick, four at most), on
  an isotropic elasticity (elastic behaviours: any elasticity);
* ``porous_plastic`` by morphoGen's kernels (on the CPU), as
  :class:`~morphogen.homogenization.porous.PorousPlasticity`: one porous potential with
  the criterion ``gurson`` (``q1``, ``q2``, ``q3 = q1²`` as in Z-mat, the effective
  porosity ``fs``: the porosity, or a table of it, Tvergaard and Needleman's coalescence),
  ``rousselier``, ``modified_rousselier`` or ``elliptic`` (``C``, ``F``: numbers or tables
  of the porosity; Abouaf's compaction), a Norton or rate-independent flow, the isotropic
  hardenings of gen_evp and the nucleation ``constant``, ``gaussian`` or ``exponential``
  (with its threshold ``yield``), the kinematic hardening of gen_evp (``*kinematic linear``
  and ``nonlinear``, four at most) with the criteria ``gurson`` and ``elliptic``, on an
  isotropic elasticity; the modifiers of finite
  strains (``lagrange_rotate_no_J``...) give way to morphoGen's logarithmic strains, chosen
  by the solver;
* the other behaviours ``gen_evp`` and ``reduced_plastic`` by the compiled kernels of
  the behaviours of bricks (:func:`zmat_bricks`, :mod:`morphogen.behaviours`): several
  potentials (the multi-mechanism models), Hill's criterion, the flows ``hyperbolic``,
  ``double_norton``, ``norton_exp`` and ``strain_hardening``, the isotropic hardenings
  with softening and ``power_law``, the kinematic hardening ``nonlinear_evrad``, on any
  elasticity;
* otherwise, as an MFront behaviour (:func:`zmat_mfront_source`, the brick
  ``StandardElastoViscoPlasticity``: Hill's criterion, the flows ``hyperbolic``,
  ``double_norton``, ``norton_exp``, ``strain_hardening`` (as user-defined
  viscoplastic flows), ``power_law`` and tabulated isotropic hardening, softening,
  ``nonlinear_evrad`` (Burlet-Cailletaud), several potentials), written in a cache folder
  and compiled by MFront, integrated by MGIS (:mod:`morphogen.homogenization.mfront`).

Conventions: the tensors of Z-set have the components (11, 22, 33, 12, 23, 31), so that the
coefficients ``hill1`` ... ``hill6`` of its Hill criterion, ``sqrt(3/2 s : M : s)`` with
``M`` diagonal on the deviator ``s`` (von Mises when they are all 1), become those of TFEL,
whose Hill stress is ``F (s11 - s22)^2 + G (s22 - s33)^2 + H (s33 - s11)^2 + 2 L s12^2 + 2 M
s13^2 + 2 N s23^2`` (not the order of Hill's paper): ``L = 3/2 hill4``, ``M = 3/2 hill6``,
``N = 3/2 hill5``, and ``F``, ``G``, ``H`` giving the same normal terms (checked by the yield
stresses in tension and in each shear); the reference temperature of the thermal strain is
morphoGen's natural
state (the loading paths give changes of temperature). Coefficients depending on the
temperature or other variables, interactions between potentials, damage and the other
models are not translated: :data:`COVERAGE` lists them with what morphoGen offers instead.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen._version import __version__

#: Behaviours of Z-mat read by :func:`read_zmat`
BEHAVIOURS = ("gen_evp", "reduced_plastic", "linear_elastic", "porous_plastic",
              "linear_viscoelastic")  # fmt: skip
#: The keywords of linear_viscoelastic: its moduli, and its terms (Z-set Materials manual,
#: 10.5)
_VISCOELASTIC_MODULI = {"k0": "K0", "k_inf": "K_inf", "g0": "G0", "g_inf": "G_inf"}
_VISCOELASTIC_TERMS = {"shear", "volumic"}
#: Options of porous_plastic that change nothing in morphoGen (outputs and numerics)
_POROUS_HARMLESS = {"no_c_trick", "save_d", "save_l", "bifurcation_d", "bifurcation_l",
                    "perturbation", "additional_var_aux"}  # fmt: skip
#: Options of porous_plastic that morphoGen does not translate
_POROUS_OPTIONS = {"hf", "hp", "broken_behavior", "adiabatic_heating", "coefficient"}
#: The types of ``**elasticity`` and ``**thermal_strain`` (Z-set Materials manual, 13.8 and
#: 13.112): written after the keyword, the coefficients may follow on the same line
_ELASTICITIES = {"isotropic", "cubic", "transverse", "orthotropic", "anisotropic", "diagonal"}
_THERMAL_STRAINS = {"isotropic", "anisotropic"}
#: The bricks of a gen_evp potential that morphoGen translates and their coefficients (the
#: manual, chapter 13: CRITERION, FLOW, ISOTROPIC, KINEMATIC); ``None``: numbered terms
_KNOWN = {
    "criterion": {
        "mises": set(),
        "hill": {f"hill{i}" for i in range(1, 7)},
        "linear_drucker_prager": {
            "friction_angle",
            "dilatation_angle",
            "K",
            "use_sigma_c",
            "use_sigma_t",
            "use_cohesion",
        },
    },
    "flow": {
        "plasticity": set(),
        "norton": {"K", "n"},
        "hyperbolic": {"eps0", "K", "n", "m", "cutoff"},
        "double_norton": {"K", "n1", "K2", "n2"},
        "norton_exp": {"K", "n", "alpha"},
        "strain_hardening": {"K", "n", "m", "v0"},
        "sellars_tegart": {"de0", "m", "sigma0"},
        "modified_visco": {"K0", "Q", "b", "n", "alpha"},
    },
    "isotropic": {
        "constant": {"R0"},
        "linear": {"R0", "H"},
        "power_law": {"R0", "K", "e0", "n"},
        "nonlinear": {"R0", "Q", "b"},
        "linear_nonlinear": {"R0", "H", "Q", "b"},
        "nonlinear_sum": None,
        "linear_pp": {"R0", "H", "Ru"},
        "by_point": {"points"},
    },
    "kinematic": {
        "linear": {"C"},
        "nonlinear": {"C", "D", "M", "m"},
        "nonlinear_phi": {"C", "D", "phim", "omega"},
        "nonlinear_evrad": {"C", "D", "eta"},
    },
}
#: Other names of these bricks in the manual: the same equations
_ALIASES = {
    ("isotropic", "iso_linear"): "linear",
    ("isotropic", "nonlinear_v2"): "nonlinear",
    ("isotropic", "nonlinear_double"): "nonlinear_sum",
    ("kinematic", "nonlinear_ai"): "nonlinear",
    ("kinematic", "armstrong_frederick"): "nonlinear",
}
#: The bricks of a potential without a type: the defaults of gen_evp
_DEFAULT_KIND = {"criterion": "mises", "flow": "plasticity", "isotropic": "constant",
                 "kinematic": "nonlinear"}  # fmt: skip


@dataclass
class ZmatPotential:
    """A potential of a ``gen_evp`` behaviour, or a porous potential of a
    ``porous_plastic`` one: its name and bricks ``(type, coefficients)``: criterion (or
    porous criterion), flow, isotropic and kinematic hardening (lists), and for porous
    potentials the nucleation ``(type, coefficients, crack_like)`` and the shear anisotropy."""

    name: str
    criterion: tuple = ("mises", {})
    flow: tuple = ("plasticity", {})
    isotropic: list = field(default_factory=list)
    kinematic: list = field(default_factory=list)
    porous: bool = False
    nucleation: tuple | None = None
    shear_anisotropy: tuple | None = None


@dataclass
class ZmatBehaviour:
    """A behaviour of a material file of Z-mat: its type, elasticity and thermal strain
    ``(type, coefficients)`` and potentials; its modifier (``lagrange_rotate``...), the
    values of ``*initialize_variable`` and the other options (``**name`` -> lines); for
    ``linear_viscoelastic``, its moduli and terms: ``{"K0": ..., "K_inf": ..., "G0": ...,
    "G_inf": ..., "shear": [(tau, omega), ...], "volumic": [...]}``."""

    kind: str
    elasticity: tuple
    thermal_strain: tuple | None = None
    potentials: list = field(default_factory=list)
    modifier: str = ""
    initial: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)
    viscoelastic: dict = field(default_factory=dict)


def _number(token: str, where: str) -> float:
    try:
        return float(token.replace("D", "e").replace("d", "e"))
    except ValueError:
        raise ValueError(
            f"zmat: {where}: {token!r} is not a number (coefficients depending on the "
            "temperature, tables and functions are not translated)"
        ) from None


def _coefficients(lines: list[list[str]], where: str) -> dict:
    """``name value`` pairs (several per line allowed)."""
    out: dict = {}
    for tokens in lines:
        if len(tokens) % 2:
            raise ValueError(f"zmat: {where}: coefficients come as 'name value' pairs: {tokens}")
        for name, value in zip(tokens[0::2], tokens[1::2], strict=True):
            out[name] = _number(value, f"{where}.{name}")
    return out


def _brick_coefficients(lines: list[list[str]], where: str) -> dict:
    """The coefficients of a brick: ``name value`` pairs, and options alone on their line
    (``use_sigma_c``: ``True``)."""
    out: dict = {}
    for tokens in lines:
        if len(tokens) == 1 and not _is_number(tokens[0]):
            out[tokens[0]] = True
        else:
            out.update(_coefficients([tokens], where))
    return out


def _canonical(key: str, kind: str, c: dict, where: str) -> tuple[str, dict]:
    """A brick of a gen_evp potential under the name of :data:`_KNOWN` (its aliases, the
    coefficients ``hilla`` ... ``hillf`` of Hill's criterion, ``norton_hardening``), its
    coefficients checked: none unknown, none dropped. Other bricks are left as they are,
    for the translators to refuse."""
    kind = _ALIASES.get((key, kind), kind)
    if key == "criterion" and kind == "hill":
        c = {(f"hill{'abcdef'.index(k[4]) + 1}" if re.fullmatch(r"hill[a-f]", k) else k): v
             for k, v in c.items()}  # fmt: skip
    if key == "flow" and kind == "norton_hardening":  # (f / (K0 + K (1 - e^-bv)))^n
        _check_known(c, where, {"K0", "K", "b", "n"})
        c = {"K0": _get(c, where, "K0"), "Q": _get(c, where, "K"), "b": _get(c, where, "b"),
             "n": _get(c, where, "n"), "alpha": 0.0}  # fmt: skip
        kind = "modified_visco"
    known = _KNOWN.get(key, {})
    if kind in known:
        if known[kind] is None:  # nonlinear_sum: R0, Q1, b1, Q2, b2...
            bad = [k for k in c if k != "R0" and not re.fullmatch(r"[Qb]\d+", k)]
            ids = {k[1:] for k in c if re.fullmatch(r"[Qb]\d+", k)}
            if bad or any(f"Q{i}" not in c or f"b{i}" not in c for i in ids):
                raise ValueError(f"zmat: {where}: R0 and pairs Q1, b1, Q2, b2..., got {sorted(c)}")
        else:
            _check_known(c, where, known[kind])
    return kind, c


def _by_point(lines: list[list[str]], where: str) -> dict:
    """``*isotropic by_point``: rows ``sigeq epcum`` (the radius of the criterion at the
    cumulated strain), under a heading that names the columns (by default in this order),
    as ``{"points": [(p, sigeq)...]}`` sorted by ``p``."""
    columns, rows = ["sigeq", "epcum"], []
    for tokens in lines:
        if not all(map(_is_number, tokens)):
            names = [t.lower() for t in tokens]
            strains = {"epcum", "evcum", "p"}
            if rows or len(names) != 2 or "sigeq" not in names or not strains & set(names):
                raise ValueError(f"zmat: {where}: a heading 'sigeq epcum', then rows, got {tokens}")
            columns = ["sigeq" if n == "sigeq" else "epcum" for n in names]
            continue
        if len(tokens) != 2:
            raise ValueError(f"zmat: {where}: rows of two numbers (sigeq, epcum), got {tokens}")
        row = dict(zip(columns, (_number(t, where) for t in tokens), strict=True))
        rows.append((row["epcum"], row["sigeq"]))
    if len(rows) < 2:
        raise ValueError(f"zmat: {where}: at least two points")
    return {"points": sorted(rows)}


def _flow_sum(lines: list[list[str]], where: str) -> tuple[str, dict]:
    """``*flow flow_sum``: flows whose rates add, each a type on its line and its
    coefficients; one or two Norton flows become ``norton`` and ``double_norton``."""
    flows: list = []
    for tokens in lines:
        if len(tokens) % 2 and not _is_number(tokens[0]):
            flows.append([tokens[0].lower(), [tokens[1:]] if len(tokens) > 1 else []])
        elif not flows:
            raise ValueError(f"zmat: {where}: the type of a flow first, got {tokens}")
        else:
            flows[-1][1].append(tokens)
    terms = [_canonical("flow", k, _brick_coefficients(rows, f"{where} {k}"), f"{where} {k}")
             for k, rows in flows]  # fmt: skip
    if terms and all(k == "norton" for k, _ in terms) and len(terms) <= 2:
        if len(terms) == 1:
            return terms[0]
        (_, a), (_, b) = terms
        return "double_norton", {"K": a["K"], "n1": a["n"], "K2": b["K"], "n2": b["n"]}
    return "flow_sum", {"flows": terms}


def _viscoelastic(out: dict, key: str, lines: list[list[str]]) -> None:
    """A keyword of linear_viscoelastic: a modulus (``**G0 29098.36``, its value on the
    line or the next one) or a term (``**shear``, then ``tau`` and ``omega``)."""
    if key in _VISCOELASTIC_MODULI:
        name = _VISCOELASTIC_MODULI[key]
        where = f"**{name}"
        tokens = [token for line in lines for token in line]
        if len(tokens) != 1:
            raise ValueError(f"zmat: {where}: one coefficient, not {tokens}")
        if name in out:
            raise ValueError(f"zmat: {where} given twice")
        out[name] = _number(tokens[0], where)
        return
    where = f"**{key}"
    c = _coefficients(lines, where)
    _check_known(c, where, {"tau", "omega"})
    tau, omega = _get(c, where, "tau"), _get(c, where, "omega")
    if not (tau > 0 and omega >= 0):
        raise ValueError(f"zmat: {where}: tau > 0 and omega >= 0 (tau {tau}, omega {omega})")
    out.setdefault(key, []).append((tau, omega))


def _is_number(token: str) -> bool:
    try:
        float(token.replace("D", "e").replace("d", "e"))
    except ValueError:
        return False
    return True


def _porous_coefficients(lines: list[list[str]], where: str) -> dict:
    """The coefficients of a brick of a porous potential: ``name value`` pairs, ``name =
    expression`` (kept as ``("=", expression)``) and tables, ``name variable`` followed by
    rows ``value variable_value`` (kept as ``("table", variable, ((x, value)...))``)."""
    out: dict = {}
    k = 0
    while k < len(lines):
        tokens = lines[k]
        text = " ".join(tokens)
        if "=" in text:
            name, _, expression = text.partition("=")
            out[name.strip()] = ("=", expression.strip().rstrip(";").strip())
            k += 1
            continue
        if len(tokens) == 2 and not _is_number(tokens[1]):
            name, variable = tokens
            rows = []
            k += 1
            while k < len(lines) and len(lines[k]) == 2 and all(map(_is_number, lines[k])):
                value, at = (_number(t, f"{where}.{name}") for t in lines[k])
                rows.append((at, value))
                k += 1
            if not rows:
                raise ValueError(f"zmat: {where}: the table of {name} has no rows")
            out[name] = ("table", variable, tuple(sorted(rows)))
            continue
        out.update(_coefficients([tokens], where))
        k += 1
    return out


def read_zmat(source) -> list[ZmatBehaviour]:
    """The behaviours of a material file of Z-mat (a path or its text): see the module."""
    text = (
        Path(source).read_text(encoding="utf-8", errors="replace")
        if (
            isinstance(source, Path)
            or (isinstance(source, str) and "\n" not in source and Path(source).is_file())
        )
        else str(source)
    )
    rows = []
    for raw in text.splitlines():
        line = raw.split("%", 1)[0].strip()
        if line:
            rows.append(line.split())
    out: list[ZmatBehaviour] = []
    behaviour = None
    section = None  # (level, keyword, type, name, lines)
    current_potential = None
    initial: dict = {}
    initializing = False

    def close_section():
        nonlocal section
        if section is None:
            return
        level, key, kind, _, lines = section
        where = f"{'*' * level}{key} {kind}".strip()
        if level == 2 and key == "elasticity":
            behaviour.elasticity = (kind or "isotropic", _coefficients(lines, where))
        elif level == 2 and key == "thermal_strain":
            behaviour.thermal_strain = (kind or "isotropic", _coefficients(lines, where))
        elif level == 2 and key == "option":
            behaviour.options[kind] = lines
        elif level == 2 and key == "viscoelastic":
            _viscoelastic(behaviour.viscoelastic, kind, lines)
        elif level == 1 and current_potential is not None and current_potential.porous:
            coefficients = _porous_coefficients(lines, where)
            if key == "porous_criterion":
                current_potential.criterion = (kind, coefficients)
            elif key == "flow":
                current_potential.flow = (kind or "plasticity", coefficients)
            elif key in ("isotropic_hardening", "isotropic"):
                current_potential.isotropic.append((kind or "constant", coefficients))
            elif key == "kinematic":
                current_potential.kinematic.append((kind, coefficients))
            elif key == "strain_nucleation":
                crack_like = kind.startswith("crack_like")
                current_potential.nucleation = (kind.removeprefix("crack_like").strip(),
                                                coefficients, crack_like)  # fmt: skip
            elif key == "shear_anisotropy":
                current_potential.shear_anisotropy = (kind, coefficients)
        elif level == 1:
            kind = kind or _DEFAULT_KIND[key]
            where = f"*{key} {kind}"
            if key == "flow" and kind == "flow_sum":
                brick = _flow_sum(lines, where)
            elif key == "isotropic" and kind == "by_point":
                brick = ("by_point", _by_point(lines, where))
            else:
                brick = _canonical(key, kind, _brick_coefficients(lines, where), where)
            if key == "criterion":
                current_potential.criterion = brick
            elif key == "flow":
                current_potential.flow = brick
            elif key == "isotropic":
                current_potential.isotropic.append(brick)
            elif key == "kinematic":
                current_potential.kinematic.append(brick)
        elif lines:
            raise ValueError(f"zmat: unexpected coefficients after {where}: {lines[0]}")
        section = None

    for tokens in rows:
        head = tokens[0]
        if head.lower() in ("*initialize_variable", "***initialize_variable"):
            initializing = True
            tokens = tokens[1:]
            if not tokens:
                continue
            head = tokens[0]
        if initializing:
            if head.startswith("*"):
                initializing = False
            else:
                initial.update(_coefficients([tokens], "*initialize_variable"))
                continue
        if head.startswith("***"):
            close_section()
            key = head[3:].lower()
            if key == "behavior" or key == "behaviour":
                kind = "_".join(tokens[1:2]).lower()
                if kind not in BEHAVIOURS:
                    raise ValueError(f"zmat: behaviour {kind!r}: one of {list(BEHAVIOURS)}")
                behaviour = ZmatBehaviour(kind, ("isotropic", {}))
                behaviour.modifier = tokens[2].lower() if len(tokens) > 2 else ""
                current_potential = None
            elif key == "return":
                if behaviour is not None:
                    out.append(behaviour)
                behaviour = None
            continue  # ***material and the other commands of the file
        if behaviour is None:
            continue
        if head.startswith("**") and not head.startswith("***"):
            close_section()
            key = head[2:].lower()
            kind = tokens[1].lower() if len(tokens) > 1 else ""
            if key == "potential":
                if kind not in ("gen_evp", "gen_evp2", ""):
                    raise ValueError(f"zmat: potential {kind!r}: only gen_evp potentials")
                name = tokens[2] if len(tokens) > 2 else f"p{len(behaviour.potentials) + 1}"
                current_potential = ZmatPotential(name)
                behaviour.potentials.append(current_potential)
                section = (2, key, kind, name, [])
            elif key == "porous_potential" and behaviour.kind == "porous_plastic":
                name = tokens[1] if len(tokens) > 1 else f"p{len(behaviour.potentials) + 1}"
                current_potential = ZmatPotential(name, criterion=("", {}), porous=True)
                behaviour.potentials.append(current_potential)
                section = (2, key, "", name, [])
            elif behaviour.kind == "porous_plastic" and key.lower() in (
                _POROUS_HARMLESS | _POROUS_OPTIONS
            ):
                current_potential = None
                section = (2, "option", key.lower(), "", [tokens[1:]] if len(tokens) > 1 else [])
            elif behaviour.kind == "linear_viscoelastic":
                if key not in _VISCOELASTIC_MODULI and key not in _VISCOELASTIC_TERMS:
                    raise ValueError(
                        f"zmat: linear_viscoelastic: **{key}; its keywords are **K0, **K_inf, "
                        "**G0, **G_inf, **shear and **volumic"
                    )
                current_potential = None
                section = (2, "viscoelastic", key, "", [tokens[1:]] if len(tokens) > 1 else [])
            elif key in ("elasticity", "thermal_strain"):
                # the type, then maybe the coefficients: **elasticity young 2e5 poisson 0.3
                words = tokens[1:]
                kinds = _ELASTICITIES if key == "elasticity" else _THERMAL_STRAINS
                kind = words.pop(0).lower() if words and words[0].lower() in kinds else ""
                section = (2, key, kind, "", [words] if words else [])
            elif key in ("global_output", "verbose"):
                section = (2, key, kind, "", [])
            else:
                raise ValueError(
                    f"zmat: **{key} is not translated (elasticity, thermal_strain and "
                    "potentials only: interactions, damage, localization... are not)"
                )
            continue
        if head.startswith("*"):
            close_section()
            key = head[1:].lower()
            if key in ("integration", "initialize_variable", "var_coefs", "store_all"):
                section = None  # options of the integration and outputs of Z-set: skipped
                continue
            porous = current_potential is not None and current_potential.porous
            bricks = (
                ("porous_criterion", "flow", "isotropic_hardening", "isotropic", "kinematic",
                 "strain_nucleation", "shear_anisotropy")
                if porous
                else ("criterion", "flow", "isotropic", "kinematic")
            )  # fmt: skip
            if current_potential is None or key not in bricks:
                raise ValueError(f"zmat: *{key} outside a potential or not translated")
            kind = tokens[1].lower() if len(tokens) > 1 else ""
            extra = tokens[2:]
            lines = []
            if porous:
                if key == "strain_nucleation" and kind == "crack_like" and extra:
                    kind, extra = f"crack_like {extra[0].lower()}", extra[1:]
                # coefficients on the line of the brick (``*flow norton K .01 n 5.``)
                if len(extra) >= 2 and len(extra) % 2 == 0 and all(map(_is_number, extra[1::2])):
                    lines.append(extra)
            else:
                if key == "kinematic" and len(extra) % 2 and not _is_number(extra[0]):
                    extra = extra[1:]  # the name of its variable: *kinematic nonlinear X1
                if extra:  # coefficients or options on the line: *isotropic constant R0 300.
                    lines.append(extra)
            section = (1, key, kind, "", lines)
            continue
        if section is not None:
            section[4].append(tokens)
    close_section()
    if behaviour is not None:
        out.append(behaviour)
    if not out:
        raise ValueError("zmat: no ***behavior in the file")
    for b in out:
        b.initial = dict(initial)
    return out


# -- translation -------------------------------------------------------------------------


def _get(coefficients: dict, where: str, *names, default=None):
    """The first of ``names`` among the coefficients (aliases), or the default."""
    for name in names:
        if name in coefficients:
            return coefficients[name]
    if default is None:
        raise ValueError(f"zmat: {where}: missing coefficient {names[0]}")
    return default


def _check_known(coefficients: dict, where: str, known: set) -> None:
    unknown = sorted(set(coefficients) - known)
    if unknown:
        raise ValueError(f"zmat: {where}: unknown coefficients {unknown}; known: {sorted(known)}")


def _elastic_material_kwargs(behaviour: ZmatBehaviour) -> dict:
    """The elastic part of a material: ``young``/``poisson``, or a stiffness."""
    kind, c = behaviour.elasticity
    where = f"**elasticity {kind}"
    if kind == "isotropic":
        _check_known(c, where, {"young", "poisson", "E", "nu", "G", "mu", "K", "kappa"})
        if any(k in c for k in ("G", "mu", "K", "kappa")):  # the shear and bulk moduli
            if any(k in c for k in ("young", "poisson", "E", "nu")):
                raise ValueError(f"zmat: {where}: young and poisson, or G and K, not both")
            g, k = _get(c, where, "G", "mu"), _get(c, where, "K", "kappa")
            return {"young": 9 * k * g / (3 * k + g), "poisson": (3 * k - 2 * g) / (6 * k + 2 * g)}
        return {"young": _get(c, where, "young", "E"), "poisson": _get(c, where, "poisson", "nu")}
    if kind == "cubic":
        _check_known(c, where, {"y1111", "y1122", "y1212", "c11", "c12", "c44"})
        values = (
            _get(c, where, "y1111", "c11"),
            _get(c, where, "y1122", "c12"),
            _get(c, where, "y1212", "c44"),
        )
        return {"cubic": values}
    if kind in ("orthotropic", "transverse", "anisotropic"):
        return {"stiffness": _stiffness(kind, c, where)}
    raise ValueError(f"zmat: {where}: isotropic, cubic, orthotropic, transverse or anisotropic")


#: The rows of Z-set's 6 x 6 matrices (11, 22, 33, 12, 23, 31: its ``c44`` is ``y1212``) in
#: the Voigt order of morphoGen (11, 22, 33, 23, 31, 12)
_ZEBULON = (0, 1, 2, 5, 3, 4)


def _stiffness(kind: str, c: dict, where: str) -> np.ndarray:
    """The 6 x 6 stiffness (Voigt order 11, 22, 33, 23, 31, 12) of an anisotropic
    elasticity of Z-mat: ``y<ijkl>`` coefficients, or ``c<IJ>`` in Z-set's order of the
    components (11, 22, 33, 12, 23, 31); for a transversely isotropic material, the
    engineering constants (its axis 1) or ``c11``, ``c12``, ``c13``, ``c33``, ``c55`` (its
    axis 3)."""
    matrix = {"y1111": "c11", "y1122": "c12", "y1133": "c13", "y3333": "c33", "y2323": "c55"}
    if kind == "transverse" and any(k in c for k in (*matrix, *matrix.values())):
        _check_known(c, where, {*matrix, *matrix.values()})
        c11, c12, c13, c33, c55 = (_get(c, where, z, y) for y, z in matrix.items())
        out = np.zeros((6, 6))
        out[:3, :3] = [[c11, c12, c13], [c12, c11, c13], [c13, c13, c33]]
        out[3, 3] = out[4, 4] = c55  # 23 and 31
        out[5, 5] = 0.5 * (c11 - c12)  # 12, in the isotropic plane
        return out
    if kind == "transverse":
        _check_known(c, where, {"El", "Et", "Glt", "glt", "nult", "nutt"})
        if "glt" in c and "Glt" in c:
            raise ValueError(f"zmat: {where}: Glt or its old form glt, not both")
        el, et = c["El"], c["Et"]
        glt = c["Glt"] if "Glt" in c else 0.5 * _get(c, where, "glt")  # sigma12 = glt eps12
        nult, nutt = c["nult"], c["nutt"]
        s = np.zeros((6, 6))
        s[0, 0], s[1, 1], s[2, 2] = 1 / el, 1 / et, 1 / et
        s[0, 1] = s[1, 0] = s[0, 2] = s[2, 0] = -nult / el
        s[1, 2] = s[2, 1] = -nutt / et
        s[3, 3] = 2 * (1 + nutt) / et  # the plane 23 is isotropic
        s[4, 4] = s[5, 5] = 1 / glt
        return np.linalg.inv(s)
    index = {"11": 0, "22": 1, "33": 2, "23": 3, "32": 3, "31": 4, "13": 4, "12": 5, "21": 5}
    out = np.zeros((6, 6))
    for name, value in c.items():
        m = re.fullmatch(r"y(\d\d)(\d\d)", name)
        z = re.fullmatch(r"c([1-6])([1-6])", name)
        if m is not None and m.group(1) in index and m.group(2) in index:
            i, j = index[m.group(1)], index[m.group(2)]
        elif z is not None:  # Z-set's order: c44 is y1212, c55 y2323, c66 y3131
            i, j = (_ZEBULON[int(g) - 1] for g in z.groups())
        else:
            raise ValueError(
                f"zmat: {where}: coefficient {name!r}: the components y1111, y1122... or "
                "c11, c12... in Z-set's order (11, 22, 33, 12, 23, 31)"
            )
        if out[i, j] and out[i, j] != value:
            raise ValueError(f"zmat: {where}: two values of the component of {name!r}")
        out[i, j] = out[j, i] = value
    if kind == "orthotropic" and np.count_nonzero(out[:3, 3:]) + np.count_nonzero(
        out[3:, 3:] - np.diag(np.diag(out[3:, 3:]))
    ):
        raise ValueError(f"zmat: {where}: an orthotropic stiffness couples no shear")
    return out


def _native(behaviour: ZmatBehaviour):
    """The :class:`Plasticity` of a behaviour that morphoGen's kernels integrate, or
    ``None`` (with the reason) when it needs MFront."""
    from morphogen.homogenization.behaviours import MAX_ISOTROPIC, MAX_KINEMATIC, Plasticity

    if len(behaviour.potentials) != 1:
        return None, "several potentials"
    if behaviour.elasticity[0] != "isotropic":
        return None, "anisotropic elasticity"
    p = behaviour.potentials[0]
    if p.criterion[0] not in ("mises", "hill"):
        return None, f"criterion {p.criterion[0]}"
    hill = None
    if p.criterion[0] == "hill":
        c = p.criterion[1]
        if any(isinstance(v, tuple) for v in c.values()):
            return None, "coefficients of Hill's criterion depending on variables"
        # Z-set's hill1 ... hill6: the components 11, 22, 33, 12, 23, 31, morphoGen's order
        hill = tuple(_get(c, "*criterion hill", f"hill{i}", default=1.0) for i in range(1, 7))
    flow = _flow(p)
    if isinstance(flow, str):
        return None, flow
    k, n = flow
    hardening = _isotropic_hardening(p, MAX_ISOTROPIC)
    if isinstance(hardening, str):
        return None, hardening
    r0, h, terms = hardening
    kinematic = []
    for kind, c in p.kinematic:
        where = f"*kinematic {kind}"
        if kind == "linear":
            kinematic.append((_get(c, where, "C"), 0.0))
        elif kind == "nonlinear" and c.get("M", 0.0) > 0:
            return None, "a static recovery of a backstress"
        elif kind == "nonlinear":
            kinematic.append((_get(c, where, "C"), _get(c, where, "D")))
        else:
            return None, f"kinematic hardening {kind}"
    if len(kinematic) > MAX_KINEMATIC:
        return None, "more than four kinematic terms"
    return (
        Plasticity(r0, h, tuple(terms), tuple(kinematic), viscosity=k, exponent=n, hill=hill),
        "",
    )


def _flow(p: ZmatPotential):
    """``(K, n)`` of a Norton flow, ``(None, None)`` for plasticity, or the reason why the
    flow is not native."""
    flow, fc = p.flow
    if flow == "plasticity":
        return None, None
    if flow == "norton":
        if any(isinstance(v, tuple) for v in fc.values()):
            return "coefficients of the flow depending on variables"
        k, n = _get(fc, "*flow norton", "K"), _get(fc, "*flow norton", "n")
        return (k, n) if n >= 1.0 else "a Norton exponent below 1"
    return f"flow {flow}"


def _isotropic_hardening(p: ZmatPotential, most: int):
    """``(R0, H, ((Q, b)...))`` of the isotropic hardening of a potential, or the reason
    why it is not native."""
    r0, h, terms = 0.0, 0.0, []
    if len(p.isotropic) > 1:
        return "several isotropic hardenings"
    for kind, c in p.isotropic:
        where = f"*isotropic {kind}"
        if any(isinstance(v, tuple) for v in c.values()):
            return "coefficients of the hardening depending on variables"
        if kind == "constant":
            r0 = _get(c, where, "R0")
        elif kind in ("linear", "iso_linear"):
            r0, h = _get(c, where, "R0"), _get(c, where, "H")
        elif kind == "nonlinear":
            r0 = _get(c, where, "R0")
            terms = [(_get(c, where, "Q"), _get(c, where, "b"))]
        elif kind == "linear_nonlinear":
            r0, h = _get(c, where, "R0"), _get(c, where, "H")
            terms = [(_get(c, where, "Q"), _get(c, where, "b"))]
        elif kind in ("nonlinear_sum", "nonlinear_double"):
            r0 = _get(c, where, "R0")
            k_terms = sorted(int(m.group(1)) for name in c if (m := re.fullmatch(r"Q(\d+)", name)))
            terms = [(c[f"Q{i}"], _get(c, where, f"b{i}")) for i in k_terms]
        else:
            return f"isotropic hardening {kind}"
    if len(terms) > most or any(q < 0 for q, _ in terms) or h < 0:
        return "softening or more than three saturating terms"
    return r0, h, tuple(terms)


# -- the bricks of morphogen.behaviours ------------------------------------------------------


def zmat_prony(behaviour: ZmatBehaviour):
    """The Prony series (:class:`morphogen.behaviours.rheology.Prony`) of a
    ``linear_viscoelastic`` behaviour: the terms ``(G0 - G_inf) omega_i`` of times
    ``tau_i`` in shear, ``(K0 - K_inf) omega_j`` in bulk, as the differential form of the
    model in the manual (its stresses ``X_i`` and ``Y_j``): the weights add up to one for
    ``G0`` and ``K0`` to be the instantaneous moduli, and are taken as they are."""
    from morphogen.behaviours.rheology import Prony

    if behaviour.kind != "linear_viscoelastic":
        raise ValueError(f"zmat: {behaviour.kind} is not linear_viscoelastic")
    v = behaviour.viscoelastic
    missing = [name for name in _VISCOELASTIC_MODULI.values() if name not in v]
    if missing:
        raise ValueError(f"zmat: linear_viscoelastic: missing **{', **'.join(missing)}")
    terms = {}
    for key, zero, inf in (("shear", "G0", "G_inf"), ("volumic", "K0", "K_inf")):
        if not v[zero] >= v[inf] >= 0:
            raise ValueError(f"zmat: linear_viscoelastic: {zero} >= {inf} >= 0 ({v[zero]}, "
                             f"{v[inf]})")  # fmt: skip
        drop = v[zero] - v[inf]
        terms[key] = [(drop * omega, tau) for tau, omega in v.get(key, []) if drop * omega > 0]
    return Prony(v["G_inf"], v["K_inf"], tuple(terms["shear"]), tuple(terms["volumic"]))


def _variable(c: dict) -> bool:
    """Whether coefficients depend on variables (the temperature...)."""
    return any(isinstance(v, tuple) for v in c.values())


def zmat_bricks(behaviour: ZmatBehaviour):
    """The behaviour of bricks (:class:`morphogen.behaviours.Behaviour`, integrated by its
    compiled kernels) of a ``gen_evp`` or ``reduced_plastic`` behaviour: an elasticity
    (isotropic, cubic, transverse, orthotropic, anisotropic), its thermal strain, and one
    mechanism per potential (several potentials: the multi-mechanism models), with the
    criteria ``mises``, ``hill`` and ``linear_drucker_prager`` (``K = 1``), the flows
    ``plasticity``, ``norton``, ``hyperbolic``, ``sellars_tegart``, ``double_norton`` (and
    ``flow_sum`` of one or two Norton flows), ``norton_exp``, ``strain_hardening`` and
    ``modified_visco`` (``norton_hardening``), the isotropic hardenings ``constant``,
    ``linear``, ``nonlinear``, ``linear_nonlinear``, ``nonlinear_sum`` (softening allowed),
    ``power_law``, ``linear_pp`` and ``by_point``, the kinematic terms ``linear``,
    ``nonlinear`` (with its static recovery ``M``, ``m``), ``nonlinear_phi`` and
    ``nonlinear_evrad`` (the bricks of :data:`morphogen.behaviours.bricks.ZMAT`); or the
    generalized Maxwell model of a ``linear_viscoelastic`` behaviour (:func:`zmat_prony`).
    Returns ``(behaviour, "")``, or ``(None, reason)`` when a brick is missing."""
    from morphogen.behaviours import bricks as bk

    if behaviour.kind == "linear_viscoelastic":
        return zmat_prony(behaviour).behaviour(), ""
    if behaviour.kind not in ("gen_evp", "reduced_plastic"):
        return None, f"behaviour {behaviour.kind}"
    _, c = behaviour.elasticity
    if _variable(c):
        return None, "elastic coefficients depending on variables"
    el = _elastic_material_kwargs(behaviour)
    if "young" in el:
        elasticity = bk.Isotropic(el["young"], el["poisson"])
    elif "cubic" in el:
        elasticity = bk.Cubic(*el["cubic"])
    else:
        elasticity = bk.Anisotropic(np.asarray(el["stiffness"]).tolist())
    expansion = 0.0
    if behaviour.thermal_strain is not None:
        tk, tc = behaviour.thermal_strain
        if tk not in ("isotropic", "") or _variable(tc):
            return None, "a thermal strain other than isotropic and constant"
        # a constant secant expansion: its reference temperature changes no increment
        _check_known(tc, "**thermal_strain", {"alpha", "ref_temperature"})
        expansion = _get(tc, "**thermal_strain", "alpha")
    mechanisms = []
    for p in behaviour.potentials:
        mechanism = _brick_mechanism(p, bk)
        if isinstance(mechanism, str):
            return None, mechanism
        mechanisms.append(mechanism)
    return bk.Behaviour.chain(elasticity, mechanisms, expansion=expansion), ""


def _brick_flow(flow: tuple, bk):
    """The flow of bricks of a flow of gen_evp, or the reason why the bricks miss it."""
    fk, fc = flow
    where = f"*flow {fk}"
    if fk == "plasticity":
        return bk.Plastic()
    if fk == "norton":
        return bk.Norton(_get(fc, where, "K"), _get(fc, where, "n"))
    if fk == "hyperbolic":  # eps0 sinh(<f / K>^n)^m; its cutoff of f / K (10) left out
        return bk.Garofalo(_get(fc, where, "K"), n=_get(fc, where, "m", default=1.0),
                           rate=_get(fc, where, "eps0", default=1.0),
                           q=_get(fc, where, "n", default=1.0))  # fmt: skip
    if fk == "sellars_tegart":  # de0 sinh(f / sigma0)^m
        return bk.Garofalo(_get(fc, where, "sigma0"), n=_get(fc, where, "m"),
                           rate=_get(fc, where, "de0"))  # fmt: skip
    if fk == "double_norton":
        return bk.DoubleNorton(_get(fc, where, "K"), _get(fc, where, "n1"),
                               _get(fc, where, "K2"), _get(fc, where, "n2"))  # fmt: skip
    if fk == "norton_exp":
        return bk.NortonExp(_get(fc, where, "K"), _get(fc, where, "n"), _get(fc, where, "alpha"))
    if fk == "strain_hardening":
        return bk.StrainHardening(_get(fc, where, "K"), _get(fc, where, "n"),
                                  _get(fc, where, "m"), _get(fc, where, "v0"))  # fmt: skip
    if fk == "modified_visco":
        return bk.ModifiedVisco(*(_get(fc, where, k) for k in ("K0", "Q", "b", "n")),
                                alpha=_get(fc, where, "alpha", default=0.0))  # fmt: skip
    return f"flow {fk}"


def _drucker_prager(c: dict, bk):
    """The criterion of bricks of Z-mat's ``linear_drucker_prager`` with ``K = 1`` (a cone)
    and the factors ``(a, k)`` of the radius and of the multiplier of the bricks: with ``p =
    -tr(sigma) / 3`` and ``q`` the von Mises stress, Z-mat's criterion ``q - p tan(beta) -
    d`` is ``J + alpha tr(sigma) - a R``, ``alpha = tan(beta) / 3``, its flow ``(1 / c)
    dg/dsigma``, ``g = q - p tan(psi)``, that of the bricks with ``dp = c dv`` (the manual,
    13.19): ``use_sigma_c`` (the default here, the manual names none), ``d = (1 - tan(beta) /
    3) sigma_c``, ``c = 1 - tan(psi) / 3``; ``use_sigma_t``, ``d = (1 + tan(beta) / 3)
    sigma_t``, ``c = 1 + tan(psi) / 3``; ``use_cohesion``, ``d = sqrt(3) tau``, ``c = 1``.
    The angles are in degrees."""
    where = "*criterion linear_drucker_prager"
    if _get(c, where, "K") != 1.0:
        return "linear_drucker_prager with K other than 1 (not a cone)"
    options = [o for o in ("use_sigma_c", "use_sigma_t", "use_cohesion") if c.get(o)]
    if len(options) > 1:
        raise ValueError(f"zmat: {where}: one of use_sigma_c, use_sigma_t and use_cohesion")
    alpha = math.tan(math.radians(_get(c, where, "friction_angle"))) / 3.0
    dilatancy = math.tan(math.radians(_get(c, where, "dilatation_angle"))) / 3.0
    option = options[0] if options else "use_sigma_c"
    if option == "use_sigma_c":
        a, k = 1.0 - alpha, 1.0 - dilatancy
    elif option == "use_sigma_t":
        a, k = 1.0 + alpha, 1.0 + dilatancy
    else:
        a, k = math.sqrt(3.0), 1.0
    if not (a > 0 and k > 0):
        raise ValueError(f"zmat: {where}: the yield stress of {option[4:]} must stay positive")
    return bk.DruckerPrager(alpha, dilatancy), (a, k)


def _scaled(r0: float, iso: list, flow, a: float, k: float, bk):
    """``(R0, isotropic terms, flow)`` of a mechanism whose radius is ``a`` times and whose
    multiplier ``1 / k`` times those of the bricks given: ``R'(p) = a R(k p)`` and ``dp'/dt
    = phi(f) / k`` (:func:`_drucker_prager`; ``(1 / a, 1 / k)`` the other way); or the
    reason why not."""

    def term(t):
        if isinstance(t, bk.Linear):
            return bk.Linear(a * t.H * k)
        if isinstance(t, bk.Voce):
            return bk.Voce(a * t.Q, t.b * k)
        if isinstance(t, bk.Power):
            return bk.Power(a * t.K * k**t.n, t.n, t.e0 / k)
        return bk.Table([(q / k, a * r) for q, r in t.points])

    if isinstance(flow, bk.Norton):
        flow = bk.Norton(flow.K * k ** (1 / flow.n), flow.n)
    elif isinstance(flow, bk.Garofalo):
        flow = bk.Garofalo(flow.K, flow.n, flow.rate / k, flow.q)
    elif isinstance(flow, bk.DoubleNorton):
        flow = bk.DoubleNorton(flow.K1 * k ** (1 / flow.n1), flow.n1,
                               flow.K2 * k ** (1 / flow.n2), flow.n2)  # fmt: skip
    elif isinstance(flow, bk.StrainHardening):
        flow = bk.StrainHardening(flow.K * k ** ((1 - flow.m) / flow.n), flow.n, flow.m,
                                  flow.v0 / k)  # fmt: skip
    elif isinstance(flow, bk.ModifiedVisco) and flow.alpha == 0.0:
        s = k ** (1 / flow.n)
        flow = bk.ModifiedVisco(flow.K0 * s, flow.Q * s, flow.b * k, flow.n)
    elif not isinstance(flow, bk.Plastic) and k != 1.0:
        return f"the flow {flow.KEY} with linear_drucker_prager and a factor c of its normal"
    return a * r0, [term(t) for t in iso], flow


def _brick_mechanism(p: ZmatPotential, bk):
    """The mechanism of bricks of a potential, or the reason why the bricks miss it."""
    ck, cc = p.criterion
    if _variable(cc) or _variable(p.flow[1]):
        return "coefficients depending on variables"
    scale = None
    if ck == "mises":
        criterion = bk.Mises()
    elif ck == "hill":  # Z-set's hill1 ... hill6: the components 11, 22, 33, 12, 23, 31
        h = [_get(cc, "*criterion hill", f"hill{i}", default=1.0) for i in range(1, 7)]
        criterion = bk.Hill(*h)
    elif ck == "linear_drucker_prager":
        out = _drucker_prager(cc, bk)
        if isinstance(out, str):
            return out
        criterion, scale = out
        if p.kinematic:
            return "linear_drucker_prager with kinematic hardening"
    else:
        return f"criterion {ck}"
    flow = _brick_flow(p.flow, bk)
    if isinstance(flow, str):
        return flow
    r0, iso = 0.0, []
    for kind, c in p.isotropic:
        where = f"*isotropic {kind}"
        if _variable(c):
            return "coefficients of the hardening depending on variables"
        if kind == "by_point":  # (p, radius): the first radius until the first p
            (p0, s0), *_ = points = c["points"]
            r0 += s0
            start = [(0.0, 0.0)] if p0 > 0 else []
            iso.append(bk.Table(start + [(q, s - s0) for q, s in points]))
            continue
        here = _get(c, where, "R0", default=0.0)
        r0 += here
        if kind == "linear_pp":  # R0 + H p up to Ru, then Ru
            h, ru = _get(c, where, "H"), _get(c, where, "Ru")
            if not (h > 0 and ru > here):
                raise ValueError(f"zmat: {where}: H > 0 and Ru above R0")
            iso.append(bk.Table([(0.0, 0.0), ((ru - here) / h, ru - here)]))
        elif kind in ("linear", "linear_nonlinear") and c.get("H", 0.0):
            iso.append(bk.Linear(_get(c, where, "H")))
        if kind in ("nonlinear", "linear_nonlinear"):
            iso.append(bk.Voce(_get(c, where, "Q"), _get(c, where, "b")))
        elif kind == "nonlinear_sum":
            ids = sorted(int(m.group(1)) for name in c if (m := re.fullmatch(r"Q(\d+)", name)))
            iso += [bk.Voce(c[f"Q{i}"], _get(c, where, f"b{i}")) for i in ids]
        elif kind == "power_law":  # R0 + K (e0 + p)^n, a negative e0 read as 0 (the manual)
            k, n = _get(c, where, "K"), _get(c, where, "n")
            e0 = max(_get(c, where, "e0", default=0.0), 0.0)
            if n < 1 and e0 == 0:
                raise ValueError(f"zmat: {where}: e0 > 0 when n < 1 (an infinite slope)")
            e0 = max(e0, 1e-12)
            r0 += k * e0**n
            iso.append(bk.Power(k, n, e0))
        elif kind not in ("constant", "linear", "linear_pp"):
            return f"isotropic hardening {kind}"
    kinematic = []
    for kind, c in p.kinematic:
        where = f"*kinematic {kind}"
        if _variable(c):
            return "coefficients of the hardening depending on variables"
        if kind == "linear":
            kinematic.append(bk.Prager(_get(c, where, "C")))
        elif kind == "nonlinear":  # a static recovery with M and m (the same convention)
            d, recovery = _get(c, where, "D"), {"M": c.get("M", 0.0), "m": c.get("m", 1.0)}
            kinematic.append(bk.Prager(_get(c, where, "C"), **recovery) if d == 0 else
                             bk.ArmstrongFrederick(_get(c, where, "C"), d, **recovery))  # fmt: skip
        elif kind == "nonlinear_phi":
            values = (_get(c, where, k) for k in ("C", "D", "phim", "omega"))
            kinematic.append(bk.NonlinearPhi(*values))
        elif kind == "nonlinear_evrad":
            kinematic.append(bk.BurletCailletaud(_get(c, where, "C"), _get(c, where, "D"),
                                                 _get(c, where, "eta")))  # fmt: skip
        else:
            return f"kinematic hardening {kind}"
    if scale is not None:
        out = _scaled(r0, iso, flow, *scale, bk)
        if isinstance(out, str):
            return out
        r0, iso, flow = out
    try:
        return bk.Mechanism(r0, criterion, flow, tuple(iso), tuple(kinematic))
    except ValueError as exc:
        return str(exc)


def bricks_zmat(law) -> ZmatBehaviour:
    """The ``gen_evp`` behaviour of Z-mat of a behaviour of bricks (one chain: an
    elasticity and its mechanisms, one potential each, named ``ep`` for a plastic flow and
    ``ev`` for a viscous one as the manual advises, numbered when several; the bricks that
    gen_evp has, :data:`morphogen.behaviours.bricks.ZMAT`), for :func:`write_zmat` and
    :func:`zmat_mfront_source`."""
    from morphogen.behaviours import bricks as bk

    law = bk.Behaviour.from_config(law)
    if len(law.branches) != 1 or law.chains[0].kelvin:
        raise ValueError("zmat: one chain of an elasticity and mechanisms (no Kelvin unit, no "
                         "branch in parallel: gen_evp has none; linear_viscoelastic takes the "
                         "springs and dashpots alone)")  # fmt: skip
    chain = law.chains[0]
    el = chain.elasticity
    if isinstance(el, bk.Isotropic):
        elasticity = ("isotropic", {"young": el.young, "poisson": el.poisson})
    elif isinstance(el, bk.Cubic):
        elasticity = ("cubic", {"y1111": el.c11, "y1122": el.c12, "y1212": el.c44})
    else:
        names = ("11", "22", "33", "23", "31", "12")
        c = el.stiffness()
        terms = {f"y{names[i]}{names[j]}": float(c[i, j])
                 for i in range(6) for j in range(i, 6) if c[i, j]}  # fmt: skip
        elasticity = ("anisotropic", terms)
    thermal = ("isotropic", {"alpha": law.expansion}) if law.expansion else None
    many = len(chain.mechanisms) > 1
    potentials = []
    for i, m in enumerate(chain.mechanisms):
        name = ("ev" if m.flow.viscous else "ep") + (str(i + 1) if many else "")
        potentials.append(_zmat_potential(m, name, bk))
    return ZmatBehaviour("gen_evp", elasticity, thermal, potentials)


def _zmat_potential(m, name: str, bk) -> ZmatPotential:
    r0, iso_terms, f = m.yield_stress, list(m.isotropic), m.flow
    crit = m.criterion
    if isinstance(crit, bk.Mises):
        criterion = ("mises", {})
    elif isinstance(crit, bk.Hill):
        values = (crit.h11, crit.h22, crit.h33, crit.h12, crit.h23, crit.h31)
        criterion = ("hill", {f"hill{i}": v for i, v in enumerate(values, start=1)})
    else:  # linear_drucker_prager (a cone, K = 1), its radius the yield stress in compression
        if m.kinematic:
            raise ValueError("zmat: linear_drucker_prager without kinematic hardening")
        a, k = 1.0 - crit.alpha, 1.0 - crit.dilatancy
        if not (a > 0 and k > 0):
            raise ValueError("zmat: a Drucker-Prager criterion with alpha < 1 and dilatancy < 1")
        criterion = ("linear_drucker_prager", {
            "friction_angle": math.degrees(math.atan(3.0 * crit.alpha)),
            "dilatation_angle": math.degrees(math.atan(3.0 * crit.dilatancy)),
            "K": 1.0, "use_sigma_c": True})  # fmt: skip
        out = _scaled(r0, iso_terms, f, 1.0 / a, 1.0 / k, bk)
        if isinstance(out, str):
            raise ValueError(f"zmat: {out}")
        r0, iso_terms, f = out
    if isinstance(f, bk.Plastic):
        flow = ("plasticity", {})
    elif isinstance(f, bk.Norton):
        flow = ("norton", {"n": f.n, "K": f.K})
    elif isinstance(f, bk.Garofalo):  # its cutoff of f / K: 10 by default in Z-mat
        flow = ("hyperbolic", {"eps0": f.rate, "K": f.K, "n": f.q, "m": f.n})
    elif isinstance(f, bk.DoubleNorton):
        flow = ("double_norton", {"K": f.K1, "n1": f.n1, "K2": f.K2, "n2": f.n2})
    elif isinstance(f, bk.NortonExp):
        flow = ("norton_exp", {"K": f.K, "n": f.n, "alpha": f.alpha})
    elif isinstance(f, bk.ModifiedVisco):
        flow = ("modified_visco", {"K0": f.K0, "Q": f.Q, "b": f.b, "n": f.n, "alpha": f.alpha})
    else:
        flow = ("strain_hardening", {"K": f.K, "n": f.n, "m": f.m, "v0": f.v0})
    return ZmatPotential(name, criterion, flow, [_zmat_isotropic(r0, iso_terms, bk)],
                         [_zmat_kinematic(t, bk) for t in m.kinematic])  # fmt: skip


def _zmat_isotropic(r0: float, terms: list, bk) -> tuple:
    """The one isotropic brick of gen_evp of the yield stress and isotropic terms of a
    mechanism."""
    linear = [t for t in terms if isinstance(t, bk.Linear)]
    voce = [t for t in terms if isinstance(t, bk.Voce)]
    power = [t for t in terms if isinstance(t, bk.Power)]
    table = [t for t in terms if isinstance(t, bk.Table)]
    if (len(linear) > 1 or ((power or table) and len(terms) > 1)
            or (linear and len(voce) > 1)):  # fmt: skip
        raise ValueError(
            "zmat: one isotropic brick of gen_evp per potential: constant, linear, nonlinear, "
            "linear_nonlinear (one linear and one saturating term), nonlinear_sum (saturating "
            "terms), power_law, by_point (a table)"
        )
    if table:  # the radius at each point, constant after the last one in both
        return ("by_point", {"points": [(p, r0 + r) for p, r in table[0].points]})
    if power:
        (t,) = power
        return ("power_law", {"R0": r0 - t.K * t.e0**t.n, "K": t.K, "e0": t.e0, "n": t.n})
    if linear and voce:
        return ("linear_nonlinear", {"R0": r0, "H": linear[0].H, "Q": voce[0].Q, "b": voce[0].b})
    if linear:
        return ("linear", {"R0": r0, "H": linear[0].H})
    if len(voce) == 1:
        return ("nonlinear", {"R0": r0, "Q": voce[0].Q, "b": voce[0].b})
    if voce:
        values = {"R0": r0}
        for i, t in enumerate(voce, start=1):
            values.update({f"Q{i}": t.Q, f"b{i}": t.b})
        return ("nonlinear_sum", values)
    return ("constant", {"R0": r0})


def _zmat_kinematic(t, bk) -> tuple:
    """The kinematic brick of gen_evp of a backstress (the same convention of the static
    recovery, ``M`` and ``m`` of ``*kinematic nonlinear``)."""
    recovery = {}
    if isinstance(t, bk.ArmstrongFrederick) and t.M > 0:
        recovery = {"M": t.M, "m": t.m}
    if isinstance(t, bk.ArmstrongFrederick) and t.D == 0.0 and not recovery:
        return ("linear", {"C": t.C})
    if isinstance(t, bk.ArmstrongFrederick):
        return ("nonlinear", {"C": t.C, "D": t.D, **recovery})
    if isinstance(t, bk.NonlinearPhi):
        return ("nonlinear_phi", {"C": t.C, "D": t.D, "phim": t.phim, "omega": t.omega})
    if isinstance(t, bk.BurletCailletaud) and not t.M:
        return ("nonlinear_evrad", {"C": t.C, "D": t.D, "eta": t.eta})
    raise ValueError("zmat: the kinematic terms linear, nonlinear (with a static recovery), "
                     "nonlinear_phi and nonlinear_evrad (without one)")  # fmt: skip


def _brick_lines(kind: str, c: dict, real) -> list[str]:
    """The coefficients of a brick of gen_evp, one per line (options alone, the points of
    ``by_point`` under their heading)."""
    if kind == "by_point":
        return ["      sigeq epcum"] + [f"      {real(s)} {real(p)}" for p, s in c["points"]]
    return [f"      {k}" if v is True else f"      {k} {real(v)}" for k, v in c.items()]


def _zmat_text(b: ZmatBehaviour, real) -> list[str]:
    """The lines of a ``gen_evp`` behaviour (of :func:`bricks_zmat`)."""
    kind, c = b.elasticity
    lines = [f"***behavior {b.kind}", f" **elasticity {kind}"]
    lines += [f"    {k} {real(v)}" for k, v in c.items()]
    if b.thermal_strain is not None:
        lines += [" **thermal_strain isotropic", f"    alpha {real(b.thermal_strain[1]['alpha'])}"]
    for p in b.potentials:
        lines.append(f" **potential gen_evp {p.name}")
        lines.append(f"   *criterion {p.criterion[0]}")
        lines += _brick_lines(*p.criterion, real)
        lines.append(f"   *flow {p.flow[0]}")
        lines += _brick_lines(*p.flow, real)
        many = len(p.kinematic) > 1
        for i, (kk, kc) in enumerate(p.kinematic, start=1):
            lines.append(f"   *kinematic {kk}" + (f" X{i}" if many else ""))
            lines += _brick_lines(kk, kc, real)
        for ik, ic in p.isotropic:
            lines.append(f"   *isotropic {ik}")
            lines += _brick_lines(ik, ic, real)
    return lines


def _porosity_table(value, where: str, name: str):
    """A coefficient of a porous criterion: a number, or a table of the porosity (``f``,
    ``ft``, ``fg``) as pairs ``(f, value)``."""
    from morphogen.homogenization.porous import MAX_TABLE

    if not isinstance(value, tuple):
        return float(value)
    if value[0] == "table" and value[1].lower() in ("f", "ft", "fg"):
        if len(value[2]) > MAX_TABLE:
            raise ValueError(f"zmat: {where}: {name}: a table of {MAX_TABLE} points at most")
        return [list(pair) for pair in value[2]]
    raise ValueError(
        f"zmat: {where}: {name} depends on {value[1]!r}: numbers, or tables of the porosity "
        f"({_see_coverage()})"
    )


def _native_porous(behaviour: ZmatBehaviour, porosity: float | None = None):
    """The :class:`~morphogen.homogenization.porous.PorousPlasticity` of a
    ``porous_plastic`` behaviour (see the module) and the notes of its translation."""
    from morphogen.homogenization.porous import MAX_ISOTROPIC, PorousPlasticity

    notes = []
    if behaviour.elasticity[0] != "isotropic":
        raise ValueError("zmat: porous_plastic: an isotropic elasticity (morphoGen's kernels)")
    if len(behaviour.potentials) != 1:
        raise ValueError(f"zmat: porous_plastic: one porous potential ({_see_coverage()})")
    for option in behaviour.options:
        if option in _POROUS_OPTIONS:
            raise ValueError(
                f"zmat: porous_plastic: **{option} is not translated ({_see_coverage()})"
            )
    if behaviour.modifier:
        notes.append(
            f"modifier {behaviour.modifier}: morphoGen's solvers choose small or finite strains "
            "(logarithmic strains)"
        )
    p = behaviour.potentials[0]
    kinematic = _porous_kinematic(p)
    if p.shear_anisotropy is not None and p.shear_anisotropy[0] not in ("mises", ""):
        raise ValueError(
            f"zmat: porous_plastic: *shear_anisotropy {p.shear_anisotropy[0]}: mises only "
            f"({_see_coverage()})"
        )
    flow = _flow(p)
    if isinstance(flow, str):
        raise ValueError(f"zmat: porous_plastic: {flow} ({_see_coverage()})")
    hardening = _isotropic_hardening(p, MAX_ISOTROPIC)
    if isinstance(hardening, str):
        raise ValueError(f"zmat: porous_plastic: {hardening} ({_see_coverage()})")
    r0, h, terms = hardening
    kind, c = p.criterion
    where = f"*porous_criterion {kind}"
    kwargs: dict = {}
    if kind == "gurson":
        _check_known(c, where, {"q1", "q2", "fs"})
        kwargs = {"q1": _get(c, where, "q1", default=1.5), "q2": _get(c, where, "q2", default=1.0)}
        fs = c.get("fs")
        if isinstance(fs, tuple) and fs[0] == "=":
            if fs[1].lower() not in ("f", "ft", "fg"):
                raise ValueError(f"zmat: {where}: fs = {fs[1]}: the porosity, or a table of it")
        elif fs is not None:
            table = _porosity_table(fs, where, "fs")
            kwargs["effective"] = [[0.0, table]] if isinstance(table, float) else table
        criterion = "gurson"
    elif kind in ("rousselier", "modified_rousselier"):
        known = {"sigma1", "D", "q2"} if kind == "modified_rousselier" else {"sigma1", "D"}
        _check_known(c, where, known)
        kwargs = {"sigma1": _get(c, where, "sigma1"), "D": _get(c, where, "D")}
        if kind == "modified_rousselier":
            kwargs["q2"] = _get(c, where, "q2")
        criterion = "rousselier"
    elif kind == "elliptic":
        _check_known(c, where, {"C", "F"})
        kwargs = {name: _porosity_table(c[name], where, name) for name in ("C", "F") if name in c}
        criterion = "elliptic"
    else:
        raise ValueError(f"zmat: porous criterion {kind!r} is not translated ({_see_coverage()})")
    nucleation = None
    if p.nucleation is not None:
        nkind, nc, crack_like = p.nucleation
        nwhere = f"*strain_nucleation {nkind}"
        if crack_like or "porosity_yield" in nc:
            raise ValueError(f"zmat: {nwhere}: crack_like and porosity_yield are not translated")
        if any(isinstance(v, tuple) for v in nc.values()):
            raise ValueError(f"zmat: {nwhere}: numbers only")
        names = {"constant": {"A": "A"}, "gaussian": {"fn": "fN", "en": "eN", "sn": "sN"},
                 "exponential": {"B": "B", "e0": "e0"}}  # fmt: skip
        if nkind not in names:
            raise ValueError(f"zmat: {nwhere}: constant, gaussian or exponential")
        _check_known(nc, nwhere, set(names[nkind]) | {"yield"})
        nucleation = {"type": nkind, "yield": nc.get("yield", 0.0)}
        nucleation.update({ours: _get(nc, nwhere, zmat) for zmat, ours in names[nkind].items()})
    if porosity is None:
        found = [behaviour.initial[k] for k in ("f", "ft", "fg", "f0") if k in behaviour.initial]
        porosity = found[0] if found else 0.0
        if not found:
            notes.append("initial porosity 0 (*initialize_variable f, or the option porosity)")
    pp = PorousPlasticity(
        criterion,
        r0,
        porosity=porosity,
        hardening=h,
        isotropic=terms,
        viscosity=flow[0],
        exponent=flow[1],
        nucleation=nucleation,
        kinematic=kinematic,
        **kwargs,
    )
    return pp, notes


def _porous_kinematic(p: ZmatPotential) -> tuple:
    """The kinematic terms ``(C, D)`` of a porous potential, with the bricks of gen_evp:
    ``*kinematic linear`` (``C``: Prager) and ``nonlinear`` (``C``, ``D``: Armstrong-Frederick;
    the type by default), numbers, four at most."""
    from morphogen.homogenization.porous import MAX_KINEMATIC

    out = []
    for kind, c in p.kinematic:
        kind = kind or "nonlinear"
        where = f"*kinematic {kind}"
        if kind not in ("linear", "nonlinear"):
            raise ValueError(
                f"zmat: porous_plastic: kinematic hardening {kind!r} is not translated "
                f"({_see_coverage()})"
            )
        if any(isinstance(v, tuple) for v in c.values()):
            raise ValueError(f"zmat: porous_plastic: {where}: numbers only")
        _check_known(c, where, {"C"} if kind == "linear" else {"C", "D"})
        out.append((_get(c, where, "C"), _get(c, where, "D") if kind == "nonlinear" else 0.0))
    if len(out) > MAX_KINEMATIC:
        raise ValueError(f"zmat: porous_plastic: {MAX_KINEMATIC} kinematic terms at most")
    return tuple(out)


def _real(value: float) -> str:
    return repr(float(value))


def _hill(c: dict) -> dict:
    """TFEL's Hill coefficients (``F (s11 - s22)^2 + G (s22 - s33)^2 + H (s33 - s11)^2 + 2 L
    s12^2 + 2 M s13^2 + 2 N s23^2``) of Z-mat's ``hill1`` ... ``hill6`` (on the deviator,
    components 11, 22, 33, 12, 23, 31)."""
    h = [_get(c, "*criterion hill", f"hill{i}", default=1.0) for i in range(1, 7)]
    # a (s22 - s33)^2 + b (s33 - s11)^2 + c (s11 - s22)^2 = 3/2 (h1 s11^2 + h2 s22^2 + h3
    # s33^2) for the deviators (s33 = -s11 - s22): three equations
    m = np.array([[1.0, 4.0, 1.0], [4.0, 1.0, 1.0], [4.0, 4.0, -2.0]])
    rhs = np.array([1.5 * (h[0] + h[2]), 1.5 * (h[1] + h[2]), 3.0 * h[2]])
    a, b, c = np.linalg.solve(m, rhs)
    return {"F": c, "G": a, "H": b, "L": 1.5 * h[3], "M": 1.5 * h[5], "N": 1.5 * h[4]}


def _brick_terms(items: dict) -> str:
    return ", ".join(f"{k} : {_real(v) if not isinstance(v, str) else v}" for k, v in items.items())


def _flow_lines(potential: ZmatPotential, index: int) -> tuple[list[str], str]:
    """The ``inelastic_flow`` entry of a potential and the name of its equivalent strain."""
    kind, c = potential.criterion
    if kind == "mises":
        criterion = '"Mises"'
    elif kind == "hill":
        criterion = f'"Hill" {{{_brick_terms(_hill(c))}}}'
    else:
        raise ValueError(f"zmat: criterion {kind!r}: mises or hill ({_see_coverage()})")
    flow, fc = potential.flow
    where = f"*flow {flow}"
    extra: dict = {}
    if flow == "plasticity":
        name, strain = '"Plastic"', "EquivalentPlasticStrain"
    elif flow == "norton":
        name, strain = '"Norton"', "EquivalentViscoplasticStrain"
        extra = {"K": _get(fc, where, "K"), "n": _get(fc, where, "n")}
    else:
        # the coefficients of the user-defined flows of the brick are renamed (MFront
        # reserves n, among others) and must all appear in the expression
        expressions = {
            "hyperbolic": (
                "zA * sinh((f / zK) ** zN) ** zM",
                {"zA": ("eps0", 1.0), "zK": ("K", None), "zN": ("n", 1.0), "zM": ("m", 1.0)},
            ),
            "double_norton": (
                "(f / zK) ** zN + (f / zK2) ** zN2",
                {"zK": ("K", None), "zN": ("n1", None), "zK2": ("K2", None), "zN2": ("n2", None)},
            ),
            "norton_exp": (
                "(f / zK) ** zN * exp(zA * (f / zK) ** (zN + 1))",
                {"zK": ("K", None), "zN": ("n", None), "zA": ("alpha", None)},
            ),
            "strain_hardening": (
                "(f / zK) ** zN * (p + zV) ** zM",
                {"zK": ("K", None), "zN": ("n", None), "zM": ("m", None), "zV": ("v0", None)},
            ),
            "sellars_tegart": (
                "zA * sinh(f / zS) ** zM",
                {"zA": ("de0", None), "zS": ("sigma0", None), "zM": ("m", None)},
            ),
            "modified_visco": (
                "(f / (zK + zQ * (1 - exp(-zB * p)))) ** zN"
                " * exp(zA * (f / (zK + zQ * (1 - exp(-zB * p)))) ** (zN + 1))",
                {
                    "zK": ("K0", None),
                    "zQ": ("Q", None),
                    "zB": ("b", None),
                    "zN": ("n", None),
                    "zA": ("alpha", 0.0),
                },
            ),
        }
        if flow not in expressions:
            raise ValueError(f"zmat: flow {flow!r} is not translated ({_see_coverage()})")
        expression, names = expressions[flow]
        _check_known(fc, where, {zmat for zmat, _ in names.values()} | {"cutoff"})
        for key, (zmat, default) in names.items():
            extra[key] = _get(fc, where, zmat, default=default)
        extra["vp"] = f'"{expression}"'
        name, strain = '"UserDefinedViscoplasticity"', "EquivalentViscoplasticStrain"
    lines = [f"  inelastic_flow : {name} {{", f"    criterion : {criterion},"]
    for kind, c in potential.isotropic or [("constant", {"R0": 0.0})]:
        lines += [f"    isotropic_hardening : {term}," for term in _isotropic_terms(kind, c)]
    for kind, c in potential.kinematic:
        lines.append(f"    kinematic_hardening : {_kinematic_term(kind, c)},")
    for key, value in extra.items():
        lines.append(f"    {key} : {value if isinstance(value, str) else _real(value)},")
    lines[-1] = lines[-1].rstrip(",")
    lines.append("  },")
    return lines, strain


def _isotropic_terms(kind: str, c: dict) -> list[str]:
    where = f"*isotropic {kind}"
    r0 = _get(c, where, "R0", default=0.0)
    linear = f'"Linear" {{R0 : {_real(r0)}, H : {_real(c.get("H", 0.0))}}}'
    voce = '"Voce" {{R0 : 0, Rinf : {}, b : {}}}'
    if kind == "constant":
        return [f'"Linear" {{R0 : {_real(r0)}, H : 0}}']
    if kind in ("linear", "iso_linear"):
        return [linear]
    if kind in ("nonlinear", "linear_nonlinear"):
        return [linear, voce.format(_real(_get(c, where, "Q")), _real(_get(c, where, "b")))]
    if kind in ("nonlinear_sum", "nonlinear_double"):
        ids = sorted(int(m.group(1)) for name in c if (m := re.fullmatch(r"Q(\d+)", name)))
        return [linear] + [
            voce.format(_real(c[f"Q{i}"]), _real(_get(c, where, f"b{i}"))) for i in ids
        ]
    if kind == "power_law":
        k, e0, n = (_get(c, where, x) for x in ("K", "e0", "n"))
        return [
            f'"UserDefined" {{R : "zR + zK * (p + zE) ** zN", zR : {_real(r0)}, '
            f"zK : {_real(k)}, zE : {_real(max(e0, 0.0))}, zN : {_real(n)}}}"
        ]
    raise ValueError(f"zmat: isotropic hardening {kind!r} is not translated ({_see_coverage()})")


def _kinematic_term(kind: str, c: dict) -> str:
    where = f"*kinematic {kind}"
    if kind == "linear":
        return f'"Prager" {{C : {_real(_get(c, where, "C"))}}}'
    if kind == "nonlinear":
        if c.get("M", 0.0) > 0:
            raise ValueError(f"zmat: {where}: a static recovery is not translated for MFront")
        return (
            f'"Armstrong-Frederick" {{C : {_real(_get(c, where, "C"))}, '
            f"D : {_real(_get(c, where, 'D'))}}}"
        )
    if kind == "nonlinear_evrad":
        return (
            f'"Burlet-Cailletaud" {{C : {_real(_get(c, where, "C"))}, '
            f"D : {_real(_get(c, where, 'D'))}, eta : {_real(_get(c, where, 'eta'))}}}"
        )
    raise ValueError(f"zmat: kinematic hardening {kind!r} is not translated ({_see_coverage()})")


def _see_coverage() -> str:
    return "see morphogen.homogenization.zmat.COVERAGE"


def zmat_mfront_source(behaviour: ZmatBehaviour, name: str = "ZmatBehaviour") -> str:
    """The MFront source of a ``gen_evp`` behaviour (the brick
    ``StandardElastoViscoPlasticity``, one inelastic flow per potential; see the
    module)."""
    if behaviour.elasticity[0] != "isotropic":
        raise ValueError("zmat: the plastic behaviours of MFront's brick need isotropic elasticity")
    el = _elastic_material_kwargs(behaviour)
    hooke = {"young_modulus": el["young"], "poisson_ratio": el["poisson"]}
    if behaviour.thermal_strain is not None:
        kind, c = behaviour.thermal_strain
        if kind != "isotropic":
            raise ValueError("zmat: **thermal_strain isotropic only")
        hooke["thermal_expansion"] = _get(c, "**thermal_strain", "alpha")
        hooke["thermal_expansion_reference_temperature"] = 293.15  # the natural state
    lines = [
        "@DSL Implicit;",
        f"@Behaviour {name};",
        "@Author morphoGen;",
        "@Description {",
        f'  "morphoGen {__version__}: a gen_evp behaviour of Z-mat, '
        f'{len(behaviour.potentials)} potential(s), with the brick StandardElastoViscoPlasticity."',
        "}",
        "@Algorithm NewtonRaphson;",
        "@Epsilon 1.e-14;",
        "@Theta 1;",
    ]
    if any(p.criterion[0] == "hill" for p in behaviour.potentials):
        # Hill's criterion is written in the axes of the material (those of the sample,
        # or of the grain of a crystal): an orthotropic behaviour for MFront
        lines.append("@OrthotropicBehaviour;")
    lines += [
        "@Brick StandardElastoViscoPlasticity{",
        f'  stress_potential : "Hooke" {{{_brick_terms(hooke)}}},',
    ]
    for k, potential in enumerate(behaviour.potentials):
        flow, _ = _flow_lines(potential, k)
        lines += flow
    lines[-1] = lines[-1].rstrip(",")
    lines.append("};")
    return "\n".join(lines) + "\n"


def _equivalent_strain(behaviour: ZmatBehaviour) -> str:
    first = behaviour.potentials[0]
    base = (
        "EquivalentPlasticStrain"
        if first.flow[0] == "plasticity"
        else ("EquivalentViscoplasticStrain")
    )
    return base + ("0" if len(behaviour.potentials) > 1 else "")


def zmat_material(
    source,
    *,
    name: str | None = None,
    directory=None,
    behaviour: int = 0,
    native: bool = True,
    porosity: float | None = None,
):
    """The :class:`~morphogen.homogenization.materials.Material` of the behaviour
    ``behaviour`` of a material file of Z-mat (path or text): morphoGen's kernels when they
    integrate it (unless ``native`` is false: MFront for all plastic behaviours, e.g. for
    the exports to other codes), otherwise an MFront behaviour whose source is written in
    ``directory`` (by default ``~/.cache/morphogen/zmat``) under the name ``name`` (by
    default the stem of the file); see the module. ``porosity``: the initial porosity of a
    ``porous_plastic`` behaviour (by default that of its ``*initialize_variable``)."""
    from morphogen.homogenization.materials import Material
    from morphogen.homogenization.mfront import MFrontBehaviour

    behaviours = read_zmat(source)
    if not 0 <= behaviour < len(behaviours):
        raise ValueError(f"zmat: behaviour {behaviour}: the file has {len(behaviours)}")
    b = behaviours[behaviour]
    if b.kind == "linear_viscoelastic":  # the kernels of bricks, whatever native says
        return Material(bricks=zmat_prony(b).behaviour(name or ""))
    kwargs = _elastic_material_kwargs(b)
    expansion = None
    if b.thermal_strain is not None:
        kind, c = b.thermal_strain
        if kind != "isotropic":
            raise ValueError("zmat: **thermal_strain isotropic only")
        expansion = _get(c, "**thermal_strain", "alpha")
    base = Material.from_config(kwargs)
    if expansion is not None:
        import dataclasses

        base = dataclasses.replace(base, expansion=expansion)
    if not b.potentials:
        return base
    import dataclasses

    if b.kind == "porous_plastic":
        if not native:
            raise ValueError("zmat: porous_plastic is translated for morphoGen's kernels only")
        porous, _ = _native_porous(b, porosity)
        return dataclasses.replace(base, porous_plasticity=porous)
    plasticity, _ = _native(b)
    if plasticity is not None and native:
        return dataclasses.replace(base, plasticity=plasticity)
    if native:
        law, _ = zmat_bricks(b)
        if law is not None:  # the compiled kernels of the bricks of morphogen.behaviours
            return dataclasses.replace(base, bricks=law)
    stem = mfront_name(name or (Path(source).stem if _is_file(source) else "ZmatBehaviour"))
    text = zmat_mfront_source(b, stem)
    key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    folder = Path(directory) if directory else Path.home() / ".cache" / "morphogen" / "zmat"
    folder = folder / key
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.mfront"
    path.write_text(text, encoding="utf-8")
    behaviour_spec = MFrontBehaviour(
        source=str(path), behaviour=stem, plastic_strain=_equivalent_strain(b)
    )
    return dataclasses.replace(base, mfront=behaviour_spec)


def mfront_name(stem: str) -> str:
    """A name of MFront behaviour from the stem of a file: ``Zmat`` and its letters and
    digits (the prefix avoids the names of TFEL's classes, such as ``Hill``)."""
    out = re.sub(r"[^A-Za-z0-9]", "", str(stem))
    out = out.removeprefix("Zmat")
    return "Zmat" + (out[:1].upper() + out[1:] if out else "Behaviour")


def _is_file(source) -> bool:
    return isinstance(source, Path) or (
        isinstance(source, str) and "\n" not in source and Path(source).is_file()
    )


def describe(source, behaviour: int = 0, *, native: bool = True) -> dict:
    """How a behaviour of a Z-mat file is translated: ``"native"`` (morphoGen's kernels,
    with the configuration of the material), ``"bricks"`` (the compiled kernels of the
    bricks of :mod:`morphogen.behaviours`) or ``"mfront"`` (and why); ``native=False``:
    MFront for every plastic behaviour (as :func:`zmat_material`)."""
    b = read_zmat(source)[behaviour]
    if b.kind == "linear_viscoelastic":
        law = zmat_prony(b).behaviour()
        return {
            "translation": "bricks",
            "kind": "viscoelastic",
            "reason": "a generalized Maxwell model",
            "material": {"bricks": law.to_config()},
        }
    if not b.potentials:
        return {"translation": "native", "kind": "elastic", "material": _elastic_material_kwargs(b)}
    if b.kind == "porous_plastic":
        porous, notes = _native_porous(b)
        material = {**_elastic_material_kwargs(b), "porous_plasticity": porous.to_config()}
        return {"translation": "native", "kind": "porous", "material": material, "notes": notes}
    if not native:
        return {"translation": "mfront", "reason": "asked", "source": zmat_mfront_source(b)}
    plasticity, reason = _native(b)
    if plasticity is not None:
        material = {**_elastic_material_kwargs(b), "plasticity": plasticity.to_config()}
        return {"translation": "native", "kind": "plastic", "material": material}
    law, why = zmat_bricks(b)
    if law is not None:
        return {"translation": "bricks", "kind": "bricks", "reason": reason,
                "material": {"bricks": law.to_config()}}  # fmt: skip
    return {"translation": "mfront", "reason": f"{reason}; {why}" if why != reason else reason,
            "source": zmat_mfront_source(b)}  # fmt: skip


# -- writing -------------------------------------------------------------------------------


def _elasticity_lines(m, real) -> list[str]:
    """The ``**elasticity`` of a material: isotropic, cubic, or its stiffness component by
    component (named, so that the order of the shear components does not matter)."""
    if m.young is not None:
        return [" **elasticity isotropic", f"    young {real(m.young)}",
                f"    poisson {real(m.poisson)}"]  # fmt: skip
    if m.stiffness is None:
        raise ValueError("zmat: a material with elastic constants")
    c = np.asarray(m.stiffness, dtype=float)
    if m.symmetry == "cubic":
        return [" **elasticity cubic", f"    y1111 {real(c[0, 0])}",
                f"    y1122 {real(c[0, 1])}", f"    y1212 {real(c[3, 3])}"]  # fmt: skip
    names = ("11", "22", "33", "23", "31", "12")  # morphoGen's Voigt order
    out = [" **elasticity anisotropic"]
    for i in range(6):
        out += [f"    y{names[i]}{names[j]} {real(c[i, j])}" for j in range(i, 6) if c[i, j]]
    return out


def _written_flow(p, real) -> list[str]:
    """The flow of a von Mises or porous plasticity: Norton's, or plasticity."""
    if p.viscous:
        return ["   *flow norton", f"      n {real(p.exponent)}", f"      K {real(p.viscosity)}"]
    return ["   *flow plasticity"]


def _written_hardening(p, real, brick: str) -> list[str]:
    """The isotropic hardening of a von Mises or porous plasticity: one brick (``brick``:
    ``*isotropic`` or ``*isotropic_hardening``)."""
    r0, h, terms = p.yield_stress, p.hardening, p.isotropic
    if len(terms) > 1 and h:
        raise ValueError(
            "zmat: a linear hardening with several saturating terms has no isotropic brick "
            "of Z-mat (linear_nonlinear: one term; nonlinear_sum: no linear hardening)"
        )
    if not terms:
        kind = "linear" if h else "constant"
    elif len(terms) == 1:
        kind = "linear_nonlinear" if h else "nonlinear"
    else:
        kind = "nonlinear_sum"
    out = [f"   {brick} {kind}", f"      R0 {real(r0)}"]
    if h:
        out.append(f"      H {real(h)}")
    if len(terms) == 1:
        ((q, b),) = terms
        out += [f"      Q {real(q)}", f"      b {real(b)}"]
    else:
        for k, (q, b) in enumerate(terms, start=1):
            out += [f"      Q{k} {real(q)}", f"      b{k} {real(b)}"]
    return out


def _potential_lines(p, real) -> list[str]:
    """The potential of a :class:`~morphogen.homogenization.behaviours.Plasticity`: its
    criterion (von Mises, or Hill's with its coefficients ``hill1`` ... ``hill6`` of the
    components 11, 22, 33, 12, 23, 31), its flow, its kinematic terms (one brick each,
    named ``X1``... when several) and its isotropic hardening (one brick); ``real`` writes
    the numbers."""
    if p.hill is None:
        criterion = ["   *criterion mises"]
    else:
        criterion = ["   *criterion hill"]
        criterion += [f"      hill{i} {real(h)}" for i, h in enumerate(p.hill, start=1)]
    name = "ev" if p.viscous else "ep"  # the names the manual advises
    out = [f" **potential gen_evp {name}", *criterion, *_written_flow(p, real)]
    return out + _kinematic_lines(p.kinematic, real) + _written_hardening(p, real, "*isotropic")


def _kinematic_lines(kinematic, real) -> list[str]:
    """The kinematic terms ``(C, D)`` of a von Mises or porous potential: one brick each,
    ``linear`` when ``D = 0``, ``nonlinear`` otherwise, named ``X1``... when several."""
    out = []
    for k, (c, d) in enumerate(kinematic, start=1):
        name = f" X{k}" if len(kinematic) > 1 else ""
        if d == 0:
            out += [f"   *kinematic linear{name}", f"      C {real(c)}"]
        else:
            out += [f"   *kinematic nonlinear{name}", f"      C {real(c)}", f"      D {real(d)}"]
    return out


def _table_lines(name: str, table, real) -> list[str]:
    """A coefficient of a porous criterion: a number, or a table of the porosity (rows
    ``value f``)."""
    if len(table) == 1 and table[0][0] == 0.0:
        return [f"      {name} {real(table[0][1])}"]
    return [f"      {name} f", *[f"      {real(v)} {real(f)}" for f, v in table]]


def _porous_lines(pp, real) -> list[str]:
    """The porous potential of a :class:`~morphogen.homogenization.porous.PorousPlasticity`:
    its criterion, flow, kinematic terms (those of gen_evp), isotropic hardening and
    nucleation."""
    out = [" **porous_potential"]
    if pp.criterion == "gurson":
        if abs(pp.q3 - pp.q1**2) > 1e-12 * pp.q1**2:
            raise ValueError("zmat: Gurson's q3 is q1² in Z-mat (no coefficient q3)")
        out += ["   *porous_criterion gurson", f"      q1 {real(pp.q1)}", f"      q2 {real(pp.q2)}"]
        if pp.effective:  # the effective porosity: Tvergaard and Needleman's coalescence
            out += _table_lines("fs", pp.effective, real)
    elif pp.criterion == "rousselier":
        kind = "rousselier" if pp.q2 == 1.0 else "modified_rousselier"
        out += [f"   *porous_criterion {kind}", f"      sigma1 {real(pp.sigma1)}",
                f"      D {real(pp.D)}"]  # fmt: skip
        if kind == "modified_rousselier":
            out.append(f"      q2 {real(pp.q2)}")
    else:
        out += ["   *porous_criterion elliptic", *_table_lines("C", pp.C, real),
                *_table_lines("F", pp.F, real)]  # fmt: skip
    out += _written_flow(pp, real) + _kinematic_lines(pp.kinematic, real)
    out += _written_hardening(pp, real, "*isotropic_hardening")
    if pp.nucleation is not None:
        nucleation = dict(pp.nucleation)
        kind, threshold = nucleation.pop("type"), nucleation.pop("yield", 0.0)
        names = {"fN": "fn", "eN": "en", "sN": "sn"}  # Z-mat's names of the Gaussian
        out.append(f"   *strain_nucleation {kind}")
        out += [f"      {names.get(k, k)} {real(v)}" for k, v in nucleation.items()]
        if threshold:
            out.append(f"      yield {real(threshold)}")
    return out


def _viscoelastic_bricks(law) -> bool:
    """Whether a behaviour of bricks is written as ``linear_viscoelastic``: several
    branches, or Kelvin units, and no mechanism."""
    chains = law.chains
    return (len(law.branches) > 1 or any(c.kelvin for c in chains)) and not any(
        c.mechanisms for c in chains
    )


def _viscoelastic_lines(law, real) -> list[str]:
    """The ``linear_viscoelastic`` behaviour of a linear viscoelastic behaviour of bricks:
    its Prony series (:func:`morphogen.behaviours.rheology.prony`), the weights ``omega``
    of its terms adding up to one."""
    from morphogen.behaviours.rheology import prony

    if law.expansion:
        raise ValueError("zmat: linear_viscoelastic has no thermal strain")
    try:
        series = prony(law)
    except ValueError as exc:
        raise ValueError(f"zmat: linear_viscoelastic: {exc}") from None
    lines = ["***behavior linear_viscoelastic", f" **K0 {real(series.bulk_0)}",
             f" **K_inf {real(series.bulk_inf)}", f" **G0 {real(series.shear_0)}",
             f" **G_inf {real(series.shear_inf)}"]  # fmt: skip
    for key, terms, drop in (
        ("shear", series.shear, series.shear_0 - series.shear_inf),
        ("volumic", series.bulk, series.bulk_0 - series.bulk_inf),
    ):
        for modulus, tau in terms:
            lines += [f" **{key}", f"    tau {real(tau)}", f"    omega {real(modulus / drop)}"]
    return lines


def write_zmat(material, path=None, *, title: str = "", digits: int | None = None) -> str:
    """The material file of Z-mat of a material (a
    :class:`~morphogen.homogenization.materials.Material` or the mapping of its
    configuration), which :func:`read_zmat` and :func:`zmat_material` read back as the
    same material: a ``linear_elastic`` behaviour (isotropic, cubic or anisotropic
    elasticity); a ``gen_evp`` behaviour of one von Mises potential (a Norton flow or
    time-independent plasticity, one isotropic hardening ``constant``, ``linear``,
    ``nonlinear``, ``linear_nonlinear`` or ``nonlinear_sum``, the kinematic terms
    ``linear`` or ``nonlinear``) on an isotropic elasticity, with an isotropic thermal
    strain; a ``gen_evp`` behaviour of the bricks of a material of bricks (one chain: its
    elasticity and its mechanisms, one potential each, :func:`bricks_zmat`); a
    ``linear_viscoelastic`` behaviour of a linear viscoelastic material of bricks (springs
    and dashpots: the Prony series of its relaxation functions); or a
    ``porous_plastic`` behaviour of one porous potential (Gurson's criterion
    with the table of its effective porosity, Rousselier's or the elliptic one with the
    tables of its coefficients, the flow, kinematic terms and isotropic hardening of the
    matrix, the nucleation), its initial porosity in ``*initialize_variable`` (as in the examples of
    Z-mat's manual). The numbers are written in full (they read back exactly), or with
    ``digits`` significant digits. Written in ``path`` when it is given; ``title``: a
    comment at the top. Crystal plasticity and MFront behaviours are not written (MFront
    sources describe them)."""
    from morphogen.homogenization.materials import Material

    m = material if isinstance(material, Material) else Material.from_config(material)
    if m.void:
        raise ValueError("zmat: a void has no behaviour")
    for name, what in (
        ("crystal_plasticity", "crystal plasticity"),
        ("mfront", "an MFront behaviour"),
    ):
        if getattr(m, name) is not None:
            raise ValueError(f"zmat: {what} is not written as a material file (MFront is)")
    porous = m.porous_plasticity
    if (m.plasticity is not None or porous is not None) and m.young is None:
        raise ValueError("zmat: plasticity on an isotropic elasticity only")
    if m.analytic and m.bricks is None:
        raise ValueError(
            "zmat: the viscoelasticity, hyperelasticity, damage and flow stress of "
            "morphogen.homogenization.laws are not written as a material file"
        )
    if digits is not None and int(digits) < 1:
        raise ValueError("zmat: digits, at least 1 (None: the numbers in full)")
    real = _real if digits is None else (lambda value: format(float(value), f".{int(digits)}g"))
    lines = [f"% {line}" for line in str(title).splitlines() if line.strip()]
    lines.append(f"% written by morphoGen {__version__}")
    if m.bricks is not None:  # its own elasticity and thermal strain
        if _viscoelastic_bricks(m.bricks):
            lines += [*_viscoelastic_lines(m.bricks, real), "***return"]
        else:
            lines += [*_zmat_text(bricks_zmat(m.bricks), real), "***return"]
        text = "\n".join(lines) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text
    if porous is not None:
        if m.expansion is not None:
            raise ValueError("zmat: porous_plastic without a thermal strain")
        lines += ["***material", "   *initialize_variable", f"      f {real(porous.porosity)}",
                  "***behavior porous_plastic"]  # fmt: skip
    else:
        kind = "gen_evp" if m.plasticity is not None else "linear_elastic"
        lines.append(f"***behavior {kind}")
    lines += _elasticity_lines(m, real)
    if m.expansion is not None:
        if not isinstance(m.expansion, float):
            raise ValueError("zmat: an isotropic thermal expansion only (**thermal_strain)")
        lines += [" **thermal_strain isotropic", f"    alpha {real(m.expansion)}"]
    if m.plasticity is not None:
        lines += _potential_lines(m.plasticity, real)
    if porous is not None:
        lines += _porous_lines(porous, real)
    lines.append("***return")
    text = "\n".join(lines) + "\n"
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


# -- Z-set's simulator and optimizer ---------------------------------------------------

#: The components of Z-set's tables (11, 22, 33, 12, 23, 31) by those of morphoGen
_ZSET_COMPONENTS = ("11", "22", "33", "12", "23", "31")
#: The optimizers of Z-set written by :func:`zset_identification`, and their convergence
_ZSET_METHODS = {
    "levenberg_marquardt": "iter",
    "nelder_mead": "iter",
    "evolution": "max_nb_analyse",
}


def _zset_name(text: str, taken: set, default: str) -> str:
    """A name of letters, digits and ``_`` (``-``) for Z-set, not yet taken."""
    base = re.sub(r"_+", "_", re.sub(r"[^\w-]", "_", str(text))).strip("_") or default
    name, k = base, 2
    while name in taken:
        name, k = f"{base}{k}", k + 1
    taken.add(name)
    return name


def _zset_columns(e) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The columns of the loading table of a test (``eto`` of its component when the
    strain drives it, ``sig`` otherwise; the other components at zero stress), its rows,
    and the measured response in Z-set's units: the shears of Z-set's strains are the
    components of the tensor, half the engineering shears of morphoGen."""
    shear = e.component in ("23", "31", "12")
    values = np.asarray(e.values, dtype=float)
    measured = np.full(e.n_points, np.nan) if e.measured is None else np.asarray(e.measured)
    if shear and e.control == "strain":
        values = values / 2.0
    if shear and e.control == "stress":
        measured = measured / 2.0
    names = ["time"]
    rows = [np.asarray(e.times, dtype=float)]
    for c in _ZSET_COMPONENTS:
        strain = c == e.component and e.control == "strain"
        names.append(("eto" if strain else "sig") + c)
        rows.append(values if c == e.component else np.zeros(e.n_points))
    if e.temperature is not None:
        names.append("param:temperature")
        rows.append(np.asarray(e.temperature, dtype=float))
    return names, np.column_stack(rows), measured


def zset_simulation(experiments, material: str = "law.mat", *,
                    integration: str = "runge_kutta 1.e-3 1.e-3", names=None) -> str:  # fmt: skip
    """The input file of Z-set's material point simulator (``Zrun -S``, the ``****simulate``
    of the *Z-set Materials manual*, 9.1, chapter 15) of tests of a material point
    (:class:`~morphogen.behaviours.Experiment`): a ``***test`` each (named after the test,
    its output in ``<name>.test``), its ``**load`` a table of the times of the test (one
    output per segment) prescribing ``eto`` of the component that the strain drives (or
    ``sig`` of the one the stress drives) and zero stress on the others, the temperature
    as ``param:temperature``; the behaviour of the material file ``material`` integrated
    by ``integration``; the output ``time``, ``eto`` and ``sig`` of the component. The
    shears of Z-set's strains are the components of the tensor: half the engineering
    shears of morphoGen. ``names``: those of the tests (by default their names)."""
    from morphogen.behaviours.experiments import Experiment

    if not isinstance(experiments, (list, tuple)):
        experiments = [experiments]
    exps = [Experiment.from_config(e) for e in experiments]
    if not exps:
        raise ValueError("zset: at least one test")
    taken: set = set()
    names = list(names) if names is not None else [e.name for e in exps]
    if len(names) != len(exps):
        raise ValueError("zset: one name per test")
    lines = [f"% the tests of a material point, written by morphoGen {__version__}",
             "****simulate"]  # fmt: skip
    for k, (e, name) in enumerate(zip(exps, names, strict=True)):
        name = _zset_name(name, taken, f"test{k + 1}")
        columns, rows, _ = _zset_columns(e)
        lines += [f" ***test {name}", "  **load", "   *segment 1",
                  "     " + " ".join(columns)]  # fmt: skip
        lines += ["     " + " ".join(_real(v) for v in row) for row in rows]
        lines += ["  **model", f"   *file {material}", f"   *integration {integration}",
                  f"  **output time eto{e.component} sig{e.component}"]  # fmt: skip
    lines.append("****return")
    return "\n".join(lines) + "\n"


def zset_identification(law, experiments, folder, *, free=None, bounds: dict | None = None,
                        span: float = 3.0, method: str = "levenberg_marquardt",
                        iterations: int = 100, name: str = "law",
                        integration: str = "runge_kutta 1.e-3 1.e-3") -> dict:  # fmt: skip
    """The identification of the parameters ``free`` of a behaviour of bricks on tests with
    a measured response, as a project of Z-set's optimizer (``Zrun -o optimize``, the
    ``****optimize`` of the *Z-set Materials manual*, 9.1, chapter 16), written in
    ``folder``: ``<name>.mat.tmpl``, the material file of the behaviour (:func:`write_zmat`)
    with the variables ``?<parameter>`` in place of the free parameters; ``<name>.mat``,
    the same with their starting values; ``simulate.inp``, the tests
    (:func:`zset_simulation`); ``<test>.exp``, the measured responses (``time``, ``eto``,
    ``sig`` of the component; the points at zero left out); ``optimize.inp``, the
    optimizer ``method`` (``levenberg_marquardt``, ``nelder_mead`` or ``evolution``, of at
    most ``iterations`` evaluations) on the variables between their bounds (those of
    :func:`~morphogen.behaviours.calibrate`: ``bounds``, or ``span`` decades about their
    starting values), its comparisons ``g_file_file`` (each test by its weight); a
    ``README.md``. Each free parameter must be one coefficient of the material file, as it
    is (not those of the Prony series of a linear viscoelastic behaviour, nor those that
    Drucker-Prager's angles scale), and not zero (Z-set scales the variables by their
    starting values). Returns the written files by their role."""
    from morphogen.behaviours.bricks import Behaviour
    from morphogen.behaviours.calibration import _experiments, _space, default_free
    from morphogen.homogenization.materials import Material

    if method not in _ZSET_METHODS:
        raise ValueError(f"zset: method among {sorted(_ZSET_METHODS)}")
    law = Behaviour.from_config(law)
    exps = _experiments(experiments)
    start = law.parameters()
    free = default_free(law) if free is None else list(free)
    unknown = [n for n in free if n not in start]
    if unknown:
        raise ValueError(f"zset: unknown parameters {unknown}; the behaviour has "
                         f"{', '.join(start)}")  # fmt: skip
    if not free:
        raise ValueError("zset: no parameter to identify")
    zero = [n for n in free if start[n] == 0.0]
    if zero:
        raise ValueError(f"zset: {zero} at zero: Z-set scales the variables by their "
                         "starting values")  # fmt: skip
    space = _space(law, free, bounds, span)
    lower, upper = space.values(space.lower), space.values(space.upper)
    # the template: each free parameter moved by a part in 10^7 (a mark), its mark found once
    # in the material file and replaced by its variable
    marks, values = {}, dict(start)
    for i, p in enumerate(free):
        for factor in (1.0 + 1e-7 * (i + 1), 1.0 - 1e-7 * (i + 1)):
            trial = {**values, p: start[p] * factor}
            try:
                law.with_parameters(trial)
            except ValueError:
                continue
            values, marks[p] = trial, start[p] * factor
            break
        else:
            raise ValueError(f"zset: {p} cannot be marked in the material file")
    text = write_zmat(Material(bricks=law.with_parameters(values)), title=law.name)
    taken: set = set()
    variables = {p: _zset_name(re.sub(r"[^A-Za-z0-9]", "", p), taken, "x") for p in free}
    tokens = [line.split() for line in text.splitlines()]
    for p in free:
        mark = _real(marks[p])
        found = [(i, j) for i, row in enumerate(tokens) for j, t in enumerate(row) if t == mark]
        if len(found) != 1:
            raise ValueError(
                f"zset: {p} is not one coefficient of the material file as it is (the "
                "Prony series of a linear viscoelastic behaviour, the coefficients scaled by "
                "Drucker-Prager's angles, the points of a by_point hardening are not): leave "
                "it out of free"
            )
        i, j = found[0]
        tokens[i][j] = "?" + variables[p]
    lines = text.splitlines()
    for i, row in enumerate(tokens):  # the marked lines again, with their indentation
        if any(t.startswith("?") for t in row):
            indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
            lines[i] = indent + " ".join(row)
    template = "\n".join(lines) + "\n"
    initial = template
    for p in free:
        initial = re.sub(rf"\?{variables[p]}(?![A-Za-z0-9])", _real(start[p]), initial)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^\w-]", "_", name).strip("_") or "law"
    material = f"{stem}.mat"
    out = {"template": folder / f"{material}.tmpl", "material": folder / material,
           "simulation": folder / "simulate.inp", "optimization": folder / "optimize.inp",
           "readme": folder / "README.md", "references": []}  # fmt: skip
    out["template"].write_text(template, encoding="utf-8")
    out["material"].write_text(initial, encoding="utf-8")
    taken = set()
    names = [_zset_name(e.name or e.kind, taken, f"test{k + 1}") for k, e in enumerate(exps)]
    out["simulation"].write_text(zset_simulation(exps, material, integration=integration,
                                                 names=names), encoding="utf-8")  # fmt: skip
    total = sum(e.weight for e in exps)
    compare = []
    for e, test in zip(exps, names, strict=True):
        _, rows, measured = _zset_columns(e)
        keep = np.isfinite(measured) & (measured != 0.0)
        control = rows[:, 1 + _ZSET_COMPONENTS.index(e.component)]
        strain = control if e.control == "strain" else measured
        stress = measured if e.control == "strain" else control
        c = e.component
        lines = [f"# time eto{c} sig{c}"]
        lines += [f"{_real(t)} {_real(a)} {_real(b)}" for t, a, b in
                  zip(rows[keep, 0], strain[keep], stress[keep], strict=True)]  # fmt: skip
        path = folder / f"{test}.exp"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out["references"].append(path)
        column = 3 if e.control == "strain" else 2  # the response: sig, or eto
        compare.append(f"   g_file_file {test}.test 1 {column} {test}.exp 1 {column} "
                       f"weight {_real(e.weight / total)}")  # fmt: skip
    opt = [f"% the identification of {law.name or stem} by Z-set's optimizer (Zrun -o "
           f"optimize), written by morphoGen {__version__}", f"****optimize {method}",
           f" ***files {material}", " ***zrun Zrun -Q -S simulate", " ***values"]  # fmt: skip
    for p in free:
        opt.append(f"   {variables[p]} {_real(start[p])} min {lower[p]:.6g} "
                   f"max {upper[p]:.6g}")  # fmt: skip
    opt += [" ***convergence", f"   {_ZSET_METHODS[method]} {int(iterations)}", " ***compare",
            *compare, "****return"]  # fmt: skip
    out["optimization"].write_text("\n".join(opt) + "\n", encoding="utf-8")
    rows = "\n".join(f"| `{p}` | `?{variables[p]}` | {start[p]:.6g} | {lower[p]:.6g} | "
                     f"{upper[p]:.6g} |" for p in free)  # fmt: skip
    out["readme"].write_text(
        f"# The identification of {law.name or stem} by Z-set\n\n"
        "    Zrun -o optimize\n\n"
        f"runs the optimizer `{method}` of Z-set on the tests: it writes `{material}` from "
        f"`{material}.tmpl` with the values of its variables, runs the simulations of "
        "`simulate.inp` (`Zrun -S simulate`: a file `<test>.test` per test) and compares them "
        "with the measures (`<test>.exp`) by `g_file_file`: the gaps relative to each measured "
        "value, where morphoGen's calibration takes them relative to the largest of each "
        "test, so the optimum may differ a little.\n\n"
        "| parameter | variable | start | min | max |\n|---|---|---|---|---|\n"
        f"{rows}\n\n"
        "The shears of Z-set's strains (`eto12`...) are the components of the tensor, half "
        'the engineering shears of morphoGen. `Experiment.from_csv("<test>.test")` reads '
        "the simulations back.\n",
        encoding="utf-8",
    )
    return out


#: What of Z-mat's library morphoGen covers: (category, Z-mat brick or model, status,
#: what morphoGen offers). Status: "native" (morphoGen's kernels), "mfront" (translated
#: by :func:`zmat_material` into an MFront behaviour), "elsewhere" (morphoGen has it under
#: another form), "user" (an MFront law of the user), "no".
COVERAGE = [
    ("model", "linear_elastic", "native", "isotropic, cubic, orthotropic, transverse, anisotropic"),
    (
        "model",
        "gen_evp",
        "native",
        "one potential of von Mises or Hill (Plasticity); the others as bricks "
        "(morphogen.behaviours: several potentials, other flows and hardenings)",
    ),
    ("model", "reduced_plastic", "native", "as gen_evp"),
    (
        "model",
        "finite_strain crystal (Méric-Cailletaud)",
        "elsewhere",
        "crystal_plasticity, small and finite strains (CrystalPlasticity)",
    ),
    (
        "model",
        "porous_plastic (one porous potential)",
        "native",
        "PorousPlasticity: small and finite strains, the CPU and the GPU",
    ),
    (
        "porous_criterion",
        "gurson, rousselier, modified_rousselier, elliptic",
        "native",
        "GTN (q3 = q1², fs = f or a table: coalescence), Rousselier, Abouaf's elliptic (C, F "
        "tables of f)",
    ),
    (
        "porous_criterion",
        "cam_clay, fkm, zhang_niemi, elliptic_aniso, elliptic_fiber",
        "no",
        "",
    ),
    (
        "kinematic (porous_plastic)",
        "linear, nonlinear",
        "native",
        "gurson and elliptic: the potential of σ - X (Besson & Guillemer-Neel 2003), four at "
        "most; not rousselier",
    ),
    (
        "strain_nucleation",
        "constant, gaussian, exponential (yield)",
        "native",
        "Chu-Needleman; not crack_like, porosity_yield",
    ),
    (
        "porous_plastic",
        "several porous potentials, Hf, Hp, *shear_anisotropy hill, broken_behavior, "
        "adiabatic_heating",
        "no",
        "",
    ),
    ("model", "damage elasticity, aniso_damage", "user", "an MFront law"),
    (
        "model",
        "hyper_elastic (Mooney, Ogden, Arruda-Boyce, neo-Hookean)",
        "user",
        "an MFront law; morphoGen's finite strains: Hencky's elasticity",
    ),
    (
        "model",
        "linear_viscoelastic",
        "native",
        "the generalized Maxwell model of bricks (ShearBulk, Kelvin; Prony, prony): read, and "
        "written for the linear viscoelastic behaviours of bricks (springs and dashpots of "
        "isotropic elasticities)",
    ),
    ("model", "viscoelastic_spectral", "user", "an MFront law"),
    (
        "model",
        "needleman, crisfield, chaboche, generalized debonding",
        "elsewhere",
        "cohesive zone elements (morphogen.fracture.cohesive)",
    ),
    ("model", "diffusion, coefficient_diffusion", "elsewhere", "coupling.diffusion (transient)"),
    (
        "elasticity",
        "isotropic, cubic, orthotropic, transverse, anisotropic",
        "native",
        "young and poisson or G (mu) and K (kappa); y1111... or c11... in Z-set's order (c44 "
        "is y1212); transverse by El, Et, nult, nutt, Glt (or the old glt) or by c11, c12, "
        "c13, c33, c55; crystals turned by the orientations of their grains",
    ),
    ("elasticity", "coefficients depending on the temperature", "no", ""),
    (
        "thermal_strain",
        "isotropic",
        "native",
        "expansion (crystals: anisotropic); a constant secant alpha, so that ref_temperature "
        "changes no increment",
    ),
    ("criterion", "mises", "native", ""),
    (
        "criterion",
        "hill",
        "native",
        "hill1 ... hill6 (components 11, 22, 33, 12, 23, 31); Hill (F, G, H, L, M, N) "
        "for MFront with the models that need it",
    ),
    ("criterion", "tresca", "user", "MFront's Hosford criterion with a large exponent"),
    (
        "criterion",
        "linear_drucker_prager",
        "native",
        "K = 1 (a cone), without kinematic hardening: the brick DruckerPrager, its radius and "
        "multiplier scaled by the option (use_sigma_c, the default here, use_sigma_t, "
        "use_cohesion); written with use_sigma_c",
    ),
    (
        "criterion",
        "linear_drucker_prager with K < 1, cast_iron, karafillis_boyce, nouailhas, 2M1C",
        "user",
        "an MFront law",
    ),
    ("flow", "plasticity", "native", "rate-independent"),
    ("flow", "norton", "native", "dp/dt = <f/K>^n (n >= 1; MFront otherwise)"),
    (
        "flow",
        "hyperbolic, sellars_tegart, double_norton, norton_exp, strain_hardening, "
        "modified_visco (norton_hardening), flow_sum of one or two Norton flows",
        "native",
        "bricks Garofalo (the cutoff of hyperbolic left out), DoubleNorton, NortonExp, "
        "StrainHardening, ModifiedVisco (morphogen.behaviours); MFront's user-defined "
        "viscoplastic flows with native=False",
    ),
    (
        "flow",
        "gsell, function, inv_exp, interface_control, flow_sum_inv, exponential_crystal",
        "user",
        "UserDefinedViscoplasticity of MFront's brick",
    ),
    (
        "isotropic",
        "constant, linear, nonlinear, linear_nonlinear, nonlinear_sum",
        "native",
        "Plasticity: three saturating terms at most, without softening; the bricks Linear and "
        "Voce otherwise (softening allowed)",
    ),
    ("isotropic", "power_law", "native", "the brick Power (Swift)"),
    (
        "isotropic",
        "by_point, linear_pp",
        "native",
        "the brick Table: straight lines between the points, constant after the last one "
        "(as Z-set's tables)",
    ),
    (
        "isotropic",
        "iso_table (tables of the temperature), nonlinear_v1, nonlinear_recovery, function",
        "user",
        "an MFront law",
    ),
    ("kinematic", "linear, nonlinear", "native", "Prager, Armstrong-Frederick (four at most)"),
    (
        "kinematic",
        "nonlinear with a static recovery (M, m), nonlinear_ai, armstrong_frederick",
        "native",
        "the brick ArmstrongFrederick, the same convention: dX/dt = - C (J(X)/M)^m X/J(X)",
    ),
    (
        "kinematic",
        "nonlinear_evrad, nonlinear_phi",
        "native",
        "the bricks BurletCailletaud, NonlinearPhi",
    ),
    ("kinematic", "ziegler, aniso_nonlinear, nonlinear_with_crit", "user", "an MFront law"),
    (
        "potential",
        "several gen_evp potentials",
        "native",
        "the mechanisms of a chain of bricks (multi-mechanism models); MFront with native=False",
    ),
    ("potential", "interactions between potentials", "no", ""),
    (
        "modifier",
        "lagrange_rotate, lagrange_polar (finite strains)",
        "elsewhere",
        "finite strains: logarithmic strains (Hencky) of the loading paths",
    ),
    ("modifier", "plane_stress", "no", "morphoGen's volume elements are 3D"),
    (
        "simulation",
        "****simulate (material point, mixed loading tables)",
        "native",
        "the tests of morphogen.behaviours (Experiment: a component driven, the others free "
        "of stress) and the loading paths of simulate_point; written by zset_simulation, its "
        "outputs (.test, # time eto11 sig11) read by Experiment.from_csv",
    ),
    (
        "optimization",
        "****optimize levenberg_marquardt, nelder_mead, evolution",
        "native",
        "calibrate (method trust_region, nelder_mead, evolution) and discover (the bricks "
        "themselves); homogenization.identification for volume elements; written for Z-set "
        "by zset_identification (a template with ?variables, ***values, g_file_file)",
    ),
    (
        "optimization",
        "augmented_lagrangian, sqp, ***constraint, ***function",
        "no",
        "bounds of the parameters only",
    ),
]


def coverage_markdown() -> str:
    """:data:`COVERAGE` as a Markdown table."""
    rows = ["| category | Z-mat | morphoGen | how |", "|---|---|---|---|"]
    rows += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in COVERAGE]
    return "\n".join(rows) + "\n"
