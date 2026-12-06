"""Rheological formulas: networks of springs, dashpots and sliders, in series (``-``) and
in parallel (``|``), turned into behaviours of bricks (:mod:`morphogen.behaviours.bricks`)
and drawn.

The elements are ``spring(E)``, ``dashpot(eta)`` (``sigma = eta deps/dt``), ``slider(sy)``
(the friction element of Saint-Venant: rigid below ``sy``, flowing at it) and
``norton(K, n)`` (a nonlinear dashpot, ``deps/dt = (sigma / K)^n``). A formula is written
as in Python, series binding tighter than parallel::

    spring(200e3) - slider(250)                          elastic, perfectly plastic
    spring(200e3) - (slider(250) | spring(2e3))          linear kinematic hardening (Prager)
    spring(3e3) - dashpot(1e5)                           Maxwell
    spring(3e3) | dashpot(1e5)                           Kelvin and Voigt
    spring(1e3) | spring(2e3) - dashpot(1e4)             Zener (the standard linear solid)
    spring(3e3) - dashpot(1e6) - (spring(1e3) | dashpot(1e4))   Burgers
    spring(200e3) - (slider(100) | dashpot(1e3))         Bingham (elasto-viscoplastic)
    spring(200e3) - (slider(80) | spring(5e4)) - (slider(160) | spring(1e4))   Iwan

and the same expressions build the networks in Python (:func:`spring` ``(200e3) -``
:func:`slider` ``(250)``). :func:`behaviour` turns a network into bricks: the branches in
parallel at the top are those of the behaviour; along a branch, the springs in series
make its elasticity, a dashpot in series a viscous flow (a Kelvin unit of zero modulus), a
spring and a dashpot in parallel a Kelvin unit, a slider a plastic mechanism whose springs
in parallel are its kinematic hardening (Prager) and whose dashpot (or Norton element) in
parallel its viscous flow, a Norton element alone a creep mechanism.

In three dimensions the springs are isotropic elasticities of Poisson's ratio ``poisson``
and the linear dashpots isotropic viscosities of the same ratio, so that the networks of
springs and dashpots are linear viscoelastic behaviours whose response to a uniaxial
stress is that of the formula; the sliders and the Norton elements flow without change of
volume (von Mises' criterion), the response of a branch to a uniaxial stress still that of
the formula.
"""

from __future__ import annotations

import ast
import html
import math
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from morphogen.behaviours.bricks import (
    Behaviour,
    Chain,
    Dashpot,
    Hill,
    Isotropic,
    Kelvin,
    Mechanism,
    Mises,
    Norton,
    Plastic,
    Prager,
    ShearBulk,
)

#: The elements, with the names of their parameters
ELEMENTS = {
    "spring": ("E",),
    "dashpot": ("eta",),
    "slider": ("sy",),
    "norton": ("K", "n"),
}


class _Node:
    """A network: an element, or elements in series or in parallel."""

    def __sub__(self, other: _Node) -> Series:
        return Series((self, _node(other)))

    def __or__(self, other: _Node) -> Parallel:
        return Parallel((self, _node(other)))

    def __str__(self) -> str:
        return formula(self)


def _node(value) -> _Node:
    if not isinstance(value, _Node):
        raise TypeError(f"a rheological element or network, got {value!r}")
    return value


@dataclass(frozen=True, eq=True)
class Element(_Node):
    """An element: ``kind`` (one of :data:`ELEMENTS`), its parameters ``values`` and an
    optional ``label`` (the text drawn under it, by default its parameters)."""

    kind: str
    values: tuple
    label: str = field(default="", compare=False)

    def __post_init__(self):
        if self.kind not in ELEMENTS:
            raise ValueError(f"rheology: an element among {', '.join(ELEMENTS)}, got {self.kind!r}")
        values = tuple(float(v) for v in self.values)
        names = ELEMENTS[self.kind]
        if len(values) != len(names):
            raise ValueError(f"rheology: {self.kind}({', '.join(names)}), got {len(values)} values")
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError(f"rheology: {self.kind}: positive parameters, got {values}")
        object.__setattr__(self, "values", values)


@dataclass(frozen=True, eq=True)
class Series(_Node):
    """Networks in series (the same stress, their strains add)."""

    items: tuple

    def __post_init__(self):
        flat = []
        for item in self.items:
            flat.extend(item.items if isinstance(item, Series) else (_node(item),))
        object.__setattr__(self, "items", tuple(flat))

    def __sub__(self, other: _Node) -> Series:
        return Series((*self.items, _node(other)))


@dataclass(frozen=True, eq=True)
class Parallel(_Node):
    """Networks in parallel (the same strain, their stresses add)."""

    items: tuple

    def __post_init__(self):
        flat = []
        for item in self.items:
            flat.extend(item.items if isinstance(item, Parallel) else (_node(item),))
        object.__setattr__(self, "items", tuple(flat))

    def __or__(self, other: _Node) -> Parallel:
        return Parallel((*self.items, _node(other)))


def spring(E: float, label: str = "") -> Element:
    """A spring of modulus ``E``: ``sigma = E eps``."""
    return Element("spring", (E,), label)


def dashpot(eta: float, label: str = "") -> Element:
    """A linear dashpot of viscosity ``eta``: ``sigma = eta deps/dt``."""
    return Element("dashpot", (eta,), label)


def slider(sy: float, label: str = "") -> Element:
    """A slider (Saint-Venant): rigid while ``|sigma| < sy``, flowing at ``|sigma| = sy``."""
    return Element("slider", (sy,), label)


def norton(K: float, n: float, label: str = "") -> Element:
    """A nonlinear dashpot of Norton: ``deps/dt = (sigma / K)^n``."""
    return Element("norton", (K, n), label)


_MAKERS = {"spring": spring, "dashpot": dashpot, "slider": slider, "norton": norton}


# -- reading and writing -----------------------------------------------------------------


def parse(text: str) -> _Node:
    """The network of a formula (see the module): elements, ``-`` (series), ``|`` or ``||``
    (parallel) and parentheses; the numbers may be written ``2e5`` or ``200e3``."""
    if isinstance(text, _Node):
        return text
    source = str(text).replace("||", "|").replace("‖", "|").replace("—", "-").strip()
    if not source:
        raise ValueError("rheology: an empty formula")
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"rheology: {text!r} is not a formula ({exc.msg})") from exc
    return _read(tree.body, str(text))


def _read(node, text: str) -> _Node:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        return Series((_read(node.left, text), _read(node.right, text)))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return Parallel((_read(node.left, text), _read(node.right, text)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        kind = node.func.id.lower()
        if kind not in _MAKERS:
            raise ValueError(f"rheology: {node.func.id!r} is not an element "
                             f"({', '.join(ELEMENTS)})")  # fmt: skip
        names = ELEMENTS[kind]
        values = [_number(a, text) for a in node.args]
        given = {k.arg: _number(k.value, text) for k in node.keywords}
        if any(k not in names[len(values) :] for k in given):
            raise ValueError(f"rheology: {kind}({', '.join(names)}), got {sorted(given)}")
        values += [given[k] for k in names[len(values) :] if k in given]
        return Element(kind, tuple(values))
    raise ValueError(
        f"rheology: {text!r}: elements spring(E), dashpot(eta), slider(sy), norton(K, n) "
        "joined by - (series) and | (parallel)"
    )


def _number(node, text: str) -> float:
    try:
        value = ast.literal_eval(node)
    except ValueError as exc:
        raise ValueError(f"rheology: {text!r}: the parameters are numbers") from exc
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"rheology: {text!r}: the parameters are numbers")
    return float(value)


def formula(network: _Node) -> str:
    """The text of a network, read back by :func:`parse`."""
    if isinstance(network, Element):
        return f"{network.kind}({', '.join(f'{v:.10g}' for v in network.values)})"
    if isinstance(network, Series):
        return " - ".join(_wrapped(item) for item in network.items)
    return " | ".join(_wrapped(item) for item in network.items)


def _wrapped(item: _Node) -> str:
    return f"({formula(item)})" if isinstance(item, (Series, Parallel)) else formula(item)


# -- networks to bricks -------------------------------------------------------------------


def behaviour(network, *, poisson: float = 0.3, name: str = "") -> Behaviour:
    """The behaviour of bricks of a network (or of its formula): see the module.
    ``poisson``: the Poisson's ratio of the springs and of the linear dashpots."""
    net = parse(network)
    branches = net.items if isinstance(net, Parallel) else (net,)
    out = [_branch(b, poisson) for b in branches]
    if not any(isinstance(b, Chain) for b in out):
        raise ValueError("rheology: a network needs a spring (an instantaneous elasticity)")
    return Behaviour(tuple(out), name=name or formula(net))


def _branch(node: _Node, poisson: float):
    """A branch of the behaviour: a chain, or a dashpot alone."""
    if isinstance(node, Element) and node.kind == "dashpot":
        return Dashpot(node.values[0], poisson=poisson)
    items = node.items if isinstance(node, Series) else (node,)
    springs: list[float] = []
    mechanisms, kelvin = [], []
    for item in items:
        if isinstance(item, Element):
            if item.kind == "spring":
                springs.append(item.values[0])
            elif item.kind == "dashpot":
                kelvin.append(Kelvin(0.0, item.values[0], poisson))
            elif item.kind == "slider":
                mechanisms.append(Mechanism(item.values[0]))
            else:
                mechanisms.append(Mechanism(0.0, flow=Norton(*item.values)))
        elif isinstance(item, Parallel):
            unit = _unit(item, poisson)
            if isinstance(unit, float):
                springs.append(unit)
            elif isinstance(unit, Kelvin):
                kelvin.append(unit)
            else:
                mechanisms.append(unit)
        else:
            raise ValueError(f"rheology: {formula(item)}: a series within a series")
    if not springs:
        raise ValueError(
            f"rheology: the branch {formula(node)} has no spring in series (its elasticity); "
            "put it in series with one, or in parallel with a branch that has one"
        )
    young = springs[0] if len(springs) == 1 else 1.0 / sum(1.0 / e for e in springs)
    return Chain(Isotropic(young, poisson), tuple(mechanisms), tuple(kelvin))


def _unit(node: Parallel, poisson: float):
    """A unit in series of elements in parallel: a spring (float: their modulus), a Kelvin
    unit or a mechanism."""
    kinds: dict[str, list] = {}
    for item in node.items:
        if not isinstance(item, Element):
            raise ValueError(
                f"rheology: ({formula(node)}): in series within a branch, the elements in "
                "parallel are springs, dashpots, a slider or a Norton element (the networks "
                "in parallel are branches of the behaviour: put them at the top)"
            )
        kinds.setdefault(item.kind, []).append(item.values)
    springs = sum(v[0] for v in kinds.get("spring", []))
    viscosity = sum(v[0] for v in kinds.get("dashpot", []))
    sliders = kinds.get("slider", [])
    nortons = kinds.get("norton", [])
    if len(sliders) > 1:
        raise ValueError(f"rheology: ({formula(node)}): sliders in parallel are one slider")
    if sliders:
        if nortons and viscosity:
            raise ValueError(f"rheology: ({formula(node)}): a dashpot or a Norton element")
        if len(nortons) > 1:
            raise ValueError(f"rheology: ({formula(node)}): one Norton element")
        flow = Plastic()
        if viscosity:
            flow = Norton(viscosity, 1.0)
        elif nortons:
            flow = Norton(*nortons[0])
        kinematic = (Prager(springs),) if springs else ()
        return Mechanism(sliders[0][0], flow=flow, kinematic=kinematic)
    if nortons:
        raise ValueError(
            f"rheology: ({formula(node)}): a Norton element in parallel goes with a slider"
        )
    if springs and viscosity:
        return Kelvin(springs, viscosity, poisson)
    if springs:
        return float(springs)
    raise ValueError(
        f"rheology: ({formula(node)}): dashpots in parallel in series: one dashpot of their "
        "summed viscosity"
    )


# -- bricks to networks -----------------------------------------------------------------


def _g(value: float) -> str:
    """A number of four digits, its exponent short: ``2e5``, ``1.5e-3``, ``250``."""
    text = f"{value:.4g}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        text = f"{mantissa}e{int(exponent)}"
    return text


def network(law: Behaviour) -> _Node:
    """A network that draws a behaviour of bricks, its elements labelled with their bricks:
    the elasticity of a chain as a spring, each mechanism as a slider (its yield stress
    and isotropic hardening) in parallel with a spring per backstress and a dashpot for a
    viscous flow, each Kelvin unit as a spring and a dashpot in parallel. Its formula is
    that of the behaviour when the behaviour is one of :func:`behaviour`."""
    law = Behaviour.from_config(law)
    branches = []
    for b in law.branches:
        if isinstance(b, Dashpot):
            branches.append(dashpot(b.viscosity))
            continue
        el = b.elasticity
        young = el.young if isinstance(el, (Isotropic, ShearBulk)) else law.elastic_constants()[0]
        label = f"E = {_g(young)}" if isinstance(el, Isotropic) else type(el).__name__.lower()
        if isinstance(el, ShearBulk):
            label = f"G = {_g(el.shear)}, K = {_g(el.bulk)}"
        items: list[_Node] = [spring(young, label)]
        for m in b.mechanisms:
            items.append(_mechanism_network(m))
        for k in b.kelvin:
            if k.young > 0:
                items.append(Parallel((spring(k.young), dashpot(k.viscosity))))
            else:
                items.append(dashpot(k.viscosity))
        branches.append(items[0] if len(items) == 1 else Series(tuple(items)))
    return branches[0] if len(branches) == 1 else Parallel(tuple(branches))


def exact_formula(law) -> str | None:
    """The rheological formula of a behaviour of bricks when it builds the behaviour back
    (the same bricks and the same numbers, to nine digits: springs, linear dashpots,
    Norton elements, and sliders with springs as their backstresses), else None: the
    formula of its :func:`network` is then a skeleton of it (a hardening of Voce, a
    backstress of Armstrong and Frederick are not elements of the formulas)."""
    law = Behaviour.from_config(law)
    chains = law.chains
    if not chains or not isinstance(chains[0].elasticity, Isotropic):
        return None
    try:
        text = formula(network(law))
        back = behaviour(text, poisson=chains[0].elasticity.poisson)
    except (ValueError, TypeError):
        return None

    def rounded(value):
        if isinstance(value, dict):
            return {k: rounded(v) for k, v in value.items() if k != "name"}
        if isinstance(value, (list, tuple)):
            return [rounded(v) for v in value]
        if isinstance(value, float | int) and not isinstance(value, bool):
            return float(f"{float(value):.9g}")
        return value

    return text if rounded(back.to_config()) == rounded(law.to_config()) else None


def _mechanism_network(m: Mechanism) -> _Node:
    iso = " + R(p)" if m.isotropic else ""
    crit = {Mises: "", Hill: "Hill "}.get(type(m.criterion), "DP ")
    flow = m.flow
    if m.yield_stress == 0.0 and not m.isotropic and not m.kinematic and isinstance(flow, Norton):
        return norton(flow.K, flow.n)
    sy = slider(max(m.yield_stress, 1e-12), f"{crit}R0 = {_g(m.yield_stress)}{iso}")
    parts: list[_Node] = [sy]
    for k in m.kinematic:
        text = f"C = {_g(k.C)}" + (f", D = {_g(k.D)}" if getattr(k, "D", 0.0) else "")
        parts.append(spring(max(k.C, 1e-12), text))
    if isinstance(flow, Norton) and flow.n == 1.0:
        parts.append(dashpot(flow.K))
    elif isinstance(flow, Norton):
        parts.append(norton(flow.K, flow.n))
    elif not isinstance(flow, Plastic):
        parts.append(dashpot(1.0, type(flow).__name__))
    return parts[0] if len(parts) == 1 else Parallel(tuple(parts))


# -- drawing ----------------------------------------------------------------------------

_W, _H, _GAP, _LEAD = 68.0, 50.0, 14.0, 14.0
_INK = "#1f2937"
_COLOURS = {"spring": "#2563eb", "dashpot": "#059669", "slider": "#dc2626", "norton": "#7c3aed"}


def _size(node: _Node) -> tuple[float, float]:
    if isinstance(node, Element):
        return _W, _H
    sizes = [_size(item) for item in node.items]
    if isinstance(node, Series):
        return sum(w for w, _ in sizes) + _GAP * (len(sizes) - 1), max(h for _, h in sizes)
    return max(w for w, _ in sizes) + 2 * _LEAD, sum(h for _, h in sizes)


def _line(x0, y0, x1, y1) -> str:
    return (f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
            f'stroke="{_INK}" stroke-width="1.6"/>')  # fmt: skip


def _element_svg(e: Element, x: float, y: float) -> str:
    """The element between ``x`` and ``x + _W`` on the line ``y``."""
    c = _COLOURS[e.kind]
    out = []
    a, b = x + 12, x + _W - 12
    out.append(_line(x, y, a, y))
    out.append(_line(b, y, x + _W, y))
    if e.kind == "spring":
        pts = [(a, y)]
        n = 6
        for i in range(n):
            pts.append((a + (i + 0.5) * (b - a) / n, y + (-7 if i % 2 == 0 else 7)))
        pts.append((b, y))
        path = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        out.append(f'<polyline points="{path}" fill="none" stroke="{c}" stroke-width="2"/>')
    elif e.kind in ("dashpot", "norton"):
        m = (a + b) / 2
        out.append(_line(a, y, m + 4, y))
        out.append(f'<path d="M{m - 6:.1f},{y - 9:.1f} H{b:.1f} M{m - 6:.1f},{y + 9:.1f} '
                   f'H{b:.1f} M{b:.1f},{y - 9:.1f} V{y + 9:.1f}" fill="none" stroke="{c}" '
                   f'stroke-width="2"/>')  # fmt: skip
        out.append(f'<line x1="{m + 4:.1f}" y1="{y - 6:.1f}" x2="{m + 4:.1f}" y2="{y + 6:.1f}" '
                   f'stroke="{c}" stroke-width="2.6"/>')  # fmt: skip
        out.append(_line(b, y, b, y))
        if e.kind == "norton":
            out.append(f'<text x="{m + 9:.1f}" y="{y + 3.5:.1f}" font-size="9" fill="{c}">n'
                       "</text>")  # fmt: skip
    else:  # slider: a block pressed on a rail
        out.append(f'<rect x="{a:.1f}" y="{y - 7:.1f}" width="{(b - a) * 0.55:.1f}" '
                   f'height="14" fill="#fee2e2" stroke="{c}" stroke-width="2"/>')  # fmt: skip
        r = a + (b - a) * 0.3
        out.append(f'<path d="M{r:.1f},{y + 10:.1f} H{b:.1f} V{y - 10:.1f} H{r:.1f}" '
                   f'fill="none" stroke="{c}" stroke-width="2"/>')  # fmt: skip
    label = e.label or ", ".join(f"{n} = {_g(v)}" for n, v in zip(ELEMENTS[e.kind], e.values,
                                                                  strict=True))  # fmt: skip
    out.append(f'<text x="{x + _W / 2:.1f}" y="{y + 21:.1f}" font-size="8.5" '
               f'text-anchor="middle" fill="{_INK}">{html.escape(label)}</text>')  # fmt: skip
    return "\n".join(out)


def _draw(node: _Node, x: float, y_top: float) -> tuple[str, float]:
    """The SVG of ``node`` with its top-left corner at ``(x, y_top)``, and the height of
    its line (its terminals)."""
    w, h = _size(node)
    if isinstance(node, Element):
        y = y_top + h / 2
        return _element_svg(node, x, y), y
    if isinstance(node, Series):
        y = y_top + h / 2
        parts, cx = [], x
        for i, item in enumerate(node.items):
            iw, ih = _size(item)
            svg, iy = _draw(item, cx, y - ih / 2)
            parts.append(svg)
            if i < len(node.items) - 1:
                parts.append(_line(cx + iw, y, cx + iw + _GAP, y))
            cx += iw + _GAP
        return "\n".join(parts), y
    parts, ys = [], []
    cy = y_top
    for item in node.items:
        iw, ih = _size(item)
        ix = x + _LEAD + (w - 2 * _LEAD - iw) / 2
        svg, iy = _draw(item, ix, cy)
        parts.append(svg)
        parts.append(_line(x + _LEAD * 0.5, iy, ix, iy))
        parts.append(_line(ix + iw, iy, x + w - _LEAD * 0.5, iy))
        ys.append(iy)
        cy += ih
    parts.append(_line(x + _LEAD * 0.5, min(ys), x + _LEAD * 0.5, max(ys)))
    parts.append(_line(x + w - _LEAD * 0.5, min(ys), x + w - _LEAD * 0.5, max(ys)))
    y = (min(ys) + max(ys)) / 2
    parts.append(_line(x, y, x + _LEAD * 0.5, y))
    parts.append(_line(x + w - _LEAD * 0.5, y, x + w, y))
    return "\n".join(parts), y


def svg(item, *, title: str = "", scale: float = 1.0) -> str:
    """The drawing of a network, of a formula or of a behaviour of bricks (its
    :func:`network`), as an SVG document: the stress applied between the two walls;
    ``scale``: of its size on a page (its drawing the same)."""
    if isinstance(item, Behaviour) or isinstance(item, dict):
        node = network(item)
    else:
        node = parse(item)
    w, h = _size(node)
    pad = 16.0
    top = 18.0 if title else 6.0
    width, height = w + 2 * pad + 20, h + top + 8
    body, y = _draw(node, pad + 10, top)
    wall = (f'<path d="M{pad:.1f},{top:.1f} V{top + h:.1f} M{pad + w + 20:.1f},{top:.1f} '
            f'V{top + h:.1f}" stroke="{_INK}" stroke-width="3"/>')  # fmt: skip
    leads = _line(pad, y, pad + 10, y) + _line(pad + 10 + w, y, pad + w + 20, y)
    caption = (f'<text x="{width / 2:.1f}" y="12" font-size="10" text-anchor="middle" '
               f'fill="{_INK}">{html.escape(title)}</text>') if title else ""  # fmt: skip
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{scale * width:.0f}" '
        f'height="{scale * height:.0f}" '
        f'viewBox="0 0 {width:.1f} {height:.1f}" font-family="sans-serif">\n'
        f"{caption}\n{wall}\n{leads}\n{body}\n</svg>\n"
    )


__all__ = [
    "ELEMENTS",
    "Element",
    "Parallel",
    "Series",
    "behaviour",
    "dashpot",
    "exact_formula",
    "formula",
    "network",
    "norton",
    "parse",
    "slider",
    "spring",
    "svg",
]


# -- linear viscoelasticity: Prony series ---------------------------------------------------


@dataclass(frozen=True)
class Prony:
    """The relaxation functions of a linear viscoelastic behaviour (a generalized Maxwell
    model): ``G(t) = G_inf + sum_i G_i exp(-t / tau_i)`` in shear (``s = 2 int G(t - u)
    de(u)``) and ``K(t) = K_inf + sum_j K_j exp(-t / tau_j)`` in bulk (``tr(sigma) / 3 =
    int K(t - u) d tr(eps)(u)``); ``shear`` and ``bulk`` the terms ``(modulus, tau)``.
    Z-mat's ``linear_viscoelastic`` writes them as ``G0 = G(0)``, ``G_inf`` and the
    weights ``omega_i = G_i / (G0 - G_inf)`` (*Z-set Materials manual*, 9.1, 10.5)."""

    shear_inf: float
    bulk_inf: float
    shear: tuple = ()
    bulk: tuple = ()

    def __post_init__(self):
        for name in ("shear", "bulk"):
            terms = tuple(sorted((float(m), float(t)) for m, t in getattr(self, name)))
            if any(not (m > 0 and t > 0) for m, t in terms):
                raise ValueError(f"prony: positive moduli and times of the {name} terms")
            object.__setattr__(self, name, tuple(sorted(terms, key=lambda mt: mt[1])))
        if self.shear_inf < 0 or self.bulk_inf < 0:
            raise ValueError("prony: non-negative long-term moduli")

    @property
    def shear_0(self) -> float:
        """The instantaneous shear modulus ``G(0)``."""
        return self.shear_inf + sum(m for m, _ in self.shear)

    @property
    def bulk_0(self) -> float:
        """The instantaneous bulk modulus ``K(0)``."""
        return self.bulk_inf + sum(m for m, _ in self.bulk)

    def relaxation(self, t) -> tuple[np.ndarray, np.ndarray]:
        """``G(t)`` and ``K(t)`` at the times ``t``."""
        t = np.asarray(t, dtype=float)
        g = self.shear_inf + sum(m * np.exp(-t / tau) for m, tau in self.shear)
        k = self.bulk_inf + sum(m * np.exp(-t / tau) for m, tau in self.bulk)
        return g + 0 * t, k + 0 * t

    def behaviour(self, name: str = "") -> Behaviour:
        """The generalized Maxwell model of bricks: a branch of the long-term moduli, and a
        branch per term, a spring of the deviator (or of the volume) alone in series with a
        dashpot of the time of the term (a Kelvin unit of zero modulus: deviatoric,
        viscosity ``3 G_i tau_i``; of Poisson's ratio 0, ``3 K_j tau_j``)."""
        branches = []
        if self.shear_inf > 0 or self.bulk_inf > 0:
            branches.append(Chain(ShearBulk(self.shear_inf, self.bulk_inf)))
        for m, tau in self.shear:
            branches.append(Chain(ShearBulk(m, 0.0), kelvin=(Kelvin(0.0, 3 * m * tau, 0.5),)))
        for m, tau in self.bulk:
            branches.append(Chain(ShearBulk(0.0, m), kelvin=(Kelvin(0.0, 3 * m * tau, 0.0),)))
        if not branches:
            raise ValueError("prony: no modulus")
        return Behaviour(tuple(branches), name=name)


def _isotropic_moduli(el) -> tuple[float, float]:
    if isinstance(el, ShearBulk):
        return el.shear, el.bulk
    if isinstance(el, Isotropic):
        e, nu = el.young, el.poisson
        return e / (2 * (1 + nu)), e / (3 * (1 - 2 * nu))
    raise ValueError("prony: isotropic elasticities only (Isotropic, ShearBulk)")


def _relaxation_terms(modulus: float, units: list) -> tuple[float, list]:
    """The long-term modulus and the terms ``(M_i, tau_i)`` of a spring ``modulus`` in
    series with units ``(M_k, eta_k)`` (a spring and a dashpot side by side; ``M_k = 0``: a
    dashpot): the zeros ``p_i`` of the compliance ``C(p) = 1 / modulus + sum_k 1 / (M_k +
    eta_k p)`` are the poles of the modulus ``1 / C``, ``tau_i = -1 / p_i`` and ``M_i =
    -tau_i / C'(p_i)``; one zero between two consecutive poles of ``C`` and one below the
    first (``C`` decreases from ``+inf`` to ``-inf`` between them)."""
    from scipy.optimize import brentq

    poles: dict = {}  # the units of the same retardation time act as one
    for m, eta in units:
        q = -m / eta
        key = next((k for k in poles if abs(k - q) <= 1e-12 * max(abs(k), abs(q))), q)
        poles[key] = poles.get(key, 0.0) + 1.0 / eta  # 1 / (eta (p - q)) add up
    if not poles:
        return modulus, []
    qs = sorted(poles)
    weights = [poles[q] for q in qs]

    def c(p):
        return 1.0 / modulus + sum(w / (p - q) for q, w in zip(qs, weights, strict=True))

    def dc(p):
        return -sum(w / (p - q) ** 2 for q, w in zip(qs, weights, strict=True))

    def above(a, b):  # a point just above the pole a, where c > 0
        h = 1e-6 * (b - a)
        while c(a + h) <= 0:
            h *= 0.5
        return a + h

    def below(b, a):  # a point just below the pole b, where c < 0
        h = 1e-6 * (b - a)
        while c(b - h) >= 0:
            h *= 0.5
        return b - h

    # below the first pole, c falls from 1 / modulus > 0: a zero near -modulus sum(w)
    low = qs[0] - max(abs(qs[0]), modulus * sum(weights))
    while c(low) <= 0:
        low = qs[0] - 2 * (qs[0] - low)
    brackets = [(low, below(qs[0], low))]
    brackets += [(above(a, b), below(b, a)) for a, b in pairwise(qs)]
    terms = []
    for a, b in brackets:
        p = brentq(c, a, b, xtol=1e-15 * max(abs(a), abs(b)), rtol=1e-15, maxiter=500)
        tau = -1.0 / p
        terms.append((-tau / dc(p), tau))
    infinite = 0.0 if qs[-1] == 0.0 else 1.0 / c(0.0)
    return infinite, terms


def _merged(terms: list) -> tuple:
    out: dict = {}
    for m, tau in terms:
        key = next((k for k in out if abs(k - tau) <= 1e-12 * max(k, tau)), tau)
        out[key] = out.get(key, 0.0) + m
    return tuple((m, tau) for tau, m in sorted(out.items()))


def prony(law) -> Prony:
    """The Prony series of a linear viscoelastic behaviour of bricks: its chains of an
    isotropic elasticity (:class:`~morphogen.behaviours.bricks.Isotropic` or
    :class:`~morphogen.behaviours.bricks.ShearBulk`) and Kelvin units in series, side by
    side; the shear and bulk relaxation functions of each chain exactly (the zeros of its
    compliance, :func:`_relaxation_terms`), added up. A Kelvin unit of Poisson's ratio
    ``nu`` is, in shear, a spring ``E / (2 (1 + nu))`` beside a dashpot ``eta / (2 (1 +
    nu))``, in bulk ``E / (3 (1 - 2 nu))`` and ``eta / (3 (1 - 2 nu))`` (rigid for ``nu =
    1/2``). Mechanisms (plasticity, creep) and dashpots alone in parallel (a viscous stress
    at once: no relaxation function) are refused."""
    law = Behaviour.from_config(law)
    shear_inf = bulk_inf = 0.0
    shear: list = []
    bulk: list = []
    for b in law.branches:
        if isinstance(b, Dashpot):
            raise ValueError("prony: a dashpot alone in parallel has no relaxation function")
        if b.mechanisms:
            raise ValueError("prony: a linear viscoelastic behaviour (no mechanism)")
        g, k = _isotropic_moduli(b.elasticity)
        shear_units, bulk_units = [], []
        for unit in b.kelvin:
            e, eta, nu = unit.young, unit.viscosity, unit.poisson
            shear_units.append((e / (2 * (1 + nu)), eta / (2 * (1 + nu))))
            if nu < 0.5:
                bulk_units.append((e / (3 * (1 - 2 * nu)), eta / (3 * (1 - 2 * nu))))
        if g > 0:
            inf, terms = _relaxation_terms(g, shear_units)
            shear_inf, shear = shear_inf + inf, shear + terms
        if k > 0:
            inf, terms = _relaxation_terms(k, bulk_units)
            bulk_inf, bulk = bulk_inf + inf, bulk + terms
    return Prony(shear_inf, bulk_inf, _merged(shear), _merged(bulk))
