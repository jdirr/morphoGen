"""Nonlinear magnetostatics of composites: the saturating magnetization of soft
ferromagnetic phases and the effective magnetization curve of a periodic cell.

Without currents the field is a gradient, ``H = H_bar - grad psi`` (the applied mean field
and the gradient of a periodic potential), and the induction is solenoidal, ``div B = 0``.
A linear phase has ``B = mu H`` (its ``permeability``); a soft ferromagnetic one (iron,
carbonyl iron powders, ferrites) is magnetized along the field and saturates::

    B = mu0 (H + M(H)),    M = m(h) H / h,    h = |H|,

with an initial susceptibility ``chi0`` and a saturation magnetization ``Ms``
(:class:`Magnetization`): Langevin's ``m = Ms L(3 chi0 h / Ms)`` (``L(x) = coth x - 1/x``),
``Ms tanh(chi0 h / Ms)``, ``(2 Ms / pi) arctan(pi chi0 h / (2 Ms))`` or Fröhlich and
Kennelly's ``chi0 h / (1 + chi0 h / Ms)``: reversible, isotropic, without hysteresis. The
induction derives from the coenergy ``psi*(H) = mu0 (h²/2 + int_0^h m)``, convex, and the
potential minimizes its integral over the cell: Newton's method on the potential, its
tangent ``mu0 (I + m' hh + m/h (I - hh))`` (``hh = H H / h²``) symmetric positive definite
(:func:`magnetization_curve`, on the tetrahedral mesh of a periodic cell, by finite
elements). The effective induction ``B_bar = <B>`` of each applied field ``H_bar``, its
magnetization ``B_bar / mu0 - H_bar``: the magnetization curve of the composite, its
initial permeability that of the linear problems and its saturation the volume mean of
those of its phases.

Exact references: layers (:func:`laminate_curve`: the field along the layers and the
induction across them are uniform); the coenergy, whose derivative is the induction.

References: J. A. Stratton, Electromagnetic Theory (1941); D. C. Jiles, Introduction to
Magnetism and Magnetic Materials (1991); K. Danas, S. V. Kankanala, N. Triantafyllidis,
J. Mech. Phys. Solids 60 (2012) 120 (the magnetization of magnetorheological elastomers).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from morphogen._jit import njit
from morphogen._utils import as_number
from morphogen.homogenization.fe import _geometry, _point_gradients
from morphogen.mesh.tetra import TetMesh
from morphogen.stopping import checkpoint

__all__ = [
    "LAWS",
    "MU0",
    "Magnetization",
    "MagnetizationCurve",
    "entry_names",
    "laminate_curve",
    "magnetization_curve",
]

#: The permeability of vacuum (H/m), SI
MU0 = 4e-7 * math.pi
#: The laws of saturating magnetization
LAWS = ("langevin", "tanh", "arctan", "frohlich")


#: The coefficients of the series of ``L(x) / x``, ``L'(x)`` and ``ln(sinh x / x) / x²`` in
#: powers of ``x²`` (Bernoulli's numbers: ``L(x) = sum 2^2n B_2n x^(2n-1) / (2n)!``)
_SERIES_L = (1 / 3, -1 / 45, 2 / 945, -1 / 4725, 2 / 93555, -1382 / 638512875, 4 / 18243225)
_SERIES_SLOPE = tuple((2 * n + 1) * c for n, c in enumerate(_SERIES_L))
_SERIES_LOG = tuple(c / (2 * n + 2) for n, c in enumerate(_SERIES_L))


def _horner(coefficients, y: np.ndarray) -> np.ndarray:
    out = np.zeros_like(y)
    for c in reversed(coefficients):
        out = out * y + c
    return out


def _langevin(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``L(x) = coth x - 1/x``, its derivative and ``ln(sinh x / x)`` (its integral): their
    series below 0.3 (where the closed forms cancel), the closed forms beyond."""
    x = np.asarray(x, dtype=float)
    small = x < 0.3
    y = np.where(small, x * x, 0.0)
    safe = np.where(small, 1.0, x)
    decay = np.exp(-2.0 * safe)
    value = np.where(small, x * _horner(_SERIES_L, y), 1.0 / np.tanh(safe) - 1.0 / safe)
    # 1 / sinh² x = 4 exp(-2x) / (1 - exp(-2x))², without overflow
    slope = np.where(small, _horner(_SERIES_SLOPE, y),
                     1.0 / safe**2 - 4.0 * decay / (1.0 - decay) ** 2)  # fmt: skip
    # ln(sinh x / x) = x + ln(1 - exp(-2x)) - ln(2x)
    integral = np.where(small, y * _horner(_SERIES_LOG, y),
                        safe + np.log1p(-decay) - np.log(2.0 * safe))  # fmt: skip
    return value, slope, integral


@dataclass(frozen=True)
class Magnetization:
    """The saturating magnetization of a soft ferromagnetic phase (see the module): its
    ``law`` (:data:`LAWS`), its initial ``susceptibility`` ``chi0`` and its ``saturation``
    magnetization ``Ms`` (A/m, or the unit of the fields), ``vacuum`` the permeability of
    vacuum in the units of the problem (SI by default)."""

    susceptibility: float
    saturation: float
    law: str = "langevin"
    vacuum: float = MU0

    def __post_init__(self) -> None:
        if self.law not in LAWS:
            raise ValueError(f"magnetization.law: one of {LAWS}, got {self.law!r}")
        for name in ("susceptibility", "saturation", "vacuum"):
            value = as_number(getattr(self, name), f"magnetization.{name}")
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"magnetization.{name}: a positive value, got {value!r}")
            object.__setattr__(self, name, value)

    @classmethod
    def from_config(cls, spec) -> Magnetization:
        """A mapping ``susceptibility``, ``saturation``, ``law`` (default ``langevin``) and
        ``vacuum``."""
        if isinstance(spec, Magnetization):
            return spec
        if not isinstance(spec, dict):
            raise ValueError("magnetization: a mapping (susceptibility, saturation, law)")
        allowed = {"susceptibility", "saturation", "law", "vacuum"}
        unknown = sorted(set(spec) - allowed)
        if unknown:
            raise ValueError(f"magnetization: unknown keys {unknown}; allowed: {sorted(allowed)}")
        if not {"susceptibility", "saturation"} <= set(spec):
            raise ValueError("magnetization: its susceptibility and its saturation")
        return cls(**spec)

    def to_config(self) -> dict:
        out = {"susceptibility": self.susceptibility, "saturation": self.saturation,
               "law": self.law}  # fmt: skip
        if self.vacuum != MU0:
            out["vacuum"] = self.vacuum
        return out

    @property
    def permeability(self) -> float:
        """The initial permeability ``mu0 (1 + chi0)``: that of the linear problems."""
        return self.vacuum * (1.0 + self.susceptibility)

    def magnitude(self, h) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The magnetization ``m(h)`` of the fields ``h >= 0``, its derivative ``m'(h)`` and
        its integral ``int_0^h m``."""
        h = np.asarray(h, dtype=float)
        chi, ms = self.susceptibility, self.saturation
        if self.law == "langevin":
            x = 3.0 * chi * h / ms
            value, slope, integral = _langevin(x)
            return ms * value, 3.0 * chi * slope, ms * ms / (3.0 * chi) * integral
        if self.law == "tanh":
            x = chi * h / ms
            t = np.tanh(x)
            # ln cosh x = ln(1 + 2 sinh²(x/2)) near zero, x + ln(1 + exp(-2x)) - ln 2 beyond
            near = np.log1p(2.0 * np.sinh(0.5 * np.minimum(x, 20.0)) ** 2)
            far = x + np.log1p(np.exp(-2.0 * x)) - math.log(2.0)
            return ms * t, chi * (1.0 - t * t), ms * ms / chi * np.where(x < 20.0, near, far)
        if self.law == "arctan":
            x = 0.5 * math.pi * chi * h / ms
            a = 2.0 * ms / math.pi
            return (a * np.arctan(x), chi / (1.0 + x * x),
                    a * (h * np.arctan(x) - ms / (math.pi * chi) * np.log1p(x * x)))  # fmt: skip
        y = chi * h / ms  # Fröhlich and Kennelly
        r = 1.0 + y
        # y - ln(1 + y), its series near zero
        rest = np.where(y < 1e-3, y * y / 2.0 - y**3 / 3.0 + y**4 / 4.0, y - np.log1p(y))
        return chi * h / r, chi / (r * r), ms * ms / chi * rest

    def induction(self, field) -> tuple[np.ndarray, np.ndarray]:
        """The induction ``B = mu0 (H + M)`` of the fields ``field`` (n x 3) and its tangent
        ``dB/dH`` (n x 3 x 3)."""
        field = np.asarray(field, dtype=float).reshape(-1, 3)
        h = np.linalg.norm(field, axis=1)
        m, slope, _ = self.magnitude(h)
        tiny = h <= 1e-300
        safe = np.where(tiny, 1.0, h)
        secant = np.where(tiny, self.susceptibility, m / safe)  # m / h, chi0 at zero field
        slope = np.where(tiny, self.susceptibility, slope)
        unit = field / safe[:, None]
        b = self.vacuum * field * (1.0 + secant)[:, None]
        outer = unit[:, :, None] * unit[:, None, :]
        eye = np.eye(3)
        tangent = self.vacuum * ((1.0 + secant)[:, None, None] * eye
                                 + (slope - secant)[:, None, None] * outer)  # fmt: skip
        return b, tangent

    def coenergy(self, field) -> np.ndarray:
        """The coenergy ``mu0 (h²/2 + int_0^h m)`` of the fields (n x 3)."""
        h = np.linalg.norm(np.asarray(field, dtype=float).reshape(-1, 3), axis=1)
        return self.vacuum * (0.5 * h * h + self.magnitude(h)[2])

    def field_of(self, b) -> np.ndarray:
        """The field ``h`` of an induction ``b = mu0 (h + m(h))`` along it (the inverse law,
        by Newton's method from the linear guess): ``b >= 0``."""
        b = np.asarray(b, dtype=float)
        h = b / self.permeability
        for _ in range(200):
            m, slope, _ = self.magnitude(h)
            step = (self.vacuum * (h + m) - b) / (self.vacuum * (1.0 + slope))
            h = np.maximum(h - step, 0.5 * h)
            if np.all(np.abs(step) <= 1e-15 * np.maximum(h, 1e-300)):
                break
        return h


# -- the finite elements of the potential -----------------------------------------------


@njit(cache=True)
def _gradients(nodes, elements, order, psi, gp, gw):
    """The gradient of the potential ``psi`` at the points of the quadrature of each element
    and their weights (the volume they stand for)."""
    n_el, nn = elements.shape
    ng = gp.shape[0]
    out = np.zeros((n_el, ng, 3))
    weights = np.zeros((n_el, ng))
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    for e in range(n_el):
        vol, curved = _geometry(nodes, elements, e, x, gl, dev)
        for g in range(ng):
            ratio = _point_gradients(order, curved, gl, dev, gp[g], grad)
            weights[e, g] = gw[g] * vol * ratio
            for a in range(nn):
                v = psi[elements[e, a]]
                for d in range(3):
                    out[e, g, d] += grad[a, d] * v
    return out, weights


@njit(cache=True)
def _residual(nodes, elements, order, flux, weights, gp, n_nodes, absolute=False):
    """``r_a = sum_points w grad N_a . B`` of the inductions ``flux`` at the points; with
    ``absolute``, the sums of the magnitudes of its terms (the size of its parts before
    they cancel)."""
    n_el, nn = elements.shape
    out = np.zeros(n_nodes)
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    for e in range(n_el):
        _, curved = _geometry(nodes, elements, e, x, gl, dev)
        for g in range(gp.shape[0]):
            _point_gradients(order, curved, gl, dev, gp[g], grad)
            w = weights[e, g]
            for a in range(nn):
                if absolute:
                    out[elements[e, a]] += w * (abs(grad[a, 0] * flux[e, g, 0])
                                                + abs(grad[a, 1] * flux[e, g, 1])
                                                + abs(grad[a, 2] * flux[e, g, 2]))  # fmt: skip
                else:
                    out[elements[e, a]] += w * (grad[a, 0] * flux[e, g, 0]
                                                + grad[a, 1] * flux[e, g, 1]
                                                + grad[a, 2] * flux[e, g, 2])  # fmt: skip
    return out


@njit(cache=True)
def _tangent(nodes, elements, order, tangents, weights, gp, indptr_n, indices_n, data):
    """The tangent ``sum_points w grad N_a . dB/dH . grad N_b`` into the CSR values of the
    pattern of the nodes (serial: the elements share rows)."""
    n_el, nn = elements.shape
    x = np.empty((4, 3))
    gl = np.empty((4, 3))
    dev = np.empty((6, 3))
    grad = np.empty((nn, 3))
    ke = np.empty((nn, nn))
    tb = np.empty((nn, 3))
    pos = np.empty((nn, nn), dtype=np.int64)
    for e in range(n_el):
        _, curved = _geometry(nodes, elements, e, x, gl, dev)
        ke[:, :] = 0.0
        for g in range(gp.shape[0]):
            _point_gradients(order, curved, gl, dev, gp[g], grad)
            w = weights[e, g]
            for b in range(nn):
                for i in range(3):
                    tb[b, i] = (tangents[e, g, i, 0] * grad[b, 0]
                                + tangents[e, g, i, 1] * grad[b, 1]
                                + tangents[e, g, i, 2] * grad[b, 2])  # fmt: skip
            for a in range(nn):
                for b in range(nn):
                    ke[a, b] += w * (grad[a, 0] * tb[b, 0] + grad[a, 1] * tb[b, 1]
                                     + grad[a, 2] * tb[b, 2])  # fmt: skip
        for a in range(nn):
            na = elements[e, a]
            lo = indptr_n[na]
            hi = indptr_n[na + 1]
            for b in range(nn):
                nb = elements[e, b]
                left, right = lo, hi
                while left < right:
                    mid = (left + right) // 2
                    if indices_n[mid] < nb:
                        left = mid + 1
                    else:
                        right = mid
                pos[a, b] = left
        for a in range(nn):
            for b in range(nn):
                data[pos[a, b]] += ke[a, b]


@dataclass
class MagnetizationCurve:
    """The magnetization curve of a composite (:func:`magnetization_curve`): the applied
    mean ``fields`` ``H_bar`` (n x 3), the mean ``inductions`` ``B_bar`` (n x 3), the
    ``coenergies`` (the mean of ``psi*``, per unit volume) and the Newton ``iterations`` of
    each; ``vacuum`` the permeability of vacuum."""

    fields: np.ndarray
    inductions: np.ndarray
    coenergies: np.ndarray
    iterations: np.ndarray
    vacuum: float = MU0

    @property
    def magnetizations(self) -> np.ndarray:
        """The mean magnetizations ``B_bar / mu0 - H_bar`` (n x 3)."""
        return self.inductions / self.vacuum - self.fields

    def projected(self) -> tuple[np.ndarray, np.ndarray]:
        """The fields and the magnetizations along the applied direction of each field
        (their magnitudes along the first nonzero field)."""
        norms = np.linalg.norm(self.fields, axis=1)
        unit = self.fields[np.argmax(norms > 0)] / norms.max()
        unit = unit / np.linalg.norm(unit)
        return self.fields @ unit, self.magnetizations @ unit

    def susceptibility(self) -> float:
        """The effective initial susceptibility: the magnetization over the field of the
        weakest nonzero field along it."""
        h, m = self.projected()
        k = int(np.argmin(np.where(np.abs(h) > 0, np.abs(h), np.inf)))
        return float(m[k] / h[k])

    def entries(self) -> dict[str, float]:
        """Scalar entries for the tables of results (:func:`entry_names`): the effective
        initial ``susceptibility`` and, the fields numbered from 1, the magnetization and the
        induction along the applied direction (``magnetization_1``, ``induction_1``...)."""
        h, m = self.projected()
        out = {"susceptibility": self.susceptibility()}
        unit = self.fields[np.argmax(np.abs(h))] / np.abs(h).max()
        for k in range(len(h)):
            out[f"magnetization_{k + 1}"] = float(m[k])
            out[f"induction_{k + 1}"] = float(self.inductions[k] @ unit)
        return out

    def to_dict(self) -> dict:
        h, m = self.projected()
        return {"fields": self.fields, "inductions": self.inductions,
                "magnetizations": self.magnetizations, "coenergies": self.coenergies,
                "iterations": self.iterations, "field": h, "magnetization": m,
                **self.entries()}  # fmt: skip


def entry_names(count: int) -> tuple[str, ...]:
    """The names of the scalar entries of a magnetization curve of ``count`` fields
    (:meth:`MagnetizationCurve.entries`)."""
    names = ["susceptibility"]
    for k in range(1, int(count) + 1):
        names += [f"magnetization_{k}", f"induction_{k}"]
    return tuple(names)


def _laws(materials, phases, vacuum):
    """The law of each phase: a :class:`Magnetization`, or a linear permeability tensor
    (vacuum for a void and for a phase that is not magnetic: neither)."""
    out = {}
    for p in phases:
        m = materials[int(p)]
        if not m.void and getattr(m, "magnetization", None) is not None:
            out[int(p)] = Magnetization.from_config(m.magnetization)
        elif not m.void and m.permeability is not None:
            out[int(p)] = m.matrix("magnetic")
        else:
            out[int(p)] = vacuum * np.eye(3)
    return out


def magnetization_curve(mesh: TetMesh, materials: dict, fields, *, vacuum: float = MU0,
                        tol: float = 1e-10, maxiter: int = 60,
                        solver: str = "auto") -> MagnetizationCurve:  # fmt: skip
    """The magnetization curve of the periodic cell of a tetrahedral mesh (its elements over
    the whole box): the mean induction of each applied mean field of ``fields`` (n x 3, or
    magnitudes along x), its phases linear (their ``permeability``; a void, or a phase
    with neither, is vacuum, ``vacuum`` its permeability) or saturating (their
    ``magnetization``: a :class:`Magnetization` or its mapping). Newton's method on the
    periodic potential, from the solution of the previous field scaled to the new one,
    until the residual is
    ``tol`` times the size of its parts; ``solver``: that of the linear problems of the
    mesh. :class:`MagnetizationCurve`."""
    from morphogen.homogenization.fe import GAUSS, FEThermalProblem, node_pattern
    from morphogen.homogenization.materials import Material

    if not isinstance(mesh, TetMesh):
        raise TypeError("magnetization_curve: the TetMesh of a periodic cell")
    applied = np.asarray(fields, dtype=float)
    if applied.ndim == 1:
        applied = np.outer(applied, [1.0, 0.0, 0.0])
    if applied.ndim != 2 or applied.shape[1] != 3 or not len(applied):
        raise ValueError("fields: the applied mean fields (n x 3, or magnitudes along x)")
    phases = np.unique(mesh.phase)
    missing = [int(p) for p in phases if int(p) not in materials]
    if missing:
        raise ValueError(f"no material for phase(s) {missing}")
    covered = float(np.abs(mesh.volumes()).sum()) / mesh.box_volume
    if covered < 1.0 - 1e-9:
        raise ValueError("magnetization_curve: a mesh of the whole box (the pores are vacuum: "
                         "mesh them as a void phase)")  # fmt: skip
    laws = _laws(materials, phases, vacuum)
    proxies = {int(p): Material(conductivity=1.0) for p in phases}
    problem = FEThermalProblem(mesh, proxies, "periodic", solver=solver)
    sub = problem.mesh
    t, rep = problem._reduction(("periodic",))
    gp, gw = GAUSS[sub.order]
    indptr_n, indices_n = node_pattern(sub.elements, sub.n_nodes)
    nodes = np.ascontiguousarray(sub.nodes)
    elements = np.ascontiguousarray(sub.elements, dtype=np.int64)
    phase_of = np.asarray(sub.phase)
    groups = {p: np.flatnonzero(phase_of == p) for p in laws}
    psi = np.zeros(sub.n_nodes)
    linear = None
    out_b = np.zeros((len(applied), 3))
    out_w = np.zeros(len(applied))
    iterations = np.zeros(len(applied), dtype=int)

    def evaluate(potential, hbar):
        """The inductions, tangents and coenergy of a potential, and its residual."""
        grad, weights = _gradients(nodes, elements, sub.order, potential, gp, gw)
        field = hbar[None, None, :] - grad
        flux = np.zeros_like(field)
        tangents = np.zeros((*field.shape, 3))
        energy = 0.0
        for p, law in laws.items():
            rows = groups[p]
            if not rows.size:
                continue
            h = field[rows].reshape(-1, 3)
            w = weights[rows].ravel()
            if isinstance(law, Magnetization):
                b, tan = law.induction(h)
                energy += float(w @ law.coenergy(h))
            else:
                b, tan = h @ law.T, np.broadcast_to(law, (h.shape[0], 3, 3))
                energy += 0.5 * float(w @ np.einsum("ni,ni->n", h, b))
            flux[rows] = b.reshape(rows.size, -1, 3)
            tangents[rows] = tan.reshape(rows.size, -1, 3, 3)
        residual = t.T @ _residual(nodes, elements, sub.order, flux, weights, gp, sub.n_nodes)
        return {"flux": flux, "tangents": tangents, "weights": weights, "energy": energy,
                "residual": residual}  # fmt: skip

    previous = None
    for k, hbar in enumerate(applied):
        checkpoint()
        if previous is not None and np.linalg.norm(previous) > 0:  # (the field scaled)
            psi *= np.linalg.norm(hbar) / np.linalg.norm(previous)
        state = evaluate(psi, hbar)
        # (the size of the parts of the residual before they cancel)
        size = _residual(nodes, elements, sub.order, state["flux"], state["weights"], gp,
                         sub.n_nodes, True)  # fmt: skip
        scale = float(np.linalg.norm(t.T @ size)) or 1.0
        for it in range(1, maxiter + 1):  # noqa: B007
            residual = state["residual"]
            if np.linalg.norm(residual) <= tol * scale:
                break
            data = np.zeros(indptr_n[-1])
            _tangent(nodes, elements, sub.order, state["tangents"], state["weights"], gp,
                     indptr_n, indices_n, data)  # fmt: skip
            matrix = sp.csr_matrix((data, indices_n, indptr_n), shape=(sub.n_nodes,) * 2)
            reduced = (t.T @ matrix @ t).tocsr()
            linear = (problem._linear_solver(reduced, t, rep) if linear is None
                      else linear.updated(reduced))  # fmt: skip
            step, _ = linear.solve(residual)
            move = t @ step
            slope = float(residual @ step)  # (the decrease of the coenergy along the step)
            alpha = 1.0
            while True:  # (a line search on the coenergy, which the potential minimizes)
                trial = evaluate(psi + alpha * move, hbar)
                drop = state["energy"] - trial["energy"]
                if drop >= 1e-4 * alpha * slope - 1e-13 * abs(state["energy"]) or alpha < 1e-3:
                    break
                alpha *= 0.5
            psi += alpha * move
            state = trial
        else:
            raise RuntimeError(f"magnetization_curve: Newton's method did not converge at the "
                               f"field {hbar.tolist()} in {maxiter} iterations")  # fmt: skip
        out_b[k] = (state["flux"] * state["weights"][:, :, None]).sum(axis=(0, 1)) / sub.box_volume
        out_w[k] = state["energy"] / sub.box_volume
        iterations[k] = it - 1
        previous = hbar
    return MagnetizationCurve(applied, out_b, out_w, iterations, vacuum)


def _secant(law, field) -> float:
    """``B / H`` of a field (n x 3) of a law (isotropic): the secant permeability."""
    if isinstance(law, Magnetization):
        h = float(np.linalg.norm(field))
        if h == 0.0:
            return law.permeability
        m = float(law.magnitude(h)[0])
        return law.vacuum * (1.0 + m / h)
    return float(law)


def laminate_curve(laws, fractions, fields, *, vacuum: float = MU0) -> np.ndarray:
    """The exact mean inductions of layers normal to x3 (``laws``: a :class:`Magnetization`
    or an isotropic permeability each; ``fractions``: their volume fractions) under the
    applied mean ``fields`` (n x 3): the field along the layers and the induction across
    them are the same in every layer. The normal field of each layer solves ``B3(H1, H2,
    h3) = beta`` (increasing in ``h3``, between ``beta`` over its initial permeability and
    over that of vacuum), and ``beta`` solves ``sum f h3(beta) = H3`` (increasing): Brent's
    method on both."""
    from scipy.optimize import brentq

    applied = np.atleast_2d(np.asarray(fields, dtype=float))
    f = np.asarray(fractions, dtype=float)
    out = np.zeros_like(applied)
    initial = [law.permeability if isinstance(law, Magnetization) else float(law) for law in laws]
    lowest = min([vacuum, *initial])
    highest = max(initial)

    def normal(law, tangential, beta) -> float:
        if not isinstance(law, Magnetization):
            return beta / float(law)
        if beta == 0.0:
            return 0.0

        def gap(h3):
            return _secant(law, np.array([*tangential, h3])) * h3 - beta

        ends = sorted((beta / law.permeability, beta / law.vacuum))
        return brentq(gap, ends[0], ends[1], xtol=1e-300, rtol=4 * np.finfo(float).eps,
                      maxiter=500)  # fmt: skip

    for k, hbar in enumerate(applied):
        tangential = hbar[:2]

        def mismatch(beta, tangential=tangential, target=hbar[2]):
            return sum(fi * normal(law, tangential, beta)
                       for fi, law in zip(f, laws, strict=True)) - target  # fmt: skip

        if hbar[2] == 0.0:
            beta = 0.0
        else:
            ends = sorted((lowest * hbar[2], highest * hbar[2]))
            beta = brentq(mismatch, ends[0], ends[1], xtol=1e-300,
                          rtol=4 * np.finfo(float).eps, maxiter=500)  # fmt: skip
        for fi, law in zip(f, laws, strict=True):
            field = np.array([*tangential, normal(law, tangential, beta)])
            out[k, :2] += fi * _secant(law, field) * tangential
        out[k, 2] = beta
    return out
