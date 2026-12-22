"""The conduction of heat in a part (:class:`ThermalProblem`): its temperature, steady or
transient, with the homogenized conductivity and heat capacity of each of its solids
(:class:`~morphogen.structures.material.EffectiveMaterial`, ``thermal=True`` in
:func:`~morphogen.structures.material.effective_material`), under the temperatures, fluxes,
exchanges and sources of its conditions (:class:`ThermalCondition`). Its temperature then
loads the elastic analysis of the part through the thermal expansion of its solids
(:class:`~morphogen.structures.problem.StructuralProblem`, ``temperature``).

**Conditions** (the units of the part: lengths of its unit, the conductivity, the heat
capacity, the fluxes and the powers of the units of its materials, times in seconds; in
millimetres, newtons and tonnes the powers are in mW and the heat capacities in
mJ/(mm³ K): the specific heats of the library in mJ/(t K), ``{"specific_heat":
"mJ/(Mg K)"}`` among the units of :func:`~morphogen.structures.material.
effective_material`):

``temperature``
    the temperature ``value`` held on the selection (faces, a point or a line);
``flux``
    a heat flux ``value`` per unit area entering the part through the faces (a negative
    one leaves it);
``heat``
    a total power ``value`` entering through the faces, spread over them by their area;
``convection``
    an exchange through the faces with a fluid at the temperature ``ambient``: the flux
    ``h (T∞ - T)`` enters the part, ``value`` the coefficient ``h``;
``source``
    a power ``value`` per unit volume produced in the whole part, or in its solids named
    (``names``).

A value may vary in time: a function of the time, or a table ``[[t0, v0], [t1, v1]...]``
interpolated linearly and held at its ends.

**Equations.** The temperatures ``T`` of the nodes solve ``C dT/dt + (K + H) T = f``:
``K`` the conduction matrix ``∫ ∇N_a · k ∇N_b dV`` (:func:`morphogen.homogenization.fe.
assemble`, the conductivity of each solid in the axes of the part), ``H`` the exchanges
``∫ h N_a N_b dA``, ``C`` the capacity matrix ``∫ ρc N_a N_b dV`` (consistent: the
conical product rule of degree 5 with the Jacobian of the curved elements,
:func:`~morphogen.structures.problem.mass_matrix`), and ``f`` the fluxes ``∫ q N_a dA``,
the exchanges ``∫ h T∞ N_a dA`` and the sources ``∫ s N_a dV`` (the rule of Radon on the
faces, exact to the degree 5). The temperatures held are eliminated. Steady
(:meth:`ThermalProblem.solve`): ``(K + H) T = f``, which needs a temperature held or an
exchange. Transient (:meth:`ThermalProblem.transient`): from the temperature ``initial``,
the θ-method over equal steps ``Δt``::

    (C/Δt + θ (K + H)) T(n+1) = (C/Δt - (1 - θ) (K + H)) T(n) + θ f(n+1) + (1 - θ) f(n)

(``θ = 1`` backward Euler, of order 1 and free of oscillations; ``θ = ½``
Crank–Nicolson, of order 2), the matrix factorized once when the exchanges do not vary.

**Results** (:class:`ThermalResult`): the temperatures of the nodes at the times kept;
the element means of their gradient and of the heat flux ``-k ∇T``; the heat entering
the part through each condition (the reactions of the temperatures held, the exchanges,
the fluxes and the sources: over each step the means that the θ-method weighs), whose sum
is the heat stored, ``1ᵀ C (T(n+1) - T(n)) / Δt``, to the tolerance of the solver: the
balance of the discrete equations, zero in a steady state.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy.sparse as sp

from morphogen import stopping
from morphogen._utils import as_numbers
from morphogen.structures.conditions import SELECTION_KEYS, Selection

#: The kinds of thermal conditions
KINDS = ("temperature", "flux", "heat", "convection", "source")
#: The θ of the θ-method by default (backward Euler)
THETA = 1.0


def schedule(value, name: str = "value"):
    """A value that may vary in time (see the module): a number, a function of the time,
    or a table ``[[t0, v0], [t1, v1]...]`` (times increasing), kept as a tuple of pairs."""
    if callable(value):
        return value
    if value is None:
        raise ValueError(f"{name}: a value")
    table = as_numbers(value, name)
    if table.ndim == 0:
        if not np.isfinite(table):
            raise ValueError(f"{name}: a finite value")
        return float(table)
    if table.ndim != 2 or table.shape[1] != 2 or not len(table) or not np.all(np.isfinite(table)):
        raise ValueError(f"{name}: a number, a function of the time or a table [[t, value]...]")
    if np.any(np.diff(table[:, 0]) <= 0):
        raise ValueError(f"{name}: the times of the table increasing")
    return tuple(tuple(row) for row in table.tolist())


def value_at(value, time: float) -> float:
    """The value of a :func:`schedule` at ``time`` (a table interpolated linearly, held at
    its ends)."""
    if callable(value):
        return float(value(float(time)))
    if isinstance(value, tuple):
        table = np.asarray(value)
        return float(np.interp(float(time), table[:, 0], table[:, 1]))
    return float(value)


def _varies(value) -> bool:
    return callable(value) or isinstance(value, tuple)


def _plain(value):
    """A value of a schedule for JSON: a number, a table, or the name of a function."""
    if callable(value):
        return getattr(value, "__name__", "function")
    if isinstance(value, tuple):
        return [list(row) for row in value]
    return value


@dataclass(frozen=True)
class ThermalCondition:
    """A condition of the conduction of heat (see the module): its ``kind`` among
    :data:`KINDS`, its ``value`` (a number, a function of the time or a table), the
    ``ambient`` temperature of an exchange (``convection``), what it acts on (``where``,
    a :class:`~morphogen.structures.conditions.Selection`; for a ``source`` none, the
    whole part, or the ``names`` of solids) and a ``name`` that the results give it."""

    kind: str
    value: object = None
    where: Selection | None = None
    ambient: object = 0.0
    name: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"thermal condition: one of {', '.join(KINDS)}, got {self.kind!r}")
        object.__setattr__(self, "value", schedule(self.value, f"{self.kind}.value"))
        if self.kind == "convection":
            object.__setattr__(self, "ambient", schedule(self.ambient, "convection.ambient"))
            if not _varies(self.value) and not self.value >= 0.0:
                raise ValueError("convection: a coefficient of exchange, non-negative")
        else:
            object.__setattr__(self, "ambient", None)
        w = self.where
        if self.kind == "source":
            others = [k for k in SELECTION_KEYS if k not in ("names", "angle")]
            if w is not None and (w.names is None or any(getattr(w, k) is not None
                                                         for k in others)):  # fmt: skip
                raise ValueError("source: in the whole part (no selection), or in the solids "
                                 "named (names)")  # fmt: skip
        elif w is None:
            raise ValueError(f"{self.kind}: what it acts on (faces, plane, box, point...)")
        elif self.kind != "temperature" and w.selects_nodes:
            raise ValueError(f"{self.kind}: on faces, not at a point or on a line")

    @property
    def label(self) -> str:
        return self.name or self.kind

    @property
    def steady(self) -> bool:
        """Whether its values do not vary in time."""
        return not _varies(self.value) and (self.ambient is None or not _varies(self.ambient))

    def at(self, time: float) -> float:
        """Its value at ``time``."""
        return value_at(self.value, time)

    def ambient_at(self, time: float) -> float:
        """The temperature of the fluid of an exchange at ``time``."""
        return value_at(self.ambient, time)

    @classmethod
    def from_config(cls, spec, index: int = 0) -> ThermalCondition:
        """A condition of a mapping: ``type`` (:data:`KINDS`), ``value``, ``ambient``,
        ``name`` and the keys of its selection, or ``where`` holding them."""
        if isinstance(spec, ThermalCondition):
            return spec
        if not isinstance(spec, dict):
            raise ValueError(f"conditions[{index}]: a mapping with its type")
        spec = dict(spec)
        kind = spec.pop("type", None)
        if kind is None:
            raise ValueError(f"conditions[{index}]: its type ({', '.join(KINDS)})")
        name = str(spec.pop("name", "") or f"{kind}_{index + 1}")
        value = spec.pop("value", None)
        ambient = spec.pop("ambient", 0.0)
        where = spec.pop("where", None)
        selection_keys = {k: spec.pop(k) for k in list(spec) if k in SELECTION_KEYS}
        if spec:
            raise ValueError(f"conditions[{index}]: unknown keys {sorted(spec)}")
        if where is not None and selection_keys:
            raise ValueError(f"conditions[{index}]: the selection in where, or beside it")
        if where is None and selection_keys:
            where = selection_keys
        try:
            selection = None if where is None else Selection.from_config(where)
            return cls(str(kind), value, selection, ambient, name)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"conditions[{index}] ({name}): {exc}") from None

    def to_dict(self) -> dict:
        out = {"type": self.kind, "name": self.label, "value": _plain(self.value)}
        if self.kind == "convection":
            out["ambient"] = _plain(self.ambient)
        if self.where is not None:
            out["where"] = self.where.to_dict()
        return out


def temperature(where, value, name: str = "") -> ThermalCondition:
    """The temperature held on ``where`` (a :class:`~morphogen.structures.conditions.
    Selection` or its mapping: faces, a point or a line)."""
    return ThermalCondition("temperature", value, Selection.from_config(where), name=name)


def heat_flux(where, value, *, total: bool = False, name: str = "") -> ThermalCondition:
    """A heat flux per unit area entering through faces, or (``total``) a total power
    spread over them by their area."""
    kind = "heat" if total else "flux"
    return ThermalCondition(kind, value, Selection.from_config(where), name=name)


def convection(where, coefficient, ambient=0.0, name: str = "") -> ThermalCondition:
    """An exchange through faces with a fluid at the temperature ``ambient``, of
    ``coefficient`` ``h``: the flux ``h (T∞ - T)`` enters the part."""
    return ThermalCondition("convection", coefficient, Selection.from_config(where), ambient,
                            name)  # fmt: skip


def heat_source(value, names=None, name: str = "") -> ThermalCondition:
    """A power per unit volume produced in the whole part, or in its solids ``names``."""
    where = None if names is None else Selection.from_config({"names": names})
    return ThermalCondition("source", value, where, name=name)


@dataclass
class ThermalResult:
    """The solution of a :class:`ThermalProblem` (see the module): the ``times`` kept and
    the ``temperature`` of the nodes at each (times x nodes; one time for a steady state),
    the heat entering the part through each condition (``flows``, by their names: one
    value per time, NaN at the start of a transient), the heat ``stored`` per unit time,
    and the solver's ``info``."""

    problem: ThermalProblem = field(repr=False)
    times: np.ndarray
    temperature: np.ndarray = field(repr=False)
    flows: dict = field(default_factory=dict)
    stored: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    @property
    def mesh(self):
        return self.problem.mesh

    @property
    def final(self) -> np.ndarray:
        """The temperature of the nodes at the last time."""
        return self.temperature[-1]

    def temperature_at(self, time: float) -> np.ndarray:
        """The temperature of the nodes at ``time``, interpolated linearly between the
        times kept (held at the ends)."""
        t = np.asarray(self.times, dtype=float)
        k = int(np.searchsorted(t, float(time)))
        if k <= 0:
            return self.temperature[0].copy()
        if k >= len(t):
            return self.temperature[-1].copy()
        s = (float(time) - t[k - 1]) / (t[k] - t[k - 1])
        return (1.0 - s) * self.temperature[k - 1] + s * self.temperature[k]

    def at(self, points, time: float | None = None) -> np.ndarray:
        """The temperature at ``points`` (n x 3), interpolated in the elements that hold
        them by their shape functions (the barycentric coordinates of their corners): its
        history (times x n), or its value at ``time`` (n)."""
        from morphogen.structures.problem import shape_values

        p = np.atleast_2d(np.asarray(points, dtype=float))
        elements, bary = self.problem.locate(p)
        shapes = np.stack([shape_values(self.mesh.order, b[None])[0] for b in bary])
        nodes = self.mesh.elements[elements]
        if time is None:
            return np.einsum("na,tna->tn", shapes, self.temperature[:, nodes])
        return np.einsum("na,na->n", shapes, self.temperature_at(time)[nodes])

    def gradients(self, step: int = -1) -> dict[str, np.ndarray]:
        """The element means of the gradient of the temperature, of the heat flux ``-k
        ∇T`` and of the dissipation ``∇T · k ∇T`` at a time kept."""
        from morphogen.homogenization.fe import GAUSS, _thermal_fields

        mesh = self.mesh
        gp, gw = GAUSS[mesh.order]
        t = np.ascontiguousarray(self.temperature[step], dtype=float)
        grad, flux, dissipation = _thermal_fields(
            mesh.nodes, mesh.elements, mesh.order,
            np.ascontiguousarray(mesh.phase, dtype=np.int64), self.problem.conductivities(),
            t, gp, gw)  # fmt: skip
        return {"gradient": grad, "flux": flux, "dissipation": dissipation}

    def balance(self) -> np.ndarray:
        """The heat entering through the conditions less that stored, at each time
        (zero to the tolerance of the solver; NaN at the start of a transient)."""
        total = sum((np.asarray(v, dtype=float) for v in self.flows.values()),
                    np.zeros(len(self.times)))  # fmt: skip
        stored = np.zeros(len(self.times)) if self.stored is None else self.stored
        return total - stored

    def summary(self) -> dict:
        """The results in a mapping of plain values (JSON)."""
        nodes = self.mesh.nodes
        final = self.final
        hot, cold = int(np.argmax(final)), int(np.argmin(final))
        out = {
            "times": np.asarray(self.times).tolist(),
            "max_temperature": float(final[hot]),
            "max_temperature_at": nodes[hot].tolist(),
            "min_temperature": float(final[cold]),
            "min_temperature_at": nodes[cold].tolist(),
            "flows": {k: float(np.asarray(v)[-1]) for k, v in self.flows.items()},
            "stored": float(self.stored[-1]) if self.stored is not None else 0.0,
            "solver": self.info,
        }
        return out

    def write_vtu(self, path, step: int = -1):
        """The mesh, the temperature of the nodes and the element gradients and fluxes at
        a time kept, for ParaView (``.vtu``)."""
        from morphogen.io.meshes import write_vtu_tet

        fields = self.gradients(step)
        point = {"temperature": np.asarray(self.temperature[step], dtype=np.float64)}
        cell = {"gradient": fields["gradient"], "heat_flux": fields["flux"]}
        return write_vtu_tet(path, self.mesh, cell_data=cell, point_data=point)

    def write_series(self, directory, name: str = "thermal") -> Path:
        """The fields of every time kept (``<name>_0000.vtu``...) and the collection that
        gives them their times for ParaView (``<name>.pvd``, returned)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        entries = []
        for k, t in enumerate(np.asarray(self.times, dtype=float)):
            target = directory / f"{name}_{k:04d}.vtu"
            self.write_vtu(target, step=k)
            entries.append(f'    <DataSet timestep="{t:.10g}" part="0" file="{target.name}"/>')
        collection = directory / f"{name}.pvd"
        collection.write_text('<?xml version="1.0"?>\n<VTKFile type="Collection" '
                              'version="0.1">\n  <Collection>\n' + "\n".join(entries)
                              + "\n  </Collection>\n</VTKFile>\n", encoding="utf-8")  # fmt: skip
        return collection


class ThermalProblem:
    """The conduction of heat in a part (see the module): ``mesh`` its
    :class:`~morphogen.io.cad.CadMesh`; ``materials`` the behaviour of its solids (as in
    :class:`~morphogen.structures.problem.StructuralProblem`: their ``conductivity`` for
    any conduction, their heat ``capacity`` for a transient one); ``conditions`` its
    temperatures, fluxes, exchanges and sources (:class:`ThermalCondition` or their
    mappings)."""

    def __init__(self, mesh, materials, conditions=()):
        from morphogen.structures.problem import solid_materials

        self.cad = mesh
        self.mesh = mesh.mesh
        self.materials = solid_materials(mesh, materials)
        self.conditions = []
        for k, spec in enumerate(conditions):
            c = ThermalCondition.from_config(spec, k)
            if not c.name:
                c = dataclasses.replace(c, name=f"{c.kind}_{k + 1}")
            self.conditions.append(c)
        names = [c.label for c in self.conditions]
        if len(set(names)) != len(names):
            raise ValueError(f"thermal conditions: names given twice in {names}")
        self._conduction = None
        self._capacity = None
        self._units = {}
        self._held = None
        self._inverses = None

    @property
    def n_dofs(self) -> int:
        return self.mesh.n_nodes

    def _solid(self, k: int) -> str:
        return self.cad.body.solids[k].name

    def conductivities(self) -> np.ndarray:
        """The conductivity of each material in the axes of the part (materials x 3 x 3)."""
        out = []
        for k, m in enumerate(self.materials):
            if m.conductivity is None:
                raise ValueError(f"the conductivity of the material of the solid "
                                 f"{self._solid(k)!r} is not known")  # fmt: skip
            out.append(m.part_conductivity)
        return np.ascontiguousarray(out)

    def conduction(self) -> sp.csr_matrix:
        """The conduction matrix ``∫ ∇N_a · k ∇N_b dV``."""
        from morphogen.homogenization.fe import assemble

        if self._conduction is None:
            self._conduction = assemble(self.mesh, 1, self.mesh.phase, self.conductivities())
        return self._conduction

    def capacity(self) -> sp.csr_matrix:
        """The capacity matrix ``∫ ρc N_a N_b dV`` (consistent)."""
        from morphogen.structures.problem import mass_matrix

        if self._capacity is None:
            values = []
            for k, m in enumerate(self.materials):
                if m.capacity is None:
                    raise ValueError(f"the heat capacity of the material of the solid "
                                     f"{self._solid(k)!r} is not known (capacity)")  # fmt: skip
                values.append(m.capacity)
            self._capacity = mass_matrix(self.mesh, np.asarray(values)[self.mesh.phase])
        return self._capacity

    def _unit(self, c: ThermalCondition):
        """The vector of a condition for a unit value (``∫ N_a dA`` of its faces, spread
        by their area for a total power, ``∫ N_a dV`` of its solids), and for an exchange
        the matrix ``∫ N_a N_b dA`` of its faces."""
        from morphogen.structures.problem import body_integrals, face_integrals

        cached = self._units.get(c.label)
        if cached is not None:
            return cached
        n = self.n_dofs
        vector = np.zeros(n)
        matrix = None
        if c.kind == "source":
            elements = np.arange(self.mesh.n_elements)
            if c.where is not None:
                solids = [k for k, s in enumerate(self.cad.body.solids) if s.name in c.where.names]
                if not solids:
                    known = [s.name for s in self.cad.body.solids]
                    raise ValueError(f"{c.label}: no solid named {list(c.where.names)} "
                                     f"(the solids: {known})")  # fmt: skip
                elements = np.flatnonzero(np.isin(self.mesh.phase, solids))
            np.add.at(vector, self.mesh.elements[elements], body_integrals(self.mesh)[elements])
        else:
            faces = self.cad.faces[c.where.triangles(self.cad)]
            values, areas = face_integrals(self.mesh.nodes, faces)
            magnitude = np.linalg.norm(areas, axis=2)  # (faces, points)
            np.add.at(vector, faces, np.einsum("qa,kq->ka", values, magnitude))
            if c.kind == "heat":
                vector /= float(magnitude.sum())
            if c.kind == "convection":
                nn = faces.shape[1]
                data = np.einsum("kq,qa,qb->kab", magnitude, values, values, optimize=True)
                rows = np.repeat(faces, nn, axis=1).ravel()
                cols = np.tile(faces, (1, nn)).ravel()
                matrix = sp.coo_matrix((data.ravel(), (rows, cols)), shape=(n, n)).tocsr()
        self._units[c.label] = (vector, matrix)
        return vector, matrix

    def loads(self, time: float = 0.0) -> tuple[np.ndarray, dict]:
        """The vector ``f`` of the fluxes, powers, exchanges and sources at ``time``, and
        the part of each condition (by their names)."""
        f = np.zeros(self.n_dofs)
        parts = {}
        for c in self.conditions:
            if c.kind == "temperature":
                continue
            vector, _ = self._unit(c)
            scale = c.at(time) * (c.ambient_at(time) if c.kind == "convection" else 1.0)
            parts[c.label] = scale * vector
            f += parts[c.label]
        return f, parts

    def exchange(self, time: float = 0.0) -> tuple[sp.csr_matrix, dict]:
        """The matrix ``H`` of the exchanges at ``time``, and that of each (by their
        names)."""
        n = self.n_dofs
        total = sp.csr_matrix((n, n))
        parts = {}
        for c in self.conditions:
            if c.kind != "convection":
                continue
            _, matrix = self._unit(c)
            parts[c.label] = c.at(time) * matrix
            total = total + parts[c.label]
        return total.tocsr(), parts

    def held(self) -> dict[str, np.ndarray]:
        """The nodes of each condition that holds the temperature (a node held by several
        belongs to the last)."""
        if self._held is None:
            owner = np.full(self.n_dofs, -1)
            temperatures = [c for c in self.conditions if c.kind == "temperature"]
            for k, c in enumerate(temperatures):
                owner[c.where.nodes(self.cad)] = k
            self._held = {c.label: np.flatnonzero(owner == k) for k, c in enumerate(temperatures)}
        return self._held

    def prescribed(self, time: float = 0.0) -> np.ndarray:
        """The temperatures held at ``time`` (NaN where free)."""
        values = np.full(self.n_dofs, np.nan)
        by_label = {c.label: c for c in self.conditions}
        for label, nodes in self.held().items():
            values[nodes] = by_label[label].at(time)
        return values

    def locate(self, points) -> tuple[np.ndarray, np.ndarray]:
        """The element that holds each point (n x 3; the nearest when none does) and the
        barycentric coordinates of the point in its corners (n x 4)."""
        mesh = self.mesh
        if self._inverses is None:
            corners = mesh.nodes[mesh.elements[:, :4]]
            edges = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
            self._inverses = (corners[:, 0], np.linalg.inv(edges))
        origin, inverse = self._inverses
        p = np.atleast_2d(np.asarray(points, dtype=float))
        found, coordinates = [], []
        for x in p:
            rest = np.einsum("eij,ej->ei", inverse, x - origin)
            bary = np.concatenate([1.0 - rest.sum(axis=1, keepdims=True), rest], axis=1)
            e = int(np.argmax(bary.min(axis=1)))
            found.append(e)
            coordinates.append(bary[e])
        return np.asarray(found), np.asarray(coordinates)

    def _solver(self, matrix, method: str, tolerance: float):
        from morphogen.homogenization.solvers import LinearSolver

        return LinearSolver(matrix, method=method, tol=tolerance,
                            near_null=np.ones((matrix.shape[0], 1)))  # fmt: skip

    def _check(self, held: np.ndarray) -> None:
        if not held.any() and not any(c.kind == "convection" for c in self.conditions):
            raise ValueError("the conditions fix no temperature: hold one (temperature) or "
                             "exchange heat with a fluid (convection)")  # fmt: skip

    def _flows(self, residual, inflows: dict) -> dict:
        """The heat entering through each condition: the sums of the residual on the nodes
        held by each temperature, and the inflows of the others."""
        out = {label: float(residual[nodes].sum()) for label, nodes in self.held().items()}
        out.update(inflows)
        return {c.label: out[c.label] for c in self.conditions}

    @staticmethod
    def _inflows(temps: np.ndarray, parts: dict, matrices: dict) -> dict:
        """The heat entering through the conditions other than temperatures: the sums of
        their loads, less ``H T`` for the exchanges."""
        out = {}
        for label, part in parts.items():
            value = float(part.sum())
            if label in matrices:
                value -= float((matrices[label] @ temps).sum())
            out[label] = value
        return out

    def solve(self, *, time: float = 0.0, solver: str = "auto",
              tolerance: float = 1e-10) -> ThermalResult:  # fmt: skip
        """The steady state (:class:`ThermalResult`), the values of the conditions at
        ``time``: ``solver`` among ``auto``, ``direct``, ``amg`` and ``cg``
        (:mod:`morphogen.homogenization.solvers`) and its relative ``tolerance``."""
        t0 = perf_counter()
        values = self.prescribed(time)
        held = ~np.isnan(values)
        exchange, by_exchange = self.exchange(time)
        self._check(held)
        k = (self.conduction() + exchange).tocsr()
        f, parts = self.loads(time)
        t = np.zeros(self.n_dofs)
        t[held] = values[held]
        free = np.flatnonzero(~held)
        fixed = np.flatnonzero(held)
        rhs = f[free] - k[free][:, fixed] @ t[fixed]
        assembled = perf_counter()
        linear = self._solver(k[free][:, free].tocsr(), solver, tolerance)
        x, info = linear.solve(rhs)
        t[free] = x
        residual = k @ t - f
        flows = self._flows(residual, self._inflows(t, parts, by_exchange))
        timing = {"assembly_s": round(assembled - t0, 4), "total_s": round(perf_counter() - t0, 4)}
        return ThermalResult(
            problem=self,
            times=np.array([float(time)]),
            temperature=t[None],
            flows={key: np.array([v]) for key, v in flows.items()},
            stored=np.zeros(1),
            info={**info.to_dict(), **timing},
        )

    def transient(self, duration: float, steps: int, *, theta: float = THETA, initial=0.0,
                  save: int = 1, solver: str = "direct",
                  tolerance: float = 1e-10) -> ThermalResult:  # fmt: skip
        """The temperature over ``duration`` in ``steps`` equal steps of the θ-method (see
        the module; ``theta`` in [½, 1], unconditionally stable) from the temperature
        ``initial`` (a number, one per node or a function of the positions; the
        temperatures held replace it where they hold): kept at the start, every ``save``
        steps and at the end."""
        from morphogen.structures.problem import nodal_field

        if not duration > 0 or int(steps) < 1:
            raise ValueError("duration: positive; steps: one or more")
        if not 0.5 <= float(theta) <= 1.0:
            raise ValueError("theta: between 0.5 (Crank-Nicolson) and 1 (backward Euler)")
        t0 = perf_counter()
        steps, theta, save = int(steps), float(theta), max(int(save), 1)
        dt = float(duration) / steps
        c = self.capacity() / dt
        k = self.conduction()
        values = self.prescribed(0.0)
        held = ~np.isnan(values)
        fixed, free = np.flatnonzero(held), np.flatnonzero(~held)
        temps = nodal_field(self.cad, initial, "initial")
        temps[held] = values[held]
        exchanges = [x for x in self.conditions if x.kind == "convection"]
        constant = all(x.steady for x in exchanges)
        h_old, by_old = self.exchange(0.0)
        f_old, parts_old = self.loads(0.0)
        a = None
        linear = None
        times, kept, flows, stored = [0.0], [temps.copy()], [None], [np.nan]
        iterations = 0
        for n in range(steps):
            stopping.step(n / steps, f"step {n + 1} of {steps}")
            t = (n + 1) * dt
            h_new, by_new = (h_old, by_old) if constant else self.exchange(t)
            f_new, parts_new = self.loads(t)
            if linear is None or not constant:
                a = (c + theta * (k + h_new)).tocsr()
                linear = self._solver(a[free][:, free].tocsr(), solver, tolerance)
                a_fixed = a[free][:, fixed]
            old = (k + h_old) @ temps
            rhs = c @ temps - (1.0 - theta) * old + theta * f_new + (1.0 - theta) * f_old
            new = np.empty_like(temps)
            new[fixed] = self.prescribed(t)[fixed]
            x, info = linear.solve(rhs[free] - a_fixed @ new[fixed])
            new[free] = x
            iterations += int(info.iterations)
            if (n + 1) % save == 0 or n + 1 == steps:
                residual = a @ new - rhs
                inflow_new = self._inflows(new, parts_new, by_new)
                inflow_old = self._inflows(temps, parts_old, by_old)
                inflows = {key: theta * inflow_new[key] + (1.0 - theta) * inflow_old[key]
                           for key in inflow_new}  # fmt: skip
                times.append(t)
                kept.append(new.copy())
                flows.append(self._flows(residual, inflows))
                stored.append(float((c @ (new - temps)).sum()))
            temps, f_old, parts_old, h_old, by_old = new, f_new, parts_new, h_new, by_new
        labels = [x.label for x in self.conditions]
        table = {label: np.array([np.nan if row is None else row[label] for row in flows])
                 for label in labels}  # fmt: skip
        return ThermalResult(
            problem=self,
            times=np.asarray(times),
            temperature=np.asarray(kept),
            flows=table,
            stored=np.asarray(stored),
            info={
                "solver": linear.method,
                "steps": steps,
                "step": dt,
                "theta": theta,
                "iterations": iterations,
                "total_s": round(perf_counter() - t0, 4),
            },
        )


def conduct(mesh, materials, conditions, **options) -> ThermalResult:
    """:class:`ThermalProblem` of a mesh, its materials and conditions, solved in a steady
    state, or transient with ``duration`` and ``steps`` among the ``options`` (those of
    :meth:`ThermalProblem.transient`, or of :meth:`ThermalProblem.solve`)."""
    problem = ThermalProblem(mesh, materials, conditions)
    if "duration" in options or "steps" in options:
        return problem.transient(options.pop("duration"), options.pop("steps"), **options)
    return problem.solve(**options)


__all__ = [
    "KINDS",
    "THETA",
    "ThermalCondition",
    "ThermalProblem",
    "ThermalResult",
    "conduct",
    "convection",
    "heat_flux",
    "heat_source",
    "schedule",
    "temperature",
    "value_at",
]
