"""Tests of a material point: one component of the strain or of the stress prescribed
along a history, the others at zero stress (tension, compression, cycles, creep,
relaxation, a shear, any history read from a file), and the responses of behaviours of
bricks to them, computed by the compiled kernels for many sets of parameters at once.

An :class:`Experiment` is driven by its history, as the material point simulators of
the laboratories are driven by the files of their tests: at the ``times`` of its points
(its first point the natural state), the ``control`` (``"strain"`` or ``"stress"``) of
its ``component`` takes the prescribed ``values``; the other variable of the component
is the response, compared with the ``measured`` values where there are some. Each
interval between two points is integrated in ``substeps`` steps (halved where Newton's
method fails).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from morphogen.behaviours import engine as eng
from morphogen.behaviours.bricks import Behaviour, Compiled

#: The components, in the order of the kernels (strains: engineering shears)
COMPONENTS = ("11", "22", "33", "23", "31", "12")
#: The kinds of tests (they choose the axes of the plots)
KINDS = ("tension", "cyclic", "creep", "relaxation", "history")
#: The headers of the columns of data files that are recognized (lower case)
_COLUMNS = {
    "time": ("time", "t", "temps", "time_s", "t_s"),
    "strain": ("strain", "eps", "epsilon", "e", "deformation", "def", "strain_11", "e11", "eps11"),
    "stress": ("stress", "sigma", "s", "contrainte", "stress_11", "s11", "sig11", "sigma11"),
    "temperature": ("temperature", "dt", "dtemp", "temp"),
}


@dataclass(frozen=True)
class Experiment:
    """A test of a material point (see the module): ``times`` (n, increasing),
    ``values`` (n) of the ``control`` of ``component``, the ``measured`` response (n, NaN
    where not measured; None: a test to simulate), the changes of ``temperature`` (n, or
    None), the steps per interval ``substeps`` (None: enough for about 200 steps), its
    ``weight`` among the tests of a calibration, its ``name`` and ``kind`` (one of
    :data:`KINDS`, for the plots)."""

    times: tuple
    values: tuple
    control: str = "strain"
    component: str = "11"
    measured: tuple | None = None
    temperature: tuple | None = None
    substeps: int | None = None
    weight: float = 1.0
    name: str = ""
    kind: str = "history"

    def __post_init__(self):
        t = np.asarray(self.times, dtype=float).ravel()
        v = np.asarray(self.values, dtype=float).ravel()
        if t.size < 2 or t.size != v.size:
            raise ValueError("experiment: at least two times, one value at each")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(v))):
            raise ValueError("experiment: finite times and values")
        if np.any(np.diff(t) <= 0):
            raise ValueError("experiment: strictly increasing times")
        if self.control not in ("strain", "stress"):
            raise ValueError("experiment: control 'strain' or 'stress'")
        if self.component not in COMPONENTS:
            raise ValueError(f"experiment: a component among {COMPONENTS}")
        if self.kind not in KINDS:
            raise ValueError(f"experiment: a kind among {KINDS}")
        if not self.weight > 0:
            raise ValueError("experiment: a positive weight")
        m = None
        if self.measured is not None:
            m = np.asarray(self.measured, dtype=float).ravel()
            if m.size != t.size:
                raise ValueError("experiment: one measured value per time (NaN: none)")
        temp = None
        if self.temperature is not None:
            temp = np.asarray(self.temperature, dtype=float).ravel()
            if temp.size != t.size or not np.all(np.isfinite(temp)):
                raise ValueError("experiment: one finite temperature per time")
        # the first point is the natural state: one is put before the history otherwise
        if t[0] != 0.0 or v[0] != 0.0 or (temp is not None and temp[0] != 0.0):
            lead = 1e-3 * (t[-1] - t[0]) if t[0] == 0.0 else 0.0
            t = np.concatenate([[0.0], t + lead]) if t[0] == 0.0 else np.concatenate([[0.0], t])
            v = np.concatenate([[0.0], v])
            if m is not None:
                m = np.concatenate([[np.nan], m])
            if temp is not None:
                temp = np.concatenate([[0.0], temp])
        if t[0] != 0.0 or np.any(np.diff(t) <= 0):
            raise ValueError("experiment: positive times (the natural state at time 0)")
        object.__setattr__(self, "times", tuple(t.tolist()))
        object.__setattr__(self, "values", tuple(v.tolist()))
        object.__setattr__(self, "measured", None if m is None else tuple(m.tolist()))
        object.__setattr__(self, "temperature", None if temp is None else tuple(temp.tolist()))
        if self.substeps is not None and int(self.substeps) < 1:
            raise ValueError("experiment: at least one substep")

    # -- what it is ------------------------------------------------------------------

    @property
    def n_points(self) -> int:
        return len(self.times)

    @property
    def response_name(self) -> str:
        """The variable compared: the stress of a test driven by the strain, and the
        reverse."""
        return "stress" if self.control == "strain" else "strain"

    @property
    def index(self) -> int:
        return COMPONENTS.index(self.component)

    @property
    def steps(self) -> int:
        """The steps of each interval."""
        if self.substeps is not None:
            return int(self.substeps)
        return max(1, math.ceil(200 / (self.n_points - 1)))

    @property
    def observed(self) -> np.ndarray:
        """The points where a response is measured."""
        if self.measured is None:
            return np.zeros(self.n_points, dtype=bool)
        return np.isfinite(np.asarray(self.measured))

    def label(self) -> str:
        return self.name or f"{self.kind} ({self.control} {self.component})"

    def with_measured(self, measured) -> Experiment:
        """The same test with measured values."""
        return replace(self, measured=tuple(np.asarray(measured, dtype=float).ravel()))

    def scaled(self, factor: float) -> Experiment:
        """The same test, its history ``factor`` times faster (``times / factor``)."""
        return replace(self, times=tuple(np.asarray(self.times) / float(factor)))

    # -- the kernels -----------------------------------------------------------------

    def arrays(self):
        """``times, targets (n x 6), controls (6), temperatures, substeps`` of
        :func:`morphogen.behaviours.engine.drive`."""
        n = self.n_points
        targets = np.zeros((n, 6))
        targets[:, self.index] = self.values
        controls = np.zeros(6, dtype=np.bool_)
        controls[self.index] = self.control == "strain"
        temps = np.zeros(n) if self.temperature is None else np.asarray(self.temperature)
        substeps = np.full(n - 1, self.steps, dtype=np.int64)
        return np.asarray(self.times, dtype=float), targets, controls, temps, substeps

    def simulate(self, law, sets=None, *, tol: float = 1e-10, max_iter: int = 30,
                 max_cuts: int = 14):  # fmt: skip
        """The responses to the test of a behaviour (:class:`~morphogen.behaviours.bricks.
        Behaviour`, or its compiled tables) for the rows of parameters ``sets`` (by
        default its own): strains and stresses at the points (sets x n x 6), states at
        the points (sets x n x state) and statuses (sets: 0, or the step that failed + 1;
        the rows after it NaN)."""
        compiled = law if isinstance(law, Compiled) else Behaviour.from_config(law).compile()
        pars = compiled.par[None, :] if sets is None else np.atleast_2d(sets)
        pars = np.ascontiguousarray(pars, dtype=float)
        times, targets, controls, temps, substeps = self.arrays()
        rows = int(substeps.sum()) + 1
        n_sets = pars.shape[0]
        strains = np.zeros((n_sets, rows, 6))
        stresses = np.zeros((n_sets, rows, 6))
        states = np.zeros((n_sets, rows, compiled.n_state))
        status = np.zeros(n_sets, dtype=np.int64)
        eng.drive(compiled.ibr, compiled.ime, compiled.iiso, compiled.ikin, compiled.ikv, pars,
                  compiled.n_state, times, targets, controls, temps, substeps, float(tol),
                  int(max_iter), int(max_cuts), strains, stresses, states, status)  # fmt: skip
        every = slice(None, None, self.steps)
        return strains[:, every], stresses[:, every], states[:, every], status

    def run(self, law) -> Response:
        """The response of a behaviour to the test."""
        law = Behaviour.from_config(law)
        compiled = law.compile()
        strain, stress, state, status = self.simulate(compiled)
        return Response(self, np.asarray(self.times), strain[0], stress[0], state[0],
                        int(status[0]), compiled.slots)  # fmt: skip

    # -- files ------------------------------------------------------------------------

    def to_csv(self, path) -> Path:
        """The test as a CSV file of columns ``time``, the control and the response
        (measured, empty where it is not), and ``temperature`` if any."""
        path = Path(path)
        control, other = self.control, self.response_name
        header = ["time", control, other] + (["temperature"] if self.temperature else [])
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            measured = self.measured or (math.nan,) * self.n_points
            for i, t in enumerate(self.times):
                row = [repr(t), repr(self.values[i])]
                row.append("" if not math.isfinite(measured[i]) else repr(measured[i]))
                if self.temperature:
                    row.append(repr(self.temperature[i]))
                w.writerow(row)
        return path

    @classmethod
    def from_csv(cls, path, *, control: str | None = None, kind: str | None = None,
                 rate: float | None = None, component: str = "11", scale_strain: float = 1.0,
                 scale_stress: float = 1.0, weight: float = 1.0, name: str | None = None,
                 substeps: int | None = None) -> Experiment:  # fmt: skip
        """A test from a data file (CSV, or columns separated by blanks or semicolons, a
        header line naming them: ``time``, ``strain``, ``stress``, ``temperature``, and
        their usual aliases; the outputs of Z-set's simulator, ``# time eto11 sig11``,
        their shears ``eto12``... those of the tensor, doubled into engineering shears).
        The strain drives the test (the stress measured) when both are there, unless
        ``control="stress"`` or ``kind="creep"``; without times, the strain is followed at
        the ``rate`` (a tensile curve). ``scale_strain`` and ``scale_stress`` convert the
        columns (0.01 for strains in percent)."""
        path = Path(path)
        columns = read_columns(path)
        found = {k: _column(columns, k, component) for k in _COLUMNS}
        strain, stress, time = found["strain"], found["stress"], found["time"]
        if strain is not None:
            strain = strain * float(scale_strain)
        if stress is not None:
            stress = stress * float(scale_stress)
        if strain is None and stress is None:
            raise ValueError(f"{path.name}: no column of strain or stress ({sorted(columns)})")
        timed = time is not None
        if control is None:
            control = "stress" if kind == "creep" or strain is None else "strain"
        values = strain if control == "strain" else stress
        measured = stress if control == "strain" else strain
        if values is None:
            raise ValueError(f"{path.name}: no column of the {control} that drives the test")
        if time is None:
            if rate is None or not rate > 0:
                raise ValueError(f"{path.name}: no column of time: give the rate of the test")
            arc = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(values)))])
            first = abs(values[0]) if values[0] != 0 else 0.0
            time = (arc + first) / float(rate)
        keep = np.concatenate([[True], np.diff(time) > 0])  # repeated times dropped
        temp = found["temperature"]
        if kind is None:
            kind = "creep" if control == "stress" else ("history" if timed else "tension")
        return cls(
            times=tuple(time[keep]),
            values=tuple(values[keep]),
            control=control,
            component=component,
            measured=None if measured is None else tuple(measured[keep]),
            temperature=None if temp is None else tuple(temp[keep]),
            substeps=substeps,
            weight=weight,
            name=name if name is not None else path.stem,
            kind=kind,
        )

    def to_config(self) -> dict:
        out = {"times": list(self.times), "values": list(self.values), "control": self.control,
               "component": self.component, "kind": self.kind}  # fmt: skip
        if self.measured is not None:
            out["measured"] = [None if not math.isfinite(v) else v for v in self.measured]
        if self.temperature is not None:
            out["temperature"] = list(self.temperature)
        for key in ("substeps", "name"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        if self.weight != 1.0:
            out["weight"] = self.weight
        return out

    @classmethod
    def from_config(cls, spec) -> Experiment:
        """A test from :meth:`to_config`, from a file (``{file: data.csv, ...}``, the
        options of :meth:`from_csv`) or from a standard test (``{tension: {strain, rate,
        points}}``, ``{cyclic: ...}``, ``{creep: ...}``, ``{relaxation: ...}``, ``{shear:
        ...}``: the functions of this module)."""
        if isinstance(spec, Experiment):
            return spec
        if isinstance(spec, (str, Path)):
            return cls.from_csv(spec)
        spec = dict(spec)
        if "file" in spec:
            return cls.from_csv(spec.pop("file"), **spec)
        for key, make in _STANDARD.items():
            if key in spec:
                if len(spec) != 1:
                    raise ValueError(f"experiment: {key} alone, got {sorted(spec)}")
                return make(**(spec[key] or {}))
        measured = spec.pop("measured", None)
        if measured is not None:
            measured = [math.nan if v is None else float(v) for v in measured]
        return cls(measured=measured, **spec)


def read_columns(path) -> dict[str, np.ndarray]:
    """The columns of a data file by their names (lower case), the rows that are not
    numbers left out; separated by commas, semicolons, tabs or blanks."""
    text = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    lines = [line.strip() for line in text if line.strip()]
    rows = [line for line in lines if not line.startswith("#")]
    if not rows:
        raise ValueError(f"{Path(path).name}: an empty file")
    sep = next((s for s in (",", ";", "\t") if s in rows[0]), None)

    def split(line):
        return [c.strip().strip('"') for c in (line.split(sep) if sep else line.split())]

    header = split(rows[0])
    numeric = all(_is_number(c) for c in header)
    body = rows if numeric else rows[1:]
    if numeric:  # a header in a comment before the numbers (Z-set: "# time eto11 sig11")
        before = lines[: lines.index(rows[0])]
        named = split(before[-1].lstrip("#")) if before else []
        if len(named) == len(header) and not any(_is_number(c) for c in named):
            header, numeric = named, False
    names = ([f"c{i}" for i in range(len(header))] if numeric
             else [h.lower().split("(")[0].split("[")[0].strip() for h in header])  # fmt: skip
    data = []
    for line in body:
        cells = split(line)
        if len(cells) >= len(names) and all(_is_number(c) for c in cells[: len(names)]):
            data.append([float(c) for c in cells[: len(names)]])
    if not data:
        raise ValueError(f"{Path(path).name}: no row of numbers")
    array = np.asarray(data, dtype=float)
    if numeric and array.shape[1] in (2, 3):  # strain, stress / time, strain, stress
        names = ["strain", "stress"] if array.shape[1] == 2 else ["time", "strain", "stress"]
    return {name: array[:, i] for i, name in enumerate(names)}


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _column(columns: dict, kind: str, component: str = "11"):
    """A column of a data file by its aliases; those of Z-set's outputs for the strain and
    the stress of ``component`` first (``eto12`` and ``sig12``: the shear of Z-set's
    strain, the component of the tensor, is doubled into the engineering shear)."""
    own = {"strain": f"eto{component}", "stress": f"sig{component}"}.get(kind)
    if own in columns:
        factor = 2.0 if kind == "strain" and component in ("23", "31", "12") else 1.0
        return factor * np.asarray(columns[own], dtype=float)
    for alias in _COLUMNS[kind]:
        if alias in columns:
            return np.asarray(columns[alias], dtype=float)
    return None


@dataclass
class Response:
    """The response of a behaviour to a test: the strains and stresses (n x 6) and the
    states (n x state) at its points, the ``status`` (0, or the step that failed + 1)
    and the slots of the states (:class:`~morphogen.behaviours.bricks.Compiled`)."""

    experiment: Experiment
    times: np.ndarray
    strain: np.ndarray
    stress: np.ndarray
    state: np.ndarray
    status: int = 0
    slots: dict = field(default_factory=dict, repr=False)

    @property
    def failed(self) -> bool:
        return self.status != 0

    @property
    def response(self) -> np.ndarray:
        """The compared variable of the component of the test (n)."""
        e = self.experiment
        return (self.stress if e.control == "strain" else self.strain)[:, e.index]

    @property
    def control(self) -> np.ndarray:
        e = self.experiment
        return (self.strain if e.control == "strain" else self.stress)[:, e.index]

    @property
    def plastic(self) -> np.ndarray:
        """The cumulated inelastic strain of the mechanisms (the sum of theirs)."""
        out = np.zeros(len(self.times))
        for key, (i, _) in self.slots.items():
            if key.endswith(".p"):
                out += self.state[:, i]
        return out

    def axes(self) -> tuple[np.ndarray, np.ndarray, str, str]:
        """The curve of the test: ``x, y`` and their names (stress-strain for tension and
        cycles, strain or stress against time for creep and relaxation)."""
        e = self.experiment
        k = e.component
        strain, stress = self.strain[:, e.index], self.stress[:, e.index]
        if e.kind == "creep":
            return self.times, strain, "time", f"strain {k}"
        if e.kind == "relaxation":
            return self.times, stress, "time", f"stress {k}"
        return strain, stress, f"strain {k}", f"stress {k}"

    def rows(self) -> list[dict]:
        out = []
        e = self.experiment
        for i, t in enumerate(self.times):
            out.append({"time": float(t), "strain": float(self.strain[i, e.index]),
                        "stress": float(self.stress[i, e.index]),
                        "p": float(self.plastic[i])})  # fmt: skip
        return out


def plot_responses(responses, path=None, *, title: str = ""):
    """The curves of :class:`Response` objects (one panel per test, their axes those of
    :meth:`Response.axes`); saved in ``path`` when it is given. Returns the figure."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    responses = list(responses)
    n = len(responses)
    cols = min(max(n, 1), 3)
    rows = math.ceil(n / cols) if n else 1
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows), squeeze=False)
    for i, r in enumerate(responses):
        ax = axes[i // cols][i % cols]
        x, y, xl, yl = r.axes()
        ax.plot(x, y, "-", color="#2563eb", lw=1.8)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(r.experiment.label() + (" (failed)" if r.failed else ""), fontsize=9)
        if (r.experiment.kind in ("creep", "relaxation") and np.all(np.asarray(x)[1:] > 0)
                and np.isfinite(y).any()):  # fmt: skip
            ax.set_xscale("log")
        ax.grid(alpha=0.3)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=130)
    return fig


# -- standard tests ----------------------------------------------------------------------


def tension(strain: float = 0.05, rate: float = 1e-3, *, points: int = 60,
            component: str = "11", name: str = "", measured=None) -> Experiment:  # fmt: skip
    """A monotonic test at the strain ``strain`` (negative: a compression), at the strain
    rate ``rate``, in ``points`` intervals (closer at the start, where the curve turns)."""
    if not rate > 0 or strain == 0 or points < 2:
        raise ValueError("tension: a nonzero strain, a positive rate, at least two points")
    u = np.linspace(0.0, 1.0, int(points) + 1) ** 1.5
    eps = strain * u
    return Experiment(tuple(np.abs(eps) / rate), tuple(eps), "strain", component,
                      measured=measured, name=name or f"tension {strain:g} at {rate:g}/s",
                      kind="tension")  # fmt: skip


def shear(strain: float = 0.05, rate: float = 1e-3, *, points: int = 60,
          name: str = "") -> Experiment:  # fmt: skip
    """A simple shear (the engineering shear strain ``strain`` of the component 12)."""
    return replace(tension(strain, rate, points=points, component="12"),
                   name=name or f"shear {strain:g} at {rate:g}/s")  # fmt: skip


def cyclic(amplitude: float = 0.01, rate: float = 1e-3, cycles: int = 3, *, mean: float = 0.0,
           points: int = 12, control: str = "strain", component: str = "11",
           name: str = "") -> Experiment:  # fmt: skip
    """Cycles of ``amplitude`` about ``mean`` (strains, or stresses with
    ``control="stress"``: then ``rate`` is the stress rate), ``points`` per quarter."""
    if not (amplitude > 0 and rate > 0 and cycles >= 1 and points >= 1):
        raise ValueError("cyclic: a positive amplitude and rate, at least one cycle")
    quarter = np.linspace(0.0, 1.0, int(points) + 1)[1:]
    path = [0.0]
    targets = [mean + amplitude, mean - amplitude] * int(cycles) + [mean]
    level = 0.0
    for target in targets:
        seg = level + (target - level) * quarter
        if abs(target - level) > 1.5 * amplitude:  # a half cycle: twice the points
            seg = level + (target - level) * np.linspace(0.0, 1.0, 2 * int(points) + 1)[1:]
        path.extend(seg.tolist())
        level = target
    values = np.asarray(path)
    times = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(values)))]) / rate
    return Experiment(tuple(times), tuple(values), control, component,
                      name=name or f"cycles ±{amplitude:g} at {rate:g}/s",
                      kind="cyclic")  # fmt: skip


def creep(stress: float, duration: float, *, load_time: float | None = None, points: int = 60,
          component: str = "11", name: str = "", measured=None) -> Experiment:  # fmt: skip
    """A creep test: the stress ``stress`` reached in ``load_time`` (by default a
    thousandth of the ``duration``) and held to ``duration``, the points spread
    logarithmically in time."""
    load = float(load_time if load_time is not None else 1e-3 * duration)
    if not (duration > load > 0):
        raise ValueError("creep: 0 < load_time < duration")
    hold = np.geomspace(load, duration, int(points) + 1)
    times = np.concatenate([[0.0], hold])
    values = np.concatenate([[0.0], np.full(hold.size, float(stress))])
    return Experiment(tuple(times), tuple(values), "stress", component, measured=measured,
                      name=name or f"creep at {stress:g}", kind="creep")  # fmt: skip


def relaxation(strain: float, duration: float, *, load_time: float | None = None,
               points: int = 60, component: str = "11", name: str = "",
               measured=None) -> Experiment:  # fmt: skip
    """A relaxation test: the strain ``strain`` reached in ``load_time`` and held to
    ``duration`` (points spread logarithmically in time)."""
    load = float(load_time if load_time is not None else 1e-3 * duration)
    if not (duration > load > 0):
        raise ValueError("relaxation: 0 < load_time < duration")
    hold = np.geomspace(load, duration, int(points) + 1)
    times = np.concatenate([[0.0], hold])
    values = np.concatenate([[0.0], np.full(hold.size, float(strain))])
    return Experiment(tuple(times), tuple(values), "strain", component, measured=measured,
                      name=name or f"relaxation at {strain:g}", kind="relaxation")  # fmt: skip


def history(times, *, strain=None, stress=None, measured=None, component: str = "11",
            temperature=None, name: str = "", kind: str = "history") -> Experiment:  # fmt: skip
    """Any history of one component: the ``strain`` or the ``stress`` at the ``times``."""
    if (strain is None) == (stress is None):
        raise ValueError("history: give the strain or the stress that drives it")
    control = "strain" if strain is not None else "stress"
    values = strain if strain is not None else stress
    return Experiment(tuple(np.asarray(times, dtype=float)), tuple(np.asarray(values, float)),
                      control, component, measured=measured, temperature=temperature,
                      name=name, kind=kind)  # fmt: skip


_STANDARD = {"tension": tension, "shear": shear, "cyclic": cyclic, "creep": creep,
             "relaxation": relaxation}  # fmt: skip


__all__ = [
    "COMPONENTS",
    "KINDS",
    "Experiment",
    "Response",
    "creep",
    "cyclic",
    "history",
    "plot_responses",
    "read_columns",
    "relaxation",
    "shear",
    "tension",
]
