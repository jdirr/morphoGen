"""Topology optimization of periodic cells of the plane for their fracture: stochastic fracture
topology optimization (Berkovich & Buehler 2026).

The design is a grid of pixels of variables ``x`` in ``[1e-3, 1]``, filtered (periodic linear
hat of radius ``filter_radius`` pixels) and projected (smoothed Heaviside of threshold 1/2 and
sharpness ``beta``) into the densities of the cell, whose fracture under a uniaxial strain is
that of the phase-field cohesive zone model of :mod:`morphogen.fracture.pfczm`, its solid
disordered (:mod:`morphogen.fracture.disorder`). Each iteration draws a fresh ``batch`` of
realizations of the disorder (and, with ``direction="random"``, a direction of loading for
each, uniform on ``[0, 180)`` degrees): the loss of a realization is ``-J_s / J_ref``, ``J``
the work done on the cell (``objective="work"``), its peak stress (``"peak"``, a smooth
maximum) or its modulus (``"modulus"``, the stiffness of the sound cell, deterministic), and
``J_ref`` that of a fixed realization at the initial design. The batch is reduced by its
conditional value at risk ``CVaR_alpha``: the mean of the ``ceil(alpha batch)`` largest losses
(the weakest realizations; ``alpha = 0.5``), so that the design is made for the weak tail of
its disorder rather than for its mean. A penalty ``gray 4 mean(rho (1 - rho))`` drives the
densities to 0 or 1.

The derivatives of each realization are those of the adjoint of its whole loading path
(:meth:`~morphogen.fracture.pfczm.FractureCell.gradient`), through the projection and the
filter; they are smoothed by the filter (the sensitivity filter of the paper). The method of
moving asymptotes (:class:`~morphogen.optimization.mma.MMA`) moves each variable by at most
``move`` per iteration under the volume constraint, after which a uniform shift of the
variables restores the volume fraction of the densities exactly. ``beta`` grows by
``beta_factor`` up to ``beta_max`` once the design has settled at the current sharpness (at
least ``beta_patience`` iterations, 8, then a step of the variables below ``gate``, or
``beta_interval`` iterations, 20). An
optional minimum of the local volume (the mean density over the disks of radius
``local_volume[0]`` pixels at least ``local_volume[1]``, a smooth minimum of exponent 16;
Wu, Aage, Westermann & Sigmund 2018) is a second constraint: no thin, lone ligament.

The cells found for the work under random directions have no point symmetry, yet fail almost
alike in every direction (:mod:`morphogen.fracture.directions`).
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from morphogen import io
from morphogen.automata.lattice import kernel_sum, offsets
from morphogen.config._checks import _positive_int, _seed, _threads
from morphogen.fracture.disorder import Disorder
from morphogen.fracture.pfczm import OBJECTIVES, CohesiveSolid, FractureCell, path_gradient
from morphogen.optimization.filters import DensityFilter, heaviside, heaviside_derivative
from morphogen.optimization.mma import MMA
from morphogen.seeding import SeedLike, make_rng
from morphogen.settings import set_num_threads

log = logging.getLogger("morphogen")

XMIN = 1e-3


@dataclass
class FractureDesign:
    """The result of :func:`optimize_fracture`: the ``density`` of the pixels (the projected
    densities at the final sharpness, ``(nx, ny)``), the ``design`` variables, the ``history``
    of the iterations (loss, objective of the batch, volume, grey fraction, sharpness, change),
    the ``reference`` objective ``J_ref`` and the ``settings``."""

    density: np.ndarray
    design: np.ndarray
    history: dict = field(default_factory=dict)
    reference: float = 1.0
    settings: dict = field(default_factory=dict)
    iterations: int = 0
    time_s: float = 0.0

    def binary(self, threshold: float | None = None) -> np.ndarray:
        """The black-and-white design: the pixels of density above ``threshold``, by default
        the densest pixels up to the solid fraction of the densities (a grey design keeps its
        volume)."""
        if threshold is None:
            count = round(self.solid_fraction * self.density.size)
            if count <= 0:
                return np.zeros(self.density.shape, dtype=np.uint8)
            threshold = np.sort(self.density.ravel())[::-1][count - 1]
            return (self.density >= threshold).astype(np.uint8)
        return (self.density > threshold).astype(np.uint8)

    @property
    def solid_fraction(self) -> float:
        return float(self.density.mean())

    def summary(self) -> dict:
        h = self.history
        return {
            "iterations": self.iterations,
            "solid_fraction": self.solid_fraction,
            "binary_fraction": float(self.binary().mean()),
            "gray_fraction": float(np.mean((self.density > 0.05) & (self.density < 0.95))),
            "final_beta": h["beta"][-1] if h.get("beta") else None,
            "final_loss": h["loss"][-1] if h.get("loss") else None,
            "reference": self.reference,
            "time_s": self.time_s,
        }


def cvar(values, alpha: float = 0.5, *, worst: str = "low") -> float:
    """The conditional value at risk of ``values``: the mean of the ``ceil(alpha n)`` worst
    ones, the lowest (``worst="low"``, a quantity to maximize) or the highest (``"high"``, a
    loss)."""
    v = np.sort(np.asarray(values, dtype=float).ravel())
    if v.size == 0:
        raise ValueError("cvar: no values")
    m = max(1, math.ceil(min(max(float(alpha), 1.0 / v.size), 1.0) * v.size))
    return float(v[:m].mean() if worst == "low" else v[-m:].mean())


class _Disks:
    """The periodic mean over the disks of radius ``radius`` pixels."""

    def __init__(self, shape, radius: float):
        self.shape = (int(shape[0]), int(shape[1]), 1)
        off = offsets("euclidean", max(float(radius), 1.0), dims=2, include_center=True)
        self.offsets = off
        self.weights = np.full(len(off), 1.0 / len(off))

    def __call__(self, x):
        return kernel_sum(
            np.asarray(x, dtype=float).reshape(self.shape), self.offsets, self.weights
        )

    def transpose(self, g):
        return kernel_sum(
            np.asarray(g, dtype=float).reshape(self.shape), -self.offsets, self.weights
        )


def _write_checkpoint(
    path, *, x, beta, at_beta, iteration, reference, peak_scale, history, rng, opt, shape, batch
) -> None:
    """Write the state of a fracture design (atomically: a file beside it, then renamed)."""
    meta = {
        "beta": float(beta),
        "at_beta": int(at_beta),
        "iteration": int(iteration),
        "reference": float(reference),
        "peak_scale": float(peak_scale),
        "history": history,
        "rng": rng,
        "shape": [int(n) for n in shape],
        "batch": int(batch),
        "mma_iteration": int(opt.iteration),
    }
    arrays = {"x": np.asarray(x), "meta": np.array(json.dumps(meta))}
    for key in ("xold1", "xold2", "low", "upp"):
        value = getattr(opt, key)
        if value is not None:
            arrays[key] = np.asarray(value)
    path = os.fspath(path)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def _read_checkpoint(path, shape, batch) -> dict:
    """The state written by :func:`_write_checkpoint`, checked against the run that resumes."""
    with np.load(os.fspath(path), allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        if tuple(meta["shape"]) != tuple(shape) or meta["batch"] != batch:
            raise ValueError(
                f"resume: the checkpoint {path} is that of a cell {tuple(meta['shape'])} and a "
                f"batch of {meta['batch']}, not {tuple(shape)} and {batch}"
            )
        mma = {key: np.array(data[key]) for key in ("xold1", "xold2", "low", "upp") if key in data}
        x = np.array(data["x"])
    mma["iteration"] = meta["mma_iteration"]
    return {
        "x": x,
        "beta": meta["beta"],
        "at_beta": meta["at_beta"],
        "iteration": meta["iteration"],
        "reference": meta["reference"],
        "peak_scale": meta["peak_scale"],
        "history": meta["history"],
        "rng": meta["rng"],
        "mma": mma,
    }


def optimize_fracture(
    shape=(48, 48),
    *,
    width: float = 1.0,
    solid=None,
    disorder=None,
    objective: str = "work",
    direction: float | str = 0.0,
    volume_fraction: float = 0.35,
    batch: int = 4,
    alpha: float = 0.5,
    iterations: int = 200,
    move: float = 0.012,
    filter_radius: float = 2.5,
    gray: float = 0.04,
    beta_start: float = 1.0,
    beta_factor: float = 1.5,
    beta_max: float = 128.0,
    gate: float = 5e-3,
    beta_patience: int = 8,
    beta_interval: int = 20,
    strain: float = 0.02,
    steps: int = 20,
    sweeps: int = 2,
    local_volume: tuple[float, float] | None = None,
    initial=None,
    dip: float = 0.5,
    smooth_gradient: bool = True,
    temperature: float = 0.05,
    seed: SeedLike = None,
    jobs: int = 1,
    checkpoint=None,
    checkpoint_every: int = 10,
    resume: bool = False,
    callback=None,
) -> FractureDesign:
    """Optimize the fracture of a periodic cell of ``shape`` pixels (see the module).

    ``solid``: a :class:`~morphogen.fracture.pfczm.CohesiveSolid` (or a mapping); ``disorder``:
    a :class:`~morphogen.fracture.disorder.Disorder` (or a mapping; the default one of the
    paper when None, ``False`` for a deterministic solid); ``direction``: the angle of the
    uniaxial strain in degrees, or ``"random"``; ``strain``, ``steps``, ``sweeps``: the
    loading path of each realization (2 %, 20 steps of 2 sweeps); ``initial``: the initial
    variables (``(nx, ny)``) or a canonical motif of :mod:`morphogen.analysis.motifs` (a warm
    start, best with ``beta_start`` of 8 or so: the design starts from a network of walls), by
    default uniform at ``volume_fraction`` with a centred Gaussian dip of depth ``dip`` times
    it (a uniform cell under a uniform strain has nothing to break first); ``jobs`` processes
    run the realizations of a batch; ``checkpoint``: a file (``.npz``) where the state of the
    run — its variables, sharpness, asymptotes, random stream, reference and history — is
    written every ``checkpoint_every`` iterations and at the end; with ``resume``, a run whose
    checkpoint exists goes on from it as if it had never stopped (the same realizations, the
    same design); ``callback(iteration, record)`` is called after each iteration (a dict of the
    history's entries), and stops the run if it returns True."""
    params = {k: v for k, v in locals().items() if k != "jobs"}
    if jobs > 1:
        from morphogen.parallel import process_pool, threads_per_job

        with process_pool(int(jobs), threads_per_job(int(jobs))) as pool:
            return _optimize(pool, **params)
    return _optimize(None, **params)


def _optimize(
    pool,
    *,
    shape,
    width,
    solid,
    disorder,
    objective,
    direction,
    volume_fraction,
    batch,
    alpha,
    iterations,
    move,
    filter_radius,
    gray,
    beta_start,
    beta_factor,
    beta_max,
    gate,
    beta_patience,
    beta_interval,
    strain,
    steps,
    sweeps,
    local_volume,
    initial,
    dip,
    smooth_gradient,
    temperature,
    seed,
    checkpoint,
    checkpoint_every,
    resume,
    callback,
) -> FractureDesign:
    t_start = time.perf_counter()
    nx, ny = (int(n) for n in shape)
    if objective not in OBJECTIVES:
        raise ValueError(f"objective: one of {OBJECTIVES}, got {objective!r}")
    if not 0.0 < volume_fraction < 1.0:
        raise ValueError("volume_fraction: in (0, 1)")
    if batch < 1 or iterations < 0:
        raise ValueError("batch: at least 1; iterations: positive or zero")
    random_direction = isinstance(direction, str)
    if random_direction and direction != "random":
        raise ValueError("direction: an angle in degrees or 'random'")
    dis = Disorder() if disorder is None else Disorder.from_config(disorder)
    cell = FractureCell((nx, ny), width, solid)
    filt = DensityFilter((nx, ny, 1), filter_radius)
    disks = None if local_volume is None else _Disks((nx, ny), local_volume[0])
    rng, seed_info = make_rng(seed)
    monitor_seed = int(rng.integers(2**31))
    path = dict(strain=strain, steps=steps, sweeps=sweeps)

    def physical(x, beta):
        filtered = filt(x).reshape(nx, ny)
        return filtered, heaviside(filtered, beta)

    def to_variables(grad_rho, filtered, beta):
        g = grad_rho * heaviside_derivative(filtered, beta)
        return filt.transpose(g).reshape(nx, ny)

    def shift_to_volume(x, beta):
        lo, hi = -1.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            vol = physical(np.clip(x - mid, XMIN, 1.0), beta)[1].mean()
            lo, hi = (mid, hi) if vol > volume_fraction else (lo, mid)
        return np.clip(x - 0.5 * (lo + hi), XMIN, 1.0)

    state = None
    if checkpoint is not None and resume and os.path.exists(checkpoint):
        state = _read_checkpoint(checkpoint, (nx, ny), batch)
    if state is not None:
        x = state["x"]
    elif initial is None:
        xs = (np.arange(nx) + 0.5) * cell.h
        ys = (np.arange(ny) + 0.5) * cell.h
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        radius = 0.15 * min(cell.width, cell.height)
        r2 = (gx - 0.5 * cell.width) ** 2 + (gy - 0.5 * cell.height) ** 2
        x = volume_fraction - dip * volume_fraction * np.exp(-0.5 * r2 / radius**2)
    elif isinstance(initial, str):
        from morphogen.analysis.motifs import motif_cell

        start = motif_cell(initial, (nx, ny), fraction=volume_fraction, width=cell.width, seed=0)
        x = 0.1 + 0.8 * start
    else:
        x = np.asarray(initial, dtype=float)
        if x.shape != (nx, ny):
            raise ValueError(f"initial: an array {(nx, ny)} of the design variables")
    beta = float(beta_start) if state is None else state["beta"]
    if state is None:
        x = shift_to_volume(np.clip(x, XMIN, 1.0), beta)

    def realizations(count, generator):
        if dis is None:
            ones = np.ones((count, nx, ny))
            strengths, toughnesses = ones, ones
        else:
            strengths, toughnesses = dis.sample((nx, ny), cell.h, count, generator)
        if random_direction:
            angles = generator.uniform(0.0, 180.0, count)
        else:
            angles = np.full(count, float(direction))
        return strengths, toughnesses, angles

    if state is None:
        # the reference: the objective of a fixed realization at the initial design
        mon = np.random.default_rng(monitor_seed)
        ms, mt, ma = realizations(1, mon)
        rho0 = physical(x, beta)[1]
        first = cell.run(
            rho0,
            float(ma[0]) if random_direction else float(direction),
            strength=ms[0],
            toughness=mt[0],
            **path,
        )
        peak_scale = first.peak
        reference = cell.objective(first, objective, temperature=temperature, scale=peak_scale)[0]
        if not reference > 0:
            raise ValueError("optimize_fracture: the initial design carries no load")
    else:
        reference, peak_scale = state["reference"], state["peak_scale"]
    m = 1 if disks is None else 2
    opt = MMA(nx * ny, m, XMIN, 1.0, move=move)
    history: dict[str, list] = {
        k: []
        for k in (
            "iteration",
            "loss",
            "objective",
            "cvar",
            "volume",
            "gray",
            "beta",
            "change",
            "local_volume",
            "time",
        )
    }
    at_beta = 0
    start, elapsed = 0, 0.0
    if state is not None:
        history, at_beta, start = state["history"], state["at_beta"], state["iteration"]
        elapsed = history["time"][-1] if history["time"] else 0.0
        rng.bit_generator.state = state["rng"]
        for key in ("iteration", "xold1", "xold2", "low", "upp"):
            setattr(opt, key, state["mma"].get(key))
    tail = max(1, math.ceil(alpha * batch))

    def save(done):
        _write_checkpoint(
            checkpoint,
            x=x,
            beta=beta,
            at_beta=at_beta,
            iteration=done,
            reference=reference,
            peak_scale=peak_scale,
            history=history,
            rng=rng.bit_generator.state,
            opt=opt,
            shape=(nx, ny),
            batch=batch,
        )

    it = start
    for it in range(start + 1, int(iterations) + 1):
        filtered, rho = physical(x, beta)
        strengths, toughnesses, angles = realizations(batch, rng)
        args = [
            (
                cell,
                rho,
                float(angles[s]),
                strengths[s],
                toughnesses[s],
                path,
                objective,
                temperature,
                peak_scale,
            )
            for s in range(batch)
        ]
        if pool is None:
            outcome = [path_gradient(*a) for a in args]
        else:
            outcome = list(pool.map(path_gradient, *zip(*args, strict=True)))
        values = [o[0] for o in outcome]
        grads = [o[1] for o in outcome]
        losses = -np.array(values) / reference
        worst = np.argsort(losses)[::-1][:tail]
        loss = float(losses[worst].mean())
        grad_rho = -np.mean([grads[i] for i in worst], axis=0) / reference
        gray_value = 4.0 * gray * float(np.mean(rho * (1.0 - rho)))
        grad_rho = grad_rho + 4.0 * gray * (1.0 - 2.0 * rho) / rho.size
        df0 = to_variables(grad_rho, filtered, beta)
        if smooth_gradient:
            df0 = filt(df0).reshape(nx, ny)
        vol = float(rho.mean())
        fval = [vol / volume_fraction - 1.0]
        dfdx = [to_variables(np.full_like(rho, 1.0 / (rho.size * volume_fraction)), filtered, beta)]
        lv_value = None
        if disks is not None:
            p = 16.0
            local = np.clip(disks(rho).reshape(nx, ny), XMIN, 1.0)
            mean_p = float(np.mean(local**-p))
            lv_value = mean_p ** (-1.0 / p)
            d_local = lv_value / mean_p * local ** (-p - 1.0) / local.size
            g_lv = -disks.transpose(d_local).reshape(nx, ny) / local_volume[1]
            fval.append(1.0 - lv_value / local_volume[1])
            dfdx.append(to_variables(g_lv, filtered, beta))
        if smooth_gradient:
            dfdx = [filt(g).reshape(nx, ny) for g in dfdx]
        x_new = opt.update(
            x.ravel(),
            loss + gray_value,
            df0.ravel(),
            np.array(fval),
            np.array([g.ravel() for g in dfdx]),
        )
        x_new = shift_to_volume(x_new.reshape(nx, ny), beta)
        change = float(np.abs(physical(x_new, beta)[1] - rho).max())
        step = float(np.abs(x_new - x).max())
        x = x_new
        at_beta += 1
        record = dict(
            iteration=it,
            loss=loss,
            objective=float(np.mean(values)),
            cvar=float(np.mean(np.array(values)[worst])),
            volume=vol,
            gray=float(np.mean((rho > 0.05) & (rho < 0.95))),
            beta=beta,
            change=change,
            local_volume=lv_value,
            time=elapsed + time.perf_counter() - t_start,
        )
        for k, v in record.items():
            history[k].append(v)
        log.info(
            "fracture design %d: loss %.4f, volume %.3f, beta %.3g, change %.3g",
            it,
            loss,
            vol,
            beta,
            change,
        )
        if callback is not None and callback(it, record):
            break
        settled = at_beta >= beta_patience and step < gate
        if beta < beta_max and (settled or at_beta >= beta_interval):
            beta = min(beta * beta_factor, beta_max)
            at_beta = 0
            opt.reset()
            x = shift_to_volume(x, beta)
        if checkpoint is not None and it % max(1, int(checkpoint_every)) == 0:
            save(it)
    if checkpoint is not None:
        save(it)
    density = physical(x, beta)[1]
    settings = dict(
        shape=[nx, ny],
        width=width,
        objective=objective,
        direction=direction,
        volume_fraction=volume_fraction,
        batch=batch,
        alpha=alpha,
        move=move,
        filter_radius=filter_radius,
        gray=gray,
        beta_start=beta_start,
        beta_factor=beta_factor,
        beta_max=beta_max,
        beta_patience=beta_patience,
        beta_interval=beta_interval,
        strain=strain,
        steps=steps,
        sweeps=sweeps,
        local_volume=None if local_volume is None else list(local_volume),
        solid=cell.solid.__dict__.copy(),
        disorder=None if dis is None else dis.__dict__.copy(),
        seed=seed_info,
    )
    return FractureDesign(
        density=density,
        design=x,
        history=history,
        reference=float(reference),
        settings=settings,
        iterations=it,
        time_s=elapsed + time.perf_counter() - t_start,
    )


# -- configuration files (``morphogen optimize`` with a section ``fracture_design``) ----------

#: Keys of the section ``fracture_design`` (with ``grid``, ``path``, ``certify``, ``motifs``).
FRACTURE_SETTINGS = {
    "grid",
    "width",
    "objective",
    "direction",
    "volume_fraction",
    "solid",
    "disorder",
    "batch",
    "alpha",
    "iterations",
    "move",
    "filter_radius",
    "gray",
    "beta_start",
    "beta_factor",
    "beta_max",
    "gate",
    "beta_patience",
    "beta_interval",
    "path",
    "local_volume",
    "dip",
    "initial",
    "checkpoint",
    "smooth_gradient",
    "temperature",
    "certify",
    "motifs",
}
#: The formats of the images of a design: those that :func:`morphogen.io.save_image` writes
IMAGE_FORMATS = (*io.IMAGE_FORMATS, "tiff")


@dataclass
class FractureDesignConfig:
    """A fracture design read from a configuration (:func:`load_fracture_config`): the
    keyword arguments of :func:`optimize_fracture`, the certification of the design in every
    direction (``certify``: the keyword arguments of
    :func:`~morphogen.fracture.directions.fracture_rose`, or None), the ``motifs`` analysis,
    the ``seed``, the ``jobs`` and the outputs."""

    settings: dict
    certify: dict | None
    motifs: bool
    seed: int | None
    jobs: int
    directory: object
    name: str
    image: list
    density: list
    source: dict
    #: The number of threads (None: that of the program)
    threads: int | None = None


def load_fracture_config(source, *, base_dir=None) -> FractureDesignConfig:
    """Validate a configuration with a section ``fracture_design`` (a file or a mapping):
    the keys of :data:`FRACTURE_SETTINGS` (``grid`` required; ``solid`` and ``disorder``
    mappings of :class:`~morphogen.fracture.pfczm.CohesiveSolid` and
    :class:`~morphogen.fracture.disorder.Disorder`, ``path`` its ``strain``, ``steps`` and
    ``sweeps``, ``initial`` a canonical motif, ``certify`` the keyword arguments of
    :func:`~morphogen.fracture.directions.fracture_rose`, ``motifs`` true or false,
    ``checkpoint`` true to write the state of the run beside its results and go on from it
    when the run is started again), with
    ``seed``, ``jobs`` and ``outputs`` (``directory``, ``name``, ``image``, ``density``):
    the page *Configuration* of the documentation shows one."""
    from morphogen.config import ConfigError
    from morphogen.config._checks import (
        _check_keys,
        _float,
        _floats,
        _folder,
        _integer,
        _list_of,
        _mapping,
        _name,
        _numbers,
        _optional,
        _switch,
        _values,
    )
    from morphogen.config._files import _read_source
    from morphogen.fracture.directions import check_rose, fracture_rose

    data, base = _read_source(source, base_dir, "fracture_design")
    _check_keys(
        "configuration",
        data,
        {"fracture_design", "seed", "jobs", "outputs", "threads", "version"},
        {"fracture_design"},
    )
    spec = _mapping("fracture_design", data["fracture_design"])
    _check_keys("fracture_design", spec, FRACTURE_SETTINGS, {"grid"})
    spec = _values(spec)
    try:
        grid = np.asarray(spec.pop("grid"), dtype=float)
    except (TypeError, ValueError):
        grid = np.empty(0)
    grid = np.repeat(grid, 2) if grid.ndim == 0 else grid
    if grid.shape != (2,) or not np.all(np.isfinite(grid) & (grid == np.round(grid)) & (grid >= 4)):
        raise ConfigError("fracture_design.grid: two integers, 4 pixels at least")
    path = _mapping("fracture_design.path", spec.pop("path", None))
    _check_keys("fracture_design.path", path, {"strain", "steps", "sweeps"})
    certify = spec.pop("certify", None)
    certify = _optional("fracture_design.certify", {} if certify is True else certify)
    if certify is not None:
        _check_keys(
            "fracture_design.certify",
            certify,
            {"directions", "realizations", "strain", "steps", "sweeps", "seed"},
        )
        certify = _numbers("fracture_design.certify", certify, fracture_rose)
        if certify.get("seed") is not None:
            certify["seed"] = _integer("fracture_design.certify.seed", certify["seed"])
        if "directions" in certify:
            angles = _floats("fracture_design.certify.directions", certify["directions"])
            certify["directions"] = angles
        try:
            check_rose(**certify)
        except ValueError as exc:
            raise ConfigError(f"fracture_design.certify.{exc}") from None
    motifs = _switch("fracture_design.motifs", spec)
    checkpoint = _switch("fracture_design.checkpoint", spec)
    spec = {k: v for k, v in spec.items() if k not in ("motifs", "checkpoint")}
    if "local_volume" in spec:
        spec["local_volume"] = tuple(_floats("fracture_design.local_volume", spec["local_volume"]))
        if len(spec["local_volume"]) != 2:
            raise ConfigError("fracture_design.local_volume: [radius in pixels, minimum fraction]")
    if spec.get("direction", "random") != "random":
        where = "fracture_design.direction (an angle in degrees, or random)"
        spec["direction"] = _float(where, spec["direction"])
    # (an infinite interval or patience: the sharpness does not grow for them)
    never = ("beta_interval", "beta_patience")
    spec = _numbers("fracture_design", spec, optimize_fracture, "direction", limits=never)
    path = _numbers("fracture_design.path", path, optimize_fracture)
    settings = dict(shape=tuple(int(n) for n in grid), **spec, **path)
    for key, kind in (("solid", CohesiveSolid), ("disorder", Disorder)):
        if key not in settings or (key == "disorder" and settings[key] is False):  # (none)
            continue
        try:
            settings[key] = kind.from_config(settings[key])
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"fracture_design.{key}: {exc}") from None
    objective = settings.get("objective", "work")
    if objective not in OBJECTIVES:
        raise ConfigError(f"fracture_design.objective: one of {OBJECTIVES}, got {objective!r}")
    if "initial" in settings:
        from morphogen.analysis.motifs import MOTIFS

        if settings["initial"] not in MOTIFS:
            raise ConfigError(f"fracture_design.initial: a canonical motif, one of {MOTIFS}")
    seed = _seed(data)
    jobs = _positive_int("jobs", data.get("jobs", 1))
    out = _mapping("outputs", data.get("outputs"))
    _check_keys("outputs", out, {"directory", "name", "image", "density"})
    directory = _folder(out, "morphogen_fracture_design", base)
    name = _name(out, "cell")
    if checkpoint:  # a run stopped goes on from its state when started again
        settings.update(checkpoint=directory / f"{name}_checkpoint.npz", resume=True)
    return FractureDesignConfig(
        settings=settings,
        certify=certify,
        motifs=motifs,
        seed=seed,
        jobs=jobs,
        directory=directory,
        name=name,
        image=_list_of("outputs.image", out.get("image"), IMAGE_FORMATS),
        density=_list_of("outputs.density", out.get("density"), IMAGE_FORMATS),
        source=data,
        threads=_threads(data),
    )


def run_fracture_design(cfg: FractureDesignConfig, callback=None):
    """The fracture design of a configuration, its certification and motifs if asked, and
    the files of its results (the design, ``history.csv``, ``rose.csv``,
    ``fracture_design.json``): ``(design, certification or None, motifs or None,
    folder)``."""
    import json

    from morphogen import pipeline
    from morphogen._utils import to_jsonable
    from morphogen.image import VoxelImage

    if cfg.threads is not None:
        set_num_threads(cfg.threads)
    if cfg.settings.get("checkpoint") is not None:
        cfg.directory.mkdir(parents=True, exist_ok=True)
    design = optimize_fracture(seed=cfg.seed, jobs=cfg.jobs, callback=callback, **cfg.settings)
    s = cfg.settings
    width = float(s.get("width", 1.0))
    binary = design.binary()
    rose = None
    if cfg.certify is not None:
        from morphogen.fracture.directions import ROSE, fracture_rose

        c = dict(cfg.certify)
        rose = fracture_rose(
            binary,
            width=width,
            solid=s.get("solid"),
            disorder=s.get("disorder"),
            directions=c.pop("directions", ROSE),
            jobs=cfg.jobs,
            seed=c.pop("seed", None if cfg.seed is None else cfg.seed + 1),
            **c,
        )
    motifs = None
    if cfg.motifs and binary.any() and not binary.all():
        from morphogen.analysis.motifs import nearest_motif

        motifs = nearest_motif(binary, width=width)
    outdir = cfg.directory
    outdir.mkdir(parents=True, exist_ok=True)
    rows = [
        dict(zip(design.history, values, strict=True))
        for values in zip(*design.history.values(), strict=True)
    ]
    pipeline.write_rows(outdir / "history.csv", rows)
    data = {
        "versions": pipeline.versions(),
        "config": cfg.source,
        "settings": design.settings,
        "summary": design.summary(),
    }
    if rose is not None:
        data["certification"] = rose.summary()
        spec = rose.values("peak"), rose.values("work"), rose.values("modulus")
        pipeline.write_rows(
            outdir / "rose.csv",
            [
                {
                    "direction": float(a),
                    "modulus": float(spec[2][k, 0]),
                    "specific_peak": float(spec[0][k].mean()),
                    "specific_work": float(spec[1][k].mean()),
                }
                for k, a in enumerate(rose.directions)
            ],
        )
    if motifs is not None:
        data["motifs"] = {k: motifs[k] for k in ("motif", "distances", "descriptors", "compared")}
    (outdir / "fracture_design.json").write_text(
        json.dumps(to_jsonable(data), indent=2) + "\n", encoding="utf-8"
    )
    h = width / binary.shape[0]  # the images last: the results are kept if one fails
    image = VoxelImage(binary[..., None], spacing=(h, h, h), periodic=True, name="solid")
    for fmt in cfg.image:
        io.save_image(image, outdir / f"{cfg.name}.{fmt}")
    if cfg.density:
        dens = image.with_data(design.density[..., None].astype(np.float32), name="density")
        for fmt in cfg.density:
            io.save_image(dens, outdir / f"{cfg.name}_density.{fmt}")
    return design, rose, motifs, outdir


__all__ = [
    "FRACTURE_SETTINGS",
    "CohesiveSolid",
    "FractureDesign",
    "FractureDesignConfig",
    "cvar",
    "load_fracture_config",
    "optimize_fracture",
    "run_fracture_design",
]
