"""Learning from a configuration (``morphogen learn``): the data of a behaviour at a
material point or of a microstructure along random paths, the training of a model, its
errors on the validation paths, on test paths held out of the training and on named paths
that the learned law runs at a material point against the reference, the domain of its
training strains, its conformal band, its cost, the files of the model and of the data.

A configuration (a mapping, or its ``learning`` mapping)::

    material: {young: 200000, poisson: 0.3, plasticity: {yield: 200, hardening: 10000}}
    # or a microstructure: sample: image.npy, materials: {0: ..., 1: ...}, bc: periodic
    kinematics: small
    data: {paths: 128, segments: 4, increments: 8, amplitude: 0.01, volumetric: 0.2,
           kind: walk, components: null, free: false, rate: null, seed: 0,
           validation: 0.25, test: 0.0, calibration: 0.0}
    model: {kind: recurrent, hidden: 32, rate: false, seed: 0}  # or kind: standard, internal: 8
    # (and strain: logarithmic or green-lagrange, the strain a model sees in finite strains)
    training: {epochs: 300, batch: 16, learning_rate: 0.01, final: 0.1, patience: null,
               clip: 1.0, rotate: false, seed: 0}
    trust: {level: 0.9}
    paths: {cycle: "t=0,1,3 n=8,16 E11=0,0.01,-0.01"}
    output: model.npz
    save_data: data.npz

``data`` are the options of :func:`~morphogen.learning.data.random_paths` and the
fractions of the paths held out of the training (:meth:`~morphogen.learning.data.Dataset.
partition`): ``validation``, the paths of the early stopping; ``test``, paths that neither
the training nor its early stopping see, whose errors do not flatter the model;
``calibration``, the paths of its conformal band. ``model`` are the options of
:func:`~morphogen.learning.networks.make_model` (``hidden`` by default 32, or two layers of
32; ``internal``, the internal variables of a ``standard`` model, by default 8;
``strain``, the strain that a model of any kind sees in finite strains: ``logarithmic``,
the default, ``1/2 ln C`` and its conjugate stress, or ``green-lagrange``, ``E`` and
``S``), ``training`` those of :func:`~morphogen.learning.training.train` (``rotate``: true
for isotropic behaviours, ``cubic`` for a cubic crystal in its axes), ``trust`` the
``level`` of the conformal band (:func:`~morphogen.learning.trust.conformal_band`). The
learned law of a crystal runs in the axes of its material, turned by the orientation of
each grain (``learned: {model: ..., oriented: true}``, the default); the elastic
constants and the thermal expansion of a reference material go to its learned material.
The model keeps the domain of its training strains (:class:`~morphogen.learning.trust.
Domain`, turned by the rotations of the training), which guards its learned law, and its
band.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from morphogen._utils import (
    as_integer,
    as_name,
    as_switch,
    check_keys,
    json_text,
    read_numbers,
    with_lists,
)
from morphogen.homogenization.paths import LoadingPath
from morphogen.learning.behaviour import learned_material
from morphogen.learning.data import Dataset, _partition_sizes, generate, random_paths, responder
from morphogen.learning.networks import KINDS, Model, _classes, make_model
from morphogen.learning.training import _check_options, _predicted, errors, train
from morphogen.learning.trust import (
    TOLERANCE,
    Domain,
    break_even,
    conformal_band,
    stress_scales,
)

#: The keys of a configuration, and the defaults of its sections
KEYS = ("material", "sample", "materials", "bc", "kinematics", "data", "model", "training",
        "trust", "paths", "output", "save_data")  # fmt: skip
DATA = {"paths": 128, "segments": 4, "increments": 8, "amplitude": 0.01, "volumetric": 0.2,
        "kind": "walk", "components": None, "free": False, "rate": None, "seed": 0,
        "validation": 0.25, "test": 0.0, "calibration": 0.0}  # fmt: skip
MODEL = {"kind": "recurrent", "hidden": None, "rate": False, "internal": None, "strain": None,
         "seed": 0}  # fmt: skip
TRAINING = {"epochs": 300, "batch": 16, "learning_rate": 0.01, "final": 0.1, "patience": None,
            "clip": 1.0, "rotate": False, "seed": 0}  # fmt: skip
TRUST = {"level": 0.9}


def _read(name: str, options: dict, function) -> dict:
    """The options of a section, the numbers that are arguments of ``function`` read as such
    (:func:`~morphogen._utils.read_numbers`)."""
    out = read_numbers(f"learning.{name}", options, function)
    seed = out.get("seed")
    if seed is not None and seed < 0:
        raise ValueError(f"learning.{name}.seed: a non-negative integer, got {seed}")
    return out


def _section(cfg: dict, name: str, defaults: dict, *functions) -> dict:
    """The options of a section: those given, the numbers of them read as those of the
    ``functions`` that take them, and the ``defaults``."""
    given = cfg.get(name) or {}
    if not isinstance(given, dict):
        raise ValueError(f"learning.{name}: a mapping")
    check_keys(f"learning.{name}", given, defaults)
    for function in functions:
        given = _read(name, given, function)
    return {**defaults, **given}


def _model(cfg: dict) -> Model:
    """The model of a configuration, before its set-up on the data."""
    options = _section(cfg, "model", MODEL)
    kind = options.pop("kind")
    if kind not in KINDS:
        raise ValueError(f"learning.model.kind: one of {KINDS}, got {kind!r}")
    if options["rate"] is not None:
        options["rate"] = as_switch(options["rate"], "learning.model.rate")
    if kind not in ("recurrent", "standard"):
        options.pop("rate")
    if kind != "standard" and options["internal"] is not None:
        raise ValueError("learning.model.internal: the internal variables of a standard model only")
    given = {k: v for k, v in options.items() if v is not None}
    return make_model(kind, **_read("model", given, _classes()[kind]))


def _named_paths(paths) -> dict[str, LoadingPath]:
    """Named paths (name -> path, its specification or its text), read."""
    if not isinstance(paths, dict):
        raise ValueError(f"learning.paths: a mapping of names to paths, got {paths!r}")
    return {str(name): LoadingPath.parse(spec) if isinstance(spec, str)
            else LoadingPath.from_spec(spec) for name, spec in paths.items()}  # fmt: skip


def source_of(cfg: dict, base=None, kinematics: str = "small") -> Callable:
    """The response to a path of the ``material`` (a material point) or of the ``sample``
    (a voxel image) of ``materials`` (the FFT solver of the paths, under the boundary
    condition ``bc``) of a configuration, their files taken from the folder ``base`` (by
    default the current one)."""
    from morphogen import io
    from morphogen.homogenization.fft_nonlinear import NonlinearFFTProblem
    from morphogen.homogenization.materials import files_from, materials_from_config

    base = Path() if base is None else Path(base)
    if ("material" in cfg) == ("sample" in cfg):
        raise ValueError("learning: give a material (a material point) or a sample (an image)")
    if "material" in cfg:
        return responder(_material_of(cfg, base), kinematics)

    if "materials" not in cfg:
        raise ValueError("learning.sample: give the materials of its phases")
    image = io.load_image(base / cfg["sample"])
    materials = materials_from_config(files_from(cfg["materials"], base))
    problem = NonlinearFFTProblem(image, materials, cfg.get("bc", "periodic"),
                                  kinematics=kinematics)  # fmt: skip
    return problem.run


def _material_of(cfg: dict, base=None):
    """The ``material`` of a configuration, its files taken from the folder ``base``."""
    from morphogen.homogenization.materials import files_from

    return files_from({1: cfg["material"]}, Path() if base is None else Path(base))[1]


def _at(result, key: str, times) -> np.ndarray:
    """The strains or stresses (``key``) of a response at ``times`` (times x 6)."""
    values = np.asarray(getattr(result, key))
    return np.array([np.interp(times, result.times, values[:, c]) for c in range(6)]).T


def reference_elasticity(source) -> dict:
    """The elastic constants of a reference material (young, poisson), for the linear
    problems and the reference media of its learned law, and its thermal expansion; none
    of a microstructure, nor the constants of a crystal (the learned law then takes those
    of its initial tangent)."""
    from morphogen.homogenization.materials import Material

    if callable(source) and not isinstance(source, (dict, Material)):
        return {}
    reference = Material.from_config(source)
    out = {}
    if reference.young is not None:
        out = {"young": reference.young, "poisson": reference.poisson}
    if reference.expands:
        out["expansion"] = reference.expansion
    return out


def compare_path(material, respond, path, kinematics: str = "small", orientation=None) -> tuple:
    """The response of the reference ``respond`` along ``path`` (a
    :class:`~morphogen.homogenization.paths.LoadingPath`), that of the learned ``material``
    at a material point (turned by ``orientation``, Bunge angles; None where it fails) and
    their gaps, a row of :func:`path_errors`."""
    from morphogen.homogenization.nonlinear import simulate_point

    ref = respond(path)
    try:  # a learned law may have no solution for the stresses prescribed
        got = simulate_point(material, path, kinematics=kinematics, orientation=orientation,
                             max_cuts=4)  # fmt: skip
    except RuntimeError as exc:
        return ref, None, {"stress": math.inf, "strain": math.inf, "failed": str(exc)}
    times = np.concatenate([[path.times[0]], path.schedule()])
    row = {}
    for key in ("stress", "strain"):
        a, b = _at(got, key, times), _at(ref, key, times)
        row[key] = float(np.sqrt(np.sum((a - b) ** 2) / max(np.sum(b**2), 1e-300)))
    row["final_stress"] = np.asarray(got.stress)[-1].tolist()
    row["reference_stress"] = np.asarray(ref.stress)[-1].tolist()
    return ref, got, row


def path_errors(model, source, paths, kinematics: str = "small", orientation=None) -> dict:
    """The gaps of the learned law of ``model`` at a material point to the responses of
    ``source`` (:func:`~morphogen.learning.data.responder`) along named ``paths`` (name ->
    path, its specification or its text): the root mean square of the gaps of the stresses
    (of the strains) relative to that of the stresses (of the strains) of the reference
    at the planned steps, and the final stresses of both; infinite gaps and the message
    where the learned law fails (no solution for the stresses prescribed, after four
    divisions of a step; no stiffness at the natural state). The learned material takes the
    elastic constants and the expansion of a reference material (else the constants of its
    initial tangent); ``orientation`` (Bunge angles) turns both, a crystal and its law learned
    in its axes."""
    respond, paths = responder(source, kinematics, orientation), _named_paths(dict(paths))
    elastic = reference_elasticity(source)
    try:
        material = learned_material(model, **elastic)
    except ValueError as exc:
        return {name: {"stress": math.inf, "strain": math.inf, "failed": str(exc)}
                for name in paths}  # fmt: skip
    return {name: compare_path(material, respond, path, kinematics, orientation)[2]
            for name, path in paths.items()}  # fmt: skip


def learn(
    config: dict, base=None, *, callback=None, model: Model | None = None
) -> tuple[Model, dict]:
    """Learn the behaviour of a configuration (see the module): the trained model (or
    ``model``, trained further) and the summary of the data, of the training, of its
    errors (``validation``, and ``test`` with test paths: those of
    :func:`~morphogen.learning.training.errors`), of the domain of its training strains
    (``domain``: its box, its radius and the shares of the points of the held-out paths
    outside it), of its conformal band with calibration paths (``band``:
    :meth:`~morphogen.learning.trust.Band.to_dict`, and its ``coverage`` of the test
    paths), of its cost (``cost``: the seconds of the solution of a path, of the
    training and of the prediction of a path by the model, and the break-even count of
    :func:`~morphogen.learning.trust.break_even`) and of the files written (relative to
    ``base``). The domain, the band and the errors of the test paths go to the metadata
    of the model. ``callback``: that of :func:`~morphogen.learning.training.train`."""
    cfg = config.get("learning", config) if isinstance(config, dict) else None
    if not isinstance(cfg, dict):
        raise ValueError("learning: a mapping")
    cfg = with_lists(cfg)
    check_keys("learning", cfg, KEYS)
    cfg = {k: v for k, v in cfg.items() if v is not None}  # (a key left empty: not given)
    base = None if base is None else Path(base)
    # everything is checked before the data are made: they may take hours
    kinematics = cfg.get("kinematics", "small")
    if kinematics not in ("small", "finite"):
        raise ValueError(f"learning.kinematics: small or finite, got {kinematics!r}")
    for key in ("sample", "output", "save_data"):
        given = cfg.get(key)
        if given and not isinstance(given, Path):
            cfg[key] = as_name(given)
            if cfg[key] is None:
                raise ValueError(f"learning.{key}: the name of a file, got {given!r}")
    named = _named_paths(cfg.get("paths") or {})
    if model is None:
        model = _model(cfg)
    training = _section(cfg, "training", TRAINING, train)
    _check_options(**training)
    level = _section(cfg, "trust", TRUST, conformal_band)["level"]
    if not 0.0 < level < 1.0:
        raise ValueError(f"learning.trust.level: between 0 and 1, got {level}")
    data_opts = _section(cfg, "data", DATA, random_paths, Dataset.partition)
    fractions = {k: data_opts.pop(k) for k in ("validation", "test", "calibration")}
    count = data_opts.pop("paths")
    count = DATA["paths"] if count is None else as_integer(count, "learning.data.paths")
    _partition_sizes(count, **fractions)
    paths = random_paths(count, **data_opts)
    source = source_of(cfg, base, kinematics)
    info = {"source": cfg.get("material") or {"sample": str(cfg["sample"])},
            "kinematics": kinematics, "paths": {"count": count, **data_opts}}  # fmt: skip
    info = json.loads(json_text(info))  # (as the files keep it)
    started = time.perf_counter()
    data = generate(source, paths, kinematics=kinematics, info=info)
    solve = (time.perf_counter() - started) / data.n_paths
    parts = data.partition(**fractions, seed=data_opts["seed"])
    train_set, valid = parts["training"], parts["validation"]
    model.metadata["data"] = info
    fit = train(model, train_set, valid, callback=callback, **training)
    out = {"model": model.kind, "options": model.options, "paths": data.n_paths,
           "points": data.n_points, "training": fit.summary()}  # fmt: skip
    for name in ("validation", "test"):  # the test paths: never seen by the training
        if name in parts:
            out[name] = {k: v for k, v in errors(model, parts[name]).items() if k != "paths"}
            model.metadata[name] = out[name]
    # the domain of the strains of the training (turned by its rotations), and the share
    # of the points of each held-out set outside it
    domain = Domain.from_data(train_set, rotate=training["rotate"])
    model.metadata["domain"] = domain.to_dict()
    out["domain"] = {"low": domain.low.tolist(), "high": domain.high.tolist(),
                     "radius": domain.radius, "symmetry": domain.symmetry,
                     "outside": {k: float(np.mean(domain.excess(v.strain) > TOLERANCE))
                                 for k, v in parts.items() if k != "training"}}  # fmt: skip
    if "calibration" in parts:  # the scales of the training paths: fixed beforehand
        band = conformal_band(model, parts["calibration"], level, stress_scales(train_set))
        model.metadata["band"] = band.to_dict()
        out["band"] = band.to_dict()
        if "test" in parts:
            out["band"]["coverage"] = band.covers(model, parts["test"])
    started = time.perf_counter()
    _predicted(model, data)
    infer = (time.perf_counter() - started) / data.n_paths
    out["cost"] = {"solve": solve, "train": fit.time_s, "infer": infer,
                   "break_even": break_even(samples=data.n_paths, solve=solve,
                                            train=fit.time_s, infer=infer)}  # fmt: skip
    # (what the computations made is written before the named paths are followed)
    for key, write in (("output", model.save), ("save_data", data.save)):
        if cfg.get(key):
            target = Path(cfg[key])
            target = target if base is None or target.is_absolute() else base / target
            out[key] = str(write(target))
    if named:
        reference = _material_of(cfg, base) if "material" in cfg else source
        out["tests"] = path_errors(model, reference, named, kinematics)
    return model, out
