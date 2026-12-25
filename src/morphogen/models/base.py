"""Base classes of morphological models and of their realizations (microstructures).

A :class:`Model` holds the parameters of a random set (or of a deterministic
architecture). ``model.generate(domain, seed)`` returns a :class:`Microstructure`, the
explicit ("vector") description of one realization, which can be voxelized at any
resolution, queried point-wise, turned into level-set fields and exported.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
import warnings
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
from scipy import ndimage

from morphogen._utils import as_number, as_switch, is_list, is_number, to_jsonable, with_lists
from morphogen._version import __version__
from morphogen.distributions import Distribution, distribution_from_config
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.implicit import (
    fractions_on,
    function_of_voxels,
    in_the_box,
    phase_of_least,
)
from morphogen.orientations import OrientationDistribution, orientation_from_config
from morphogen.seeding import SeedLike

log = logging.getLogger("morphogen")

# ----------------------------------------------------------------------------------
# Parameters


def param(
    default=dataclasses.MISSING,
    *,
    doc: str,
    kind: str = "float",
    unit: str = "",
    kw_only: bool = False,
):
    """Dataclass field carrying the metadata used by configs, the CLI and the GUI.

    ``kind`` is one of: float, int, bool, str, fraction, distribution, distributions (a
    list of them), orientation, vector, floats, ints, json (nested lists), model (a model
    given as a mapping with a ``type`` key), models (a list of them), anisotropy (an
    affine anisotropy, :mod:`morphogen.models.affine`).
    """
    metadata = {"doc": doc, "kind": kind, "unit": unit}
    if kw_only:  # after the positional parameters of the subclasses too
        return dataclasses.field(default=default, metadata=metadata, kw_only=True)
    return dataclasses.field(default=default, metadata=metadata)


def _int(value) -> int:
    if isinstance(value, bool) or int(value) != value:
        raise TypeError
    return int(value)


#: What the simple kinds of parameters are, in the messages of the values that are not
_EXPECTED = {
    "float": "a number",
    "fraction": "a number",
    "int": "an integer",
    "ints": "a list of integers",
    "bool": "true or false",
    "vector": "a number or a list of numbers",
    "floats": "a list of numbers",
}


def _nested(value: Any, name: str) -> Model:
    """A model that is the parameter ``name`` of another one: what is wrong with it is told in its
    own words, after its place."""
    if isinstance(value, Model):
        return value
    if not isinstance(value, dict) or "type" not in value:
        raise ValueError(f"{name}: expected a model (a mapping with a 'type' key), got {value!r}")
    try:
        return model_from_config(value)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None


def _convert(kind: str, value: Any, name: str):
    if value is None:
        return None
    if kind == "models":
        if not is_list(value):
            raise ValueError(f"{name}: expected a list of models")
        return tuple(_nested(v, f"{name}[{k}]") for k, v in enumerate(value))
    if kind == "json":  # nested lists of numbers or strings, kept as tuples

        def frozen(v):
            return tuple(frozen(x) for x in v) if isinstance(v, list) else v

        return frozen(with_lists(value)) if is_list(value) else value
    if kind == "model":
        return _nested(value, name)
    if kind == "distributions":
        if isinstance(value, (dict, str, int, float, Distribution)):
            raise ValueError(f"{name}: expected a list of distributions (numbers or mappings)")
        items = [(f"{name}[{k}]", v) for k, v in enumerate(value)]
        for item, v in items:
            if v is None:  # an item has no default to take: refused with what is expected
                distribution_from_config(v, item)
        return tuple(_convert("distribution", v, item) for item, v in items)
    try:
        if kind == "distribution":
            return distribution_from_config(value, name)
        if kind == "orientation":
            return orientation_from_config(value, name)
        if kind == "anisotropy":
            from morphogen.models.affine import anisotropy_from_config

            return anisotropy_from_config(value, name)
        if kind in ("float", "fraction"):
            if isinstance(value, bool):
                raise TypeError
            return float(value)
        if kind == "int":
            return _int(value)
        if kind == "ints":  # one number: the list of that number
            return (_int(value),) if np.ndim(value) == 0 else tuple(_int(v) for v in value)
        if kind == "bool":
            return as_switch(value, name)
        if kind == "str":
            return str(value)
        if kind in ("vector", "floats"):
            if np.ndim(value) == 0:  # (one number: itself, or the list of that number)
                if kind == "floats" and isinstance(value, str):
                    raise TypeError
                number = as_number(value, name)
                return number if kind == "vector" else (number,)
            return tuple(as_number(v, name) for v in value)
    except (TypeError, ValueError, OverflowError) as exc:
        if kind in _EXPECTED:
            raise ValueError(f"{name}: expected {_EXPECTED[kind]}, got {value!r}") from None
        if str(exc).startswith(name):
            raise ValueError(str(exc)) from None
        detail = f" ({exc})" if str(exc) else ""
        raise ValueError(f"{name}: invalid value {value!r}{detail}") from None
    raise ValueError(f"{name}: unsupported parameter kind {kind!r}")


# ----------------------------------------------------------------------------------
# Models

_REGISTRY: dict[str, type[Model]] = {}

#: The families of the models, in the order of the menus and of docs/models.md
FAMILIES = (
    "Point processes and Boolean models",
    "Fibres and layers",
    "Tessellations and polycrystals",
    "Metallic alloys",
    "Cracked, interlocked and granular media",
    "Random functions and reconstructions",
    "Lattices, foams and TPMS",
    "Aperiodic tilings",
    "Auxetic structures",
    "Automata and growth",
    "Bio-inspired structures",
    "Food microstructures",
    "Combinations and nested models",
)


def register[M: type[Model]](cls: M) -> M:
    """Class decorator adding a model to the registry under ``cls.name``. Typed as returning
    the class it is given, so that editors and type checkers show each model with its own
    signature and documentation (not those of :class:`Model`)."""
    if not cls.name:
        raise ValueError(f"{cls.__name__} has no registry name")
    if cls.family and cls.family not in FAMILIES:
        raise ValueError(f"{cls.__name__}: family {cls.family!r}, not one of {FAMILIES}")
    _REGISTRY[cls.name] = cls
    return cls


def get_model(name: str) -> type[Model]:
    """The class of a registered model, by its name (:func:`list_models`)."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown model type {name!r}; available models: {', '.join(list_models())}"
        ) from None


def list_models() -> list[str]:
    """The names of the registered models, sorted."""
    return sorted(_REGISTRY)


def model_from_config(cfg: dict) -> Model:
    """Build a model from a mapping ``{"type": name, **parameters}``."""
    if not isinstance(cfg, dict) or "type" not in cfg:
        raise ValueError("model: expected a mapping with a 'type' key")
    return get_model(str(cfg["type"])).from_config(cfg)


@dataclasses.dataclass(frozen=True)
class Model(ABC):
    """Morphological model (random set or deterministic architecture)."""

    name: ClassVar[str] = ""
    #: The family of the model, one of :data:`FAMILIES` (its group in the menus); a model
    #: of one's own needs none.
    family: ClassVar[str] = ""
    #: Meaning of the phase indices of the voxel images.
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "inclusions"}
    #: False for models that cannot be periodic (e.g. infinite Poisson fibres).
    supports_periodic: ClassVar[bool] = True
    #: True for models whose realizations are meshed grain by grain from exact cells
    #: (Voronoi and Laguerre tessellations, see :mod:`morphogen.mesh.polycrystal`).
    meshed_by_grains: ClassVar[bool] = False
    #: Objects counted by :meth:`expected_count` (fibres, spheres, cells...).
    count_label: ClassVar[str] = ""
    #: The parameters that are paths of files (or the keys of parameters that are
    #: mappings: ``texture.file``): a configuration file gives them from its own folder
    #: (:func:`morphogen.config.load_config`).
    path_parameters: ClassVar[tuple[str, ...]] = ()

    def __post_init__(self) -> None:
        # accept plain values (numbers, mappings, strings) for every parameter kind
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            kind = f.metadata.get("kind", "float")
            converted = _convert(kind, value, f.name)
            if converted is not value:
                object.__setattr__(self, f.name, converted)
        self._validate()

    def _validate(self) -> None:  # noqa: B027 (optional hook)
        """Check parameter values (raise ValueError with an explicit message)."""

    @property
    def has_level_set(self) -> bool:
        """Whether one level set, that of the phase 1, describes the realizations (the extended
        finite elements, the contours of the sections): at most one phase beside it. False for
        the models of more phases, and for those that say so (the cells of a tessellation...):
        each of their phases has its implicit function (:meth:`Microstructure.phase_level_set`),
        from which they are meshed conformingly."""
        return len(set(self.active_phases()) - {1}) <= 1

    @property
    def level_set_of_phase_1(self) -> bool:
        """Whether the realizations have the level set of their phase 1, whatever their other
        phases: all that a union, an intersection or a difference asks of its components. The
        models of more phases that have it say so (``level_set_of_phase_1 = True``), and those
        that hold another model say what it says."""
        return self.has_level_set

    @property
    def next_phase(self) -> int:
        """The phase after those of the kind, from which the inclusions put in this structure
        are numbered, unless theirs are given (:meth:`free_phases`): the kinds of which an option
        takes a phase away still count it, and so do the structures that hold one."""
        return max(self.active_phases()) + 1

    def free_phases(self, n: int) -> list[int]:
        """The phases that ``n`` models of inclusions put in this structure take, unless theirs
        are given: from :attr:`next_phase` on, the first ones that it does not have."""
        taken = self.active_phases()
        free = (k for k in itertools.count(self.next_phase) if k not in taken)
        return list(itertools.islice(free, n))

    @property
    def oriented(self) -> bool:
        """Whether its realizations give the orientation and the phase of each of their labels
        (``orientations``: the Bunge angles of the crystals, or of the axes of the blocks,
        fibres...; ``label_phases``), as a DAMASK file takes them: when its parameter
        ``crystal_orientations`` is true, if it has one. The models that always do have
        ``oriented = True``, and those that hold another model say what it says."""
        return bool(getattr(self, "crystal_orientations", False))

    @abstractmethod
    def generate(self, domain: Domain, seed: SeedLike = None) -> Microstructure:
        """One realization of the model in ``domain``."""

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """Theoretical morphological characteristics known in closed form (may be empty).

        Some values depend on the domain (e.g. the intensity implied by a number of cells).
        """
        return {}

    def active_phases(self) -> dict[int, str]:
        """Phases the realizations of this model can contain, with their names (the
        :attr:`phases` of the model, unless its parameters choose them)."""
        return dict(self.phases)

    def expected_count(self, domain: Domain) -> float | None:
        """Mean number of objects of the model in ``domain`` (None when undefined).

        Used to express RVE sizes as numbers of fibres, grains or cells
        (Dirrenberger et al. 2014, Table 10).
        """
        return None

    # -- configuration -------------------------------------------------------------

    def to_config(self) -> dict:
        """The model as the ``model`` section of a configuration, that
        :func:`model_from_config` reads again as an equal model. A parameter that is None is
        written where its default is something else (``core`` of a rope without a core)."""
        cfg: dict[str, Any] = {"type": self.name}
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if value is None:
                if f.default is not None:
                    cfg[f.name] = None
                continue
            if isinstance(value, (Distribution, OrientationDistribution)):
                value = value.to_config()
            if f.metadata.get("kind") == "anisotropy":
                value = value.to_config()
            if f.metadata.get("kind") == "distributions":
                value = [d.to_config() for d in value]
            if f.metadata.get("kind") == "models":
                value = [m.to_config() for m in value]
            elif f.metadata.get("kind") == "model":
                value = value.to_config()
            cfg[f.name] = to_jsonable(value)
        return cfg

    @classmethod
    def from_config(cls, cfg: dict) -> Model:
        """The model of a mapping of its parameters, those left out or empty (None, where it has
        no meaning of its own) at their defaults."""
        cfg = dict(cfg)
        cfg.pop("type", None)
        fields = {f.name: f for f in dataclasses.fields(cls)}
        unknown = sorted(set(cfg) - set(fields))
        if unknown:
            raise ValueError(
                f"model {cls.name}: unknown parameters {unknown}; "
                f"valid parameters: {', '.join(fields)}"
            )
        kwargs = {}
        for key, value in cfg.items():
            annotation = str(fields[key].type)
            if value is None and "None" not in annotation:
                continue
            kind = fields[key].metadata.get("kind", "float")
            number = isinstance(value, bool) or is_number(value)
            if kind == "json" and number and "int" not in annotation and "float" not in annotation:
                what = "a mapping" if "dict" in annotation else "a list"
                raise ValueError(f"model.{key}: expected {what}, got {value!r}")
            kwargs[key] = _convert(kind, value, f"model.{key}")
        missing = [
            name
            for name, f in fields.items()
            if name not in kwargs
            and f.default is dataclasses.MISSING
            and f.default_factory is dataclasses.MISSING
        ]
        if missing:
            raise ValueError(f"model {cls.name}: missing parameters {missing}")
        try:
            return cls(**kwargs)
        except ValueError as exc:
            raise ValueError(f"model {cls.name}: {exc}") from None
        except (TypeError, AttributeError, ArithmeticError, LookupError, RuntimeError) as exc:
            # the parameters that _convert leaves as they are: nested lists
            loose = [k for k in kwargs if fields[k].metadata.get("kind") == "json"]
            what = f"a wrong value of {' or '.join(loose)}" if loose else "a wrong value"
            raise ValueError(f"model {cls.name}: {what} ({exc})") from exc

    @classmethod
    def parameters(cls) -> list[dict]:
        """Description of the parameters (name, kind, default, unit, doc)."""
        out = []
        for f in dataclasses.fields(cls):
            default = None if f.default is dataclasses.MISSING else f.default
            if isinstance(default, (Distribution, OrientationDistribution, Model)):
                default = default.to_config()  # a model in a model: its configuration
            out.append(
                {
                    "name": f.name,
                    "kind": f.metadata.get("kind", "float"),
                    "default": to_jsonable(default),
                    "required": f.default is dataclasses.MISSING,
                    "unit": f.metadata.get("unit", ""),
                    "doc": f.metadata.get("doc", ""),
                }
            )
        return out

    def _check_domain(self, domain: Domain) -> None:
        if domain.periodic and not self.supports_periodic:
            raise ValueError(
                f"model {self.name} cannot generate periodic microstructures; "
                "use a non-periodic domain (periodic: false)"
            )


# ----------------------------------------------------------------------------------
# Microstructures

_KINDS: dict[str, type[Microstructure]] = {}


def register_kind[K: type[Microstructure]](cls: K) -> K:
    """Registers a kind of microstructure (a class decorator, typed as returning the class
    it is given), which :meth:`Microstructure.from_dict` then reads back."""
    _KINDS[cls.kind] = cls
    return cls


def neighbourhood_of(members, grid: Grid) -> np.ndarray | None:
    """How far a structure made of others looks around a part of the box: as far as the farthest
    of them (:meth:`Microstructure._neighbourhood`)."""
    reaches = [m._neighbourhood(grid) for m in members]
    return None if any(r is None for r in reaches) else np.max(reaches, axis=0)


class Microstructure(ABC):
    """One realization of a model in a domain. Its arrays are not to be changed in place, as several
    kinds keep what they computed from them: build another structure (:meth:`from_dict`)."""

    kind: ClassVar[str] = ""
    #: Whether each voxel is computed from its centre alone, whatever the grid: a plane of
    #: voxels then costs a plane (the sections of :mod:`morphogen.viz.sections`, the bands
    #: of a graded structure). False: from others too, near it or in the whole box
    #: (:meth:`_neighbourhood`).
    pointwise: bool = False

    def __init__(
        self,
        domain: Domain,
        *,
        model: Model | None = None,
        seed: dict | None = None,
        metadata: dict | None = None,
    ) -> None:
        self.domain = domain
        self.model = model
        self.seed = seed
        self.metadata = dict(metadata or {})

    # -- discretization ------------------------------------------------------------

    def grid(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> Grid:
        """Resolve the voxel grid from ``shape``, ``voxel_size`` or an explicit grid; without
        any, that of the model itself, where it has one (the lattice of a field of cells)."""
        if shape is None and voxel_size is None and grid is None:
            grid = self._own_grid()
        if grid is not None:
            if shape is not None or voxel_size is not None:
                raise ValueError("give either 'grid' or 'shape'/'voxel_size', not both")
            return grid
        return Grid.for_domain(self.domain, shape=shape, voxel_size=voxel_size)

    def _own_grid(self) -> Grid | None:
        """The grid that the model was computed on, None if it has none."""
        return None

    def _at_centres(self, grid: Grid, values_of, dtype=None, points: int = 1 << 20) -> np.ndarray:
        """``values_of(points)`` at the centres of the voxels of ``grid``, by layers of about
        ``points`` of them: many for compiled functions, whose threads take time to start, fewer
        for those that keep much of each point (``dtype``: that of the values by default)."""
        nx, ny, nz = (int(n) for n in grid.shape)
        step = max(1, points // max(1, nx * ny))
        out = None
        for k0 in range(0, nz, step):
            k1 = min(nz, k0 + step)
            values = np.asarray(values_of(grid.center_points(k0, k1)))
            if out is None:
                out = np.empty((nx, ny, nz), dtype=dtype or values.dtype)
            out[:, :, k0:k1] = values.reshape(nx, ny, k1 - k0)
        return out

    def voxelize(
        self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling: int = 1
    ) -> VoxelImage:
        """Phase image (uint8), or partial volume fractions of phase 1 (float32) when
        ``supersampling > 1`` (``supersampling**3`` sub-samples per voxel). A kind of
        structures gives :meth:`_phases_on`, or overrides this method where it has a faster way
        to the same image."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss < 1:
            raise ValueError("supersampling must be an integer of at least 1")
        if ss == 1:
            data = self._phases_on(grid)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        data = fractions_on(self._phases_on, grid, ss)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def _phases_on(self, grid: Grid) -> np.ndarray:
        """The phases at the centres of the voxels of ``grid`` (uint8, of its shape): what
        :meth:`voxelize` makes its images of. On a part of the box, a plane or a block, they are
        those of the same voxels in the image of the whole."""
        raise NotImplementedError(f"{type(self).__name__} gives no phases on a grid")

    def _neighbourhood(self, grid: Grid) -> np.ndarray | None:
        """How far around a part of the box, in voxels of ``grid`` along the axes, the structure
        looks to make the image of this part alone: nowhere if each voxel is computed from its
        centre (:attr:`pointwise`). None if it always makes its whole image."""
        return np.zeros(3, dtype=int) if self.pointwise else None

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Field negative inside phase 1, positive outside and zero on its boundary."""
        raise NotImplementedError(f"{type(self).__name__} has no level-set representation")

    def implicit_phases(self) -> list[int]:
        """The phases of the realization, each described by an implicit function
        (:meth:`phase_level_set`), in increasing order: phase 1 and what surrounds it
        (the structures of more phases, or of others, say theirs)."""
        return [0, 1]

    @property
    def solid_phases(self) -> tuple[int, ...]:
        """The phases of the part that the structure is when it is printed or exported as one
        closed surface (:mod:`morphogen.io.printing`): the phase 1 (the structures whose
        solid has several phases say theirs)."""
        return (1,)

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The implicit function of a phase: a field negative inside ``phase``, positive
        outside and zero on its boundary, at the centres of the voxels of a grid. The
        interfaces are those of the model (see :mod:`morphogen.models.implicit`): the
        conforming meshes, the surfaces and the sections of the phase are cut from it.
        Phase 1 is :meth:`level_set`; the other phase of a structure of two phases, its
        opposite; the structures of more phases give each of theirs."""
        phase = int(phase)
        phases = self.implicit_phases()
        if phase not in phases:
            raise ValueError(f"phase {phase}: the phases of this structure are {phases}")
        if phase == 1:
            return self.level_set(shape, voxel_size=voxel_size, grid=grid)
        if len(phases) == 2 and 1 in phases:
            field = self.level_set(shape, voxel_size=voxel_size, grid=grid)
            return field.with_data(-np.asarray(field.data))
        raise NotImplementedError(
            f"{type(self).__name__} has no implicit function of its phase {phase}"
        )

    def implicit_at(self, phase: int, points, band: float) -> np.ndarray | None:
        """The implicit function of one phase at arbitrary points (rows of ``points``),
        clipped to ``[-band, band]``: that of :meth:`phase_level_sets_at`; None for the
        structures whose functions are those of the points of grids only
        (:meth:`phase_level_set`), and for a phase they do not have."""
        try:
            values = self.phase_level_sets_at(points, float(band))
        except NotImplementedError:
            return None
        if int(phase) not in values:
            return None
        return np.clip(np.asarray(values[int(phase)], dtype=float), -float(band), float(band))

    def implicit_pieces(self, depth: float = 0.0) -> tuple[list, int] | None:
        """The smooth pieces of the phases, for the structures whose implicit functions
        have folds (the unions of spheres and segments and their coatings, whose surfaces
        have a sharp edge where two primitives meet): pieces in the order of the cuts of
        a mesher that follows these edges, and the phase of what they leave (see
        :mod:`morphogen.models.pieces`). A point belongs to the phase of the first piece
        that holds it. Two primitives that enter each other by more than ``depth`` are
        in different pieces. None for the other structures."""
        return None

    def contains(self, points) -> np.ndarray:
        """Whether points lie in phase 1."""
        raise NotImplementedError(f"{type(self).__name__} does not support point queries")

    def phases_at(self, points, spacing: float | None = None) -> np.ndarray:
        """The phase of each point (rows of ``points``; uint8): at the centres of voxels, that
        of :meth:`voxelize`, but for a lattice of cells with a ``smoothing``, whose image on the
        lattice itself shows the cells as they are. The points of a periodic domain are taken in
        its box. Exact for the structures that answer at points: by a lookup of their own, by
        :meth:`contains` (the phases 0 and 1), or as the phase of the least of
        :meth:`phase_level_sets_at`. The others are read in an image of them made once and kept,
        of voxels of ``spacing``, which serves for them alone (by default 1/128 of the longest edge
        of the domain; 0: of none, NotImplementedError)."""
        points = self._in_box(points)
        phases = self.implicit_phases()
        if len(phases) == 1:
            return np.full(len(points), phases[0], dtype=np.uint8)
        if phases == [0, 1]:
            try:
                return np.asarray(self.contains(points), dtype=bool).astype(np.uint8)
            except NotImplementedError:
                pass
        near = float(np.max(self.domain.lengths)) / 128.0
        try:  # (only the signs count: the functions are exact near the interfaces)
            return phase_of_least(self.phase_level_sets_at(points, near))
        except NotImplementedError:
            return self._phases_without_functions(points, spacing)

    def _phases_without_functions(self, points: np.ndarray, spacing=None) -> np.ndarray:
        """The phases at points of a structure whose phases have no functions there: those of
        its voxels (a structure made of another knows more)."""
        return self._voxels_at(points, spacing)

    def _in_box(self, points) -> np.ndarray:
        """Points as rows, those outside the box of a periodic domain wrapped into it (the
        others as they are, to the last digit)."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        lower, upper = self.domain.lower, self.domain.upper
        if not self.domain.periodic or not len(points):
            return points
        if all(points[:, a].min() >= lower[a] and points[:, a].max() <= upper[a] for a in range(3)):
            return points
        out = np.any((points < lower) | (points > upper), axis=1)
        points = points.copy()
        points[out] = self.domain.wrap(points[out])
        return points

    def _lookup(self, grid: Grid) -> np.ndarray:
        """What the structure is read in at points, on a grid: its phases."""
        return self.voxelize(grid=grid).data

    def _voxels_at(self, points: np.ndarray, spacing: float | None = None, linear=False):
        """The values, in the image of the structure (:meth:`_lookup`), of the voxels that hold
        points of its box (the nearest ones of points outside it), or interpolated between their
        centres (``linear``). The image is kept for the next points; where a block of it can be made
        alone (:meth:`_neighbourhood`), that around the points is made instead, as long as these
        blocks are together less than half of the image: a section and a zoom need no more."""
        if spacing is None:
            spacing = float(np.max(self.domain.lengths)) / 128.0
        spacing = float(np.min(spacing))
        if spacing == 0.0:
            raise NotImplementedError(f"{type(self).__name__}: its phases at points are those of "
                                      "the voxels of an image")  # fmt: skip
        grid = self.grid(voxel_size=spacing)
        places = (points - grid.origin) / grid.spacing - (0.5 if linear else 0.0)  # in voxels
        index = np.floor(places).astype(np.int64)
        if not (linear and self.domain.periodic):  # (else also between the voxels of two faces)
            index = np.clip(index, 0, np.asarray(grid.shape) - 1)
        image = self.__dict__.get("_lookup_images", {}).get(spacing)
        mode = "grid-wrap" if self.domain.periodic else "nearest"
        if image is None:
            first, end = index.min(axis=0), index.max(axis=0) + 1
            if linear:
                end = end + 1 if self.domain.periodic else np.minimum(end + 1, grid.shape)
            made, reach = self.__dict__.setdefault("_lookup_voxels", {}), self._neighbourhood(grid)
            if spacing not in made:
                log.info("%s: no lookup of its phases at points, read in an image of %s voxels",
                         self.kind, " x ".join(str(n) for n in grid.shape))  # fmt: skip
            around = grid.shape if reach is None else end - first + 2 * reach
            size = int(np.prod(np.minimum(around, grid.shape)))
            made[spacing] = made.get(spacing, 0) + size
            if 2 * made[spacing] < grid.n_voxels:
                image = in_the_box(self._lookup, grid.part(first, end), self.domain)
                index, places, mode = index - first, places - first, "nearest"
            else:
                image = self._lookup(grid)
                self.__dict__.setdefault("_lookup_images", {})[spacing] = image
        if linear:
            return ndimage.map_coordinates(image, places.T, order=1, mode=mode)
        return image[index[:, 0], index[:, 1], index[:, 2]]

    #: A bound of the slope of the functions of :meth:`phase_level_sets_at` (1 for signed
    #: distances, and for their minima and maxima): the adaptive meshes leave unrefined
    #: the edges that an interface cannot reach at this slope
    lipschitz: float = 1.0

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The function of phase 1 at points of space (:meth:`level_set` at any point),
        negative in phase 1, whose zero set is its boundary: the signed distance to it,
        exact within ``reach`` of it and at least ``reach`` beyond, when the structure knows
        it (the others: a function with the same zero set, about a distance near it). The
        structures of several phases give the function of their phase 1
        (:meth:`phase_level_sets_at`), if they have one."""
        raise NotImplementedError(
            f"{type(self).__name__} has no point-wise level set (no exact mesh but its "
            "convex pieces, if any)"
        )

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of all the phases at points of space (rows of
        ``points``): ``{k: phi_k}`` for each phase ``k`` of :meth:`implicit_phases`, negative
        in it, positive outside and zero on its boundary, exact within ``reach`` of the
        interfaces and at least ``reach`` beyond (or about a distance near them, as
        :meth:`level_set_at`). It is :meth:`phase_level_set` at any point: the same values
        at the centres of the voxels of a grid, within the band of the grid. Two phases:
        ``{1: phi, 0: -phi}`` of :meth:`level_set_at`. The exact meshes
        (:mod:`morphogen.mesh.exact`) cut them, and the curved elements
        (:mod:`morphogen.mesh.curved`) put their nodes on their zeros. Raises
        NotImplementedError for the structures whose functions are those of the points of
        grids only."""
        if self.implicit_phases() != [0, 1]:
            raise NotImplementedError(
                f"{type(self).__name__} has no point-wise functions of its phases"
            )
        phi = np.asarray(self.level_set_at(points, reach), dtype=float)
        return {0: -phi, 1: phi}

    @property
    def has_labels(self) -> bool:
        """Whether ``labels(...)`` gives an image of cell indices (cells, grains)."""
        return False

    @property
    def label_phases(self) -> np.ndarray | None:
        """The phase of each label of ``labels(...)``, at its index, as the ``orientations``
        of the structures that have some: that of the grain, cell or object, whose walls,
        boundaries and coatings may have phases of their own within the label. None without
        labels, and for the structures that do not number the phases of theirs (the mosaics
        whose cells draw it from a key, the labels that hold several)."""
        return getattr(self, "cell_phases", None) if self.has_labels else None

    # -- description ---------------------------------------------------------------

    @property
    def phase_names(self) -> dict[int, str]:
        """The phases and their names: those that the model gives with its parameters
        (:meth:`Model.active_phases`), or the phases of a realization without a model by
        their numbers."""
        if self.model is not None:
            return self.model.active_phases()
        return {k: f"phase {k}" for k in self.implicit_phases()}

    def image_metadata(self) -> dict:
        return to_jsonable(
            {
                "morphogen": __version__,
                "model": self.model.to_config() if self.model is not None else None,
                "domain": self.domain.to_dict(),
                "seed": self.seed,
                "phases": {str(k): v for k, v in self.phase_names.items()},
            }
        )

    def summary(self) -> dict:
        """Counts and sizes describing the realization."""
        return {}

    @abstractmethod
    def _geometry(self) -> dict:
        """JSON-able explicit geometry."""

    @classmethod
    @abstractmethod
    def _from_geometry(cls, domain: Domain, geometry: dict, **kwargs) -> Microstructure:
        """Inverse of :meth:`_geometry`."""

    def to_dict(self) -> dict:
        return to_jsonable(
            {
                "morphogen": __version__,
                "kind": self.kind,
                "domain": self.domain.to_dict(),
                "model": self.model.to_config() if self.model is not None else None,
                "seed": self.seed,
                "metadata": self.metadata,
                "geometry": self._geometry(),
            }
        )

    @staticmethod
    def from_dict(data: dict) -> Microstructure:
        """The structure of :meth:`to_dict`, from its geometry. One whose model is refused
        since it was saved is read without this model, with a warning."""
        kind = data.get("kind")
        if kind not in _KINDS:
            raise ValueError(f"unknown microstructure kind {kind!r}")
        model = None
        if data.get("model"):
            try:
                model = model_from_config(data["model"])
            except ValueError as exc:  # an option that an earlier version took
                warnings.warn(f"{exc}: the structure is read without its model", stacklevel=2)
        return _KINDS[kind]._from_geometry(
            Domain.from_dict(data["domain"]),
            data["geometry"],
            model=model,
            seed=data.get("seed"),
            metadata=data.get("metadata"),
        )

    def __repr__(self) -> str:
        name = self.model.name if self.model is not None else self.kind
        info = ", ".join(f"{k}={v}" for k, v in self.summary().items())
        return f"<{type(self).__name__} {name} {info}>"


class VoxelFunctions(Microstructure):
    """A structure whose phases have no functions of their own (labels, counts, surfaces given by
    their triangles): that of a phase on a grid is the signed distance of its voxels to those of
    the other side, half a voxel at the interfaces, which are half-way between the centres, and
    clipped to a band of four voxels (:func:`morphogen.models.implicit.function_of_voxels`)."""

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The signed distance of the voxels of a phase to those of the others."""
        phase = int(phase)
        phases = self.implicit_phases()
        if phase not in phases:
            raise ValueError(f"phase {phase}: the phases of this structure are {phases}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = function_of_voxels(self, phase, grid)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The function of phase 1 (:meth:`phase_level_set`)."""
        if 1 not in self.implicit_phases():
            raise NotImplementedError(f"{type(self).__name__}: a structure without a phase 1")
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)
