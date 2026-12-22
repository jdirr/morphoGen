"""The section ``visualization``: the figures and the videos of a run."""

from __future__ import annotations

from morphogen.config._checks import (
    ConfigError,
    _check_keys,
    _float,
    _floats,
    _list_of,
    _number,
    _positive_int,
)
from morphogen.config._specs import (
    BITMAP_FORMATS,
    FIGURE_FORMATS,
    VIDEO_FORMATS,
    HomogenizationSpec,
    ViewSpec,
    VisualizationSpec,
)
from morphogen.homogenization.apparent import (
    PHYSICS,
    PROPERTIES,
)


def _colormap(section: str, value) -> str:
    """A matplotlib colormap name (checked when matplotlib is installed)."""
    name = str(value)
    try:
        import matplotlib
    except ImportError:  # pragma: no cover - checked when the figures are drawn
        return name
    if name not in matplotlib.colormaps:
        raise ConfigError(f"{section}: {name!r} is not a matplotlib colormap (viridis, ...)")
    return name


def _field_kind(physics: str) -> str:
    """The kind of fields of the solutions of a physics: "elastic", or "thermal" for
    every transport phenomenon of a scalar potential."""
    return "elastic" if physics == "elastic" else "thermal"


def _result_group(section: str, of: str, homog: HomogenizationSpec | None) -> tuple[str, str]:
    """The group ("result" or "path") and the kind of fields ("elastic", "thermal",
    "path") of a view of the result ``of`` = ``<name>.<bc>`` of the homogenization (the
    fields of every transport phenomenon are those of the kind "thermal": a potential,
    its gradient and its flux)."""
    key, dot, bc = of.rpartition(".")
    if not dot or not key:
        raise ConfigError(
            f"{section}.of: 'image', 'labels', 'mesh' or a result '<name>.<bc>' of the "
            f"homogenization, got {of!r}"
        )
    if homog is None:
        raise ConfigError(f"{section}.of: {of!r} is a result of the homogenization section")
    if bc not in homog.boundary_conditions:
        raise ConfigError(
            f"{section}.of: {bc!r} is not one of the boundary conditions "
            f"{homog.boundary_conditions}"
        )
    if key in homog.paths:
        if bc not in ("periodic", "kubc", "antipodal"):
            raise ConfigError(
                f"{section}.of: loading paths are followed under periodic, antipodal or kubc"
            )
        if homog.ntfa and not homog.ntfa.get("full_field"):
            raise ConfigError(f"{section}.of: the paths are followed by the NTFA model only")
        return "path", "path"
    if key in homog.loadings:
        return "result", _field_kind(homog.loadings[key].physics)
    if key in PROPERTIES and key in homog.properties:
        return "result", _field_kind(PHYSICS[key])
    names = [p for p in homog.properties if p in PROPERTIES] + [*homog.loadings, *homog.paths]
    raise ConfigError(
        f"{section}.of: {key!r} is none of the properties with fields, loadings and paths "
        f"of the homogenization: {names}"
    )


def _view(section: str, data, homog: HomogenizationSpec | None, *, video: bool) -> ViewSpec:
    """One figure or video of the ``visualization`` section."""
    from morphogen.viz.video import MODES
    from morphogen.viz.workflow import DEFAULT_FIELD, FIELDS, KINDS, NODAL

    if isinstance(data, str):
        data = {"of": data}
    if not isinstance(data, dict) or "of" not in data:
        raise ConfigError(
            f"{section}: a mapping with 'of' (image, labels, mesh, or a result '<name>.<bc>' "
            "of the homogenization)"
        )
    of = str(data["of"])
    if of in ("image", "labels", "mesh"):
        group, physics = of, None
    else:
        group, physics = _result_group(section, of, homog)
    options = {
        "image": {"axis", "phase", "cmap"},
        "labels": {"axis"},
        "mesh": {"color", "axis"},
        "result": {"color", "axis", "magnification", "section", "part", "cmap", "clim"},
        "path": {"color", "axis", "magnification", "section", "part", "cmap", "clim"},
    }[group]
    allowed = {"of", "kind", "formats", "name"} | options
    if video:
        allowed |= {"frames", "mode", "repeat", "fps"} | ({"wave"} if group == "result" else set())
    _check_keys(section, data, allowed)
    kinds = KINDS[group][1 if video else 0]
    kind = str(data.get("kind", kinds[0]))
    if kind not in kinds:
        what = "videos" if video else "figures"
        raise ConfigError(f"{section}.kind: one of {list(kinds)} for the {what} of {of}")
    formats = _list_of(
        f"{section}.formats",
        data.get("formats", "mp4" if video else "png"),
        VIDEO_FORMATS if video else FIGURE_FORMATS,
    )
    if not formats:
        raise ConfigError(f"{section}.formats: give at least one")
    fe = homog is not None and homog.method in ("fe", "xfem")  # fields on a mesh
    vtk = (
        group == "mesh"
        or kind == "surface"
        or (group in ("result", "path") and kind == "field" and fe)
    )
    if vtk and not video:
        vector = [f for f in formats if f not in BITMAP_FORMATS]
        if vector:
            raise ConfigError(
                f"{section}.formats: the 3D views are bitmaps {list(BITMAP_FORMATS)}, not {vector}"
            )
    color = data.get("color")
    if group == "mesh":
        color = str(color or "phase")
        if color not in ("phase", "none"):
            raise ConfigError(f"{section}.color: 'phase' or 'none' (uniform)")
    elif physics is not None:
        color = str(color or DEFAULT_FIELD[physics])
        if color not in FIELDS[physics]:
            raise ConfigError(f"{section}.color: one of {list(FIELDS[physics])}")
        if not fe and color in NODAL and group == "result":
            raise ConfigError(f"{section}.color: {color!r} is on the nodes of finite elements")
    axis = data.get("axis", 2)
    if isinstance(axis, bool) or axis not in (0, 1, 2):
        raise ConfigError(f"{section}.axis: 0, 1 or 2")
    phase = data.get("phase", 1)
    if isinstance(phase, bool) or not isinstance(phase, int) or phase < 0:
        raise ConfigError(f"{section}.phase: a phase number")
    magnification = data.get("magnification")
    if magnification is not None:
        magnification = _number(f"{section}.magnification", magnification, 0.0, 1e12)
    cut = data.get("section")
    if cut is not None:
        if not fe:
            raise ConfigError(
                f"{section}.section: planes cut finite element meshes; the sections of the "
                "voxel images are normal to 'axis'"
            )
        if isinstance(cut, dict):
            _check_keys(f"{section}.section", cut, {"axis", "fraction"}, {"axis"})
            cut = (cut["axis"], cut.get("fraction", 0.5))
        if not isinstance(cut, (list, tuple)) or len(cut) != 2 or cut[0] not in (0, 1, 2):
            raise ConfigError(f"{section}.section: {{axis: 0, 1 or 2, fraction: 0 to 1}}")
        fraction = _float(f"{section}.section.fraction", cut[1])
        if not 0.0 <= fraction <= 1.0:
            raise ConfigError(f"{section}.section.fraction: between 0 and 1")
        cut = (int(cut[0]), fraction)
    part = str(data.get("part", "total"))
    if part not in ("total", "fluctuation"):
        raise ConfigError(f"{section}.part: 'total' or 'fluctuation' (without E x)")
    if part == "fluctuation" and physics == "thermal":
        raise ConfigError(f"{section}.part: the fluctuations of mechanical displacements")
    wave = str(data.get("wave", "ramp"))
    if wave not in ("ramp", "sine"):
        raise ConfigError(f"{section}.wave: 'ramp' (a load growing) or 'sine' (oscillating)")
    frames = data.get("frames")
    if frames is not None:
        frames = _positive_int(f"{section}.frames", frames)
    mode = str(data.get("mode", "once"))
    if mode not in MODES:
        raise ConfigError(f"{section}.mode: one of {list(MODES)}")
    fps = data.get("fps")
    if fps is not None:
        fps = _number(f"{section}.fps", fps, 0.0, 240.0)
    cmap = data.get("cmap")
    if cmap is not None:
        cmap = _colormap(f"{section}.cmap", cmap)
    clim = data.get("clim")
    if clim is not None:
        if not isinstance(clim, (list, tuple)) or len(clim) != 2:
            raise ConfigError(f"{section}.clim: [low, high]")
        clim = tuple(_floats(f"{section}.clim", clim))
        if not clim[0] < clim[1]:
            raise ConfigError(f"{section}.clim: low < high")
    name = data.get("name")
    if name is not None:
        name = str(name)
        if not name or any(c in name for c in '/\\:*?"<>| '):
            raise ConfigError(f"{section}.name: a file name without spaces or separators")
    return ViewSpec(
        of=of,
        group=group,
        kind=kind,
        formats=formats,
        color=color,
        axis=int(axis),
        phase=int(phase),
        magnification=magnification,
        wave=wave,
        section=cut,
        part=part,
        frames=frames,
        mode=mode,
        repeat=_positive_int(f"{section}.repeat", data.get("repeat", 1)),
        fps=fps,
        cmap=cmap,
        clim=clim,
        name=name,
        vtk=vtk,
    )


def _visualization(data, homog: HomogenizationSpec | None) -> VisualizationSpec:
    """The ``visualization`` section: figures and videos of the first realizations."""
    if not isinstance(data, dict):
        raise ConfigError("visualization: a mapping (figures, videos, realizations, cmap...)")
    _check_keys(
        "visualization",
        data,
        {"figures", "videos", "realizations", "cmap", "fps", "size", "dpi", "elevation", "azimuth"},
    )
    camera = {}
    for key in ("elevation", "azimuth"):
        if key in data:
            camera[key] = _number(f"visualization.{key}", data[key], -360.0, 360.0)

    def views(key: str, video: bool) -> list[ViewSpec]:
        items = data.get(key) or []
        items = [items] if isinstance(items, (str, dict)) else items
        if not isinstance(items, list):
            raise ConfigError(f"visualization.{key}: a list of views")
        return [
            _view(f"visualization.{key}[{k}]", v, homog, video=video) for k, v in enumerate(items)
        ]

    figures, videos = views("figures", False), views("videos", True)
    if not figures and not videos:
        raise ConfigError("visualization: give figures or videos")
    files = [(v.label, f) for v in figures + videos for f in v.formats]
    twice = sorted({label for label, f in files if files.count((label, f)) > 1})
    if twice:
        raise ConfigError(f"visualization: views write the same files {twice}; name them ('name')")
    size = data.get("size", [640, 480])
    size = [size, size] if isinstance(size, int) and not isinstance(size, bool) else size
    if (
        not isinstance(size, (list, tuple))
        or len(size) != 2
        or not all(isinstance(n, int) and not isinstance(n, bool) and 16 <= n <= 8192 for n in size)
    ):
        raise ConfigError("visualization.size: [width, height] in pixels (16 to 8192)")
    return VisualizationSpec(
        figures=figures,
        videos=videos,
        realizations=_positive_int("visualization.realizations", data.get("realizations", 1)),
        cmap=_colormap("visualization.cmap", data.get("cmap", "viridis")),
        fps=_number("visualization.fps", data.get("fps", 24), 0.0, 240.0),
        size=(int(size[0]), int(size[1])),
        dpi=_positive_int("visualization.dpi", data.get("dpi", 200)),
        **camera,
    )
