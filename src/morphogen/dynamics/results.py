"""The results of a run of OpenRadioss read back (:func:`read_explicit_run`): the nominal
stress and strain of the morphology over time (the reaction forces of its loaded faces
over the area of the face of its box, the displacement of the driven face over the
length of the box), its energies, the fields of its animations on its mesh (the
displacement, the von Mises stress, the plastic strain, the energy density, the
pressure and the status of each element), and the values that sum a test up
(:func:`summary`: the peak stress, the absorbed energy, the plateau stress and the
densification strain of a crushing, the equilibrium of the faces, the rebound of an
impact, and the measures of a drop: :func:`run_drop`), with the energy that each phase
takes (``part_energies``), the mass of the elements deleted (:func:`deleted_mass`) and the
strains of the specimen layer by layer (:func:`run_layers`).

The forces come from the time history (``th_to_csv``) when its columns name the nodes of
the loaded faces, else from the reaction forces of the animations (``anim_to_vtk``), on
the nodes that the manifest of the run names; :func:`write_frames` writes the fields of
each animation as a ``.vtu`` file of tetrahedra (the bricks split in six) for the 3D views
of morphoGen."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen.homogenization.absorption import energy_absorption
from morphogen.homogenization.crushing import filling_compression

#: The fields of the animations, by the words of their names in the files of anim_to_vtk
#: (lower case), and the words that exclude a name
FIELDS = {
    "displacement": (("disp",), ()),
    "velocity": (("vel",), ("accel",)),
    "reaction": (("reac",), ()),
    "contact": (("cont",), ("contour",)),
    "von_mises": (("vonm", "von_mises", "von mises", "vonmises", "von-mises"), ()),
    "plastic_strain": (("epsp", "plastic"), ()),
    "energy_density": (("ener",), ("hourg",)),
    "pressure": (("pres",), ()),
    "status": (("off", "status", "delet"), ("offset",)),
}
#: The fields of the elements kept in the frames written for the 3D views
CELL_FIELDS = ("von_mises", "plastic_strain", "energy_density", "pressure")
#: The 6 tetrahedra of a hexahedron in VTK's order (along its diagonal 0-6; positive)
KUHN = np.array(
    [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]]
)
#: VTK's types of the solid cells
SOLID_TYPES = (12, 10, 24)
#: The share of the mass deleted from which the reading of a run warns of it
LOST_MASS = 0.01


def _find(arrays: dict, kind: str):
    """The array of a field (:data:`FIELDS`) among those of a file, or None."""
    words, exclude = FIELDS[kind]
    for name, values in arrays.items():
        low = name.lower()
        if any(w in low for w in words) and not any(x in low for x in exclude):
            return values
    if kind == "pressure":
        for name, values in arrays.items():
            if name.strip().lower() == "p":
                return values
    return None


def _ids(arrays: dict, words=("node", "id")):
    """An array of identifiers (integers named like ``NODE_ID``), or None."""
    for name, values in arrays.items():
        low = name.lower().replace(" ", "_")
        values = np.asarray(values)
        if values.ndim == 1 and all(w in low for w in words) and np.all(np.mod(values, 1) == 0):
            return values.astype(np.int64)
    return None


@dataclass
class ExplicitFrame:
    """An animation of a run on the mesh of the run: its time, the displacement and
    reaction force of each node (None when the animation has none), the fields of the
    elements and their status (1 active, 0 deleted), and the displacement of the
    ``striker`` of a drop."""

    time: float
    displacement: np.ndarray | None
    reaction: np.ndarray | None
    cells: dict[str, np.ndarray] = field(default_factory=dict)
    status: np.ndarray | None = None
    striker: np.ndarray | None = None


@dataclass
class ExplicitResult:
    """The results of a run (see the module): its ``manifest``, its ``mesh`` (nodes,
    elements, phases and loaded faces), its ``curves`` (time, displacement, strain,
    forces and nominal stresses of the upper and lower faces), its ``energies``
    (time -> internal, kinetic... when the time history gives them), its ``frames``,
    the ``source`` of its forces and, if the time history tells the parts of several phases
    apart, their energies (``part_energies``: the name of each phase -> its internal,
    kinetic... over the ``time`` of ``energies``)."""

    directory: Path
    manifest: dict
    mesh: dict
    curves: dict[str, np.ndarray]
    energies: dict[str, np.ndarray]
    frames: list[ExplicitFrame]
    source: str
    warnings: list[str] = field(default_factory=list)
    part_energies: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.manifest["name"]


def _times_of(grids: list[dict], titles: list[str], manifest: dict) -> np.ndarray:
    """The times of the animations: those their titles give, else their rank times the
    interval of the animations (the first at 0)."""
    times = []
    for title in titles:
        m = re.search(r"time\s*[=:]?\s*([-+]?\d+\.?\d*(?:[eEdD][-+]?\d+)?)", title, re.I)
        times.append(float(m.group(1).replace("D", "E").replace("d", "e")) if m else None)
    if all(t is not None for t in times) and len(set(times)) == len(times):
        return np.array(times, dtype=float)
    step = float(manifest["end_time"]) / int(manifest["frames"])
    return np.arange(len(grids), dtype=float) * step


def _title(path: Path) -> str:
    with open(path, "rb") as f:
        f.readline()
        return f.readline().decode("latin-1", "replace").strip()


def read_frames(
    directory, manifest: dict, mesh: dict, paths
) -> tuple[list[ExplicitFrame], list[str]]:
    """The animations (legacy VTK files of anim_to_vtk) on the mesh of the run: their
    nodes matched by their identifiers (an array named like NODE_ID), by their order when
    they are as many, else by their positions in the first animation; their elements
    likewise (ELEMENT_ID)."""
    from scipy.spatial import cKDTree

    from morphogen.io.vtk import cells_of_type, read_vtk_grid

    notes: list[str] = []
    paths = list(paths)
    if not paths:
        return [], notes
    nodes = np.asarray(mesh["nodes"], dtype=float)
    n_nodes, n_elements = len(nodes), len(mesh["elements"])
    grids = [read_vtk_grid(p) for p in paths]
    times = _times_of(grids, [_title(Path(p)) for p in paths], manifest)
    first = grids[0]
    ids = _ids(first["point_data"]) if first["point_data"] else None
    own = 1 if manifest.get("striker") else 0  # the node of a striker comes after them
    if ids is not None and ids.max(initial=0) <= n_nodes + own and ids.min(initial=1) >= 1:
        node_index = np.where(ids <= n_nodes, ids - 1, -1)  # the point k is node_index[k]
        striker = np.flatnonzero(ids > n_nodes)
    elif n_nodes <= len(first["points"]) <= n_nodes + own:
        node_index = np.arange(n_nodes)
        striker = np.arange(n_nodes, len(first["points"]))
    else:
        u0 = _find(first["point_data"], "displacement")
        ref = first["points"] - (0.0 if u0 is None else np.asarray(u0, dtype=float))
        distance, node_index = cKDTree(nodes).query(ref)
        far = distance > 1e-6 * float(np.ptp(nodes, axis=0).max())
        if np.any(far):
            notes.append(f"{int(far.sum())} points of the animations are not nodes of the mesh")
            node_index = np.where(far, -1, node_index)
        striker = np.zeros(0, dtype=np.int64)
    cell_index = None
    for cell_type in SOLID_TYPES:
        _, picked = cells_of_type(first, cell_type)
        if len(picked):
            eids = _ids(
                {
                    k: np.asarray(v)[picked]
                    for k, v in first["cell_data"].items()
                    if np.ndim(v) == 1 and len(v) == len(first["types"])
                },
                ("elem",),
            )
            if eids is not None and eids.min(initial=1) >= 1:
                numbers = np.asarray(mesh["numbers"])  # element e has the number numbers[e]
                lookup = np.full(int(max(eids.max(initial=0), numbers.max(initial=0))) + 1, -1)
                lookup[numbers] = np.arange(n_elements)
                cell_index = (picked, lookup[eids])
            elif len(picked) == n_elements:
                numbers = np.asarray(mesh["numbers"])
                cell_index = (picked, np.argsort(numbers))  # the files in the order of the numbers
            else:
                notes.append(
                    f"{len(picked)} solid cells in the animations for {n_elements} elements: "
                    "their fields are left out"
                )
            break
    valid = node_index >= 0

    def on_nodes(values):
        """Values of the points of the files on the nodes of the mesh (0 elsewhere)."""
        if values is None:
            return None
        values = np.asarray(values, dtype=float)
        out = np.zeros((n_nodes, *values.shape[1:]))
        out[node_index[valid]] = values[: len(node_index)][valid]
        return out

    def of_striker(values):
        return None if values is None or not len(striker) else np.asarray(values)[striker[0]]

    frames = []
    for t, grid in zip(times, grids, strict=True):
        point = grid["point_data"]
        u = on_nodes(_find(point, "displacement"))
        if u is None and len(grid["points"]) == len(first["points"]):
            u = on_nodes(grid["points"] - first["points"])
        frame = ExplicitFrame(float(t), u, on_nodes(_find(point, "reaction")),
                              striker=of_striker(_find(point, "displacement")))  # fmt: skip
        if cell_index is not None:
            picked, elements = cell_index
            data = {
                k: np.asarray(v)[picked]
                for k, v in grid["cell_data"].items()
                if np.ndim(v) >= 1 and len(v) == len(grid["types"])
            }
            for kind in (*CELL_FIELDS, "status"):
                values = _find(data, kind)
                if values is None:
                    continue
                values = np.asarray(values, dtype=float)
                if values.ndim > 1:  # a tensor or a vector: its norm
                    values = np.linalg.norm(values, axis=1)
                out = np.full(n_elements, np.nan)
                ok = elements >= 0
                out[elements[ok]] = values[ok]
                if kind == "status":
                    frame.status = np.where(np.isnan(out), 1.0, out)
                else:
                    frame.cells[kind] = out
        frames.append(frame)
    # the elements are all there in the first animation: a status of 0 for all of them then
    # is a file whose 1 stands for the deleted ones
    if frames and frames[0].status is not None and not np.any(frames[0].status):
        for frame in frames:
            if frame.status is not None:
                frame.status = np.where(frame.status > 0, 0.0, 1.0)
    return frames, notes


def _face_forces_th(th: dict, manifest: dict, mesh: dict):
    """The forces of the loaded faces along the drive from the time history, when its
    columns name the nodes (``L<id>``, ``U<id>``, or their identifiers): (lower, upper),
    or None."""
    letter = "XYZ"[int(manifest["driven"])]
    lower_ids = set((np.asarray(mesh["lower_nodes"]) + 1).tolist())
    upper_ids = set((np.asarray(mesh["upper_nodes"]) + 1).tolist())
    sums = {"lower": None, "upper": None}
    counts = {"lower": 0, "upper": 0}
    for name, values in th.items():
        up = name.upper()
        if f"REAC{letter}" not in up:
            continue
        m = re.search(r"(?<![A-Z0-9])([LU])(\d+)(?![0-9])", up)
        if m:
            face = "lower" if m.group(1) == "L" else "upper"
        else:
            numbers = {int(x) for x in re.findall(r"\d+", up)}
            if numbers & lower_ids and not numbers & upper_ids:
                face = "lower"
            elif numbers & upper_ids and not numbers & lower_ids:
                face = "upper"
            else:
                continue
        sums[face] = values.copy() if sums[face] is None else sums[face] + values
        counts[face] += 1
    expected = {"lower": len(lower_ids), "upper": len(upper_ids)}
    if any(counts[f] != expected[f] for f in counts):
        return None
    return sums["lower"], sums["upper"]


def _striker_curves(th: dict, frames: list, manifest: dict, mesh: dict, notes: list):
    """The curves of a drop and their source: the stroke and the speed of the striker (its
    node ``S<id>`` in the time history), the force that the specimen passes on (the reactions
    of its lower face) and that on the striker, from its acceleration; from the animations
    when the time history has not these columns."""
    letter = "XYZ"[int(manifest["axis"])]
    spec = manifest["striker"]
    axis, node = int(manifest["axis"]), int(spec["node"])
    lower_ids = set((np.asarray(mesh["lower_nodes"]) + 1).tolist())
    columns: dict[str, np.ndarray] = {}
    lower, count = None, 0
    for name, values in (th or {}).items():
        up = name.upper()
        numbers = {int(x) for x in re.findall(r"\d+", up)}
        tokens = re.split(r"[^A-Z0-9]+", up)
        if node in numbers:
            for token, kind in ((f"D{letter}", "stroke"), (f"V{letter}", "speed")):
                if token in tokens:
                    columns[kind] = -np.asarray(values, dtype=float)
        elif f"REAC{letter}" in up and numbers & lower_ids:
            lower, count = (values.copy() if lower is None else lower + values), count + 1
    source = "time history"
    if "stroke" in columns and lower is not None and count == len(lower_ids):
        times = np.asarray(th["time"], dtype=float)
    elif frames and frames[0].reaction is not None and frames[0].striker is not None:
        source = "animations"
        times = np.array([f.time for f in frames])
        columns = {"stroke": -np.array([f.striker[axis] for f in frames])}
        lower = np.array([f.reaction[mesh["lower_nodes"], axis].sum() for f in frames])
    else:
        notes.append("no motion of the striker nor reactions of the lower face: neither the "
                     "time history nor the animations give them")  # fmt: skip
        return {}, "none"
    stroke = columns["stroke"]
    speed = columns.get("speed")
    if speed is None:
        speed = np.gradient(stroke, times) if len(times) > 1 else np.zeros_like(stroke)
    slowing = np.gradient(speed, times) if len(times) > 1 else np.zeros_like(speed)
    area, length = float(manifest["area"]), float(manifest["lengths"][axis])
    curves = {
        "time": times,
        "displacement": -stroke,
        "strain": stroke / length,
        "speed": speed,
        "force_upper": float(spec["mass"]) * (float(spec["gravity"]) - slowing),
        "force_lower": np.asarray(lower, dtype=float),
    }
    curves["stress_upper"] = curves["force_upper"] / area
    curves["stress_lower"] = curves["force_lower"] / area
    return curves, source


def run_drop(result: ExplicitResult, *, over: float = 1e-3):
    """The drop of a run as a :class:`~morphogen.dynamics.drop.DropResult`: the force that the
    specimen passes on to its support, the stroke and the speed of the striker, until the
    contact ends (the striker going up, its force below ``over`` of the largest one from
    there on) or the run does."""
    from morphogen.dynamics.drop import DropResult, Striker

    spec = result.manifest.get("striker")
    if not spec:
        raise ValueError("run_drop: a run whose loading is a drop")
    c = result.curves
    if "speed" not in c:
        raise ValueError("run_drop: no curves of the striker")
    striker = Striker(spec["mass"], spec["velocity"], spec["gravity"])
    held = np.abs(c["force_upper"]) > over * float(np.max(np.abs(c["force_upper"])))
    last = int(np.flatnonzero(held)[-1]) + 1 if held.any() else len(held)
    left = last < len(held) and float(c["speed"][last]) < 0.0
    keep = slice(0, last + 1 if left else len(held))
    return DropResult(
        striker,
        c["time"][keep],
        c["force_lower"][keep],
        -c["displacement"][keep],
        c["speed"][keep],
        rebounds=left,
        response=result,
        info={"model": "OpenRadioss", "source": result.source},
    )


#: The columns of the energies and momenta of the time history
_ENERGIES = {
    "IE": "internal",
    "KE": "kinetic",
    "HE": "hourglass",
    "XMOM": "momentum_x",
    "YMOM": "momentum_y",
    "ZMOM": "momentum_z",
}


def _tokens(name: str) -> list[str]:
    return re.split(r"[^A-Z0-9]+", name.upper())


def _energies_th(th: dict) -> dict[str, np.ndarray]:
    """The energies and momenta of the time history (its columns IE, KE, HE, XMOM...,
    summed over the parts; the global ones alone when it has them)."""
    columns: dict[str, list[tuple[bool, np.ndarray]]] = {}
    for name, values in th.items():
        tokens = _tokens(name)
        for token, kind in _ENERGIES.items():
            if token in tokens:
                columns.setdefault(kind, []).append(
                    ("GLOBAL" in tokens or "GLOB" in tokens, values)
                )
    out = {}
    for kind, found in columns.items():
        chosen = [v for g, v in found if g] or [v for _, v in found]
        out[kind] = np.sum(chosen, axis=0)
    if out:
        out["time"] = th["time"]
    return out


def phase_labels(manifest: dict) -> dict[int, str]:
    """The name of each phase of a run: that given when it was written, else ``phase q``."""
    names = {int(q): str(v) for q, v in (manifest.get("phase_names") or {}).items()}
    return {int(q): names.get(int(q), f"phase {q}") for q in manifest["parts"]}


def _part_energies_th(th: dict, manifest: dict) -> dict[str, dict[str, np.ndarray]]:
    """The energies of each part of a run of several phases, by the name of its phase: the
    columns that name one part alone, by its title (``phase q``, or the name of the phase)
    or by its number; empty unless every part has the same columns, each once."""
    parts = {int(q): int(k) for q, k in manifest["parts"].items()}
    if len(parts) < 2:
        return {}
    labels = phase_labels(manifest)
    found: dict[int, dict[str, np.ndarray]] = {q: {} for q in parts}
    for name, values in th.items():
        tokens = _tokens(name)
        kinds = [kind for token, kind in _ENERGIES.items() if token in tokens]
        if len(kinds) != 1 or "GLOBAL" in tokens or "GLOB" in tokens or "NODE" in tokens:
            continue
        padded = " " + " ".join(tokens) + " "
        named = [q for q in parts if f" PHASE {q} " in padded]
        if not named:
            own = {q: " ".join(t for t in _tokens(labels[q]) if t) for q in parts}
            named = [q for q, label in own.items() if label and f" {label} " in padded]
        if not named:
            named = [q for q, k in parts.items() if str(k) in tokens]
        if len(named) != 1 or kinds[0] in found[named[0]]:
            return {}
        found[named[0]][kinds[0]] = values
    first = set(next(iter(found.values())))
    if not first or any(set(columns) != first for columns in found.values()):
        return {}
    return {labels[q]: columns for q, columns in found.items()}


def element_masses(result: ExplicitResult) -> np.ndarray:
    """The mass of each element of the mesh of a run, from its volume and the density of its
    phase."""
    nodes = np.asarray(result.mesh["nodes"], dtype=float)
    elements = np.asarray(result.mesh["elements"], dtype=np.int64)
    tets, owner = display_cells(elements)
    x = nodes[tets[:, :4]]
    volume = np.abs(np.linalg.det(x[:, 1:] - x[:, :1])) / 6.0
    phase = np.asarray(result.mesh["phase"])
    density = np.zeros(int(phase.max(initial=0)) + 1)
    for q, material in result.manifest["materials"].items():
        density[int(q)] = float(material["density"])
    return np.bincount(owner, weights=volume, minlength=len(elements)) * density[phase]


def deleted_mass(result: ExplicitResult) -> np.ndarray | None:
    """The share of the mass of the specimen that its deleted elements held at each
    animation (None when the animations do not give the status of the elements)."""
    if not result.frames or any(f.status is None for f in result.frames):
        return None
    mass = element_masses(result)
    return np.array([mass[f.status <= 0].sum() for f in result.frames]) / mass.sum()


def run_layers(result: ExplicitResult, layers=5, *, band: float = 0.25):
    """The strains of a crushed specimen layer by layer over the animations of a run
    (:func:`~morphogen.homogenization.layer_strains.layer_strains`): ``layers`` across the axis of
    the loading, their number or the positions of their faces. The nodes weigh their shares of the
    mass of the elements that are still active; the states are the animations that give the
    displacements."""
    from morphogen.homogenization.layer_strains import layer_strains

    frames = [f for f in result.frames if f.displacement is not None]
    if not frames:
        raise ValueError("layers of a run: no animation with the displacements of its nodes")
    nodes = np.asarray(result.mesh["nodes"], dtype=float)
    elements = np.asarray(result.mesh["elements"], dtype=np.int64)
    mass = element_masses(result) / elements.shape[1]
    weights = []
    for frame in frames:
        here = mass if frame.status is None else np.where(frame.status > 0, mass, 0.0)
        share = np.repeat(here, elements.shape[1])
        weights.append(np.bincount(elements.ravel(), weights=share, minlength=len(nodes)))
    return layer_strains(nodes, [f.displacement for f in frames], layers=layers,
                         axis=int(result.manifest["axis"]), weights=weights, band=band)  # fmt: skip


def _room_for_the_solid(result: ExplicitResult) -> list[str]:
    """The warnings of a crush that has lost a part of the solid, or gone beyond the
    compression where the solid fills the box."""
    m = result.manifest
    notes = []
    lost = deleted_mass(result)
    if lost is not None and lost[-1] > LOST_MASS:
        notes.append(
            f"{100 * lost[-1]:.1f} % of the mass is in deleted elements at the end: the crushed "
            "specimen has less solid to compact than the real one"
        )
    strain = result.curves.get("strain")
    if m["loading"]["kind"] in ("compression", "drop") and strain is not None and len(strain):
        room = filling_compression(min(m["solid_volume"] / m["volume"], 1.0))
        if float(np.max(strain)) > room:
            notes.append(
                f"the compression {float(np.max(strain)):.3g} is beyond {room:.3g}, where the "
                "solid fills its box: it has spread out of it, or a part of it is lost"
            )
    return notes


def read_explicit_run(directory) -> ExplicitResult:
    """The results of a run of OpenRadioss in ``directory`` (see the module), from its
    manifest and mesh (:func:`morphogen.io.write_radioss`), its animations converted to
    VTK and its time history converted to CSV (:func:`morphogen.dynamics.convert_outputs`)."""
    from morphogen.io.radioss import read_manifest, read_radioss_th

    directory = Path(directory)
    manifest = read_manifest(directory)
    name = manifest["name"]
    with np.load(directory / f"{name}_mesh.npz") as data:
        mesh = {k: data[k] for k in data.files}
    notes: list[str] = []
    vtk = sorted(directory.glob(f"{name}A*.vtk"), key=lambda p: p.name)
    frames, more = read_frames(directory, manifest, mesh, vtk)
    notes += more
    th, energies, by_part = {}, {}, {}
    csvs = sorted(directory.glob(f"{name}T01*.csv"))
    if csvs:
        try:
            th = read_radioss_th(csvs[0])
            energies = _energies_th(th)
            by_part = _part_energies_th(th, manifest)
        except ValueError as exc:
            notes.append(f"time history not read: {exc}")
    lengths = np.asarray(manifest["lengths"], dtype=float)
    axis, drive, sign = int(manifest["axis"]), int(manifest["driven"]), float(manifest["sign"])
    area = float(manifest["area"])
    from morphogen.dynamics.model import ExplicitLoading

    loading = ExplicitLoading.from_config(manifest["loading"])
    curves: dict[str, np.ndarray] = {}
    source = "none"
    walled = loading.kind in ("impact", "drop")
    forces = _face_forces_th(th, manifest, mesh) if th and not walled else None
    if loading.kind == "drop":
        curves, source = _striker_curves(th, frames, manifest, mesh, notes)
        times, lower, upper = None, None, None
    elif forces is not None:
        times = np.asarray(th["time"], dtype=float)
        lower, upper = forces
        source = "time history"
    elif frames and not walled and frames[0].reaction is not None:
        times = np.array([f.time for f in frames])
        upper = np.array([f.reaction[mesh["upper_nodes"], drive].sum() for f in frames])
        lower = np.array([f.reaction[mesh["lower_nodes"], drive].sum() for f in frames])
        source = "animations"
    else:
        times, lower, upper = None, None, None
    if times is not None:
        u = loading.displacement(times, lengths)
        curves = {
            "time": times,
            "displacement": u,
            "strain": sign * u / lengths[axis],
            "force_upper": sign * upper,
            "force_lower": -sign * lower,
        }
        curves["stress_upper"] = curves["force_upper"] / area
        curves["stress_lower"] = curves["force_lower"] / area
    elif loading.kind == "impact" and energies.get(f"momentum_{'xyz'[axis]}") is not None:
        t = np.asarray(energies["time"], dtype=float)
        p = np.asarray(energies[f"momentum_{'xyz'[axis]}"], dtype=float)
        force = -sign * np.gradient(p, t) if len(t) > 1 else np.zeros_like(p)
        curves = {"time": t, "momentum": p, "force_wall": force, "stress_wall": force / area}
        source = "momentum"
    if not curves and not walled:
        notes.append(
            "no forces of the faces: neither the time history nor the animations give "
            "them (are anim_to_vtk and th_to_csv in the installation?)"
        )
    result = ExplicitResult(
        directory, manifest, mesh, curves, energies, frames, source, notes, by_part
    )
    notes += _room_for_the_solid(result)
    return result


# -- summary -------------------------------------------------------------------------------


def _integral(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The cumulative integral of y dx (trapezoids), from 0."""
    out = np.zeros_like(np.asarray(y, dtype=float))
    if len(x) > 1:
        out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


def summary(result: ExplicitResult) -> dict:
    """The values that sum a run up, in the units of the run: the final and peak nominal
    stresses and strains, the energy absorbed per unit volume of the box (the integral of
    the nominal stress over the nominal strain) and per unit mass, the mean gap between
    the stresses of the two faces over the second half of the run (the equilibrium of a
    quasi-static test: small when the waves have settled), the plateau stress and the
    densification strain of a crushing, and whether the run has reached it
    (:func:`~morphogen.homogenization.absorption.energy_absorption`); for an impact, the
    peak force on the wall and the kinetic energies; for a drop, the measures of
    :meth:`~morphogen.dynamics.drop.DropResult.summary` (those of the force on the support);
    the energies at the end when the time history gives them, and the share of the internal
    energy that each phase of a run of several takes; the compression at which the solid
    fills the box of the specimen, and the share of its mass that is in deleted elements; the
    size of the run."""
    m = result.manifest
    out: dict = {
        "loading": m["loading"]["kind"],
        "elements": m["n_elements"],
        "nodes": m["n_nodes"],
        "end time": m["end_time"],
        "stable time step (estimate)": m["critical_time_step"],
        "cycles (estimate)": round(m["cycles"]),
        "mass": m["mass"],
        "solid fraction": m["solid_volume"] / m["volume"],
    }
    c = result.curves
    if m.get("striker"):
        if "speed" in c and len(c["time"]) > 1:
            out.update(run_drop(result).summary())
    elif "stress_upper" in c and len(c["time"]) > 1:
        strain, stress = np.asarray(c["strain"]), np.asarray(c["stress_upper"])
        lower = np.asarray(c["stress_lower"])
        k = int(np.argmax(stress))
        work = _integral(stress, strain)
        out.update(
            {
                "final strain": float(strain[-1]),
                "final stress": float(stress[-1]),
                "peak stress": float(stress[k]),
                "strain at the peak": float(strain[k]),
                "absorbed energy per volume": float(work[-1]),
                "absorbed energy per mass": float(work[-1] * m["volume"] / m["mass"]),
            }
        )
        half = strain >= 0.5 * strain[-1]
        scale = np.maximum(np.abs(stress[half]), 1e-12 * max(np.max(np.abs(stress)), 1e-300))
        out["face stress gap (second half)"] = float(
            np.mean(np.abs(stress[half] - lower[half]) / scale)
        )
        if m["loading"]["kind"] == "compression":
            absorbed = energy_absorption(strain, stress)
            if absorbed.plateau_stress is not None:
                out["plateau stress (20-40 %)"] = absorbed.plateau_stress
            out["densification reached"] = absorbed.densification_strain is not None
            if absorbed.densification_strain is not None:
                out["densification strain"] = absorbed.densification_strain
    elif "force_wall" in c and len(c["time"]) > 1:
        out["peak force on the wall"] = float(np.max(c["force_wall"]))
    e = result.energies
    for kind in ("internal", "kinetic", "hourglass"):
        if kind in e and len(e[kind]):
            out[f"{kind} energy at the end"] = float(e[kind][-1])
    taken = {q: float(v["internal"][-1]) for q, v in result.part_energies.items()
             if "internal" in v}  # fmt: skip
    if sum(taken.values()) > 0:
        for label, value in taken.items():
            out[f"share of the internal energy: {label}"] = value / sum(taken.values())
    if m["loading"]["kind"] in ("compression", "drop"):
        out["compression that fills the box"] = filling_compression(min(out["solid fraction"], 1.0))
    lost = deleted_mass(result)
    if lost is not None:
        out["share of the mass deleted"] = float(lost[-1])
    if m["loading"]["kind"] == "impact" and "kinetic" in e and len(e["kinetic"]) > 1:
        k0, k1 = float(e["kinetic"][0]), float(e["kinetic"][-1])
        out["initial kinetic energy"] = k0
        if k0 > 0:
            out["kinetic energy kept"] = k1 / k0
            out["rebound speed / impact speed"] = float(np.sqrt(max(k1, 0.0) / k0))
    return out


# -- frames for the 3D views ---------------------------------------------------------------


def display_cells(elements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The tetrahedra that draw a mesh (its tetrahedra, or six per brick) and the element
    of each."""
    elements = np.asarray(elements, dtype=np.int64)
    if elements.shape[1] != 8:
        return elements, np.arange(len(elements))
    tets = elements[:, KUHN].reshape(-1, 4)
    return tets, np.repeat(np.arange(len(elements)), len(KUHN))


def write_frames(result: ExplicitResult, folder, *, prefix: str = "frame") -> list[Path]:
    """Write each animation of a run as ``<prefix>_0001.vtu``... in ``folder``: the
    elements still active (the bricks split in six tetrahedra), their phase and fields,
    the displacement of the nodes, the box (morphoGen's 3D views draw the last one)."""
    from morphogen.io.vtk import write_vtu

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    mesh = result.mesh
    nodes = np.asarray(mesh["nodes"], dtype=float)
    tets, owner = display_cells(mesh["elements"])
    cell_type = 10 if tets.shape[1] == 4 else 24
    box = {
        "box_lower": np.asarray(result.manifest["lower"], dtype=float),
        "box_upper": np.asarray(result.manifest["upper"], dtype=float),
    }
    written = []
    for k, frame in enumerate(result.frames, start=1):
        keep = np.ones(len(tets), dtype=bool)
        if frame.status is not None:
            keep = frame.status[owner] > 0
        if not keep.any():
            continue
        data = {"phase": np.asarray(mesh["phase"])[owner][keep].astype(np.int32)}
        for kind, values in frame.cells.items():
            data[kind] = np.nan_to_num(values[owner][keep])
        point = {}
        if frame.displacement is not None:
            point["displacement"] = frame.displacement
        path = folder / f"{prefix}_{k:04d}.vtu"
        write_vtu(
            path,
            nodes,
            tets[keep],
            cell_type,
            data,
            point_data=point,
            field_data={**box, "time": np.array([frame.time])},
        )
        written.append(path)
    return written


def frames_mesh(result: ExplicitResult):
    """The mesh of the frames as a :class:`~morphogen.mesh.tetra.TetMesh` (the bricks
    split in six), for the videos of :mod:`morphogen.viz.video`."""
    from morphogen.mesh.tetra import TetMesh

    tets, owner = display_cells(result.mesh["elements"])
    m = result.manifest
    return TetMesh(
        np.asarray(result.mesh["nodes"], dtype=float),
        tets,
        np.asarray(result.mesh["phase"])[owner],
        m["lower"],
        m["upper"],
    ), owner


def write_tables(result: ExplicitResult, folder) -> list[Path]:
    """The curves and energies of a run as ``curves.csv`` and ``energies.csv``."""
    from morphogen.io.tables import write_table

    folder = Path(folder)
    return [
        write_table(
            folder / f"{name}.csv", {k: np.asarray(v, dtype=float) for k, v in columns.items()}
        )
        for name, columns in (("curves", result.curves), ("energies", result.energies))
        if columns
    ]
