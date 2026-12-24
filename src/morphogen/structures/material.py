"""The homogenized behaviour of an architecture in a part: the effective stiffness of the
periodic cell of a model of morphoGen at its relative density, or a stiffness given, the
axes of the cell turned in the part, the stresses of the solid of the cell under a
macroscopic strain, and its thermal properties: the effective conductivity, thermal
expansion and heat capacity, for the conduction of heat in the part
(:mod:`morphogen.structures.thermal`) and its thermal stresses.

**The cell** (:func:`effective_material`). The model is generated on one periodic cell
(its ``cell_size``, or the size given), its volume fraction set to the relative density
asked for, and homogenized under periodic conditions: by the FFT solver on its voxels
(``method="fft"``) or by finite elements on its conforming mesh (``"fe"``), the phase 1
of the base material (``solid``) and the phase 0 a void, or the materials of all the
phases given. The six unit strains give the stiffness ``C`` in the axes of the cell
(Voigt order 11, 22, 33, 23, 31, 12, engineering shear strains), and the stresses of
their solutions at every point of the solid are kept (:class:`CellFields`).

**Its axes in the part** (:func:`rotation_matrix`): the rotation ``g`` takes the
components in the axes of the part to those in the axes of the cell (``cell = g @
part``, the convention of the crystals of :mod:`morphogen.orientations`), and the
stiffness in the axes of the part is ``C_ijkl = g_pi g_qj g_rk g_sl C'_pqrs``.

**Local stresses.** The cell is linear: under a macroscopic strain ``E`` (its components
``E_J`` in the axes of the cell, engineering shears) the stress at a point of the solid is
``σ(x) = Σ_J E_J σ_J(x)``, ``σ_J`` the stress of the unit strain ``J``: the cell solved
under the strain of a point of the part, without another solution
(:meth:`EffectiveMaterial.local`).

**Thermal properties** (``thermal=True``). The same cell solved for heat: the effective
conductivity ``K`` from three unit gradients of temperature under periodic conditions
(:func:`~morphogen.homogenization.apparent.conductivity_tensor`), the effective thermal
expansion ``A``, the macroscopic strain of a unit change of temperature under zero
macroscopic stress (:func:`~morphogen.homogenization.apparent.thermal_expansion`), and
the heat capacity per unit volume ``ρc``, the mean of those of the phases weighted by
their volume fractions (exact: the heat that a uniform change of temperature stores). A
cell of one solid and a void expands as its solid does: its pores open with it. ``K`` and
``A`` turn as second-order tensors, ``K = gᵀ K' g`` in the axes of the part.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from morphogen._utils import as_name, as_number, as_numbers, as_tensor, as_triplet, by_phase

#: The methods of homogenization of the cell
METHODS = ("fft", "fe")
#: The voxels of the cell along its longest edge, by default
VOXELS = 48


def von_mises(stress) -> np.ndarray:
    """The von Mises stress of stresses in Voigt order (11, 22, 33, 23, 31, 12; the last
    axis)."""
    s = np.asarray(stress, dtype=float)
    d = (s[..., 0] - s[..., 1]) ** 2 + (s[..., 1] - s[..., 2]) ** 2 + (s[..., 2] - s[..., 0]) ** 2
    shear = s[..., 3] ** 2 + s[..., 4] ** 2 + s[..., 5] ** 2
    return np.sqrt(0.5 * d + 3.0 * shear)


def rotation_matrix(spec=None) -> np.ndarray:
    """The rotation ``g`` of the axes of a cell in a part (``cell = g @ part``): None (the
    axes of the part), a 3 x 3 matrix whose rows are the axes of the cell in the axes of
    the part, or a mapping: ``euler`` (Bunge angles in degrees, :func:`morphogen.
    orientations.euler_to_matrix`), ``axis`` and ``angle`` (the cell turned by ``angle``
    degrees about ``axis``, counterclockwise seen from its tip), or ``axes`` (the first
    two axes of the cell in the axes of the part, or the three; orthonormalized)."""
    from morphogen.orientations import euler_to_matrix

    if spec is None:
        return np.eye(3)
    if isinstance(spec, dict):
        keys = set(spec)
        if keys == {"euler"}:
            angles = as_numbers(spec["euler"], "rotation.euler")
            if angles.size != 3:
                raise ValueError("rotation.euler: the three angles phi1, Phi and phi2")
            return euler_to_matrix(angles)[0]
        if keys == {"axis", "angle"}:
            axis = as_numbers(spec["axis"], "rotation.axis")
            if axis.shape != (3,) or not np.linalg.norm(axis) > 0:
                raise ValueError("rotation.axis: a nonzero vector of three components")
            k = axis / np.linalg.norm(axis)
            t = np.radians(as_number(spec["angle"], "rotation.angle"))
            cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
            turn = np.eye(3) + np.sin(t) * cross + (1.0 - np.cos(t)) * cross @ cross
            return turn.T  # the axes of the cell (the columns of turn) as rows
        if keys == {"axes"}:
            rows = as_numbers(spec["axes"], "rotation.axes")
            if rows.shape not in ((2, 3), (3, 3)):
                raise ValueError("rotation.axes: two or three vectors of three components")
            a = rows[0] / np.linalg.norm(rows[0])
            b = rows[1] - (rows[1] @ a) * a
            if not np.linalg.norm(b) > 1e-9 * np.linalg.norm(rows[1]):
                raise ValueError("rotation.axes: the second axis along the first")
            b /= np.linalg.norm(b)
            c = np.cross(a, b)
            if rows.shape[0] == 3 and rows[2] @ c < 0:
                raise ValueError("rotation.axes: a left-handed triad")
            return np.stack([a, b, c])
        raise ValueError(
            "rotation: a 3 x 3 matrix, or a mapping of euler, of axis and angle, or of axes, "
            f"got {spec!r}"
        )
    g = as_numbers(spec, "rotation")
    if g.shape != (3, 3) or not np.allclose(g @ g.T, np.eye(3), atol=1e-8):
        raise ValueError("rotation: an orthogonal 3 x 3 matrix (the axes of the cell as rows)")
    if np.linalg.det(g) < 0:
        raise ValueError("rotation: a proper rotation (determinant 1)")
    return g


def turned_stiffness(stiffness, g) -> np.ndarray:
    """A stiffness of the axes of a cell (Voigt, engineering shears) in the axes of the
    part, ``cell = g @ part``."""
    from morphogen.homogenization.materials import tensor4_to_voigt, voigt_to_tensor4

    c = np.einsum("pi,qj,rk,sl,pqrs->ijkl", g, g, g, g, voigt_to_tensor4(stiffness),
                  optimize=True)  # fmt: skip
    out = tensor4_to_voigt(c)
    return 0.5 * (out + out.T)


def cell_strains(strains, g) -> np.ndarray:
    """Strains of the axes of the part (Voigt, engineering shears; n x 6) in the axes of
    the cell: ``ε' = g ε gᵀ``."""
    e = np.atleast_2d(np.asarray(strains, dtype=float))
    half = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
    from morphogen.homogenization.elements import VOIGT

    t = np.zeros((len(e), 3, 3))
    for k, (a, b) in enumerate(VOIGT):
        t[:, a, b] = t[:, b, a] = e[:, k] * half[k]
    turned = np.einsum("pi,nij,qj->npq", g, t, g)
    return np.stack([turned[:, a, b] / half[k] for k, (a, b) in enumerate(VOIGT)], axis=1)


def _second_order(value, name: str, *, positive: bool) -> np.ndarray | None:
    """A symmetric second-order tensor (3 x 3) of one value (isotropic), three (its
    principal values along the axes) or nine; None stays None."""
    if value is None:
        return None
    t = as_tensor(value, name, sign="positive definite" if positive else None)
    return 0.5 * (t + t.T)


@dataclass
class CellFields:
    """The stresses of the six unit strains at the points of the solid of a periodic cell
    (``stresses``: 6 x n x 6, Voigt order, the unit strains with engineering shears), the
    volume of each point (``weights``), the method that solved them, and the stresses of a
    unit change of temperature under zero macroscopic stress (``thermal``: n x 6, zero in a
    cell of one solid, whose pores open freely; None when not solved)."""

    stresses: np.ndarray
    weights: np.ndarray
    method: str = "fft"
    thermal: np.ndarray | None = None

    def stress(self, strain, change: float = 0.0) -> np.ndarray:
        """The stresses (n x 6) of a macroscopic strain of the axes of the cell, less the
        thermal strain of the cell (``E - A ΔT``), and a ``change`` of temperature."""
        e = np.asarray(strain, dtype=float).reshape(6)
        out = np.einsum("j,jnk->nk", e, self.stresses, optimize=True)
        if change and self.thermal is not None:
            out = out + float(change) * np.asarray(self.thermal, dtype=float)
        return out

    def peaks(self, strains, changes=None) -> dict[str, np.ndarray]:
        """The largest, the 99th percentile (by volume) and the mean of the von Mises
        stress over the solid under each strain of the axes of the cell (m x 6; less the
        thermal strain of the cell) and change of temperature (``changes``: m, none by
        default)."""
        e = np.atleast_2d(np.asarray(strains, dtype=float))
        dt = np.zeros(len(e)) if changes is None else np.asarray(changes, dtype=float).ravel()
        out = {"peak": [], "p99": [], "mean": []}
        w = np.asarray(self.weights, dtype=float)
        total = float(w.sum())
        order_cache = None
        for row, change in zip(e, dt, strict=True):
            vm = von_mises(self.stress(row, change))
            order_cache = np.argsort(vm)
            cumulative = np.cumsum(w[order_cache])
            k = int(np.searchsorted(cumulative, 0.99 * total))
            out["peak"].append(float(vm.max()))
            out["p99"].append(float(vm[order_cache[min(k, len(vm) - 1)]]))
            out["mean"].append(float((vm * w).sum() / total))
        return {k: np.asarray(v) for k, v in out.items()}


@dataclass
class EffectiveMaterial:
    """The homogenized behaviour of an architecture (see the module): the stiffness in the
    axes of the cell (``stiffness``: 6 x 6, Voigt order 11, 22, 33, 23, 31, 12 with
    engineering shear strains), the rotation of these axes in the part (``rotation``:
    ``cell = g @ part``), the effective ``density`` (the relative density times that of the
    base material), the ``relative_density`` of the cell (its solid volume fraction), the
    base material (``solid``), the configuration of the model (``model``), the stresses of
    the unit strains in the solid of the cell (``cell``: :class:`CellFields`, for the
    local stresses), the ``method`` that gave the stiffness, and the thermal properties in
    the axes of the cell: the ``expansion`` (3 x 3, the strain of a unit change of
    temperature), the ``conductivity`` (3 x 3) and the heat ``capacity`` per unit volume
    (``ρc``); each one value (isotropic), three (principal, along the axes of the cell) or
    a tensor, None when not known."""

    stiffness: np.ndarray
    rotation: np.ndarray = dataclasses.field(default_factory=lambda: np.eye(3))
    density: float | None = None
    relative_density: float | None = None
    solid: object | None = None
    model: dict | None = None
    cell: CellFields | None = None
    method: str = "given"
    name: str = "architecture"
    expansion: np.ndarray | None = None
    conductivity: np.ndarray | None = None
    capacity: float | None = None

    def __post_init__(self):
        c = as_numbers(self.stiffness, "stiffness")
        if c.shape != (6, 6) or not np.all(np.isfinite(c)):
            raise ValueError("stiffness: a finite 6 x 6 matrix (Voigt order)")
        scale = float(np.abs(c).max())
        if not np.allclose(c, c.T, rtol=1e-8, atol=1e-10 * scale):
            raise ValueError("stiffness: a symmetric matrix")
        c = 0.5 * (c + c.T)
        if np.linalg.eigvalsh(c).min() <= 1e-12 * scale:
            raise ValueError("stiffness: a positive definite matrix (a stable material)")
        self.stiffness = c
        self.rotation = rotation_matrix(self.rotation)
        if self.density is not None:
            self.density = as_number(self.density, "density")
            if not self.density >= 0.0:
                raise ValueError("density: non-negative")
        self.expansion = _second_order(self.expansion, "expansion", positive=False)
        self.conductivity = _second_order(self.conductivity, "conductivity", positive=True)
        if self.capacity is not None:
            self.capacity = as_number(self.capacity, "capacity")
            if not (math.isfinite(self.capacity) and self.capacity > 0.0):
                raise ValueError("capacity: the heat capacity per unit volume, positive")

    @classmethod
    def isotropic(cls, young: float, poisson: float, *, density: float | None = None,
                  expansion: float | None = None, conductivity: float | None = None,
                  capacity: float | None = None,
                  name: str = "isotropic") -> EffectiveMaterial:  # fmt: skip
        """A homogeneous isotropic material, with its thermal ``expansion`` (the strain of
        a unit change of temperature), ``conductivity`` and heat ``capacity`` per unit
        volume when they are given."""
        from morphogen.homogenization.materials import isotropic_matrix, lame

        if not young > 0 or not -1.0 < poisson < 0.5:
            raise ValueError("young: positive; poisson: in (-1, 0.5)")
        return cls(isotropic_matrix(*lame(young, poisson)), density=density, name=name,
                   expansion=expansion, conductivity=conductivity,
                   capacity=capacity)  # fmt: skip

    @classmethod
    def from_material(cls, material, *, rotation=None, capacity: float | None = None,
                      name: str = "material"):  # fmt: skip
        """A :class:`~morphogen.homogenization.Material` of morphoGen (isotropic, or a
        crystal whose axes the rotation turns), with its thermal expansion and
        conductivity when it has them, and the heat ``capacity`` per unit volume given
        (a material of morphoGen has none)."""
        expansion = material.expansion_tensor() if material.expands else None
        conductivity = np.asarray(material.matrix("thermal"), dtype=float) \
            if material.thermal else None  # fmt: skip
        return cls(np.asarray(material.matrix("elastic"), dtype=float), rotation=rotation,
                   density=material.density, solid=material, name=name,
                   expansion=expansion, conductivity=conductivity,
                   capacity=capacity)  # fmt: skip

    @property
    def part_stiffness(self) -> np.ndarray:
        """The stiffness in the axes of the part."""
        return turned_stiffness(self.stiffness, self.rotation)

    @property
    def part_expansion(self) -> np.ndarray | None:
        """The thermal expansion in the axes of the part (3 x 3), ``gᵀ A g``."""
        if self.expansion is None:
            return None
        a = self.rotation.T @ self.expansion @ self.rotation
        return 0.5 * (a + a.T)

    @property
    def part_conductivity(self) -> np.ndarray | None:
        """The conductivity in the axes of the part (3 x 3), ``gᵀ K g``."""
        if self.conductivity is None:
            return None
        k = self.rotation.T @ self.conductivity @ self.rotation
        return 0.5 * (k + k.T)

    @property
    def thermal_strain(self) -> np.ndarray:
        """The strain of a unit change of temperature in the axes of the part, in Voigt
        order with engineering shears (zero without an expansion)."""
        from morphogen.homogenization.elements import tensor_to_voigt

        a = self.part_expansion
        return np.zeros(6) if a is None else tensor_to_voigt(a, strain=True)

    def turned(self, rotation) -> EffectiveMaterial:
        """The same architecture with its cell turned by ``rotation``
        (:func:`rotation_matrix`)."""
        return dataclasses.replace(self, rotation=rotation_matrix(rotation))

    def material(self):
        """The :class:`~morphogen.homogenization.Material` of the stiffness in the axes of
        the part (for the writers of other codes)."""
        from morphogen.homogenization.materials import Material

        return Material(stiffness=self.part_stiffness, density=self.density)

    def engineering(self) -> dict[str, float]:
        """The engineering constants in the axes of the cell (E1, nu12... G12)."""
        from morphogen.homogenization.postprocess import engineering_constants

        return engineering_constants(self.stiffness)

    def local(self, strains, changes=None) -> dict[str, np.ndarray] | None:
        """The von Mises stresses of the solid of the cell under macroscopic strains of the
        axes of the part (m x 6, engineering shears) and changes of temperature
        (``changes``: m; the cell strained by ``E - A ΔT``, and its own thermal stresses
        when it has them): their largest, 99th percentile and mean over the solid (see
        the module); None without the fields of the cell."""
        if self.cell is None:
            return None
        e = np.atleast_2d(np.asarray(strains, dtype=float))
        if changes is None:
            return self.cell.peaks(cell_strains(e, self.rotation))
        dt = np.asarray(changes, dtype=float).ravel()
        mechanical = e - dt[:, None] * self.thermal_strain[None, :]
        return self.cell.peaks(cell_strains(mechanical, self.rotation), dt)

    def summary(self) -> dict:
        from morphogen.orientations import matrix_to_euler

        out = {
            "name": self.name,
            "method": self.method,
            "stiffness": self.stiffness.tolist(),
            "part_stiffness": self.part_stiffness.tolist(),
            "engineering": self.engineering(),
            "euler": matrix_to_euler(self.rotation)[0].tolist(),
            "density": self.density,
            "relative_density": self.relative_density,
        }
        for key in ("expansion", "conductivity"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value.tolist()
        if self.capacity is not None:
            out["capacity"] = self.capacity
        if self.model is not None:
            out["model"] = self.model
        return out


def _cell_size(model, cell_size) -> tuple[float, float, float]:
    """The edges of the periodic cell: ``cell_size``, or that of the model."""
    size = cell_size if cell_size is not None else getattr(model, "cell_size", None)
    if size is None:
        raise ValueError(
            f"cell_size: the size of the periodic cell ({model.name} has no cell_size); "
            "give the size of a cell that represents the architecture"
        )
    return as_triplet(size, "cell_size", positive=True)


def _library_capacity(spec, units, library=None) -> float | None:
    """The heat capacity per unit volume of a material of the ``library`` (by default that of
    morphoGen) named in a configuration (its name, or a mapping of ``library``), in ``units``;
    None otherwise."""
    from morphogen.library import entry

    name = as_name(spec.get("library") if isinstance(spec, dict) else spec)
    if name is None:
        return None
    try:
        found = entry(name, library)
    except (KeyError, ValueError):
        return None
    return float(found.value("heat_capacity", units)) if found.has("heat_capacity") else None


def _capacities(capacity, given: dict, mats: dict, units) -> dict | None:
    """The heat capacity per unit volume of each solid phase: ``capacity`` (one value, for
    the phases other than voids, or a mapping of phases), or that of the library for the
    materials named there; None when one is not known."""
    solids = [p for p, m in mats.items() if not m.void]
    if capacity is None:
        out = {p: _library_capacity(given.get(p), units) for p in solids}
        return None if any(v is None for v in out.values()) else out
    if isinstance(capacity, dict):
        out = {p: as_number(v, f"capacity.{p}") for p, v in by_phase("capacity", capacity).items()}
        missing = sorted(set(solids) - set(out))
        if missing:
            raise ValueError(f"capacity: the heat capacity of the phases {missing}")
        return out
    return dict.fromkeys(solids, as_number(capacity, "capacity"))


def architecture_model(model, volume_fraction=None):
    """The model of an architecture (a :class:`~morphogen.models.base.Model` or its
    configuration), of the relative density ``volume_fraction`` if given."""
    from morphogen.models.base import Model, get_model, model_from_config

    if not isinstance(model, (Model, dict)):
        raise ValueError(f"model: a model or its configuration ({{type: ..}}), got {model!r}")
    if volume_fraction is None:
        return model if isinstance(model, Model) else model_from_config(model)
    config = model.to_config() if isinstance(model, Model) else dict(model)
    kind = get_model(str(config.get("type")))
    if not any(f.name == "volume_fraction" for f in dataclasses.fields(kind)):
        raise ValueError(f"volume_fraction: {kind.name} has no volume fraction to set")
    fraction = as_number(volume_fraction, "volume_fraction")
    if not 0.0 < fraction < 1.0:
        raise ValueError("volume_fraction: between 0 and 1")
    return model_from_config({**config, "volume_fraction": fraction})


def effective_material(model, solid=None, *, materials=None,
                       volume_fraction: float | None = None, cell_size=None,
                       voxels: int = VOXELS, method: str = "fft",
                       mesh_size: float | None = None, rotation=None, seed=0,
                       tolerance: float = 1e-6, fields: bool = True, units=None,
                       name: str | None = None, thermal: bool = False,
                       capacity=None) -> EffectiveMaterial:  # fmt: skip
    """The homogenized behaviour of a model of morphoGen on one periodic cell (see the
    module): ``model`` (a :class:`~morphogen.models.base.Model` or its configuration),
    ``solid`` the material of its phase 1 (its phase 0 a void; a
    :class:`~morphogen.homogenization.Material`, the name of a material of the library or
    its mapping), or ``materials`` those of all its phases (phase -> material);
    ``volume_fraction``: the relative density, set as the ``volume_fraction`` of the
    model; ``cell_size``: the edges of the cell (by default the ``cell_size`` of the
    model); ``voxels``: the voxels of the cell along its longest edge (FFT) or, with
    ``mesh_size`` not given, the elements along it (``method="fe"``); ``rotation``: the
    axes of the cell in the part (:func:`rotation_matrix`); ``seed``: that of a random
    model; ``fields``: the stresses of the unit strains kept, for the local stresses;
    ``units``: those of the values of the library of materials for the materials named
    there (:class:`morphogen.library.Units`: ``"MPa mm t/mm^3"`` for a part in millimetres
    loaded in newtons; SI by default); ``thermal``: the effective conductivity, thermal
    expansion and heat capacity of the cell too (see the module; those that its materials
    have), ``capacity`` the heat capacity per unit volume of its solid (one value, or a
    mapping of the phases; by default that of the library for the materials named
    there)."""
    from morphogen.domain import Domain
    from morphogen.homogenization import VOID, Loading, Material, make_problem
    from morphogen.homogenization.apparent import stiffness_tensor
    from morphogen.library import Units
    from morphogen.mesh.tetra import TetMesh

    if method not in METHODS:
        raise ValueError(f"method: one of {', '.join(METHODS)}, got {method!r}")
    model = architecture_model(model, volume_fraction)
    if materials is None:
        if solid is None:
            raise ValueError("solid: the material of the architecture (or materials)")
        chosen = Units.parse(units)
        base = solid if isinstance(solid, Material) else Material.from_config(solid, units=chosen)
        mats = {0: VOID, 1: base}
        given = {1: solid}
    else:
        chosen = Units.parse(units)
        given = by_phase("materials", dict(materials))
        mats = {k: v if isinstance(v, Material) else Material.from_config(v, units=chosen)
                for k, v in given.items()}  # fmt: skip
        base = next((m for m in mats.values() if not m.void), None)
    edges = _cell_size(model, cell_size)
    domain = Domain(size=edges, periodic=True)
    micro = model.generate(domain, seed)
    longest = max(edges)
    if method == "fft":
        sample = micro.voxelize(voxel_size=longest / int(voxels))
        phases = np.asarray(sample.data)
        solid_mask = np.isin(phases, [p for p, m in mats.items() if not m.void])
        relative = float(solid_mask.mean())
        fractions = {p: float(np.mean(phases == p)) for p in mats}
    else:
        from morphogen.mesh._phases import phases_to_mesh
        from morphogen.mesh.conforming import conforming_mesh
        from morphogen.models.implicit import implicit_phases_of

        keep = sorted(p for p, m in mats.items() if not m.void)
        which = phases_to_mesh(implicit_phases_of(micro), set(mats).difference(keep))
        sample = conforming_mesh(micro, size=mesh_size or longest / int(voxels), phases=which)
        assert isinstance(sample, TetMesh)
        volumes = np.abs(sample.volumes())
        relative = float(volumes[np.isin(sample.phase, keep)].sum() / np.prod(edges))
        fractions = {p: float(volumes[sample.phase == p].sum() / np.prod(edges)) for p in mats}
    problem = make_problem(sample, mats, "elastic", "periodic", tol=tolerance)
    stiffness, _ = stiffness_tensor(problem)
    cell = None
    if fields:
        stresses = []
        for j in range(6):
            unit = np.zeros(6)
            unit[j] = 1.0
            solution = problem.solve(Loading.strain(unit), fields=True)
            values = np.asarray(solution.fields["stress"], dtype=float)
            if method == "fft":
                stresses.append(values[solid_mask])
            else:
                stresses.append(values)
        if method == "fft":
            weights = np.full(int(solid_mask.sum()), float(np.prod(sample.spacing)))
        else:
            support = solution.support
            weights = np.abs(support.volumes())
        cell = CellFields(np.asarray(stresses, dtype=np.float32), weights, method)
    density = None
    if base is not None and base.density is not None:
        density = relative * float(base.density)
    expansion = conductivity = heat = None
    if thermal:
        expansion, conductivity, heat, stresses = _thermal_properties(
            sample,
            mats,
            problem,
            fractions,
            _capacities(capacity, given, mats, chosen),
            tolerance,
            fields=cell is not None,
        )
        if stresses is not None:
            cell.thermal = np.asarray(stresses[solid_mask] if method == "fft" else stresses,
                                      dtype=np.float32)  # fmt: skip
    return EffectiveMaterial(stiffness, rotation=rotation_matrix(rotation), density=density,
                             relative_density=relative, solid=base,
                             model=model.to_config(), cell=cell, method=method,
                             name=name or model.name, expansion=expansion,
                             conductivity=conductivity, capacity=heat)  # fmt: skip


def _thermal_properties(sample, mats: dict, elastic, fractions: dict, capacities,
                        tolerance: float, fields: bool = False):  # fmt: skip
    """The effective expansion, conductivity and heat capacity per unit volume of a cell
    (see the module), each None when its materials do not have what it needs, and the
    stresses of a unit change of temperature under zero macroscopic stress (``fields``)."""
    from morphogen.homogenization import Loading, make_problem
    from morphogen.homogenization.apparent import conductivity_tensor

    solids = {p: m for p, m in mats.items() if not m.void}
    if not solids:
        raise ValueError("thermal: the cell has no solid")
    expansion = conductivity = heat = stresses = None
    if any(m.expands for m in solids.values()):
        free = elastic.solve(Loading.stress(np.zeros(6), temperature=1.0), fields=fields)
        expansion = 0.5 * (free.strain + free.strain.T)
        if fields:
            stresses = np.asarray(free.fields["stress"], dtype=float)
    if all(m.thermal for m in solids.values()):
        problem = make_problem(sample, mats, "thermal", "periodic", tol=tolerance)
        conductivity, _ = conductivity_tensor(problem)
    if capacities is not None:
        heat = float(sum(fractions[p] * capacities[p] for p in solids))
    if expansion is None and conductivity is None and heat is None:
        raise ValueError("thermal: the materials of the cell have no conductivity, no "
                         "thermal expansion, and no heat capacity is known")  # fmt: skip
    return expansion, conductivity, heat, stresses


__all__ = [
    "METHODS",
    "VOXELS",
    "CellFields",
    "EffectiveMaterial",
    "architecture_model",
    "cell_strains",
    "effective_material",
    "rotation_matrix",
    "turned_stiffness",
    "von_mises",
]
