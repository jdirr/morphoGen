"""Properties in every direction: the elastic moduli, the components of second- and
third-order tensors and the speeds of plane waves along the unit vectors ``n`` of space
(or of a plane), and their surfaces, whose radius in each direction is the property (a
sphere for the Young's modulus of an isotropic solid).

**Elasticity** (:class:`ElasticTensor`). From a stiffness ``C`` or a compliance ``S``: 6 x 6
in morphoGen's Voigt order 11 22 33 23 31 12 with engineering shears (``S44 = 1 / G23``,
:data:`~morphogen.homogenization.postprocess.NOTATION`), or in the Mandel notation
(``sqrt(2)`` on the shears, ``notation="mandel"``), or the 3 x 3 x 3 x 3 tensor. With
``N = n (x) n``:

* Young's modulus ``E(n) = 1 / (N : S : N)``, under a uniaxial stress along ``n``;
* the linear compressibility ``beta(n) = N : S : I``, the contraction along ``n`` under a
  unit pressure (negative where the material extends along ``n``);
* the shear modulus ``G(n, m) = 1 / (4 S_ijkl n_i m_j n_k m_l)`` and Poisson's ratio
  ``nu(n, m) = -E(n) (m (x) m) : S : N`` for the unit vectors ``m`` normal to ``n``: both
  are a quadratic form of ``m`` on the circle normal to ``n``, so that their least and
  largest values over ``m`` are those of the eigenvalues of a 2 x 2 matrix, and their means
  over the circle are in closed form (``G``: the arithmetic mean ``1 / (4 sqrt(a_1 a_2))``,
  ``a_i`` the eigenvalues of ``S_ijkl n_i n_k`` on the circle; ``nu``: ``(1 - E beta) / 2``);
* the modulus along ``n`` with lateral directions held (:meth:`ElasticTensor.held`): ``E(n) /
  (1 - nu(n, m) nu(m, n))`` with no strain along ``m``, and the ``confined`` modulus with no
  strain along any direction normal to ``n``, the shears free in both;
* with a density ``rho``, the plane waves of the Christoffel equation ``Gamma(n) p = rho v^2
  p``, ``Gamma_ik = C_ijkl n_j n_l``: the three phase velocities (``p``, ``s1``, ``s2``, the
  largest first), their slownesses ``1 / v``, their group velocities ``V_j = C_ijkl p_i p_k
  n_l / (rho v)`` (``V . n = v``) and the angle between ``V`` and ``n``, the power flow
  angle. Moduli in GPa and densities in g/cm^3 give speeds in km/s; Pa and kg/m^3 m/s.

A plane stiffness (3 x 3, Voigt 11 22 12, :data:`~morphogen.homogenization.postprocess.
PLANE_NOTATION`) gives the same moduli in its plane, ``m`` the normal to ``n`` in the plane.
:meth:`ElasticTensor.anisotropy` gives the universal anisotropy index of Ranganathan and
Ostoja-Starzewski (2008), the Zener ratio of the cubic part, the log-Euclidean index of
Kube (2016) and the ratios of the extreme moduli.

**Second-order tensors** (:class:`SecondOrderTensor`: conductivities, permeability,
diffusivity, permittivity, magnetic permeability, thermal expansion): ``k(n) = n . K . n``
(the flux along ``n`` of a unit gradient along ``n``, the strain along ``n`` of a unit
change of temperature) and the transverse part ``|K n - k(n) n|``.

**Third-order tensors** (:class:`ThirdOrderTensor`: piezoelectric, piezomagnetic): the
longitudinal coefficient ``d(n) = d_kij n_k n_i n_j`` (the strain along ``n`` of a unit
field along ``n``) and the transverse one ``d_kij n_k m_i m_j`` (along ``m`` normal to
``n``: least, largest and mean over ``m``), from the 3 x 6 matrix (``form="strain"``: ``d``,
which gives the engineering shears of a unit field, ``d_k4 = 2 d_k23``; ``form="stress"``:
``e``, ``e_k4 = e_k23``) or the 3 x 3 x 3 tensor.

**Surfaces, sections and extremes.** :meth:`~DirectionalTensor.surface` evaluates a quantity
on the vertices of a subdivided icosahedron (:func:`sphere_mesh`), the point of each at the
distance ``|value|`` along its direction (the negative values keep their sign in the values:
the auxetic directions); :meth:`~DirectionalTensor.section` along the directions of a plane
(``"xy"``, ``"yz"``, ``"zx"`` or a normal), the polar diagrams; :meth:`~DirectionalTensor.
extremes` the least and largest values and their directions, by local optimizations on the
sphere (a compass search from the best sampled directions), not by the sampling alone.
:func:`directional_tensor` makes the tensor of an array, of a
result of :func:`~morphogen.homogenization.apparent.homogenize`, of a
:class:`~morphogen.homogenization.materials.Material` or of a material of the library.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: The notations of the 6 x 6 (3 x 3 in the plane) matrices of stiffnesses and compliances
NOTATIONS = ("voigt", "mandel")
#: The forms of the 3 x 6 matrices of third-order tensors: ``strain`` gives the strains of
#: a unit field (engineering shears: ``d_k4 = 2 d_k23``), ``stress`` its stresses
#: (``e_k4 = e_k23``)
FORMS = ("strain", "stress")
#: The planes of the axes: the axis at the angle 0 and the axis at 90 degrees
PLANES = {"xy": (0, 1), "yz": (1, 2), "zx": (2, 0), "yx": (1, 0), "zy": (2, 1), "xz": (0, 2)}

#: The quantities of an elastic tensor in space
ELASTIC = {
    "young": "Young's modulus E(n) = 1 / (n n : S : n n)",
    "linear_compressibility": "linear compressibility beta(n) = n n : S : I",
    "shear_min": "least shear modulus G(n, m) over the m normal to n",
    "shear_mean": "mean shear modulus G(n, m) over the m normal to n",
    "shear_max": "largest shear modulus G(n, m) over the m normal to n",
    "poisson_min": "least Poisson's ratio nu(n, m) over the m normal to n",
    "poisson_mean": "mean Poisson's ratio nu(n, m) over the m normal to n",
    "poisson_max": "largest Poisson's ratio nu(n, m) over the m normal to n",
    "confined": "modulus along n with the strains normal to n held at zero, its shears free",
}
#: The modes of the plane waves, the fastest first, and the index of each among the
#: eigenvalues of the Christoffel tensor in increasing order
MODES = {"p": 2, "s1": 1, "s2": 0}
#: The quantities of the plane waves of an elastic tensor with a density
WAVES = {
    **{f"velocity_{m}": f"phase velocity of the wave {m}" for m in MODES},
    **{f"slowness_{m}": f"slowness 1 / v of the wave {m}" for m in MODES},
    **{f"group_velocity_{m}": f"magnitude of the group velocity of the wave {m}" for m in MODES},
    **{f"power_flow_{m}": f"angle between the group velocity of the wave {m} and n (degrees)"
       for m in MODES},
}  # fmt: skip
#: The quantities of a plane elastic tensor (``m`` the normal to ``n`` in the plane)
PLANE_ELASTIC = {
    "young": "Young's modulus E(n) = 1 / (n n : S : n n)",
    "linear_compressibility": "linear compressibility n n : S : I of the plane",
    "shear": "shear modulus G(n, m), m the normal to n in the plane",
    "poisson": "Poisson's ratio nu(n, m), m the normal to n in the plane",
    "confined": "modulus along n with the strain along m held at zero, the shear free",
}
#: The quantities of a second-order tensor
SECOND_ORDER = {
    "longitudinal": "longitudinal component k(n) = n . K . n",
    "transverse": "transverse part |K n - k(n) n|",
}
#: The quantities of a third-order tensor
THIRD_ORDER = {
    "longitudinal": "longitudinal coefficient d(n) = d_kij n_k n_i n_j",
    "transverse_min": "least transverse coefficient d_kij n_k m_i m_j over the m normal to n",
    "transverse_mean": "mean transverse coefficient over the m normal to n",
    "transverse_max": "largest transverse coefficient over the m normal to n",
}
#: The families of quantities drawn together, from the innermost surface to the outermost
#: (their extremes: the least of the first and the largest of the last)
FAMILIES = {
    "shear": ("shear_min", "shear_mean", "shear_max"),
    "poisson": ("poisson_min", "poisson_mean", "poisson_max"),
    "velocity": ("velocity_s2", "velocity_s1", "velocity_p"),
    "slowness": ("slowness_p", "slowness_s1", "slowness_s2"),
    "group_velocity": ("group_velocity_s2", "group_velocity_s1", "group_velocity_p"),
    "transverse": ("transverse_min", "transverse_mean", "transverse_max"),
}
#: The kind of each quantity, for its unit: ``stress`` (a modulus), ``compliance`` (the
#: inverse of a stress), ``ratio``, ``speed``, ``slowness``, ``angle`` (degrees) or
#: ``tensor`` (that of the tensor)
DIMENSIONS = {
    "young": "stress", "linear_compressibility": "compliance", "shear": "stress",
    "confined": "stress",
    "poisson": "ratio", **dict.fromkeys(("shear_min", "shear_mean", "shear_max"), "stress"),
    **dict.fromkeys(("poisson_min", "poisson_mean", "poisson_max"), "ratio"),
    **{f"velocity_{m}": "speed" for m in MODES}, **{f"slowness_{m}": "slowness" for m in MODES},
    **{f"group_velocity_{m}": "speed" for m in MODES},
    **{f"power_flow_{m}": "angle" for m in MODES},
    "longitudinal": "tensor", "transverse": "tensor",
    **dict.fromkeys(("transverse_min", "transverse_mean", "transverse_max"), "tensor"),
}  # fmt: skip
#: The short names of the quantities (figures and tables)
LABELS = {
    "young": "Young's modulus", "linear_compressibility": "linear compressibility",
    "confined": "confined modulus",
    "shear": "shear modulus", "poisson": "Poisson's ratio",
    "shear_min": "shear modulus, least", "shear_mean": "shear modulus, mean",
    "shear_max": "shear modulus, largest", "poisson_min": "Poisson's ratio, least",
    "poisson_mean": "Poisson's ratio, mean", "poisson_max": "Poisson's ratio, largest",
    **{f"velocity_{m}": f"phase velocity {m}" for m in MODES},
    **{f"slowness_{m}": f"slowness {m}" for m in MODES},
    **{f"group_velocity_{m}": f"group velocity {m}" for m in MODES},
    **{f"power_flow_{m}": f"power flow angle {m}" for m in MODES},
    "velocity": "phase velocities", "slowness": "slownesses", "group_velocity": "group velocities",
    "longitudinal": "longitudinal", "transverse": "transverse",
    "transverse_min": "transverse, least", "transverse_mean": "transverse, mean",
    "transverse_max": "transverse, largest",
}  # fmt: skip

#: Mandel weights of the Voigt components (sqrt(2) on the shears), in space and in the plane
_W3 = np.array([1.0, 1.0, 1.0, np.sqrt(2.0), np.sqrt(2.0), np.sqrt(2.0)])
_W2 = np.array([1.0, 1.0, np.sqrt(2.0)])
#: The index pairs of the Voigt components in space and in the plane
_PAIRS3 = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))
_PAIRS2 = ((0, 0), (1, 1), (0, 1))
_INDEX3 = np.empty((3, 3), dtype=np.int64)
for _k, (_i, _j) in enumerate(_PAIRS3):
    _INDEX3[_i, _j] = _INDEX3[_j, _i] = _k
#: The best sampled directions refined by the optimizer, for each extreme
_CANDIDATES = 8


# -- the sphere and its directions ------------------------------------------------------------


def sphere_mesh(subdivisions: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """The unit vectors and triangles of a sphere: the icosahedron whose triangles are cut in
    four ``subdivisions`` times, its new vertices pushed out to the sphere (``10 * 4^s + 2``
    vertices, ``20 * 4^s`` triangles, their normals outwards): 2562 vertices for 4, 10242 for
    5, 4 degrees and 2 degrees apart."""
    s = int(subdivisions)
    if not 0 <= s <= 8:
        raise ValueError("subdivisions: from 0 to 8")
    v, f, _ = _sphere(s)
    return v.copy(), f.copy()


@functools.lru_cache(maxsize=8)
def _sphere(s: int) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """The vertices and triangles of :func:`sphere_mesh` and the neighbours of the vertices
    (:func:`_neighbours`), read only."""
    t = (1.0 + np.sqrt(5.0)) / 2.0
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]],
                 dtype=float)  # fmt: skip
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9],
                  [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2],
                  [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
                  [8, 6, 7], [9, 8, 1]], dtype=np.int64)  # fmt: skip
    for _ in range(s):
        edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        unique, inverse = np.unique(edges, axis=0, return_inverse=True)
        middle = v[unique[:, 0]] + v[unique[:, 1]]
        middle /= np.linalg.norm(middle, axis=1, keepdims=True)
        mid = len(v) + inverse.reshape(3, -1)  # the middles of the edges 01, 12, 20
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        ab, bc, ca = mid[0], mid[1], mid[2]
        f = np.concatenate([np.stack(t, axis=1) for t in
                            ((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))])  # fmt: skip
        v = np.concatenate([v, middle])
    normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    inward = np.einsum("ij,ij->i", normals, v[f].mean(axis=1)) < 0.0
    f[inward] = f[inward][:, ::-1]
    neighbours = _neighbours(len(v), f)
    for a in (v, f, *neighbours):
        a.flags.writeable = False
    return v, f, neighbours


def _unit(directions, dimension: int) -> tuple[np.ndarray, bool]:
    """Unit vectors (m x dimension) of ``directions``, and whether one was given alone; the
    directions of a plane may be given in space along it (their third component zero)."""
    n = np.asarray(directions, dtype=float)
    single = n.ndim == 1
    n = np.atleast_2d(n)
    if dimension == 2 and n.shape[-1] == 3:
        if np.any(np.abs(n[:, 2]) > 1e-12 * np.linalg.norm(n, axis=1)):
            raise ValueError("directions of a plane tensor: in its plane (no z component)")
        n = n[:, :2]
    if n.ndim != 2 or n.shape[1] != dimension:
        raise ValueError(f"directions: vectors of {dimension} components")
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    if not np.all(norm > 0.0) or not np.all(np.isfinite(norm)):
        raise ValueError("directions: nonzero finite vectors")
    return n / norm, single


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The cross products of the rows of ``u`` and ``v`` (m x 3)."""
    return np.column_stack([u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1],
                            u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2],
                            u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]])  # fmt: skip


def _normal_basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors ``a``, ``b = n x a`` normal to the unit vectors ``n`` (m x 3)."""
    k = np.argmin(np.abs(n), axis=1)
    a = _cross(n, np.eye(3)[k])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a, _cross(n, a)


def _plane_range(matrix: np.ndarray, n: np.ndarray):
    """The least and largest values of the quadratic forms ``m . A . m`` (``A``: m x 3 x 3,
    symmetric) over the unit ``m`` normal to ``n``, with the ``m`` of each and the mean."""
    a, b = _normal_basis(n)
    p = np.einsum("mi,mij,mj->m", a, matrix, a)
    r = np.einsum("mi,mij,mj->m", b, matrix, b)
    q = 0.5 * (np.einsum("mi,mij,mj->m", a, matrix, b) + np.einsum("mi,mij,mj->m", b, matrix, a))
    mean = 0.5 * (p + r)
    radius = np.hypot(0.5 * (p - r), q)
    phi = 0.5 * np.arctan2(2.0 * q, p - r)  # the direction of the largest
    high = np.cos(phi)[:, None] * a + np.sin(phi)[:, None] * b
    low = -np.sin(phi)[:, None] * a + np.cos(phi)[:, None] * b
    return mean - radius, mean + radius, low, high, mean


def _canonical(n: np.ndarray) -> np.ndarray:
    """A direction of an even quantity (the same along ``n`` and ``-n``) with its first
    component that is not zero positive."""
    n = np.asarray(n, dtype=float)
    k = int(np.argmax(np.abs(n) > 1e-6))
    return n if n[k] >= 0.0 else -n


def direction_label(n, *, largest: int = 6) -> str:
    """A direction as its smallest integer indices when they are at most ``largest``
    (``"[1 1 0]"``, ``"[1 -1 0]"``), else as its unit vector to four digits."""
    n = np.asarray(n, dtype=float)
    n = n / np.linalg.norm(n)
    for scale in range(1, largest + 1):
        for k in np.flatnonzero(np.abs(n) > 1e-9):  # n as integers over one component
            m = n / abs(n[k]) * scale
            r = np.rint(m)
            if np.all(np.abs(m - r) < 1e-6) and np.abs(r).max() <= largest:
                g = np.gcd.reduce(np.abs(r).astype(np.int64))
                return "[" + " ".join(str(int(x)) for x in r / max(g, 1)) + "]"
    return "(" + ", ".join(f"{x:.4f}" for x in n) + ")"


# -- the tensors ------------------------------------------------------------------------------


@dataclass
class DirectionalSurface:
    """A quantity on the directions of the sphere: the unit ``directions`` (the vertices of
    :func:`sphere_mesh`), the ``values`` there and the ``triangles``; the surface whose
    point along each direction lies at the distance ``|value|`` (:attr:`points`), the
    negative values distinct by their sign. :meth:`save` writes it for ParaView."""

    quantity: str
    directions: np.ndarray
    values: np.ndarray
    triangles: np.ndarray
    label: str = ""

    @property
    def points(self) -> np.ndarray:
        """The points of the surface, ``|value| n``."""
        return np.abs(self.values)[:, None] * self.directions

    @property
    def negative(self) -> np.ndarray:
        """Whether the value is negative at each direction."""
        return self.values < 0.0

    def save(self, path) -> Path:
        """The surface as a file for ParaView: ``.vtp`` (VTK XML PolyData), ``.vtu`` (VTK XML
        unstructured grid of triangles) or ``.ply`` (binary, with the colours of the values),
        the values as the point data named after the quantity, the unit directions as
        ``direction``."""
        from morphogen.io.meshes import write_ply
        from morphogen.io.vtk import write_vtp, write_vtu
        from morphogen.viz.png import colormap

        path = Path(path)
        data = {self.quantity: self.values, "direction": self.directions,
                "negative": self.negative.astype(np.uint8)}  # fmt: skip
        suffix = path.suffix.lower()
        if suffix == ".vtp":
            return write_vtp(path, self.points, self.triangles, data)
        if suffix == ".vtu":
            return write_vtu(path, self.points, self.triangles, 5, point_data=data)
        if suffix == ".ply":
            return write_ply(path, self.points, self.triangles, {self.quantity: self.values},
                             colors=colormap(self.values),
                             comment=f"{self.quantity}: {self.label}")  # fmt: skip
        raise ValueError(f"{path}: a surface is written as .vtp, .vtu or .ply")


@dataclass
class Section:
    """A quantity along the directions of a plane: the ``angles`` (radians) from its first
    axis towards its second (``axes``, the rows: the directions at 0 and 90 degrees), the
    unit ``directions`` and the ``values``: a polar diagram."""

    quantity: str
    plane: str
    angles: np.ndarray
    directions: np.ndarray
    values: np.ndarray
    axes: np.ndarray


@dataclass
class Extremes:
    """The least and largest values of a quantity over the directions (found by local
    optimizations from the best sampled directions), their directions and, for a quantity
    of two directions (shear modulus, Poisson's ratio, transverse coefficient), the second
    direction of each; ``sampled``: the least and largest values of the sampled
    directions alone."""

    quantity: str
    minimum: float
    maximum: float
    min_direction: np.ndarray
    max_direction: np.ndarray
    min_second: np.ndarray | None = None
    max_second: np.ndarray | None = None
    sampled: tuple[float, float] = (float("nan"), float("nan"))

    @property
    def ratio(self) -> float:
        """``maximum / minimum`` when both are positive (the anisotropy ratio), else NaN."""
        return self.maximum / self.minimum if self.minimum > 0.0 else float("nan")

    def to_dict(self) -> dict:
        """The values, the directions as lists and their labels (:func:`direction_label`)."""
        out = {"quantity": self.quantity, "minimum": float(self.minimum),
               "maximum": float(self.maximum), "ratio": float(self.ratio),
               "min_direction": [float(x) for x in self.min_direction],
               "max_direction": [float(x) for x in self.max_direction],
               "min_label": direction_label(self.min_direction),
               "max_label": direction_label(self.max_direction)}  # fmt: skip
        for key in ("min_second", "max_second"):
            value = getattr(self, key)
            if value is not None:
                out[key] = [float(x) for x in value]
                out[key.replace("second", "second_label")] = direction_label(value)
        return out


class DirectionalTensor:
    """A tensor of a property and the scalar quantities it gives along the unit directions
    of space (``dimension`` 3) or of a plane (2): :attr:`quantities` (name: what it is), its
    :meth:`values` along directions, its :meth:`surface`, :meth:`section` and
    :meth:`extremes`."""

    dimension: int = 3
    #: the quantity of :meth:`surface`, :meth:`section` and :meth:`extremes` by default
    default: str = ""
    #: what the tensor is (``conductivity``, ``piezoelectric``...)
    name: str = ""

    @property
    def quantities(self) -> dict[str, str]:
        """The quantities along the directions: name -> what it is."""
        raise NotImplementedError

    def _values(self, quantity: str, n: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _second(self, quantity: str, n: np.ndarray) -> np.ndarray | None:
        """The second direction ``m`` at which a quantity of two directions takes its value at
        each ``n`` (None for the others)."""
        return None

    def _odd(self, quantity: str) -> bool:
        """Whether the quantity takes another value along ``-n`` (third-order tensors)."""
        return False

    def members(self, name: str | None = None) -> tuple[str, ...]:
        """The quantities of a name: those of a family (:data:`FAMILIES`), or the quantity."""
        name = name or self.default
        if name in FAMILIES and FAMILIES[name][0] in self.quantities:
            return tuple(q for q in FAMILIES[name] if q in self.quantities)
        self._check(name)
        return (name,)

    def _check(self, quantity: str) -> None:
        if quantity not in self.quantities:
            families = [f for f, q in FAMILIES.items() if q[0] in self.quantities]
            extra = "; or the families " + ", ".join(families) if families else ""
            raise ValueError(
                f"quantity {quantity!r}: one of {', '.join(self.quantities)}{extra}"
                + (" (the waves need a density)" if quantity in WAVES else "")
            )

    def values(self, quantity: str | None = None, directions=None) -> np.ndarray | float:
        """The quantity (by default :attr:`default`) along unit ``directions`` (normalized
        here; m x 3, or m x 2 in a plane): an array, or a number for one direction."""
        quantity = quantity or self.default
        self._check(quantity)
        if directions is None:
            raise ValueError("values: the directions")
        n, single = _unit(directions, self.dimension)
        out = self._values(quantity, n)
        return float(out[0]) if single else out

    def surface(self, quantity: str | None = None, *, subdivisions: int = 5) -> DirectionalSurface:
        """The quantity on the vertices of :func:`sphere_mesh` (``subdivisions``): its surface
        (:class:`DirectionalSurface`)."""
        quantity = quantity or self.default
        self._check(quantity)
        if self.dimension != 3:
            raise ValueError("a plane tensor has sections in its plane (section), no surface")
        directions, triangles = sphere_mesh(subdivisions)
        values = self._values(quantity, directions)
        return DirectionalSurface(
            quantity, directions, values, triangles, self.quantities[quantity]
        )

    def plane_axes(self, plane="xy") -> tuple[np.ndarray, np.ndarray, str]:
        """The axes at 0 and 90 degrees of a plane: one of :data:`PLANES` (``"xy"``: x and y), a
        normal (the first axis that of x, y, z least aligned with it, projected on the plane),
        or a pair of directions (the second made normal to the first); and its name. A plane
        tensor has its own plane, x and y."""
        if self.dimension == 2:
            return np.array([1.0, 0.0]), np.array([0.0, 1.0]), "xy"
        if isinstance(plane, str):
            if plane not in PLANES:
                raise ValueError(f"plane: one of {', '.join(PLANES)}, a normal or two directions")
            i, j = PLANES[plane]
            return np.eye(3)[i], np.eye(3)[j], plane
        p = np.asarray(plane, dtype=float)
        if p.shape == (2, 3):
            a = p[0] / np.linalg.norm(p[0])
            b = p[1] - (p[1] @ a) * a
            if not np.linalg.norm(b) > 1e-9 * np.linalg.norm(p[1]):
                raise ValueError("plane: two directions that are not parallel")
            b /= np.linalg.norm(b)
            normal = np.cross(a, b)
        elif p.shape == (3,) and np.linalg.norm(p) > 0.0:
            normal = p / np.linalg.norm(p)
            axis = np.eye(3)[int(np.argmin(np.abs(normal)))]
            a = axis - (axis @ normal) * normal
            a /= np.linalg.norm(a)
            b = np.cross(normal, a)
        else:
            raise ValueError("plane: one of xy, yz, zx, a normal (3 components) or two directions")
        return a, b, f"normal {direction_label(normal)}"

    def section(self, quantity: str | None = None, plane="xy", *, points: int = 361) -> Section:
        """The quantity along the directions ``cos t a + sin t b`` of a plane (its axes ``a``,
        ``b``: :meth:`plane_axes`) at ``points`` angles ``t`` from 0 to 2 pi: a
        :class:`Section`, the polar diagram."""
        quantity = quantity or self.default
        self._check(quantity)
        a, b, name = self.plane_axes(plane)
        t = np.linspace(0.0, 2.0 * np.pi, int(points))
        n = np.cos(t)[:, None] * a + np.sin(t)[:, None] * b
        return Section(quantity, name, t, n, self._values(quantity, n), np.stack([a, b]))

    def extremes(self, quantity: str | None = None, *, subdivisions: int = 4) -> Extremes:
        """The least and largest values of a quantity and their directions
        (:class:`Extremes`): the directions of :func:`sphere_mesh` (``subdivisions``; 720
        angles in a plane) sampled, the best distinct local extremes among them refined by a
        compass search on the sphere (:meth:`_optimize`). For a family (:data:`FAMILIES`):
        the least of its first quantity and the largest of its last, the extremes over both
        directions of a shear modulus, a Poisson's ratio or a transverse coefficient."""
        name = quantity or self.default
        members = self.members(name)
        lo, n_lo, m_lo, sampled_lo = self._extreme(members[0], 1.0, subdivisions)
        hi, n_hi, m_hi, sampled_hi = self._extreme(members[-1], -1.0, subdivisions)
        return Extremes(name, lo, hi, n_lo, n_hi, m_lo, m_hi, (sampled_lo, sampled_hi))

    def _samples(self, quantity: str, subdivisions: int):
        """The sampled directions of a quantity, its values there and the neighbours of the
        directions (None in a plane), kept for the other extreme."""
        cache = self.__dict__.setdefault("_cache", {})
        key = ("samples", quantity, subdivisions)
        if key not in cache:
            if self.dimension == 3:
                if not 0 <= int(subdivisions) <= 8:
                    raise ValueError("subdivisions: from 0 to 8")
                directions, _, neighbours = _sphere(int(subdivisions))
            else:
                t = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
                directions, neighbours = np.column_stack([np.cos(t), np.sin(t)]), None
            cache[key] = (directions, self._values(quantity, directions), neighbours)
        return cache[key]

    def _extreme(self, quantity: str, sign: float, subdivisions: int):
        """The least (``sign`` 1) or largest (-1) value of a quantity, its direction, its second
        direction (or None) and the extreme of the samples alone; kept."""
        cache = self.__dict__.setdefault("_cache", {})
        key = ("extreme", quantity, sign, subdivisions)
        if key not in cache:
            directions, values, neighbours = self._samples(quantity, subdivisions)
            n = self._optimize(quantity, directions, values, neighbours, sign)
            second = self._second(quantity + ("@min" if sign > 0 else "@max"), n[None])
            value = float(self._values(quantity, n[None])[0])
            m = None if second is None else _canonical(second[0])
            n = n if self._odd(quantity) else _canonical(n)
            sampled = float(values.min() if sign > 0 else values.max())
            cache[key] = (value, n, m, sampled)
        value, n, m, sampled = cache[key]
        return value, n.copy(), None if m is None else m.copy(), sampled

    def _optimize(self, quantity, directions, values, neighbours, sign) -> np.ndarray:
        """The direction of the least (``sign`` 1) or largest (-1) value: a compass search on
        the sphere (a pattern search: Kolda, Lewis & Torczon 2003) from the best distinct
        local extremes of the sampled directions, all at once. Each step takes, about each
        direction ``n``, the best of the eight directions at the angle ``h`` from it (``cos h
        n + sin h t``, ``t`` turning in the plane tangent there, the stencil turned by half its
        angle every other step) when it improves on ``n``, doubling ``h`` (up to the spacing of
        the samples), and halves ``h`` otherwise, from half the spacing of the samples down to
        1e-10 rad (the two angles ``theta +- h`` in a plane); the best of the directions is
        kept."""
        f = sign * values
        if neighbours is None:  # the angles of a plane, in a circle
            local = np.flatnonzero((f <= np.roll(f, 1)) & (f <= np.roll(f, -1)))
        else:
            local = np.flatnonzero(f <= np.minimum.reduceat(f[neighbours[1]], neighbours[0]))
        order = local[np.argsort(f[local], kind="stable")]
        odd = self._odd(quantity)
        chosen: list[int] = []
        for k in order:  # distinct candidates (up to their sign for an even quantity)
            near = directions[chosen] @ directions[k]
            if np.all((near if odd else np.abs(near)) < 1.0 - 1e-6):
                chosen.append(int(k))
            if len(chosen) == _CANDIDATES:
                break
        scale = float(np.max(np.abs(values))) or 1.0
        n = directions[chosen].copy()
        fn = f[chosen] / scale
        d = self.dimension
        spacing = (
            np.sqrt(4.0 * np.pi / len(directions)) if d == 3 else 2.0 * np.pi / len(directions)
        )
        h = np.full(len(n), 0.5 * spacing)
        turns = np.arange(8) * np.pi / 4.0
        for step in range(240):
            active = np.flatnonzero(h > 1e-10)
            if not len(active):
                break
            here, size = n[active], h[active][:, None, None]
            if d == 3:
                a, b = _normal_basis(here)
                angle = turns + (step % 2) * np.pi / 8.0
                tangent = (np.cos(angle)[None, :, None] * a[:, None, :]
                           + np.sin(angle)[None, :, None] * b[:, None, :])  # fmt: skip
                trial = np.cos(size) * here[:, None, :] + np.sin(size) * tangent
            else:
                theta = np.arctan2(here[:, 1], here[:, 0])[:, None] + h[active][:, None] * [-1, 1]
                trial = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
            ft = (
                sign * self._values(quantity, trial.reshape(-1, d)).reshape(len(active), -1) / scale
            )
            j = np.argmin(ft, axis=1)
            best = ft[np.arange(len(active)), j]
            better = best < fn[active] - 1e-15  # (not the round-off of the values)
            moved = active[better]
            n[moved] = trial[better, j[better]]
            fn[moved] = best[better]
            h[moved] = np.minimum(2.0 * h[moved], spacing)  # (along a valley, faster)
            h[active[~better]] *= 0.5
        return n[int(np.argmin(fn))]

    def summary(self, quantities=None, *, subdivisions: int = 4) -> dict:
        """The extremes of ``quantities`` (by default those of :attr:`summary_quantities`;
        the families give the extremes over both directions), as dictionaries
        (:meth:`Extremes.to_dict`), and the anisotropy of an elastic tensor."""
        out = {}
        for q in quantities or self.summary_quantities:
            out[q] = self.extremes(q, subdivisions=subdivisions).to_dict()
        if isinstance(self, ElasticTensor):
            out["anisotropy"] = self.anisotropy(subdivisions=subdivisions)
        return out

    @property
    def summary_quantities(self) -> tuple[str, ...]:
        """The quantities of :meth:`summary` by default."""
        return tuple(self.quantities)

    def rotated(self, rotation=None, *, euler=None):
        """The tensor of the material turned by the rotation ``rotation`` (3 x 3; 2 x 2, or an
        angle in degrees, in a plane): its value along ``R n`` is the value of this one along
        ``n``. ``euler``: the Bunge angles (degrees) of a crystal in the axes of a sample
        (:func:`~morphogen.orientations.euler_to_matrix`, crystal = g sample: ``R = g^T``),
        the tensor of the crystal in the axes of the sample."""
        if euler is not None:
            from morphogen.orientations import euler_to_matrix

            if self.dimension != 3:
                raise ValueError("euler: the orientation of a tensor in space")
            rotation = euler_to_matrix(euler)[0].T
        r = np.asarray(rotation, dtype=float)
        if self.dimension == 2 and r.ndim == 0:
            t = np.radians(float(r))
            r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        d = self.dimension
        if r.shape != (d, d) or not np.allclose(r @ r.T, np.eye(d), atol=1e-9):
            raise ValueError(f"rotation: an orthogonal {d} x {d} matrix")
        return self._rotated(r)

    def _rotated(self, r: np.ndarray):
        raise NotImplementedError


def _neighbours(count: int, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The neighbours of the vertices of a triangle mesh: the start of each vertex's in a
    flat array, and that array (for ``np.minimum.reduceat``)."""
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    pairs = np.concatenate([edges, edges[:, ::-1]])
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    starts = np.searchsorted(pairs[:, 0], np.arange(count))
    return starts, pairs[:, 1]


def _weights(size: int) -> np.ndarray:
    return _W3 if size == 6 else _W2


def _mandel_to_tensor4(m: np.ndarray) -> np.ndarray:
    """The fourth-order tensor (3 x 3 x 3 x 3) of a Mandel matrix (6 x 6)."""
    w = _W3[_INDEX3]
    return m[_INDEX3[:, :, None, None], _INDEX3[None, None, :, :]] / (
        w[:, :, None, None] * w[None, None, :, :]
    )


def _tensor4_to_mandel(t: np.ndarray) -> np.ndarray:
    """The Mandel matrix (6 x 6) of a fourth-order tensor, symmetrized over its minor and
    major symmetries."""
    t = 0.5 * (t + t.transpose(1, 0, 2, 3))
    t = 0.5 * (t + t.transpose(0, 1, 3, 2))
    t = 0.5 * (t + t.transpose(2, 3, 0, 1))
    i = np.array([p[0] for p in _PAIRS3])
    j = np.array([p[1] for p in _PAIRS3])
    return t[i[:, None], j[:, None], i[None, :], j[None, :]] * (_W3[:, None] * _W3[None, :])


class ElasticTensor(DirectionalTensor):
    """The elastic moduli along the directions (see the module): from a ``stiffness`` or a
    ``compliance`` (one of them), 6 x 6 in the ``notation`` ``"voigt"`` (morphoGen's order 11
    22 33 23 31 12, engineering shears) or ``"mandel"``, or 3 x 3 x 3 x 3; a plane one 3 x 3
    (11 22 12). It must be symmetric positive definite (a stable material). ``density``:
    the mass per unit volume, for the plane waves (:data:`WAVES`)."""

    default = "young"
    name = "elastic"

    def __init__(self, stiffness=None, *, compliance=None, notation: str = "voigt",
                 density: float | None = None):  # fmt: skip
        if (stiffness is None) == (compliance is None):
            raise ValueError("ElasticTensor: a stiffness or a compliance (one of them)")
        given = np.asarray(stiffness if compliance is None else compliance, dtype=float)
        if given.shape == (3, 3, 3, 3):
            mandel = _tensor4_to_mandel(given)
        elif given.shape in ((6, 6), (3, 3)):
            if notation not in NOTATIONS:
                raise ValueError(f"notation: one of {NOTATIONS}")
            w = _weights(len(given))
            if notation == "mandel":
                mandel = given
            elif compliance is None:  # C_M = W C W
                mandel = w[:, None] * given * w[None, :]
            else:  # S_M = W^-1 S W^-1
                mandel = given / (w[:, None] * w[None, :])
        else:
            raise ValueError(
                "ElasticTensor: a 6 x 6 matrix (3 x 3 in a plane) or a 3 x 3 x 3 x 3 tensor, "
                f"got the shape {given.shape}"
            )
        if not np.all(np.isfinite(mandel)):
            raise ValueError("ElasticTensor: finite values")
        mandel = 0.5 * (mandel + mandel.T)
        eig = np.linalg.eigvalsh(mandel)
        if not eig[0] > 1e-12 * abs(eig[-1]):
            raise ValueError(
                "ElasticTensor: the stiffness of a stable material (symmetric positive definite)"
            )
        inverse = np.linalg.inv(mandel)
        inverse = 0.5 * (inverse + inverse.T)
        self._c, self._s = (mandel, inverse) if compliance is None else (inverse, mandel)
        self.dimension = 3 if len(mandel) == 6 else 2
        if self.dimension == 3:
            self._c4 = _mandel_to_tensor4(self._c)
            self._s4 = _mandel_to_tensor4(self._s)
        if density is not None and not float(density) > 0.0:
            raise ValueError("density: positive")
        self.density = None if density is None else float(density)

    @classmethod
    def isotropic(cls, young: float, poisson: float, *, density: float | None = None):
        """The tensor of an isotropic material."""
        from morphogen.homogenization.materials import isotropic_matrix, lame

        return cls(isotropic_matrix(*lame(young, poisson)), density=density)

    @property
    def stiffness(self) -> np.ndarray:
        """The stiffness in Voigt's notation (morphoGen's order, engineering shears)."""
        w = _weights(len(self._c))
        return self._c / (w[:, None] * w[None, :])

    @property
    def compliance(self) -> np.ndarray:
        """The compliance in Voigt's notation (``S = C^-1``, engineering shears)."""
        w = _weights(len(self._s))
        return self._s * (w[:, None] * w[None, :])

    @property
    def tensor(self) -> np.ndarray:
        """The stiffness as a fourth-order tensor (3 x 3 x 3 x 3; in space)."""
        if self.dimension != 3:
            raise ValueError("the fourth-order tensor of a tensor in space")
        return self._c4.copy()

    @property
    def quantities(self) -> dict[str, str]:
        if self.dimension == 2:
            return dict(PLANE_ELASTIC)
        return {**ELASTIC, **(WAVES if self.density is not None else {})}

    @property
    def summary_quantities(self) -> tuple[str, ...]:
        if self.dimension == 2:
            return tuple(PLANE_ELASTIC)
        waves = ("velocity",) if self.density is not None else ()
        return ("young", "linear_compressibility", "shear", "poisson", *waves)

    # -- the moduli --

    def young(self, directions) -> np.ndarray | float:
        """Young's modulus along the directions."""
        return self.values("young", directions)

    def linear_compressibility(self, directions) -> np.ndarray | float:
        """The linear compressibility along the directions."""
        return self.values("linear_compressibility", directions)

    def _pair(self, n, m):
        if self.dimension != 3:
            raise ValueError("the moduli of two directions of a tensor in space (in a plane: "
                             "the quantities shear and poisson)")  # fmt: skip
        n, single = _unit(n, 3)
        m, _ = _unit(m, 3)
        n, m = np.broadcast_arrays(n, m)
        if np.any(np.abs(np.einsum("ij,ij->i", n, m)) > 1e-6):
            raise ValueError("the second directions: normal to the first")
        return n, m, single

    def shear(self, n, m) -> np.ndarray | float:
        """The shear modulus ``G(n, m)`` of the unit directions ``m`` normal to ``n``."""
        n, m, single = self._pair(n, m)
        out = 1.0 / (4.0 * np.einsum("ijkl,mi,mj,mk,ml->m", self._s4, n, m, n, m))
        return float(out[0]) if single else out

    def poisson(self, n, m) -> np.ndarray | float:
        """Poisson's ratio ``nu(n, m)``: the contraction along ``m`` over the extension along
        ``n`` under a uniaxial stress along ``n`` (``m`` normal to ``n``)."""
        n, m, single = self._pair(n, m)
        nn = np.einsum("ijkl,mi,mj,mk,ml->m", self._s4, n, n, n, n)
        mn = np.einsum("ijkl,mi,mj,mk,ml->m", self._s4, m, m, n, n)
        out = -mn / nn
        return float(out[0]) if single else out

    def held(self, n, m=None) -> np.ndarray | float:
        """The modulus along ``n`` with a lateral direction held: the stress along ``n`` per
        unit strain along ``n`` when the strain along ``m`` (normal to ``n``) is zero and the
        other stresses are free, ``E(n) / (1 - nu(n, m) nu(m, n))`` (a slab pressed between
        smooth walls normal to ``m``). Without ``m``: every strain normal to ``n`` zero, the
        shears free (the quantity ``confined``, in space and in the plane)."""
        if m is None:
            return self.values("confined", n)
        n, m, single = self._pair(n, m)
        a = np.einsum("ijkl,mi,mj,mk,ml->m", self._s4, n, n, n, n)
        b = np.einsum("ijkl,mi,mj,mk,ml->m", self._s4, m, m, n, n)
        d = np.einsum("ijkl,mi,mj,mk,ml->m", self._s4, m, m, m, m)
        out = 1.0 / (a - b * b / d)
        return float(out[0]) if single else out

    def _dyads(self, n: np.ndarray) -> np.ndarray:
        """The Mandel vectors of ``n (x) n``."""
        if self.dimension == 2:
            return np.column_stack([n[:, 0] ** 2, n[:, 1] ** 2, np.sqrt(2.0) * n[:, 0] * n[:, 1]])
        r = np.sqrt(2.0)
        return np.column_stack([n[:, 0] ** 2, n[:, 1] ** 2, n[:, 2] ** 2, r * n[:, 1] * n[:, 2],
                                r * n[:, 2] * n[:, 0], r * n[:, 0] * n[:, 1]])  # fmt: skip

    def _lateral(self, n: np.ndarray) -> np.ndarray:
        """Mandel vectors (an orthonormal basis, in rows) of the strains normal to ``n``:
        ``m m``, and in space ``l l`` and ``sqrt(2) sym(m (x) l)`` as well."""
        if self.dimension == 2:
            return self._dyads(np.column_stack([-n[:, 1], n[:, 0]]))[:, None, :]
        least = np.eye(3)[np.argmin(np.abs(n), axis=1)]
        m = np.cross(n, least)
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        l = np.cross(n, m)
        # sqrt(2) sym(m (x) l) = (d d - e e) / sqrt(2), d and e along m + l and m - l
        r = np.sqrt(0.5)
        both = self._dyads(r * (m + l)) - self._dyads(r * (m - l))
        return np.stack([self._dyads(m), self._dyads(l), r * both], axis=1)

    def _values(self, quantity: str, n: np.ndarray) -> np.ndarray:
        s = self._s
        big_n = self._dyads(n)
        nsn = np.einsum("ma,ab,mb->m", big_n, s, big_n)
        if quantity == "young":
            return 1.0 / nsn
        trace = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0] if self.dimension == 3 else [1.0, 1.0, 0.0])
        if quantity == "linear_compressibility":
            return big_n @ s @ trace
        if quantity == "confined":  # the strains m m, l l and m l zero under their stresses
            lateral = self._lateral(n)
            cross = np.einsum("mia,ab,mb->mi", lateral, s, big_n)
            own = np.einsum("mia,ab,mjb->mij", lateral, s, lateral)
            kept = np.linalg.solve(own, cross[..., None])[..., 0]
            return 1.0 / (nsn - np.einsum("mi,mi->m", cross, kept))
        if self.dimension == 2:
            m = np.column_stack([-n[:, 1], n[:, 0]])
            if quantity == "poisson":
                return -np.einsum("ma,ab,mb->m", self._dyads(m), s, big_n) / nsn
            c, t = n[:, 0], n[:, 1]  # quantity == "shear": P = sqrt(2) sym(n (x) m), unit norm
            p = np.column_stack([-np.sqrt(2.0) * c * t, np.sqrt(2.0) * c * t, c * c - t * t])
            return 1.0 / (2.0 * np.einsum("ma,ab,mb->m", p, s, p))
        if quantity.startswith("shear"):
            a = np.einsum("ijkl,mi,mk->mjl", self._s4, n, n)
            low, high, _, _, _ = _plane_range(a, n)
            if quantity == "shear_min":
                return 1.0 / (4.0 * high)
            if quantity == "shear_max":
                return 1.0 / (4.0 * low)
            return 1.0 / (4.0 * np.sqrt(low * high))
        if quantity.startswith("poisson"):
            if quantity == "poisson_mean":  # (1 - E beta) / 2
                return 0.5 * (1.0 - (big_n @ s @ trace) / nsn)
            b = np.einsum("ijkl,mk,ml->mij", self._s4, n, n)
            low, high, _, _, _ = _plane_range(b, n)
            return -(high if quantity == "poisson_min" else low) / nsn
        return self._wave(quantity, n)

    def _second(self, quantity: str, n: np.ndarray) -> np.ndarray | None:
        name = quantity.split("@")[0]
        if self.dimension != 3 or name not in ("shear_min", "shear_max", "poisson_min",
                                               "poisson_max"):  # fmt: skip
            return None
        if name.startswith("shear"):
            a = np.einsum("ijkl,mi,mk->mjl", self._s4, n, n)
            _, _, low, high, _ = _plane_range(a, n)
            return high if name == "shear_min" else low
        b = np.einsum("ijkl,mk,ml->mij", self._s4, n, n)
        _, _, low, high, _ = _plane_range(b, n)
        return high if name == "poisson_min" else low

    # -- the waves --

    def christoffel(self, directions) -> np.ndarray:
        """The Christoffel tensors ``Gamma_ik = C_ijkl n_j n_l`` along the directions (m x 3 x
        3, or 3 x 3 for one direction)."""
        if self.dimension != 3:
            raise ValueError("the waves of a tensor in space")
        n, single = _unit(directions, 3)
        out = np.einsum("ijkl,mj,ml->mik", self._c4, n, n)
        return out[0] if single else out

    def _modes(self, n: np.ndarray):
        if self.dimension != 3 or self.density is None:
            raise ValueError("the waves of a tensor in space with its density (density=...)")
        gamma = np.einsum("ijkl,mj,ml->mik", self._c4, n, n)
        w, v = np.linalg.eigh(0.5 * (gamma + np.swapaxes(gamma, 1, 2)))
        return np.sqrt(np.maximum(w, 0.0) / self.density), v

    def velocities(self, directions) -> np.ndarray:
        """The phase velocities of the waves ``p``, ``s1``, ``s2`` (the fastest first) along
        the directions (m x 3, or 3 for one direction)."""
        n, single = _unit(directions, self.dimension)
        speed, _ = self._modes(n)
        out = speed[:, [MODES[m] for m in MODES]]
        return out[0] if single else out

    def polarizations(self, directions) -> np.ndarray:
        """The unit polarizations of the waves ``p``, ``s1``, ``s2`` along the directions (m x
        3 x 3, a row per wave; 3 x 3 for one direction), defined up to their sign (and in the
        plane of two waves of one speed)."""
        n, single = _unit(directions, self.dimension)
        _, vectors = self._modes(n)
        out = np.swapaxes(vectors[:, :, [MODES[m] for m in MODES]], 1, 2)
        return out[0] if single else out

    def group_velocities(self, directions) -> np.ndarray:
        """The group velocities (vectors) of the waves ``p``, ``s1``, ``s2`` along the
        directions of their wave normals (m x 3 x 3, a row per wave)."""
        n, single = _unit(directions, self.dimension)
        out = np.stack([self._group(n, MODES[m]) for m in MODES], axis=1)
        return out[0] if single else out

    def _group(self, n: np.ndarray, index: int) -> np.ndarray:
        speed, vectors = self._modes(n)
        p = vectors[:, :, index]
        v = speed[:, index]
        return np.einsum("ijkl,mi,mk,ml->mj", self._c4, p, p, n) / (self.density * v)[:, None]

    def _wave(self, quantity: str, n: np.ndarray) -> np.ndarray:
        kind, mode = quantity.rsplit("_", 1)
        index = MODES[mode]
        if kind in ("velocity", "slowness"):
            speed = self._modes(n)[0][:, index]
            return speed if kind == "velocity" else 1.0 / speed
        group = self._group(n, index)
        size = np.linalg.norm(group, axis=1)
        if kind == "group_velocity":
            return size
        along = np.einsum("mj,mj->m", group, n)
        return np.degrees(np.arctan2(np.linalg.norm(np.cross(group, n), axis=1), along))

    # -- the anisotropy --

    def anisotropy(self, *, subdivisions: int = 4) -> dict[str, float]:
        """The anisotropy of the tensor: in space, the Voigt and Reuss bulk and shear moduli,
        the universal anisotropy index ``A_U = 5 G_V / G_R + K_V / K_R - 6`` (Ranganathan &
        Ostoja-Starzewski 2008), the Zener ratio ``2 C44 / (C11 - C12)`` of the mean cubic
        part and whether the tensor is cubic in its axes, the log-Euclidean index ``A_L =
        sqrt(ln(K_V / K_R)^2 + 5 ln(G_V / G_R)^2)`` (Kube 2016); in space and in a plane, the
        ratios of the largest to the least Young's and shear moduli (:meth:`extremes`)."""
        out: dict[str, float] = {}
        if self.dimension == 3:
            from morphogen.homogenization.postprocess import anisotropy

            c = self.stiffness
            base = anisotropy(c)
            out.update({k: base[k] for k in ("bulk_voigt", "bulk_reuss", "shear_voigt",
                                             "shear_reuss", "universal_anisotropy",
                                             "zener_ratio")})  # fmt: skip
            out["cubic"] = float(_cubic_in_axes(c))
            out["log_euclidean_anisotropy"] = float(np.sqrt(
                np.log(base["bulk_voigt"] / base["bulk_reuss"]) ** 2
                + 5.0 * np.log(base["shear_voigt"] / base["shear_reuss"]) ** 2))  # fmt: skip
        young = self.extremes("young", subdivisions=subdivisions)
        shear = self.extremes("shear", subdivisions=subdivisions)
        out["young_ratio"] = young.ratio
        out["shear_ratio"] = shear.ratio
        return out

    def _rotated(self, r: np.ndarray):
        if self.dimension == 3:
            c = np.einsum("ia,jb,kc,ld,abcd->ijkl", r, r, r, r, self._c4)
            return ElasticTensor(c, density=self.density)
        q = _plane_rotation(r)  # the Mandel matrix of the rotation of the plane
        return ElasticTensor(q @ self._c @ q.T, notation="mandel", density=self.density)


def _plane_rotation(r: np.ndarray) -> np.ndarray:
    """The Mandel matrix (3 x 3) of the rotation ``r`` of a plane acting on its symmetric
    tensors (``r A r^T``)."""
    out = np.zeros((3, 3))
    for k, (i, j) in enumerate(_PAIRS2):
        unit = np.zeros((2, 2))
        unit[i, j] = unit[j, i] = 1.0 if i == j else 1.0 / np.sqrt(2.0)
        turned = r @ unit @ r.T
        out[:, k] = [turned[0, 0], turned[1, 1], np.sqrt(2.0) * turned[0, 1]]
    return out


def _cubic_in_axes(c: np.ndarray, tol: float = 1e-6) -> bool:
    """Whether a Voigt stiffness is cubic in the axes of its frame."""
    scale = np.abs(c).max()
    same = [c[0, 0], c[1, 1], c[2, 2]], [c[0, 1], c[0, 2], c[1, 2]], [c[3, 3], c[4, 4], c[5, 5]]
    mask = np.ones((6, 6), dtype=bool)
    mask[:3, :3] = False
    mask[[3, 4, 5], [3, 4, 5]] = False
    return bool(
        all(np.ptp(v) <= tol * scale for v in same) and np.abs(c[mask]).max() <= tol * scale
    )


class SecondOrderTensor(DirectionalTensor):
    """A symmetric second-order tensor along the directions (see the module): 3 x 3 (2 x 2 in
    a plane, the symmetric part of the matrix), or its principal values along the axes;
    ``name``: what it is (``conductivity``, ``thermal_expansion``...)."""

    default = "longitudinal"

    def __init__(self, tensor, *, name: str = "tensor"):
        k = np.asarray(tensor, dtype=float)
        if k.ndim == 1 and len(k) in (2, 3):
            k = np.diag(k)
        if k.shape not in ((3, 3), (2, 2)) or not np.all(np.isfinite(k)):
            raise ValueError(
                f"SecondOrderTensor: 3 x 3 or 2 x 2 (or principal values), got {k.shape}"
            )
        self.tensor = 0.5 * (k + k.T)
        self.dimension = len(k)
        self.name = str(name)

    @property
    def quantities(self) -> dict[str, str]:
        return dict(SECOND_ORDER)

    @property
    def summary_quantities(self) -> tuple[str, ...]:
        return ("longitudinal", "transverse")

    def principal(self) -> tuple[np.ndarray, np.ndarray]:
        """The principal values (increasing) and their axes (columns)."""
        return np.linalg.eigh(self.tensor)

    def _values(self, quantity: str, n: np.ndarray) -> np.ndarray:
        kn = n @ self.tensor
        k = np.einsum("mi,mi->m", kn, n)
        if quantity == "longitudinal":
            return k
        return np.linalg.norm(kn - k[:, None] * n, axis=1)

    def _rotated(self, r: np.ndarray):
        return SecondOrderTensor(r @ self.tensor @ r.T, name=self.name)


class ThirdOrderTensor(DirectionalTensor):
    """A third-order tensor symmetric in its last two indices along the directions (see the
    module): the 3 x 6 matrix of its ``form`` (:data:`FORMS`; Voigt order 11 22 33 23 31 12
    of the columns) or the 3 x 3 x 3 tensor ``d_kij``; ``name``: what it is."""

    default = "longitudinal"

    def __init__(self, tensor, *, form: str = "strain", name: str = "piezoelectric"):
        d = np.asarray(tensor, dtype=float)
        if d.shape == (3, 6):
            if form not in FORMS:
                raise ValueError(f"form: one of {FORMS}")
            factor = np.array([1.0, 1.0, 1.0, *([0.5] * 3 if form == "strain" else [1.0] * 3)])
            d = (d * factor)[:, _INDEX3]
        elif d.shape != (3, 3, 3):
            raise ValueError(f"ThirdOrderTensor: 3 x 6 (Voigt) or 3 x 3 x 3, got {d.shape}")
        if not np.all(np.isfinite(d)):
            raise ValueError("ThirdOrderTensor: finite values")
        self.tensor = 0.5 * (d + d.transpose(0, 2, 1))
        self.name = str(name)

    @property
    def quantities(self) -> dict[str, str]:
        return dict(THIRD_ORDER)

    @property
    def summary_quantities(self) -> tuple[str, ...]:
        return ("longitudinal", "transverse")

    def matrix(self, form: str = "strain") -> np.ndarray:
        """The 3 x 6 matrix of the tensor in a ``form`` (:data:`FORMS`)."""
        if form not in FORMS:
            raise ValueError(f"form: one of {FORMS}")
        i = np.array([p[0] for p in _PAIRS3])
        j = np.array([p[1] for p in _PAIRS3])
        factor = np.array([1.0, 1.0, 1.0, *([2.0] * 3 if form == "strain" else [1.0] * 3)])
        return self.tensor[:, i, j] * factor

    def longitudinal(self, directions) -> np.ndarray | float:
        """The longitudinal coefficient ``d(n)`` along the directions."""
        return self.values("longitudinal", directions)

    def transverse(self, n, m) -> np.ndarray | float:
        """The transverse coefficient ``d_kij n_k m_i m_j`` of the unit directions ``m``
        normal to ``n``."""
        n, single = _unit(n, 3)
        m, _ = _unit(m, 3)
        n, m = np.broadcast_arrays(n, m)
        if np.any(np.abs(np.einsum("ij,ij->i", n, m)) > 1e-6):
            raise ValueError("the second directions: normal to the first")
        out = np.einsum("kij,mk,mi,mj->m", self.tensor, n, m, m)
        return float(out[0]) if single else out

    def _odd(self, quantity: str) -> bool:
        return True

    def _values(self, quantity: str, n: np.ndarray) -> np.ndarray:
        if quantity == "longitudinal":
            return np.einsum("kij,mk,mi,mj->m", self.tensor, n, n, n)
        low, high, _, _, mean = _plane_range(np.einsum("kij,mk->mij", self.tensor, n), n)
        return {"transverse_min": low, "transverse_max": high, "transverse_mean": mean}[quantity]

    def _second(self, quantity: str, n: np.ndarray) -> np.ndarray | None:
        name = quantity.split("@")[0]
        if name not in ("transverse_min", "transverse_max"):
            return None
        _, _, low, high, _ = _plane_range(np.einsum("kij,mk->mij", self.tensor, n), n)
        return low if name == "transverse_min" else high

    def _rotated(self, r: np.ndarray):
        d = np.einsum("ka,ib,jc,abc->kij", r, r, r, self.tensor)
        return ThirdOrderTensor(d, name=self.name)


#: The kinds of :func:`directional_tensor`: the elastic tensor, the tensors of transport
#: and expansion of a material (its matrices), and a third-order tensor
KINDS = ("elastic", "conductivity", "electrical_conductivity", "permittivity", "permeability",
         "diffusivity", "expansion", "second_order", "third_order")  # fmt: skip
#: The physics of the transport tensors of a material
_TRANSPORT = {"conductivity": "thermal", "electrical_conductivity": "electrical",
              "permittivity": "dielectric", "permeability": "magnetic",
              "diffusivity": "diffusion"}  # fmt: skip


def directional_tensor(source, kind: str | None = None, *, units=None, density=None,
                       notation: str = "voigt", compliance: bool = False,
                       form: str = "strain") -> DirectionalTensor:  # fmt: skip
    """The tensor of the directional properties of ``source``:

    * a :class:`DirectionalTensor` (returned);
    * an array: 6 x 6 or 3 x 3 x 3 x 3 an elastic tensor (a ``compliance`` if said, in the
      ``notation``), 3 x 6 or 3 x 3 x 3 a third-order tensor (in its ``form``), 3 x 3 or 2 x
      2 a second-order tensor, unless ``kind`` is ``"elastic"`` (a plane stiffness, 3 x 3);
    * a result of :func:`~morphogen.homogenization.apparent.homogenize` (a mapping with its
      ``"tensor"``; a stiffness has its ``"compliance"`` beside it), or of the coupled
      problems (``kind`` the key of the tensor: ``"stiffness"``, ``"d"``, ``"permittivity"``...);
    * a :class:`~morphogen.homogenization.materials.Material`: its stiffness with its
      density, or its tensor of transport or expansion ``kind`` (:data:`KINDS`);
    * the name of a material of the library of materials (:mod:`morphogen.library`), in
      ``units`` (SI by default; ``"GPa"``), the same.

    ``density`` replaces that of the material (the waves)."""
    if isinstance(source, DirectionalTensor):
        return source
    if isinstance(source, str):
        from morphogen.library import material

        source = material(source, units)
    from morphogen.homogenization.materials import Material

    if kind is not None and kind not in KINDS and not isinstance(source, dict):
        raise ValueError(f"kind: one of {', '.join(KINDS)}")
    if isinstance(source, Material):
        kind = kind or "elastic"
        if kind == "elastic":
            rho = density if density is not None else source.density
            return ElasticTensor(source.matrix("elastic"), density=rho)
        if kind == "expansion":
            return SecondOrderTensor(source.expansion_tensor(), name="thermal_expansion")
        if kind not in _TRANSPORT:
            raise ValueError(f"kind of a material: elastic, expansion or {', '.join(_TRANSPORT)}")
        return SecondOrderTensor(source.matrix(_TRANSPORT[kind]), name=kind)
    if isinstance(source, dict):
        key = kind if kind in source else ("tensor" if "tensor" in source else "stiffness")
        if key not in source:
            raise ValueError(
                f"a result: with its 'tensor' (or the key {kind!r}), got {list(source)}"
            )
        value = np.asarray(source[key], dtype=float)
        elastic = key in ("stiffness", "compliance") or "compliance" in source or kind == "elastic"
        if value.shape in ((3, 3), (2, 2)) and not elastic:
            return SecondOrderTensor(value, name=kind or "tensor")
        if value.shape in ((3, 6), (3, 3, 3)):
            return ThirdOrderTensor(value, form=form, name=key)
        return ElasticTensor(**{"compliance" if key == "compliance" else "stiffness": value},
                             density=density)  # fmt: skip
    value = np.asarray(source, dtype=float)
    if value.shape in ((6, 6), (3, 3, 3, 3)) or (value.shape == (3, 3) and kind == "elastic"):
        if compliance:
            return ElasticTensor(compliance=value, notation=notation, density=density)
        return ElasticTensor(value, notation=notation, density=density)
    if value.shape in ((3, 6), (3, 3, 3)):
        return ThirdOrderTensor(value, form=form, name=kind or "third_order")
    if value.shape in ((3, 3), (2, 2)) or (value.ndim == 1 and len(value) in (2, 3)):
        return SecondOrderTensor(value, name=kind or "tensor")
    raise ValueError(f"a tensor of shape {value.shape}: 6 x 6, 3 x 3 x 3 x 3, 3 x 6, 3 x 3 x 3, "
                     "3 x 3 or 2 x 2")  # fmt: skip


__all__ = [
    "DIMENSIONS",
    "ELASTIC",
    "FAMILIES",
    "FORMS",
    "KINDS",
    "LABELS",
    "MODES",
    "NOTATIONS",
    "PLANES",
    "PLANE_ELASTIC",
    "SECOND_ORDER",
    "THIRD_ORDER",
    "WAVES",
    "DirectionalSurface",
    "DirectionalTensor",
    "ElasticTensor",
    "Extremes",
    "SecondOrderTensor",
    "Section",
    "ThirdOrderTensor",
    "direction_label",
    "directional_tensor",
    "sphere_mesh",
]
