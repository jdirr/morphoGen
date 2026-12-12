"""Rough struts: the surfaces of the struts as printed, self-affine random fields around
their axes (Cadart et al. 2026, with the rough surfaces of Iteney et al. 2024), voxelized for
the homogenization of their cells and their surfaces (STL).

**The surface.** A strut of length ``L`` and radius ``r`` has the surface ``ρ = r₀ + h(s,
θ)`` (``s`` along its axis, ``θ`` around it), ``h`` a sum of Fourier modes::

    h(s, θ) = Σ a_mn cos(2π m s / L + n θ + φ_mn),   0 <= m <= M,  |n| <= N,

(``n >= 1`` for ``m = 0``) of random phases ``φ`` and amplitudes ``a_mn = A ξ_mn |q_mn|^-(1+H)``
(``ξ`` normal, ``q_mn = (2π m / L, n / r)``): the power spectral density of a self-affine
surface of Hurst exponent ``H``, ``∝ |q|^-2(1+H)``, scaled so that the root mean square of
``h`` over the strut is ``Sq`` exactly (``Sq² = Σ a² / 2``). Every strut has its own field,
drawn from the seed and its index, the images of a strut of a periodic cell the same.

**The density.** The volume of the strut is ``π L (r₀² + Sq²)``: ``keep="volume"`` takes
``r₀ = √(r² - Sq²)`` (the volume, hence the density, of the smooth strut: the effect of the
roughness alone), ``keep="radius"`` takes ``r₀ = r`` (the material added). Spheres of the
largest ``r₀`` of their struts fill the joints.

**The image.** On a grid of voxels, the function ``ρ - r₀ - h`` (negative inside; the
distance to the smooth surface, not to the rough one) of each strut where ``0 <= s <= L``,
that of the spheres of the joints, and their minimum: a level set for surfaces, or the
phases (1 the struts). A periodic structure gives its periodic cell
(:func:`~morphogen.lattices.analysis.periodic_cell`), each strut once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from morphogen.lattices.analysis import local_axes, periodic_cell

#: What the roughness keeps of the smooth strut
KEEPS = ("volume", "radius")
#: The fields of the images
FIELDS = ("phase", "level_set")


@dataclass(frozen=True)
class Roughness:
    """A self-affine roughness of the struts (see the module): its root mean square
    ``sq`` (a length), its Hurst exponent ``hurst`` (0 to 1), the largest orders of its
    modes along the struts and around them (``modes``: ``(M, N)``) and what it keeps of
    the smooth struts (``keep``, :data:`KEEPS`)."""

    sq: float
    hurst: float = 0.8
    modes: tuple = (12, 8)
    keep: str = "volume"

    def __post_init__(self):
        if not self.sq >= 0:
            raise ValueError("roughness: sq >= 0")
        if not 0.0 < self.hurst < 1.0:
            raise ValueError("roughness: hurst in (0, 1)")
        m, n = (int(v) for v in self.modes)
        if m < 0 or n < 0 or m + n == 0:
            raise ValueError("roughness: modes (M, N) >= 0, not both 0")
        if self.keep not in KEEPS:
            raise ValueError(f"roughness: keep one of {', '.join(KEEPS)}")

    def core(self, radius) -> np.ndarray:
        """The radius ``r₀`` of the cores of struts of ``radius``."""
        r = np.asarray(radius, dtype=float)
        if self.keep == "radius":
            return r
        if np.any(r <= self.sq):
            raise ValueError("roughness: sq below the radii of the struts (keep='volume')")
        return np.sqrt(r**2 - self.sq**2)

    def coefficients(self, length: float, radius: float, rng) -> np.ndarray:
        """The complex amplitudes ``a e^{iφ}`` of the modes of a strut ((M + 1) x (2N +
        1), ``n`` from ``-N`` to ``N``)."""
        mm, nn = (int(v) for v in self.modes)
        m = np.arange(mm + 1)[:, None]
        n = np.arange(-nn, nn + 1)[None, :]
        keep = (m > 0) | (n > 0)
        q = np.hypot(2.0 * np.pi * m / float(length), n / float(radius))
        with np.errstate(divide="ignore"):
            a = np.where(keep, rng.standard_normal(q.shape) * q ** -(1.0 + self.hurst), 0.0)
        phase = rng.uniform(0.0, 2.0 * np.pi, q.shape)
        rms = np.sqrt(0.5 * np.sum(a**2))
        a = a * (self.sq / rms) if rms > 0 else a
        return a * np.exp(1j * phase)

    def height(self, coefficients, s, theta, length: float) -> np.ndarray:
        """``h(s, θ)`` of a strut of ``length`` and mode ``coefficients``."""
        mm = coefficients.shape[0] - 1
        nn = (coefficients.shape[1] - 1) // 2
        es = np.exp(2j * np.pi * np.outer(s / float(length), np.arange(mm + 1)))
        et = np.exp(1j * np.outer(theta, np.arange(-nn, nn + 1)))
        return np.real(np.sum((es @ coefficients) * et, axis=1))


def _grid(lower, upper, voxel_size, shape):
    size = np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)
    if voxel_size is None:
        n = int(shape)
        h = float(size.max()) / n
    else:
        h = float(voxel_size)
    dims = np.maximum(1, np.round(size / h).astype(int))
    spacing = size / dims
    return np.asarray(lower, dtype=float), spacing, dims


class _Canvas:
    """A grid of voxels on which level values are drawn: each voxel keeps the least value
    scattered on it (clipped to ``band`` around the surfaces), its indices wrapped when the
    grid is periodic, dropped outside it otherwise."""

    def __init__(self, origin, spacing, dims, periodic: bool, band: float):
        self.origin = np.asarray(origin, dtype=float)
        self.spacing = np.asarray(spacing, dtype=float)
        self.dims = np.asarray(dims, dtype=int)
        self.periodic = bool(periodic)
        self.band = float(band)
        self.data = np.full(tuple(self.dims), np.float32(band))

    def candidates(self, lo, hi):
        """The indices of the voxels whose centres may lie in the box ``[lo, hi]`` (unwrapped)
        and their centres."""
        i0 = np.floor((lo - self.origin) / self.spacing - 0.5).astype(int)
        i1 = np.ceil((hi - self.origin) / self.spacing - 0.5).astype(int)
        ranges = [np.arange(a, b + 1) for a, b in zip(i0, i1, strict=True)]
        idx = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3)
        return idx, self.origin + (idx + 0.5) * self.spacing

    def scatter(self, idx, values) -> None:
        """Draws ``values`` on the voxels ``idx`` (their minimum with the values there)."""
        if self.periodic:
            idx = np.mod(idx, self.dims)
        else:
            ok = np.all((idx >= 0) & (idx < self.dims), axis=1)
            idx, values = idx[ok], values[ok]
        flat = np.ravel_multi_index(idx.T, tuple(self.dims))
        view = self.data.reshape(-1)
        np.minimum.at(view, flat, np.clip(values, -self.band, self.band).astype(np.float32))

    def spheres(self, centres, radii, shift=None) -> None:
        """Draws the distances to the spheres of ``centres`` and ``radii`` (``shift``: a
        function of the points, those of the stair steps, or None)."""
        for p, r in zip(np.asarray(centres, dtype=float), np.asarray(radii, dtype=float),
                        strict=True):  # fmt: skip
            if r <= 0:
                continue
            idx, points = self.candidates(p - r - self.band, p + r + self.band)
            if shift is not None:
                points = shift(points)
            dist = np.linalg.norm(points - p, axis=1) - r
            near = dist <= self.band
            self.scatter(idx[near], dist[near])


def _joint_radii(nodes, struts, core) -> np.ndarray:
    """The radius of the sphere of each node: the largest ``core`` of its struts (0 for
    the nodes of no strut)."""
    out = np.zeros(len(nodes))
    for end in (0, 1):
        np.maximum.at(out, np.asarray(struts)[:, end], np.asarray(core, dtype=float))
    return out


def rough_image(
    structure,
    roughness: Roughness,
    *,
    shape: int = 96,
    voxel_size: float | None = None,
    periodic: bool = False,
    seed: int = 0,
    field: str = "phase",
):
    """The voxel image of the struts of ``structure`` with ``roughness`` (see the module):
    ``shape`` voxels along the longest edge of its box (or cubic voxels of ``voxel_size``),
    its periodic cell (``periodic``; the box of its cells) or its struts in their box,
    the fields of the struts drawn from ``seed``; ``field``: the ``phase`` (uint8, 1 the
    struts) or the ``level_set`` (negative inside). A
    :class:`~morphogen.image.VoxelImage`."""
    from morphogen.domain import Domain, Grid
    from morphogen.image import VoxelImage

    if field not in FIELDS:
        raise ValueError(f"field: one of {', '.join(FIELDS)}")
    if periodic:
        cell = periodic_cell(structure)
        nodes, struts, vectors = cell.nodes, cell.struts, cell.vectors
        radii = structure.radii[cell.source]
        lower, upper = structure.lower, structure.upper
    else:
        keep = structure.radii > 0
        nodes, struts = structure.nodes, structure.struts[keep]
        vectors = nodes[struts[:, 1]] - nodes[struts[:, 0]]
        radii = structure.radii[keep]
        lower, upper = structure.bounds()
        lower, upper = lower - 3.0 * roughness.sq, upper + 3.0 * roughness.sq
    origin, spacing, dims = _grid(lower, upper, voxel_size, shape)
    core = roughness.core(radii)
    canvas = _Canvas(origin, spacing, dims, periodic, 4.0 * float(spacing.max()))
    band = canvas.band
    axes, lengths = local_axes(vectors)

    for k, (pair, v) in enumerate(zip(struts, vectors, strict=True)):
        a = nodes[pair[0]]
        length = lengths[k]
        rng = np.random.default_rng([int(seed), k])
        coefficients = roughness.coefficients(length, radii[k], rng)
        reach = core[k] + float(np.abs(coefficients).sum()) + band
        ends = np.stack([a, a + v])
        idx, points = canvas.candidates(ends.min(axis=0) - reach, ends.max(axis=0) + reach)
        d = points - a
        t, e1, e2 = axes[k, 0], axes[k, 1], axes[k, 2]
        s = d @ t
        across = d - np.outer(s, t)
        rho = np.linalg.norm(across, axis=1)
        near = (s >= 0) & (s <= length) & (rho <= reach)
        if not near.any():
            continue
        theta = np.arctan2(across[near] @ e2, across[near] @ e1)
        h = roughness.height(coefficients, s[near], theta, length)
        canvas.scatter(idx[near], rho[near] - core[k] - h)
    # the joints: spheres of the largest core of their struts
    canvas.spheres(nodes, _joint_radii(nodes, struts, core))
    data = canvas.data
    domain = Domain(size=tuple(spacing * dims), origin=tuple(origin), periodic=bool(periodic))
    grid = Grid(domain, tuple(int(v) for v in dims))
    metadata = {
        "model": "rough_struts",
        "sq": roughness.sq,
        "hurst": roughness.hurst,
        "modes": list(roughness.modes),
        "keep": roughness.keep,
        "seed": int(seed),
    }
    if field == "level_set":
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=metadata)
    return VoxelImage.from_grid((data < 0).astype(np.uint8), grid, metadata=metadata)


def rough_stiffness(
    structure,
    material,
    roughness: Roughness,
    *,
    units=None,
    shape: int = 96,
    seeds=(0,),
    tol: float = 1e-6,
) -> list[dict]:
    """The effective stiffness of the periodic cell of ``structure`` with rough struts
    (FFT solver on the voxel images of :func:`rough_image`, the pores void): for each of
    ``seeds``, the relative density of the image, the engineering constants and the
    stiffness (6 x 6)."""
    from morphogen.homogenization import VOID, Material, homogenize
    from morphogen.lattices.analysis import material_values

    young, poisson, _ = material_values(material, units)
    solid = Material(young=young, poisson=poisson)
    out = []
    for seed in seeds:
        image = rough_image(structure, roughness, shape=shape, periodic=True, seed=seed)
        res = homogenize(image, {0: VOID, 1: solid}, properties=["stiffness"], tol=tol)
        stiff = res["stiffness.periodic"]
        row = {"seed": int(seed), "density": float(image.data.mean())}
        row.update({k: float(stiff[k]) for k in ("E1", "E2", "E3", "G23", "G31", "G12")})
        row["stiffness"] = np.asarray(stiff["tensor"], dtype=float).tolist()
        out.append(row)
    return out
