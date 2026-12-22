"""The orientation of fibres in a voxel image by the structure tensor (Bigün & Granlund 1987;
Krause et al. 2010 for short-fibre and woven composites; Jeppesen et al. 2021 for
unidirectional ones): the direction of the fibres at each voxel, the
angles of their misalignment, their orientation tensors, the laws of morphoGen fitted to
them, and the bounds of the stiffness of a ply of these fibres.

The grey levels ``I`` of the image (a scan, or the phases of a realization) vary across the
fibres and little along them. Their gradient, by Gaussian derivatives at the scale ``sigma``
of the noise (``noise_scale``), gives at each voxel the outer product ``grad I grad I``,
averaged by a Gaussian window of the integration scale ``rho`` (``integration_scale``)::

    S = G_rho * (grad G_sigma * I)(grad G_sigma * I)^T

The fibre direction is the eigenvector of ``S`` of the smallest eigenvalue: the direction
along which the grey levels vary least. The scales are lengths of the image (its spacing
may differ along the axes); the gradient is that of physical space, so that the directions
are too. The sampled derivative of a narrow Gaussian underestimates slopes (by 14 % at half
a voxel), so that each is divided by its response to a unit ramp: the gradient is exact on
linear fields, and anisotropic voxels do not turn the directions. The tensor is computed by
slabs of the first axis, each padded by the reach of the two filters (four standard
deviations of each, plus one voxel), so that the result does not depend on the slabs;
periodic images wrap around their faces, others repeat their edge voxels.

The directions of the voxels of a mask (the fibres of a segmented image, or all of them)
give the orientation tensors ``a2 = <u u>`` and ``a4 = <u u u u>``, the mean direction (the
eigenvector of ``a2`` of the largest eigenvalue), the angles of each voxel to it (the
misalignment, its RMS and its law), the signed angles of their projections on two planes
through it (in a ply, in its plane and through its thickness), and the laws of
:mod:`morphogen.orientations` fitted to them (:func:`morphogen.orientations.fit_orientation`).

A transversely isotropic ply whose fibres follow these directions is bounded by Voigt's
average of its stiffness over them (uniform strain) and Reuss's of its compliance (uniform
stress). Both depend on the directions only through ``a2`` and ``a4`` (Advani & Tucker
1987): a transversely isotropic tensor of axis ``p`` is::

    C_ijkl = B1 p_i p_j p_k p_l + B2 (p_i p_j d_kl + d_ij p_k p_l)
             + B3 (p_i p_k d_jl + p_i p_l d_jk + p_j p_k d_il + p_j p_l d_ik)
             + B4 d_ij d_kl + B5 (d_ik d_jl + d_il d_jk)

with ``B4 = C2233``, ``B5 = C2323``, ``B2 = C1122 - C2233``, ``B3 = C1212 - C2323`` and
``B1 = C1111 - 2 B2 - 4 B3 - B4 - 2 B5`` (axis 1 along ``p``), so that its mean replaces
``p p`` by ``a2`` and ``p p p p`` by ``a4``. The same holds for the compliance tensor.

Typical use::

    from morphogen.analysis.fibre_orientation import fibre_orientation

    o = fibre_orientation(scan, mask=fibres, noise_scale=1.0, integration_scale=4.0)
    o.mean_direction, o.misalignment          # the mean axis, the RMS angle (degrees)
    o.fit("von_mises_fisher").law             # a law of morphoGen for the fibre models
    o.ply_bounds(stiffness)                   # Voigt and Reuss stiffness of the ply
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from morphogen.image import VoxelImage
from morphogen.orientations import OrientationFit, fit_orientation, orientation_tensors

#: The truncation of the Gaussian filters, in standard deviations
TRUNCATE = 4.0
#: The components of the structure tensor along the first axis of its array (Voigt's order)
COMPONENTS = ("xx", "yy", "zz", "yz", "xz", "xy")
_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
#: The voxels whose tensors are decomposed together (the memory of a batch)
_BATCH = 500_000


def _data(image) -> tuple[np.ndarray, np.ndarray, bool]:
    if isinstance(image, VoxelImage):
        return np.asarray(image.data), np.asarray(image.spacing, float), bool(image.periodic)
    data = np.asarray(image)
    if data.ndim != 3:
        raise ValueError(f"fibre orientation: a 3D image, got shape {data.shape}")
    return data, np.ones(3), False


def _scales(noise_scale, integration_scale, spacing) -> tuple[np.ndarray, np.ndarray]:
    h = float(spacing.min())
    sigma = h if noise_scale is None else float(noise_scale)
    rho = 4.0 * h if integration_scale is None else float(integration_scale)
    if not (sigma > 0.0 and rho > 0.0):
        raise ValueError("fibre orientation: positive noise and integration scales")
    return sigma / spacing, rho / spacing


def _reach(s: float) -> int:
    return int(TRUNCATE * s + 0.5)


def _ramp(s: float) -> float:
    """The response of the sampled derivative of a Gaussian of ``s`` voxels to a unit ramp
    (0.86 at half a voxel, 0.99993 at one): the gradient is divided by it, so that it is
    exact on linear fields at any scale."""
    k = _reach(s)
    x = np.arange(-k, k + 1, dtype=float)
    return float(ndimage.gaussian_filter1d(x, s, order=1, truncate=TRUNCATE, mode="nearest")[k])


def _slab_tensor(block: np.ndarray, sig: np.ndarray, rho: np.ndarray, spacing: np.ndarray,
                 modes) -> np.ndarray:  # fmt: skip
    """The six components of the structure tensor of a block (float32)."""
    grads = []
    for a in range(3):
        order = [0, 0, 0]
        order[a] = 1
        g = ndimage.gaussian_filter(block, sig, order=order, mode=modes, truncate=TRUNCATE,
                                    output=np.float32)  # fmt: skip
        grads.append(g / np.float32(spacing[a] * _ramp(float(sig[a]))))
    out = np.empty((6, *block.shape), dtype=np.float32)
    for k, (i, j) in enumerate(_PAIRS):
        ndimage.gaussian_filter(grads[i] * grads[j], rho, mode=modes, truncate=TRUNCATE,
                                output=out[k])  # fmt: skip
    return out


def _slabs(data: np.ndarray, sig, rho, spacing, periodic: bool, slab: int):
    """The structure tensor slab by slab along the first axis: ``(start, stop, tensor)``."""
    n = data.shape[0]
    halo = _reach(sig[0]) + _reach(rho[0]) + 1
    modes = ["nearest" if not periodic else "wrap"] * 3
    modes[0] = "nearest"  # the halo holds the neighbours along the first axis
    slab = max(1, int(slab))
    for start in range(0, n, slab):
        stop = min(n, start + slab)
        if periodic:
            idx = np.arange(start - halo, stop + halo) % n
            lo, hi = halo, halo + stop - start
        else:
            a, b = max(0, start - halo), min(n, stop + halo)
            idx = np.arange(a, b)
            lo, hi = start - a, start - a + stop - start
        block = np.ascontiguousarray(data[idx], dtype=np.float32)
        yield start, stop, _slab_tensor(block, sig, rho, spacing, modes)[:, lo:hi]


def structure_tensor(image, *, noise_scale: float | None = None,
                     integration_scale: float | None = None, periodic: bool | None = None,
                     slab: int = 64) -> np.ndarray:  # fmt: skip
    """The structure tensor of a 3D image, ``(6, nx, ny, nz)`` float32, its components in
    the order of :data:`COMPONENTS` (Voigt's): Gaussian derivatives at ``noise_scale``,
    their products averaged at ``integration_scale`` (lengths of the image; by default
    one and four of its smallest voxel edges), periodic if the image is (or ``periodic``),
    computed by ``slab`` planes of the first axis at a time."""
    data, spacing, per = _data(image)
    per = per if periodic is None else bool(periodic)
    sig, rho = _scales(noise_scale, integration_scale, spacing)
    out = np.empty((6, *data.shape), dtype=np.float32)
    for start, stop, t in _slabs(data, sig, rho, spacing, per, slab):
        out[:, start:stop] = t
    return out


def _tensor_matrix(t: np.ndarray) -> np.ndarray:
    """3 x 3 matrices (n, 3, 3) of tensors given by their six components (6, n)."""
    m = np.empty((t.shape[1], 3, 3))
    for k, (i, j) in enumerate(_PAIRS):
        m[:, i, j] = m[:, j, i] = t[k]
    return m


def _mask_of(mask, data: np.ndarray) -> np.ndarray:
    if mask is None:
        return np.ones(data.shape, bool)
    if isinstance(mask, VoxelImage):
        mask = mask.data
    if np.isscalar(mask) and not isinstance(mask, (bool, np.bool_)):
        return data == mask
    m = np.asarray(mask, dtype=bool)
    if m.shape != data.shape:
        raise ValueError(f"fibre orientation: a mask of the image's shape {data.shape}")
    return m


def _transverse(d: np.ndarray, reference) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors normal to ``d``: the first the projection of ``reference`` (by
    default the axis of the image least aligned with ``d``), the second ``d x e1``."""
    if reference is None:
        reference = np.eye(3)[int(np.argmin(np.abs(d)))]
    r = np.asarray(reference, float)
    e1 = r - (r @ d) * d
    norm = np.linalg.norm(e1)
    if norm < 1e-9:
        raise ValueError("fibre orientation: a reference direction not along the fibres")
    e1 /= norm
    return e1, np.cross(d, e1)


@dataclass
class FibreOrientation:
    """The fibre directions of the voxels of a mask: ``directions`` (n x 3, unit, in the
    axes x, y, z of the image, their signs turned towards the mean direction), the
    ``voxels`` (n x 3 indices), the ``eigenvalues`` of their structure tensors (n x 3,
    increasing), the ``shape`` and ``spacing`` of the image and the scales used."""

    directions: np.ndarray
    voxels: np.ndarray
    eigenvalues: np.ndarray
    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    noise_scale: float
    integration_scale: float
    _tensors: tuple | None = field(default=None, repr=False)

    @property
    def count(self) -> int:
        return len(self.directions)

    def tensors(self) -> tuple[np.ndarray, np.ndarray]:
        """The orientation tensors ``a2`` and ``a4`` of the directions (each voxel one)."""
        if self._tensors is None:
            self._tensors = orientation_tensors(self.directions)
        return self._tensors

    @property
    def a2(self) -> np.ndarray:
        return self.tensors()[0]

    @property
    def a4(self) -> np.ndarray:
        return self.tensors()[1]

    @property
    def mean_direction(self) -> np.ndarray:
        """The principal axis of ``a2`` (largest eigenvalue), its largest component
        positive."""
        d = np.linalg.eigh(self.a2)[1][:, 2]
        return d if d[np.argmax(np.abs(d))] > 0 else -d

    def angles(self, direction=None) -> np.ndarray:
        """The angle (degrees, [0, 90]) of each voxel's direction to ``direction`` (by
        default the mean direction)."""
        d = self.mean_direction if direction is None else np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        return np.degrees(np.arccos(np.clip(np.abs(self.directions @ d), 0.0, 1.0)))

    @property
    def misalignment(self) -> float:
        """The RMS angle (degrees) of the directions to the mean direction."""
        return float(np.sqrt(np.mean(self.angles() ** 2)))

    def tilts(self, reference=None, direction=None) -> tuple[np.ndarray, np.ndarray]:
        """The signed angles (degrees) of each direction projected on two planes through
        ``direction`` (by default the mean direction): the plane holding ``reference``
        (by default the axis of the image least aligned with the fibres) and the plane
        normal to it. For a ply, with ``reference`` its normal: the misalignment through
        the thickness, then in the plane of the ply."""
        d = self.mean_direction if direction is None else np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        e1, e2 = _transverse(d, reference)
        u = self.directions * np.sign(self.directions @ d)[:, None]
        along = u @ d
        return (np.degrees(np.arctan2(u @ e1, along)), np.degrees(np.arctan2(u @ e2, along)))

    def histogram(self, bins=None, direction=None) -> tuple[np.ndarray, np.ndarray]:
        """The law of the angles to ``direction``: probabilities of the bins (by default
        of 0.1 degree up to the largest angle) and their edges."""
        a = self.angles(direction)
        if bins is None:
            bins = np.arange(0.0, max(0.1, a.max()) + 0.1, 0.1)
        counts, edges = np.histogram(a, bins=bins)
        return counts / max(1, len(a)), edges

    def field(self) -> np.ndarray:
        """The directions as an array ``(nx, ny, nz, 3)``, NaN outside the mask."""
        out = np.full((*self.shape, 3), np.nan)
        i, j, k = self.voxels.T
        out[i, j, k] = self.directions
        return out

    def fit(self, law: str = "von_mises_fisher", *, axis=None, sample: int = 200_000,
            seed: int = 0) -> OrientationFit:  # fmt: skip
        """A law of :mod:`morphogen.orientations` fitted to the directions by maximum
        likelihood (:func:`~morphogen.orientations.fit_orientation`), on at most ``sample``
        voxels drawn without replacement (from ``seed``)."""
        u = self.directions
        if len(u) > sample:
            u = u[np.random.default_rng(seed).choice(len(u), sample, replace=False)]
        return fit_orientation(u, law, axis=axis)

    def ply_bounds(self, stiffness) -> dict[str, np.ndarray]:
        """Voigt's and Reuss's stiffness (6 x 6, Voigt's notation, the axes of the image) of
        a transversely isotropic ply whose fibres follow the directions: its ``stiffness``
        (6 x 6, its fibres along x, Voigt's order 11, 22, 33, 23, 31, 12), or a ply of
        constants ``E1``, ``E2``, ``G12``, ``nu12``, ``G23`` (a
        :class:`~morphogen.laminates.plies.Ply`)."""
        return orientation_average(_ply_stiffness(stiffness), self.a2, self.a4)

    def summary(self) -> dict[str, float]:
        """Flat numbers: the voxels, the mean direction, the RMS, median and 95th percentile
        of the misalignment and the standard deviations of the two :meth:`tilts` (degrees,
        as Jeppesen et al. 2021 report theirs), the eigenvalues of ``a2`` (decreasing)."""
        d = self.mean_direction
        a = self.angles()
        ev = np.sort(np.linalg.eigvalsh(self.a2))[::-1]
        out = {"orientation_voxels": float(self.count)}
        out.update({f"mean_direction_{c}": float(v) for c, v in zip("xyz", d, strict=True)})
        out["misalignment_rms"] = float(np.sqrt(np.mean(a**2)))
        out["misalignment_median"] = float(np.median(a))
        out["misalignment_p95"] = float(np.percentile(a, 95.0))
        first, second = self.tilts()
        out["tilt_sd_1"], out["tilt_sd_2"] = float(np.std(first)), float(np.std(second))
        out.update({f"a2_{i + 1}": float(v) for i, v in enumerate(ev)})
        return out


def fibre_orientation(image, *, mask=None, noise_scale: float | None = None,
                      integration_scale: float | None = None, periodic: bool | None = None,
                      trim: bool = False, slab: int = 64) -> FibreOrientation:  # fmt: skip
    """The fibre direction of each voxel of ``mask`` (a boolean array or image of the
    image's shape, a phase of a phase image, or all voxels), the eigenvector of the
    smallest eigenvalue of the structure tensor (:func:`structure_tensor`, same scales and
    slabs). With ``trim``, a non-periodic image loses the voxels within the reach of the
    two filters of its faces, where the edge voxels repeated stand for what lies beyond
    (the ends of a specimen scanned whole, the edges of a region cut from a scan)."""
    data, spacing, per = _data(image)
    per = per if periodic is None else bool(periodic)
    sig, rho = _scales(noise_scale, integration_scale, spacing)
    keep = _mask_of(mask, data)
    if trim and not per:
        keep = keep.copy()
        for a in range(3):
            m = min(data.shape[a], _reach(sig[a]) + _reach(rho[a]) + 1)
            index = [slice(None)] * 3
            index[a] = slice(0, m)
            keep[tuple(index)] = False
            index[a] = slice(data.shape[a] - m, data.shape[a])
            keep[tuple(index)] = False
    dirs, vox, vals = [], [], []
    for start, stop, t in _slabs(data, sig, rho, spacing, per, slab):
        sel = keep[start:stop]
        if not sel.any():
            continue
        idx = np.argwhere(sel)
        comps = t[:, sel]
        for b in range(0, len(idx), _BATCH):
            w, v = np.linalg.eigh(_tensor_matrix(comps[:, b : b + _BATCH]))
            dirs.append(v[:, :, 0])
            vals.append(w)
        idx[:, 0] += start
        vox.append(idx)
    if not dirs:
        raise ValueError("fibre orientation: the mask selects no voxel")
    u = np.concatenate(dirs)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    out = FibreOrientation(
        directions=u,
        voxels=np.concatenate(vox),
        eigenvalues=np.concatenate(vals),
        shape=tuple(int(n) for n in data.shape),
        spacing=tuple(float(h) for h in spacing),
        noise_scale=float(sig[0] * spacing[0]),
        integration_scale=float(rho[0] * spacing[0]),
    )
    d = out.mean_direction
    out.directions *= np.where(u @ d < 0.0, -1.0, 1.0)[:, None]
    return out


# -- the bounds of a ply ---------------------------------------------------------------------

_VOIGT_INDEX = np.empty((3, 3), dtype=np.int64)
for _k, (_i, _j) in enumerate(_PAIRS):
    _VOIGT_INDEX[_i, _j] = _VOIGT_INDEX[_j, _i] = _k
_MANDEL = np.array([1.0, 1.0, 1.0, math.sqrt(2.0), math.sqrt(2.0), math.sqrt(2.0)])


def _tensor4(d: np.ndarray) -> np.ndarray:
    return np.asarray(d, float)[_VOIGT_INDEX[:, :, None, None], _VOIGT_INDEX[None, None, :, :]]


def _voigt(c: np.ndarray) -> np.ndarray:
    i0 = np.array([i for i, _ in _PAIRS])
    i1 = np.array([j for _, j in _PAIRS])
    return c[i0[:, None], i1[:, None], i0[None, :], i1[None, :]]


def _ply_stiffness(ply) -> np.ndarray:
    if hasattr(ply, "E1"):
        keys = ("E1", "E2", "G12", "nu12", "G23")
        e1, e2, g12, nu12, g23 = (float(getattr(ply, k)) for k in keys)
        nu23 = e2 / (2.0 * g23) - 1.0
        s = np.zeros((6, 6))
        s[0, 0], s[1, 1], s[2, 2] = 1.0 / e1, 1.0 / e2, 1.0 / e2
        s[0, 1] = s[1, 0] = s[0, 2] = s[2, 0] = -nu12 / e1
        s[1, 2] = s[2, 1] = -nu23 / e2
        s[3, 3], s[4, 4], s[5, 5] = 1.0 / g23, 1.0 / g12, 1.0 / g12
        return np.linalg.inv(s)
    c = np.asarray(ply, float)
    if c.shape != (6, 6):
        raise ValueError(
            "ply bounds: a 6 x 6 stiffness or a ply of constants E1, E2, G12, nu12, G23"
        )
    c = 0.5 * (c + c.T)
    # transversely isotropic about x: C22 = C33, C12 = C13, C55 = C66, C44 = (C22 - C23)/2
    pairs = ((c[1, 1], c[2, 2]), (c[0, 1], c[0, 2]), (c[4, 4], c[5, 5]),
             (c[3, 3], 0.5 * (c[1, 1] - c[1, 2])))  # fmt: skip
    off = [c[i, j] for i in range(6) for j in range(6) if i != j and not (i < 3 and j < 3)]
    tol = 1e-6 * float(np.abs(c).max())
    if any(abs(a - b) > tol for a, b in pairs) or max(abs(x) for x in off) > tol:
        raise ValueError("ply bounds: the stiffness must be transversely isotropic about x")
    return c


def ti_invariants(tensor: np.ndarray) -> np.ndarray:
    """``B1`` to ``B5`` of a transversely isotropic fourth-order tensor of axis x (3 x 3 x 3
    x 3; see the module), from its components ``1111``, ``1122``, ``2233``, ``1212`` and
    ``2323``."""
    c = np.asarray(tensor, float)
    b4, b5 = c[1, 1, 2, 2], c[1, 2, 1, 2]
    b2, b3 = c[0, 0, 1, 1] - b4, c[0, 1, 0, 1] - b5
    return np.array([c[0, 0, 0, 0] - 2.0 * b2 - 4.0 * b3 - b4 - 2.0 * b5, b2, b3, b4, b5])


def ti_tensor(b, a2: np.ndarray, a4: np.ndarray) -> np.ndarray:
    """The fourth-order tensor ``B1 a4 + B2 (a2 d + d a2) + B3 (...) + B4 d d + B5 (...)``
    of the invariants ``b``: a transversely isotropic tensor for ``a2 = p p``, ``a4 = p p p
    p``, its mean over axes for their orientation tensors."""
    b1, b2, b3, b4, b5 = (float(x) for x in b)
    d = np.eye(3)
    e = lambda s, *ops: np.einsum(s, *ops)  # noqa: E731
    return (b1 * a4 + b2 * (e("ij,kl->ijkl", a2, d) + e("ij,kl->ijkl", d, a2))
            + b3 * (e("ik,jl->ijkl", a2, d) + e("il,jk->ijkl", a2, d)
                    + e("jk,il->ijkl", a2, d) + e("jl,ik->ijkl", a2, d))
            + b4 * e("ij,kl->ijkl", d, d) + b5 * (e("ik,jl->ijkl", d, d)
                                                  + e("il,jk->ijkl", d, d)))  # fmt: skip


def orientation_average(stiffness, a2: np.ndarray, a4: np.ndarray) -> dict[str, np.ndarray]:
    """Voigt's mean of the stiffness and Reuss's of the compliance of a transversely
    isotropic material (``stiffness`` 6 x 6, Voigt's notation, its axis along x) over axes
    of orientation tensors ``a2`` and ``a4``: ``{"voigt": C, "reuss": C}``, 6 x 6 in
    Voigt's notation, Voigt's stiffer (Hill 1952)."""
    c = _ply_stiffness(stiffness)
    voigt = _voigt(ti_tensor(ti_invariants(_tensor4(c)), a2, a4))
    m = _MANDEL[:, None] * c * _MANDEL[None, :]
    s_mandel = np.linalg.inv(m)  # the compliance in Mandel's notation: a tensor's components
    s4 = _tensor4(s_mandel / (_MANDEL[:, None] * _MANDEL[None, :]))
    s_mean = _voigt(ti_tensor(ti_invariants(s4), a2, a4))
    reuss = np.linalg.inv(_MANDEL[:, None] * s_mean * _MANDEL[None, :])
    reuss = reuss / (_MANDEL[:, None] * _MANDEL[None, :])  # back from Mandel's notation
    return {"voigt": 0.5 * (voigt + voigt.T), "reuss": 0.5 * (reuss + reuss.T)}


__all__ = [
    "COMPONENTS",
    "FibreOrientation",
    "fibre_orientation",
    "orientation_average",
    "structure_tensor",
    "ti_invariants",
    "ti_tensor",
]
