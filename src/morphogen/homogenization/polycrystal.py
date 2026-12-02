"""Aggregates of anisotropic grains: the polarization tensor of a spheroid in an anisotropic
medium, the self-consistent scheme of polycrystals, fibre textures.

**The polarization tensor.** A spheroidal grain of semi-axes ``(1, 1, a)`` (``a`` the
``aspect``, along the axis of revolution ``axis``) in an infinite medium of stiffness ``C``
under the polarization ``tau`` takes the uniform strain ``eps = -P : tau``, Hill's
polarization tensor (Hill 1965; the Eshelby tensor ``S = P : C``)::

    P_ijkl = 1 / (4 pi) int_{|xi| = 1} w(xi) (xi_j N_ik xi_l)_(ij)(kl) dS,
    N = (C_ijkl xi_j xi_l)^-1,   w(xi) = a / (1 + (a^2 - 1) xi_3^2)^(3/2)

(Mura 1987; Willis 1977), symmetrized over the pairs ``(ij)`` and ``(kl)``. The change of
variable ``s = a t / sqrt(1 + (a^2 - 1) t^2)`` of the cosine ``t = xi_3`` has ``ds = w dt``:
the weight disappears, and :func:`polarization_tensor` integrates Gauss-Legendre in ``s``
on ``[0, 1]`` (the integrand is even) and the trapezoidal rule in the azimuth (spectral for
this periodic integrand), ``t = s / sqrt(a^2 (1 - s^2) + s^2)``. ``a = inf`` is a cylinder
(``t = 0``: the integral over the circle of the plane), ``a = 1`` a sphere, ``a -> 0`` a
crack-like disk. The cosine ``t`` turns over a layer of ``s`` of width ``1/a^2`` near
``s = 1`` for a prolate spheroid (of width ``a`` near ``s = 0`` for an oblate one): the
intervals of the rule grow from it in a geometric progression of ratio 10, each with its
nodes.

**The self-consistent scheme** (Hershey 1954; Kröner 1958; Hill 1965): each grain ``i`` (the
stiffness ``C_i`` in the axes of the sample, the share ``w_i``) is a spheroid in the
effective medium itself, its strain ``A_i : E`` with ``A_i = (I + P : (C_i - C))^-1``, and
the effective stiffness solves

    C = < C_i : A_i > : < A_i >^-1

(Mandel's notation, where the double contractions are products of 6 x 6 matrices), iterated
from the mean of the stiffnesses (Voigt) until it moves less than ``tol``. All grains share
the shape and its axis: the morphological texture of the grains, equiaxed (``aspect = 1``)
or elongated along a wire (``aspect`` of 100 or ``inf``, the columnar grains of drawn wires).
For untextured cubic crystals and spheres it is the root of Hershey's cubic equation of the
shear modulus, between the bounds of Hashin & Shtrikman
(:func:`~morphogen.homogenization.bounds.cubic_shear_bounds`).

**Fibre textures.** Drawn wires keep a crystal direction ``d`` along their axis (``<111>``
and ``<100>`` in copper, ``<110>`` in niobium; the fibre textures of f.c.c. and b.c.c.
metals): :func:`fibre_texture` gives the orientations and weights of a quadrature of such a
component, the crystal direction along the axis 3 of the sample scattered about ``d`` by a
von Mises-Fisher law of full width at half maximum ``spread`` (``kappa = ln 2 / (1 - cos(spread
/ 2))``), each crystal turned about the axis of the sample by a uniform angle
(``spins``, at least 5 equally spaced angles make the aggregate exactly transversely
isotropic: a fourth-order tensor invariant by a turn of ``2 pi / 5`` about an axis is
invariant by any). ``direction=None`` is the random texture (``kappa = 0``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from morphogen.homogenization.materials import rotate_stiffness, voigt_to_tensor4

_I0 = np.array([0, 1, 2, 1, 2, 0])
_I1 = np.array([0, 1, 2, 2, 0, 1])
_ROOT2 = np.array([1.0, 1.0, 1.0, math.sqrt(2.0), math.sqrt(2.0), math.sqrt(2.0)])
_ENGINEERING = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])


def to_mandel(stiffness) -> np.ndarray:
    """Mandel's matrices (..., 6, 6) of stiffnesses in Voigt's notation (``D C D``,
    ``D = diag(1, 1, 1, sqrt 2, sqrt 2, sqrt 2)``)."""
    return np.asarray(stiffness, dtype=float) * np.outer(_ROOT2, _ROOT2)


def from_mandel(matrix) -> np.ndarray:
    """Voigt's stiffnesses (..., 6, 6) of Mandel's matrices (the inverse of
    :func:`to_mandel`)."""
    return np.asarray(matrix, dtype=float) / np.outer(_ROOT2, _ROOT2)


def _breaks(aspect: float) -> np.ndarray:
    """The ends of the intervals of the rule in ``s`` on ``[0, 1]``: graded towards the
    layer where the cosine turns (see the module)."""
    if aspect == 1.0:
        return np.array([0.0, 1.0])
    if aspect > 1.0:
        width = 1.0 / aspect**2
        inner = 1.0 - width * 10.0 ** np.arange(int(np.ceil(np.log10(0.5 / width))))
        return np.concatenate([[0.0], inner[::-1], [1.0]])
    inner = aspect * 10.0 ** np.arange(int(np.ceil(np.log10(0.5 / aspect))))
    return np.concatenate([[0.0], inner, [1.0]])


def _directions(aspect: float, axis: int, nodes: tuple[int, int]):
    """The unit vectors and weights (summing to 1) of the quadrature of the polarization
    integral over the sphere, the weight ``w`` absorbed by the change of variable."""
    n_s, n_phi = (int(x) for x in nodes)
    if math.isinf(aspect):
        s, ws = np.zeros(1), np.ones(1)
        t = s
    else:
        x, wx = np.polynomial.legendre.leggauss(n_s)
        ends = _breaks(aspect)
        lo, hi = ends[:-1, None], ends[1:, None]
        s = (0.5 * (hi - lo) * x + 0.5 * (hi + lo)).ravel()
        ws = (0.5 * (hi - lo) * wx).ravel()
        t = s / np.sqrt(aspect**2 * (1.0 - s**2) + s**2)
    phi = 2.0 * np.pi * np.arange(n_phi) / n_phi
    r = np.sqrt(np.maximum(0.0, 1.0 - t**2))
    xi = np.empty((len(s), n_phi, 3))
    plane = [i for i in range(3) if i != axis]
    xi[..., plane[0]] = r[:, None] * np.cos(phi)[None, :]
    xi[..., plane[1]] = r[:, None] * np.sin(phi)[None, :]
    xi[..., axis] = t[:, None]
    weights = np.broadcast_to(ws[:, None] / n_phi, (len(s), n_phi))
    return xi.reshape(-1, 3), weights.reshape(-1)


def polarization_tensor(stiffness, aspect: float = 1.0, *, axis: int = 2,
                        nodes: tuple[int, int] = (16, 64)) -> np.ndarray:  # fmt: skip
    """Hill's polarization tensor ``P`` of a spheroid of semi-axes ``(1, 1, aspect)`` along
    ``axis`` in a medium of stiffness ``stiffness`` (6 x 6, Voigt), as a 6 x 6 matrix in the
    convention of compliances (it maps a stress in Voigt's order to the engineering strain:
    ``P[I, J] = f_I f_J P_ijkl``, ``f = (1, 1, 1, 2, 2, 2)``); the Eshelby tensor is
    ``P @ C`` (see the module). ``aspect`` may be ``inf`` (a cylinder); ``nodes`` the
    Gauss-Legendre nodes of each interval in the cosine and the trapezoidal nodes in the
    azimuth."""
    aspect = float(aspect)
    if not aspect > 0.0:
        raise ValueError(f"polarization_tensor: aspect positive, got {aspect!r}")
    if axis not in (0, 1, 2):
        raise ValueError(f"polarization_tensor: axis 0, 1 or 2, got {axis!r}")
    c = voigt_to_tensor4(np.asarray(stiffness, dtype=float))
    xi, w = _directions(aspect, axis, nodes)
    acoustic = np.einsum("ijkl,nj,nl->nik", c, xi, xi, optimize=True)
    n = np.linalg.inv(acoustic)
    g = np.einsum("n,nik,nj,nl->ijkl", w, n, xi, xi, optimize=True)
    g = 0.25 * (g + g.transpose(1, 0, 2, 3) + g.transpose(0, 1, 3, 2) + g.transpose(1, 0, 3, 2))
    p = g[_I0[:, None], _I1[:, None], _I0[None, :], _I1[None, :]]
    return p * np.outer(_ENGINEERING, _ENGINEERING)


def eshelby_tensor(stiffness, aspect: float = 1.0, *, axis: int = 2,
                   nodes: tuple[int, int] = (16, 64)) -> np.ndarray:  # fmt: skip
    """Eshelby's tensor ``S = P : C`` of the spheroid (6 x 6, mapping the engineering
    eigenstrain to the engineering strain of the inclusion)."""
    c = np.asarray(stiffness, dtype=float)
    return polarization_tensor(c, aspect, axis=axis, nodes=nodes) @ c


def _compliance_to_mandel(p: np.ndarray) -> np.ndarray:
    return p / np.outer(_ROOT2, _ROOT2)


@dataclass(frozen=True)
class SelfConsistent:
    """The self-consistent estimate: the effective stiffness (6 x 6, Voigt), the strain
    concentration tensors of the grains (n x 6 x 6, Voigt: the engineering strain of a grain
    under the engineering strain of the aggregate, their mean the identity) and the number
    of iterations."""

    stiffness: np.ndarray
    concentrations: np.ndarray
    iterations: int


def self_consistent(stiffnesses, weights=None, *, aspect: float = 1.0, axis: int = 2,
                    tol: float = 1e-10, max_iterations: int = 500,
                    nodes: tuple[int, int] = (16, 64)) -> SelfConsistent:  # fmt: skip
    """The self-consistent estimate of an aggregate of grains of stiffnesses ``stiffnesses``
    (n x 6 x 6, Voigt, in the axes of the sample) and volume shares ``weights`` (uniform by
    default; normalized), all spheroids of the same ``aspect`` along ``axis`` (see the
    module). Voids (zero stiffness) are allowed below the percolation of the voids; a
    RuntimeError if the iteration does not settle within ``max_iterations``."""
    c = np.asarray(stiffnesses, dtype=float).reshape(-1, 6, 6)
    if weights is None:
        w = np.full(len(c), 1.0 / len(c))
    else:
        w = np.asarray(weights, dtype=float).reshape(-1)
        if w.shape != (len(c),) or np.any(w < 0.0) or not w.sum() > 0.0:
            raise ValueError("self_consistent: one non-negative weight per grain")
        w = w / w.sum()
    cm = to_mandel(c)
    eye = np.eye(6)
    current = np.einsum("n,nij->ij", w, cm)
    scale = float(np.abs(current).max())
    iterations = 0
    while True:
        iterations += 1
        p = _compliance_to_mandel(
            polarization_tensor(from_mandel(current), aspect, axis=axis, nodes=nodes)
        )
        a = np.linalg.inv(eye + p @ (cm - current))
        mean_a = np.einsum("n,nij->ij", w, a)
        mean_ca = np.einsum("n,nij,njk->ik", w, cm, a)
        new = mean_ca @ np.linalg.inv(mean_a)
        new = 0.5 * (new + new.T)
        moved = float(np.abs(new - current).max())
        current = new
        if moved <= tol * scale:
            break
        if iterations >= int(max_iterations):
            raise RuntimeError(
                f"self_consistent: no convergence in {max_iterations} iterations (moved "
                f"{moved:.3g})"
            )
    p = _compliance_to_mandel(
        polarization_tensor(from_mandel(current), aspect, axis=axis, nodes=nodes)
    )
    a = np.linalg.inv(eye + p @ (cm - current))
    a = a @ np.linalg.inv(np.einsum("n,nij->ij", w, a))
    # the engineering strains: e_V = D^-1 ... in Voigt, A_V = D^-1 A_M D with e_M = D^-1 e_V
    concentrations = a * np.outer(_ROOT2, 1.0 / _ROOT2)
    return SelfConsistent(from_mandel(current), concentrations, iterations)


def _rotation_to(directions: np.ndarray) -> np.ndarray:
    """Rotations (n, 3, 3) taking the axis 3 to each unit direction (their third column)."""
    d = np.asarray(directions, dtype=float).reshape(-1, 3)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    helper = np.zeros_like(d)
    helper[np.arange(len(d)), np.argmin(np.abs(d), axis=1)] = 1.0
    e1 = np.cross(helper, d)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(d, e1)
    return np.stack([e1, e2, d], axis=2)


def _spread_kappa(spread: float) -> float:
    """The concentration of the von Mises-Fisher law of full width at half maximum
    ``spread`` degrees (``inf`` for a perfect fibre)."""
    if spread <= 0.0:
        return math.inf
    return math.log(2.0) / (1.0 - math.cos(math.radians(0.5 * spread)))


def fibre_texture(direction=None, *, spread: float = 0.0, tilts: int = 16, azimuths: int = 8,
                  spins: int = 8) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The orientations (Bunge's Euler angles in degrees, crystal = g @ sample, n x 3) and
    weights (summing to 1) of a quadrature of the fibre texture of the crystal direction
    ``direction`` (its Cartesian components in the axes of the crystal: the Miller indices
    ``[uvw]`` of a cubic crystal) along the axis 3 of the sample: the direction of the crystal
    along that axis scattered about ``direction`` by a von Mises-Fisher law of full width at
    half maximum ``spread`` degrees (``tilts`` Gauss-Legendre nodes in its cosine, ``azimuths``
    about it), each crystal turned about the axis of the sample by ``spins`` equally spaced
    angles. ``direction=None``: the random texture (uniform on SO(3))."""
    spread = float(spread)
    if not (np.isfinite(spread) and spread >= 0.0):
        raise ValueError(f"fibre_texture: spread an angle, not negative, got {spread!r}")
    if min(int(tilts), int(azimuths), int(spins)) < 1:
        raise ValueError("fibre_texture: tilts, azimuths and spins at least 1")
    if direction is None:
        kappa, axis = 0.0, np.array([0.0, 0.0, 1.0])
    else:
        axis = np.asarray(direction, dtype=float).reshape(3)
        if not np.linalg.norm(axis) > 0.0:
            raise ValueError("fibre_texture: a non-zero direction")
        axis = axis / np.linalg.norm(axis)
        kappa = _spread_kappa(spread)
    if math.isinf(kappa):
        cosines, cos_weights = np.array([1.0]), np.array([1.0])
        azimuths = 1
    else:
        # the cosine w of the tilt has the density ~ exp(kappa (w - 1)) on [-1, 1]; its nodes
        # on [max(-1, 1 - 40 / kappa), 1], where the density is above e^-40
        lo = max(-1.0, 1.0 - 40.0 / kappa) if kappa > 0.0 else -1.0
        x, wx = np.polynomial.legendre.leggauss(int(tilts))
        cosines = 0.5 * (1.0 - lo) * x + 0.5 * (1.0 + lo)
        cos_weights = wx * np.exp(kappa * (cosines - 1.0))
        cos_weights /= cos_weights.sum()
    chi = 2.0 * np.pi * (np.arange(int(azimuths)) + 0.5) / int(azimuths)
    sines = np.sqrt(np.maximum(0.0, 1.0 - cosines**2))
    local = np.stack(np.broadcast_arrays(sines[:, None] * np.cos(chi)[None, :],
                                         sines[:, None] * np.sin(chi)[None, :],
                                         cosines[:, None]), axis=-1).reshape(-1, 3)  # fmt: skip
    along = local @ _rotation_to(axis)[0].T  # the crystal directions along the sample axis
    weights_d = np.repeat(cos_weights / len(chi), len(chi))
    psi = 2.0 * np.pi * np.arange(int(spins)) / int(spins)
    c, s = np.cos(psi), np.sin(psi)
    turns = np.zeros((len(psi), 3, 3))
    turns[:, 0, 0], turns[:, 0, 1], turns[:, 1, 0], turns[:, 1, 1] = c, -s, s, c
    turns[:, 2, 2] = 1.0
    g = np.einsum("aij,bjk->abik", _rotation_to(along), turns).reshape(-1, 3, 3)
    weights = np.repeat(weights_d / len(psi), len(psi))
    from morphogen.orientations import matrix_to_euler

    return matrix_to_euler(g), weights


def texture_stiffnesses(crystal, components) -> tuple[np.ndarray, np.ndarray]:
    """The stiffnesses (n x 6 x 6, Voigt, in the axes of the sample) and weights of the
    grains of a crystal of stiffness ``crystal`` (6 x 6, in its axes) in a texture of fibre
    components: ``components`` a list of ``(share, direction, spread)`` (``direction``
    None: random; see :func:`fibre_texture`), the shares normalized."""
    stiff, weights = [], []
    shares = np.array([float(x[0]) for x in components])
    if not len(shares) or np.any(shares < 0.0) or not shares.sum() > 0.0:
        raise ValueError("texture_stiffnesses: components (share, direction, spread)")
    for (_, direction, spread), total in zip(components, shares / shares.sum(), strict=True):
        if total == 0.0:
            continue
        euler, w = fibre_texture(direction, spread=float(spread))
        stiff.append(rotate_stiffness(np.asarray(crystal, dtype=float), euler))
        weights.append(total * w)
    return np.concatenate(stiff), np.concatenate(weights)


def transversely_isotropic(stiffness, *, turns: int = 8) -> np.ndarray:
    """The mean of a stiffness (6 x 6, Voigt) over ``turns`` equally spaced rotations about
    the axis 3: its projection on the transversely isotropic stiffnesses about that axis
    (exact for ``turns >= 5``)."""
    psi = 360.0 * np.arange(int(turns)) / int(turns)
    euler = np.stack([psi, np.zeros_like(psi), np.zeros_like(psi)], axis=1)
    out = rotate_stiffness(np.asarray(stiffness, dtype=float), euler).mean(axis=0)
    return 0.5 * (out + out.T)
