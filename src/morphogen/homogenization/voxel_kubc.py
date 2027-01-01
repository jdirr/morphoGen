"""Kinematic uniform boundary conditions (KUBC, ``u = E x`` on the faces) on voxel images.

The FFT solvers (:mod:`morphogen.homogenization.fft`) discretize a periodic cell by
trilinear hexahedra on the voxels, the nodes of a face being those of the opposite one. The
fluctuation ``w`` of ``u = E x + w`` that vanishes on the faces of the box is one of these
periodic fluctuations, zero at the nodes of the faces: with ``P`` the projection that sets
these nodes to zero, the equilibrium under kinematic conditions is ``P K P w = P f``, ``K``
and ``f`` those of the periodic problem. It is solved by the same conjugate gradients,
without assembling ``K``, preconditioned by ``P K0^-1 P`` (``K0`` the homogeneous reference
medium, inverted in Fourier space): symmetric, and positive on the fluctuations that vanish
on the faces.

An image that is not periodic is then a volume element cut from a random medium: its
apparent stiffness is an upper bound of that under periodic conditions (Huet 1990; Kanit et
al. 2003), which the FFT solver gives by taking the image as the cell of a periodic medium,
mismatched across its faces. An axis of a single voxel (a planar image) keeps its periodic
fluctuation: the structure is invariant along it.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from morphogen.homogenization.fft import (
    FFTElasticProblem,
    FFTThermalProblem,
    FourierPreconditioner,
    apply_operator,
)
from morphogen.homogenization.solvers import NEGLIGIBLE, SolveInfo, conjugate_gradient, norm

log = logging.getLogger("morphogen")


class _KinematicProblem:
    """The linear solutions of an FFT problem with the fluctuation held at zero on the faces
    of the image (see the module)."""

    def __init__(self, image, materials, *, tol: float = 1e-8, maxiter: int | None = None,
                 grains=None, orientations=None, **options):  # fmt: skip
        super().__init__(image, materials, "periodic", tol=tol, maxiter=maxiter, grains=grains,
                         orientations=orientations, device="cpu", **options)  # fmt: skip
        self.bc = "kubc"
        free = np.ones((*self.shape, self.nd), dtype=bool)
        for axis, n in enumerate(self.shape):
            if n > 1:
                free[(slice(None),) * axis + (0,)] = False
        #: Whether each degree of freedom is off the faces
        self.free = free.reshape(-1)

    def _solve(self, rhs, scale: float):
        nx, ny, nz = self.shape
        nd, free, mats = self.nd, self.free, self.element_matrices
        rhs = np.where(free, np.ravel(rhs), 0.0)
        if norm(rhs) <= NEGLIGIBLE * scale:
            return np.zeros_like(rhs), SolveInfo("fft-kubc", rhs.size, 0, 0.0, 0.0, 0.0)
        if self._preconditioner is None:
            self._preconditioner = FourierPreconditioner.from_element(
                self.shape, self._reference_element(), nd
            )

        def apply(v):
            out = np.empty_like(v)
            apply_operator(nx, ny, nz, nd, self.mat, mats, v, out)
            out[~free] = 0.0
            return out

        def precondition(r):
            z = self._preconditioner(r)
            z[~free] = 0.0
            return z

        maxiter = self.maxiter or 20 * int(max(self.shape)) + 1000
        t0 = time.perf_counter()
        x, it, res = conjugate_gradient(apply, precondition, rhs, self.tol, maxiter)
        if res > self.tol:
            log.warning("FFT solver (kubc) stopped at relative residual %.2e after %d iterations",
                        res, it)  # fmt: skip
        return x, SolveInfo("fft-kubc", rhs.size, it, res, 0.0, time.perf_counter() - t0)


class KinematicElasticProblem(_KinematicProblem, FFTElasticProblem):
    """Linear elasticity of a voxel image under ``u = E x`` on its faces (KUBC; see
    :mod:`morphogen.homogenization.voxel_kubc`): the phases, grains and loadings of
    :class:`~morphogen.homogenization.fft.FFTElasticProblem`. Its tensor:
    :func:`~morphogen.homogenization.apparent.stiffness_tensor`."""


class KinematicThermalProblem(_KinematicProblem, FFTThermalProblem):
    """Steady heat conduction (or, with ``physics``, another transport phenomenon) of a voxel
    image under ``T = G . x`` on its faces: the kinematic counterpart of
    :class:`~morphogen.homogenization.fft.FFTThermalProblem`."""


__all__ = ["KinematicElasticProblem", "KinematicThermalProblem"]
