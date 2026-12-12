"""Digital volume correlation of two images: displacement fields measured on a grid of
subsets, the compatible field that best fits them, their strains, and series of images.

**Local** (:func:`correlate`). Subsets of ``subset`` voxels every ``step`` voxels, each
matched by the inverse compositional Gauss-Newton method (:func:`morphogen.imaging.
registration.register`), started from a guess: none, the affine map of the whole images
(:func:`affine_guess`: the two images averaged into blocks, matched as one subset), a field
already measured (a previous image of a series), or given parameters; plus, optionally, an
integer search by cross-correlation about the guess. A subset is kept when it converges, its
zero-normalized cross-correlation reaches ``min_zncc`` (0.7) and it passes the normalized median
test of its neighbours (Westerweel & Scarano 2005): ``|u_i - med_j u_j| / (med_j |u_j - med u|
+ 0.1) <= median_test`` for each component, the median over the 26 neighbours on the grid.

**Global** (``compatible_field=True``, :func:`compatible`). The displacement ``û`` at the
nodes of the grid whose values and gradients at the nodes (central differences, one-sided
on the faces) are closest to the twelve parameters ``p_i = (u_i, G_i)`` of the kept subsets
in the metric of their Hessians ``H_i``, the minimum of::

    Σ_i (A_i û - p_i)^T H_i (A_i û - p_i) + α ‖Δ û‖^2

``A_i`` the values and differences of ``û`` at the node ``i``, ``Δ`` the second differences
along each axis at the nodes inside the grid, zero for affine fields (``α`` =
``smoothing`` times the mean ``H_uu``, none by default; a trace of it keeps regions of
rejected subsets determined). It is the fixed point of the augmented Lagrangian
of ALDVC (Yang, Hazlett, Landauer & Franck 2020) when the cost of each subset is replaced by
its quadratic model about its optimum: the ZNSSD of a subset is ``C_i* + (p - p_i)^T H_i (p -
p_i) / Δf_i^2`` to second order, and ``H_i / σ_n^2`` the inverse of the covariance of its
parameters (:mod:`morphogen.imaging.registration`), so that the fit is the best linear
unbiased one, each subset weighed by its precision and rejected ones by none. The subsets
are matched again from ``û`` and its gradient, and the fit repeated (``iterations``).

**Strains** (:meth:`Field.strain`): from the gradients ``G`` of a field (those of the
subsets, or of ``û``), ``ε = (G + G^T) / 2``, or Green-Lagrange ``E = (G + G^T + G^T G) /
2``.

**Series** (:func:`correlate_series`): each image against the reference, started from the
field of the image before (``"cumulative"``), or against the image before, the increments
composed, ``u_k(X) = u_{k-1}(X) + Δu_k(X + u_{k-1}(X))`` (``"incremental"``, for
deformations too large for the subsets of the reference).

Westerweel, J., Scarano, F. (2005). Universal outlier detection for PIV data. *Exp. Fluids*
39, 1096-1100.
Yang, J., Hazlett, L., Landauer, A. K., Franck, C. (2020). Augmented Lagrangian digital
volume correlation (ALDVC). *Exp. Mech.* 60, 1205-1223.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import linalg as splinalg

from morphogen.image import VoxelImage
from morphogen.imaging import registration as reg

#: The default threshold of the normalized median test, and its noise level (voxels)
MEDIAN_TEST = 2.0
MEDIAN_NOISE = 0.1


@dataclass
class Field:
    """A displacement field measured on a grid of subsets: the ``points`` (voxel indices of
    the reference, the nodes of a grid of ``shape`` nodes every ``step`` voxels), the
    ``displacement`` (voxels, x y z), its ``gradient`` (``∂u_i/∂X_j``), which nodes are
    ``valid``, the ``zncc`` of their subsets, the ``kind`` (``"local"``: the subsets;
    ``"compatible"``: the global fit) and the local field it was fitted to."""

    points: np.ndarray
    shape: tuple[int, int, int]
    step: int
    subset: int
    displacement: np.ndarray
    gradient: np.ndarray
    valid: np.ndarray
    zncc: np.ndarray
    kind: str = "local"
    hessian: np.ndarray | None = field(default=None, repr=False)
    local: Field | None = field(default=None, repr=False)

    @property
    def shape_parameters(self) -> np.ndarray:
        return np.concatenate([self.displacement, self.gradient.reshape(-1, 9)], axis=1)

    def grid(self, values=None) -> np.ndarray:
        """The values of the nodes (the displacement by default) as an array of the grid
        (``nx x ny x nz x ...``)."""
        v = self.displacement if values is None else np.asarray(values)
        return v.reshape(*self.shape, *v.shape[1:])

    def at(self, positions, *, gradients: bool = False):
        """The displacement (and its gradient) at ``positions`` (voxel coordinates of the
        reference), trilinear between the nodes, held beyond them."""
        pos = np.asarray(positions, dtype=float).reshape(-1, 3)
        origin = self.points[0].astype(float)
        idx = (pos - origin) / float(self.step)
        coords = [np.clip(idx[:, a], 0, self.shape[a] - 1) for a in range(3)]
        grid = self.grid()
        u = np.stack(
            [
                ndimage.map_coordinates(grid[..., c], coords, order=1, mode="nearest")
                for c in range(3)
            ],
            axis=1,
        )
        if not gradients:
            return u
        g = self.grid(self.gradient.reshape(-1, 9))
        gv = np.stack(
            [ndimage.map_coordinates(g[..., c], coords, order=1, mode="nearest") for c in range(9)],
            axis=1,
        )
        return u, gv.reshape(-1, 3, 3)

    def strain(self, kind: str = "small") -> np.ndarray:
        """The strain of each node: ``"small"``, ``(G + G^T) / 2``, or ``"green"``, ``(G +
        G^T + G^T G) / 2`` (n x 3 x 3)."""
        g = self.gradient
        sym = g + np.swapaxes(g, 1, 2)
        if kind == "small":
            return 0.5 * sym
        if kind == "green":
            return 0.5 * (sym + np.swapaxes(g, 1, 2) @ g)
        raise ValueError('kind: "small" or "green"')

    def errors(self, truth, *, valid_only: bool = True) -> reg.DisplacementErrors:
        """The bias, noise floor and root-mean-square error against the true displacements
        of the nodes (n x 3 voxels, or one vector)."""
        t = np.broadcast_to(np.asarray(truth, dtype=float), self.displacement.shape)
        keep = self.valid if valid_only else np.ones(len(self.points), dtype=bool)
        return reg.displacement_errors(self.displacement[keep], t[keep])

    def to_image(self, values=None, *, spacing=None) -> VoxelImage:
        """A component, or any values of the nodes, as a voxel image of the grid of nodes
        (voxels ``step`` times those of the images, or ``spacing``)."""
        v = self.grid(values if values is not None else self.displacement)
        h = (float(self.step),) * 3 if spacing is None else spacing
        origin = tuple(float(p) - 0.5 * float(self.step) for p in self.points[0])
        return VoxelImage(np.ascontiguousarray(v), spacing=h, origin=origin, name="field")


def node_grid(shape, subset: int, step: int):
    """The nodes of the subsets every ``step`` voxels in an image of ``shape``: their voxel
    indices (n x 3) and the number of nodes along each axis."""
    pts = reg.grid_points(shape, subset, step)
    dims = tuple(len(np.unique(pts[:, a])) for a in range(3))
    return pts, dims


def _neighbour_medians(values: np.ndarray, dims) -> tuple[np.ndarray, np.ndarray]:
    """The median of the 26 neighbours of each node and the median of their deviations from
    it, per component (NaN values left out)."""
    grid = values.reshape(*dims, -1)
    pad = np.pad(grid, ((1, 1), (1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    shifts = [
        (a, b, c)
        for a in (-1, 0, 1)
        for b in (-1, 0, 1)
        for c in (-1, 0, 1)
        if (a, b, c) != (0, 0, 0)
    ]
    stack = np.stack(
        [
            pad[1 + a : 1 + a + dims[0], 1 + b : 1 + b + dims[1], 1 + c : 1 + c + dims[2]]
            for a, b, c in shifts
        ]
    )
    med = np.nanmedian(stack, axis=0)
    dev = np.nanmedian(np.abs(stack - med[None]), axis=0)
    n = int(np.prod(dims))
    return med.reshape(n, -1), dev.reshape(n, -1)


def median_test(
    displacement, valid, dims, threshold: float = MEDIAN_TEST, noise: float = MEDIAN_NOISE
) -> np.ndarray:
    """The nodes that pass the normalized median test of Westerweel & Scarano (2005) against
    their valid neighbours (and were valid)."""
    u = np.where(valid[:, None], displacement, np.nan)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med, dev = _neighbour_medians(u, dims)
    r = np.abs(displacement - med) / (dev + noise)
    ok = np.all((r <= threshold) | np.isnan(r), axis=1)
    return valid & ok


def affine_guess(reference, deformed, *, block: int | None = None, search: int = 4) -> np.ndarray:
    """The affine map of the whole images as twelve parameters about their centre: the
    images averaged into blocks of ``block`` voxels (to about 64 a side by default) and
    matched as one subset spanning 80 % of them, started from the peak of their
    cross-correlation within ``± search`` blocks. Returns ``(c, p)``: the centre (voxels) and
    the parameters there."""
    f = reg._array(reference)
    g = reg._array(deformed)
    shape = np.asarray(f.shape)
    if block is None:
        block = max(1, int(np.ceil(shape.min() / 64)))
    b = int(block)
    n = shape // b
    if np.any(n < 12):
        b = max(1, int(shape.min() // 12))
        n = shape // b

    def coarse(a):
        a = a[: n[0] * b, : n[1] * b, : n[2] * b]
        return a.reshape(n[0], b, n[1], b, n[2], b).mean(axis=(1, 3, 5))

    fc, gc = coarse(f), coarse(g)
    sub = 2 * (int(0.8 * n.min()) // 2) + 1
    sub = min(sub, 2 * ((int(n.min()) - 1 - 2 * reg.REACH) // 2) - 1)
    centre = n // 2
    out = reg.register(fc, gc, [centre], subset=max(5, sub), search=int(search))
    p = out.shape_parameters[0]
    c_fine = (centre + 0.5) * b - 0.5
    p_fine = p.copy()
    p_fine[:3] = p[:3] * b
    return c_fine, p_fine


def _guess_parameters(guess, points, reference, deformed) -> np.ndarray | None:
    """The twelve starting parameters at the nodes from a guess."""
    if guess is None:
        return None
    if isinstance(guess, str):
        if guess != "affine":
            raise ValueError('guess: "affine", a Field, parameters or None')
        c, p = affine_guess(reference, deformed)
        g = p[3:].reshape(3, 3)
        u = p[:3] + (points - c) @ g.T
        return np.concatenate([u, np.broadcast_to(g.ravel(), (len(points), 9))], axis=1)
    if isinstance(guess, Field):
        u, g = guess.at(points, gradients=True)
        return np.concatenate([u, g.reshape(-1, 9)], axis=1)
    return np.asarray(guess, dtype=float)


def _local(
    reference,
    deformed,
    points,
    dims,
    *,
    subset,
    step,
    start,
    search,
    min_zncc,
    median,
    tol,
    maxiter,
) -> Field:
    out = reg.register(
        reference,
        deformed,
        points,
        subset=subset,
        initial=start,
        search=search,
        tol=tol,
        maxiter=maxiter,
    )
    valid = out.converged & (out.zncc >= float(min_zncc))
    if median is not None:
        valid = median_test(out.displacement, valid, dims, float(median))
    return Field(
        points=points,
        shape=dims,
        step=int(step),
        subset=out.subset,
        displacement=out.displacement,
        gradient=out.gradient,
        valid=valid,
        zncc=out.zncc,
        kind="local",
        hessian=out.hessian,
    )


def _difference_matrix(dims, step: float) -> sparse.csr_array:
    """The 12 rows of each node (its 3 values, then the 9 differences ``∂u_a/∂x_b``) as
    functions of the 3 values of every node (central differences, one-sided on the
    faces)."""
    n = int(np.prod(dims))
    idx = np.arange(n).reshape(dims)
    rows, cols, vals = [], [], []
    for a in range(3):  # values
        rows.append(12 * np.arange(n) + a)
        cols.append(3 * np.arange(n) + a)
        vals.append(np.ones(n))
    for b in range(3):  # differences along b
        nb = dims[b]
        pos = np.indices(dims)[b].ravel()
        plus = np.where(pos < nb - 1, np.roll(idx, -1, axis=b).ravel(), idx.ravel())
        minus = np.where(pos > 0, np.roll(idx, 1, axis=b).ravel(), idx.ravel())
        width = (plus != idx.ravel()).astype(float) + (minus != idx.ravel()).astype(float)
        width = np.where(width > 0, width, 1.0) * float(step)
        for a in range(3):
            row = 12 * np.arange(n) + 3 + 3 * a + b
            rows += [row, row]
            cols += [3 * plus + a, 3 * minus + a]
            vals += [1.0 / width, -1.0 / width]
    return sparse.csr_array(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(12 * n, 3 * n)
    )


def _second_differences(dims) -> sparse.csr_array:
    """The second differences ``u_{i-1} - 2 u_i + u_{i+1}`` of each component along each axis
    at the nodes that have both neighbours: zero for affine fields."""
    n = int(np.prod(dims))
    idx = np.arange(n).reshape(dims)
    rows, cols, vals = [], [], []
    count = 0
    for b in range(3):
        if dims[b] < 3:
            continue
        sl = [slice(None)] * 3
        mid = list(sl)
        mid[b] = slice(1, -1)
        lo = list(sl)
        lo[b] = slice(0, -2)
        hi = list(sl)
        hi[b] = slice(2, None)
        centre, left, right = (
            idx[tuple(mid)].ravel(),
            idx[tuple(lo)].ravel(),
            idx[tuple(hi)].ravel(),
        )
        for a in range(3):
            r = count + np.arange(len(centre))
            rows += [r, r, r]
            cols += [3 * left + a, 3 * centre + a, 3 * right + a]
            vals += [np.ones(len(r)), -2.0 * np.ones(len(r)), np.ones(len(r))]
            count += len(centre)
    if not count:
        return sparse.csr_array((0, 3 * n))
    return sparse.csr_array(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(count, 3 * n)
    )


def compatible(local: Field, *, smoothing: float = 0.0) -> Field:
    """The compatible field of the nodes closest to the parameters of the valid subsets of a
    local field in the metric of their Hessians (see the module)."""
    if local.hessian is None:
        raise ValueError("compatible: a local field with the Hessians of its subsets")
    dims = local.shape
    n = int(np.prod(dims))
    w = np.where(local.valid[:, None, None], local.hessian, 0.0)
    kept = local.hessian[local.valid]
    scale = float(np.mean(np.trace(kept[:, :3, :3], axis1=1, axis2=2)) / 3) if len(kept) else 1.0
    w = w / scale
    weight = sparse.bsr_array((w, np.arange(n), np.arange(n + 1)), shape=(12 * n, 12 * n)).tocsr()
    a = _difference_matrix(dims, local.step)
    lhs = a.T @ weight @ a
    rhs = a.T @ (weight @ local.shape_parameters.ravel())
    second = _second_differences(dims)
    alpha = max(float(smoothing), 1e-8)
    lhs = lhs + alpha * (second.T @ second)
    u = splinalg.spsolve(lhs.tocsc(), rhs).reshape(n, 3)
    grads = (a @ u.ravel()).reshape(n, 12)[:, 3:].reshape(n, 3, 3)
    return Field(
        points=local.points,
        shape=dims,
        step=local.step,
        subset=local.subset,
        displacement=u,
        gradient=grads,
        valid=np.ones(n, dtype=bool),
        zncc=local.zncc,
        kind="compatible",
        local=local,
    )


def correlate(
    reference,
    deformed,
    *,
    subset: int = 31,
    step: int | None = None,
    guess="affine",
    search: int = 0,
    min_zncc: float = 0.7,
    median: float | None = MEDIAN_TEST,
    compatible_field: bool = False,
    smoothing: float = 0.0,
    iterations: int = 1,
    tol: float = 1e-4,
    maxiter: int = 50,
) -> Field:
    """The displacement field of ``deformed`` against ``reference`` on the nodes of subsets of
    ``subset`` voxels every ``step`` voxels (``subset // 2`` by default): the local field
    or, with ``compatible_field``, the compatible field fitted to it ``iterations`` times
    (each from the subsets matched again from the last fit), whose ``local`` is the last
    local field. ``guess``: ``"affine"`` (the affine map of the whole images), None (zero), a
    :class:`Field` or the parameters of each node; ``search``: an integer search about it."""
    f = reg._array(reference)
    g = reg._array(deformed)
    step = int(step or max(1, int(subset) // 2))
    points, dims = node_grid(f.shape, subset, step)
    start = _guess_parameters(guess, points, f, g)
    options = dict(
        subset=subset,
        step=step,
        search=search,
        min_zncc=min_zncc,
        median=median,
        tol=tol,
        maxiter=maxiter,
    )
    local = _local(f, g, points, dims, start=start, **options)
    if not compatible_field:
        return local
    result = compatible(local, smoothing=smoothing)
    for _ in range(int(iterations) - 1):
        options["search"] = 0
        local = _local(f, g, points, dims, start=result.shape_parameters, **options)
        result = compatible(local, smoothing=smoothing)
    return result


def correlate_series(reference, images, *, mode: str = "cumulative", **options) -> list[Field]:
    """The fields of a series of images against the reference: each started from the field
    of the image before (``"cumulative"``), or measured against the image before and
    composed with the fields before (``"incremental"``); ``options`` those of
    :func:`correlate`."""
    if mode not in ("cumulative", "incremental"):
        raise ValueError('mode: "cumulative" or "incremental"')
    fields: list[Field] = []
    previous = reference
    for img in images:
        if mode == "cumulative":
            guess = fields[-1] if fields else options.get("guess", "affine")
            opts = dict(options, guess=guess)
            fields.append(correlate(reference, img, **opts))
            continue
        step_field = correlate(previous, img, **options)
        if fields:
            last = fields[-1]
            pos = last.points + last.displacement
            du, dg = step_field.at(pos, gradients=True)
            eye = np.eye(3)
            total_g = (eye + dg) @ (eye + last.gradient) - eye
            step_field = Field(
                points=last.points,
                shape=last.shape,
                step=last.step,
                subset=last.subset,
                displacement=last.displacement + du,
                gradient=total_g,
                valid=last.valid & step_field.valid,
                zncc=step_field.zncc,
                kind=step_field.kind,
                local=step_field.local,
            )
        fields.append(step_field)
        previous = img
    return fields
