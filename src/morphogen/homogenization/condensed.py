"""A cell reduced to its two end faces at a frequency: the element of the waves along rows of
cells.

At the angular frequency ``omega``, a cell between two faces normal to an axis answers the
displacements ``(q_L, q_R)`` of these faces by the forces ``(f_L, f_R)`` that hold them,

    [f_L]   [D_LL  D_LR] [q_L]
    [f_R] = [D_RL  D_RR] [q_R],        D = K*(omega) - omega^2 M,

its interior condensed (:class:`CondensedCell`, by finite elements): the Bloch waves of the
endless row (:func:`~morphogen.homogenization.attenuation.bloch_attenuation`) and the finite
rows (:mod:`morphogen.homogenization.rows`) both follow from these blocks. The faces along
the row are periodic, or free: a beam. With the time dependence ``exp(i omega t)``, the mean
power that enters through the faces is ``omega / 2 Im(q^H D q)``, that dissipated inside.

A uniform waveguide that continues a cell beyond a face (:class:`Lead`: the section of the
face, its materials without their losses) has the waves ``phi exp(-i k x)`` of semi-analytical
finite elements,

    [E0 + i k (E1 - E1^T) + k^2 E2 - omega^2 M] phi = 0,

exact along the axis and of the elements of the face across it. Where each material has the
section for plane of symmetry (isotropic ones, orthotropic ones along the axes), the waves
come in pairs ``+-k`` and ``k^2`` is the eigenvalue of a real problem of the size of the face.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

from morphogen._sparse import spd_lu
from morphogen.homogenization.materials import Material
from morphogen.image import VoxelImage
from morphogen.mesh.tetra import TetMesh

#: The consistent mass matrices of the 3- and 6-node triangles of unit area (corners, then
#: the mid-edge nodes between corners 0-1, 1-2 and 2-0): ``int N_a N_b dA``
_FACE_MASS = {
    1: (np.ones((3, 3)) + np.eye(3)) / 12.0,
    2: np.array(
        [
            [6, -1, -1, 0, -4, 0],
            [-1, 6, -1, 0, 0, -4],
            [-1, -1, 6, -4, 0, 0],
            [0, 0, -4, 32, 16, 16],
            [-4, 0, 0, 16, 32, 16],
            [0, -4, 0, 16, 16, 32],
        ],
        dtype=float,
    )
    / 180.0,
}
#: The backward error above which an elimination without pivoting is done again with it
_BACKWARD = 1e-11
#: Squared wavenumbers whose imaginary part is below this fraction of their modulus are real
_REAL = 1e-6


def cell_mesh(sample, order: int | None = None, phases=None, what: str = "the cell") -> TetMesh:
    """The mesh of a cell: a :class:`~morphogen.mesh.tetra.TetMesh`, or a voxel image cut into
    six tetrahedra per voxel (keeping ``phases``); of ``order`` 1 or 2 if given."""
    from morphogen.homogenization.bloch import voxel_tet_mesh

    mesh = voxel_tet_mesh(sample, phases) if isinstance(sample, VoxelImage) else sample
    if not isinstance(mesh, TetMesh):
        raise TypeError(f"{what}: a periodic TetMesh or a VoxelImage")
    if order is None:
        return mesh
    if int(order) not in (1, 2):
        raise ValueError(f"{what}: elements of order 1 or 2")
    return mesh.quadratic() if int(order) == 2 else mesh.linear()


@dataclass(repr=False)
class LoadedCell:
    """A cell at a state of a loading path in finite strains, ready for the small waves that
    ride on it (:func:`~morphogen.homogenization.loaded_waves.loaded_cell` computes it): its
    reference ``mesh`` without its pores, its ``materials``, the ``density`` of each element in
    the reference configuration, the ``stiffness``, that is the consistent tangent of the state
    on all the degrees of freedom of the mesh, and the ``time``, the macroscopic ``strain`` and
    the nominal ``stress`` of the state. ``parts``: the share of the tangent that comes from the
    moduli of each phase, ``{phase: matrix}``, on which its losses act; what is left, the
    geometric stiffness of the stresses, stores its energy without loss (None: not kept)."""

    mesh: TetMesh
    materials: dict
    density: np.ndarray
    stiffness: sp.csr_matrix
    time: float = 1.0
    strain: np.ndarray | None = None
    stress: np.ndarray | None = None
    parts: dict | None = None

    def __repr__(self) -> str:
        size = f"{self.mesh.n_nodes} nodes, {self.mesh.n_elements} elements"
        return f"LoadedCell({size}, state at the time {self.time:g} of its path)"

    def lossy(self, loss_factors, what: str = "loaded cell") -> sp.csr_matrix:
        """The tangent with the moduli of each phase of ``loss_factors`` (``{phase: eta}``)
        times ``1 + i eta``."""
        out = self.stiffness
        for p, eta in checked_losses(loss_factors, what).items():
            if self.parts is None:
                raise ValueError(
                    f"{what}: loss factors: the share of the moduli in the tangent of this loaded "
                    "cell was not kept (losses=True with integration='full')"
                )
            if eta and p in self.parts:
                out = out + 1j * eta * self.parts[p]
        return out.tocsr()


def checked_losses(loss_factors, what: str) -> dict[int, float]:
    """The loss factors ``{phase: eta}`` as numbers, refused where they are negative."""
    out = {int(p): float(eta) for p, eta in (loss_factors or {}).items()}
    for eta in out.values():
        if not (np.isfinite(eta) and eta >= 0.0):
            raise ValueError(f"{what}: loss factors: non-negative, got {eta!r}")
    return out


def free_axes(free, axis: int, what: str) -> tuple[int, ...]:
    """The axes whose faces are free, from their numbers or their names (``"yz"``)."""
    if isinstance(free, str):
        if not set(free) <= set("xyz"):
            raise ValueError(f"{what}: free: axes among x, y and z, got {free!r}")
        free = ["xyz".index(c) for c in free]
    axes = tuple(sorted({int(a) for a in np.atleast_1d(np.asarray(free, dtype=int)).ravel()}))
    if not set(axes) <= {0, 1, 2} - {axis}:
        raise ValueError(f"{what}: free: axes across the axis {axis}, got {axes}")
    return axes


def loss_factors_of(problem, loss_factors, what: str) -> np.ndarray:
    """``1 + i eta`` of each row of the table of laws of a problem, from ``{phase: eta}``."""
    factors = np.ones(len(problem.table.matrices), dtype=complex)
    for p, eta in checked_losses(loss_factors, what).items():
        rows = np.unique(problem.mat[problem.mesh.phase == p])
        factors[rows[rows >= 0]] = 1.0 + 1j * eta
    return factors


class CondensedCell:
    """The dynamic stiffness of a cell (a tetrahedral mesh in its box) on its two faces normal
    to ``axis``, its other faces periodic but for those of the axes ``free``. The materials
    need a density; the viscoelastic phases have their complex moduli (at the change of
    temperature ``dtemp``), and those of ``loss_factors`` (``{phase: eta}``) a hysteretic
    damping, their moduli times ``1 + i eta``. ``what`` names the caller in the errors."""

    def __init__(self, mesh: TetMesh, materials: dict[int, Material], axis: int = 0, *,
                 free=(), loss_factors=None, dtemp: float = 0.0, integration: str = "full",
                 what: str = "a condensed cell"):  # fmt: skip
        from morphogen.homogenization.fe import FEElasticProblem
        from morphogen.homogenization.harmonic import viscous_rows

        self._place(axis, free, what)
        self.dtemp = float(dtemp)
        if mesh.whole:
            raise ValueError(f"{what}: mesh the cell in its box (cells='box')")
        problem = FEElasticProblem(mesh, materials, "periodic", integration=integration)
        if problem.empty:
            raise ValueError(f"{what}: no material carries the mesh")
        self.problem, self.materials = problem, materials
        self.mesh = m = problem.mesh  # without its pores
        density = []
        for p in m.phase:
            rho = materials[int(p)].density
            if rho is None or not rho > 0.0:
                raise ValueError(f"{what}: give the density of each solid phase")
            density.append(float(rho))
        self.density = np.asarray(density)
        self.losses = loss_factors_of(problem, loss_factors, what)
        self.viscous = viscous_rows(problem, materials)
        self._join()

    def _place(self, axis, free, what: str) -> None:
        """The axis of the row and those of its free faces."""
        self.what, self.axis = what, int(axis)
        if self.axis not in (0, 1, 2):
            raise ValueError(f"{what}: an axis among 0, 1 and 2, got {axis}")
        self.free = free_axes(free, self.axis, what)

    def _join(self) -> None:
        """The two faces, face to face, the map of the nodes to their masters, and the masses."""
        from morphogen.homogenization.bloch import mass_matrix

        self._pair_faces()
        t = sp.kron(self.t_nodes, sp.identity(3)).tocsr()
        self._t = t
        mass = sp.kron(mass_matrix(self.mesh, self.density), sp.identity(3)).tocsr()
        self.mass = (t.T @ mass @ t).tocsr()
        self._order = None  # of the elimination of the interior
        self.stiffness = None  # that of the last frequency, or of all without viscosity
        self.face_mass = self._face_mass()
        self.face_area = float(self.face_mass.sum())

    @property
    def period(self) -> float:
        return float(self.mesh.size[self.axis])

    @property
    def n_face(self) -> int:
        """The degrees of freedom of a face."""
        return self.lefts.size

    def _pair_faces(self) -> None:
        """The masters of the two faces, face to face, and those of the interior."""
        from morphogen.homogenization.fe import periodic_map

        m, axis = self.mesh, self.axis
        tied = tuple(a for a in range(3) if a != axis and a not in self.free)
        if tied:
            t_nodes, masters, _ = periodic_map(m, tied)
            self.t_nodes = sp.csr_matrix(t_nodes)
        else:
            self.t_nodes, masters = sp.identity(m.n_nodes, format="csr"), np.arange(m.n_nodes)
        tol = m.tolerance()
        x = m.nodes[masters, axis]
        left = np.flatnonzero(np.abs(x - m.lower[axis]) <= tol)
        right = np.flatnonzero(np.abs(x - m.upper[axis]) <= tol)
        wrong = f"{self.what}: the faces of the cell normal to the axis must match"
        if left.size == 0 or left.size != right.size:
            raise ValueError(wrong)
        across = [a for a in range(3) if a != axis]
        gap, near = cKDTree(m.nodes[masters[left]][:, across]).query(
            m.nodes[masters[right]][:, across]
        )
        if np.any(gap > 1e-7 * float(np.max(m.size))) or np.unique(near).size != near.size:
            raise ValueError(wrong)
        paired = np.empty_like(right)
        paired[near] = right  # paired[i]: the master of the right face across from left[i]
        self.left, self.right = left, paired
        #: the places of the nodes of a face across the axis, from the corner of the box
        self.places = m.nodes[masters[left]][:, across] - m.lower[across]
        interior = np.setdiff1d(np.arange(masters.size), np.concatenate([left, paired]))

        def dofs(columns):
            return (3 * columns[:, None] + np.arange(3)).ravel()

        self.lefts, self.rights, self.inner = dofs(left), dofs(paired), dofs(interior)

    def _face_mass(self) -> np.ndarray:
        """The mass matrix of the face ``axis = lower`` (``int N_a N_b dA``, flat faces) on its
        masters: the mean of a field over the face is ``1^T M q / A`` and its mean square
        ``q^H M q / A``, ``A = 1^T M 1``."""
        mesh = self.mesh
        faces = mesh.boundary_faces(self.axis, 0)
        corners = mesh.nodes[faces[:, :3]]
        areas = 0.5 * np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
        )
        reference = _FACE_MASS[mesh.order]
        size = reference.shape[0]
        rows = np.repeat(faces, size, axis=1).ravel()
        cols = np.tile(faces, (1, size)).ravel()
        values = (areas[:, None, None] * reference).ravel()
        face = sp.csr_matrix((values, (rows, cols)), shape=(mesh.n_nodes, mesh.n_nodes))
        reduced = (self.t_nodes.T @ face @ self.t_nodes).tocsr()
        return reduced[self.left][:, self.left].toarray()

    def laws(self, omega: float) -> np.ndarray:
        """The complex laws of the table of the phases at ``omega``."""
        from morphogen.homogenization.harmonic import complex_laws

        laws = complex_laws(self.problem.table.matrices, self.viscous, omega, self.dtemp)
        return laws * self.losses[:, None, None]

    def _assemble(self, omega: float) -> sp.csr_matrix:
        from morphogen.homogenization.fe import assemble

        problem, m = self.problem, self.mesh
        laws = self.laws(omega)
        scheme = problem.integration
        k = assemble(m, 3, problem.mat, np.ascontiguousarray(laws.real), scheme)
        if np.any(laws.imag):
            k = k + 1j * assemble(m, 3, problem.mat, np.ascontiguousarray(laws.imag), scheme)
        return (self._t.T @ k @ self._t).tocsr()

    def dynamic(self, omega: float) -> sp.csr_matrix:
        """``K*(omega) - omega^2 M`` on the masters."""
        if self.stiffness is None or self.viscous:
            self.stiffness = self._assemble(omega)
        return (self.stiffness - omega**2 * self.mass).tocsr()

    def _condense(self, omega: float, ends: np.ndarray) -> np.ndarray:
        """:meth:`dynamic` condensed on the degrees of freedom ``ends``: the last block of its
        factors, the interior eliminated first, on the pivots of the diagonal (a tenth of the
        time of the solutions for each of the ``ends`` on cells of 10,000 nodes). Where such
        pivots are not accurate, which the backward error of a solution tells, those solutions,
        by partial pivoting."""
        dynamic = self.dynamic(omega)
        if not np.any(dynamic.data.imag):
            dynamic = dynamic.real
        if not self.inner.size:
            return dynamic[ends][:, ends].toarray().astype(complex)
        if self._order is None:
            inside = abs(dynamic[self.inner][:, self.inner]).tocsc()
            inside.setdiag(1.0 + inside.sum(axis=1).max())  # (any matrix of this pattern)
            self._order = self.inner[np.argsort(spd_lu(inside).perm_c)]
        reduced = _eliminated(dynamic, self._order, ends)
        if reduced is not None:
            return reduced.astype(complex)
        inside = dynamic[self.inner]
        try:
            solve = spla.splu(inside[:, self.inner].tocsc())
        except RuntimeError:
            raise ValueError(
                f"{self.what}: at {omega:g} rad per unit time the interior of the cell "
                "resonates with its faces held (an undamped cell): shift the frequency"
            ) from None
        coupling = solve.solve(inside[:, ends].toarray())
        out = dynamic[ends][:, ends].toarray() - dynamic[ends][:, self.inner] @ coupling
        return out.astype(complex)

    def condense(self, omega: float) -> np.ndarray:
        """The dynamic stiffness of the two faces, the left one then the right one."""
        return self._condense(omega, np.concatenate([self.lefts, self.rights]))

    def split(self, d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The blocks ``D_LL, D_LR, D_RL, D_RR`` of a matrix of the two faces."""
        n = self.n_face
        return d[:n, :n], d[:n, n:], d[n:, :n], d[n:, n:]

    def blocks(self, omega: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``D_LL, D_LR, D_RL, D_RR`` at ``omega``."""
        return self.split(self.condense(omega))

    def mean(self, q: np.ndarray) -> np.ndarray:
        """The mean displacement over a face of its degrees of freedom."""
        return self.face_mass.sum(axis=0) @ np.asarray(q).reshape(-1, 3) / self.face_area

    def rms(self, q: np.ndarray) -> float:
        """The root mean square of the displacement over a face."""
        q = np.asarray(q).reshape(-1, 3)
        square = float(np.real(np.sum(q.conj() * (self.face_mass @ q))))
        return float(np.sqrt(max(square, 0.0) / self.face_area))

    def section(self, side: int) -> tuple[np.ndarray, np.ndarray]:
        """The triangles of a face (0: left, 1: right) and the row of the table of laws of the
        tetrahedron behind each."""
        from morphogen.mesh.tetra import TET_FACE_MIDS, TET_FACES

        m = self.mesh
        target = m.lower[self.axis] if side == 0 else m.upper[self.axis]
        on_plane = np.abs(m.nodes[:, self.axis] - target) <= m.tolerance()
        faces, owners = [], []
        for f, mids in zip(TET_FACES, TET_FACE_MIDS, strict=True):
            sel = np.flatnonzero(np.all(on_plane[m.elements[:, f]], axis=1))
            columns = list(f) if m.order == 1 else [*f, *mids]
            faces.append(m.elements[sel][:, columns])
            owners.append(sel)
        return np.concatenate(faces), np.concatenate(owners)


class LoadedCondensedCell(CondensedCell):
    """The dynamic stiffness of a :class:`LoadedCell` on its two faces: that of its tangent, on
    the mass of its reference configuration, for the small waves of the cells of a row that all
    bear the load of the endless medium."""

    def __init__(self, cell: LoadedCell, axis: int = 0, *, free=(), loss_factors=None,
                 what: str = "a condensed cell"):  # fmt: skip
        self._place(axis, free, what)
        self.materials, self.mesh, self.density = cell.materials, cell.mesh, cell.density
        self.dtemp, self.viscous = 0.0, {}
        self._tangent = cell.lossy(loss_factors, what)
        self._join()

    def _assemble(self, omega: float) -> sp.csr_matrix:
        return (self._t.T @ self._tangent @ self._t).tocsr()


def _eliminated(matrix: sp.csr_matrix, first: np.ndarray, last: np.ndarray):
    """The Schur complement of a symmetric matrix on the unknowns ``last``, the ``first`` ones
    eliminated in their order without pivoting; None where that is not accurate."""
    n = len(first)
    order = np.concatenate([first, last])
    a = matrix[order][:, order].tocsc()
    try:
        lu = spla.splu(a, permc_spec="NATURAL", diag_pivot_thresh=0.0,
                       options={"SymmetricMode": True})  # fmt: skip
    except RuntimeError:
        return None
    natural = np.arange(len(order))
    if not (np.array_equal(lu.perm_r, natural) and np.array_equal(lu.perm_c, natural)):
        return None
    right = np.random.default_rng(0).standard_normal(len(order)).astype(a.dtype)
    x = lu.solve(right)
    error = np.abs(a @ x - right) / (abs(a) @ np.abs(x) + np.abs(right))
    if not float(np.max(error)) <= _BACKWARD:
        return None
    return lu.L[n:, n:].toarray() @ lu.U[n:, n:].toarray()


def _triangle(order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The weights (their sum 1/2), the shapes and their derivatives of a triangle at the
    points of a rule of degree 4 (Dunavant)."""
    a, b = 0.445948490915965, 0.091576213509771
    points = np.array([[a, a], [1 - 2 * a, a], [a, 1 - 2 * a],
                       [b, b], [1 - 2 * b, b], [b, 1 - 2 * b]])  # fmt: skip
    weights = 0.5 * np.repeat([0.223381589678011, 0.109951743655322], 3)
    r, s = points.T
    bary = np.stack([1 - r - s, r, s], axis=1)
    slopes = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    if order == 1:
        return weights, bary, np.broadcast_to(slopes, (6, 3, 2))
    pairs = ((0, 1), (1, 2), (2, 0))
    n = np.hstack([bary * (2 * bary - 1),
                   np.stack([4 * bary[:, i] * bary[:, j] for i, j in pairs], axis=1)])  # fmt: skip
    dn = np.empty((6, 6, 2))
    for i in range(3):
        dn[:, i] = (4 * bary[:, i, None] - 1) * slopes[i]
    for k, (i, j) in enumerate(pairs):
        dn[:, 3 + k] = 4 * (bary[:, i, None] * slopes[j] + bary[:, j, None] * slopes[i])
    return weights, n, dn


class Lead:
    """The uniform waveguide that continues a cell beyond its left (``side`` 0) or right (1)
    face, half a space or half a beam: the section of the face, the storage moduli of its
    phases at each frequency (no loss: the shares of the power are those of its waves)."""

    def __init__(self, cell: CondensedCell, side: int):
        from morphogen.homogenization.bloch import _STRAINS

        if isinstance(cell, LoadedCondensedCell):
            raise ValueError(f"{cell.what}: a medium that continues a loaded cell would bear its "
                             "load: end the row by a cell in its natural state")  # fmt: skip
        self.cell, self.side = cell, int(side)
        m, axis = cell.mesh, cell.axis
        faces, owners = cell.section(side)
        rows = cell.problem.mat[owners]
        across = [a for a in range(3) if a != axis]
        weights, shapes, slopes = _triangle(m.order)
        x = m.nodes[faces][:, :, across]  # triangles x nodes x 2
        jac = np.einsum("tni,qnj->tqij", x, slopes)
        det = jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]
        gradients = np.einsum("qnj,tqji->tqni", slopes, np.linalg.inv(jac))
        area = np.abs(det) * weights  # triangles x points
        # the strains of the shapes: across the axis, and those of the derivative along it
        size = faces.shape[1]
        flat = np.einsum("tqni,ivc->tqvnc", gradients, _STRAINS[across])
        along = np.einsum("qn,vc->qvnc", shapes, _STRAINS[axis])
        self._flat = flat.reshape(*flat.shape[:3], 3 * size)
        self._along = np.broadcast_to(along.reshape(len(weights), 6, 3 * size),
                                      self._flat.shape)  # fmt: skip
        self._area, self._rows = area, rows
        nodes, place = np.unique(faces, return_inverse=True)
        self._dofs = (3 * place.reshape(faces.shape)[..., None] + np.arange(3)).reshape(
            len(faces), -1
        )
        # the nodes of the section by the masters of the face
        columns = cell.left if side == 0 else cell.right
        t = cell.t_nodes[nodes][:, columns]
        if np.any(np.abs(np.asarray(t.sum(axis=1)).ravel() - 1.0) > 1e-9):
            raise ValueError(f"{cell.what}: a face of the row tied to nodes out of it")
        self._t = sp.kron(t, sp.identity(3)).tocsr()
        self._size = 3 * nodes.size
        block = np.einsum("tq,t,qa,qb->tab", area, cell.density[owners], shapes, shapes)
        self.mass = self._scatter(np.kron(block, np.eye(3)))
        self._stiffness = None
        self._ax = np.arange(cell.n_face) % 3 == axis

    def _scatter(self, blocks: np.ndarray) -> np.ndarray:
        n = blocks.shape[1]
        rows = np.repeat(self._dofs, n, axis=1).ravel()
        cols = np.tile(self._dofs, (1, n)).ravel()
        full = sp.csr_matrix((blocks.ravel(), (rows, cols)), shape=(self._size, self._size))
        return np.asarray((self._t.T @ full @ self._t).todense())

    def matrices(self, omega: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``E0, E1, E2`` at ``omega``: the stiffness across the axis, its coupling with the
        derivative along it, the stiffness of this derivative."""
        if self._stiffness is None or self.cell.viscous:
            laws = self.cell.laws(omega).real[self._rows]
            law = np.einsum("tvw,tqwb->tqvb", laws, self._flat)
            e0 = np.einsum("tq,tqva,tqvb->tab", self._area, self._flat, law, optimize=True)
            e1 = np.einsum("tq,tqva,tqvb->tab", self._area, self._along, law, optimize=True)
            law = np.einsum("tvw,tqwb->tqvb", laws, self._along)
            e2 = np.einsum("tq,tqva,tqvb->tab", self._area, self._along, law, optimize=True)
            self._stiffness = tuple(self._scatter(e) for e in (e0, e1, e2))
        return self._stiffness

    def waves(self, omega: float) -> LeadWaves:
        """The waves of the waveguide that leave towards ``+axis`` and towards ``-axis``."""
        e0, e1, e2 = self.matrices(omega)
        a, t = self._ax, ~self._ax
        dynamic = e0 - omega**2 * self.mass
        skew = e1 - e1.T
        scale = max(float(np.abs(e0).max()), float(np.abs(e2).max()))
        mirrored = all(
            float(np.abs(block).max(initial=0.0)) <= 1e-10 * scale
            for block in (e0[np.ix_(a, t)], e2[np.ix_(a, t)], skew[np.ix_(a, a)],
                          skew[np.ix_(t, t)])
        )  # fmt: skip
        n = len(e0)
        if mirrored:  # (A + k^2 B) (phi_t, psi) = 0, phi_a = i k psi
            order = np.concatenate([np.flatnonzero(t), np.flatnonzero(a)])
            split = int(t.sum())
            lhs, rhs = np.zeros((n, n)), np.zeros((n, n))
            lhs[:split, :split] = dynamic[np.ix_(t, t)]
            lhs[split:, split:] = dynamic[np.ix_(a, a)]
            lhs[split:, :split] = skew[np.ix_(a, t)]
            rhs[:split, :split] = e2[np.ix_(t, t)]
            rhs[split:, split:] = e2[np.ix_(a, a)]
            rhs[:split, split:] = -skew[np.ix_(t, a)]
            # the inverses of the squares: accurate for the long waves of a beam, whose
            # squared wavenumbers are far below those of its near fields
            inverses, z = sla.eig(-np.linalg.solve(lhs, rhs), check_finite=False)
            squares = 1.0 / inverses
            squares = np.where(np.abs(squares.imag) <= _REAL * np.abs(squares), squares.real,
                               squares)  # fmt: skip
            k = np.sqrt(squares.astype(complex))
            k = np.where(k.imag > 0.0, -k, k)  # those that decay towards +axis
            right = np.empty((n, n), dtype=complex)
            right[order[:split]] = z[:split]
            right[order[split:]] = 1j * k * z[split:]
            left = np.where(a[:, None], -right, right)
            wave_numbers = np.concatenate([k, -k])
            shapes = np.hstack([right, left])
        else:
            zero, one = np.zeros((n, n)), np.eye(n)
            pencil = np.block([[zero, one], [-np.linalg.solve(e2, dynamic),
                                             -1j * np.linalg.solve(e2, skew)]])  # fmt: skip
            wave_numbers, vectors = sla.eig(pencil, check_finite=False)
            real = np.abs(wave_numbers.imag) <= _REAL * np.abs(wave_numbers)
            wave_numbers = np.where(real, wave_numbers.real, wave_numbers)
            shapes = vectors[:n]
        shapes = shapes / np.linalg.norm(shapes, axis=0)
        tractions = e1 @ shapes - 1j * (e2 @ shapes) * wave_numbers
        power = -0.5 * omega * np.imag(np.sum(shapes.conj() * tractions, axis=0))
        real = wave_numbers.imag == 0.0
        towards = np.where(real, power > 0.0, wave_numbers.imag < 0.0)
        if int(towards.sum()) != n:
            raise ValueError(f"{self.cell.what}: at {omega:g} rad per unit time a wave of the "
                             "lead is at its cut-off: shift the frequency")  # fmt: skip
        sets = [np.flatnonzero(towards), np.flatnonzero(~towards)]
        return LeadWaves(self.cell, omega, *(
            (wave_numbers[s], shapes[:, s], tractions[:, s], np.where(real, power, 0.0)[s])
            for s in sets
        ))  # fmt: skip


class LeadWaves:
    """The waves of a :class:`Lead` at a frequency: ``forward`` (towards ``+axis``) and
    ``backward``, each the wavenumbers, the shapes, their tractions on a face of normal
    ``+axis`` and the power that each propagating one carries towards ``+axis``."""

    def __init__(self, cell: CondensedCell, omega: float, forward, backward):
        self.cell, self.omega, self.forward, self.backward = cell, omega, forward, backward

    def impedance(self, side: int) -> np.ndarray:
        """The dynamic stiffness of the lead on its end, the waves leaving it: beyond the right
        (``side`` 1) or the left (0) end of a row."""
        _, shapes, tractions, _ = self.forward if side == 1 else self.backward
        z = np.linalg.solve(shapes.T, tractions.T).T
        return -z if side == 1 else z

    def propagating(self) -> np.ndarray:
        """The forward waves that propagate, by decreasing wavenumber."""
        k, _, _, power = self.forward
        which = np.flatnonzero(power > 0.0)
        return which[np.argsort(-k[which].real, kind="stable")]

    def incident(self, wave) -> tuple[complex, np.ndarray, np.ndarray, float]:
        """The wavenumber, the shape, the traction and the power of the forward wave that
        moves along a direction (``"P"``: the axis, ``"S"``: the first axis across it, or a
        vector), scaled to a unit mean displacement along it, or of the propagating wave of
        a number (from 0, by decreasing wavenumber), scaled to a unit mean square."""
        what = self.cell.what
        k, shapes, tractions, _ = self.forward
        which = self.propagating()
        if isinstance(wave, (int, np.integer)):
            if not 0 <= int(wave) < which.size:
                raise ValueError(f"{what}: incident: {which.size} waves propagate in the lead "
                                 f"at {self.omega:g} rad per unit time, got {wave}")  # fmt: skip
            j = which[int(wave)]
            factor = 1.0 / self.cell.rms(shapes[:, j])
            return self._scaled(k[j], shapes[:, j] * factor, tractions[:, j] * factor)
        d = direction_of(wave, self.cell.axis, what)
        best = None
        while which.size:  # the waves of one wavenumber together: their shapes may mix
            same = which[np.abs(k[which] - k[which[0]]) <= 1e-6 * abs(k[which[0]])]
            which = np.setdiff1d(which, same, assume_unique=True)
            which = which[np.argsort(-k[which].real, kind="stable")]
            means = np.stack([self.cell.mean(shapes[:, j]) for j in same], axis=1)
            weights = means.conj().T @ d
            shape = shapes[:, same] @ weights
            size = self.cell.rms(shape)
            along = d @ self.cell.mean(shape)
            share = abs(along) / size if size > 0.0 else 0.0
            if best is None or share > best[0]:
                best = (share, k[same[0]], shape, tractions[:, same] @ weights, along)
        if best is None or best[0] < 0.1:
            raise ValueError(f"{what}: incident: no wave of the lead that propagates at "
                             f"{self.omega:g} rad per unit time moves along {wave!r}")  # fmt: skip
        _, number, shape, traction, along = best
        return self._scaled(number, shape / along, traction / along)

    def _scaled(self, k, shape, traction) -> tuple[complex, np.ndarray, np.ndarray, float]:
        power = -0.5 * self.omega * float(np.imag(np.vdot(shape, traction)))
        return complex(k), shape, traction, power


def direction_of(wave, axis: int, what: str) -> np.ndarray:
    """The unit vector of a polarization: ``"P"`` along the axis of the row, ``"S"`` along the
    first axis across it, or a vector of three components."""
    if isinstance(wave, str):
        if wave.upper() not in ("P", "S"):
            raise ValueError(f"{what}: a direction: 'P', 'S' or three components, got {wave!r}")
        d = np.zeros(3)
        d[axis if wave.upper() == "P" else (1 if axis == 0 else 0)] = 1.0
        return d
    d = np.asarray(wave, dtype=float).ravel()
    norm = float(np.linalg.norm(d))
    if d.size != 3 or not norm > 0.0:
        raise ValueError(f"{what}: a direction: 'P', 'S' or three components, got {wave!r}")
    return d / norm
