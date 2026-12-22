"""Generalized continuum crystal plasticity in plane strain: the slip of a crystal limited
by the energy of the gradients that the Cosserat continuum or the micromorphic approach
attach to it.

**Slip** (small strains, the slip systems of the plane: directions ``m_s`` at angles to
``x``, normals ``n_s`` the directions turned by +90°). The plastic part of the deformation is
``Σ γ_s m_s ⊗ n_s``; the resolved shear stress ``τ_s = σ : m_s ⊗ n_s``; the flow is
viscoplastic, ``γ̇_s = <(|τ_s| - R) / K>^N sign(τ_s)`` (Norton; ``K`` small and ``N`` large
approach the rate-independent law ``|τ_s| ≤ R``), integrated by the backward Euler method,
point by point, with its consistent tangent; ``R = τ_c + H p`` with the cumulated slip ``p
= Σ ∫|γ̇_s|``.

**Cosserat crystal** (Forest, Cailletaud & Sievert 1997; Forest & Sedláček 2003): the
deformation ``e = ∇u + ε · Φ`` (not symmetric) is split into its elastic part and the
slips, ``σ = λ (tr eᵉ) 1 + 2μ {eᵉ} + 2μ_c }eᵉ{``, and the curvature ``κ = ∇Φ`` stays
elastic, ``m = (β + γ) κ`` in the plane: the lattice rotates with ``Φ``, the slips make
the skew stress ``2μ_c }eᵉ{``, and the curvature (the density of geometrically necessary
dislocations) costs ``β + γ``.

**Micromorphic slip** (Forest 2009, the micromorphic approach; the gradient of internal
variable of Aifantis 1984 as its limit): a scalar degree of freedom ``χ``, the micromorphic
counterpart of ``p``, with the energy ``½ H_χ (p - χ)² + ½ A ∇χ · ∇χ``: the generalized
stresses ``a = -H_χ (p - χ)``, ``b = A ∇χ``, the balance ``div b = a``, and the hardening
``R = τ_c + H p + H_χ (p - χ)``; for large ``H_χ``, ``χ → p`` and ``R → τ_c + H p - A Δp``,
the criterion ``|τ + A Δγ| ≤ τ_c`` of Forest (2006, table 2.4) in single slip.

**Problems** (:class:`PlasticProblem`): the mixed elements of
:mod:`morphogen.continua.space`, prescribed and periodic conditions with a macroscopic part,
Newton's method with line search, the steps divided when it fails.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from morphogen import stopping
from morphogen.continua.elasticity import CosseratElasticity
from morphogen.continua.problem import _checked_solve
from morphogen.continua.space import GeneralizedSpace
from morphogen.continua.theories import theory


@dataclass(frozen=True)
class SlipCrystal:
    """A crystal of the plane and its slip (see the module): the elasticity (a
    :class:`CosseratElasticity` for a Cosserat crystal, a :class:`CauchyElasticity` for a
    classical or micromorphic one), the angles of the slip directions to ``x`` (radians, in
    the axes of the crystal), the critical resolved shear stress ``tau_c`` (``inf``: an
    elastic phase), the linear hardening ``hardening``, Norton's ``viscosity`` and
    ``exponent``, and for the micromorphic slip the coupling ``h_chi`` and the modulus
    ``a_chi`` of the gradient (``h_chi = 0``: no micromorphic variable)."""

    elasticity: object
    angles: tuple = (0.0,)
    tau_c: float = math.inf
    hardening: float = 0.0
    viscosity: float = 1.0
    exponent: float = 10.0
    h_chi: float = 0.0
    a_chi: float = 0.0

    @property
    def kind(self) -> str:
        if isinstance(self.elasticity, CosseratElasticity):
            return "cosserat"
        return "scalar" if self.a_chi > 0 or self.h_chi > 0 else "cauchy"

    @property
    def elastic(self) -> bool:
        return not math.isfinite(self.tau_c)


def _slip_tensors(angles, orientation) -> np.ndarray:
    """``m_s ⊗ n_s`` (n_s x 9) of slip directions at ``angles + orientation`` to ``x``."""
    out = []
    for a in np.asarray(angles, dtype=float) + orientation:
        m = np.array([math.cos(a), math.sin(a), 0.0])
        n = np.array([-math.sin(a), math.cos(a), 0.0])
        out.append(np.outer(m, n).ravel())
    return np.array(out)


def slip_update(c, p_tensors, eps, gamma_old, p_old, dt, tau_c, hardening, viscosity,
                exponent, h_chi=0.0, chi=None, tol=1e-12, max_iter=80):  # fmt: skip
    """The backward Euler update of the slips of ``N`` points (see the module): ``c`` (N, 9,
    9) the elasticity of the force stress, ``p_tensors`` (N, n_s, 9) the slip tensors (their
    symmetric parts for a classical crystal), ``eps`` (N, 9) the deformation (strain) at
    the end of the step, ``gamma_old`` (N, n_s) and ``p_old`` (N,) the slips and cumulated
    slip, ``chi`` (N,) the micromorphic variable. Returns the stress (N, 9), the slips, the
    cumulated slip and the derivatives ``dσ/de`` (N, 9, 9), ``dΔγ/de`` (N, n_s, 9) and
    ``dΔγ/dχ`` (N, n_s).

    The flow rule is inverted, ``|τ_s| - R = K (|Δγ_s| / Δt)^(1/N)``, and solved for ``z_s =
    (|Δγ_s| / Δt)^(1/N)`` on the systems that slip (their set found by trials): a
    well-conditioned system even for large exponents, whose Newton iterations start from the
    rate-independent slips."""
    n_pts, n_s = gamma_old.shape
    chi = np.zeros(n_pts) if chi is None else np.asarray(chi, dtype=float)
    cp = np.einsum("nab,nsb->nsa", c, p_tensors)  # C : P_s
    g = np.einsum("nsa,nra->nsr", p_tensors, cp)  # P_s : C : P_r
    ee_trial = eps - np.einsum("ns,nsa->na", gamma_old, p_tensors)
    sigma_trial = np.einsum("nab,nb->na", c, ee_trial)
    tau_trial = np.einsum("nsa,na->ns", p_tensors, sigma_trial)
    hh = hardening + h_chi
    r0 = tau_c + hardening * p_old + h_chi * (p_old - chi)
    over = np.abs(tau_trial) - r0[:, None]
    active = (over > 0) & np.isfinite(tau_c)
    k, nexp = float(viscosity), float(exponent)
    sign = np.where(tau_trial >= 0, 1.0, -1.0)
    dgam = np.zeros((n_pts, n_s))
    z = np.zeros((n_pts, n_s))
    todo = np.flatnonzero(active.any(axis=1))
    for _ in range(n_s + 1):  # the set of the slipping systems
        if not len(todo):
            break
        act = active[todo]
        sg = sign[todo]
        ssr = sg[:, :, None] * sg[:, None, :] * g[todo] + hh  # (m, s, r)
        ov = np.abs(tau_trial[todo]) - r0[todo, None]
        # start: the rate-independent slips of the active systems, no more than the flow
        eye = np.eye(n_s)[None]
        a_ri = np.where(act[:, :, None] & act[:, None, :], ssr, eye)
        g_ri = np.linalg.solve(a_ri, np.where(act, np.maximum(ov, 0.0), 0.0)[..., None])[..., 0]
        zz = np.where(act, (np.maximum(g_ri, 0.0) / dt) ** (1.0 / nexp), 0.0)
        zz = np.minimum(zz, np.where(act, np.maximum(ov, 0.0) / k, 0.0))

        def residual(zz, ov=ov, ssr=ssr, act=act):
            gg = dt * zz**nexp
            f = ov - np.einsum("msr,mr->ms", ssr, np.where(act, gg, 0.0)) - k * zz
            f = np.where(act, f, 0.0)
            # complementarity: a system held at z = 0 that would unload does not count
            return np.where(act & (zz <= 0) & (f < 0), 0.0, f)

        f = residual(zz)
        scale = np.maximum(np.abs(ov).max(axis=1), 1e-300)
        for _ in range(max_iter):
            norm = np.abs(f).max(axis=1)
            if np.all(norm <= tol * scale + 1e-14 * k):
                break
            moving = act & ~((zz <= 0) & (f == 0))
            dg = dt * nexp * zz ** (nexp - 1.0)
            jac = -ssr * dg[:, None, :] - k * eye
            jac = np.where(moving[:, :, None] & moving[:, None, :], jac, -eye)
            step = -np.linalg.solve(jac, f[..., None])[..., 0]
            step = np.where(moving, step, 0.0)
            alpha = np.ones(len(zz))
            for _ in range(40):  # damped: the residual decreases and z stays >= 0
                trial = np.maximum(zz + alpha[:, None] * step, 0.0)
                f_new = residual(trial)
                bad = (np.abs(f_new).max(axis=1) > norm * (1 - 1e-4 * alpha)) & (norm > tol * scale)
                if not np.any(bad):
                    break
                alpha = np.where(bad, 0.5 * alpha, alpha)
            zz = np.maximum(zz + alpha[:, None] * step, 0.0)
            f = residual(zz)
        act = act & (zz > 0)  # the systems that do not slip leave the set
        gg = np.where(act, dt * zz**nexp, 0.0)
        # systems that should slip but were left out, or slip backwards: another set
        signed = sg[:, :, None] * sg[:, None, :] * g[todo]
        tau_new = sg * (np.abs(tau_trial[todo]) - np.einsum("msr,mr->ms", signed, gg))
        r_new = r0[todo] + hh * gg.sum(axis=1)
        missing = ~act & (
            np.abs(tau_new) - r_new[:, None] > 1e-10 * np.maximum(scale, 1.0)[:, None]
        )
        z[todo] = zz
        dgam[todo] = sg * gg
        active[todo] = act
        if not np.any(missing):
            break
        redo = np.flatnonzero(missing.any(axis=1))
        active[todo[redo]] |= missing[redo]
        todo = todo[redo]
    gamma = gamma_old + dgam
    p = p_old + np.abs(dgam).sum(axis=1)
    sigma = sigma_trial - np.einsum("ns,nsa->na", dgam, cp)
    # tangents from the converged inverted flow rule on the slipping systems
    slipping = np.abs(dgam) > 0
    dgdz = np.where(slipping, dt * nexp * np.maximum(z, 1e-300) ** (nexp - 1.0), 0.0)
    ssr = sign[:, :, None] * sign[:, None, :] * g + hh
    jac = -ssr * dgdz[:, None, :] - k * np.eye(n_s)[None]
    both = slipping[:, :, None] & slipping[:, None, :]
    jac = np.where(both, jac, -np.eye(n_s)[None])
    dfde = np.where(slipping[..., None], sign[..., None] * cp, 0.0)  # (n, s, 9)
    dfdchi = np.where(slipping, h_chi, 0.0)
    dz_de = -np.linalg.solve(jac, dfde)
    dz_dchi = -np.linalg.solve(jac, dfdchi[..., None])[..., 0]
    ddg_de = sign[..., None] * dgdz[..., None] * dz_de
    ddg_dchi = sign * dgdz * dz_dchi
    tangent = c - np.einsum("nsa,nsb->nab", cp, ddg_de)
    return sigma, gamma, p, tangent, ddg_de, ddg_dchi


@dataclass
class PlasticPath:
    """The steps of a plastic problem: load factors, the means of the measures and stresses
    of the box at each step (named after the theory), the reactions of the prescribed sets,
    the Newton iterations, the final degrees of freedom and state, and with ``fields`` those
    of every step."""

    loads: np.ndarray
    means: list
    reactions: list
    iterations: np.ndarray
    values: np.ndarray
    state: np.ndarray
    fields: list = field(default_factory=list, repr=False)
    states: list = field(default_factory=list, repr=False)
    time_s: float = 0.0


class PlasticProblem:
    """Generalized continuum crystal plasticity on a mesh of triangles (plane strain, see
    the module): ``materials`` a :class:`SlipCrystal` (every phase) or a dict of the phases,
    all Cosserat crystals, or all with the micromorphic slip, or all classical;
    ``orientations`` the angle (radians) of the crystal of every element (zero by default)."""

    def __init__(self, mesh, materials, orientations=None):
        phases = [int(p) for p in np.unique(mesh.phase)]
        if isinstance(materials, SlipCrystal):
            materials = {p: materials for p in phases}
        materials = {int(k): v for k, v in dict(materials).items()}
        kinds = {m.kind for m in materials.values()}
        if len(kinds) != 1:
            raise ValueError(f"the crystals of a problem follow one theory, got {sorted(kinds)}")
        self.kind = kinds.pop()
        self.theory = theory(self.kind)
        self.space = GeneralizedSpace(mesh, self.theory.n_g(2))
        self.mesh = self.space.mesh
        if self.space.dimension != 2:
            raise ValueError("crystal plasticity of the plane: a mesh of triangles")
        order = sorted(materials)
        index = {p: k for k, p in enumerate(order)}
        self.materials = [materials[p] for p in order]
        self._mat = np.array([index[int(p)] for p in self.mesh.phase], dtype=np.int64)
        self.orientations = (np.zeros(self.mesh.n_elements) if orientations is None
                             else np.asarray(orientations, dtype=float))  # fmt: skip
        n_s = {len(m.angles) for m in self.materials}
        if len(n_s) != 1:
            raise ValueError("every crystal of a problem has the same number of slip systems")
        self.n_s = n_s.pop()
        self.t2 = self.theory.operator(2)  # measures of the primary gradients
        q = len(self.space.points[1])
        self.n_points = self.mesh.n_elements * q
        # per point: the elasticity of the force stress (9 x 9) and the slip tensors
        cs = []
        for m in self.materials:
            law = m.elasticity
            cs.append(law.matrix[:9, :9])
        self._c = np.array(cs)
        p_el = np.array([_slip_tensors(self.materials[self._mat[e]].angles, self.orientations[e])
                         for e in range(self.mesh.n_elements)])  # fmt: skip
        if self.kind != "cosserat":  # strains: the symmetric parts
            p_el = 0.5 * (
                p_el + p_el.reshape(*p_el.shape[:2], 3, 3).transpose(0, 1, 3, 2).reshape(p_el.shape)
            )
        self._p = np.repeat(p_el, q, axis=0)  # (points, n_s, 9)
        self._pmat = np.repeat(self._mat, q)
        self._dt = 1.0

    # -- the state: slips (n_s) and cumulated slip at every point --------------------

    def initial_state(self) -> np.ndarray:
        return np.zeros((self.n_points, self.n_s + 1))

    def _point_law(self, measures, state, dt):
        """Stresses (P, n_measures), their tangent (P, n_measures, n_measures) and the new
        state of the measures (P, n_measures) at every point."""
        n_pts = len(measures)
        n_m = self.theory.n_measures
        stress = np.zeros((n_pts, n_m))
        tangent = np.zeros((n_pts, n_m, n_m))
        new = state.copy()
        for k, m in enumerate(self.materials):
            sel = np.flatnonzero(self._pmat == k)
            if not len(sel):
                continue
            d_full = m.elasticity.matrix
            meas = measures[sel]
            eps = meas[:, :9]
            chi = meas[:, 9] if self.kind == "scalar" else None
            c = np.broadcast_to(self._c[k], (len(sel), 9, 9))
            sig, gam, p, dsde, ddg_de, ddg_dchi = slip_update(
                c, self._p[sel], eps, state[sel, : self.n_s], state[sel, self.n_s], dt,
                m.tau_c, m.hardening, m.viscosity, m.exponent, m.h_chi, chi)  # fmt: skip
            new[sel, : self.n_s] = gam
            new[sel, self.n_s] = p
            stress[sel, :9] = sig
            tangent[sel, :9, :9] = dsde
            if self.kind == "cosserat":  # the couple stresses: elastic curvature
                stress[sel, 9:] = meas[:, 9:] @ d_full[9:, 9:].T
                tangent[sel, 9:, 9:] = d_full[9:, 9:]
            elif self.kind == "scalar":
                hc, ac = m.h_chi, m.a_chi
                sgn = np.where(gam - state[sel, : self.n_s] != 0,
                               np.sign(gam - state[sel, : self.n_s]), 0.0)  # fmt: skip
                dp_de = np.einsum("ns,nsa->na", sgn, ddg_de)
                dp_dchi = np.einsum("ns,ns->n", sgn, ddg_dchi)
                stress[sel, 9] = -hc * (p - chi)
                tangent[sel, 9, :9] = -hc * dp_de
                tangent[sel, 9, 9] = hc * (1.0 - dp_dchi)
                cp = np.einsum("nab,nsb->nsa", c, self._p[sel])
                tangent[sel, :9, 9] = -np.einsum("nsa,ns->na", cp, ddg_dchi)
                stress[sel, 10:13] = ac * meas[:, 10:13]
                tangent[sel, 10:13, 10:13] = ac * np.eye(3)
        return stress, tangent, new

    def _assemble(self, values, state, tangent=True):
        """The internal forces, the tangent (CSR data, or None) and the new state."""
        space = self.space
        q = len(space.points[1])
        dofs = space.element_dofs()
        rhs = np.zeros(space.n_dofs)
        data = space.new_matrix_data() if tangent else np.zeros(0)
        new_state = state.copy()
        n_el = self.mesh.n_elements
        t2 = self.t2
        if tangent:
            self._stress = np.zeros((self.n_points, self.theory.n_measures))
        for first in range(0, n_el, self.space.chunk):
            part = slice(first, min(first + self.space.chunk, n_el))
            b, w = space.operators(part)
            prim = np.einsum("mqai,mi->mqa", b, np.asarray(values)[dofs[part]])
            m = prim.shape[0]
            meas = prim.reshape(m * q, -1) @ t2.T
            pts = slice(first * q, (first + m) * q)
            s, ds, new = self._point_law(meas, state[pts], self._dt)
            new_state[pts] = new
            if tangent:
                self._stress[pts] = s
            sg = (s @ t2).reshape(m, q, -1)
            fe = np.einsum("mq,mqai,mqa->mi", w, b, sg)
            if tangent:
                kg = np.einsum("ab,pbc,cd->pad", t2.T, ds, t2).reshape(
                    m, q, t2.shape[1], t2.shape[1]
                )
                ke = np.einsum("mq,mqai,mqab,mqbj->mij", w, b, kg, b, optimize=True)
            else:
                ke = np.zeros((m, 1, 1))
            space.add(first, ke, fe, data, rhs)
        return rhs, (data if tangent else None), new_state

    def _measures(self, values):
        space = self.space
        dofs = space.element_dofs()
        out = []
        for first in range(0, self.mesh.n_elements, self.space.chunk):
            part = slice(first, min(first + self.space.chunk, self.mesh.n_elements))
            b, _ = space.operators(part)
            prim = np.einsum("mqai,mi->mqa", b, np.asarray(values)[dofs[part]])
            out.append(prim.reshape(-1, prim.shape[-1]) @ self.t2.T)
        return np.concatenate(out)

    def means(self, values, state) -> dict:
        """The means over the box of the measures and of the stresses (their names: those
        of the last assembly, the converged step) and of the cumulated slip (``p``)."""
        meas = self._measures(values)
        n_el, chunk = self.mesh.n_elements, self.space.chunk
        weights = np.concatenate([self.space.shape(slice(f, min(f + chunk, n_el)))[3].ravel()
                                  for f in range(0, n_el, chunk)])  # fmt: skip
        lengths = np.asarray(self.mesh.upper, dtype=float) - np.asarray(
            self.mesh.lower, dtype=float
        )
        size = float(np.prod(lengths[:2]))
        out = self.theory.unpack(weights @ meas / size)
        stress = getattr(self, "_stress", np.zeros_like(meas))
        out.update(self.theory.unpack(weights @ stress / size, names=list(self.theory.stresses)))
        out["p"] = float(weights @ state[:, self.n_s] / size)
        return out

    def run(self, loads, prescribed=(), *, macro=None, periodic=(), duration: float = 1.0,
            tol: float = 1e-8, max_newton: int = 30, max_cuts: int = 10,
            fields: bool = False) -> PlasticPath:  # fmt: skip
        """Follow the load factors ``loads`` (increasing from 0): prescribed entries
        ``(nodes, components, values)`` (values per unit load factor), ``macro`` the vector
        of the macroscopic part per unit load factor (:meth:`GeneralizedSpace.vector`),
        ``periodic`` the axes along which the fluctuation is periodic; ``duration`` the time
        of a unit load factor (viscoplasticity)."""
        t0 = time.perf_counter()
        space = self.space
        n = self.mesh.n_nodes
        master = np.arange(n)
        for axis in periodic:
            pairs = self.mesh.periodic_pairs(axis)
            master[pairs[:, 1]] = pairs[:, 0]
        for _ in range(4):
            master = master[master]
        heads = np.unique(master)
        red_offset = np.full(n, -1, dtype=np.int64)
        red_offset[heads] = np.concatenate([[0], np.cumsum(space.nd[heads])[:-1]])
        rows = np.arange(space.n_dofs)
        node_of = np.repeat(np.arange(n), space.nd)
        cols = red_offset[master[node_of]] + rows - space.offset[node_of]
        t = sp.csr_matrix(
            (np.ones(space.n_dofs), (rows, cols)), shape=(space.n_dofs, int(space.nd[heads].sum()))
        )
        g = np.zeros(space.n_dofs) if macro is None else np.asarray(macro, dtype=float)
        fixed_vals = np.full(t.shape[1], np.nan)
        sets = []
        for nodes, comps, value in prescribed:
            dofs = space.dofs(nodes, comps)
            vals = np.asarray(value, dtype=float)
            if vals.ndim == 1 and vals.size == dofs.shape[0] != dofs.shape[1]:
                vals = vals[:, None]
            vals = np.broadcast_to(vals, dofs.shape)
            red = t[dofs.ravel()].indices
            fixed_vals[red] = vals.ravel() - g[dofs.ravel()]
            sets.append(dofs)
        if periodic and not any(np.any(np.asarray(c) < 2) for _, c, _ in prescribed):
            red = t[space.dofs([0], [0, 1]).ravel()].indices
            fixed_vals[red] = 0.0
        known = ~np.isnan(fixed_vals)
        free = np.flatnonzero(~known)
        wk = np.where(known, fixed_vals, 0.0)
        w = np.zeros(t.shape[1])
        state = self.initial_state()
        u = t @ w
        lam = 0.0
        self._stress = np.zeros((self.n_points, self.theory.n_measures))
        out_loads, out_means, out_reac, its, snaps, kept = (
            [0.0],
            [self.means(u, state)],
            [[np.zeros(s.shape[1]) for s in sets]],
            [0],
            [],
            [],
        )
        if fields:
            snaps.append(u.copy())
            kept.append(state.copy())
        targets = list(np.asarray(loads, dtype=float))
        path, gone = float(np.abs(np.diff(targets, prepend=0.0)).sum()) or 1.0, 0.0
        cuts = 0
        while targets:
            stopping.step(gone / path, f"load factor {lam:.3g}, towards {targets[-1]:.3g}")
            target = targets[0]
            self._dt = (target - lam) * duration
            trial = w.copy()
            trial[known] = target * wk[known]
            ok = False
            scale = None
            for it in range(1, max_newton + 1):
                u_trial = t @ trial + target * g
                r, data, new_state = self._assemble(u_trial, state, True)
                rr = t.T @ r
                norm = float(np.linalg.norm(rr[free]))
                if scale is None:  # the forces of the elements: the size of the residual
                    scale = max(float(np.linalg.norm(r)), norm, 1e-30)
                if it > 1 and norm <= tol * scale:
                    ok = True
                    break
                kr = (t.T @ space.matrix(data) @ t).tocsc()
                try:
                    du = _checked_solve(kr[free][:, free], -rr[free])
                except RuntimeError:
                    break
                alpha = 1.0
                for _ in range(6):
                    probe = trial.copy()
                    probe[free] += alpha * du
                    r2, _, _ = self._assemble(t @ probe + target * g, state, False)
                    n2 = float(np.linalg.norm((t.T @ r2)[free]))
                    if n2 < norm or alpha < 0.05:
                        break
                    alpha *= 0.5
                trial[free] += alpha * du
                scale = max(scale, float(np.linalg.norm(r)))
            if not ok:
                cuts += 1
                if cuts > max_cuts:
                    raise RuntimeError(f"plastic problem: no convergence at load {target:g}")
                targets.insert(0, 0.5 * (lam + target))
                continue
            gone += abs(target - lam)
            w, state, lam, cuts = trial, new_state, target, 0
            targets.pop(0)
            u = t @ w + lam * g
            out_loads.append(lam)
            out_means.append(self.means(u, state))
            out_reac.append([r[s].sum(axis=0) for s in sets])
            its.append(it)
            if fields:
                snaps.append(u.copy())
                kept.append(state.copy())
        return PlasticPath(np.array(out_loads), out_means, out_reac, np.array(its), u, state,
                           snaps, kept, time.perf_counter() - t0)  # fmt: skip


__all__ = ["PlasticPath", "PlasticProblem", "SlipCrystal", "slip_update"]
