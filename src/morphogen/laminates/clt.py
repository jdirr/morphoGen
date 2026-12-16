"""Laminates: plies stacked through the thickness, by the classical lamination theory, with
the transverse shear of the first-order theory (Reissner and Mindlin).

A laminate of plies ``k`` between the heights ``z_k`` and ``z_(k+1)`` (from ``-h/2`` to
``h/2``), each turned by its angle ``theta_k``, has the stiffness

    ``(A, B, D) = sum_k Qbar_k (z_(k+1) - z_k, (z_(k+1)^2 - z_k^2) / 2, (z_(k+1)^3 - z_k^3) / 3)``

relating the resultants and moments ``(N, M)`` (per unit length) to the strains and
curvatures of its middle plane ``(eps0, kappa)``, its plies strained by ``eps0 + z kappa``.
A change of temperature ``dT`` adds the thermal resultants ``(N^T, M^T) = sum_k Qbar_k
alpha_k (...)`` per degree; the stress of a ply is ``Qbar (eps0 + z kappa - alpha dT)``.

The transverse shear stiffness ``F`` (``Q = F gamma``) is that of the equilibrium of the
plate in cylindrical bending (Whitney 1973): a unit shear force along x (then y) makes its
moments vary, the in-plane stresses vary with them through the thickness, and the
equilibrium of each slice gives the transverse shear stresses ``tau(z) = -int_{-h/2}^z
d sigma / dx``; their complementary energy ``1/2 Q . f Q = 1/2 int tau . Qs^-1 tau dz``
gives ``F = f^-1``: ``5/6 G h`` for a homogeneous plate.

:meth:`Laminate.stiffness` gives the stiffness in the form of
:func:`~morphogen.homogenization.plates.plate_stiffness`, so that the panels of
:mod:`morphogen.homogenization.panels` (buckling, vibrations, deflection) take a laminate
as they take a homogenized plate (:meth:`Laminate.buckling`, :meth:`Laminate.frequencies`,
:meth:`Laminate.deflection`).

The strength (:meth:`Laminate.first_ply_failure`) is the smallest strength ratio of the
plies (:mod:`morphogen.laminates.failure`) at the bottom, the middle and the top of each,
the thermal stresses residual; :meth:`Laminate.last_ply_failure` discounts each ply as it
fails (its matrix, or all its moduli) and loads the laminate again until no ply is left,
its ultimate load the largest load factor of that sequence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from morphogen.laminates.failure import discount, strength_ratios
from morphogen.laminates.plies import Ply

#: The positions in a ply at which its stresses are checked (from its bottom, in its
#: thickness)
POSITIONS = (0.0, 0.5, 1.0)


@dataclass(frozen=True)
class Layer:
    """A ply of a laminate and its angle (degrees, counterclockwise from the axis x of the
    laminate to the axis 1 of the ply)."""

    ply: Ply
    angle: float = 0.0


@dataclass
class Response:
    """The response of a laminate to resultants, moments and a change of temperature: the
    ``strains`` (``eps_x``, ``eps_y``, ``gamma_xy``) and ``curvatures`` of its middle plane;
    the heights ``z`` of the points checked (layers x positions) and the stresses there in
    the axes of the laminate (``stress``) and of the plies (``ply_stress``), and their
    ``thermal`` parts in the axes of the plies."""

    strains: np.ndarray
    curvatures: np.ndarray
    z: np.ndarray
    stress: np.ndarray
    ply_stress: np.ndarray
    thermal: np.ndarray
    ply_strain: np.ndarray


@dataclass
class Failure:
    """The first failure of the plies of a laminate: the ``load_factor`` of the loads at
    which it occurs, the ``layer`` (from the bottom), the ``position`` in it (0 its bottom,
    1 its top) and the ``mode``; ``ratios``, the smallest strength ratio of each layer
    (``inf`` where it does not fail or is not checked) and ``unchecked``, the layers whose
    strengths are unknown."""

    load_factor: float
    layer: int
    position: float
    mode: str
    ratios: np.ndarray
    unchecked: tuple = ()


@dataclass
class Progressive:
    """The failure of a laminate ply by ply: its ``first`` failure, the ``events`` (load
    factor, layer, mode, discount) in order, and its ultimate ``load_factor``, the largest
    load factor of the sequence."""

    first: Failure
    events: list = field(default_factory=list)
    load_factor: float = 0.0


def _layers(items) -> list[Layer]:
    out = []
    for item in items:
        if isinstance(item, Layer):
            out.append(item)
        elif isinstance(item, Ply):
            out.append(Layer(item, 0.0))
        elif isinstance(item, dict):
            item = dict(item)
            angle = float(item.pop("angle", 0.0))
            out.append(Layer(Ply.from_config(item.pop("ply", item)), angle))
        else:
            ply, angle = item
            out.append(Layer(Ply.from_config(ply), float(angle)))
    return out


class Laminate:
    """Plies stacked from the bottom (``layers``: :class:`Layer`, plies, ``(ply, angle)``
    pairs or mappings ``{"ply": ..., "angle": ...}``, a ply a :class:`~morphogen.
    laminates.plies.Ply`, its mapping or the name of a ply of the catalog);
    ``symmetric``: the plies given are the lower half, mirrored above it."""

    def __init__(self, layers, *, symmetric: bool = False, name: str = "") -> None:
        items = _layers(layers)
        if not items:
            raise ValueError("a laminate of one ply at least")
        if symmetric:
            items = items + items[::-1]
        self.layers: tuple[Layer, ...] = tuple(items)
        self.name = name
        h = np.array([layer.ply.thickness for layer in self.layers])
        self.thickness = float(h.sum())
        self.z = np.concatenate([[0.0], np.cumsum(h)]) - 0.5 * self.thickness

    def __len__(self) -> int:
        return len(self.layers)

    def __repr__(self) -> str:
        return f"<Laminate {self.code()} h={self.thickness:.4g}>"

    def code(self) -> str:
        """The stacking sequence from the bottom, the plies by their names where they
        differ (``[0/45/-45/90/...]``)."""
        names = {layer.ply.name for layer in self.layers}
        parts = []
        for layer in self.layers:
            angle = f"{layer.angle:g}"
            parts.append(angle if len(names) == 1 else f"{layer.ply.name}:{angle}")
        return "[" + "/".join(parts) + "]"

    # -- stiffness -------------------------------------------------------------------------

    @cached_property
    def _qbar(self) -> list[np.ndarray]:
        return [layer.ply.Qbar(layer.angle) for layer in self.layers]

    @cached_property
    def _qstack(self) -> np.ndarray:
        return np.array(self._qbar)

    @cached_property
    def _rotations(self) -> tuple[np.ndarray, np.ndarray]:
        from morphogen.laminates.plies import _rotation

        pairs = [_rotation(layer.angle) for layer in self.layers]
        return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])

    @cached_property
    def _alphas(self) -> np.ndarray:
        return np.array([layer.ply.alpha_bar(layer.angle) for layer in self.layers])

    @cached_property
    def abd(self) -> np.ndarray:
        """The 6 x 6 stiffness ``[[A, B], [B, D]]`` (Voigt x, y, xy, engineering shear)."""
        a, b, d = (np.zeros((3, 3)) for _ in range(3))
        for q, z0, z1 in zip(self._qbar, self.z[:-1], self.z[1:], strict=True):
            a += q * (z1 - z0)
            b += q * (z1**2 - z0**2) / 2.0
            d += q * (z1**3 - z0**3) / 3.0
        return np.block([[a, b], [b, d]])

    @property
    def A(self) -> np.ndarray:
        return self.abd[:3, :3]

    @property
    def B(self) -> np.ndarray:
        return self.abd[:3, 3:]

    @property
    def D(self) -> np.ndarray:
        return self.abd[3:, 3:]

    @cached_property
    def compliance(self) -> np.ndarray:
        return np.linalg.inv(self.abd)

    @cached_property
    def thermal_resultants(self) -> np.ndarray:
        """``(N^T, M^T)`` of a unit change of temperature, the laminate held flat."""
        out = np.zeros(6)
        for layer, q, z0, z1 in zip(self.layers, self._qbar, self.z[:-1], self.z[1:],
                                    strict=True):  # fmt: skip
            qa = q @ layer.ply.alpha_bar(layer.angle)
            out[:3] += qa * (z1 - z0)
            out[3:] += qa * (z1**2 - z0**2) / 2.0
        return out

    @cached_property
    def shear_stiffness(self) -> np.ndarray:
        """The transverse shear stiffness ``F`` (2 x 2, ``(Q_x, Q_y) = F (gamma_xz,
        gamma_yz)``) of the equilibrium of cylindrical bending (see the module)."""
        g, w = np.polynomial.legendre.leggauss(4)  # exact for the quartic integrands
        taus = []
        for direction in (0, 1):
            unit = np.zeros(6)
            unit[3 + direction] = 1.0  # dM_x / dx = Q_x = 1, or dM_y / dy = Q_y = 1
            grad = self.compliance @ unit  # d(eps0, kappa) / dx_i
            pick = [0, 2] if direction == 0 else [2, 1]  # (tau_xz, tau_yz) from these
            tau = np.zeros(2)
            pieces = []
            for q, z0, z1 in zip(self._qbar, self.z[:-1], self.z[1:], strict=True):
                # d tau / dz = -d sigma / dx_i, linear in z within the layer
                r0 = -(q @ (grad[:3] + z0 * grad[3:]))[pick]
                r1 = -(q @ (grad[:3] + z1 * grad[3:]))[pick]
                dz = z1 - z0
                u = 0.5 * (g + 1.0) * dz  # heights of the Gauss points above z0
                values = tau + np.outer(u, r0) + 0.5 * np.outer(u * u / dz, r1 - r0)
                pieces.append((0.5 * dz * w, values))
                tau = tau + 0.5 * (r0 + r1) * dz
            taus.append(pieces)
        f = np.zeros((2, 2))
        for layer, a, b in zip(self.layers, taus[0], taus[1], strict=True):
            s = np.linalg.inv(layer.ply.Qs(layer.angle))
            ti = {0: a[1], 1: b[1]}
            for i in (0, 1):
                for j in (0, 1):
                    f[i, j] += float(np.sum(a[0] * np.einsum("pa,ab,pb->p", ti[i], s, ti[j])))
        return np.linalg.inv(0.5 * (f + f.T))

    @cached_property
    def mass_moments(self) -> np.ndarray:
        """``int rho``, ``int rho z`` and ``int rho z^2`` per unit area (about the middle)."""
        out = np.zeros(3)
        for layer, z0, z1 in zip(self.layers, self.z[:-1], self.z[1:], strict=True):
            rho = layer.ply.density
            out += rho * np.array([z1 - z0, (z1**2 - z0**2) / 2.0, (z1**3 - z0**3) / 3.0])
        return out

    @property
    def mass(self) -> float:
        """The mass per unit area."""
        return float(self.mass_moments[0])

    @property
    def cost(self) -> float | None:
        """The cost per unit area (the costs of the plies per unit mass), None if a ply has
        none."""
        costs = [layer.ply.cost for layer in self.layers]
        if any(c is None for c in costs):
            return None
        return float(sum(c * layer.ply.areal_mass for c, layer in zip(costs, self.layers,
                                                                     strict=True)))  # fmt: skip

    @property
    def symmetric(self) -> bool:
        """Whether its coupling ``B`` vanishes (relative to ``A h``)."""
        return bool(np.abs(self.B).max() <= 1e-9 * np.abs(self.A).max() * self.thickness)

    @property
    def balanced(self) -> bool:
        """Whether ``A16`` and ``A26`` vanish (relative to ``A11``)."""
        a = self.A
        return bool(max(abs(a[0, 2]), abs(a[1, 2])) <= 1e-9 * abs(a[0, 0]))

    def membrane(self) -> dict[str, float]:
        """The moduli of the homogeneous plate of its thickness with its membrane compliance
        (the curvatures free): ``Ex``, ``Ey``, ``Gxy``, ``nuxy``, ``nuyx``."""
        return _constants(self.compliance[:3, :3], self.thickness)

    def bending(self) -> dict[str, float]:
        """The moduli of the homogeneous plate of its thickness with its bending compliance
        (the membrane strains free)."""
        return _constants(self.compliance[3:, 3:], self.thickness**3 / 12.0)

    def stiffness(self) -> dict:
        """Its stiffness as :func:`~morphogen.homogenization.plates.plate_stiffness` gives
        that of a homogenized plate (the middle as reference): ``A``, ``B``, ``D``,
        ``tensor``, ``compliance``, ``membrane``, ``bending``, ``thickness``, ``reference``,
        ``thermal_resultants``, ``thermal_strains``, ``thermal_curvatures``,
        ``shear_stiffness``, ``shear_moduli``, ``mass``, ``mass_moments`` and
        ``rotary_inertia``."""
        from morphogen.homogenization.plates import GENERALIZED

        # plate_stiffness's: the resultants of the plate held flat (-int Q alpha, compressive
        # when heated), its free strains and curvatures -S^-1 of them
        held = -self.thermal_resultants
        free = -self.compliance @ held
        f = self.shear_stiffness
        h = self.thickness
        return {
            "A": self.A.copy(), "B": self.B.copy(), "D": self.D.copy(),
            "tensor": self.abd.copy(), "compliance": self.compliance.copy(),
            "membrane": self.membrane(), "bending": self.bending(), "thickness": h,
            "reference": 0.0, "generalized": GENERALIZED,
            "thermal_resultants": held,
            "thermal_strains": free[:3], "thermal_curvatures": free[3:],
            "shear_stiffness": f, "shear_compliance": np.linalg.inv(f),
            "shear_moduli": {"G13": float(f[0, 0] / (5.0 / 6.0 * h)),
                             "G23": float(f[1, 1] / (5.0 / 6.0 * h))},
            "mass": self.mass, "mass_moments": self.mass_moments.copy(),
            "rotary_inertia": float(self.mass_moments[2]),
        }  # fmt: skip

    # -- the response and the strength ----------------------------------------------------

    def response(self, N=(0.0, 0.0, 0.0), M=(0.0, 0.0, 0.0), temperature: float = 0.0, *,
                 held: bool = False) -> Response:  # fmt: skip
        """The strains, curvatures and stresses under the resultants ``N`` (``Nx``, ``Ny``,
        ``Nxy``, per unit length), the moments ``M`` and a change of ``temperature``;
        ``held``: the curvatures held at zero (the membrane of a closed shell, the wall of
        a cylinder under pressure: its strains ``A^-1 N``, the moments ``M`` left out)."""
        loads = np.concatenate([np.asarray(N, dtype=float), np.asarray(M, dtype=float)])
        if loads.shape != (6,):
            raise ValueError("N and M: three components each")
        dt = float(temperature)
        if held:
            a_inv = np.linalg.inv(self.A)
            e = np.concatenate([a_inv @ (loads[:3] + dt * self.thermal_resultants[:3]),
                                np.zeros(3)])  # fmt: skip
            e_th = np.concatenate([a_inv @ (dt * self.thermal_resultants[:3]), np.zeros(3)])
        else:
            e = self.compliance @ (loads + dt * self.thermal_resultants)
            e_th = self.compliance @ (dt * self.thermal_resultants)
        zs = (self.z[:-1, None] + np.asarray(POSITIONS)[None, :]
              * (self.z[1:] - self.z[:-1])[:, None])  # fmt: skip
        q = self._qstack
        t, te = self._rotations
        alpha = self._alphas
        strain = e[None, None, :3] + zs[:, :, None] * e[None, None, 3:]
        stress = np.einsum("kij,kpj->kpi", q, strain - dt * alpha[:, None, :])
        strain_th = e_th[None, None, :3] + zs[:, :, None] * e_th[None, None, 3:]
        thermal = np.einsum("kij,kpj->kpi", t,
                            np.einsum("kij,kpj->kpi", q,
                                      strain_th - dt * alpha[:, None, :]))  # fmt: skip
        ply_stress = np.einsum("kij,kpj->kpi", t, stress)
        ply_strain = np.einsum("kij,kpj->kpi", te, strain)
        z = zs
        return Response(e[:3], e[3:], z, stress, ply_stress, thermal, ply_strain)

    def first_ply_failure(self, N=(0.0, 0.0, 0.0), M=(0.0, 0.0, 0.0), temperature: float = 0.0,
                          criterion: str | None = None, *, skip=(), held: bool = False,
                          **kwargs) -> Failure:  # fmt: skip
        """The first failure of a ply under the loads ``N`` and ``M`` times the load factor,
        a change of ``temperature`` residual (not scaled): the smallest strength ratio of
        the plies at their bottoms, middles and tops (``criterion``: that of each ply by
        default; ``skip``: layers left out; ``held``: the curvatures held at zero, see
        :meth:`response`)."""
        dt = float(temperature)
        mech = self.response(N, M, 0.0, held=held)
        res = self.response((0, 0, 0), (0, 0, 0), dt, held=held) if dt else None
        ratios = np.full(len(self.layers), math.inf)
        unchecked = []
        groups: dict[int, list[int]] = {}
        for k, layer in enumerate(self.layers):
            if k not in skip:
                groups.setdefault(id(layer.ply), []).append(k)
        p = len(POSITIONS)
        best = (math.inf, -1, 0.0, "")
        for idx in groups.values():
            ply = self.layers[idx[0]].ply
            stress = mech.ply_stress[idx].reshape(-1, 3)
            residual = None if res is None else res.ply_stress[idx].reshape(-1, 3)
            try:
                r, modes = strength_ratios(ply, stress, residual, criterion, **kwargs)
            except ValueError:
                unchecked.extend(idx)
                continue
            r = r.reshape(len(idx), p)
            ratios[idx] = r.min(axis=1)
            flat = int(np.argmin(r))
            if r.flat[flat] < best[0]:
                i, j = divmod(flat, p)
                best = (float(r.flat[flat]), idx[i], POSITIONS[j], str(modes[flat]))
        return Failure(best[0], best[1], best[2], best[3], ratios, tuple(sorted(set(unchecked))))

    def last_ply_failure(self, N=(0.0, 0.0, 0.0), M=(0.0, 0.0, 0.0), temperature: float = 0.0,
                         criterion: str | None = None, *, factor: float = 1e-6,
                         collapse: float = 1e3, held: bool = False,
                         **kwargs) -> Progressive:  # fmt: skip
        """The failure ply by ply (see the module): each ply discounted as it fails (its
        matrix: ``E2``, ``G12``, ``G23``, ``nu12`` times ``factor``; its fibres, or an
        isotropic ply: all its moduli), until the plies left no longer carry the loads
        (their compliance along the loads ``collapse`` times that of the sound laminate)
        or every ply has failed; the ultimate load factor the largest of the sequence."""
        if held and len(self.layers) > 1:
            merged, origin = self._merged()
            if len(merged) < len(self.layers):  # the same plies at the same angles fail alike
                out = merged.last_ply_failure(N, M, temperature, criterion, factor=factor,
                                              collapse=collapse, held=True, **kwargs)  # fmt: skip
                out.first.layer = origin[out.first.layer] if out.first.layer >= 0 else -1
                out.first.ratios = np.array([out.first.ratios[merged_index]
                                             for merged_index in self._merged_index()])  # fmt: skip
                out.events = [(f, origin[k], m, d) for f, k, m, d in out.events]
                return out
        layers = list(self.layers)
        state = ["intact"] * len(layers)
        first = None
        events = []
        ultimate = 0.0
        loads = np.concatenate([np.asarray(N, dtype=float), np.asarray(M, dtype=float)])

        def compliance(lam: Laminate) -> float:
            if held:
                return float(loads[:3] @ np.linalg.solve(lam.A, loads[:3]))
            return float(loads @ lam.compliance @ loads)

        sound = compliance(self)
        for _ in range(3 * len(layers) + 3):
            done = {k for k, s in enumerate(state) if s == "all"}
            if len(done) == len(layers):
                break
            current = Laminate(layers)
            if sound > 0.0 and compliance(current) > collapse * sound:
                break  # the plies left do not carry the loads: the laminate has failed
            fail = current.first_ply_failure(N, M, temperature, criterion, skip=done,
                                             held=held, **kwargs)  # fmt: skip
            if first is None:
                first = fail
            if not math.isfinite(fail.load_factor):
                ultimate = math.inf
                break
            k = fail.layer
            how = discount(self.layers[k].ply, fail.mode)
            if how == "matrix" and state[k] == "matrix":
                how = "all"
            state[k] = how if state[k] == "intact" else "all"
            ply = self.layers[k].ply.degraded("matrix" if state[k] == "matrix" else "all",
                                              factor)  # fmt: skip
            layers[k] = Layer(ply, layers[k].angle)
            events.append((fail.load_factor, k, fail.mode, state[k]))
            ultimate = max(ultimate, fail.load_factor)
        return Progressive(first, events, ultimate)

    def _merged_index(self) -> list[int]:
        """The index of each layer among the merged layers (:meth:`_merged`)."""
        keys = []
        out = []
        for layer in self.layers:
            key = (id(layer.ply), layer.angle)
            if key not in keys:
                keys.append(key)
            out.append(keys.index(key))
        return out

    def _merged(self) -> tuple[Laminate, list[int]]:
        """The layers of the same ply at the same angle merged into one (the order of the
        plies is of no account for a membrane): the laminate and the first layer of each."""
        index = self._merged_index()
        thickness: dict[int, float] = {}
        origin: dict[int, int] = {}
        for k, (layer, m) in enumerate(zip(self.layers, index, strict=True)):
            thickness[m] = thickness.get(m, 0.0) + layer.ply.thickness
            origin.setdefault(m, k)
        layers = [Layer(self.layers[origin[m]].ply.with_thickness(thickness[m]),
                        self.layers[origin[m]].angle) for m in sorted(origin)]  # fmt: skip
        return Laminate(layers), [origin[m] for m in sorted(origin)]

    # -- panels ----------------------------------------------------------------------------

    def buckling(self, size, edges: str = "SSSS", N=None, **kwargs):
        """The buckling of a rectangular panel ``a x b`` of the laminate under the membrane
        resultants ``N`` (negative in compression), its edges ``edges``
        (:func:`~morphogen.homogenization.panels.panel_buckling`: its load factors
        ``values`` and their shapes)."""
        from morphogen.homogenization.panels import panel_buckling

        return panel_buckling(self.stiffness(), size, edges, N, **kwargs)

    def frequencies(self, size, edges: str = "SSSS", **kwargs):
        """The natural angular frequencies of a rectangular panel of the laminate
        (:func:`~morphogen.homogenization.panels.panel_frequencies`)."""
        from morphogen.homogenization.panels import panel_frequencies

        return panel_frequencies(self.stiffness(), size, edges, **kwargs)

    def deflection(self, size, edges: str = "SSSS", pressure: float = 1.0, **kwargs):
        """The deflection of a rectangular panel of the laminate under a uniform pressure
        (:func:`~morphogen.homogenization.panels.panel_deflection`)."""
        from morphogen.homogenization.panels import panel_deflection

        return panel_deflection(self.stiffness(), size, edges, pressure, **kwargs)

    def to_config(self) -> list[dict]:
        """The layers as mappings ``{"ply": ..., "angle": ...}`` (JSON)."""
        return [{"ply": layer.ply.to_config(), "angle": layer.angle} for layer in self.layers]


def _constants(compliance: np.ndarray, scale: float) -> dict[str, float]:
    s = compliance * scale
    return {"Ex": float(1.0 / s[0, 0]), "Ey": float(1.0 / s[1, 1]), "Gxy": float(1.0 / s[2, 2]),
            "nuxy": float(-s[0, 1] / s[0, 0]), "nuyx": float(-s[0, 1] / s[1, 1])}  # fmt: skip
