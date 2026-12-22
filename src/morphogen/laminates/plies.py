"""The plies of a laminate: unidirectional composites, fabrics (cross-plies), nonwoven mats,
3D weaves, metal and ceramic plates, polymers and foams, each a layer of uniform thickness
with its stiffness in its plane, its transverse shear, its density, its expansion and its
strengths.

A ply is orthotropic in its axes (1 along the fibres or the warp, 2 across them in the
plane, 3 through the thickness): ``E1``, ``E2``, ``G12``, ``nu12`` in its plane, ``G13`` and
``G23`` across it, the strengths ``Xt``, ``Xc`` (along 1, tension and compression), ``Yt``,
``Yc`` (along 2) and ``S`` (in-plane shear), and the failure criterion of its kind
(:mod:`morphogen.laminates.failure`). Units are those of the library of materials: Pa, m,
kg/m^3, 1/K. The kinds:

* ``ud``: unidirectional fibres in a matrix, from engineering constants
  (:meth:`Ply.orthotropic`), from a fibre and a matrix of the library by micromechanics
  (:meth:`Ply.from_constituents`: the composite cylinders of Hashin & Rosen, the transverse
  shear of Christensen & Lo), or from the catalog (:data:`CATALOG`);
* ``fabric``: a balanced or unbalanced cross-ply fabric, the in-plane stiffness of its warp
  and weft as the plies of a 0/90 sublaminate (the mosaic model of Ishikawa & Chou 1982),
  knocked down by the crimp, its strengths those of the symmetric sublaminate when its fibres break
  (:meth:`Ply.fabric`);
* ``nonwoven``: a mat of fibres random in its plane, isotropic in it: the invariants of
  Tsai & Pagano of its unidirectional ply, ``U1`` and ``U4``, ``U5`` (:meth:`Ply.nonwoven`),
  its strengths those of the quasi-isotropic laminate of that ply when its fibres break
  (Halpin & Kardos 1978);
* ``woven_3d``: an orthogonal 3D weave, its tows along the warp, the weft and through the
  thickness averaged at uniform strain (Cox & Flanagan 1997, NASA CR-4750)
  (:meth:`Ply.woven_3d`);
* ``metal``, ``ceramic``, ``polymer``: isotropic plates from the library
  (:meth:`Ply.from_library`) or from their constants (:meth:`Ply.isotropic`);
* ``foam``: a cellular solid of a relative density, by the scaling laws of Gibson & Ashby
  (1997): ``E* = E_s phi^2``, ``nu* = 1/3``, a plateau stress ``0.3 sigma_s phi^(3/2)``
  (:meth:`Ply.foam`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from morphogen._utils import as_number

#: The kinds of plies
KINDS = ("ud", "fabric", "nonwoven", "woven_3d", "metal", "ceramic", "polymer", "foam")
#: The failure criterion of each kind (:mod:`morphogen.laminates.failure`)
DEFAULT_CRITERION = {
    "ud": "tsai_wu",
    "fabric": "tsai_wu",
    "nonwoven": "principal",
    "woven_3d": "tsai_wu",
    "metal": "von_mises",
    "ceramic": "mohr_coulomb",
    "polymer": "von_mises",
    "foam": "deshpande_fleck",
}
#: The kinds of plies that are isotropic in their plane
ISOTROPIC = ("nonwoven", "metal", "ceramic", "polymer", "foam")


def _rotation(theta_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """The transformations of the stresses (``T``) and of the engineering strains (``T_e``)
    from the axes of the laminate to those of a ply turned by ``theta`` (degrees)."""
    t = math.radians(theta_deg)
    c, s = math.cos(t), math.sin(t)
    stress = np.array([[c * c, s * s, 2 * s * c], [s * s, c * c, -2 * s * c],
                       [-s * c, s * c, c * c - s * s]])  # fmt: skip
    strain = np.array([[c * c, s * s, s * c], [s * s, c * c, -s * c],
                       [-2 * s * c, 2 * s * c, c * c - s * s]])  # fmt: skip
    return stress, strain


@dataclass(frozen=True)
class Ply:
    """A ply (see the module): its ``name`` and ``kind``, its ``thickness``, its constants
    in its axes (``E1``, ``E2``, ``G12``, ``nu12``, ``G13``, ``G23``), its ``density``, its
    expansions ``alpha1`` and ``alpha2``, its strengths (``Xt``, ``Xc``, ``Yt``, ``Yc``,
    ``S``; None where unknown), its failure ``criterion`` and the ``source`` of its values.
    For an isotropic ply, ``Xt`` and ``Xc`` are its strengths in tension and compression
    (its yield stress for a metal, its plateau stress in compression for a foam)."""

    name: str
    kind: str
    thickness: float
    E1: float
    E2: float
    G12: float
    nu12: float
    G13: float
    G23: float
    density: float
    alpha1: float = 0.0
    alpha2: float = 0.0
    Xt: float | None = None
    Xc: float | None = None
    Yt: float | None = None
    Yc: float | None = None
    S: float | None = None
    criterion: str = ""
    source: str = ""
    cost: float | None = None
    extra: dict = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind: one of {', '.join(KINDS)}, got {self.kind!r}")
        for key in ("thickness", "E1", "E2", "G12", "G13", "G23"):
            value = as_number(getattr(self, key), f"{self.name}: {key}")
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{self.name}: {key} must be positive")
            object.__setattr__(self, key, value)
        if not float(self.density) >= 0.0:
            raise ValueError(f"{self.name}: density must not be negative")
        if self.nu12**2 * self.E2 / self.E1 >= 1.0:
            raise ValueError(f"{self.name}: nu12^2 must stay below E1 / E2")
        for key in ("Xt", "Xc", "Yt", "Yc", "S"):
            value = getattr(self, key)
            if value is not None:
                value = float(value)
                if not value > 0.0:
                    raise ValueError(f"{self.name}: {key} must be positive")
                object.__setattr__(self, key, value)
        if not self.criterion:
            object.__setattr__(self, "criterion", DEFAULT_CRITERION[self.kind])

    # -- stiffness -------------------------------------------------------------------------

    @property
    def nu21(self) -> float:
        return self.nu12 * self.E2 / self.E1

    def Q(self) -> np.ndarray:
        """The reduced stiffness of plane stress in its axes (Voigt 11, 22, 12 with the
        engineering shear)."""
        d = 1.0 - self.nu12 * self.nu21
        q11, q22 = self.E1 / d, self.E2 / d
        q12 = self.nu12 * self.E2 / d
        return np.array([[q11, q12, 0.0], [q12, q22, 0.0], [0.0, 0.0, self.G12]])

    def Qbar(self, angle: float) -> np.ndarray:
        """The reduced stiffness in the axes of the laminate, the ply turned by ``angle``
        (degrees, counterclockwise from the axis 1 of the laminate to that of the ply)."""
        t, te = _rotation(angle)
        return np.linalg.solve(t, self.Q() @ te)

    def Qs(self, angle: float = 0.0) -> np.ndarray:
        """The transverse shear stiffness ``[[Q55, Q45], [Q45, Q44]]`` relating
        ``(tau_13, tau_23)`` to ``(gamma_13, gamma_23)`` in the axes of the laminate."""
        t = math.radians(angle)
        c, s = math.cos(t), math.sin(t)
        r = np.array([[c, -s], [s, c]])
        return r @ np.diag([self.G13, self.G23]) @ r.T

    def alpha_bar(self, angle: float) -> np.ndarray:
        """The expansion in the axes of the laminate (x, y and the engineering xy)."""
        t = math.radians(angle)
        c, s = math.cos(t), math.sin(t)
        a1, a2 = self.alpha1, self.alpha2
        return np.array([a1 * c * c + a2 * s * s, a1 * s * s + a2 * c * c,
                         2.0 * (a1 - a2) * s * c])  # fmt: skip

    def invariants(self) -> dict[str, float]:
        """The invariants of Tsai & Pagano of its in-plane stiffness: ``U1`` to ``U5``."""
        q = self.Q()
        q11, q22, q12, q66 = q[0, 0], q[1, 1], q[0, 1], q[2, 2]
        return {
            "U1": (3 * q11 + 3 * q22 + 2 * q12 + 4 * q66) / 8.0,
            "U2": (q11 - q22) / 2.0,
            "U3": (q11 + q22 - 2 * q12 - 4 * q66) / 8.0,
            "U4": (q11 + q22 + 6 * q12 - 4 * q66) / 8.0,
            "U5": (q11 + q22 - 2 * q12 + 4 * q66) / 8.0,
        }

    @property
    def areal_mass(self) -> float:
        """Its mass per unit area."""
        return self.density * self.thickness

    @property
    def isotropic_in_plane(self) -> bool:
        return self.kind in ISOTROPIC

    def strengths(self) -> dict[str, float | None]:
        return {"Xt": self.Xt, "Xc": self.Xc, "Yt": self.Yt, "Yc": self.Yc, "S": self.S}

    def with_thickness(self, thickness: float) -> Ply:
        """The same ply of another thickness."""
        return replace(self, thickness=float(thickness))

    def degraded(self, mode: str, factor: float = 1e-6) -> Ply:
        """The ply after a failure (the ply discount): a failure of its matrix keeps its
        stiffness along the fibres and divides ``E2``, ``G12``, ``G23`` and ``nu12`` by
        ``1 / factor``; any other failure (its fibres, an isotropic ply) all its moduli."""
        if mode == "matrix" and not self.isotropic_in_plane:
            return replace(self, E2=self.E2 * factor, G12=self.G12 * factor,
                           G23=self.G23 * factor, nu12=self.nu12 * factor,
                           name=f"{self.name} (matrix failed)")  # fmt: skip
        return replace(self, E1=self.E1 * factor, E2=self.E2 * factor, G12=self.G12 * factor,
                       G13=self.G13 * factor, G23=self.G23 * factor, nu12=self.nu12 * factor,
                       name=f"{self.name} (failed)")  # fmt: skip

    # -- constructors ----------------------------------------------------------------------

    @classmethod
    def orthotropic(cls, name: str, *, E1, E2, G12, nu12, thickness, density, G13=None,
                    G23=None, alpha1=0.0, alpha2=0.0, Xt=None, Xc=None, Yt=None, Yc=None,
                    S=None, kind="ud", criterion="", source="", cost=None) -> Ply:  # fmt: skip
        """A ply from its constants (``G13 = G12`` and ``G23 = E2 / (2 (1 + nu23))`` with
        ``nu23 = 0.4`` by default)."""
        G13 = G12 if G13 is None else G13
        G23 = E2 / (2.0 * 1.4) if G23 is None else G23
        return cls(name, kind, thickness, E1, E2, G12, nu12, G13, G23, density, alpha1, alpha2,
                   Xt, Xc, Yt, Yc, S, criterion, source, cost)  # fmt: skip

    @classmethod
    def isotropic(cls, name: str, *, young, poisson, thickness, density, kind="metal",
                  tensile=None, compressive=None, shear=None, alpha=0.0, criterion="",
                  source="", cost=None) -> Ply:  # fmt: skip
        """An isotropic plate: its Young's modulus, Poisson's ratio, density and strengths
        (a metal: its yield stress as ``tensile``; a ceramic: its tensile, or flexural, and
        compressive strengths; a foam: its plateau stress in compression)."""
        if kind not in ISOTROPIC:
            raise ValueError(f"kind: one of {', '.join(ISOTROPIC)} for an isotropic ply")
        g = young / (2.0 * (1.0 + poisson))
        compressive = tensile if compressive is None and kind == "metal" else compressive
        if shear is None and tensile is not None and kind in ("metal", "polymer"):
            shear = tensile / math.sqrt(3.0)
        return cls(name, kind, thickness, young, young, g, poisson, g, g, density, alpha,
                   alpha, tensile, compressive, tensile, compressive, shear, criterion,
                   source, cost)  # fmt: skip

    @classmethod
    def from_library(cls, material: str, thickness: float, *, kind: str | None = None,
                     name: str | None = None, cost=None, library=None) -> Ply:  # fmt: skip
        """An isotropic plate of a material of the library (:mod:`morphogen.library`): a
        metal (its yield stress), a ceramic (its tensile strength, or its flexural strength,
        and its compressive strength), a polymer or a glass."""
        from morphogen.library import entry as library_entry

        entry = library_entry(material, library=library)
        if entry.elasticity[0] != "isotropic":
            raise ValueError(f"{material}: an isotropic material of the library")
        young, poisson = entry.elasticity[1]
        v = entry.values
        category = entry.category
        if kind is None:
            kind = {"metal": "metal", "ceramic": "ceramic", "glass": "ceramic",
                    "polymer": "polymer", "elastomer": "polymer"}.get(category)  # fmt: skip
            if kind is None:
                raise ValueError(f"{material}: a {category}; give the kind of the ply")
        if kind == "metal":
            tensile, compressive = v.get("yield_strength"), v.get("yield_strength")
        else:
            tensile = v.get("tensile_strength", v.get("flexural_strength"))
            compressive = v.get("compressive_strength")
        expansion = v.get("expansion", 0.0)
        expansion = float(np.mean(expansion)) if np.ndim(expansion) else float(expansion)
        return cls.isotropic(name or material, young=young, poisson=poisson,
                             thickness=thickness, density=v.get("density", 0.0), kind=kind,
                             tensile=tensile, compressive=compressive, alpha=expansion,
                             source=f"library: {material} ({', '.join(entry.sources)})",
                             cost=cost)  # fmt: skip

    @classmethod
    def from_constituents(cls, fibre, matrix, fibre_fraction: float, thickness: float, *,
                          name: str | None = None, strengths: dict | None = None,
                          criterion: str = "", cost=None, library=None) -> Ply:  # fmt: skip
        """A unidirectional ply of a fibre and a matrix (names in the library, or
        :class:`~morphogen.homogenization.materials.Material`) at ``fibre_fraction``, by the
        composite cylinders (:func:`~morphogen.homogenization.unidirectional.
        composite_cylinders`): its stiffness, transverse shear and expansions; its density
        by the rule of mixtures; its ``strengths`` (``Xt``, ``Xc``, ``Yt``, ``Yc``, ``S``),
        which micromechanics does not give, as given."""
        from morphogen.homogenization.unidirectional import composite_cylinders
        from morphogen.library import material as library_material

        names = []
        phases = []
        for x in (fibre, matrix):
            if isinstance(x, str):
                names.append(x)
                phases.append(library_material(x, library=library))
            else:
                names.append(getattr(x, "name", "material"))
                phases.append(x)
        f, m = phases
        ud = composite_cylinders(f, m, fibre_fraction)
        k = ud.constants()
        vf = float(fibre_fraction)
        density = None
        if f.density is not None and m.density is not None:
            density = vf * f.density + (1.0 - vf) * m.density
        a_t, a_l = ud.expansion if ud.expansion is not None else (0.0, 0.0)
        s = dict(strengths or {})
        unknown = set(s) - {"Xt", "Xc", "Yt", "Yc", "S"}
        if unknown:
            raise ValueError(f"strengths: Xt, Xc, Yt, Yc, S, not {sorted(unknown)}")
        label = name or f"{names[0]}/{names[1]} {vf:g}"
        return cls(label, "ud", thickness, k["young_axial"], k["young_transverse"],
                   k["shear_axial"], k["poisson_axial"], k["shear_axial"],
                   k["shear_transverse"], density or 0.0, a_l, a_t, s.get("Xt"),
                   s.get("Xc"), s.get("Yt"), s.get("Yc"), s.get("S"), criterion,
                   f"composite cylinders of {names[0]} and {names[1]} at {vf:g}", cost,
                   {"fibre": names[0], "matrix": names[1], "fibre_fraction": vf})  # fmt: skip

    @classmethod
    def fabric(cls, ud: Ply, *, warp: float = 0.5, crimp: float = 1.0,
               thickness: float | None = None, name: str | None = None,
               cost=None) -> Ply:  # fmt: skip
        """A cross-ply fabric of the unidirectional ply ``ud``: its warp the share ``warp``
        of its fibres along its axis 1, its weft across; its in-plane stiffness that of the
        0/90 sublaminate of these shares (Ishikawa & Chou's mosaic), its moduli along the
        fibres times ``crimp`` (1: none); its strengths those of the sublaminate at the
        failure of its fibres (:meth:`~morphogen.laminates.clt.Laminate.last_ply_failure`)."""
        from morphogen.laminates.clt import Laminate

        if not 0.0 < warp < 1.0:
            raise ValueError("warp: between 0 and 1")
        if not 0.0 < crimp <= 1.0:
            raise ValueError("crimp: in (0, 1]")
        h = ud.thickness if thickness is None else float(thickness)
        q = warp * ud.Qbar(0.0) + (1.0 - warp) * ud.Qbar(90.0)
        s = np.linalg.inv(q)
        e1, e2 = crimp / s[0, 0], crimp / s[1, 1]
        nu12 = -s[0, 1] / s[0, 0]
        g12 = 1.0 / s[2, 2]
        g13 = g23 = 1.0 / (warp / ud.G13 + (1.0 - warp) / ud.G23)  # in series across
        a = warp * ud.Qbar(0.0) @ ud.alpha_bar(0.0) + (1 - warp) * ud.Qbar(90.0) @ ud.alpha_bar(
            90.0
        )
        alpha = s @ a
        out = cls(name or f"{ud.name} fabric {warp:g}", "fabric", h, e1, e2, g12, nu12, g13,
                  g23, ud.density, float(alpha[0]), float(alpha[1]), cost=cost,
                  source=f"0/90 mosaic of {ud.name}" + (f", crimp {crimp:g}" if crimp < 1 else ""),
                  extra={"ud": ud.name, "warp": warp, "crimp": crimp})  # fmt: skip
        if None in (ud.Xt, ud.Xc, ud.Yt, ud.Yc, ud.S):
            return out
        sub = Laminate([(ud.with_thickness(0.5 * warp * h), 0.0),
                        (ud.with_thickness(0.5 * (1 - warp) * h), 90.0)],
                       symmetric=True)  # fmt: skip
        strengths = {}
        for key, load in (("Xt", (1, 0, 0)), ("Xc", (-1, 0, 0)), ("Yt", (0, 1, 0)),
                          ("Yc", (0, -1, 0))):  # fmt: skip
            strengths[key] = crimp * sub.last_ply_failure(N=load).load_factor / h
        strengths["S"] = sub.first_ply_failure(N=(0, 0, 1)).load_factor / h
        return replace(out, **strengths)

    @classmethod
    def nonwoven(cls, ud: Ply, *, thickness: float | None = None, name: str | None = None,
                 cost=None) -> Ply:  # fmt: skip
        """A mat of the fibres of the unidirectional ply ``ud`` (at its own fibre fraction)
        random in its plane: isotropic in it, ``E = U1 - U4^2 / U1``, ``nu = U4 / U1``,
        ``G = U5`` (Tsai & Pagano); its strengths in tension and compression those of the
        quasi-isotropic laminate ``[0/45/-45/90]s`` of ``ud`` at the failure of its fibres
        (Halpin & Kardos 1978)."""
        from morphogen.laminates.clt import Laminate

        u = ud.invariants()
        e = u["U1"] - u["U4"] ** 2 / u["U1"]
        nu = u["U4"] / u["U1"]
        g = u["U5"]
        h = ud.thickness if thickness is None else float(thickness)
        alpha = 0.5 * (ud.alpha1 + ud.alpha2)
        if ud.alpha1 != ud.alpha2:  # the isotropic expansion of the random mat
            q = ud.Q()
            a = q @ np.array([ud.alpha1, ud.alpha2, 0.0])
            alpha = float((a[0] + a[1]) / (q[0, 0] + q[1, 1] + 2 * q[0, 1]))
        tensile = compressive = shear = None
        if None not in (ud.Xt, ud.Xc, ud.Yt, ud.Yc, ud.S):
            quasi = Laminate([(ud, a) for a in (0, 45, -45, 90)], symmetric=True)
            hq = quasi.thickness
            tensile = quasi.last_ply_failure(N=(1, 0, 0)).load_factor / hq
            compressive = quasi.last_ply_failure(N=(-1, 0, 0)).load_factor / hq
            shear = quasi.last_ply_failure(N=(0, 0, 1)).load_factor / hq
        g13 = 1.0 / (0.5 / ud.G13 + 0.5 / ud.G23)
        return cls(name or f"{ud.name} mat", "nonwoven", h, e, e, g, nu, g13, g13, ud.density,
                   alpha, alpha, tensile, compressive, tensile, compressive, shear, cost=cost,
                   source=f"fibres of {ud.name} random in the plane",
                   extra={"ud": ud.name})  # fmt: skip

    @classmethod
    def woven_3d(cls, tow: Ply, matrix, *, fractions=(0.3, 0.3, 0.05), thickness: float,
                 name: str | None = None, cost=None, library=None) -> Ply:  # fmt: skip
        """An orthogonal 3D weave: tows of the unidirectional ``tow`` (their own fibre
        fraction) along the warp, the weft and through the thickness, at the shares
        ``fractions`` of the volume, the rest ``matrix`` (a name of the library or a
        :class:`~morphogen.homogenization.materials.Material`); the stiffness the average at
        uniform strain of the tows turned along their directions and of the matrix (Cox &
        Flanagan 1997), reduced to plane stress; its strengths in its plane the share of
        the tows along each direction times their strength (the tows carry the load)."""
        from morphogen.library import material as library_material

        fw, ff, fz = (float(x) for x in fractions)
        if min(fw, ff, fz) < 0.0 or fw + ff + fz >= 1.0:
            raise ValueError("fractions: three shares, not negative, of sum below 1")
        m = library_material(matrix, library=library) if isinstance(matrix, str) else matrix
        c_tow = _tow_stiffness(tow)
        c = (fw * c_tow + ff * _turned(c_tow, "y") + fz * _turned(c_tow, "z")
             + (1.0 - fw - ff - fz) * _isotropic_stiffness(m.young, m.poisson))  # fmt: skip
        s = np.linalg.inv(c)
        e1, e2 = 1.0 / s[0, 0], 1.0 / s[1, 1]
        nu12 = -s[0, 1] / s[0, 0]
        g12, g13, g23 = 1.0 / s[5, 5], 1.0 / s[4, 4], 1.0 / s[3, 3]
        a_tow = np.array([tow.alpha1, tow.alpha2, tow.alpha2, 0.0, 0.0, 0.0])
        a_m = float(np.mean(m.expansion)) if m.expansion is not None else 0.0
        stress = (fw * c_tow @ a_tow + ff * _turned(c_tow, "y") @ a_tow[[1, 0, 2, 3, 4, 5]]
                  + fz * _turned(c_tow, "z") @ a_tow[[2, 1, 0, 3, 4, 5]]
                  + (1.0 - fw - ff - fz) * _isotropic_stiffness(m.young, m.poisson)
                  @ np.array([a_m, a_m, a_m, 0.0, 0.0, 0.0]))  # fmt: skip
        alpha = s @ stress
        rho_m = m.density or 0.0
        density = (fw + ff + fz) * tow.density + (1.0 - fw - ff - fz) * rho_m
        strengths = {}
        if tow.Xt is not None and tow.Xc is not None:
            strengths = {"Xt": fw * tow.Xt, "Xc": fw * tow.Xc, "Yt": ff * tow.Xt,
                         "Yc": ff * tow.Xc}  # fmt: skip
        if tow.S is not None:
            strengths["S"] = tow.S
        return cls(name or f"3D weave of {tow.name}", "woven_3d", float(thickness), e1, e2,
                   g12, nu12, g13, g23, density, float(alpha[0]), float(alpha[1]), cost=cost,
                   source=f"orientation average of {tow.name} tows ({fw:g}, {ff:g}, {fz:g})",
                   extra={"tow": tow.name, "fractions": (fw, ff, fz), "E3": 1.0 / s[2, 2]},
                   **strengths)  # fmt: skip

    @classmethod
    def foam(cls, solid, relative_density: float, thickness: float, *, open_cells: bool = True,
             edge_fraction: float = 0.5, solid_strength: float | None = None,
             name: str | None = None, cost=None, library=None) -> Ply:  # fmt: skip
        """A foam of the ``solid`` (a polymer or a metal of the library) at the relative
        density ``phi``, by the scaling laws of Gibson & Ashby (1997, the gas left out):
        open cells ``E = E_s phi^2``, a plateau stress in compression ``0.3 sigma_s
        phi^(3/2)`` (``sigma_s`` the yield stress of a metal, the strength of a polymer);
        closed cells, the share ``edge_fraction`` ``f`` of their solid in their edges and
        the rest in their faces, ``E = E_s ((f phi)^2 + (1 - f) phi)`` and ``0.3 sigma_s
        (f phi)^(3/2) + 0.4 sigma_s (1 - f) phi``; ``nu = 1/3``. ``solid_strength``: that
        of the solid where the library has none."""
        from morphogen.library import entry as library_entry

        phi = float(relative_density)
        if not 0.0 < phi < 0.3:
            raise ValueError("relative_density: between 0 and 0.3 (a foam)")
        entry = library_entry(solid, library=library)
        es, _ = entry.elasticity[1]
        v = entry.values
        sigma_s = v.get("yield_strength", v.get("tensile_strength", solid_strength))
        f = 1.0 if open_cells else float(edge_fraction)
        if not 0.0 <= f <= 1.0:
            raise ValueError("edge_fraction: between 0 and 1")
        e = es * ((f * phi) ** 2 + (1.0 - f) * phi)
        plateau = None
        if sigma_s is not None:
            plateau = sigma_s * (0.3 * (f * phi) ** 1.5 + 0.4 * (1.0 - f) * phi)
        out = cls.isotropic(name or f"{solid} foam {phi:g}", young=e, poisson=1.0 / 3.0,
                            thickness=thickness, density=phi * v.get("density", 0.0),
                            kind="foam", tensile=plateau, compressive=plateau,
                            source=f"Gibson & Ashby scaling of {solid} at {phi:g}",
                            cost=cost)  # fmt: skip
        return replace(out, extra={"solid": solid, "relative_density": phi,
                                   "open_cells": open_cells, "edge_fraction": f})  # fmt: skip

    def to_config(self) -> dict:
        """The ply as a mapping of its values (JSON)."""
        out = {k: getattr(self, k) for k in ("name", "kind", "thickness", "E1", "E2", "G12",
                                             "nu12", "G13", "G23", "density", "alpha1",
                                             "alpha2", "Xt", "Xc", "Yt", "Yc", "S",
                                             "criterion", "source", "cost")}  # fmt: skip
        return {k: v for k, v in out.items() if v is not None}

    @classmethod
    def from_config(cls, config) -> Ply:
        """A ply from a mapping: its values (:meth:`to_config`), or the name of a ply of the
        catalog (``{"catalog": name}`` or the name alone) with changes (``thickness``...)."""
        if isinstance(config, Ply):
            return config
        if isinstance(config, str):
            return catalog(config)
        if not isinstance(config, dict):
            raise ValueError(f"ply: a mapping, or the name of a ply of the catalog, got {config!r}")
        config = dict(config)
        if "catalog" in config:
            base = catalog(config.pop("catalog"))
            return replace(base, **config) if config else base
        known = {"name", "kind", "thickness", "E1", "E2", "G12", "nu12", "G13", "G23",
                 "density", "alpha1", "alpha2", "Xt", "Xc", "Yt", "Yc", "S", "criterion",
                 "source", "cost"}  # fmt: skip
        unknown = set(config) - known
        if unknown:
            raise ValueError(f"ply: unknown keys {sorted(unknown)}")
        config.setdefault("name", "ply")
        config.setdefault("kind", "ud")
        return cls(**config)


def _isotropic_stiffness(young: float, poisson: float) -> np.ndarray:
    lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    mu = young / (2 * (1 + poisson))
    c = np.zeros((6, 6))
    c[:3, :3] = lam
    c[[0, 1, 2], [0, 1, 2]] += 2 * mu
    c[[3, 4, 5], [3, 4, 5]] = mu
    return c


def _tow_stiffness(tow: Ply) -> np.ndarray:
    """The 6 x 6 stiffness of a transversely isotropic tow, its fibres along x (Voigt 11,
    22, 33, 23, 31, 12), from its constants (``nu23`` from ``G23``)."""
    e1, e2, g12, nu12, g23 = tow.E1, tow.E2, tow.G12, tow.nu12, tow.G23
    nu23 = e2 / (2.0 * g23) - 1.0
    s = np.zeros((6, 6))
    s[0, 0] = 1 / e1
    s[1, 1] = s[2, 2] = 1 / e2
    s[0, 1] = s[1, 0] = s[0, 2] = s[2, 0] = -nu12 / e1
    s[1, 2] = s[2, 1] = -nu23 / e2
    s[3, 3] = 1 / g23
    s[4, 4] = s[5, 5] = 1 / g12
    return np.linalg.inv(s)


def _turned(c: np.ndarray, axis: str) -> np.ndarray:
    """The stiffness of a tow along x turned along y or z (a permutation of the axes)."""
    perm = {"y": (1, 0, 2), "z": (2, 1, 0)}[axis]
    voigt = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (1, 2): 3, (2, 1): 3, (0, 2): 4, (2, 0): 4,
             (0, 1): 5, (1, 0): 5}  # fmt: skip
    pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    out = np.zeros((6, 6))
    for a, (i, j) in enumerate(pairs):
        for b, (k, l) in enumerate(pairs):
            out[voigt[(perm[i], perm[j])], voigt[(perm[k], perm[l])]] = c[a, b]
    return out


# -- the catalog -----------------------------------------------------------------------------


def _catalog() -> dict[str, Ply]:
    mm = 1e-3
    out = {}
    # E-glass/MY750 epoxy of the World-Wide Failure Exercise (Soden et al. 1998, Table 1;
    # as reproduced by Pinho et al. 2005, NASA/TM-2005-213530, Table 4): its fibre
    # fraction, 0.60, also that of its axial modulus by the rule of mixtures with the
    # WWFE's E-glass and epoxy of the library, and its density thereby
    vf = (45.6e9 - 3.35e9) / (74e9 - 3.35e9)
    out["e_glass_my750"] = Ply.orthotropic(
        "E-glass/MY750", E1=45.6e9, E2=16.2e9, G12=5.83e9, nu12=0.278, thickness=0.125 * mm,
        density=vf * 2550.0 + (1 - vf) * 1200.0, Xt=1280e6, Xc=800e6, Yt=40e6, Yc=145e6,
        S=73e6, alpha1=8.6e-6, alpha2=26.4e-6,
        source="WWFE: Soden, Hinton & Kaddour (1998), Table 1 (fibres 0.60; the density "
        "from those of the fibre and the epoxy of the library)")  # fmt: skip
    # the three other laminae of the World-Wide Failure Exercise (Soden et al. 1998, Table
    # 1: their constants, strengths and expansions, initial moduli; their densities from
    # those of the fibres and the epoxies of the library at their fibre fractions), the
    # thicknesses of their plies those of the laminates of the exercise
    wwfe = "WWFE: Soden, Hinton & Kaddour (1998), Table 1 (the density from the library)"
    out["as4_3501_6"] = Ply.orthotropic(
        "AS4/3501-6", E1=126e9, E2=11e9, G12=6.6e9, nu12=0.28, thickness=0.1375 * mm,
        density=0.60 * 1790.0 + 0.40 * 1270.0, Xt=1950e6, Xc=1480e6, Yt=48e6, Yc=200e6,
        S=79e6, alpha1=-1e-6, alpha2=26e-6, source=wwfe)  # fmt: skip
    out["t300_914c"] = Ply.orthotropic(
        "T300/BSL914C", E1=138e9, E2=11e9, G12=5.5e9, nu12=0.28, thickness=0.125 * mm,
        density=0.60 * 1760.0 + 0.40 * 1200.0, Xt=1500e6, Xc=900e6, Yt=27e6, Yc=200e6,
        S=80e6, alpha1=-1e-6, alpha2=26e-6, source=wwfe)  # fmt: skip
    out["e_glass_ly556"] = Ply.orthotropic(
        "E-glass/LY556", E1=53.48e9, E2=17.7e9, G12=5.83e9, nu12=0.278, thickness=0.125 * mm,
        density=0.62 * 2550.0 + 0.38 * 1200.0, Xt=1140e6, Xc=570e6, Yt=35e6, Yc=114e6,
        S=72e6, alpha1=8.6e-6, alpha2=26.4e-6, source=wwfe)  # fmt: skip
    # T700S in the semi-toughened epoxy of its data sheet, normalized to 60 % of fibres;
    # the transverse constants and expansions by micromechanics with the epoxy 3501-6
    t700 = Ply.from_constituents("carbon_t700s", "epoxy_3501_6", 0.6, 0.15 * mm)
    out["t700s_epoxy"] = replace(
        t700, name="T700S/epoxy", E1=125e9, Xt=2450e6, Xc=1570e6, Yt=70e6, S=98e6,
        Yc=250e6,
        source="Toray T700S data sheet (CFA-005; 60 % of fibres, 350 °F epoxy): E1, Xt, "
        "Xc, Yt, S; E2, G12, nu12, G23 and the expansions by the composite cylinders with "
        "the epoxy 3501-6; Yc that epoxy's compressive strength (an estimate)")  # fmt: skip
    # IM7/8552 of the characterization of NASA (Maurya et al. 2023, NASA/TM-20230001560):
    # its moduli and strengths from its tables, its shear law fitted to its curves
    psi = 6894.757293168
    from morphogen.laminates.kinking import ShearLaw

    im7_law = ShearLaw(
        G=650712 * psi, tau_y=82.2469e6, n=6.27721,
        source="Ramberg & Osgood's law: G of Table 18 (engineering strain), tau_y and n "
        "fitted to the mean of the three curves of Fig. 34 up to an engineering shear strain "
        "of 0.05 (laminates/data/im7_8552_shear.csv)")  # fmt: skip
    out["im7_8552"] = Ply.orthotropic(
        "IM7/8552", E1=23105148 * psi, E2=1299337 * psi, G12=650712 * psi, nu12=0.3235,
        G13=763931 * psi, G23=414695 * psi, thickness=0.18 * mm,
        density=190.0 / (1.0 - 0.35) / 0.18e-3 / 1000.0,
        Xt=392337 * psi, Yt=11742 * psi, Yc=34741 * psi, S=14492 * psi,
        source="Maurya, Tanneru, Rajan & Pereira (2023), NASA/TM-20230001560: E1, nu12, Xt "
        "Table 6; E2, Yt Table 8; Yc Table 14; G12, S Table 18 (S the stress at the "
        "engineering shear strain of 0.05 where the report ends its curves, the tests "
        "having gone on unbroken); G23 Table 20; G13 Table 22; the cured ply thickness and "
        "the density (190 g/m2 of fibres at 35 % resin by weight in 0.18 mm) Table 1. Xc "
        "left unknown: the "
        "specimens of Table 12 crushed at their ends; kinking.kinking_strength gives it from "
        "a misalignment")  # fmt: skip
    # its fibres soften in compression: Murphey, Peterson & Grigoriev (2015) measured the
    # fibre's tangent modulus E0 (1 + gamma_1C eps) on IM7/8552, gamma_1C 23.0 on average,
    # that is sigma = E0 e (1 - a e) with a = gamma_1C / 2 at the compressive strain e
    out["im7_8552"] = replace(out["im7_8552"], extra={"shear_law": im7_law, "softening": 11.5})
    out["e_glass_fabric"] = Ply.fabric(out["e_glass_my750"], thickness=0.25 * mm,
                                       crimp=0.9, name="E-glass fabric")  # fmt: skip
    out["carbon_fabric"] = Ply.fabric(out["t700s_epoxy"], thickness=0.25 * mm, crimp=0.9,
                                      name="T700S fabric")  # fmt: skip
    glass = out["e_glass_my750"]
    share = 0.3 / vf  # the mat's fibres against the WWFE ply's
    mat_ud = Ply.from_constituents("e_glass", "epoxy", 0.3, 0.5 * mm,
                                   strengths={"Xt": share * glass.Xt, "Xc": share * glass.Xc,
                                              "Yt": glass.Yt, "Yc": glass.Yc,
                                              "S": glass.S})  # fmt: skip
    out["e_glass_mat"] = replace(Ply.nonwoven(mat_ud, name="E-glass mat"),
                                 source="E-glass and epoxy at 0.30 random in the plane; "
                                 "the strengths of the quasi-isotropic laminate of their "
                                 "ply, its strengths along the fibres those of E-glass/MY750 "
                                 "in proportion to the fibres, across them the same "
                                 "(estimates)")  # fmt: skip
    out["carbon_3d_weave"] = Ply.woven_3d(out["t700s_epoxy"].with_thickness(1 * mm),
                                          "epoxy_3501_6", fractions=(0.45, 0.45, 0.05),
                                          thickness=2 * mm, name="T700S 3D weave")  # fmt: skip
    out["aluminium_7075"] = Ply.from_library("aluminium_7075_t6", 1 * mm, name="Al 7075-T6")
    out["titanium_ti6al4v"] = Ply.from_library("titanium_ti6al4v", 1 * mm, name="Ti-6Al-4V")
    out["steel_s355"] = Ply.from_library("steel_s355", 1 * mm, name="steel S355")
    out["alumina"] = Ply.from_library("alumina", 5 * mm, name="alumina")
    out["silicon_carbide"] = Ply.from_library("silicon_carbide", 5 * mm, name="SiC")
    out["epoxy_foam"] = Ply.foam("epoxy", 0.1, 10 * mm, name="epoxy foam 0.1")
    out["epoxy_foam_closed"] = Ply.foam("epoxy", 0.06, 10 * mm, open_cells=False,
                                        name="epoxy foam 0.06 (closed cells)")  # fmt: skip
    return out


_CATALOG: dict[str, Ply] | None = None


def catalog(name: str | None = None):
    """The plies of the catalog by name (all of them, without ``name``): the plies of the
    World-Wide Failure Exercise and of a data sheet, their fabrics, a mat, a 3D weave, and
    metals, ceramics and foams of the library (see :data:`CATALOG_NAMES`)."""
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = _catalog()
    if name is None:
        return dict(_CATALOG)
    try:
        return _CATALOG[name]
    except KeyError:
        raise ValueError(f"ply: one of {', '.join(_CATALOG)}, got {name!r}") from None


#: The names of the plies of the catalog
CATALOG_NAMES = (
    "e_glass_my750", "as4_3501_6", "t300_914c", "e_glass_ly556", "t700s_epoxy", "im7_8552",
    "e_glass_fabric", "carbon_fabric", "e_glass_mat",
    "carbon_3d_weave", "aluminium_7075", "titanium_ti6al4v", "steel_s355", "alumina",
    "silicon_carbide", "epoxy_foam", "epoxy_foam_closed",
)  # fmt: skip
