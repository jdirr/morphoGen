"""What the tools of the mechanics of a morphology share: the behaviour of a phase in their forms
(its fields, the material that they give), the loading path, the figures of the responses, and
the files of a path.

The behaviour of one phase of the form is elastic, von Mises elasto-(visco)plasticity
(Lemaitre & Chaboche: isotropic and kinematic hardening, Norton's viscosity), the crystal
plasticity of Méric & Cailletaud on the slip systems of its grains (turned by their
orientations), porous plasticity (Gurson-Tvergaard-Needleman, Rousselier, the elliptic
criterion of Abouaf), a material file of Z-set, or an MFront behaviour when MGIS is
installed; the other phases are elastic or voids, with the elastic constants of the form,
and the materials of the configurations may replace those of any phase. Stresses are in
the unit of the elastic moduli (the defaults take the modulus of the first phase, 1, as
unit); times in that of the viscosities."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from morphogen.gui.tools import Field, elastic_tables, given
from morphogen.homogenization.behaviours import HILL_COMPONENTS

#: The Voigt components of the loading paths (11, 22, 33, 23, 31, 12; engineering shears)
COMPONENTS = ("11", "22", "33", "23", "31", "12")

#: The stem of the files of the realization, as in the runs of configurations
STEM = "sample_0000"

#: The choice of a behaviour of the workspace (a material point, an import of Z-set)
KEPT = ("workspace", "a behaviour of the workspace (B: a material point, a Z-set file)")


def _behaviours() -> tuple:
    """The behaviours offered for a phase (MFront when MGIS is installed), and those of the
    workspace."""
    out = [
        ("elastic", "elastic"),
        ("mises", "von Mises elasto-(visco)plasticity (Lemaitre-Chaboche)"),
        ("crystal", "crystal plasticity of the grains (Méric-Cailletaud)"),
        ("porous", "porous plasticity (Gurson-Tvergaard-Needleman, Rousselier, Abouaf)"),
        ("zmat", "a material file of Z-set (gen_evp, porous_plastic)"),
        ("viscoelastic", "linear viscoelasticity (generalized Maxwell: Prony series)"),
        ("hyperelastic", "hyperelasticity (neo-Hookean to Ogden, foams, fibres; finite strains)"),
        ("damage", "isotropic damage of quasi-brittle solids"),
        ("mazars", "Mazars' damage of concrete (tension and compression)"),
    ]
    if importlib.util.find_spec("mgis") is not None:
        out.append(("mfront", "an MFront behaviour (integrated by MGIS)"))
    return (*out, KEPT)


def _kept_field() -> Field:
    """The behaviour of the workspace chosen (an item: its material under ``"material"``)."""
    return Field(
        "kept",
        "item",
        label="behaviour of the workspace",
        items=("behaviour",),
        required=True,
        when={"behaviour": "workspace"},
        doc="with its own elasticity (the elastic constants of the form unused)",
    )


FAMILIES = (
    ("octahedral", "octahedral {111}<110> (FCC)"),
    ("cube", "cube {100}<110>"),
    ("bcc110", "{110}<111> (BCC)"),
    ("bcc112", "{112}<111> (BCC)"),
    ("basal", "basal (0001)<11-20> (hexagonal)"),
    ("prismatic", "prismatic {10-10}<11-20> (hexagonal)"),
    ("pyramidal_a", "pyramidal {10-11}<11-20> (hexagonal)"),
    ("pyramidal_ca", "pyramidal {10-11}<11-23> (hexagonal, c + a)"),
    ("pyramidal2_ca", "pyramidal {11-22}<11-23> (hexagonal, c + a)"),
)

TWIN_FAMILIES = (
    ("twin111", "{111}<11-2> (FCC)"),
    ("twin112", "{112}<11-1> (BCC)"),
    ("twin1012", "{10-12}<10-1-1> (hexagonal)"),
    ("twin1011", "{10-11}<10-1-2> (hexagonal)"),
    ("twin1122", "{11-22}<11-2-3> (hexagonal)"),
    ("twin1121", "{11-21}<-1-126> (hexagonal)"),
)

CLEAVAGE_PLANES = (
    ("none", "none"),
    ("cube", "{100} (cubic)"),
    ("dodecahedral", "{110} (cubic)"),
    ("octahedral", "{111} (cubic)"),
    ("basal", "basal (0001) (hexagonal)"),
    ("prismatic", "prismatic {10-10} (hexagonal)"),
)

CRITERIA = (
    ("gurson", "Gurson-Tvergaard-Needleman"),
    ("rousselier", "Rousselier"),
    ("elliptic", "elliptic (Abouaf, Green, Shima-Oyane: powders, foams)"),
)

NUCLEATION = (
    ("none", "none"),
    ("gaussian", "Gaussian (Chu-Needleman): fN, εN, sN"),
    ("constant", "constant: A"),
    ("exponential", "exponential: B, ε0"),
)

#: A material file of Z-set in the unit of the defaults (E = 1)
ZMAT_EXAMPLE = """***behavior gen_evp
 **elasticity isotropic
   young 1.
   poisson 0.3
 **potential gen_evp ep
   *criterion mises
   *flow plasticity
   *isotropic nonlinear
     R0 0.002
     Q 0.001
     b 100.
***return"""

#: The hyperelastic energies of the forms and the parameters they take, in their order
HYPERELASTIC = (
    ("neo_hookean", "neo-Hookean: mu (blank: the shear modulus of the elastic constants)"),
    ("mooney_rivlin", "Mooney-Rivlin: c10, c01 (then c20, c11, c02, c30, c21, c12, c03)"),
    ("polynomial", "polynomial (Rivlin): c10, c01, c20, c11, c02, c30... up to c06"),
    ("yeoh", "Yeoh: c10, c20, c30"),
    ("arruda_boyce", "Arruda-Boyce (series): mu, locking stretch"),
    ("eight_chain", "eight chains (inverse Langevin): mu, locking stretch"),
    ("gent", "Gent: mu, Jm"),
    ("van_der_waals", "van der Waals: mu, locking stretch, a, beta"),
    ("fung", "Fung: mu, b"),
    ("ogden", "Ogden: pairs mu, alpha"),
    ("holzapfel", "Holzapfel-Gasser-Ogden: mu, k1, k2, kappa (and the fibres)"),
    ("blatz_ko", "Blatz-Ko (compressible): mu, f"),
    ("hyperfoam", "hyperfoam (compressible): pairs mu, alpha"),
    ("saint_venant_kirchhoff", "Saint-Venant-Kirchhoff: the elastic constants above"),
)


def _rivlin(order: int) -> tuple[str, ...]:
    """The coefficients ``cij`` of a polynomial of Rivlin, by increasing order ``i + j``."""
    return tuple(f"c{n - j}{j}" for n in range(1, order + 1) for j in range(n + 1))


#: (the least number of them: the others have defaults)
HYPERELASTIC_PARAMETERS = {
    "neo_hookean": (("mu",), 1),
    "mooney_rivlin": (_rivlin(3), 2),
    "polynomial": (_rivlin(6), 1),
    "yeoh": (("c10", "c20", "c30"), 1),
    "arruda_boyce": (("mu", "lock"), 2),
    "eight_chain": (("mu", "lock"), 2),
    "gent": (("mu", "lock"), 2),
    "van_der_waals": (("mu", "lock", "a", "beta"), 2),
    "fung": (("mu", "b"), 2),
    "holzapfel": (("mu", "k1", "k2", "kappa"), 3),
    "blatz_ko": (("mu", "f"), 1),
    "saint_venant_kirchhoff": ((), 0),
}

VISCOELASTIC = {"behaviour": "viscoelastic"}

HYPER = {"behaviour": "hyperelastic"}

DAMAGE = {"behaviour": "damage"}

MAZARS = {"behaviour": "mazars"}

LEMAITRE = {"behaviour": "mises", "coupled_damage": ["lemaitre"]}

KACHANOV = {"behaviour": "mises", "coupled_damage": ["kachanov"]}

COUPLED = {"behaviour": "mises", "coupled_damage": ["lemaitre", "kachanov"]}

PLASTIC = {"behaviour": ["mises", "porous"]}

MISES = {"behaviour": "mises"}

CRYSTAL = {"behaviour": "crystal"}

CLEAVES = {"behaviour": "crystal", "cleavage": [c[0] for c in CLEAVAGE_PLANES[1:]]}

POROUS = {"behaviour": "porous"}


def _device_field(**kwargs) -> Field:
    """Where the FFT solver of the paths runs."""
    return Field(
        "device",
        "choice",
        "cpu",
        choices=(
            ("cpu", "the CPU"),
            ("gpu", "an NVIDIA GPU (CuPy): the points and the conjugate gradients there"),
            ("auto", "the GPU when there is one"),
        ),
        doc="the GPU gains on images of 32 voxels per edge and more",
        **kwargs,
    )


def _plastic_fields(plastic=None, mises=None) -> tuple[Field, ...]:
    """The fields of von Mises elasto-(visco)plasticity (also those of the matrix of porous
    materials, its kinematic hardening included), shown when the fields of ``plastic``
    (``mises``: Hill's criterion) have their values."""
    return (
        Field(
            "yield_stress",
            "float",
            0.002,
            label="yield stress R0",
            unit="stress",
            when=plastic,
            doc="that of the matrix of porous materials",
        ),
        Field("hardening", "float", 0.0, label="linear hardening H", unit="stress", when=plastic),
        Field(
            "isotropic",
            "floats",
            [0.001, 100.0],
            label="isotropic hardening Q, b",
            when=plastic,
            doc="R(p) = R0 + H p + Σ Q (1 - exp(-b p)): pairs Q, b, at most three (Q = 0: none)",
        ),
        Field(
            "kinematic",
            "floats",
            label="kinematic hardening C, D",
            when=plastic,
            doc="Armstrong-Frederick backstresses dX = 2/3 C dεp - D X dp: pairs C, D, at "
            "most four (D = 0: linear, Prager; blank: none); porous materials: the criteria "
            "gurson and elliptic of σ - X, X with its hydrostatic part",
        ),
        Field(
            "norton",
            "floats",
            label="Norton viscosity K, n",
            when=plastic,
            doc="viscoplastic flow dp/dt = <f / K>^n (blank: rate-independent plasticity)",
        ),
        Field(
            "hill",
            "floats",
            label="Hill's criterion h11, h22, h33, h12, h23, h31",
            when=mises,
            doc="anisotropic plasticity: f = sqrt(3/2 s : M : s) - R, M = diag(h) on the "
            "components of the deviator s (Z-set's hill1 ... hill6; yield stress in tension "
            "along 1: R0 sqrt(6 / (4 h11 + h22 + h33)), in shear 12: R0 / sqrt(3 h12)); blank: "
            "von Mises (all 1)",
        ),
    )


def _behaviour_fields(doc: str = "") -> tuple[Field, ...]:
    """The fields of the behaviour of a phase or of a material point (``doc``: that of the
    choice of the behaviour)."""
    choices = _behaviours()
    gurson = {"behaviour": "porous", "criterion": "gurson"}
    nucleating = {"behaviour": "porous", "nucleation": ["gaussian", "constant", "exponential"]}
    fields = [
        Field("behaviour", "choice", "mises", choices=choices, doc=doc),
        _kept_field(),
        *_plastic_fields(PLASTIC, MISES),
        Field(
            "coupled_damage",
            "choice",
            "none",
            label="damage of the plastic phase",
            choices=(
                ("none", "none"),
                ("lemaitre", "Lemaitre: ductile damage, by the plastic strain"),
                ("kachanov", "Kachanov-Rabotnov: creep damage, by the time under stress"),
            ),
            when=MISES,
            doc="the plasticity is that of the effective stress σ / (1 - D), the stress (1 - "
            "D) of it; the variable p of the results is then the damage D",
        ),
        Field(
            "lemaitre",
            "floats",
            [2.0, 1.0],
            label="Lemaitre's S, s",
            when=LEMAITRE,
            doc="dD = (Y / S)^s dp, Y = σ_eq² R_ν / (2 E) the energy release rate of the "
            "effective stress with the triaxiality function R_ν (S: a stress)",
        ),
        Field(
            "damage_threshold",
            "float",
            0.0,
            label="plastic strain at which the damage starts",
            when=LEMAITRE,
        ),
        Field(
            "closure",
            "float",
            1.0,
            label="closure of the microcracks h",
            when=LEMAITRE,
            doc="the share of the compressions in Y (1: as the tensions; 0.2 for metals)",
        ),
        Field(
            "kachanov",
            "floats",
            [500.0, 4.0],
            label="Kachanov's A, r (and k)",
            when=KACHANOV,
            doc="dD/dt = (χ / A)^r (1 - D)^-k (A: a stress; k: r if not given): under a "
            "constant stress the time to rupture is 1 / ((k + 1) (χ / A)^r); a viscoplastic "
            "phase (Norton)",
        ),
        Field(
            "hayhurst",
            "floats",
            label="Hayhurst's weights α, β",
            when=KACHANOV,
            doc="χ = α σ_I + 3 β σ_m + (1 - α - β) σ_eq (blank: von Mises' stress)",
        ),
        Field(
            "critical_damage",
            "float",
            label="damage of a broken point",
            when=COUPLED,
            doc="a point whose damage reaches it keeps a millionth of its stress (blank: "
            "the damage grows up to 1)",
        ),
        Field(
            "coupled_viscosity",
            "float",
            0.0,
            label="time of the delayed damage",
            when=COUPLED,
            doc="a viscous regularization (0: none): the damage of the stress follows that "
            "of the law with this delay, which keeps the softening of a morphology well "
            "posed along its loading path",
        ),
        Field(
            "families",
            "choices",
            ["octahedral"],
            label="slip families",
            choices=FAMILIES,
            when=CRYSTAL,
        ),
        Field(
            "cubic",
            "floats",
            label="cubic elasticity C11, C12, C44",
            unit="stress",
            when=CRYSTAL,
            doc="in the axes of the crystal (blank: the isotropic elasticity of the phase)",
        ),
        Field(
            "tau0",
            "float",
            0.0008,
            label="critical resolved shear stress τ0",
            unit="stress",
            when=CRYSTAL,
        ),
        Field(
            "slip_isotropic",
            "floats",
            [0.0001, 10.0],
            label="slip hardening Q, b",
            when=CRYSTAL,
            doc="r = τ0 + Q Σ_r h_sr (1 - exp(-b v_r)) of the cumulated slips v (Q = 0: none)",
        ),
        Field(
            "slip_kinematic",
            "floats",
            label="slip kinematic hardening C, D",
            when=CRYSTAL,
            doc="x = C α, dα = dγ - D α |dγ| (blank: none)",
        ),
        Field(
            "slip_viscosity",
            "floats",
            [0.0002, 10.0],
            label="slip viscosity K, n",
            when=CRYSTAL,
            doc="dγ/dt = <(|τ - x| - r) / K>^n",
        ),
        Field(
            "interaction",
            "floats",
            label="interaction matrix",
            when=CRYSTAL,
            doc="h_self, h_latent; or the six coefficients of the octahedral systems (self, "
            "coplanar, Hirth, collinear, glissile, Lomer); blank: uniform (Taylor)",
        ),
        Field(
            "hexagonal",
            "floats",
            label="hexagonal elasticity C11, C12, C13, C33, C44",
            unit="stress",
            when=CRYSTAL,
            doc="in the axes of the crystal, c along the third (blank: the cubic or the "
            "isotropic elasticity)",
        ),
        Field(
            "c_over_a",
            "float",
            label="ratio c / a",
            when=CRYSTAL,
            doc="of a hexagonal lattice: for its slip families, its twins and its cleavage "
            "planes (magnesium 1.624, titanium 1.587, zinc 1.856)",
        ),
        Field(
            "twins",
            "choices",
            [],
            label="twin families",
            choices=TWIN_FAMILIES,
            when=CRYSTAL,
            doc="systems that shear in one sense, and back, until the crystal has twinned "
            "(the hardening and the viscosity of the slip)",
        ),
        Field(
            "twin_tau0",
            "float",
            label="critical resolved shear stress of the twins",
            unit="stress",
            when=CRYSTAL,
            doc="blank: that of the slip",
        ),
        Field(
            "twin_saturation",
            "float",
            1.0,
            label="twinned fraction at saturation",
            when=CRYSTAL,
            doc="the fraction of the crystal that may twin",
        ),
        Field(
            "twin_reorientation",
            "float",
            label="twinned fraction that turns the lattice",
            when=CRYSTAL,
            doc="at this fraction the lattice of a point becomes that of its predominant "
            "twin, which slips and twins as the twin does, and twins back (blank: the "
            "lattice does not turn)",
        ),
        Field(
            "twin_reorientation_growth",
            "float",
            label="growth of that fraction, grain by grain",
            when=CRYSTAL,
            doc="given (0 or more), the lattices are turned grain by grain: the most "
            "twinned points first, while the turned volume of the grain is below its "
            "twinned volume, past the fraction above plus this times their ratio (blank: "
            "point by point, at the fraction above)",
        ),
        Field(
            "twin_detwinning",
            "bool",
            True,
            label="the twins shear back",
            when=CRYSTAL,
            doc="when the stress is reversed, down to no twin (detwinning)",
        ),
        Field(
            "twin_detwinning_share",
            "float",
            1.0,
            label="share of their resistance on the way back",
            when=CRYSTAL,
            doc="the twins shear back at this share of the resistance of the twinning (no "
            "twin to nucleate: below 1)",
        ),
        Field(
            "cleavage",
            "choice",
            "none",
            label="cleavage planes",
            choices=CLEAVAGE_PLANES,
            when=CRYSTAL,
            doc="planes that open at a normal stress and soften (the crack band)",
        ),
        Field(
            "cleavage_strength",
            "float",
            label="cleavage strength",
            unit="stress",
            when=CLEAVES,
            doc="the normal stress that opens a plane",
        ),
        Field(
            "cleavage_energy",
            "float",
            label="fracture energy of the planes",
            when=CLEAVES,
            doc="per unit area, dissipated in a band of the size below",
        ),
        Field(
            "cleavage_length",
            "float",
            label="size of the elements of the band",
            unit="length",
            when=CLEAVES,
            doc="that of the voxels or of the elements: below stiffness x energy / strength²",
        ),
        Field(
            "cleavage_band",
            "float",
            label="width of the damage band of the planes",
            unit="length",
            when=CLEAVES,
            doc="the planes regularized by their microdamage: they break across a band of "
            "this width (some elements), where their fracture energy is dissipated, "
            "whatever the size of the elements (blank: across one element, of the size "
            "above)",
        ),
        Field(
            "cleavage_viscosity",
            "floats",
            label="viscosity of the planes K, n",
            when=CLEAVES,
            doc="of their opening (blank: that of the slip); a crack that crosses the cell "
            "at once passes with it",
        ),
        Field(
            "cleavage_closure",
            "bool",
            True,
            label="the planes close under pressure",
            when=CLEAVES,
            doc="their opening goes back, and the closed plane carries the pressure; "
            "otherwise it stays open",
        ),
        Field(
            "cleavage_closure_share",
            "float",
            1.0,
            label="share of their strength at which they close",
            when=CLEAVES,
            doc="a plane that is not broken through closes under this share of the "
            "strength that it has left (1: all of it; near 0: freely)",
        ),
        Field(
            "cleavage_friction",
            "float",
            0.0,
            label="friction of the planes",
            when=CLEAVES,
            doc="Coulomb's coefficient of the lips of a plane under pressure (0: they "
            "slide freely)",
        ),
        Field(
            "cleavage_coupling",
            "float",
            0.0,
            label="coupling of the planes with the slip",
            when=CLEAVES,
            doc="the strength of the planes falls as exp(-coupling x cumulated slip): the "
            "slip nucleates the cleavage, and the damage of the planes eases the slip (0: "
            "a constant strength)",
        ),
        Field("criterion", "choice", "gurson", choices=CRITERIA, when=POROUS),
        Field("porosity", "float", 0.01, label="initial porosity f0", when=POROUS),
        Field(
            "gurson",
            "floats",
            [1.5, 1.0],
            label="q1, q2 (q3)",
            when=gurson,
            doc="(Σeq / σ*)² + 2 q1 f* cosh(3 q2 Σm / 2σ*) - 1 - q3 f*² = 0 (q3: q1² by default)",
        ),
        Field(
            "coalescence",
            "floats",
            label="coalescence fc, fF",
            when=gurson,
            doc="Tvergaard-Needleman: f* grows faster beyond fc, to 1/q1 at fF (blank: f* = f)",
        ),
        Field(
            "rousselier",
            "floats",
            [0.0013, 2.0],
            label="σ1, D (q2)",
            when={"behaviour": "porous", "criterion": "rousselier"},
            doc="σ* = Σeq / (1 - f) + D σ1 f exp(q2 Σm / ((1 - f) σ1)) (q2: 1 by default)",
        ),
        Field(
            "elliptic",
            "floats",
            [1.2, 0.05],
            label="C, F",
            when={"behaviour": "porous", "criterion": "elliptic"},
            doc="σ*² = C Σeq² + F I1² (C = 1, F = 0: von Mises; the configurations take "
            "tables of the porosity)",
        ),
        Field("nucleation", "choice", "none", choices=NUCLEATION, when=POROUS),
        Field(
            "nucleation_coefficients",
            "floats",
            when=nucleating,
            doc="gaussian: fN, εN, sN; constant: A; exponential: B, ε0; then optionally "
            "the cumulated plastic strain below which none nucleates",
        ),
        Field(
            "zmat",
            "text",
            ZMAT_EXAMPLE,
            label="Z-set material file",
            when={"behaviour": "zmat"},
            doc="its text, or the path of the file: gen_evp (one von Mises potential, "
            "else through MFront) or porous_plastic; its elasticity replaces that of the "
            "phase",
        ),
        Field(
            "prony_shear",
            "floats",
            [0.5, 1.0],
            label="Prony series of the shear modulus g, τ",
            when=VISCOELASTIC,
            doc="G(t) = G0 (1 - Σ g (1 - exp(-t / τ))): pairs g, τ, the elastic constants "
            "above the instantaneous ones (the sum of the g below 1)",
        ),
        Field(
            "prony_bulk",
            "floats",
            label="Prony series of the bulk modulus k, τ",
            when=VISCOELASTIC,
            doc="pairs k, τ (blank: an elastic bulk response)",
        ),
        Field(
            "hyper_model",
            "choice",
            "neo_hookean",
            label="strain energy",
            choices=HYPERELASTIC,
            when=HYPER,
        ),
        Field(
            "hyper_parameters",
            "floats",
            label="parameters of the energy",
            unit="stress",
            when=HYPER,
            doc="in the order of the model (neo-Hookean, blank: the elastic constants "
            "above); given, the elasticity is that of the energy (finite strains: the "
            "kinematics of the loading)",
        ),
        Field(
            "hyper_bulk",
            "float",
            label="bulk modulus of the energy",
            unit="stress",
            when=HYPER,
            doc="U(J) = K/2 (J - 1)² (blank: that of the elastic constants above); the "
            "compressible energies take their Poisson's ratio from it",
        ),
        Field(
            "hyper_fibres",
            "floats",
            label="directions of the fibres",
            when={"behaviour": "hyperelastic", "hyper_model": "holzapfel"},
            doc="x, y, z of each family of fibres (Holzapfel-Gasser-Ogden), in the axes of "
            "the morphology: they carry tension only",
        ),
        Field(
            "hyper_mullins",
            "floats",
            label="Mullins softening r, m, β",
            when=HYPER,
            doc="Ogden and Roxburgh: on the way back from a stretch the isochoric stress is "
            "that of the virgin solid times 1 - erf((Wm - W) / (m + β Wm)) / r, Wm the "
            "largest energy reached (blank: none)",
        ),
        Field(
            "strength",
            "float",
            0.002,
            label="tensile strength",
            unit="stress",
            when=DAMAGE,
            doc="the damage starts at the equivalent strain strength / E",
        ),
        Field(
            "ultimate",
            "float",
            0.02,
            label="ultimate strain of the softening",
            when=DAMAGE,
            doc="no stress beyond it (linear softening), or the strain of the exponential "
            "decay; blank with a fracture energy",
        ),
        Field(
            "fracture_energy",
            "float",
            label="fracture energy",
            when=DAMAGE,
            doc="per unit area, dissipated by a band of the size below (the crack band of "
            "Bažant and Oh): the softening then does not depend on the elements",
        ),
        Field(
            "damage_length",
            "float",
            label="size of the elements of the band",
            unit="length",
            when=DAMAGE,
            doc="that of the voxels or of the elements (with the fracture energy)",
        ),
        Field(
            "softening",
            "choice",
            "exponential",
            choices=("exponential", "linear"),
            when=DAMAGE,
        ),
        Field(
            "equivalent",
            "choice",
            "mazars",
            label="equivalent strain",
            choices=(
                ("mazars", "Mazars: the positive principal strains"),
                ("energy", "the energy norm (as much in compression)"),
                ("mises", "modified von Mises (de Vree et al.)"),
            ),
            when=DAMAGE,
        ),
        Field(
            "damage_viscosity",
            "float",
            0.0,
            label="time of the delayed damage",
            when=DAMAGE,
            doc="a viscous regularization (0: none): it keeps the softening of a "
            "morphology well posed along its loading path",
        ),
        Field(
            "damage_split",
            "choice",
            "none",
            label="stiffness of closed cracks",
            choices=(
                ("none", "none: as soft in compression"),
                ("volumetric", "the bulk response in compression (Amor et al.)"),
                ("spectral", "the negative principal strains (Miehe et al.): unilateral"),
            ),
            when=DAMAGE,
        ),
        Field(
            "mazars_threshold",
            "float",
            1e-4,
            label="strain at which the damage starts",
            when=MAZARS,
        ),
        Field(
            "mazars_tension",
            "floats",
            [1.0, 15000.0],
            label="tension A_t, B_t",
            when=MAZARS,
            doc="d_t = 1 - κ0 (1 - A_t) / κ - A_t exp(-B_t (κ - κ0)), κ the largest norm of "
            "the positive principal strains",
        ),
        Field(
            "mazars_compression",
            "floats",
            [1.2, 1500.0],
            label="compression A_c, B_c",
            when=MAZARS,
            doc="the damage is α_t^β d_t + α_c^β d_c, by the shares of the positive strains "
            "that the tensions and the compressions make",
        ),
        Field(
            "mazars_beta",
            "float",
            1.0,
            label="exponent β of the shares",
            when=MAZARS,
            doc="1; 1.06 lessens the damage in shear",
        ),
    ]
    if any(c[0] == "mfront" for c in choices):
        mf = {"behaviour": "mfront"}
        fields += [
            Field(
                "mfront",
                "str",
                label="MFront source or library",
                when=mf,
                doc="a .mfront file (compiled by mfront --obuild) or a library of the "
                "generic interface",
            ),
            Field(
                "mfront_behaviour",
                "str",
                label="behaviour of the library",
                when=mf,
                doc="blank: the stem of the source",
            ),
            Field("mfront_parameters", "text", label="parameters (JSON)", when=mf),
            Field("mfront_properties", "text", label="material properties (JSON)", when=mf),
        ]
    return tuple(fields)


LOADINGS = (
    ("tension", "monotonic: a strain component to the amplitude, the other stresses free"),
    ("cycle", "cycle: the strain to + and - the amplitude, then back to zero"),
    ("relaxation", "relaxation: the strain reached, then held"),
    ("creep", "creep: a stress component reached, then held"),
    ("custom", "custom: strain, stress or mixed components over time"),
)

PRESETS = ["tension", "cycle", "relaxation", "creep"]


def _path_fields(
    default: str = "tension", prefix: str = "", amplitude: float = 0.01
) -> tuple[Field, ...]:
    """The fields of a loading path (their names after ``prefix``): a preset of one
    component, or the components over time in the compact text of
    :meth:`~morphogen.homogenization.paths.LoadingPath.parse`."""
    loading = f"{prefix}loading"
    presets = {loading: PRESETS}
    return (
        Field(loading, "choice", default, label="loading", choices=LOADINGS),
        Field(
            f"{prefix}component",
            "choice",
            "11",
            label="component",
            choices=COMPONENTS,
            when=presets,
        ),
        Field(
            f"{prefix}amplitude",
            "float",
            amplitude,
            label="strain amplitude",
            when={loading: ["tension", "cycle", "relaxation"]},
            doc="engineering shear strains (twice the tensor component)",
        ),
        Field(
            f"{prefix}stress",
            "float",
            0.0025,
            label="stress",
            unit="stress",
            when={loading: "creep"},
        ),
        Field(
            f"{prefix}duration",
            "float",
            1.0,
            label="loading time",
            unit="time",
            when=presets,
            doc="of the ramp (of each quarter of the cycle)",
        ),
        Field(
            f"{prefix}hold",
            "float",
            10.0,
            label="hold time",
            unit="time",
            when={loading: ["relaxation", "creep"]},
        ),
        Field(
            f"{prefix}increments",
            "int",
            10,
            label="increments",
            when=presets,
            doc="of each ramp (a step that does not converge is divided)",
        ),
        Field(
            f"{prefix}path",
            "text",
            "t=0,1,2 n=10 E11=0,0.01,0.01 S12=0,0,0.002",
            label="components over time",
            when={loading: "custom"},
            doc="the times t, increments n of each segment, strain components E11 ... E12 "
            "(engineering shears) and stress components S11 ... S12 at the times (one "
            "value: reached at the end of the first segment and held), the change of "
            "temperature dT; the others free (zero stress). Or a JSON mapping {times, "
            "increments, strain, stress, temperature}",
        ),
    )


def _path(p: dict, prefix: str = "") -> tuple[str, dict]:
    """The name and the specification (:meth:`LoadingPath.from_spec`, checked) of the
    loading path of the form."""
    from morphogen.homogenization.paths import LoadingPath

    kind = p[f"{prefix}loading"]
    if kind == "custom":
        text = (p[f"{prefix}path"] or "").strip()
        if not text:
            raise ValueError("components over time: e.g. t=0,1 n=10 E11=0,0.01")
        spec = _json(text, "components over time") if text.startswith("{") else None
        path = LoadingPath.from_spec(spec) if spec is not None else LoadingPath.parse(text)
        return "path", path.to_dict() if spec is None else spec
    c = p[f"{prefix}component"]
    d, n = p[f"{prefix}duration"], p[f"{prefix}increments"]
    if not d > 0 or n < 1:
        raise ValueError("loading time: positive, and at least one increment")
    a, hold = p[f"{prefix}amplitude"], p[f"{prefix}hold"]
    if kind in ("relaxation", "creep") and not hold > 0:
        raise ValueError("hold time: positive")
    if kind == "tension":
        spec = {"times": [0.0, d], "increments": n, "strain": {c: [0.0, a]}}
    elif kind == "cycle":
        times = [0.0, d, 3 * d, 4 * d]
        spec = {"times": times, "increments": [n, 2 * n, n], "strain": {c: [0.0, a, -a, 0.0]}}
    elif kind == "relaxation":
        spec = {"times": [0.0, d, d + hold], "increments": [n, n], "strain": {c: [0.0, a, a]}}
    else:
        s = p[f"{prefix}stress"]
        spec = {"times": [0.0, d, d + hold], "increments": [n, n], "stress": {c: [0.0, s, s]}}
    LoadingPath.from_spec(spec)  # checked
    return kind, spec


def _json(text, name: str):
    """A JSON value of a text field (None when blank)."""
    if text is None or (isinstance(text, str) and not text.strip()):
        return None
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name}: not valid JSON ({exc.msg} at character {exc.pos})") from None


# -- behaviours ------------------------------------------------------------------------------


def _pairs(values, name: str, first: str, second: str, most: int) -> list[dict]:
    """The pairs of a field of numbers ``a1, b1, a2, b2...`` (``{first: a, second: b}``)."""
    values = list(values or [])
    if len(values) % 2 or len(values) > 2 * most:
        raise ValueError(f"{name}: pairs {first}, {second} (at most {most})")
    return [{first: values[k], second: values[k + 1]} for k in range(0, len(values), 2)]


def _two(values, name: str, first: str, second: str, optional: str = "") -> list[float]:
    """The two numbers of a field (and an optional third one)."""
    values = list(values or [])
    if len(values) not in ((2, 3) if optional else (2,)):
        extra = f" (and {optional})" if optional else ""
        raise ValueError(f"{name}: two numbers {first}, {second}{extra}")
    return values


def _norton(p: dict) -> dict:
    if not p.get("norton"):
        return {}
    k, n = _two(p["norton"], "Norton viscosity", "K", "n")
    return {"norton": {"K": k, "n": n}}


def _plasticity(p: dict) -> dict:
    """The von Mises plasticity of the form (:meth:`Plasticity.from_config`)."""
    out = {"yield": p["yield_stress"], "hardening": p["hardening"] or 0.0}
    iso = [t for t in _pairs(p.get("isotropic"), "isotropic hardening", "Q", "b", 3) if t["Q"]]
    if iso:
        out["isotropic"] = iso
    kin = _pairs(p.get("kinematic"), "kinematic hardening", "C", "D", 4)
    if kin:
        out["kinematic"] = kin
    if p.get("hill"):
        hill = list(p["hill"])
        if len(hill) != 6:
            raise ValueError("Hill's criterion: six coefficients h11, h22, h33, h12, h23, h31")
        out["hill"] = dict(zip(HILL_COMPONENTS, hill, strict=True))
    return {**out, **_norton(p)}


def _crystal(p: dict) -> dict:
    """The crystal plasticity of the form (:meth:`CrystalPlasticity.from_config`)."""
    q, b = _two(p.get("slip_isotropic") or [0.0, 0.0], "slip hardening", "Q", "b")
    c, d = _two(p.get("slip_kinematic") or [0.0, 0.0], "slip kinematic hardening", "C", "D")
    if not p.get("slip_viscosity"):
        raise ValueError("slip viscosity: K, n (crystal plasticity is viscoplastic)")
    k, n = _two(p["slip_viscosity"], "slip viscosity", "K", "n")
    out = {
        "families": p.get("families") or ["octahedral"],
        "tau0": p["tau0"],
        "Q": q,
        "b": b if q else 0.0,
        "C": c,
        "D": d,
        "K": k,
        "n": n,
    }
    if p.get("interaction"):
        out["interaction"] = list(p["interaction"])
    if p.get("c_over_a") is not None:
        out["c_over_a"] = p["c_over_a"]
    twins = list(p.get("twins") or [])
    if twins:
        own = {} if p.get("twin_tau0") is None else {"tau0": p["twin_tau0"]}
        out["twins"] = {name: dict(own) for name in twins}
        if p.get("twin_saturation") not in (None, 1.0):
            out["twin_saturation"] = p["twin_saturation"]
        growth = p.get("twin_reorientation_growth")
        if p.get("twin_reorientation") is not None:
            turn = p["twin_reorientation"]
            out["twin_reorientation"] = (
                turn if growth is None else {"threshold": turn, "growth": growth}
            )
        elif growth is not None:
            raise ValueError(
                "growth of the fraction that turns the lattice: give that fraction (the "
                "threshold of the grains before any of their lattices is turned)"
            )
        if p.get("twin_detwinning") is False:
            out["twin_detwinning"] = False
        elif p.get("twin_detwinning_share") not in (None, 1.0):
            out["twin_detwinning"] = p["twin_detwinning_share"]
    planes = p.get("cleavage") or "none"
    if planes != "none":
        if p.get("cleavage_strength") is None:
            raise ValueError("cleavage strength: the normal stress that opens the planes")
        band, size = p.get("cleavage_band"), p.get("cleavage_length")
        if p.get("cleavage_energy") is None or (band is None and size is None):
            raise ValueError(
                "cleavage: the fracture energy of the planes and the size of the elements "
                "that dissipate it (those of the voxels or of the mesh), or the width of "
                "the damage band of the planes"
            )
        spec = {"planes": planes, "strength": p["cleavage_strength"]}
        spec["energy"] = p["cleavage_energy"]
        if band is not None:  # regularized by their microdamage: the energy is that of their band
            spec["regularization"] = {"width": band}
        else:
            spec["length"] = size
        if p.get("cleavage_viscosity"):
            spec["K"], spec["n"] = _two(
                p["cleavage_viscosity"], "viscosity of the planes", "K", "n"
            )
        if p.get("cleavage_closure") is False:
            spec["closure"] = False
        elif p.get("cleavage_closure_share") not in (None, 1.0):
            spec["closure"] = p["cleavage_closure_share"]
        if p.get("cleavage_friction"):
            spec["friction"] = p["cleavage_friction"]
        if p.get("cleavage_coupling"):
            spec["coupling"] = p["cleavage_coupling"]
        out["cleavage"] = spec
    return out


def _porous(p: dict) -> dict:
    """The porous plasticity of the form (:meth:`PorousPlasticity.from_config`)."""
    plastic = _plasticity({**p, "hill": None})
    out = {"criterion": p["criterion"], "porosity": p["porosity"], **plastic}
    if p["criterion"] == "gurson":
        q = _two(p.get("gurson") or [1.5, 1.0], "q1, q2", "q1", "q2", "q3")
        out.update(zip(("q1", "q2", "q3"), q, strict=False))
        if p.get("coalescence"):
            out["fc"], out["fF"] = _two(p["coalescence"], "coalescence", "fc", "fF")
    elif p["criterion"] == "rousselier":
        values = _two(p.get("rousselier"), "Rousselier", "σ1", "D", "q2")
        out.update(zip(("sigma1", "D", "q2"), values, strict=False))
    else:
        out["C"], out["F"] = _two(p.get("elliptic"), "elliptic criterion", "C", "F")
    kind = p.get("nucleation") or "none"
    if kind != "none":
        names = {"gaussian": ("fN", "eN", "sN"), "constant": ("A",), "exponential": ("B", "e0")}
        values = list(p.get("nucleation_coefficients") or [])
        need = names[kind]
        if len(values) not in (len(need), len(need) + 1):
            raise ValueError(f"nucleation coefficients: {', '.join(need)} (and the threshold)")
        out["nucleation"] = {"type": kind, **dict(zip(need, values, strict=False))}
        if len(values) > len(need):
            out["nucleation"]["yield"] = values[-1]
    return out


def _zmat(p: dict, folder: Path) -> str:
    """The material file of Z-set of the form (its text written in ``folder``), by path."""
    text = (p.get("zmat") or "").strip()
    if not text:
        raise ValueError("Z-set material file: its text (***behavior ... ***return) or its path")
    if "\n" not in text and Path(text).is_file():
        return str(Path(text).resolve())
    from morphogen.homogenization.zmat import describe

    how = describe(text)
    if how["translation"] == "mfront" and importlib.util.find_spec("mgis") is None:
        raise ValueError(
            f"Z-set material file: morphoGen's kernels do not integrate it ({how['reason']}); "
            "it needs MFront and MGIS (conda install -c conda-forge mgis mfront cxx-compiler)"
        )
    path = folder / "material.zmat"
    path.write_text(text + "\n", encoding="utf-8")
    return str(path)


def _mfront(p: dict) -> dict:
    source = (p.get("mfront") or "").strip()
    if not source:
        raise ValueError("MFront source or library: its path")
    out = {"source" if source.endswith(".mfront") else "library": source}
    if p.get("mfront_behaviour"):
        out["behaviour"] = p["mfront_behaviour"].strip()
    for key, name in (
        ("mfront_parameters", "parameters"),
        ("mfront_properties", "material_properties"),
    ):
        value = _json(p.get(key), name)
        if value:
            out[name] = value
    return out


def _behaviour(p: dict, elastic: dict, folder: Path) -> dict:
    """The material (a mapping of the configurations) of the behaviour of the form, with the
    elastic constants ``elastic`` (young, poisson), or that of the workspace chosen (with its
    own)."""
    kind = p["behaviour"]
    if kind == "workspace":
        return p["kept"]["material"]
    base = {"young": float(elastic["young"]), "poisson": float(elastic["poisson"])}
    if kind == "elastic":
        return base
    if kind == "mises":
        out = {**base, "plasticity": _plasticity(p)}
        coupled = p.get("coupled_damage") or "none"
        if coupled != "none":
            out["damage"] = _coupled_damage(p, coupled)
        return out
    if kind == "porous":
        return {**base, "porous_plasticity": _porous(p)}
    if kind == "crystal":
        cubic, hexagonal = p.get("cubic"), p.get("hexagonal")
        if cubic and hexagonal:
            raise ValueError("elasticity of the crystal: cubic or hexagonal, not both")
        if cubic:
            if len(cubic) != 3:
                raise ValueError("cubic elasticity: C11, C12, C44")
            base = {"cubic": [float(c) for c in cubic]}
        if hexagonal:
            if len(hexagonal) != 5:
                raise ValueError("hexagonal elasticity: C11, C12, C13, C33, C44")
            base = {"hexagonal": [float(c) for c in hexagonal]}
        return {**base, "crystal_plasticity": _crystal(p)}
    if kind == "zmat":
        return {"zmat": {"file": _zmat(p, folder)}}
    if kind == "viscoelastic":
        series = {
            "shear": _value_pairs(p.get("prony_shear"), "Prony series of the shear modulus"),
            "bulk": _value_pairs(p.get("prony_bulk"), "Prony series of the bulk modulus"),
        }
        series = {k: v for k, v in series.items() if v}
        if not series:
            raise ValueError("Prony series: at least one pair (shear or bulk)")
        return {**base, "viscoelasticity": series}
    if kind == "hyperelastic":
        return _hyperelastic(p, base)
    if kind == "damage":
        law = {
            "strength": p["strength"],
            "softening": p["softening"],
            "equivalent": p["equivalent"],
            "viscosity": p.get("damage_viscosity") or 0.0,
            "split": p.get("damage_split") or "none",
        }
        if p.get("fracture_energy") is not None:
            law.update(fracture_energy=p["fracture_energy"], length=p.get("damage_length"))
        elif p.get("ultimate") is not None:
            law["ultimate"] = p["ultimate"]
        else:
            raise ValueError("damage: the ultimate strain of the softening, or a fracture energy")
        return {**base, "damage": law}
    if kind == "mazars":
        return {
            **base,
            "damage": {
                "law": "mazars",
                "threshold": p["mazars_threshold"],
                "tension": list(_two(p["mazars_tension"], "tension", "A_t", "B_t")),
                "compression": list(_two(p["mazars_compression"], "compression", "A_c", "B_c")),
                "beta": given(p, "mazars_beta", 1.0),
            },
        }
    if kind == "mfront":
        return {**base, "mfront": _mfront(p)}
    raise ValueError(f"behaviour: one of {', '.join(c[0] for c in _behaviours())}")


def _coupled_damage(p: dict, law: str) -> dict:
    """The damage coupled to the plasticity of the form
    (:class:`~morphogen.homogenization.laws.DuctileDamage`)."""
    out: dict = {"law": law}
    if law == "lemaitre":
        values = list(p.get("lemaitre") or [])
        if len(values) not in (1, 2):
            raise ValueError("Lemaitre's S, s: the strength S (and the exponent s)")
        out["S"] = values[0]
        if len(values) == 2:
            out["s"] = values[1]
        if p.get("damage_threshold"):
            out["threshold"] = p["damage_threshold"]
        if p.get("closure") is not None:
            out["closure"] = p["closure"]
    else:
        values = list(p.get("kachanov") or [])
        if len(values) not in (2, 3):
            raise ValueError("Kachanov's A, r (and k): the resistance A and the exponents")
        out.update(A=values[0], r=values[1])
        if len(values) == 3:
            out["k"] = values[2]
        weights = list(p.get("hayhurst") or [])
        if weights:
            if len(weights) != 2:
                raise ValueError("Hayhurst's weights: α and β")
            out.update(alpha=weights[0], beta=weights[1])
    if p.get("critical_damage") is not None:
        out["critical"] = p["critical_damage"]
    if p.get("coupled_viscosity"):
        out["viscosity"] = p["coupled_viscosity"]
    return out


def _value_pairs(values, name: str) -> list[list[float]]:
    """The pairs of a list of floats of a form, as lists of two values."""
    values = [float(v) for v in values or []]
    if len(values) % 2:
        raise ValueError(f"{name}: pairs of values")
    return [[values[i], values[i + 1]] for i in range(0, len(values), 2)]


def _hyperelastic(p: dict, base: dict) -> dict:
    """The material of a hyperelastic energy of the form: with the elastic constants ``base``
    when it has neither parameters nor a bulk modulus of its own, else with the elasticity of
    its parameters (for a neo-Hookean one without any, the shear modulus of ``base``) and the
    bulk modulus of the form (by default that of ``base``)."""
    model, bulk = p["hyper_model"], p.get("hyper_bulk")
    values = [float(v) for v in p.get("hyper_parameters") or []]
    extra = {}
    mullins = [float(v) for v in p.get("hyper_mullins") or []]
    if mullins:
        if len(mullins) != 3:
            raise ValueError("Mullins softening: r, m, β")
        extra["mullins"] = mullins
    if not values:
        if model not in ("neo_hookean", "saint_venant_kirchhoff"):
            raise ValueError(f"parameters of the energy: those of {model.replace('_', ' ')}")
        if bulk is None:
            return {**base, "hyperelasticity": {"model": model, **extra}}
        if model != "neo_hookean":
            raise ValueError("bulk modulus of the energy: none for Saint-Venant-Kirchhoff, "
                             "whose law takes the elastic constants above")  # fmt: skip
        values = [base["young"] / (2.0 * (1.0 + base["poisson"]))]
    if model in ("ogden", "hyperfoam"):
        terms = _value_pairs(values, f"parameters of the energy ({model})")
        law = {"model": model, "terms": terms}
    else:
        names, least = HYPERELASTIC_PARAMETERS[model]
        if not least <= len(values) <= len(names):
            raise ValueError(f"parameters of the energy: {', '.join(names) or 'none'}")
        law = {"model": model, **dict(zip(names, values, strict=False))}
    if model == "holzapfel":
        fibres = [float(v) for v in p.get("hyper_fibres") or []]
        if not fibres or len(fibres) % 3:
            raise ValueError("directions of the fibres: x, y, z of each family")
        law["fibres"] = [fibres[k : k + 3] for k in range(0, len(fibres), 3)]
    if bulk is None:  # that of the elastic constants of the form
        bulk = base["young"] / (3.0 * (1.0 - 2.0 * base["poisson"]))
    return {"hyperelasticity": {**law, **extra, "bulk": float(bulk)}}


def _elastic(item: dict, value) -> dict:
    """The elastic constants of the phases of a morphology from the form (phase -> "void" or
    {young, poisson}); without them, those the page proposes (1 for the first phase, 10 for
    the others, voids for the phases named so)."""
    if value:
        return {int(k): v for k, v in value.items()}
    phases = item.get("phases") or {"0": "phase 0", "1": "phase 1"}
    return {
        int(k): "void" if name == "void" else {"young": 1.0 if i == 0 else 10.0, "poisson": 0.3}
        for i, (k, name) in enumerate(phases.items())
    }


def _materials(p: dict, item: dict, folder: Path) -> tuple[dict, int]:
    """The materials of the phases (mappings of the configurations) and the phase of the
    behaviour of the form: the first that is not a void, unless the form names it; the
    materials of the configurations of the form replace those of the phases they name."""
    elastic = _elastic(item, p.get("materials"))
    phase = p.get("phase")
    if phase is None:
        phase = next((k for k, m in elastic.items() if m != "void"), None)
        if phase is None:
            raise ValueError("materials: every phase is a void")
    elif phase not in elastic:
        raise ValueError(f"phase {phase}: not a phase of the morphology ({sorted(elastic)})")
    if elastic[phase] == "void":
        raise ValueError(f"phase {phase} is a void: choose a solid phase for the behaviour")
    out = dict(elastic)
    out[phase] = _behaviour(p, elastic[phase], folder)
    out.update(_extra(p))
    return out, int(phase)


def _extra(p: dict) -> dict:
    """The materials of the configurations of the form (phase -> material)."""
    extra = _json(p.get("behaviours"), "materials of the configurations")
    if extra is None:
        return {}
    if not isinstance(extra, dict):
        raise ValueError("materials of the configurations: a mapping phase -> material")
    out = {}
    for key, spec in extra.items():
        try:
            out[int(key)] = spec
        except ValueError:
            raise ValueError(f"materials of the configurations: phase {key!r}") from None
    return out


BEHAVIOURS_FIELD = Field(
    "behaviours",
    "text",
    label="materials of the configurations (JSON)",
    doc='phase -> material of homogenization.materials, replacing those above: e.g. {"1": '
    '{"cubic": [1.7, 1.2, 0.75], "crystal_plasticity": {"tau0": 0.001, "K": 0.0002, '
    '"n": 10}}} (all their options: tables, nucleation, several nonlinear phases)',
)


def _check_voxels(micro, n: int, steps: int, what: str) -> None:
    """Refuse a nonlinear simulation on ``n`` voxels along the longest edge that would need
    more than half of the free memory: per voxel, eight integration points (their strains,
    stresses, tangents and two sets of internal variables: about 8 kB) and the fields of
    the ``steps`` kept (about 200 B each)."""
    from morphogen.gui.api import _voxels

    _voxels(micro.domain, n, 8.0e3 + 200.0 * steps, what)


CRYSTALS = (
    ("none", "isotropic phases"),
    ("cubic", "a cubic crystal: C11, C12, C44"),
    ("hexagonal", "a hexagonal crystal: C11, C12, C13, C33, C44 (axis c along 3)"),
)


def _reference(text) -> np.ndarray | None:
    """The points (strain, stress) of a test pasted in the form, or None."""
    if not text or not str(text).strip():
        return None
    rows = []
    for line in str(text).splitlines():
        if ";" in line:
            parts = [x.strip().replace(",", ".") for x in line.split(";")]
        else:
            parts = line.replace(",", " ").replace("\t", " ").split()
        try:
            numbers = [float(x) for x in parts if x]
        except ValueError:
            continue  # a header
        if len(numbers) >= 2:
            rows.append(numbers[:2])
    if len(rows) < 2:
        raise ValueError("points of a test: at least two pairs strain, stress")
    return np.array(rows, dtype=float)


# -- figures ---------------------------------------------------------------------------------


def _driven(res) -> tuple[np.ndarray, np.ndarray, str, str, int]:
    """The strain component that varies most along a response and the stresses (true
    measures in finite strains), their names and the index of the component."""
    true = res.finite and res.log_strain is not None and res.cauchy is not None
    strain = np.asarray(res.log_strain if true else res.strain, dtype=float)
    stress = np.asarray(res.cauchy if true else res.stress, dtype=float)
    i = int(np.argmax(np.ptp(strain, axis=0)))
    e_name, s_name = ("LE", "TS") if true else ("E", "S")
    return strain, stress, e_name, s_name, i


def _phase_figure(res, names: dict, title: str = ""):
    """The mean stress of each phase against the macroscopic strain (the component that
    varies most), and its mean cumulated plastic strain against time."""
    from matplotlib.figure import Figure

    strain, stress, e_name, s_name, i = _driven(res)
    j = int(np.argmax(np.ptp(stress, axis=0)))
    key = "cauchy" if s_name == "TS" else "stress"
    fig = Figure(figsize=(9.0, 3.6), layout="constrained")
    ax, ax2 = fig.subplots(1, 2)
    ax.plot(strain[:, i], stress[:, j], "k-", lw=2.0, label="macroscopic")
    for phase, series in sorted(res.phases.items()):
        label = f"{phase}: {names.get(str(phase), phase)}"
        ax.plot(
            strain[:, i],
            np.asarray(series.get(key, series["stress"]))[:, j],
            lw=1.4,
            marker=".",
            ms=3,
            label=label,
        )
        ax2.plot(res.times, series["plastic"], lw=1.4, marker=".", ms=3, label=label)
    ax.set_xlabel(e_name + COMPONENTS[i])
    ax.set_ylabel(f"mean {s_name}{COMPONENTS[j]} of the phases")
    ax2.set_xlabel("time")
    ax2.set_ylabel("mean cumulated plastic strain p")
    for a in (ax, ax2):
        a.grid(alpha=0.3)
        a.legend(fontsize=8, frameon=False)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def _comparison_figure(curves: list[tuple[str, object, object]], title: str = ""):
    """The responses of the NTFA (dashed) against the full field (solid) along paths:
    ``(name, full field, NTFA)``."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(5.0 * len(curves), 3.8), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(curves)))
    for ax, (name, ref, red) in zip(axes, curves, strict=True):
        strain, stress, e_name, s_name, i = _driven(ref if ref is not None else red)
        j = int(np.argmax(np.ptp(stress, axis=0)))
        if ref is not None:
            ax.plot(strain[:, i], stress[:, j], "k-", lw=1.8, label="full field")
        ax.plot(
            red.strain[:, i],
            red.stress[:, j],
            "--",
            color="#d6604d",
            lw=1.8,
            marker=".",
            ms=4,
            label="NTFA",
        )
        ax.set_xlabel(e_name + COMPONENTS[i])
        ax.set_ylabel(s_name + COMPONENTS[j])
        ax.set_title(name, fontsize=10)
        ax.locator_params(axis="x", nbins=5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def _point_figure(res, reference=None, title: str = ""):
    """The curves of a material point (:func:`morphogen.viz.figures.path_figure`) with a
    reference curve (strain, stress) on the stress-strain axes."""
    from morphogen.viz.figures import path_figure

    fig = path_figure(res, title=title)
    if reference is not None:
        ax = fig.axes[0]
        ax.plot(reference[:, 0], reference[:, 1], "ko", ms=3.5, mfc="none", label="reference")
        ax.legend(fontsize=8)
    return fig


def _at_times(ref, times) -> np.ndarray:
    """The stresses of a response at the ``times`` of another one (the planned ends of the
    steps: a solver that divided steps has more)."""
    rows = [int(np.argmin(np.abs(np.asarray(ref.times) - t))) for t in times]
    return np.asarray(ref.stress)[rows]


def _relative_error(ref, red, k: int) -> tuple[float, float]:
    """The largest and the final gaps of the component ``k`` of the stresses of a response
    (``red``) to a reference at its times, relative to the largest of the reference."""
    stress = _at_times(ref, red.times)[:, k]
    scale = float(np.abs(stress).max()) or 1.0
    gap = np.abs(np.asarray(red.stress)[:, k] - stress)
    return float(gap.max() / scale), float(gap[-1] / scale)


#: The colours of the stress components in the figures of an identification
SHADES = ("#d6604d", "#4393c3", "#5aae61", "#9970ab", "#e08214", "#878787")


def _elasticity_tables(ctx, material: dict, of: str) -> None:
    """The tables of the elasticity of a behaviour (its configuration): its stiffness and
    compliance (``elasticity_stiffness.csv``, ``elasticity_compliance.csv``), none for a
    behaviour without elastic constants of its own (a law of Z-set or MFront)."""
    from morphogen.homogenization.materials import Material

    try:
        m = Material.from_config(material)
    except (ValueError, TypeError, KeyError, OSError):
        return
    if m.elastic and not m.void:
        names = ("elasticity_stiffness", "elasticity_compliance")
        elastic_tables(ctx, m.matrix("elastic"), of, names=names)


def _young_figure(stiffness):
    """The directional Young's modulus ``1 / (n n : S : n n)`` of a stiffness in the planes
    of the axes (polar curves); of a plane stiffness (3 x 3, Voigt 11, 22, 12), in its
    plane."""
    from matplotlib.figure import Figure

    compliance = np.linalg.inv(np.asarray(stiffness, dtype=float))
    plane = compliance.shape == (3, 3)
    angle = np.linspace(0.0, 2.0 * np.pi, 361)
    fig = Figure(figsize=(5.0, 4.4), layout="constrained")
    ax = fig.add_subplot(projection="polar")
    planes = (((0, 1), "x-y plane"), ((1, 2), "y-z plane"), ((2, 0), "z-x plane"))
    for (a, b), name in planes[:1] if plane else planes:
        n = np.zeros((angle.size, 3))
        n[:, a], n[:, b] = np.cos(angle), np.sin(angle)
        if plane:
            v = np.stack([n[:, 0] ** 2, n[:, 1] ** 2, n[:, 0] * n[:, 1]], axis=1)
        else:
            v = np.stack(
                [
                    n[:, 0] ** 2,
                    n[:, 1] ** 2,
                    n[:, 2] ** 2,
                    n[:, 1] * n[:, 2],
                    n[:, 2] * n[:, 0],
                    n[:, 0] * n[:, 1],
                ],
                axis=1,
            )
        ax.plot(angle, 1.0 / np.einsum("ni,ij,nj->n", v, compliance, v), lw=1.6, label=name)
    ax.set_title("directional Young's modulus", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3)
    return fig


# -- outputs -------------------------------------------------------------------------------


def _steps_written(res, folder: Path, name: str, bc: str, which: str) -> list[str]:
    """The fields of a response (:attr:`PathResult.fields`) as files: those of the steps
    (``which``: ``"steps"``, the ends of the segments ``"segments"``, ``"end"``) as
    ``<path>_step<k>.vtu`` (``.vti`` on voxels), and the end as
    ``sample_0000_<path>_<bc>.vtu``, the fields of the simulations of the interface (von
    Mises stress, components of the stress, strain and plastic strain, cumulated plastic
    strain, porosity, displacement)."""
    from morphogen.pipeline import write_path_fields
    from morphogen.viz.workflow import path_fields

    times = sorted(res.fields)
    if not times:
        return []
    ends = np.asarray(res.path.times[1:], dtype=float)

    def named(t):
        arrays = res.fields[t]
        out = path_fields(arrays)
        for extra in ("porosity", "orientation"):
            if extra in arrays:
                out[extra] = np.asarray(arrays[extra])
        return out

    written, steps = [], []
    strain, _, e_name, _, i = _driven(res)
    all_times = np.asarray(res.times, dtype=float)
    for k, t in enumerate(times, start=1):
        if which == "steps" or (which == "segments" and np.isclose(t, ends, atol=1e-12).any()):
            target = folder / f"{name}_step{k:03d}.vtu"
            written.append(write_path_fields(target, res.support, named(t)).name)
            j = int(np.argmin(np.abs(all_times - t)))
            label = f"t = {t:.4g}, {e_name}{COMPONENTS[i]} = {float(strain[j, i]):.4g}"
            steps.append({"file": written[-1], "time": float(t), "label": label})
    last = write_path_fields(folder / f"{STEM}_{name}_{bc}.vtu", res.support, named(times[-1]))
    if steps:  # the steps that the 3D view of the page goes through, in their order
        manifest = {"path": name, "steps": steps}
        (folder / f"{name}_steps.json").write_text(json.dumps(manifest), encoding="utf-8")
    return [*written, last.name]


def _register(ctx, pattern: str, kind: str) -> None:
    """The figures or videos written in the folder of the result (``pattern``) for the page."""
    for path in sorted(ctx.folder.glob(pattern)):
        title = path.stem.removeprefix(STEM + "_").replace("_", " ")
        entry = {"title": title, "url": ctx.url(path.name)}
        if kind == "videos":
            entry["format"] = path.suffix[1:]
        getattr(ctx, kind).append(entry)
