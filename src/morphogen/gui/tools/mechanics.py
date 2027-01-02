"""The tools of the tab Mechanics: the nonlinear homogenization of a morphology along a
macroscopic loading path, by finite elements on the conforming mesh of its level set or by
FFT on its voxels, in small or finite strains (the periodic element: the
macroscopic components prescribed as stresses are unknowns); its reduced model by the
nonuniform transformation field analysis (NTFA; Michel & Suquet 2003, 2004) against the
full field; a material point of a behaviour along a loading path, to calibrate its law;
the identification of a behaviour on runs of the workspace or the points of a test; the
linear tensors of a morphology (stiffness, thermal expansion, conductivity), with its
crystals; and the stiffness of a fibre network, an open foam or a random lattice as the
frame of beams of its framework (:mod:`morphogen.homogenization.networks`).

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
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from morphogen.gui.tools import Field, elastic_tables, tab, tool
from morphogen.homogenization.behaviours import HILL_COMPONENTS

tab(
    "mechanics",
    "Mechanics",
    "The mechanics of a morphology of the workspace: its macroscopic response along a "
    "loading path (strain, stress or mixed components over time; finite elements or FFT, "
    "small or finite strains) with the fields of its steps, the reduced model of the "
    "nonuniform transformation field analysis (NTFA) against the full field, a material "
    "point to calibrate a behaviour, the identification of a behaviour on runs of the "
    "workspace or the points of a test, the macroscopic law of a morphology in one go (its "
    "tensions and shears, a von Mises or Hill law identified on them), the linear tensors "
    "of the morphology, and the stiffness of a fibre network or an open foam as a frame of "
    "beams.",
    order=40,
)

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
)
#: (the least number of them: the others have defaults)
HYPERELASTIC_PARAMETERS = {
    "neo_hookean": (("mu",), 1),
    "mooney_rivlin": (("c10", "c01", "c20", "c11", "c02", "c30", "c21", "c12", "c03"), 2),
    "yeoh": (("c10", "c20", "c30"), 1),
    "arruda_boyce": (("mu", "lock"), 2),
    "eight_chain": (("mu", "lock"), 2),
    "gent": (("mu", "lock"), 2),
    "van_der_waals": (("mu", "lock", "a", "beta"), 2),
    "fung": (("mu", "b"), 2),
    "holzapfel": (("mu", "k1", "k2", "kappa"), 3),
    "blatz_ko": (("mu", "f"), 1),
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
    if p.get("c_over_a"):
        out["c_over_a"] = p["c_over_a"]
    twins = list(p.get("twins") or [])
    if twins:
        own = {"tau0": p["twin_tau0"]} if p.get("twin_tau0") else {}
        out["twins"] = {name: dict(own) for name in twins}
        if p.get("twin_saturation") not in (None, 1.0):
            out["twin_saturation"] = p["twin_saturation"]
        growth = p.get("twin_reorientation_growth")
        if p.get("twin_reorientation"):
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
        if not p.get("cleavage_strength"):
            raise ValueError("cleavage strength: the normal stress that opens the planes")
        band = p.get("cleavage_band")
        if not (p.get("cleavage_energy") and (band or p.get("cleavage_length"))):
            raise ValueError(
                "cleavage: the fracture energy of the planes and the size of the elements "
                "that dissipate it (those of the voxels or of the mesh), or the width of "
                "the damage band of the planes"
            )
        spec = {"planes": planes, "strength": p["cleavage_strength"]}
        spec["energy"] = p["cleavage_energy"]
        if band:  # regularized by their microdamage: the energy is that of their band
            spec["regularization"] = {"width": band}
        else:
            spec["length"] = p["cleavage_length"]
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
        if p.get("fracture_energy"):
            if not p.get("damage_length"):
                raise ValueError(
                    "size of the elements of the band: that of the voxels or elements over "
                    "which the fracture energy is dissipated"
                )
            law.update(fracture_energy=p["fracture_energy"], length=p["damage_length"])
        elif p.get("ultimate"):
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
                "beta": p.get("mazars_beta") or 1.0,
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
    if p.get("critical_damage"):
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
    """The material of a hyperelastic energy of the form: with the elastic constants
    ``base`` when it has no parameter of its own (neo-Hookean), else with the elasticity
    of its parameters and the bulk modulus of the form (by default that of ``base``)."""
    model = p["hyper_model"]
    values = [float(v) for v in p.get("hyper_parameters") or []]
    extra = {}
    mullins = [float(v) for v in p.get("hyper_mullins") or []]
    if mullins:
        if len(mullins) != 3:
            raise ValueError("Mullins softening: r, m, β")
        extra["mullins"] = mullins
    if not values:
        if model != "neo_hookean":
            raise ValueError(f"parameters of the energy: those of {model.replace('_', ' ')}")
        return {**base, "hyperelasticity": {"model": model, **extra}}
    if model in ("ogden", "hyperfoam"):
        terms = _value_pairs(values, f"parameters of the energy ({model})")
        law = {"model": model, "terms": terms}
    else:
        names, least = HYPERELASTIC_PARAMETERS[model]
        if not least <= len(values) <= len(names):
            raise ValueError(f"parameters of the energy: {', '.join(names)}")
        law = {"model": model, **dict(zip(names, values, strict=False))}
    if model == "holzapfel":
        fibres = [float(v) for v in p.get("hyper_fibres") or []]
        if not fibres or len(fibres) % 3:
            raise ValueError("directions of the fibres: x, y, z of each family")
        law["fibres"] = [fibres[k : k + 3] for k in range(0, len(fibres), 3)]
    bulk = p.get("hyper_bulk")
    if not bulk:  # that of the elastic constants of the form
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
        if which == "steps" or (which == "segments" and np.isclose(t, ends).any()):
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


# -- the loading path of a morphology --------------------------------------------------------

FIELDS_SHOWN = (
    ("von_mises", "von Mises stress"),
    ("p", "cumulated plastic strain p"),
    ("displacement", "displacement (norm)"),
    *((f"stress_{c}", f"stress {c}") for c in COMPONENTS),
    *((f"strain_{c}", f"strain {c}") for c in COMPONENTS),
    *((f"plastic_strain_{c}", f"plastic strain {c}") for c in COMPONENTS),
)
CMAPS = ("viridis", "plasma", "inferno", "magma", "cividis", "turbo", "coolwarm", "RdBu_r", "jet")
#: The fields of the interfaces that debond, for the video of a path
INTERFACE_FIELDS = (
    ("interface_damage", "damage of the interfaces (those that debond)"),
    ("interface_opening", "opening of the interfaces (those that debond)"),
)
#: The fields of the crystals that twin or cleave
CRYSTAL_FIELDS = (
    ("twin_fraction", "twinned fraction (crystals that twin)"),
    ("twin_reoriented", "turned lattices (the share of the points that their twins turned)"),
    ("twin_misorientation", "disorientation of the twins (lattices that their twins turn)"),
    ("cleavage_damage", "damage of the cleavage planes (crystals that cleave)"),
    ("cleavage_opening", "opening of the cleavage planes (crystals that cleave)"),
    ("cleavage_microdamage", "microdamage of the cleavage planes (planes with a damage band)"),
    ("dislocation_density", "density of the dislocations (crystals with dislocations, 1/m²)"),
)
FATIGUE = (
    ("none", "none"),
    ("crossland", "Crossland: amplitude of sqrt(J2), largest hydrostatic stress"),
    ("sines", "Sines: amplitude of sqrt(J2), mean hydrostatic stress"),
    ("dang_van", "Dang Van: shear and hydrostatic stress at each time of the cycle"),
    ("findley", "Findley: critical plane (shear amplitude and largest normal stress)"),
    ("matake", "Matake: plane of the largest shear amplitude"),
)
JUDGED = {"fatigue": ["crossland", "sines", "dang_van", "findley", "matake"]}
DEBOND = {"method": "fe", "interfaces": True}


def _interfaces(p: dict, edge: float) -> dict | None:
    """The interfaces that debond along the path of the form (``homogenization.nonlinear.
    interfaces``), or None: a bilinear law of their strength and fracture energy (blank:
    that of an opening at failure of 2 % of the edge of the domain), Coulomb friction of
    the lips that close, a viscous regularization."""
    if not p.get("interfaces"):
        return None
    strength = p["interface_strength"]
    if not strength or not strength > 0:
        raise ValueError("strength of the interfaces: a positive stress")
    energy = p["interface_energy"]
    if energy is None:
        energy = 0.01 * strength * edge
    if not energy > 0:
        raise ValueError("fracture energy of the interfaces: positive")
    out = {"normal_strength": strength, "mode_I": energy}
    for key, name in (("friction", "interface_friction"), ("viscosity", "interface_viscosity")):
        value = p.get(name) or 0.0
        if value < 0:
            raise ValueError(f"{key} of the interfaces: 0 or more")
        if value:
            out[key] = value
    if p["interface_faces"] != "phases":
        out["faces"] = p["interface_faces"]
    return out


def _fatigue(p: dict) -> dict | None:
    """The fatigue of the points along the path of the form (``homogenization.fatigue``),
    or None: a criterion and its two fatigue limits, the times of the cycle."""
    kind = p.get("fatigue") or "none"
    if kind == "none":
        return None
    names = {"bending": "fatigue_bending", "torsion": "fatigue_torsion",
             "repeated": "fatigue_repeated"}  # fmt: skip
    limits = ("torsion", "repeated") if kind == "sines" else ("bending", "torsion")
    out: dict = {"criterion": kind}
    for key in limits:
        value = p.get(names[key])
        if not value or not value > 0:
            raise ValueError(f"fatigue limit ({key}): a positive stress")
        out[key] = value
    if p.get("fatigue_cycle"):
        out["cycle"] = [float(v) for v in p["fatigue_cycle"]]
    return out


BEREMIN = {"beremin": True}
#: The stress that drives the cleavage of a point, in the criterion of Beremin
DRIVING = (
    ("principal", "the largest principal stress"),
    *((c[0], f"the normal stress of the planes {c[1]}") for c in CLEAVAGE_PLANES[1:]),
)


def _beremin(p: dict) -> dict | None:
    """The criterion of cleavage of Beremin along the path of the form
    (``homogenization.beremin``), or None."""
    if not p.get("beremin"):
        return None
    out = {}
    for key, label in (("modulus", "modulus of Weibull"), ("scale", "scale of the stresses"),
                       ("volume", "reference volume")):  # fmt: skip
        value = p.get(f"beremin_{key}")
        if not value or not value > 0:
            raise ValueError(f"cleavage (Beremin): {label}, a positive number")
        out[key] = value
    if (p.get("beremin_stress") or "principal") != "principal":
        out["planes"] = p["beremin_stress"]
        if p.get("c_over_a"):
            out["c_over_a"] = p["c_over_a"]
    if p.get("beremin_plastic") is not None:
        out["plastic"] = p["beremin_plastic"]
    return out


def _beremin_figure(res, found, title: str = ""):
    """The probability of cleavage along a path (the criterion of Beremin) and its Weibull
    stress, against the strain that the path drives."""
    from matplotlib.figure import Figure

    strain, _, e_name, _, i = _driven(res)
    x = strain[-found.times.size :, i]
    fig = Figure(figsize=(5.4, 3.6), layout="constrained")
    ax = fig.add_subplot()
    ax.plot(x, found.probability, "-o", ms=3, color="#b2182b")
    ax.set_xlabel(f"{e_name}{COMPONENTS[i]}")
    ax.set_ylabel("probability of cleavage", color="#b2182b")
    ax.set_ylim(-0.02, 1.02)
    other = ax.twinx()
    other.plot(x, found.weibull, "--", color="#2166ac")
    other.set_ylabel("Weibull stress", color="#2166ac")
    if title:
        ax.set_title(title, fontsize=9)
    return fig


def _fatigue_figure(cycle, title: str = ""):
    """The share of the volume of the points judged above each utilization of a cycle
    (:class:`~morphogen.homogenization.fatigue.FatigueResult`): the points beyond their
    fatigue limit are right of 1."""
    from matplotlib.figure import Figure

    judged = np.isfinite(cycle.utilization)
    values = cycle.utilization[judged]
    weights = np.ones(values.shape) if cycle.weights is None else cycle.weights[judged]
    order = np.argsort(values)
    above = 1.0 - np.cumsum(weights[order]) / weights.sum()
    fig = Figure(figsize=(5.2, 3.6), layout="constrained")
    ax = fig.add_subplot()
    ax.step(values[order], np.clip(above, 0.0, 1.0), where="post", color="#2166ac")
    ax.axvline(1.0, color="#b2182b", lw=1.0, ls="--", label="fatigue limit")
    ax.set_xlabel("utilization (equivalent stress / limit)")
    ax.set_ylabel("share of the volume above")
    ax.set_xlim(0.0, max(1.05, 1.05 * float(values.max())))
    ax.set_ylim(0.0, 1.0)
    ax.legend(frameon=False)
    if title:
        ax.set_title(title, fontsize=9)
    return fig


@tool(
    "path",
    "mechanics",
    "Loading path of a morphology",
    "The macroscopic response of a morphology along a loading path (nonlinear "
    "homogenization): finite elements on the conforming mesh of its level set (periodic or "
    "kinematic conditions) or FFT on its voxels (periodic), in small or finite strains; the "
    "macroscopic components prescribed as stresses are unknowns (the periodic element of "
    "Z-set). On the mesh, the interfaces of the phases (or of the grains) may debond: "
    "cohesive zones that open, break and rub. A fatigue criterion judges the points along "
    "the cycle of the path (utilization, factor of safety), and the criterion of Beremin "
    "gives the probability of cleavage along it. The curves (macroscopic and "
    "mean of each phase), the values at the end, and the fields of the steps, drawn in the "
    "page in 3D (any field, any step; no other program needed) and written as files; a "
    "video of a field along the path on demand (here, or later in Export); the result "
    "joins the workspace as a simulation, with the configuration that runs it again.",
    [
        Field("source", "item", label="morphology", required=True),
        Field(
            "materials",
            "materials",
            of="source",
            doc="elastic constants of the phases (the unit of the stresses), or voids",
        ),
        Field(
            "phase",
            "int",
            label="phase of the behaviour",
            doc="blank: the first phase that is not a void (the matrix, the solid, the grains)",
        ),
        *_behaviour_fields("of that phase; the other phases are elastic, or voids"),
        BEHAVIOURS_FIELD,
        *_path_fields("tension"),
        Field(
            "method",
            "choice",
            "fe",
            choices=(
                ("fe", "finite elements on the conforming mesh of its geometry"),
                ("fft", "FFT on its voxels (periodic; B-bar or full integration)"),
            ),
        ),
        Field("voxels", "int", 16, label="voxels per edge", when={"method": "fft"}),
        Field(
            "integration",
            "choice",
            "bbar",
            when={"method": "fft"},
            choices=(
                ("bbar", "B-bar (F-bar in finite strains): no locking under plastic flow"),
                ("full", "full: 8 Gauss points per voxel (locks under isochoric flow)"),
            ),
        ),
        _device_field(when={"method": "fft"}),
        Field(
            "element_size",
            "float",
            unit="length",
            when={"method": "fe"},
            doc="largest edge of the elements (blank: 1/4 of the edge of the domain)",
        ),
        Field(
            "order",
            "choice",
            "2",
            label="elements",
            when={"method": "fe"},
            choices=(
                ("2", "10-node tetrahedra (accurate plastic flow)"),
                ("1", "4-node tetrahedra (fast; they lock under isochoric plastic flow)"),
            ),
        ),
        Field(
            "fe_integration",
            "choice",
            "full",
            label="integration",
            when={"method": "fe"},
            choices=(
                ("full", "full: every point of the elements"),
                (
                    "bbar",
                    "B-bar (F-bar in finite strains): the volume change of each 10-node "
                    "element as its mean, for nearly incompressible phases (elastomers)",
                ),
            ),
        ),
        Field(
            "bc",
            "choice",
            "periodic",
            label="boundary conditions",
            when={"method": "fe"},
            choices=(("periodic", "periodic"), ("kubc", "kinematic (u = E x on the boundary)")),
        ),
        Field(
            "kinematics",
            "choice",
            "small",
            choices=(
                ("small", "small strains"),
                ("finite", "finite strains (total Lagrangian; nominal and true measures)"),
            ),
        ),
        Field(
            "tolerance",
            "float",
            1e-6,
            label="Newton tolerance",
            doc="relative residual of the equilibrium and of the macroscopic stress",
        ),
        Field(
            "interfaces",
            "bool",
            False,
            label="the interfaces debond",
            when={"method": "fe"},
            doc="cohesive zones between the phases of the mesh (finite elements, every "
            "phase meshed): they open, soften and break, close again and rub along the path",
        ),
        Field(
            "interface_faces",
            "choice",
            "phases",
            label="interfaces",
            when=DEBOND,
            choices=(
                ("phases", "between the phases"),
                ("grains", "between the grains of a tessellation (and the phases)"),
            ),
        ),
        Field(
            "interface_strength",
            "float",
            0.002,
            label="strength of the interfaces",
            unit="stress",
            when=DEBOND,
            doc="the normal traction at which they start to soften (the same in shear)",
        ),
        Field(
            "interface_energy",
            "float",
            label="fracture energy of the interfaces",
            when=DEBOND,
            doc="per unit area (stress x length); blank: that of an opening at failure of "
            "2 % of the edge of the domain",
        ),
        Field(
            "interface_friction",
            "float",
            0.0,
            label="friction of the interfaces",
            when=DEBOND,
            doc="Coulomb coefficient of the lips that close again",
        ),
        Field(
            "interface_viscosity",
            "float",
            0.0,
            label="viscosity of the interfaces",
            unit="time",
            when=DEBOND,
            doc="a viscous regularization (0: none): the interfaces that break at once (a "
            "snap-back of the response) pass with a time of a few percent of the path",
        ),
        Field(
            "fatigue",
            "choice",
            "none",
            label="fatigue criterion",
            choices=FATIGUE,
            doc="high-cycle fatigue of the points of the solid phases along the cycle of "
            "the path: the equivalent stress of the criterion over its limit (the "
            "utilization), the factor of safety and the share of the volume beyond",
        ),
        Field(
            "fatigue_bending",
            "float",
            label="fatigue limit in bending",
            unit="stress",
            when={"fatigue": ["crossland", "dang_van", "findley", "matake"]},
            doc="fully reversed bending or tension-compression (R = -1)",
        ),
        Field(
            "fatigue_torsion",
            "float",
            label="fatigue limit in torsion",
            unit="stress",
            when=JUDGED,
            doc="fully reversed torsion (R = -1)",
        ),
        Field(
            "fatigue_repeated",
            "float",
            label="fatigue limit in repeated bending",
            unit="stress",
            when={"fatigue": "sines"},
            doc="the amplitude at the limit of a bending from zero (R = 0)",
        ),
        Field(
            "fatigue_cycle",
            "floats",
            label="times of the cycle",
            when=JUDGED,
            doc="start, end (blank: the whole path); e.g. the last cycle of a path that "
            "repeats, once the response is stabilized",
        ),
        Field(
            "beremin",
            "bool",
            False,
            label="probability of cleavage (Beremin)",
            doc="the local approach: the Weibull stress of the points that have yielded and "
            "the probability that the weakest link has failed, at each step of the path",
        ),
        Field(
            "beremin_modulus",
            "float",
            22.0,
            label="modulus of Weibull m",
            when=BEREMIN,
        ),
        Field(
            "beremin_scale",
            "float",
            label="scale of the cleavage stresses σu",
            unit="stress",
            when=BEREMIN,
            doc="of the reference volume: 63 % of them fail at it",
        ),
        Field(
            "beremin_volume",
            "float",
            label="reference volume V0",
            when=BEREMIN,
            doc="in the unit of the domain cubed; divided by the number of such cells that "
            "a part holds under the same loading",
        ),
        Field(
            "beremin_stress",
            "choice",
            "principal",
            label="stress that drives the cleavage",
            choices=DRIVING,
            when=BEREMIN,
            doc="the planes of the crystals of the grains, with their orientations",
        ),
        Field(
            "beremin_plastic",
            "float",
            label="plastic strain of the plastic zone",
            when=BEREMIN,
            doc="the points count once their cumulated plastic strain has passed it "
            "(blank: every point counts)",
        ),
        Field(
            "fields",
            "choice",
            "steps",
            label="fields written",
            choices=(
                ("steps", "at every step"),
                ("segments", "at the end of each segment"),
                ("end", "at the end"),
            ),
        ),
        Field(
            "field",
            "choice",
            "von_mises",
            label="field shown",
            doc="the field drawn first in the 3D view of the result (the view offers every "
            "field of the steps), and that of the video",
            choices=(*FIELDS_SHOWN, *INTERFACE_FIELDS, *CRYSTAL_FIELDS),
        ),
        Field(
            "video",
            "bool",
            False,
            label="video of the field along the path",
            doc="3D views of the deformed mesh (VTK), sections of the voxels; written on "
            "demand only (Export makes it later from the fields of the steps)",
        ),
        Field("cmap", "choice", "viridis", label="colormap", choices=CMAPS),
        Field(
            "clim",
            "floats",
            label="colour range",
            doc="low, high (blank: the 0.5 and 99.5 percentiles of the field along the path, "
            "so that a few singular points do not take the whole range)",
        ),
    ],
    order=1,
    groups=(
        ("Morphology and materials", "source"),
        ("Behaviour", "behaviour"),
        ("Loading", "loading"),
        ("Solver", "method"),
        ("Interfaces", "interfaces", True),
        ("Fatigue", "fatigue", True),
        ("Cleavage", "beremin", True),
        ("Output", "fields", True),
    ),
    menu="Loading paths",
)
def loading_path(p: dict, ctx) -> dict:
    from morphogen import pipeline
    from morphogen.config import load_config
    from morphogen.gui.api import _video_format
    from morphogen.homogenization import NonlinearFEProblem, NonlinearFFTProblem
    from morphogen.io.tables import write_table
    from morphogen.viz.figures import path_figure

    source = p["source"]
    micro = source["micro"]
    materials, phase = _materials(p, source, ctx.folder)
    name, spec = _path(p)
    fe = p["method"] == "fe"
    bc = p["bc"] if fe else "periodic"
    edge = float(np.max(micro.domain.lengths))
    key = f"{name}.{bc}"
    fmt = _video_format()
    views: dict = {"figures": [{"of": key, "kind": "curves"}], "cmap": p["cmap"]}
    if p["video"]:
        video = {"of": key, "color": p["field"], "formats": [fmt]}
        video.update({"frames": 60, "fps": 20} if fe else {"fps": 6})
        views["videos"] = [video]
    nonlinear = {"tolerance": p["tolerance"], "kinematics": p["kinematics"]}
    nonlinear["integration"] = p["fe_integration"] if fe else p["integration"]
    debonding = _interfaces(p, edge) if fe else None
    if debonding:
        nonlinear["interfaces"] = debonding
    elif p["video"] and p["field"] in dict(INTERFACE_FIELDS):
        raise ValueError(
            f"field of the video: {p['field']} is a field of the interfaces that debond "
            "(finite elements, 'the interfaces debond')"
        )
    judged = _fatigue(p)
    if p["video"] and p["field"] in dict(CRYSTAL_FIELDS):
        crystal = materials[phase].get("crystal_plasticity") or {}
        needed = {"twin": "twins", "cleavage": "cleavage", "dislocation": "dislocations"}[
            p["field"].split("_")[0]
        ]
        if needed not in crystal:
            raise ValueError(
                f"field of the video: {p['field']} is a field of the crystals with {needed} "
                "(behaviour: crystal plasticity)"
            )
        banded = "regularization" in (crystal.get("cleavage") or {})
        if p["field"] == "cleavage_microdamage" and not banded:
            raise ValueError(
                "field of the video: cleavage_microdamage is that of planes with a damage "
                "band (give the width of the damage band of the planes)"
            )
        turns = ("twin_reoriented", "twin_misorientation")
        if p["field"] in turns and "twin_reorientation" not in crystal:
            raise ValueError(
                f"field of the video: {p['field']} is that of lattices that their "
                "twins turn (give the twinned fraction that turns the lattice)"
            )
    model = source.get("model") or {"type": "tpms", "volume_fraction": 0.5}  # a stand-in
    data: dict = {
        "model": model,
        "domain": source.get("domain")
        or {"size": [float(v) for v in micro.domain.lengths], "periodic": True},
        "seed": int(source.get("seed") or 1),
        "homogenization": {
            "materials": {k: _relative(v, ctx.folder) for k, v in materials.items()},
            "method": p["method"],
            "boundary_conditions": [bc],
            "properties": [],
            "paths": {name: spec},
            "nonlinear": nonlinear,
            "fields": True,
        },
        "outputs": {"directory": str(ctx.folder), "name": "sample", "tables": ["xlsx"]},
        "visualization": views,
    }
    if judged:
        data["homogenization"]["fatigue"] = judged
    weakest = _beremin(p)
    if weakest:
        data["homogenization"]["beremin"] = weakest
    if fe:
        size = p["element_size"] or edge / 4
        if not edge / 200 <= size <= edge:
            raise ValueError(f"element size: between {edge / 200:g} and {edge:g}")
        data["mesh"] = {"size": size, "order": int(p["order"])}
        data["outputs"]["conforming_mesh"] = ["vtu"]
    else:
        n = p["voxels"]
        if not 4 <= n <= 128:
            raise ValueError("voxels per edge: from 4 to 128 for the loading paths")
        data["voxels"] = {"shape": n}
        data["homogenization"]["device"] = p["device"]
    cfg = load_config(data, base_dir=ctx.folder)  # the errors of the form, before solving
    homog = cfg.homogenization
    path = homog.paths[name]
    options = homog.options()["nonlinear"]
    ctx.progress(0.02, "conforming mesh" if fe else "voxels")
    mesh = image = None
    info: dict = {}
    if fe:
        mesh, info = pipeline._conforming_mesh(micro, cfg)
        from morphogen import io

        io.save_mesh(mesh, ctx.folder / f"{STEM}_tet.vtu")
        interfaces = options.pop("interfaces", None)
        if interfaces:
            from morphogen.fracture.periodic import CohesiveCell
            from morphogen.homogenization.apparent import _interface_options

            law, cell = _interface_options(interfaces, mesh, homog.solver)
            problem = CohesiveCell(
                mesh, homog.materials, law, bc, tol=homog.tolerance, **cell, **options
            )
        else:
            problem = NonlinearFEProblem(
                mesh, homog.materials, bc, solver=homog.solver, tol=homog.tolerance, **options
            )
    else:
        from morphogen.homogenization.materials import any_oriented

        _check_voxels(micro, cfg.voxels.shape, len(path.schedule()), "loading path on voxels")
        image = micro.voxelize(**cfg.voxels.kwargs())
        grains = {}
        if any_oriented(homog.materials) and getattr(micro, "orientations", None) is not None:
            labels = micro.labels(grid=image.grid())
            grains = {"grains": labels, "orientations": micro.orientations}
        info = {"voxels": int(np.prod(image.shape))}
        problem = NonlinearFFTProblem(image, homog.materials, "periodic", tol=homog.tolerance,
                                      device=homog.device, **grains, **options)  # fmt: skip
    t0, t_end = float(path.times[0]), float(path.times[-1])
    started = time.perf_counter()

    def monitor(state):
        fraction = (state.time - t0) / (t_end - t0)
        ctx.progress(0.1 + 0.75 * fraction, f"t = {state.time:.4g} of {t_end:.4g}")

    ctx.progress(0.1, "first step")
    res = problem.run(path, name=name, fields="steps", monitor=monitor)
    solve_s = time.perf_counter() - started
    cycle = None
    if homog.fatigue:
        from morphogen.homogenization.fatigue import path_fatigue

        ctx.progress(0.85, "fatigue of the cycle")
        cycle = path_fatigue(res, homog.fatigue["criteria"], cycle=homog.fatigue["cycle"])
        res.scalars.update({f"fatigue_{n}": v for n, v in cycle.components().items()})
        res.fields[max(res.fields)].update(cycle.fields())  # with the fields of the end
    found = None
    if homog.beremin:
        from morphogen.homogenization.beremin import path_beremin
        from morphogen.pipeline import _point_orientations

        ctx.progress(0.85, "probability of cleavage")
        labelled = (grains["grains"], grains["orientations"]) if not fe and grains else None
        euler = _point_orientations(mesh, labelled)
        found = path_beremin(res, homog.beremin["criterion"], orientations=euler)
        res.series.update(found.series(res.times) or {})
        res.fields[max(res.fields)].update(found.fields())
    ctx.progress(0.86, "fields and figures")
    _steps_written(res, ctx.folder, name, bc, p["fields"])
    rows = res.rows()
    write_table(ctx.folder / f"{STEM}_{name}_{bc}.xlsx", rows)
    values = res.components()
    values.update(
        steps=res.n_steps,
        iterations=int(np.sum(res.iterations)),
        cuts=int(res.info.get("cuts", 0)),
        solve_s=round(solve_s, 2),
        **info,
    )
    record = {"realization": 0, "seed": source.get("seed") or "", **micro.summary()}
    record.update({f"{key}.{k}": v for k, v in res.components().items()}, **info)
    pipeline._write_results(ctx.folder, [record], [res.row()], 0, 1, cfg.outputs.tables)
    title = f"{name} of {source['title']}"
    ctx.figure(path_figure(res, title=title), f"{STEM}_{name}_{bc}_curves", "curves")
    if res.phases:
        names = source.get("phases") or {}
        ctx.figure(_phase_figure(res, names, title), "phases", "mean of each phase")
    if cycle is not None and np.isfinite(cycle.utilization).any():
        ctx.figure(_fatigue_figure(cycle, title), "fatigue", "fatigue of the cycle")
    if found is not None:
        ctx.figure(_beremin_figure(res, found, title), "beremin", "probability of cleavage")
    if p["video"]:
        from dataclasses import replace

        from morphogen.viz.workflow import visualize

        ctx.progress(0.9, "video")
        clim = _colour_range(res, p["field"], p.get("clim"))
        view = replace(cfg.visualization.videos[0], clim=clim)
        spec_video = replace(cfg.visualization, figures=[], videos=[view])
        if clim is not None:
            data["visualization"]["videos"][0]["clim"] = list(clim)
        try:
            if fe:  # VTK aborts the process when it cannot render: ask it first
                from morphogen.viz.video import NO_RENDERING, vtk_can_render

                if not vtk_can_render():
                    raise RuntimeError(NO_RENDERING)
            visualize(spec_video, STEM, ctx.folder, image=image, mesh=mesh, results={key: res})
        except (RuntimeError, ImportError, ValueError) as exc:
            import warnings

            warnings.warn(f"no video of the field: {exc}", stacklevel=1)
        _register(ctx, f"{STEM}_{name}_{bc}_*.{fmt}", "videos")
    ctx.table(rows, f"{STEM}_{name}_{bc}", f"curves of the path {name} ({bc})")
    _configuration(data, source, ctx.folder)
    elastic = {str(k): v for k, v in _elastic(source, p.get("materials")).items()}
    method = "conforming mesh (FE)" if fe else "voxels (FFT)"
    _, stress, _, s_name, i = _driven(res)
    item = ctx.session.add(
        ctx.key,
        "simulation",
        f"{name} of #{source['number']}, {'FE' if fe else 'FFT'}",
        origin="mechanics",
        source=source["key"],
        property=None,
        method=p["method"],
        values=values,
        materials=elastic,
        behaviours={str(k): v for k, v in materials.items()},
        path={"name": name, **path.to_dict()},
        kinematics=p["kinematics"],
        phases=source.get("phases"),
        thumbnail=source.get("thumbnail"),
        info={
            "path": name,
            "method": method,
            "behaviour": f"{p['behaviour']} (phase {phase})",
            f"{s_name}{COMPONENTS[i]} at the end": float(stress[-1, i]),
            "p at the end": float(res.plastic[-1]),
            **({"interfaces": "debonding"} if debonding else {}),
            **(
                {"fatigue": f"{judged['criterion']}, utilization {cycle.largest:.3g}"}
                if cycle is not None
                else {}
            ),
            **(
                {"cleavage (Beremin)": f"probability {float(found.probability[-1]):.3g}"}
                if found is not None
                else {}
            ),
        },
        files={"folder": ctx.url("")},
    )
    ctx.items.append(ctx.session.public(item))
    # the fields drawn in the page at once: those of the steps, in the 3D view
    return {"values": values, "fields3d": {"field": p["field"], "cmap": p["cmap"]}}


def _check_voxels(micro, n: int, steps: int, what: str) -> None:
    """Refuse a nonlinear simulation on ``n`` voxels along the longest edge that would need
    more than half of the free memory: per voxel, eight integration points (their strains,
    stresses, tangents and two sets of internal variables: about 8 kB) and the fields of
    the ``steps`` kept (about 200 B each)."""
    from morphogen.gui.api import _voxels

    _voxels(micro.domain, n, 8.0e3 + 200.0 * steps, what)


def _colour_range(res, field: str, given=None) -> tuple[float, float] | None:
    """The colour range of a field along a path: the one given (low, high), else its 0.5
    and 99.5 percentiles over the steps (zero below for fields that do not change sign);
    None when the field is uniform."""
    if given:
        if len(given) != 2 or not given[0] < given[1]:
            raise ValueError("colour range: low, high (low < high)")
        return float(given[0]), float(given[1])
    from morphogen.viz.workflow import field_values, path_fields

    values = np.concatenate(
        [np.ravel(field_values(path_fields(res.fields[t]), field)) for t in sorted(res.fields)]
    )
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    lo, hi = (float(v) for v in np.percentile(values, [0.5, 99.5]))
    lo = 0.0 if values.min() >= 0.0 else lo
    return (lo, hi) if hi > lo else None


def _relative(spec, folder: Path):
    """A material of the configuration with the files of the folder by their names (the
    configuration is written beside them)."""
    if isinstance(spec, dict) and isinstance(spec.get("zmat"), dict):
        file = Path(str(spec["zmat"].get("file", "")))
        if file.parent == Path(folder):
            return {**spec, "zmat": {**spec["zmat"], "file": file.name}}
    return spec


def _configuration(data: dict, source: dict, folder: Path) -> None:
    """The configuration that runs the simulation again (``morphogen run``), when the
    morphology is the realization of a model."""
    import yaml

    if source.get("model") is None:
        return
    data = json.loads(json.dumps(data))
    data["outputs"] = {**data["outputs"], "directory": "simulation"}
    (folder / "configuration.yaml").write_text(
        yaml.safe_dump(data, sort_keys=False), encoding="utf-8"
    )


# -- the reduced model of the NTFA ---------------------------------------------------------

TRAINING = (
    *((f"tension_{c}", f"tension {c}") for c in COMPONENTS[:3]),
    *((f"shear_{c}", f"shear {c}") for c in COMPONENTS[3:]),
)


@tool(
    "ntfa",
    "mechanics",
    "NTFA reduced model",
    "The reduced model of the nonuniform transformation field analysis (NTFA; Michel & "
    "Suquet 2003, 2004) of a morphology on its periodic voxels: the plastic strain of each "
    "von Mises phase sought on a few modes, the proper orthogonal decomposition of the "
    "plastic strain fields of full-field simulations along training paths; the reduced "
    "model then follows any path in milliseconds. Its responses against the full field "
    "along the training paths and along another path, with their gaps.",
    [
        Field("source", "item", label="morphology", required=True),
        Field(
            "materials",
            "materials",
            of="source",
            doc="elastic constants of the phases (the unit of the stresses), or voids",
        ),
        Field(
            "phase", "int", label="plastic phase", doc="blank: the first phase that is not a void"
        ),
        Field(
            "behaviour",
            "choice",
            "mises",
            choices=(("mises", "von Mises elasto-(visco)plasticity (Lemaitre-Chaboche)"), KEPT),
            doc="the NTFA reduces isotropic von Mises phases",
        ),
        _kept_field(),
        *_plastic_fields(MISES, MISES),
        BEHAVIOURS_FIELD,
        Field("voxels", "int", 16, label="voxels per edge", doc="of the periodic image"),
        _device_field(),
        Field("modes", "int", 6, label="modes per plastic phase"),
        Field(
            "training",
            "choices",
            ["tension_11", "shear_12"],
            choices=TRAINING,
            label="training paths",
            doc="a strain component to the amplitude, the other "
            "stresses free; their directions must span those of the paths followed",
        ),
        Field(
            "training_amplitude",
            "float",
            0.004,
            label="equivalent strain of the training",
            doc="the strain of the tensions, the engineering strain of the shears √3 times "
            "it (the same von Mises equivalent strain); the original NTFA stiffens as the "
            "plastic flow spreads: at a few times the yield strain, a few percent of the "
            "full field",
        ),
        Field("training_increments", "int", 8, label="increments of the training paths"),
        *_path_fields("cycle", prefix="test_", amplitude=0.003),
        Field(
            "compare",
            "bool",
            True,
            label="the full field along the path too",
            doc="the gap of the reduced model (one more full-field simulation)",
        ),
        Field("tolerance", "float", 1e-6, label="Newton tolerance of the full field"),
    ],
    order=3,
    groups=(
        ("Morphology and materials", "source"),
        ("Behaviour", "behaviour"),
        ("Training", "voxels"),
        ("Test path", "test_loading"),
    ),
    menu="Loading paths",
)
def ntfa(p: dict, ctx) -> dict:
    from morphogen.homogenization import NonlinearFFTProblem, train_ntfa
    from morphogen.homogenization.materials import materials_from_config
    from morphogen.homogenization.paths import LoadingPath

    source = p["source"]
    micro = source["micro"]
    if not micro.domain.periodic:
        raise ValueError("NTFA: a periodic morphology (the model is trained on periodic voxels)")
    configs, phase = _materials(p, source, ctx.folder)
    if p["behaviour"] == "workspace" and set(configs[phase]) - {"young", "poisson", "plasticity"}:
        raise ValueError(f"the NTFA reduces isotropic von Mises phases: {p['kept']['title']} "
                         "is not one")  # fmt: skip
    materials = materials_from_config(configs)
    n = p["voxels"]
    if not 4 <= n <= 64:
        raise ValueError("voxels per edge: from 4 to 64 for the NTFA")
    if not p["training"]:
        raise ValueError("training paths: at least one")
    a, steps = p["training_amplitude"], p["training_increments"]
    if not a or steps < 1:
        raise ValueError("training paths: a nonzero amplitude and at least one increment")
    training = {}
    for name in p["training"]:
        kind, _, component = name.partition("_")
        strain = a if kind == "tension" else np.sqrt(3.0) * a  # the same equivalent strain
        spec = {"times": [0.0, 1.0], "increments": steps, "strain": {component: [0.0, strain]}}
        training[name] = LoadingPath.from_spec(spec)
    test_name, spec = _path(p, "test_")
    test = LoadingPath.from_spec(spec)
    if any(test.temperature):
        raise ValueError("NTFA: no change of temperature along the path")
    total = sum(len(t.schedule()) for t in training.values())
    _check_voxels(micro, n, total, "NTFA on voxels")  # the snapshots of the training
    total += len(test.schedule()) if p["compare"] else 0
    image = micro.voxelize(shape=n)
    done = [0]

    def monitor(state):
        done[0] += 1
        ctx.progress(0.05 + 0.9 * done[0] / total, f"full field: step {done[0]} of {total}")

    def full(path, name, keep):
        problem = NonlinearFFTProblem(image, materials, "periodic", tol=1e-8,
                                      newton_tol=p["tolerance"], integration="full",
                                      device=p["device"])  # fmt: skip
        times = [float(t) for t in path.schedule()] if keep else False
        return problem.run(path, name=name, fields=times, monitor=monitor)

    ctx.progress(0.02, "training: full-field paths")
    started = time.perf_counter()
    references, snapshots = {}, []
    for name, path in training.items():
        res = full(path, name, keep=True)
        snapshots += [
            np.asarray(res.fields[t]["plastic_strain"]).reshape(-1, 6) for t in sorted(res.fields)
        ]
        res.fields = {}
        references[name] = res
    model = train_ntfa(
        image,
        materials,
        list(training.values()),
        modes=p["modes"],
        newton_tol=p["tolerance"],
        snapshots=snapshots,
    )
    training_s = time.perf_counter() - started
    model.save(ctx.folder / "ntfa_model.npz")  # NTFAModel.load, homogenization.ntfa.save
    with zipfile.ZipFile(ctx.folder / "ntfa_model.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(ctx.folder / "ntfa_model.npz", "ntfa_model.npz")  # for the page
    values: dict = {"modes": model.n_modes, "training_s": round(training_s, 2)}
    values.update({f"energy_{r}": e for r, e in sorted(model.energy.items())})
    curves, tables = [], []
    for name, path in training.items():
        red = model.run(path, name=name)
        ref = references[name]
        _, _, _, _, k = _driven(ref)
        values[f"gap_{name}"], _ = _relative_error(ref, red, k)
        curves.append((f"training: {name}", ref, red))
        tables.append((name, ref, red))
    started = time.perf_counter()
    red = model.run(test, name=test_name)
    values["ntfa_ms"] = round(1e3 * (time.perf_counter() - started), 2)
    ref = None
    if p["compare"]:
        ctx.progress(0.6, "full field along the path")
        started = time.perf_counter()
        ref = full(test, test_name, keep=False)
        values["full_field_s"] = round(time.perf_counter() - started, 2)
        values["speed_up"] = values["full_field_s"] / max(values["ntfa_ms"] * 1e-3, 1e-9)
        _, _, _, _, k = _driven(ref)
        values[f"gap_{test_name}"], values[f"gap_{test_name}_end"] = _relative_error(ref, red, k)
    curves.append((test_name, ref, red))
    tables.append((test_name, ref, red))
    ctx.figure(
        _comparison_figure(curves, f"NTFA of {source['title']}: {model.n_modes} modes"),
        "ntfa",
        "NTFA (dashed) and full field",
    )
    for name, ref, red in tables:
        ctx.table(_comparison_rows(ref, red), f"ntfa_{name}", f"path {name}: NTFA and full field")
    values.update({f"S{c}_ntfa": v for c, v in zip(COMPONENTS, red.stress[-1], strict=True)})
    return {"values": values}


def _comparison_rows(ref, red) -> list[dict]:
    """The curves of the NTFA and of the full field (when given) along a path: the strain
    component that varies most and the stress components that vary."""
    _, stress, _, _, i = _driven(ref if ref is not None else red)
    spans = np.ptp(stress, axis=0)
    shown = [j for j in range(6) if spans[j] > 0.01 * spans.max()] or [i]
    full = _at_times(ref, red.times) if ref is not None else None
    rows = []
    for k, t in enumerate(red.times):
        row = {"time": float(t), f"E{COMPONENTS[i]}": float(red.strain[k, i])}
        for j in shown:
            if full is not None:
                row[f"S{COMPONENTS[j]} full"] = float(full[k, j])
            row[f"S{COMPONENTS[j]} NTFA"] = float(red.stress[k, j])
        row["p NTFA"] = float(red.plastic[k])
        rows.append(row)
    return rows


# -- a material point ------------------------------------------------------------------------


@tool(
    "point",
    "mechanics",
    "Material point",
    "One behaviour under a loading path at a material point (homogeneous strain and stress, "
    "no microstructure; the components prescribed as stresses solved for by Newton's "
    "method): its curves, with the points of a test to calibrate its law. "
    "The behaviour joins the workspace (B), for the loading paths of morphologies, cracks "
    "and the inputs of other solvers.",
    [
        Field("young", "float", 1.0, label="Young's modulus E", unit="stress"),
        Field("poisson", "float", 0.3, label="Poisson's ratio ν"),
        Field(
            "expansion",
            "float",
            label="thermal expansion α",
            doc="per unit change of temperature (the dT of custom paths; blank: none)",
        ),
        *_behaviour_fields("with the elasticity above (a Z-set file: its own)"),
        Field(
            "orientation",
            "floats",
            [0.0, 0.0, 0.0],
            label="orientation of the crystal",
            unit="degrees",
            when={"behaviour": ["crystal", "workspace"]},
            doc="Bunge angles φ1, Φ, φ2 (of crystal plasticity, or of a learned law: its "
            "material turned)",
        ),
        Field(
            "material",
            "text",
            label="material of the configurations (JSON)",
            doc='replaces the behaviour of the form: e.g. {"young": 1, "poisson": 0.3, '
            '"plasticity": {"yield": 0.002, "kinematic": [{"C": 0.5, "D": 300}]}}',
        ),
        *_path_fields("cycle"),
        Field(
            "kinematics",
            "choice",
            "small",
            choices=(
                ("small", "small strains"),
                ("finite", "finite strains (nominal and true measures)"),
            ),
        ),
        Field(
            "reference",
            "text",
            label="points of a test",
            doc="strain, stress along the component of the path (true measures in finite "
            "strains), one pair per line (comma, space or tab; or semicolons with decimal "
            "commas): drawn with the curves, and their gap",
        ),
    ],
    order=4,
    groups=(
        ("Elasticity", "young"),
        ("Behaviour", "behaviour"),
        ("Loading", "loading"),
        ("Test", "reference", True),
    ),
    menu="Behaviours of materials",
)
def material_point(p: dict, ctx) -> dict:
    from morphogen.gui.api import behaviour_config, behaviour_summary
    from morphogen.homogenization import simulate_point
    from morphogen.homogenization.materials import Material

    spec = _json(p.get("material"), "material of the configurations")
    kept = spec is None and p["behaviour"] == "workspace"
    if spec is None:
        spec = _behaviour(p, {"young": p["young"], "poisson": p["poisson"]}, ctx.folder)
        if p.get("expansion") and "zmat" not in spec and not kept:
            spec["expansion"] = p["expansion"]
    material = Material.from_config(spec)
    name, path_spec = _path(p)
    turned = material.crystal_plasticity is not None or material.learned is not None
    orientation = p.get("orientation") if turned else None
    if orientation is not None and len(orientation) != 3:
        raise ValueError("orientation of the crystal: three Bunge angles φ1, Φ, φ2")
    ctx.progress(0.1, "integration")
    res = simulate_point(
        material, path_spec, name=name, orientation=orientation, kinematics=p["kinematics"]
    )
    values = res.components()
    values.update(
        steps=res.n_steps, iterations=int(np.sum(res.iterations)), cuts=int(res.info.get("cuts", 0))
    )
    reference = _reference(p.get("reference"))
    strain, stress, _, _, i = _driven(res)
    if reference is not None:
        e = strain[:, i]
        if np.all(np.diff(e) >= 0) or np.all(np.diff(e) <= 0):
            order = np.argsort(e)
            inside = (reference[:, 0] >= e.min()) & (reference[:, 0] <= e.max())
            if inside.any():
                model = np.interp(reference[inside, 0], e[order], stress[order, i])
                gap = model - reference[inside, 1]
                scale = float(np.abs(reference[:, 1]).max()) or 1.0
                values["reference_rms_gap"] = float(np.sqrt(np.mean(gap**2)))
                values["reference_relative_gap"] = values["reference_rms_gap"] / scale
        else:
            import warnings

            warnings.warn("points of a test: their gap along monotonic paths only", stacklevel=1)
    kind = "material of the configurations" if p.get("material") else p["behaviour"]
    if kept:
        kind = p["kept"]["title"]
    ctx.figure(_point_figure(res, reference, f"material point: {kind}, {name}"), "point", "curves")
    ctx.table(res.rows(), f"point_{name}", f"curves of the path {name}")
    config = behaviour_config(material.to_config(), ctx.folder)
    (ctx.folder / "material.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    if kept:
        return {"values": values}
    # a behaviour of its own: it joins the workspace (the run with it), sent on from there
    label, info = behaviour_summary(config)
    item = ctx.session.add(ctx.key, "behaviour", f"{label} (material point, {name})",
                           material=config, info=info)  # fmt: skip
    return {"values": values, "items": [ctx.session.public(item)]}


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


# -- the identification of a behaviour on references ----------------------------------------

#: The parameters a form identifies (:mod:`morphogen.homogenization.identification`)
IDENTIFIED = (
    ("yield", "R0, the yield stress (of the matrix)"),
    ("hardening", "H, the linear hardening"),
    ("Q", "Q, the isotropic hardening"),
    ("b", "b, its rate"),
    ("C", "C, the kinematic hardening (elliptic: C)"),
    ("D", "D, its recall (Rousselier: D)"),
    ("K", "K, Norton's viscosity"),
    ("n", "n, Norton's exponent"),
    ("young", "E, Young's modulus"),
    ("poisson", "ν, Poisson's ratio"),
    *((f"hill{c}", f"h{c}, Hill's coefficient of {c}") for c in HILL_COMPONENTS),
    ("porosity", "f0, the initial porosity"),
    ("q1", "q1 of Gurson"),
    ("q2", "q2 of Gurson or Rousselier"),
    ("fc", "fc, the onset of coalescence"),
    ("fF", "fF, the porosity at failure"),
    ("sigma1", "σ1 of Rousselier"),
    ("F", "F, elliptic"),
)
#: The behaviours an identification starts from
STARTS = (
    ("mises", "von Mises elasto-(visco)plasticity (Lemaitre-Chaboche)"),
    ("porous", "porous plasticity (Gurson-Tvergaard-Needleman, Rousselier, elliptic)"),
    KEPT,
)
#: The fields of the behaviours of Mechanics that an identification starts from
STARTING = ("kept", "yield_stress", "hardening", "isotropic", "kinematic", "norton", "hill",
            "criterion", "porosity", "gurson", "coalescence", "rousselier", "elliptic",
            "nucleation", "nucleation_coefficients")  # fmt: skip
#: The workspace items whose curves an identification follows (runs of paths and points)
RUNS = ("simulation", "behaviour", "result")


def _path_of_run(run: dict, session) -> tuple[str, dict, str]:
    """The loading path (its name and specification) and the kinematics of a run of a
    loading path or a material point, read again from the parameters of its form (of an
    identification: those of its first reference)."""
    from morphogen.gui.tools import TOOLS, Tool

    params = run.get("params") or {}
    if run.get("tool") == "identify" and params.get("reference", "runs") == "runs":
        runs = Field("runs", "items", items=RUNS, required=True).parse(params.get("runs"), session)
        return _path_of_run(runs[0], session)
    tool = TOOLS[run["tool"]]
    # the prefix of the fields of its path (that of the validation path of a learned law)
    prefix = next((f.name[: -len("loading")] for f in tool.fields if f.name.endswith("loading")),
                  "")  # fmt: skip
    names = {f.name for f in _path_fields(prefix=prefix)} | {"kinematics", "reference"}
    fields = tuple(f for f in tool.fields if f.name in names)
    p = Tool("path of a run", "", "", "", fields, None).parse(params, session)
    name, spec = _path(p, prefix)
    return name, spec, p.get("kinematics") or "small"


def _varying(stresses) -> list[int]:
    """The stress components a reference compares: those that vary by more than a tenth of
    the one that varies most (the lateral stresses of a uniaxial strain, which tell the
    triaxiality; not the residues of the free components)."""
    ptp = np.ptp(np.asarray(stresses, dtype=float), axis=0)
    return [int(c) for c in np.flatnonzero(ptp > 0.1 * ptp.max())] or [int(np.argmax(ptp))]


#: The colours of the stress components in the figures of an identification
SHADES = ("#d6604d", "#4393c3", "#5aae61", "#9970ab", "#e08214", "#878787")


def _test_reference(p: dict, start: dict):
    """The reference of the points of a test along the monotonic strain of the path of the
    form, placed in time by that strain (the material point of the starting values)."""
    from morphogen.homogenization import Material, simulate_point
    from morphogen.homogenization.identification import Reference

    name, spec = _path(p)
    points = _reference(p["points"])
    first = simulate_point(Material.from_config(start), spec, kinematics=p["kinematics"])
    i = int(np.argmax(np.ptp(np.asarray(first.strain), axis=0)))
    e = np.asarray(first.strain)[:, i]
    if not (np.all(np.diff(e) >= 0) or np.all(np.diff(e) <= 0)) or np.ptp(e) == 0:
        raise ValueError("points of a test: along a monotonic strain (tension, relaxation)")
    order = np.argsort(e, kind="stable")
    inside = (points[:, 0] >= e.min()) & (points[:, 0] <= e.max())
    if inside.sum() < 2:
        raise ValueError("points of a test: at least two within the strains of the path")
    times = np.interp(points[inside, 0], e[order], np.asarray(first.times)[order])
    stresses = np.zeros((int(inside.sum()), 6))
    stresses[:, i] = points[inside, 1]
    return name, Reference(spec, times, stresses)


@tool(
    "identify",
    "mechanics",
    "Identification of a behaviour",
    "The parameters of a von Mises, Hill or porous behaviour (yield stress, hardenings, "
    "viscosity, elastic constants, Hill's coefficients; the initial porosity, Gurson's q1, "
    "q2, the coalescence, "
    "Rousselier's and the elliptic coefficients) identified on references: the curves of "
    "runs of the workspace, each under its own path (the macroscopic "
    "responses of a morphology, to give it a macroscopic law: a porous morphology under "
    "several triaxialities, its Gurson model; material points), followed together (a "
    "tension and a cycle in shear tell the isotropic hardening from the kinematic one), or "
    "the points of a test along the path of the form; the gap of the stresses of a "
    "material point over time in the least-squares sense, each reference by its weight "
    "whatever its number of points, the parameters positive. It starts from the values of "
    "the form or of a behaviour of the workspace; the behaviour identified joins the "
    "workspace (B).",
    [
        Field(
            "reference",
            "choice",
            "runs",
            choices=(
                ("runs", "runs of the workspace: their curves, each under its path"),
                ("points", "the points of a test, along the path below"),
            ),
        ),
        Field(
            "runs",
            "items",
            items=RUNS,
            needs=("curves",),
            required=True,
            when={"reference": "runs"},
            doc="loading paths of a morphology (S), material points or identifications (B, "
            "R), all in small or all in finite strains",
        ),
        Field(
            "weights",
            "floats",
            label="weights of the runs",
            when={"reference": "runs"},
            doc="one per run checked, in the order of the list (by default 1 each)",
        ),
        Field(
            "points",
            "text",
            required=True,
            label="points of a test",
            when={"reference": "points"},
            doc="strain, stress along the component of the path (monotonic), one pair per "
            "line (comma, space or tab; or semicolons with decimal commas)",
        ),
        Field("behaviour", "choice", "mises", choices=STARTS),
        Field("young", "float", 1.0, label="Young's modulus E", unit="stress", when=PLASTIC),
        Field("poisson", "float", 0.3, label="Poisson's ratio ν", when=PLASTIC),
        *(f for f in _behaviour_fields() if f.name in STARTING),
        Field(
            "fit",
            "choices",
            ["yield", "Q", "b"],
            label="identified",
            choices=IDENTIFIED,
            doc="from the values above (positive), the others held",
        ),
        Field(
            "evaluations",
            "int",
            200,
            label="evaluations at most",
            doc="each a material point under the path of each reference",
        ),
        *(
            replace(f, when={**(f.when or {}), "reference": "points"})
            for f in _path_fields("tension")
        ),
        Field(
            "kinematics",
            "choice",
            "small",
            choices=(("small", "small strains"), ("finite", "finite strains")),
            when={"reference": "points"},
        ),
    ],
    order=5,
    groups=(
        ("References", "reference"),
        ("Starting behaviour", "behaviour"),
        ("Identified", "fit"),
        ("Path of the test", "loading", True),
    ),
    menu="Behaviours of materials",
)
def identify_behaviour(p: dict, ctx) -> dict:
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    from morphogen.gui.api import behaviour_summary, curves_of
    from morphogen.homogenization.identification import Reference, identify_references
    from morphogen.pipeline import read_rows

    # the values of the form, or those of a behaviour of the workspace (with its elasticity)
    start = _behaviour(p, {"young": p["young"], "poisson": p["poisson"]}, ctx.folder)
    if not p["fit"]:
        raise ValueError("identified: at least one parameter")
    references, labels = [], []
    if p["reference"] == "runs":
        runs = p["runs"]
        weights = p["weights"] or [1.0] * len(runs)
        if len(weights) != len(runs) or not all(w > 0 for w in weights):
            raise ValueError(f"weights of the runs: {len(runs)} positive values, one per run")
        kinematics = set()
        for run, weight in zip(runs, weights, strict=True):
            name, spec, kind = _path_of_run(run, ctx.session)
            rows = read_rows(curves_of(run, ctx.session.root))
            times = np.array([float(r["time"]) for r in rows])
            stresses = np.array([[float(r[f"S{c}"]) for c in COMPONENTS] for r in rows])
            references.append(Reference(spec, times, stresses, _varying(stresses), weight))
            labels.append((f"#{run['number']}", "custom" if name == "path" else name))
            kinematics.add(kind)
        if len(kinematics) > 1:
            raise ValueError("runs: all in small strains or all in finite strains")
        (kinematics,) = kinematics
        numbers = ", ".join(label for label, _ in labels)
        source = runs[0]["title"] if len(runs) == 1 else f"the runs {numbers}"
    else:
        kinematics = p["kinematics"]
        name, reference = _test_reference(p, start)
        references.append(reference)
        labels.append(("the test", "custom" if name == "path" else name))
        source = "the points of a test"
    total = max(int(p["evaluations"]), 1)

    def report(count, error):
        fraction = min(0.02 + 0.93 * count / total, 0.95)
        ctx.progress(fraction, f"evaluation {count}: gap {error:.3g}")

    fit = identify_references(start, references, p["fit"], kinematics=kinematics,
                              max_evaluations=total, callback=report)  # fmt: skip
    columns = min(len(references), 3)
    lines = -(-len(references) // columns)
    fig = Figure(figsize=(1.0 + 4.4 * columns, 3.8 * lines), layout="constrained")
    axes = fig.subplots(lines, columns, squeeze=False).ravel()
    for ax, (label, name), ref, initial, res in zip(
        axes, labels, fit.references, fit.initial_responses, fit.responses, strict=False
    ):
        handles = []
        for k, c in enumerate(ref.components):  # each component its colour
            shade = SHADES[k % len(SHADES)]
            ax.plot(ref.times, ref.stresses[:, c], "o", color=shade, ms=3.5, mfc="none")
            if initial is not None:
                ax.plot(initial.times, np.asarray(initial.stress)[:, c], "--", color=shade,
                        lw=1.0, alpha=0.6)  # fmt: skip
            handles += ax.plot(res.times, np.asarray(res.stress)[:, c], "-", color=shade,
                               lw=1.8, label=f"S{COMPONENTS[c]}")  # fmt: skip
        shown = source if len(references) == 1 else label
        handles += [
            Line2D([], [], color="k", marker="o", mfc="none", ls="", ms=3.5, label=shown),
            Line2D([], [], color="k", ls="--", lw=1.0, alpha=0.6, label="starting values"),
            Line2D([], [], color="k", ls="-", lw=1.8, label="identified"),
        ]
        ax.set_xlabel("time")
        ax.set_ylabel(f"S{COMPONENTS[ref.components[0]]}" if len(ref.components) == 1 else "stress")
        ax.set_title(f"{label}, path {name}", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(handles=handles, fontsize=8, frameon=False)
    for ax in axes[len(references) :]:
        ax.set_visible(False)
    ctx.figure(fig, "identification", "the responses identified, under the paths followed")
    ctx.table([{"parameter": k, "start": fit.initial[k], "identified": v}
               for k, v in fit.values.items()], "parameters", "the parameters")  # fmt: skip
    _elasticity_tables(ctx, fit.material, "of the behaviour identified")
    followed = zip(labels, fit.references, fit.initial_gaps, fit.gaps, strict=True)
    ctx.table(
        [
            {
                "reference": label,
                "path": name,
                "components": ", ".join(f"S{COMPONENTS[c]}" for c in r.components),
                "points": len(r.times),
                "weight": r.weight,
                "starting gap": g0,
                "gap": g,
            }
            for (label, name), r, g0, g in followed
        ],
        "references",
        "the references followed",
    )
    for i, ((label, name), res) in enumerate(zip(labels, fit.responses, strict=True), start=1):
        ctx.table(res.rows(), f"identified_{i:02d}_{name}", f"curves of the path {name} ({label})")
    (ctx.folder / "material.json").write_text(json.dumps(fit.material, indent=1), "utf-8")
    label, info = behaviour_summary(fit.material)
    item = ctx.session.add(ctx.key, "behaviour", f"{label} (identified on {source})",
                           material=fit.material, info=info)  # fmt: skip
    values = {"gap": fit.error, "starting gap": fit.initial_error,
              "evaluations": fit.evaluations, **fit.values}  # fmt: skip
    if len(references) > 1:
        values.update({f"gap {label}": g for (label, _), g in zip(labels, fit.gaps, strict=True)})
    return {"values": values, "items": [ctx.session.public(item)]}


# -- the macroscopic law of a morphology ---------------------------------------------------

#: The laws a morphology may be given
LAWS = (
    ("hill", "Hill's criterion: its coefficients of the loadings run (that of the first stays 1)"),
    ("mises", "von Mises"),
    ("gurson", "Gurson's porous plasticity: q1, q2 of the matrix of the phase, its voids"),
)
#: The loadings of a macroscopic law
LOADING_CHOICES = (
    ("11", "tension along 1"),
    ("22", "tension along 2"),
    ("33", "tension along 3"),
    ("12", "shear in the plane 12"),
    ("23", "shear in the plane 23"),
    ("31", "shear in the plane 31"),
    ("confined11", "tension along 1, its lateral strains held (a high stress triaxiality)"),
    ("confined22", "tension along 2, its lateral strains held"),
    ("confined33", "tension along 3, its lateral strains held"),
    ("hydrostatic", "hydrostatic tension"),
)


@tool(
    "macroscopic_law",
    "mechanics",
    "Macroscopic law of a morphology",
    "The elasto-plastic law that gives a morphology its macroscopic behaviour, in one go: "
    "its responses (nonlinear FFT on its voxels) under a tension along each axis and a "
    "shear in each plane checked, the other stresses free (monotonic, or cycles that show "
    "the Bauschinger effect), then a von Mises or Hill law (Z-set's form) identified on "
    "them together, from a law estimated on the responses: Young's modulus, Poisson's "
    "ratio, the yield stress, the linear hardening, with cycles a kinematic hardening and, "
    "for Hill, the coefficients of the loadings run (an anisotropic morphology: aligned "
    "fibres, laminates, lattices); or Gurson's law of a porous morphology, the matrix that "
    "of the phase and the porosity its voids, q1 and q2 identified on loadings of several "
    "stress triaxialities (a tension, a confined or hydrostatic one), as on unit cells "
    "(Tvergaard 1981). The law joins the workspace (B) and is written as a Z-mat file for "
    "Z-set.",
    [
        Field("source", "item", label="morphology", required=True),
        Field(
            "materials",
            "materials",
            of="source",
            doc="elastic constants of the phases (the unit of the stresses), or voids",
        ),
        Field(
            "phase",
            "int",
            label="phase of the behaviour",
            doc="blank: the first phase that is not a void (the matrix, the solid, the grains)",
        ),
        *_behaviour_fields("of that phase; the other phases are elastic, or voids"),
        BEHAVIOURS_FIELD,
        Field(
            "loadings",
            "choices",
            ["11", "22", "33", "12", "23", "31"],
            choices=LOADING_CHOICES,
            doc="each a loading of its component (monotonic, or a cycle below), the other "
            "stresses free",
        ),
        Field("strain", "float", 0.01, label="strain of each loading", doc="the component loaded"),
        Field("increments", "int", 20, label="increments of each loading"),
        Field(
            "cycle",
            "bool",
            False,
            label="cycles",
            doc="each loading then back to -strain (twice the increments): its Bauschinger "
            "effect, and a kinematic hardening (C, D) in the law",
        ),
        Field("law", "choice", "hill", choices=LAWS),
        Field(
            "evaluations",
            "int",
            200,
            label="evaluations at most",
            doc="each a material point under the paths of the loadings",
        ),
        Field(
            "method",
            "choice",
            "fe",
            choices=(
                ("fe", "finite elements on the conforming mesh of its geometry"),
                ("fft", "FFT on its voxels (periodic)"),
            ),
        ),
        Field("voxels", "int", 16, label="voxels per edge", when={"method": "fft"}),
        Field(
            "integration",
            "choice",
            "bbar",
            when={"method": "fft"},
            choices=(
                ("bbar", "B-bar (F-bar in finite strains): no locking under plastic flow"),
                ("full", "full: 8 Gauss points per voxel"),
            ),
        ),
        _device_field(when={"method": "fft"}),
        Field(
            "element_size",
            "float",
            unit="length",
            when={"method": "fe"},
            doc="largest edge of the elements (blank: 1/4 of the edge of the domain)",
        ),
        Field(
            "order",
            "choice",
            "2",
            label="elements",
            when={"method": "fe"},
            choices=(
                ("2", "10-node tetrahedra (accurate plastic flow)"),
                ("1", "4-node tetrahedra (fast; they lock under isochoric plastic flow)"),
            ),
        ),
        Field(
            "fe_integration",
            "choice",
            "full",
            label="integration",
            when={"method": "fe"},
            choices=(
                ("full", "full: every point of the elements"),
                (
                    "bbar",
                    "B-bar (F-bar in finite strains): the volume change of each 10-node "
                    "element as its mean, for nearly incompressible phases (elastomers)",
                ),
            ),
        ),
        Field(
            "kinematics",
            "choice",
            "small",
            choices=(
                ("small", "small strains"),
                ("finite", "finite strains (the law in the space of the logarithmic strain)"),
            ),
        ),
    ],
    order=2,
    groups=(
        ("Morphology and materials", "source"),
        ("Behaviour of the phase", "behaviour"),
        ("Loadings", "loadings"),
        ("Law", "law"),
        ("Solver", "method", True),
    ),
    menu="Loading paths",
)
def macroscopic_law(p: dict, ctx) -> dict:
    from matplotlib.figure import Figure

    from morphogen import pipeline
    from morphogen.config import load_config
    from morphogen.gui.api import behaviour_summary
    from morphogen.homogenization import NonlinearFEProblem, NonlinearFFTProblem
    from morphogen.homogenization.identification import loading_path
    from morphogen.homogenization.identification import macroscopic_law as law_of
    from morphogen.homogenization.materials import any_oriented
    from morphogen.homogenization.zmat import write_zmat

    source = p["source"]
    micro = source["micro"]
    materials, phase = _materials(p, source, ctx.folder)
    loadings = [c for c, _ in LOADING_CHOICES if c in (p["loadings"] or [])]
    voids = [k for k, m in materials.items() if m == "void"]
    if p["law"] == "gurson" and not voids:
        raise ValueError("Gurson's law: a porous morphology (one of its phases a void)")
    if not loadings:
        raise ValueError("loadings: at least one")
    fe = p["method"] == "fe"
    if not fe and not 4 <= p["voxels"] <= 64:
        raise ValueError("voxels per edge: from 4 to 64 for a macroscopic law")
    if not p["strain"] > 0 or p["increments"] < 2:
        raise ValueError("strain: positive, in two increments at least")
    data = {
        "model": source.get("model") or {"type": "tpms", "volume_fraction": 0.5},  # a stand-in
        "domain": source.get("domain")
        or {"size": [float(v) for v in micro.domain.lengths], "periodic": True},
        "seed": int(source.get("seed") or 1),
        "homogenization": {
            "materials": {k: _relative(v, ctx.folder) for k, v in materials.items()},
            "method": p["method"],
            "boundary_conditions": ["periodic"],
            "properties": [],
            "paths": {  # those of the loadings (checked here; run by the identification)
                f"loading{c}": loading_path(c, p["strain"], p["increments"], bool(p["cycle"]))[0]
                for c in loadings
            },
            "nonlinear": {"kinematics": p["kinematics"]},
        },
        "outputs": {"directory": str(ctx.folder), "name": "sample"},
    }
    edge = float(np.max(micro.domain.lengths))
    if fe:
        size = p["element_size"] or edge / 4
        if not edge / 200 <= size <= edge:
            raise ValueError(f"element size: between {edge / 200:g} and {edge:g}")
        data["mesh"] = {"size": size, "order": int(p["order"])}
        data["homogenization"]["nonlinear"]["integration"] = p["fe_integration"]
    else:
        data["voxels"] = {"shape": p["voxels"]}
        data["homogenization"]["nonlinear"]["integration"] = p["integration"]
    cfg = load_config(data, base_dir=ctx.folder)  # the errors of the form, before solving
    homog = cfg.homogenization
    options = homog.options()["nonlinear"]
    if fe:
        ctx.progress(0.01, "conforming mesh")
        mesh, _ = pipeline._conforming_mesh(micro, cfg)

        def problem():
            return NonlinearFEProblem(mesh, homog.materials, "periodic", solver=homog.solver,
                                      tol=homog.tolerance, **options)  # fmt: skip
    else:
        steps = p["increments"] * (3 if p["cycle"] else 1) + 1
        _check_voxels(micro, cfg.voxels.shape, steps, "macroscopic law on voxels")
        image = micro.voxelize(**cfg.voxels.kwargs())
        grains = {}
        if any_oriented(homog.materials) and getattr(micro, "orientations", None) is not None:
            labels = micro.labels(grid=image.grid())
            grains = {"grains": labels, "orientations": micro.orientations}

        def problem():
            return NonlinearFFTProblem(image, homog.materials, "periodic", tol=homog.tolerance,
                                       device=p["device"], **grains, **options)  # fmt: skip

    done = [0]

    def respond(path):
        c = next(iter(path["strain"]))
        ctx.progress(0.02 + 0.6 * done[0] / len(loadings), f"loading {c} of the morphology")
        done[0] += 1
        return problem().run(path)

    total = max(int(p["evaluations"]), 1)

    def report(count, error):
        ctx.progress(min(0.65 + 0.3 * count / total, 0.95), f"evaluation {count}: gap {error:.3g}")

    porous = {}
    if p["law"] == "gurson":  # the matrix of the phase, the voids of the morphology
        sample = image if not fe else micro.voxelize(shape=32)
        porosity = float(np.isin(np.asarray(sample.data), voids).mean())
        porous = {"matrix": materials[phase], "porosity": porosity}
    law = law_of(respond, law=p["law"], loadings=loadings, strain=p["strain"],
                 increments=p["increments"], cycle=bool(p["cycle"]),
                 kinematics=p["kinematics"], max_evaluations=total, callback=report,
                 **porous)  # fmt: skip
    fit = law.identification
    columns = min(len(loadings), 3)
    lines = -(-len(loadings) // columns)
    fig = Figure(figsize=(1.0 + 4.4 * columns, 3.8 * lines), layout="constrained")
    axes = fig.subplots(lines, columns, squeeze=False).ravel()
    for ax, c, ref, initial, res in zip(axes, loadings, law.responses, fit.initial_responses,
                                        fit.responses, strict=False):  # fmt: skip
        # the component loaded (the axis of a confined tension, 11 of a hydrostatic one)
        k = COMPONENTS.index(c if c in COMPONENTS else (c[-2:] if c[-1].isdigit() else "11"))
        strain = np.asarray(ref.strain)[:, k]
        ax.plot(strain, np.asarray(ref.stress)[:, k], "o", ms=3.5, mfc="none", color=SHADES[0],
                label="the morphology")  # fmt: skip
        if initial is not None:
            ax.plot(np.asarray(initial.strain)[:, k], np.asarray(initial.stress)[:, k], "--",
                    lw=1.0, alpha=0.6, color="k", label="estimated law")  # fmt: skip
        ax.plot(np.asarray(res.strain)[:, k], np.asarray(res.stress)[:, k], "-", lw=1.8,
                color=SHADES[1], label="law identified")  # fmt: skip
        ax.set_xlabel(f"E{COMPONENTS[k]}")
        ax.set_ylabel(f"S{COMPONENTS[k]}")
        if c in COMPONENTS:
            title = ("tension " if c[0] == c[1] else "shear ") + c
        else:
            title = "hydrostatic tension" if c == "hydrostatic" else f"confined tension {c[-2:]}"
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
    for ax in axes[len(loadings) :]:
        ax.set_visible(False)
    ctx.figure(fig, "macroscopic_law", "the responses of the morphology and of its law")
    ctx.table([{"parameter": k, "estimated": fit.initial[k], "identified": v}
               for k, v in fit.values.items()], "parameters", "the parameters")  # fmt: skip
    ctx.table([{"loading": c, "starting gap": g0, "gap": g} for c, g0, g in
               zip(loadings, fit.initial_gaps, fit.gaps, strict=True)], "loadings",
              "the loadings followed")  # fmt: skip
    _elasticity_tables(ctx, fit.material, "of the law identified")
    for c, res in zip(loadings, law.responses, strict=True):
        ctx.table(res.rows(), f"morphology_{c}", f"curves of the morphology under the loading {c}")
    title = f"the macroscopic law of #{source['number']} {source['title']}"
    write_zmat(fit.material, ctx.folder / "macroscopic_law.mat", title=title, digits=6)
    (ctx.folder / "material.json").write_text(json.dumps(fit.material, indent=1), "utf-8")
    label, info = behaviour_summary(fit.material)
    item = ctx.session.add(ctx.key, "behaviour",
                           f"{label} (macroscopic law of #{source['number']})",
                           material=fit.material, info=info)  # fmt: skip
    values = {"gap": fit.error, "starting gap": fit.initial_error,
              "evaluations": fit.evaluations, **fit.values}  # fmt: skip
    values.update({f"gap {c}": g for c, g in zip(loadings, fit.gaps, strict=True)})
    return {"values": values, "items": [ctx.session.public(item)]}


# -- the linear tensors of a morphology ----------------------------------------------------

TENSORS = (
    ("stiffness", "stiffness tensor (engineering constants, anisotropy)"),
    ("thermal_expansion", "thermal expansion tensor"),
    ("conductivity_tensor", "conductivity tensor"),
    ("worst_stress", "largest von Mises stress over all the macroscopic loadings"),
    ("phase_interaction", "the phases alone, their sum and the bonded composite"),
)
CRYSTALS = (
    ("none", "isotropic phases"),
    ("cubic", "a cubic crystal: C11, C12, C44"),
    ("hexagonal", "a hexagonal crystal: C11, C12, C13, C33, C44 (axis c along 3)"),
)


@tool(
    "tensors",
    "mechanics",
    "Linear tensors",
    "The apparent stiffness tensor of a morphology (its engineering constants, anisotropy "
    "indices and isotropic projection), its thermal expansion and its conductivity tensor, "
    "by FFT on its voxels, by finite elements on its conforming mesh (periodic, kinematic "
    "or static conditions), by those of its section in its plane (triangles, the structure "
    "along z: fibre composites, columnar grains; for misaligned fibres, the ply's estimates "
    "from the section turned along the segments of its fibres) or by extended finite "
    "elements (XFEM) on a regular grid that its level set cuts (periodic; no mesh to build, "
    "and the interfaces where the model puts them); crystals turned by the orientations of "
    "the grains of polycrystals; against the bounds of the phase fractions (Voigt, Reuss, "
    "Hashin-Shtrikman, Levin) and with the directional Young's modulus. With them, the largest "
    "von Mises stress of each point over all the macroscopic stresses of unit norm (its peak "
    "and quantiles over the solid, and the loading of the peak; not by XFEM).",
    [
        Field("source", "item", label="morphology", required=True),
        Field(
            "materials",
            "materials",
            of="source",
            doc="isotropic elastic constants of the phases, or voids",
        ),
        Field("tensors", "choices", ["stiffness"], choices=TENSORS),
        Field(
            "expansions",
            "floats",
            label="thermal expansions of the phases",
            doc="one per phase, in the order of the materials (the thermal expansion)",
        ),
        Field(
            "conductivities",
            "floats",
            label="conductivities of the phases",
            doc="one per phase, in the order of the materials (the conductivity tensor)",
        ),
        Field("crystal", "choice", "none", label="crystals", choices=CRYSTALS),
        Field(
            "crystal_phase",
            "int",
            label="phase of the crystals",
            when={"crystal": ["cubic", "hexagonal"]},
            doc="blank: the first phase that is not a void; its grains turned by their "
            "orientations (tessellations with crystal orientations)",
        ),
        Field(
            "constants",
            "floats",
            [1.684, 1.214, 0.754],
            label="elastic constants of the crystal",
            unit="stress",
            when={"crystal": ["cubic", "hexagonal"]},
            doc="in its axes (the default: copper, in units of 100 GPa)",
        ),
        BEHAVIOURS_FIELD,
        Field(
            "method",
            "choice",
            "fe",
            choices=(
                ("fe", "finite elements on the conforming mesh of its geometry"),
                (
                    "plane",
                    "finite elements of its section in its plane (triangles; the structure "
                    "along z, in generalized plane strain)",
                ),
                ("fft", "FFT on its voxels (periodic)"),
                (
                    "xfem",
                    "extended finite elements (XFEM) on a grid cut by its level set (periodic, "
                    "two phases)",
                ),
            ),
        ),
        Field("voxels", "int", 32, label="voxels per edge", when={"method": "fft"}),
        Field(
            "cells",
            "int",
            16,
            label="cells per edge",
            when={"method": "xfem"},
            doc="of the grid of the extended finite elements, along the longest edge (4 to 48)",
        ),
        Field(
            "element_size",
            "float",
            unit="length",
            when={"method": ["fe", "plane"]},
            doc="largest edge of the elements (blank: 1/8 of the edge of the domain, 1/16 of "
            "that of its section)",
        ),
        Field(
            "z",
            "float",
            label="height of the section",
            unit="length",
            when={"method": "plane"},
            doc="of the plane of the section (blank: the middle of the domain)",
        ),
        Field(
            "order",
            "choice",
            "2",
            label="elements",
            when={"method": ["fe", "plane"]},
            choices=(
                (
                    "2",
                    "quadratic: 10-node tetrahedra, 6-node triangles (curved along the "
                    "interfaces; accurate)",
                ),
                ("1", "linear: 4-node tetrahedra, 3-node triangles (fast; stiff)"),
            ),
        ),
        Field(
            "bc",
            "choice",
            "periodic",
            label="boundary conditions",
            when={"method": ["fe", "plane"]},
            choices=(
                ("periodic", "periodic"),
                ("kubc", "kinematic (KUBC)"),
                ("subc", "static (SUBC)"),
            ),
        ),
        Field(
            "interface",
            "choice",
            "bonded",
            label="interfaces of the phases",
            when={"method": "fe"},
            choices=(
                ("bonded", "bonded"),
                ("springs", "tied by springs, sliding, or with a contact resistance"),
            ),
        ),
        Field(
            "interface_normal",
            "float",
            label="normal stiffness",
            unit="stress per length",
            when={"method": "fe", "interface": "springs"},
            doc="of the interfaces, per area (blank: no opening); that of a soft layer, its "
            "modulus over its thickness",
        ),
        Field(
            "interface_tangential",
            "float",
            label="tangential stiffness",
            unit="stress per length",
            when={"method": "fe", "interface": "springs"},
            doc="per area (blank: no slip; 0: the phases slide without friction)",
        ),
        Field(
            "interface_resistance",
            "float",
            0.0,
            label="contact resistance",
            unit="length per conductivity",
            when={"method": "fe", "interface": "springs"},
            doc="to the heat that goes through the interfaces (0: none)",
        ),
    ],
    order=6,
    menu="Linear elasticity",
)
def linear_tensors(p: dict, ctx) -> dict:
    from morphogen.analysis.basic import phase_fractions
    from morphogen.config import MeshSpec
    from morphogen.homogenization import bounds, homogenize
    from morphogen.homogenization.materials import any_oriented, materials_from_config

    source = p["source"]
    micro = source["micro"]
    wanted = list(p["tensors"] or [])
    if not wanted:
        raise ValueError("tensors: at least one")
    elastic = _elastic(source, p.get("materials"))
    configs: dict = {}
    for name, given in (
        ("expansions", p.get("expansions")),
        ("conductivities", p.get("conductivities")),
    ):
        if given and len(given) != len(elastic):
            raise ValueError(f"{name} of the phases: one per phase ({len(elastic)})")
    # the materials of the library of the editor give theirs (morphogen.library)
    library = {key: all(m == "void" or key in m for m in elastic.values())
               for key in ("expansion", "conductivity")}  # fmt: skip
    if "thermal_expansion" in wanted and not (p.get("expansions") or library["expansion"]):
        raise ValueError("thermal expansions of the phases: one per phase (the thermal expansion)")
    if "worst_stress" in wanted and p["method"] == "xfem":
        raise ValueError("the largest stresses: by finite elements or FFT, not by XFEM")
    if "phase_interaction" in wanted and p["method"] not in ("fe", "fft"):
        raise ValueError("the phases alone: by finite elements or FFT")
    if "conductivity_tensor" in wanted and not (p.get("conductivities") or library["conductivity"]):
        raise ValueError("conductivities of the phases: one per phase (the conductivity tensor)")
    crystal = p["crystal"]
    phase = p.get("crystal_phase") if crystal != "none" else None
    if crystal != "none" and phase is None:
        phase = next((k for k, m in elastic.items() if m != "void"), None)
    if phase is not None and elastic.get(phase, "void") == "void":
        raise ValueError(f"phase of the crystals: phase {phase} is a void or no phase")
    for index, (k, m) in enumerate(elastic.items()):
        if m == "void":
            configs[k] = "void"
            continue
        spec = dict(m)
        if k == phase:
            constants = [float(c) for c in p.get("constants") or []]
            if len(constants) != (3 if crystal == "cubic" else 5):
                raise ValueError(
                    "elastic constants of the crystal: C11, C12, C44 (cubic) or C11, C12, C13, "
                    "C33, C44 (hexagonal)"
                )
            spec = {crystal: constants}
        if p.get("expansions"):
            spec["expansion"] = p["expansions"][index]
        if p.get("conductivities"):
            spec["conductivity"] = p["conductivities"][index]
        configs[k] = spec
    configs.update(_extra(p))
    materials = materials_from_config(configs)
    stage = {"fe": "conforming mesh", "plane": "mesh of the section",
             "xfem": "grid cut by the level set"}  # fmt: skip
    ctx.progress(0.05, stage.get(p["method"], "voxels"))
    extra_args: dict = {}
    if p["method"] == "xfem":
        from morphogen.homogenization import LevelSetSample

        n = p["cells"]
        if not 4 <= n <= 48:
            raise ValueError("cells per edge: from 4 to 48 for the extended finite elements")
        if micro.implicit_phases() != [0, 1]:
            raise ValueError(
                "extended finite elements: a morphology of two phases, cut by its level set; "
                "those of several phases by finite elements on their conforming mesh, or by FFT"
            )
        if not micro.domain.periodic:
            raise ValueError("extended finite elements: a periodic morphology")
        if any_oriented(materials):
            raise ValueError("extended finite elements: isotropic phases (crystals: FFT or FE)")
        sample = LevelSetSample.of(micro, n)
        bc = "periodic"
        fractions = sample.phase_fractions()
        info = {"cells": int(np.prod(sample.shape))}
    elif p["method"] == "fe":
        from morphogen.mesh.conforming import conforming_mesh

        edge = float(np.max(micro.domain.lengths))
        size = p["element_size"] or edge / 8
        if not edge / 200 <= size <= edge:
            raise ValueError(f"element size: between {edge / 200:g} and {edge:g}")
        voids = {int(k) for k, m in materials.items() if m.void}  # the solid phase is meshed
        sample = conforming_mesh(micro, **MeshSpec(size=size, order=int(p["order"])).kwargs(voids))
        bc = p["bc"]
        fractions = sample.phase_fractions()
        absent = [k for k in materials if k not in fractions]
        if len(absent) == 1:  # the pores, left out of the mesh
            fractions[absent[0]] = max(0.0, 1.0 - sum(fractions.values()))
        info = {"elements": sample.n_elements, "nodes": sample.n_nodes}
        if p.get("interface") == "springs":
            from morphogen.homogenization.interfaces import INTERFACE_KEYS

            law = {key: p.get(f"interface_{key}") for key in INTERFACE_KEYS}
            extra_args["interfaces"] = {k: v for k, v in law.items() if v is not None}
    elif p["method"] == "plane":
        from morphogen.mesh.triangles import plane_mesh

        if any_oriented(materials):
            raise ValueError("the section in its plane: isotropic phases (crystals: FE or FFT)")
        edge = float(np.max(micro.domain.lengths[:2]))
        size = p["element_size"] or edge / 16
        if not edge / 400 <= size <= edge:
            raise ValueError(f"element size: between {edge / 400:g} and {edge:g}")
        voids = {int(k) for k, m in materials.items() if m.void}
        options = MeshSpec(size=size, order=int(p["order"])).plane_kwargs(voids)
        if p.get("z") is not None:
            options["z"] = float(p["z"])
        sample = plane_mesh(micro, **options)
        bc = p["bc"]
        fractions = sample.phase_fractions()
        absent = [k for k in materials if k not in fractions]
        if len(absent) == 1:  # the pores, left out of the mesh
            fractions[absent[0]] = max(0.0, 1.0 - sum(fractions.values()))
        info = {"triangles": sample.n_elements, "nodes": sample.n_nodes}
        extra_args = {"plane": "generalized"}
        from morphogen.viz.figures import mesh_figure

        title = f"the section, {sample.metadata.get('mesher', 'triangles')}"
        ctx.figure(mesh_figure(sample, title=title), "section", "the mesh of the section")
    else:
        n = p["voxels"]
        if not 4 <= n <= 256:
            raise ValueError("voxels per edge: from 4 to 256")
        sample = micro.voxelize(shape=n)
        bc = "periodic"
        fractions = phase_fractions(sample)
        if any_oriented(materials) and getattr(micro, "orientations", None) is not None:
            extra_args = {
                "grains": micro.labels(grid=sample.grid()),
                "orientations": micro.orientations,
            }
        info = {"voxels": int(np.prod(sample.shape))}
    ctx.progress(0.2, "solving")
    results = homogenize(sample, materials, bcs=[bc], properties=wanted, **extra_args)
    values: dict = dict(info)
    for name in wanted:
        res = results[f"{name}.{bc}"]
        tensor = np.asarray(res["loading" if name == "worst_stress" else "tensor"])
        if name == "stiffness":  # with its compliance S = C⁻¹, in the same notation
            elastic_tables(ctx, tensor, f"({bc})")
        elif name == "phase_interaction":  # the Young's moduli along the axes
            rows = [{"axis": axis,
                     **{f"phase {q} alone": res[f"E{i}_{q}"] for q in res["alone"]},
                     "sum": res[f"E{i}_sum"], "bonded": res[f"E{i}"],
                     "gain (%)": res[f"E{i}_gain"]} for i, axis in enumerate("xyz", 1)]  # fmt: skip
            ctx.table(rows, name, f"Young's moduli of the phases alone and together ({bc})")
        else:
            labels = ("1", "2", "3")
            rows = [
                {"": a, **{b: float(tensor[i, j]) for j, b in enumerate(labels)}}
                for i, a in enumerate(labels)
            ]
            title = f"{name.replace('_', ' ')} ({bc})"
            if name == "worst_stress":
                title = f"macroscopic stress of unit norm that gives the largest stress ({bc})"
            ctx.table(rows, name, title)
        values.update({f"{name}.{k}": v for k, v in res.items() if isinstance(v, float)})
        if name == "stiffness":
            ctx.figure(_young_figure(tensor), "young_modulus", "directional Young's modulus")
    if p["method"] == "plane":
        values.update(_misaligned_ply(ctx, micro, results, wanted, bc))
    limits = bounds({k: v for k, v in fractions.items() if k in materials}, materials)
    rows = [{"property": prop, **values_} for prop, values_ in limits.items()]
    if rows:
        ctx.table(rows, "bounds", "bounds of the phase fractions")
    values.update({f"fraction_{k}": float(v) for k, v in sorted(fractions.items())})
    return {"values": values}


def _misaligned_ply(ctx, micro, results, wanted, bc) -> dict:
    """The tensors of a ply of misaligned fibres from those of its section (the fibres of a
    union of segments, some not along z): the bounds of Voigt and Reuss and the layers of
    :mod:`morphogen.homogenization.unidirectional`, their axial values in a table and the
    values; nothing for another structure."""
    from morphogen.homogenization.postprocess import engineering_constants
    from morphogen.homogenization.unidirectional import (
        fibre_directions,
        misaligned_conductivity,
        misaligned_expansion,
        misaligned_stiffness,
    )

    try:
        directions, volumes = fibre_directions(micro)
    except ValueError:
        return {}
    if np.all(np.abs(directions[:, 2]) >= 1.0 - 1e-12):
        return {}  # (straight fibres along z: the section is the ply)
    angle = float(np.degrees(np.sqrt(np.average(np.arccos(np.clip(directions[:, 2], -1.0, 1.0))
                                                ** 2, weights=volumes))))  # fmt: skip
    averages: dict = {}
    section = f"stiffness.{bc}"
    if "stiffness" in wanted:
        tensors = misaligned_stiffness(results[section]["tensor"], directions, volumes)
        averages["E3"] = {k: engineering_constants(c)["E3"] for k, c in tensors.items()}
        averages["E3"]["section"] = float(results[section]["E3"])
    if "conductivity_tensor" in wanted:
        tensor = results[f"conductivity_tensor.{bc}"]["tensor"]
        found = misaligned_conductivity(tensor, directions, volumes)
        averages["K33"] = {k: float(c[2, 2]) for k, c in found.items()}
        averages["K33"]["section"] = float(np.asarray(tensor)[2, 2])
    if "thermal_expansion" in wanted and "stiffness" in wanted:
        expansion = results[f"thermal_expansion.{bc}"]["tensor"]
        found = misaligned_expansion(results[section]["tensor"], expansion, directions, volumes)
        averages["A33"] = {k: float(c[2, 2]) for k, c in found.items()}
        averages["A33"]["section"] = float(np.asarray(expansion)[2, 2])
    if not averages:
        return {}
    names = {"section": "the section (straight fibres)", "voigt": "Voigt (a uniform strain)",
             "layers": "layers normal to z", "reuss": "Reuss (a uniform stress)"}  # fmt: skip
    rows = [{"": names[k], **{q: v[k] for q, v in averages.items()}} for k in names]
    ctx.table(rows, "misaligned_ply", f"the misaligned ply ({angle:.2f} degrees RMS), along "
              "the fibres")  # fmt: skip
    out = {"misalignment (degrees)": angle}
    for q, v in averages.items():
        out.update({f"ply.{q}.{k}": float(x) for k, x in v.items() if k != "section"})
    return out


# -- the stiffness of periodic plates -------------------------------------------------------


#: The densities of the phases and the transverse shear of the plate, as the tool of its
#: stiffness asks for them (the other tools of plates give them their own defaults and docs)
_PLATE_DENSITIES = Field(
    "densities",
    "floats",
    label="densities of the phases",
    doc="one per phase (blank: none), in kg/m³: the mass of the plate per unit area and "
    "its rotary inertia, and with them the sound that the plate lets through as a "
    "panel between two rooms (its transmission loss and its weighted sound reduction "
    "index Rw)",
)
_PLATE_SHEAR = Field(
    "shear",
    "bool",
    False,
    label="transverse shear",
    doc="the shear stiffness of Reissner and Mindlin (Q = F gamma) by the theory of the "
    "gradient of the bending moment of Lebée and Sab: the stresses of the moments that "
    "vary along the plate balanced on its cell (six more solutions), and the share of "
    "the warping that the shear forces leave out",
)


#: The fields that the tools of periodic plates share: the morphology, the materials of
#: its phases and their expansions and swellings, and the cell of the plate and its mesh
_PLATE_SOURCE = [
    Field("source", "item", label="morphology", required=True),
    Field(
        "materials",
        "materials",
        of="source",
        doc="isotropic elastic constants of the phases, or voids",
    ),
    Field(
        "expansions",
        "floats",
        label="thermal expansions of the phases",
        doc="one per phase, in the order of the materials (blank: none)",
    ),
    Field(
        "swellings",
        "floats",
        label="swellings of the phases",
        doc="the strains of a unit content of an absorbed species (moisture), one per phase "
        "(blank: none): the curvatures of hygromorphs",
    ),
]
_PLATE_CELL = [
    Field(
        "cell",
        "choice",
        "stacked",
        label="cell of the plate",
        choices=(
            ("stacked", "skins stacked over its section, the core with its phases"),
            ("space", "the morphology meshed in space: the cell of a plate of its height"),
        ),
    ),
    Field(
        "skins",
        "floats",
        [0.05, 0.05],
        label="thicknesses of the skins",
        unit="length",
        when={"cell": "stacked"},
        doc="the lower and the upper skin (0: none)",
    ),
    Field(
        "skin_phase",
        "int",
        label="phase of the skins",
        when={"cell": "stacked"},
        doc="blank: the first phase that is not a void",
    ),
    Field(
        "core",
        "float",
        label="height of the core",
        unit="length",
        when={"cell": "stacked"},
        doc="blank: the height of the domain",
    ),
    Field(
        "divisions",
        "int",
        2,
        label="layers of elements across the core",
        when={"cell": "stacked"},
    ),
    Field(
        "z",
        "float",
        label="height of the section",
        unit="length",
        when={"cell": "stacked"},
        doc="of the plane of the section (blank: the middle of the domain)",
    ),
    Field(
        "element_size",
        "float",
        unit="length",
        doc="largest edge of the elements (blank: 1/16 of the edge of the section, 1/8 of "
        "that of the domain in space)",
    ),
    Field(
        "order",
        "choice",
        "2",
        label="elements",
        choices=(
            ("2", "quadratic: 10-node tetrahedra (exact for layers)"),
            ("1", "linear: 4-node tetrahedra (fast; stiff in bending)"),
        ),
    ),
]
#: The units of the frequencies and of the deflections of the tools of plates
_PLATE_UNITS = [
    Field(
        "modulus_unit",
        "choice",
        "GPa",
        label="unit of the moduli",
        choices=(("GPa", "gigapascal"), ("MPa", "megapascal"), ("Pa", "pascal")),
        doc="for the sound transmission of the panel (SI units)",
    ),
    Field(
        "length_unit",
        "choice",
        "mm",
        label="unit of length of the morphology",
        choices=(("mm", "millimetre"), ("um", "micrometre"), ("m", "metre")),
        doc="for the acoustics of the panel (air at 20 °C, in SI units)",
    ),
]


@tool(
    "plate",
    "mechanics",
    "Plate stiffness",
    "The stiffness of a plate periodic in its plane, of Kirchhoff and Love: its membrane, "
    "coupling and bending matrices A, B and D, and its membrane and bending moduli, from the "
    "finite elements of its cell through its thickness, periodic along its plane, its faces "
    "free — skins stacked over the section of the morphology, the core with the phases of "
    "the section (a sandwich over a honeycomb, rods or fibres along z), or the morphology "
    "meshed in space as the cell of a plate of its height (a lattice cut by the faces of its "
    "plate). With the thermal expansions or the swellings of its phases, the strains and "
    "curvatures of the free plate under a change of temperature or a unit content of an "
    "absorbed species (bimetals, laminates that warp, hygromorphs); its transverse shear "
    "stiffness, by the gradient of the bending moment (thick plates, sandwich panels), and "
    "the plate as the section of the shells of a structure in Abaqus (section.inp); with "
    "their conductivities, its conductance in its plane and across it (thermal vias, "
    "insulating panels) and, with their expansions, its bowing under a difference of "
    "temperature between its faces; with holes through it, its permeance (sieves, filters, "
    "perforated panels).",
    [
        *_PLATE_SOURCE,
        Field(
            "conductivities",
            "floats",
            label="conductivities of the phases",
            doc="one per phase (blank: none): the conductance of the plate in its plane (its "
            "faces insulated) and across it (its faces at given temperatures); with the "
            "thermal expansions, its bowing under a difference of temperature between its "
            "faces",
        ),
        _PLATE_DENSITIES,
        BEHAVIOURS_FIELD,
        *_PLATE_CELL,
        _PLATE_SHEAR,
        *_PLATE_UNITS,
        Field(
            "loss_factor",
            "float",
            0.01,
            label="loss factor of the panel",
            doc="the damping of its bending and of its shear, for its sound transmission",
        ),
        Field(
            "permeance",
            "bool",
            False,
            label="permeance and inertance of the holes",
            when={"cell": "stacked"},
            doc="the flux of a fluid through the holes of the plate (its void phases, through "
            "the core: no skins) for a unit drop of pressure across it and a unit viscosity, "
            "from the flow through the plate between layers of fluid; and the mass of the fluid "
            "that sound drives through them over its density, from their potential flow",
        ),
        Field(
            "cavity",
            "float",
            label="depth of a cavity of air behind",
            unit="length",
            when={"permeance": True},
            doc="the plate a perforated panel over a cavity of air on a rigid wall: its "
            "absorption across the band (blank: none)",
        ),
    ],
    order=7,
    menu="Periodic plates",
    groups=(
        ("Morphology and materials", "source"),
        ("Cell of the plate", "cell"),
        ("Shear, sound and flow", "shear"),
    ),
)
def plate(p: dict, ctx) -> dict:
    from morphogen.homogenization.plates import PlateProblem, plate_entries, plate_stiffness

    cell, materials, values, faces = _plate_setup(p, ctx)
    conductivities, expansions = p.get("conductivities") or [], p.get("expansions") or []
    # the conductivities and expansions of the form, or of the materials of the library
    solid = [m for m in materials.values() if not m.void]
    conducts = bool(conductivities) or (bool(solid) and all(m.thermal for m in solid))
    expands = bool(expansions and any(expansions)) or any(m.expands for m in solid)
    ctx.progress(0.3, "solving")
    solved = PlateProblem(cell, materials)  # (its solutions shared with the bowing)
    result = plate_stiffness(cell, materials, shear=bool(p.get("shear")), problem=solved)
    labels = ("1", "2", "6")
    titles = {"A": "A: the membrane forces of the membrane strains",
              "B": "B: the membrane forces of the curvatures (the moments of the membrane "
                   "strains: its transpose)",
              "D": "D: the bending moments of the curvatures"}  # fmt: skip
    for key, title in titles.items():
        m = np.asarray(result[key], dtype=float)
        rows = [{"": a, **{b: float(m[i, j]) for j, b in enumerate(labels)}}
                for i, a in enumerate(labels)]  # fmt: skip
        ctx.table(rows, key, title)
    rows = [{"": part, **{k: float(v) for k, v in result[part].items()}}
            for part in ("membrane", "bending")]  # fmt: skip
    ctx.table(rows, "moduli", "the moduli of the homogeneous plates of the same compliances")
    if "thermal_strains" in result:
        rows = [{"": name, **{c: float(v) for c, v in zip(labels, result[key], strict=True)}}
                for name, key in (("membrane strains", "thermal_strains"),
                                  ("curvatures", "thermal_curvatures"))]  # fmt: skip
        ctx.table(rows, "free_plate", "the free plate per unit change of temperature "
                  "(engineering shears 6)")  # fmt: skip
    if "swelling_strains" in result:
        rows = [{"": name, **{c: float(v) for c, v in zip(labels, result[key], strict=True)}}
                for name, key in (("membrane strains", "swelling_strains"),
                                  ("curvatures", "swelling_curvatures"))]  # fmt: skip
        ctx.table(rows, "free_plate_swelling", "the free plate per unit content of the absorbed "
                  "species (engineering shears 6)")  # fmt: skip
    values.update(plate_entries(result))
    if "mass" in result:
        values.update(_sound(ctx, result, p.get("length_unit"), p.get("modulus_unit"),
                             float(p.get("loss_factor") or 0.0), faces))  # fmt: skip
    from morphogen.io.shells import write_abaqus_section

    # the plate as the section of the shells of a structure, to download
    write_abaqus_section(ctx.path("section.inp"), result,
                         comment="the plate of the tool Plate stiffness of morphoGen")  # fmt: skip
    if "shear_stiffness" in result:
        from morphogen.homogenization.plates import shear_entries

        shear = np.asarray(result["shear_stiffness"], dtype=float)
        rows = [{"": a, **{b: float(shear[i, j]) for j, b in enumerate(("1", "2"))}}
                for i, a in enumerate(("1", "2"))]  # fmt: skip
        ctx.table(rows, "shear", "F: the shear forces of the shear strains (Reissner and "
                  "Mindlin, Q = F gamma)")  # fmt: skip
        rows = [{**{k: float(v) for k, v in result["shear_moduli"].items()},
                 "warping": float(result["warping"])}]  # fmt: skip
        ctx.table(rows, "shear_moduli", "the shear moduli of the homogeneous plate of the same "
                  "shear stiffness (F = 5/6 G h), and the share of the warping in the "
                  "compliance of the bending gradient")  # fmt: skip
        values.update({f"shear.{k}": v for k, v in shear_entries(result).items()})
    if conducts:
        from morphogen.homogenization.plates import conductance_entries, plate_conductance

        ctx.progress(0.8, "conduction")
        conduction = plate_conductance(cell, materials)
        sheet = np.asarray(conduction["sheet"])
        rows = [{"": a, **{b: float(sheet[i, j]) for j, b in enumerate(("1", "2"))}}
                for i, a in enumerate(("1", "2"))]  # fmt: skip
        ctx.table(rows, "sheet_conductance", "the sheet conductance of the plate in its plane "
                  "(its faces insulated: conductivity times length)")  # fmt: skip
        rows = [{"G: conductance per unit area": float(conduction["across"]),
                 "k33 = G h": float(conduction["conductivity_across"]),
                 "R = 1 / G": float(conduction["resistance"])}]  # fmt: skip
        ctx.table(rows, "conductance_across", "the conductance of the plate across it (its "
                  "faces at given temperatures)")  # fmt: skip
        values.update({f"conduction.{k}": v for k, v in conductance_entries(conduction).items()})
        if expands:
            from morphogen.homogenization.plates import bowing_entries, plate_bowing

            ctx.progress(0.85, "bowing")
            bow = plate_bowing(cell, materials, problem=solved)
            rows = [{"": name, **{c: float(v) for c, v in zip(labels, bow[key], strict=True)}}
                    for name, key in (("membrane strains", "strains"),
                                      ("curvatures", "curvatures"))]  # fmt: skip
            ctx.table(rows, "bowing", "the free plate per unit difference of temperature "
                      "between its faces, their mean unchanged, the upper one the warmer "
                      "(engineering shears 6)")  # fmt: skip
            values.update({f"bowing.{k}": v for k, v in bowing_entries(bow).items()})
    if p.get("permeance") and p["cell"] == "stacked":
        from morphogen.homogenization.plates import permeance_entries, plate_permeance

        ctx.progress(0.9, "flow through the holes")
        flow = plate_permeance(cell, materials)
        rows = [{"P: flux per unit area and drop of pressure": float(flow["permeance"]),
                 "R = 1 / P": float(flow["resistance"]),
                 "open area": float(flow["open_area"])}]  # fmt: skip
        ctx.table(rows, "permeance", "the permeance of the plate (a unit viscosity: divide by "
                  "that of the fluid)")  # fmt: skip
        values.update({f"permeance.{k}": v for k, v in permeance_entries(flow).items()})
        from morphogen.homogenization.plates import inertance_entries, plate_inertance

        ideal = plate_inertance(cell, materials)
        rows = [{"l: length (mass per unit area over density)": float(ideal["length"]),
                 "tortuosity": float(ideal["tortuosity"]),
                 "end correction": float(ideal["end_correction"])}]  # fmt: skip
        ctx.table(rows, "inertance", "the inertance of the holes (their potential flow: the "
                  "mass that sound drives through them)")  # fmt: skip
        values.update({f"inertance.{k}": v for k, v in inertance_entries(ideal).items()})
        if p.get("cavity") is not None:
            values.update(_panel(ctx, flow, ideal, float(p["cavity"]), p.get("length_unit")))
    return {"values": values}


def _plate_setup(p: dict, ctx):
    """The materials of the phases of a plate and the mesh of its cell, from the fields that
    the tools of plates share (:data:`_PLATE_SOURCE`, :data:`_PLATE_CELL`, the
    conductivities and the densities where a tool has them): the cell, its materials, the
    values of its mesh and the bending stiffness of its skins about their own middles
    (thick faces; None without skins)."""
    from morphogen.config import MeshSpec
    from morphogen.homogenization.materials import materials_from_config
    from morphogen.homogenization.plates import plate_cell

    source = p["source"]
    micro = source["micro"]
    elastic = _elastic(source, p.get("materials"))
    expansions, swellings = p.get("expansions") or [], p.get("swellings") or []
    conductivities, densities = p.get("conductivities") or [], p.get("densities") or []
    for name, given in (("thermal expansions", expansions), ("swellings", swellings),
                        ("conductivities", conductivities), ("densities", densities)):  # fmt: skip
        if given and len(given) != len(elastic):
            raise ValueError(f"{name} of the phases: one per phase ({len(elastic)})")
    configs: dict = {}
    for index, (k, m) in enumerate(elastic.items()):
        spec = "void" if m == "void" else dict(m)
        if spec != "void":
            if expansions:
                spec["expansion"] = expansions[index]
            if swellings and swellings[index]:
                spec["swelling"] = swellings[index]
            if conductivities:
                spec["conductivity"] = conductivities[index]
            if densities:
                spec["density"] = densities[index]
        configs[k] = spec
    configs.update(_extra(p))
    materials = materials_from_config(configs)
    order = int(p["order"])
    values: dict = {}
    faces = None  # the bending of the skins about their own middles (thick faces)
    if p["cell"] == "stacked":
        from morphogen.mesh.triangles import plane_mesh
        from morphogen.viz.figures import mesh_figure

        edge = float(np.max(micro.domain.lengths[:2]))
        size = p.get("element_size") or edge / 16
        if not edge / 400 <= size <= edge:
            raise ValueError(f"element size: between {edge / 400:g} and {edge:g}")
        skins = [float(t) for t in (p.get("skins") or [0.0, 0.0])]
        if len(skins) != 2 or min(skins) < 0.0:
            raise ValueError("thicknesses of the skins: the lower and the upper one, 0 or more")
        phase = p.get("skin_phase")
        if phase is None:
            phase = next((k for k, m in materials.items() if not m.void), None)
        if phase is None or phase not in materials or materials[phase].void:
            raise ValueError("phase of the skins: a phase of the morphology that is not a void")
        skin = materials[phase]
        if skin.young is not None and skin.poisson is not None and max(skins) > 0.0:
            faces = sum(skin.young * t**3 / (12.0 * (1.0 - skin.poisson**2)) for t in skins)
        core = float(p.get("core") or micro.domain.lengths[2])
        divisions = int(p.get("divisions") or 2)
        if not core > 0.0 or not 1 <= divisions <= 16:
            raise ValueError("the core: a positive height, from 1 to 16 layers of elements")
        options = MeshSpec(size=size, order=order).plane_kwargs(set())  # (the skins cover all)
        if p.get("z") is not None:
            options["z"] = float(p["z"])
        ctx.progress(0.05, "mesh of the section")
        section = plane_mesh(micro, **options)
        title = f"the section, {section.metadata.get('mesher', 'triangles')}"
        ctx.figure(mesh_figure(section, title=title), "section", "the mesh of the section")
        z0 = float(micro.domain.lower[2])
        heights, phases = [z0], []
        if skins[0] > 0.0:
            heights.append(z0 + skins[0])
            phases.append(int(phase))
        base = heights[-1]
        heights += [base + core * (k + 1) / divisions for k in range(divisions)]
        phases += [None] * divisions
        if skins[1] > 0.0:
            heights.append(heights[-1] + skins[1])
            phases.append(int(phase))
        cell = plate_cell(section, heights, phases)
        values["triangles"] = section.n_elements
    else:
        from morphogen.mesh.conforming import conforming_mesh

        edge = float(np.max(micro.domain.lengths))
        size = p.get("element_size") or edge / 8
        if not edge / 200 <= size <= edge:
            raise ValueError(f"element size: between {edge / 200:g} and {edge:g}")
        voids = {int(k) for k, m in materials.items() if m.void}  # the solid phase is meshed
        ctx.progress(0.05, "conforming mesh")
        cell = conforming_mesh(micro, **MeshSpec(size=size, order=order).kwargs(voids))
    values.update({"elements": cell.n_elements, "nodes": cell.n_nodes})
    return cell, materials, values, faces


@tool(
    "plate_waves",
    "mechanics",
    "Plate waves",
    "The guided waves of a plate periodic in its plane along Γ–X–M–Γ: the Bloch waves of "
    "its cell through its thickness, its faces free (the band gaps of plates with holes, "
    "inclusions or pillars: phononic plates, trampoline metamaterials), with those of the "
    "homogenized plate dotted, in hertz; prestressed by membrane forces, or held in its "
    "plane and heated or swollen, its flexural waves soften under compression. A "
    "factorization of the cell per wave vector: minutes for cells of tens of thousands of "
    "nodes (larger elements for a first look).",
    [
        *_PLATE_SOURCE,
        replace(
            _PLATE_DENSITIES,
            required=True,
            doc="one per phase, in kg/m³: the mass of the plate per unit area and its rotary "
            "inertia (needed)",
        ),
        BEHAVIOURS_FIELD,
        *_PLATE_CELL,
        replace(
            _PLATE_SHEAR,
            default=True,
            doc="the waves of the homogenized plate, dotted, with its transverse shear "
            "(Reissner and Mindlin) or without (Kirchhoff and Love)",
        ),
        *[
            replace(f, doc="for the frequencies of the waves in hertz (SI units)")
            for f in _PLATE_UNITS
        ],
        Field("wave_bands", "int", 8, label="bands"),
        Field(
            "wave_points",
            "int",
            4,
            label="wave vectors per segment",
        ),
        Field(
            "prestress",
            "bool",
            False,
            label="prestressed plate",
            doc="the plate under membrane forces, or held in its plane and heated or swollen: "
            "compressed, its flexural waves soften, to vanish at the load factor of its "
            "buckling (the tool Plate buckling and strength); stretched, they stiffen",
        ),
        Field(
            "prestress_held",
            "choice",
            "free",
            choices=(
                ("free", "free: under the membrane forces below"),
                ("plane", "held in its plane (between edges that do not move)"),
                ("flat", "held flat (its curvatures zero too)"),
            ),
            label="the plate",
            when={"prestress": True},
            doc="held, its membrane strains are zero: its membrane forces are those that the "
            "changes of temperature and of content give it",
        ),
        Field(
            "prestress_forces",
            "floats",
            [-0.1, 0.0, 0.0],
            label="membrane forces N11, N22, N12",
            when={"prestress": True, "prestress_held": "free"},
            doc="per unit length, in the unit of the moduli times that of the lengths (GPa mm: "
            "MN/m), negative in compression",
        ),
        Field(
            "prestress_temperature",
            "float",
            0.0,
            label="change of temperature",
            when={"prestress": True},
            doc="with the thermal expansions of the phases",
        ),
        Field(
            "prestress_content",
            "float",
            0.0,
            label="change of content",
            when={"prestress": True},
            doc="with the swellings of the phases: an absorbed species (moisture, a solvent)",
        ),
    ],
    order=8,
    menu="Periodic plates",
    groups=(
        ("Morphology and materials", "source"),
        ("Cell of the plate", "cell"),
        ("Waves", "shear"),
        ("Prestress", "prestress", True),
    ),
)
def plate_waves(p: dict, ctx) -> dict:
    from morphogen.homogenization.plates import plate_stiffness

    cell, materials, values, _ = _plate_setup(p, ctx)
    ctx.progress(0.3, "the homogenized plate")
    result = plate_stiffness(cell, materials, shear=bool(p.get("shear")))
    if "mass" not in result:
        raise ValueError("Bloch waves of the plate: the densities of its phases")
    prestress = None
    if p.get("prestress"):
        held = p.get("prestress_held") or "free"
        changes = {key: float(p.get(f"prestress_{key}") or 0.0) or None
                   for key in ("temperature", "content")}  # fmt: skip
        if held != "free" and not any(changes.values()):
            raise ValueError("prestressed plate: held in its plane, it is loaded by a change of "
                             "temperature or of content")  # fmt: skip
        forces = [float(f) for f in (p.get("prestress_forces") or [0.0, 0.0, 0.0])]
        prestress = {"resultants": [0.0, 0.0, 0.0] if held != "free" else forces,
                     "held": None if held == "free" else held, **changes}  # fmt: skip
    values.update(_waves(ctx, cell, materials, result, p.get("length_unit"),
                         p.get("modulus_unit"), int(p.get("wave_bands") or 8),
                         int(p.get("wave_points") or 4), prestress))  # fmt: skip
    return {"values": values}


@tool(
    "plate_stability",
    "mechanics",
    "Plate buckling and strength",
    "The stability and the strength of a plate periodic in its plane: its local buckling "
    "under membrane forces, or held in its plane and heated or swollen (the Bloch modes of "
    "its cell: the wrinkling and the dimpling of the faces of sandwich panels, the buckling "
    "of walls), its elastic limits (the first yield of its phases under each resultant) and "
    "its collapse (its phases perfectly plastic: its limit loads and its plastic reserve), "
    "and a rectangular panel of its homogenized plate, its edges simply supported, clamped "
    "or free: its buckling, its natural frequencies, its deflection and, with the collapse "
    "of the plate, its collapse by yield lines.",
    [
        *_PLATE_SOURCE,
        replace(
            _PLATE_DENSITIES,
            doc="one per phase (blank: none), in kg/m³: the natural frequencies of the panel",
        ),
        BEHAVIOURS_FIELD,
        *_PLATE_CELL,
        replace(
            _PLATE_SHEAR,
            default=True,
            doc="the global buckling of the homogenized plate and its panel with its "
            "transverse shear (Reissner and Mindlin: the shear crimping of sandwich panels), "
            "or without (Kirchhoff and Love); the elastic limits under the shear forces too",
        ),
        *[
            replace(
                f, doc="for the frequencies of the panel in hertz and its deflection (SI units)"
            )
            for f in _PLATE_UNITS
        ],
        Field(
            "buckling",
            "bool",
            False,
            label="local buckling of the plate",
            doc="its linear buckling under the membrane forces below, or held in its plane "
            "under a change of temperature or of content: the load factors of the Bloch modes "
            "of its cell along Γ–X–M–Γ (the wrinkling and the dimpling of faces, the buckling "
            "of walls), with the global buckling of the homogenized plate dotted (with the "
            "transverse shear: Allen's sandwich); a factorization of the cell per wave vector",
        ),
        Field(
            "buckling_held",
            "choice",
            "free",
            choices=(
                ("free", "free: under the membrane forces below"),
                ("plane", "held in its plane (between edges that do not move)"),
                ("flat", "held flat (its curvatures zero too)"),
            ),
            label="the plate",
            when={"buckling": True},
            doc="held, its membrane strains are zero: its membrane forces are those that the "
            "changes of temperature and of content give it (the thermal buckling of a panel "
            "between fixed edges)",
        ),
        Field(
            "buckling_forces",
            "floats",
            [-1.0, 0.0, 0.0],
            label="membrane forces N11, N22, N12",
            when={"buckling": True, "buckling_held": "free"},
            doc="per unit length, in the unit of the moduli times that of the lengths (GPa mm: "
            "MN/m), negative in compression: the load that the factors multiply",
        ),
        Field(
            "buckling_temperature",
            "float",
            0.0,
            label="change of temperature",
            when={"buckling": True},
            doc="with the thermal expansions of the phases: the load factors multiply it with "
            "the forces (alone, the critical changes of temperature over it); the stresses "
            "of the mismatch of the expansions of the phases load the cell too",
        ),
        Field(
            "buckling_content",
            "float",
            0.0,
            label="change of content",
            when={"buckling": True},
            doc="with the swellings of the phases: an absorbed species (moisture, a solvent)",
        ),
        Field("buckling_modes", "int", 3, label="modes", when={"buckling": True}),
        Field(
            "buckling_points",
            "int",
            4,
            label="wave vectors per segment",
            when={"buckling": True},
        ),
        Field(
            "strength",
            "bool",
            False,
            label="elastic limits of the plate",
            doc="the first yield of the plate under each resultant alone (membrane forces, "
            "moments and, with the transverse shear, shear forces) and its elastic domain in "
            "the planes of two of them, from the stresses of its cell and the yield stresses "
            "of its phases: the faces of a sandwich in bending, the walls of its core in shear",
        ),
        Field(
            "yield_stresses",
            "floats",
            label="yield stresses of the phases",
            when={"strength": True},
            doc="one per phase, in the unit of the moduli (blank for a void phase: any value)",
        ),
        Field(
            "criterion",
            "choice",
            "von_mises",
            choices=(
                ("von_mises", "von Mises"),
                ("tresca", "Tresca"),
                ("rankine", "Rankine (brittle: the largest principal stress)"),
            ),
            when={"strength": True},
        ),
        Field(
            "collapse",
            "bool",
            False,
            label="collapse of the plate",
            when={"strength": True},
            doc="the limit load of each membrane force and moment alone, the phases perfectly "
            "plastic at their yield stresses (von Mises), and the plastic reserve over the "
            "first yield: a loading path of the cell each, its generalized strain doubled "
            "until the resultant no longer rises (the plastic moment of a section, the skins "
            "and the core of a sandwich fully plastic)",
        ),
        Field(
            "collapse_domain",
            "bool",
            False,
            label="domain of the limit loads (N11, M11)",
            when={"collapse": True},
            doc="the boundary of the domain of the limit loads in the plane of N11 and M11, "
            "with the elastic domain within it (twelve more loading paths)",
        ),
        Field(
            "panel",
            "bool",
            False,
            label="panel of the plate",
            doc="a rectangular panel of the homogenized plate (with the transverse shear: "
            "Reissner and Mindlin), its edges simply supported, clamped or free: its buckling "
            "under the loading of the local buckling (without it, a unit compression N11), its "
            "natural frequencies (with the densities) and its deflection under a uniform "
            "pressure",
        ),
        Field(
            "panel_size",
            "floats",
            [100.0, 100.0],
            label="edges a and b of the panel",
            when={"panel": True},
            doc="along x and y, in the unit of the morphology",
        ),
        Field(
            "panel_edges",
            "str",
            "SSSS",
            label="edges x = 0, y = 0, x = a, y = b",
            when={"panel": True},
            doc="S simply supported, C clamped, F free (CFFF: a cantilever along x)",
        ),
        Field(
            "panel_collapse",
            "bool",
            False,
            label="collapse of the panel by yield lines",
            when={"panel": True, "collapse": True},
            doc="its collapse pressure, the least of Johansen's mechanisms (rigid segments "
            "rotating about its supported edges, hinged along the clamped ones), from the "
            "plastic moments of the yield lines of the plate at eight angles (eight more "
            "loading paths of the cell, its curvature across each line alone), with circular "
            "fans of lines at the corners between supported edges (and by Johansen's roof "
            "alone)",
        ),
    ],
    order=9,
    menu="Periodic plates",
    groups=(
        ("Morphology and materials", "source"),
        ("Cell of the plate", "cell"),
        ("Homogenized plate and units", "shear"),
        ("Local buckling", "buckling"),
        ("Strength: elastic limits and collapse", "strength"),
        ("Panel of the plate", "panel"),
    ),
)
def plate_stability(p: dict, ctx) -> dict:
    from morphogen.homogenization.plates import PlateProblem, plate_stiffness

    if not (p.get("buckling") or p.get("strength") or p.get("panel")):
        raise ValueError("buckling and strength of the plate: its local buckling, its elastic "
                         "limits (and its collapse) or its panel")  # fmt: skip
    cell, materials, values, _ = _plate_setup(p, ctx)
    ctx.progress(0.3, "solving")
    lines = None  # (the yield lines of the plate, with the collapse of its panel)
    solved = PlateProblem(cell, materials)
    result = plate_stiffness(cell, materials, shear=bool(p.get("shear")), problem=solved)
    if p.get("strength"):
        values.update(
            _strength(
                ctx,
                cell,
                materials,
                solved,
                p.get("yield_stresses") or [],
                p.get("criterion") or "von_mises",
                "shear_stiffness" in result,
            )
        )
        if p.get("collapse"):
            found, lines = _collapse(ctx, cell, materials, solved, p.get("yield_stresses") or [],
                                     p.get("criterion") or "von_mises",
                                     bool(p.get("collapse_domain")),
                                     8 if p.get("panel_collapse") else None)  # fmt: skip
            values.update(found)
    if p.get("buckling"):
        held = p.get("buckling_held") or "free"
        forces = p.get("buckling_forces") or [-1.0, 0.0, 0.0]
        values.update(_buckling(ctx, cell, materials, result,
                                [0.0, 0.0, 0.0] if held != "free" else forces,
                                int(p.get("buckling_modes") or 3),
                                int(p.get("buckling_points") or 4),
                                temperature=float(p.get("buckling_temperature") or 0.0),
                                content=float(p.get("buckling_content") or 0.0),
                                held=None if held == "free" else held))  # fmt: skip
    if p.get("panel"):
        loading: dict = {"resultants": [-1.0, 0.0, 0.0]}
        if p.get("buckling"):
            held = p.get("buckling_held") or "free"
            if held == "flat":
                raise ValueError("panel of the plate: held in its plane by its edges, not flat")
            loading = {"resultants": [0.0, 0.0, 0.0] if held != "free"
                       else p.get("buckling_forces") or [-1.0, 0.0, 0.0],
                       "temperature": float(p.get("buckling_temperature") or 0.0) or None,
                       "content": float(p.get("buckling_content") or 0.0) or None,
                       "held": None if held == "free" else held}  # fmt: skip
        values.update(_plate_panel(ctx, result, p.get("panel_size") or [100.0, 100.0],
                                   p.get("panel_edges") or "SSSS", loading,
                                   p.get("length_unit"), p.get("modulus_unit"),
                                   lines=lines))  # fmt: skip
    return {"values": values}


#: The metres of the units of length of the acoustics of panels
METRES = {"mm": 1e-3, "um": 1e-6, "m": 1.0}
#: The pascals of the units of the moduli
PASCALS = {"GPa": 1e9, "MPa": 1e6, "Pa": 1.0}


def _sound(ctx, result: dict, unit, moduli, loss: float, faces=None) -> dict:
    """The plate as a panel between two rooms (:func:`~morphogen.homogenization.plates.
    transmission_parameters`, :func:`~morphogen.homogenization.acoustics.
    panel_transmission`): the table of its mass, its critical frequencies and its weighted
    sound reduction index (ISO 717-1, its losses in the bands of a third of an octave
    from 100 Hz to 3150 Hz in a diffuse field up to 78°), the figure of its transmission
    loss at normal incidence and in a diffuse field, and their values; ``faces``: the
    bending of its skins about their own middles (in the units of the moduli and lengths),
    in parallel with the rest when its shear is known."""
    from matplotlib.figure import Figure

    from morphogen.homogenization.acoustics import (
        THIRD_OCTAVES,
        band_loss,
        panel_transmission,
        weighted_reduction,
    )
    from morphogen.homogenization.plates import transmission_parameters

    if not loss >= 0.0:
        raise ValueError("loss factor of the panel: zero or positive")
    metres, pascals = METRES[unit or "mm"], PASCALS[moduli or "GPa"]
    si = transmission_parameters(result, unit=metres, stress_unit=pascals)
    if faces is not None and "shear" in si:
        si["faces"] = float(faces) * pascals * metres**3
    field = {"loss": loss, "incidence": "diffuse", "limit": np.radians(78.0)}
    band = np.geomspace(50.0, 20000.0, 160)
    normal = panel_transmission(band, **si, loss=loss)
    diffuse = panel_transmission(band, **si, **field)
    bands = band_loss(lambda f: panel_transmission(f, **si, **field)["transmission"])
    rw, curve = weighted_reduction(bands)
    critical = float(np.min(diffuse["critical"]))
    ctx.table([{"mass (kg/m²)": si["mass"], "rotary inertia (kg)": si["inertia"],
                "critical frequency (Hz)": critical, "Rw (dB)": rw,
                "shear": ("Mindlin, thick faces" if "faces" in si else "Mindlin")
                if "shear" in si else "Kirchhoff (rigid in shear)"}],
              "sound", "the plate as a panel between two rooms (SI units)")  # fmt: skip
    fig = Figure(figsize=(5.6, 3.4), layout="constrained")
    ax = fig.subplots()
    ax.plot(band, normal["loss"], color="#257de0", lw=1.8, label="normal incidence")
    ax.plot(band, diffuse["loss"], color="#f47230", lw=1.8, ls="--",
            label="diffuse field (to 78°)")  # fmt: skip
    ax.plot(THIRD_OCTAVES, curve, color="#7f7f7f", lw=1.0, drawstyle="steps-mid",
            label=f"ISO 717-1 reference: Rw = {rw:.0f} dB")  # fmt: skip
    ax.axvline(critical, color="#191919", lw=0.8, ls=":")
    ax.annotate("critical", (critical, ax.get_ylim()[0]), xytext=(3, 4),
                textcoords="offset points", color="#191919")  # fmt: skip
    ax.set_xscale("log")
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xlim=(band[0], band[-1]), xlabel="frequency (Hz)", ylabel="transmission loss (dB)")
    ax.legend(loc="upper left", frameon=False)
    ctx.figure(fig, "sound", "the sound transmission loss of the panel")
    return {"sound.mass": si["mass"], "sound.critical": critical, "sound.Rw": rw}


def _strength(ctx, cell, materials, problem, stresses, criterion: str, shear: bool) -> dict:
    """The elastic limits of the plate (:func:`~morphogen.homogenization.plate_strength.
    plate_strength`, the solutions of ``problem`` shared): the table of the limit of each
    resultant alone with the phase that yields first, the figure of its elastic domain in
    the planes of N11 and N22 and of M11 and Q1 (or M22 without the shear), and their
    values."""
    from matplotlib.figure import Figure

    from morphogen.homogenization.plate_strength import plate_strength

    phases = sorted(materials)
    if len(stresses) < max(phases) + 1:
        raise ValueError(f"yield stresses of the phases: {max(phases) + 1} values, one per phase")
    solid = [k for k in phases if not materials[k].void]
    if any(not float(stresses[k]) > 0.0 for k in solid):
        raise ValueError("yield stresses of the phases: positive for the phases that are not void")
    ctx.progress(0.4, "elastic limits")
    strength = plate_strength(cell, materials, strengths={k: float(stresses[k]) for k in solid},
                              criterion=criterion, shear=shear, problem=problem)  # fmt: skip
    limits = strength.limits()
    rows = []
    for name, value in limits.items():
        loads = {name.lstrip("-"): -1.0 if name.startswith("-") else 1.0}
        rows.append({"resultant": name, "elastic limit": value,
                     "phase yielding first": strength.critical(loads)["phase"]})  # fmt: skip
    ctx.table(rows, "elastic_limits", "the elastic limits of the plate: each resultant alone "
              "(forces: stress x length; moments: stress x length²)")  # fmt: skip
    fig = Figure(figsize=(7.2, 3.6), layout="constrained")
    planes = (("N11", "N22"), ("M11", "Q1" if shear else "M22"))
    for ax, (first, second) in zip(fig.subplots(1, 2), planes, strict=True):
        border = strength.envelope(first, second, points=96)
        closed = np.vstack([border, border[:1]])
        ax.fill(closed[:, 0], closed[:, 1], color="#e8f0fb", lw=0)
        ax.plot(closed[:, 0], closed[:, 1], color="#257de0", lw=1.4)
        ax.axhline(0.0, color="0.75", lw=0.6)
        ax.axvline(0.0, color="0.75", lw=0.6)
        ax.set(xlabel=first, ylabel=second)
    fig.suptitle(f"the elastic domain of the plate ({criterion.replace('_', ' ')})", fontsize=10)
    ctx.figure(fig, "elastic_domain", "the elastic domain of the plate")
    return {f"strength.{name}": float(value) for name, value in limits.items()}


def _collapse(ctx, cell, materials, problem, stresses, criterion: str, domain: bool,
              lines: int | None = None) -> tuple[dict, object]:  # fmt: skip
    """The collapse of the plate (:func:`~morphogen.homogenization.plate_collapse.
    plate_collapse`, at the yield stresses of the elastic limits, von Mises's criterion; the
    elastic solutions of ``problem`` shared on 10-node elements): the table of the limit
    load of each membrane force and moment alone with its elastic limit and its reserve, the
    figure of their paths and, with ``domain``, that of the domain of the limit loads in the
    plane of N11 and M11 around the elastic one, with ``lines`` the plastic moments of its
    yield lines at so many angles (their rows and their polar figure); their values and the
    moments of the yield lines (:class:`~morphogen.homogenization.plate_collapse.
    YieldLineMoments`, or None)."""
    from matplotlib.figure import Figure

    from morphogen.homogenization.plate_collapse import plate_collapse

    if criterion != "von_mises":
        raise ValueError("collapse of the plate: von Mises's criterion (its phases yield)")
    solid = [k for k in sorted(materials) if not materials[k].void]
    ctx.progress(0.45, "collapse of the plate")
    result = plate_collapse(cell, materials, strengths={k: float(stresses[k]) for k in solid},
                            envelope=("N11", "M11") if domain else None, points=12,
                            lines=lines,
                            problem=problem if cell.order == 2 else None)  # fmt: skip
    rows = [{"resultant": name, "limit load": result.limits[name],
             "elastic limit": result.elastic[name], "reserve": result.reserve[name],
             "settled": "yes" if result.settled[name] else "no"}
            for name in result.limits]  # fmt: skip
    hinges = result.yield_lines
    if hinges is not None:
        rows += [{"resultant": f"yield line at {np.degrees(theta):g}°", "limit load": float(m),
                  "elastic limit": float(e), "reserve": float(m / e),
                  "settled": "yes" if done else "no"}
                 for theta, m, e, done in zip(hinges.angles, hinges.moments, hinges.elastic,
                                              hinges.settled, strict=True)]  # fmt: skip
    ctx.table(rows, "collapse", "the collapse of the plate: the limit load of each resultant "
              "alone, its phases perfectly plastic (von Mises), and its reserve over the first "
              "yield (forces: stress x length; moments: stress x length²)"
              + ("; the plastic moments of its yield lines, at the angle of their normal to "
                 "x (its curvature across the line alone)" if hinges is not None
                 else ""))  # fmt: skip
    count = 1 + bool(domain) + (hinges is not None)
    fig = Figure(figsize=(1.2 + 3.4 * count, 3.6), layout="constrained")
    axes = [fig.add_subplot(1, count, k + 1) for k in range(1 + bool(domain))]
    curves = axes[0]
    for k, name in enumerate(result.limits):
        path = result.paths[name]
        first = path["strain"][0] if len(path["strain"]) else 1.0  # (the first yield)
        load = path["resultants"][:, k]
        curves.plot(path["strain"] / first, load / result.elastic[name], lw=1.2, label=name)
    curves.set(xscale="log", xlabel="strain / that of the first yield",
               ylabel="resultant / elastic limit")  # fmt: skip
    curves.legend(fontsize=7, frameon=False)
    if domain:
        ax = axes[1]
        for border, colour, fill in ((result.envelope, "#c0392b", "#fbeaea"),
                                     (result.elastic_envelope, "#257de0", "#e8f0fb")):  # fmt: skip
            closed = np.vstack([border, border[:1]])
            ax.fill(closed[:, 0], closed[:, 1], color=fill, lw=0)
            ax.plot(closed[:, 0], closed[:, 1], color=colour, lw=1.4)
        ax.axhline(0.0, color="0.75", lw=0.6)
        ax.axvline(0.0, color="0.75", lw=0.6)
        ax.set(xlabel="N11", ylabel="M11")
    if hinges is not None:  # the moments of the lines about the angle of their normal
        ax = fig.add_subplot(1, count, count, projection="polar")
        theta = np.linspace(0.0, 2.0 * np.pi, 241)
        ax.plot(theta, hinges(theta), color="#c0392b", lw=1.4, label="limit")
        ax.plot(
            np.concatenate([hinges.angles, hinges.angles + np.pi]),
            np.concatenate([hinges.moments, hinges.moments]),
            "o",
            color="#c0392b",
            ms=3,
        )
        first = replace(hinges, moments=hinges.elastic)  # (interpolated alike)
        ax.plot(theta, first(theta), color="#257de0", lw=1.0, label="first yield")
        ax.set_title("the moments of the yield lines", fontsize=9)
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.06),
                  ncols=2)  # fmt: skip
    fig.suptitle("the collapse of the plate (von Mises, perfectly plastic)", fontsize=10)
    ctx.figure(fig, "collapse", "the collapse of the plate")
    out = {f"collapse.{name}": float(value) for name, value in result.limits.items()}
    out.update({f"collapse.reserve_{name}": float(v) for name, v in result.reserve.items()})
    if hinges is not None:
        out["collapse.yield_moment_x"] = hinges(0.0)
        out["collapse.yield_moment_y"] = hinges(0.5 * np.pi)
    return out, hinges


def _buckling(ctx, cell, materials, result: dict, forces, modes: int, points: int, *,
              temperature: float = 0.0, content: float = 0.0, held=None) -> dict:  # fmt: skip
    """The linear buckling of the cell of the plate under the membrane ``forces`` and the
    changes of ``temperature`` and of ``content``, its membrane strains ``held`` (``"plane"``
    or ``"flat"``) or not, along Γ–X–M–Γ (:func:`~morphogen.homogenization.plate_buckling.
    plate_buckling`) and the global buckling of its homogenized plate
    (:func:`~morphogen.homogenization.plate_buckling.homogenized_buckling`): their figure,
    the table of the load factors at the corners of the zone and of the local minima, and
    their values with the membrane forces of the loading."""
    from matplotlib.figure import Figure

    from morphogen.homogenization.bloch import PLATE_PATH, brillouin_path
    from morphogen.homogenization.plate_buckling import (
        SMALL_STRAIN,
        PlateBuckling,
        homogenized_buckling,
        plate_buckling,
    )

    forces = [float(f) for f in forces]
    if len(forces) != 3:
        raise ValueError("membrane forces: N11, N22 and N12")
    solid = [m for m in materials.values() if not m.void]
    if temperature and not any(m.expands for m in solid):
        raise ValueError("change of temperature: the thermal expansions of the phases")
    if content and not any(m.swelling is not None for m in solid):
        raise ValueError("change of content: the swellings of the phases")
    if held and not (temperature or content):
        raise ValueError("local buckling: held in its plane, the plate is loaded by a change "
                         "of temperature or of content")  # fmt: skip
    if (
        not (temperature or content)
        and np.linalg.eigvalsh([[forces[0], forces[2]], [forces[2], forces[1]]]).min() >= 0.0
    ):
        raise ValueError("local buckling: membrane forces with a compression (a negative value)")
    loading = {"temperature": temperature or None, "content": content or None, "held": held}
    if not 1 <= modes <= 12 or not 1 <= points <= 24:
        raise ValueError("local buckling: from 1 to 12 modes, from 1 to 24 wave vectors per "
                         "segment")  # fmt: skip
    size = np.asarray(cell.upper, dtype=float) - np.asarray(cell.lower, dtype=float)
    ks, distance, labels = brillouin_path(size, PLATE_PATH, points)
    factors, sums = [], np.array([*forces, 0.0, 0.0, 0.0])
    for s in range(len(PLATE_PATH) - 1):  # one segment at a time, for the progress
        ctx.progress(0.45 + 0.15 * s / (len(PLATE_PATH) - 1),
                     f"local buckling {PLATE_PATH[s]}–{PLATE_PATH[s + 1]}")  # fmt: skip
        chunk = ks[(0 if s == 0 else 1 + s * points) : 1 + (s + 1) * points]
        part = plate_buckling(cell, materials, forces, chunk, modes=modes, **loading)
        factors.append(part.factors)
        sums = part.resultants
    bands = PlateBuckling(ks, distance, np.vstack(factors), labels, sums, strain=part.strain)
    plate = homogenized_buckling(result, forces, ks, **loading)
    top = float(np.nanmax(bands.factors)) * 1.05
    fig = Figure(figsize=(5.6, 4.4), layout="constrained")
    ax = fig.subplots()
    bands.plot(ax)
    ax.plot(distance, np.where(plate <= top, plate, np.nan), color="#f47230", lw=0.9, ls=":")
    ax.set_ylim(0.0, top)
    ax.set_title("the local buckling of the plate; dotted: its homogenized plate", fontsize=10)
    ctx.figure(fig, "buckling", "the local buckling of the plate")
    rows = [{"wave vector": name, **{f"mode {j + 1}": float(v) for j, v in enumerate(row)}}
            for name, row in bands.corners().items()]  # fmt: skip
    minima = bands.minima()
    rows += [{"wave vector": f"minimum ({k[0]:.3g}, {k[1]:.3g})", "mode 1": value}
             for value, k in minima[:3]]  # fmt: skip
    caption = ("the load factors of the local buckling (times the membrane forces"
               + (" and the changes" if temperature or content else "") + ")")  # fmt: skip
    if not bands.small()[:, 0].all():  # (the lowest modes beyond the small strains)
        caption += (f"; above {SMALL_STRAIN / bands.strain:.4g} the cell strains beyond "
                    f"{SMALL_STRAIN:g}: out of the small strains of the linear buckling, those "
                    "factors bound nothing physical")  # fmt: skip
    ctx.table(rows, "buckling", caption)
    out = {f"buckling.{'G' if name == 'Γ' else name}": float(row[0])
           for name, row in bands.corners().items()}  # fmt: skip
    if minima:
        out["buckling.local"] = minima[0][0]
    out.update({f"buckling.{name}": float(v) for name, v in zip(("N11", "N22", "N12"), sums[:3],
                                                                 strict=True)})  # fmt: skip
    return out


def _plate_panel(ctx, result: dict, size, edges: str, loading: dict, unit, moduli, *,
                 lines=None) -> dict:  # fmt: skip
    """A rectangular panel of the homogenized plate (:mod:`~morphogen.homogenization.
    panels`): its buckling under the ``loading`` (``resultants``, ``temperature``,
    ``content``, ``held``), its natural frequencies in hertz (with the mass of the plate),
    its deflection under a unit pressure (in the unit of the morphology per that of the
    moduli) and, with the plastic moments of the yield ``lines`` of the plate, its collapse
    pressure by yield lines (in the unit of the moduli): the figure of its first modes and
    of its mechanism, the table of its values, and their values."""
    from matplotlib.figure import Figure

    from morphogen.homogenization.panels import (
        panel_buckling,
        panel_collapse,
        panel_deflection,
        panel_frequencies,
    )

    size = [float(v) for v in size]
    if len(size) != 2 or min(size) <= 0.0:
        raise ValueError("edges of the panel: a and b, positive")
    ctx.progress(0.92, "the panel of the plate")
    buckling = panel_buckling(result, size, edges, modes=3, **loading)
    deflection = panel_deflection(result, size, edges, 1.0)
    out = {f"panel.buckling{'' if i == 0 else i + 1}": float(v)
           for i, v in enumerate(buckling.values)}  # fmt: skip
    out["panel.deflection"] = deflection.max
    rows = [{"": "load factors of the buckling",
             **{f"mode {i + 1}": float(v) for i, v in enumerate(buckling.values)}},
            {"": "largest deflection per unit pressure", "mode 1": deflection.max}]  # fmt: skip
    shapes = [(buckling, "the first mode of its buckling")]
    if "mass" in result:
        hertz = float(np.sqrt(PASCALS[moduli or "GPa"]) / METRES[unit or "mm"]) / (2.0 * np.pi)
        vibrations = panel_frequencies(result, size, edges, modes=4)
        out.update({f"panel.f{i + 1}": float(v) * hertz
                    for i, v in enumerate(vibrations.values)})  # fmt: skip
        rows.insert(1, {"": "natural frequencies (Hz)",
                        **{f"mode {i + 1}": float(v) * hertz
                           for i, v in enumerate(vibrations.values)}})  # fmt: skip
        shapes.append((vibrations, "its first mode of vibration"))
    mechanism = None
    if lines is not None:  # (with the fans at its corners, and Johansen's roof alone)
        mechanism = panel_collapse(lines, size, edges)
        roof = panel_collapse(lines, size, edges, corners="roof").pressure
        out["panel.collapse"] = mechanism.pressure
        out["panel.collapse_roof"] = roof
        rows.append({"": "collapse pressure (yield lines)", "mode 1": mechanism.pressure})
        rows.append({"": "collapse pressure (Johansen's roof)", "mode 1": roof})
    count = len(shapes) + (mechanism is not None)
    fig = Figure(figsize=(4.0 * count + 1.0, 3.8), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, count))
    for ax, (modes, title) in zip(axes, shapes, strict=False):
        ax.contourf(modes.x, modes.y, modes.shapes[0], levels=21, cmap="RdBu_r")
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
    if mechanism is not None:  # its segments, its lines (dashed: the hinges of its edges)
        ax = axes[-1]
        ax.contourf(mechanism.x, mechanism.y, mechanism.field, levels=21, cmap="Oranges")
        for (p, q), sign in zip(mechanism.lines, mechanism.signs, strict=True):
            ax.plot([p[0], q[0]], [p[1], q[1]], color="#7b241c", lw=1.6 if sign > 0 else 2.4,
                    ls="-" if sign > 0 else "--")  # fmt: skip
        for px, py, radius, start, end in mechanism.fans:  # (a few of the radii of the fans)
            for angle in np.linspace(start, end, 7)[1:-1]:
                ax.plot([px, px + radius * np.cos(angle)], [py, py + radius * np.sin(angle)],
                        color="#7b241c", lw=0.6)  # fmt: skip
        ax.set_aspect("equal")
        ax.set_title(f"its yield lines: collapse at {mechanism.pressure:.4g}", fontsize=10)
    ctx.figure(fig, "panel", f"the panel {size[0]:g} x {size[1]:g} of the plate, {edges}")
    ctx.table(rows, "panel", "the panel of the plate: its buckling (times its loading), its "
              "vibrations and its deflection"
              + (", and its collapse by yield lines (a pressure, in the unit of the moduli)"
                 if mechanism is not None else ""))  # fmt: skip
    return out


#: The units of the frequencies of the figures of waves, from the highest frequency drawn
FREQUENCY_UNITS = ((1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz"), (1.0, "Hz"))


def _waves(ctx, cell, materials, result: dict, unit, moduli, bands: int, points: int,
           prestress: dict | None = None) -> dict:  # fmt: skip
    """The Bloch waves of the cell of the plate along Γ–X–M–Γ (:func:`~morphogen.
    homogenization.bloch.plate_band_structure`) and those of its homogenized plate folded
    into the same zone (:func:`~morphogen.homogenization.plates.plate_waves`), in hertz
    (the moduli in their unit, the densities in kg/m³, the lengths in that of the
    morphology), prestressed by ``prestress`` (``resultants``, ``temperature``,
    ``content``, ``held``) or not: their figure, the table of their band gaps, and the
    values of the widest."""
    from matplotlib.figure import Figure

    from morphogen.homogenization.bloch import plate_band_structure
    from morphogen.homogenization.plates import plate_waves

    if not 1 <= bands <= 40 or not 1 <= points <= 24:
        raise ValueError("Bloch waves: from 1 to 40 bands, from 1 to 24 wave vectors per segment")
    from morphogen.homogenization.bloch import PLATE_PATH, BandStructure, brillouin_path

    size = np.asarray(cell.upper, dtype=float) - np.asarray(cell.lower, dtype=float)
    ks, distance, labels = brillouin_path(size, PLATE_PATH, points)
    frequencies = []
    for s in range(len(PLATE_PATH) - 1):  # one segment at a time, for the progress
        ctx.progress(0.6 + 0.3 * s / (len(PLATE_PATH) - 1),
                     f"Bloch waves of the plate {PLATE_PATH[s]}–{PLATE_PATH[s + 1]}")  # fmt: skip
        chunk = ks[(0 if s == 0 else 1 + s * points) : 1 + (s + 1) * points]
        frequencies.append(plate_band_structure(cell, materials, chunk, bands=bands,
                                                **(prestress or {})).frequencies)  # fmt: skip
    waves = BandStructure(ks, distance, np.vstack(frequencies), labels)
    plate = plate_waves(result, waves.wavevectors, periods=size[:2], bands=bands,
                        **(prestress or {}))  # fmt: skip
    hertz = float(np.sqrt(PASCALS[moduli or "GPa"]) / METRES[unit or "mm"]) / (2.0 * np.pi)
    top = float(waves.frequencies.max()) * hertz
    factor, name = next(((f, n) for f, n in FREQUENCY_UNITS if top >= 2.0 * f), (1.0, "Hz"))
    scale = hertz / factor
    fig = Figure(figsize=(5.6, 4.4), layout="constrained")
    ax = fig.subplots()
    waves.plot(ax, scale=scale, ylabel=f"frequency ({name})")
    ax.plot(waves.distance, np.clip(plate, None, waves.frequencies.max() * 1.05) * scale,
            color="#f47230", lw=0.9, ls=":")  # fmt: skip
    ax.set_ylim(0.0, top / factor * 1.05)
    ax.set_title("the Bloch waves of the plate" + (" prestressed" if prestress else "")
                 + "; dotted: its homogenized plate", fontsize=10)  # fmt: skip
    ctx.figure(fig, "waves", "the Bloch waves of the plate")
    gaps = waves.gaps()
    rows = [{"bands": f"{n} – {n + 1}", f"low ({name})": low * scale,
             f"high ({name})": high * scale, "relative width": 2 * (high - low) / (high + low)}
            for n, low, high in gaps]  # fmt: skip
    if rows:
        ctx.table(rows, "band_gaps", "the band gaps of the plate along Γ–X–M–Γ")
    out = {"waves.bands": bands, "waves.wave_vectors": len(waves.wavevectors),
           "waves.gaps": len(gaps), "waves.highest": top}  # fmt: skip
    if gaps:
        _, low, high = max(gaps, key=lambda g: (g[2] - g[1]) / (g[2] + g[1]))
        out.update({"waves.gap_low": low * hertz, "waves.gap_high": high * hertz,
                    "waves.gap_relative": 2 * (high - low) / (high + low)})  # fmt: skip
    return out


def _panel(ctx, flow: dict, ideal: dict, cavity: float, unit) -> dict:
    """The plate as a perforated panel over a cavity of air ``cavity`` deep, from the flows
    through its holes (:func:`~morphogen.homogenization.plates.panel_parameters`,
    :func:`~morphogen.homogenization.acoustics.perforated_panel`): the table of its
    parameters, the figure of its absorption across the band, at normal incidence and in a
    diffuse field over a partitioned cavity, and the values of their peaks."""
    from matplotlib.figure import Figure

    from morphogen.homogenization.acoustics import AIR, perforated_panel
    from morphogen.homogenization.plates import panel_parameters

    if not cavity > 0.0:
        raise ValueError("depth of the cavity: positive")
    metres = METRES[unit or "mm"]
    params = panel_parameters(flow, ideal, unit=metres)
    band = np.geomspace(50.0, 10000.0, 160)
    panel = perforated_panel(band, cavity=cavity * metres, **params)
    diffuse = perforated_panel(band, cavity=cavity * metres, incidence="diffuse", **params)
    alpha = panel["absorption"]
    peak = int(np.argmax(alpha))
    row = {"porosity": params["porosity"],
           "resistivity (Pa s/m²)": AIR.viscosity / params["permeability"],
           "tortuosity": params["tortuosity"], "viscous length (m)": params["viscous_length"],
           "thickness (m)": params["thickness"]}  # fmt: skip
    ctx.table([row], "panel", "the panel as a layer of the equivalent fluid of its holes (SI "
              "units)")  # fmt: skip
    fig = Figure(figsize=(5.6, 3.4), layout="constrained")
    ax = fig.subplots()
    ax.plot(band, alpha, color="#257de0", lw=1.8, label="normal incidence")
    ax.plot(band, diffuse["absorption"], color="#f47230", lw=1.8, ls="--",
            label="diffuse field (partitioned cavity)")  # fmt: skip
    ax.plot(band[peak], alpha[peak], "o", color="#257de0", ms=6)
    ax.annotate(f"{alpha[peak]:.2f} at {band[peak]:.0f} Hz", (band[peak], alpha[peak]),
                xytext=(8, 6), textcoords="offset points", color="#191919")  # fmt: skip
    ax.set_xscale("log")
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xlim=(band[0], band[-1]), ylim=(0.0, 1.1), yticks=np.linspace(0.0, 1.0, 6),
           xlabel="frequency (Hz)", ylabel="absorption",
           title=f"over {cavity:g} {unit or 'mm'} of air")  # fmt: skip
    ax.legend(loc="upper left", frameon=False)
    ctx.figure(fig, "absorption", "the absorption of the panel over its cavity")
    return {"panel.peak_absorption": float(alpha[peak]),
            "panel.peak_frequency": float(band[peak]),
            "panel.peak_diffuse": float(diffuse["absorption"].max())}  # fmt: skip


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


# -- the frames of beams of networks -----------------------------------------------------

#: The beams of the frames of networks
BEAMS = (
    ("euler_bernoulli", "Euler–Bernoulli (rigid in transverse shear)"),
    ("timoshenko", "Timoshenko (transverse shear stiffness κGA)"),
)
#: The modes of the beams whose stiffness varies from beam to beam (Ban et al. 2016)
SOFTENING = (
    ("axial", "axial stiffness EA"),
    ("bending", "bending stiffness EI"),
    ("modulus", "Young's modulus (EA, EI, GJ and κGA)"),
    ("area", "area of a general section (EA and κGA)"),
)
#: The laws of the stiffness of the beams of the replicas (mean 1, coefficient of variation
#: CV; :func:`morphogen.homogenization.networks.fibre_scales`)
DISTRIBUTIONS = (
    ("normal", "normal (draws below 10⁻³ raised to it)"),
    ("lognormal", "lognormal"),
    ("bimodal", "bimodal: 1 ± CV, equally likely"),
)
#: The colours of the beams of the drawing of the frame under a uniaxial stress: the value
#: of each beam (``force``: its axial force; the others: its share of the energy of the
#: network), the scale of :func:`morphogen.viz.figures.frame_figure` and the label
DRAWN = {
    "force": ("symmetric", "axial force N under a stress of 1 along {axis} (tension > 0)"),
    "stretching": ("log", "share of the energy in the stretching of the beam"),
    "bending": ("log", "share of the energy in the bending of the beam (torsion, shear)"),
    "beams": ("linear", ""),
}
DRAWINGS = (
    ("force", "axial force (the force chains)"),
    ("stretching", "stretching energy of each beam"),
    ("bending", "bending energy of each beam (with its torsion and shear)"),
    ("beams", "the beams alone"),
)
#: The Voigt components of plane stiffnesses (11, 22, 12; engineering shear)
PLANE_COMPONENTS = ("11", "22", "12")


@tool(
    "frame",
    "mechanics",
    "Stiffness of the frame of beams",
    "The effective stiffness of a fibre network, an open foam or a random lattice of the "
    "workspace as the periodic frame of beams of circular sections along its fibres or "
    "struts. The realizations of delaunay_network, open_foam and random_lattice keep their "
    "framework; Euler–Bernoulli or Timoshenko beams (Cowper's shear coefficient by default), "
    "rigid over a few radii at the joints on request. Its Voigt stiffness and engineering "
    "constants, the split of the energy of a uniaxial stress along each axis into the "
    "stretching, bending, torsion and shear of the beams, its ratio to the affine estimate "
    "and the non-affinity of the deformation, a drawing of the beams coloured by their axial "
    "forces or energies under a uniaxial stress (the force chains, the beams that bend), and "
    "the softening of networks of non-identical beams (the coefficients s and v of Ban, "
    "Barocas, Shephard & Picu 2016, and replicas of the stiffness of the beams against them).",
    [
        Field(
            "source",
            "item",
            label="network",
            required=True,
            needs=("framework",),
            doc="a realization of delaunay_network, open_foam or random_lattice (Generate), "
            "whose framework becomes the frame",
        ),
        Field("beams", "choice", "euler_bernoulli", choices=BEAMS),
        Field(
            "shear_coefficient",
            "float",
            label="shear coefficient κ",
            when={"beams": "timoshenko"},
            doc="of the transverse shear stiffness κGA (blank: Cowper's, 6(1 + ν)/(7 + 6ν) "
            "for circular sections)",
        ),
        Field(
            "rigid_joints",
            "float",
            label="rigid joints",
            unit="radii",
            doc="the beams rigid over that many of their radii from each node, the struts "
            "merged in the joints of a continuum (blank: none; a third brings Timoshenko beams "
            "within a few per cent of the FFT solver on open foams)",
        ),
        Field("young", "float", 1.0, label="Young's modulus of the fibres", unit="stress"),
        Field("poisson", "float", 0.3, label="Poisson's ratio of the fibres"),
        Field(
            "draw",
            "choice",
            "force",
            label="colour of the beams",
            choices=DRAWINGS,
            doc="the beams in the cell (a 3D view; in its plane for a planar network) under "
            "a uniaxial stress: their axial force (red in tension, blue in compression), or "
            "the share of the energy of the network in their stretching or bending (a log "
            "scale); the strongest drawn widest",
        ),
        Field(
            "draw_axis",
            "choice",
            "x",
            label="axis of the stress drawn",
            choices=(("x", "x"), ("y", "y"), ("z", "z")),
            doc="of the uniaxial stress of the drawing (x or y in a plane)",
        ),
        Field(
            "softening",
            "choices",
            [],
            label="modes of the softening",
            choices=SOFTENING,
            doc="Ban et al.: the stiffness of a mode varying from beam to beam with a "
            "coefficient of variation CV, (E₀ − ⟨E⟩)/E₀ = s CV² and σ_E²/E₀² = v CV², exact "
            "to second order (one solve per beam and mode)",
        ),
        Field(
            "axis",
            "choice",
            "x",
            label="axis of the softening",
            choices=(("x", "x"), ("y", "y"), ("z", "z")),
            doc="of the uniaxial stress whose Young's modulus softens (x or y in a plane)",
        ),
        Field(
            "replicas",
            "int",
            0,
            label="replicas per CV",
            doc="replicas of the stiffness of the beams of each mode on the same geometry, "
            "against the exact coefficients (0: the coefficients alone; one solve each; 40 "
            "per CV give the softening within a few per cent at CV = 0.1, the first-order "
            "part of each replica removed as a control variate)",
        ),
        Field(
            "cvs",
            "floats",
            [0.1, 0.2, 0.3],
            label="coefficients of variation",
            doc="CV of the stiffness of the beams of the replicas, σ/⟨k⟩",
        ),
        Field(
            "distribution",
            "choice",
            "normal",
            label="distribution of the stiffness",
            choices=DISTRIBUTIONS,
        ),
        Field("seed", "int", 1, label="seed of the replicas"),
    ],
    order=7,
    groups=(
        ("Beams", "beams"),
        ("Drawing of the frame", "draw"),
        ("Softening of non-identical beams", "softening", True),
    ),
    menu="Linear elasticity",
)
def network_frame_stiffness(p: dict, ctx) -> dict:
    from morphogen._utils import to_jsonable
    from morphogen.homogenization.frames import cowper_coefficient
    from morphogen.homogenization.networks import (
        frame_stiffness,
        network_frame,
        softening,
        softening_coefficients,
    )
    from morphogen.homogenization.postprocess import notation

    timoshenko = p["beams"] == "timoshenko"
    kappa = None
    if timoshenko:
        kappa = "cowper" if p.get("shear_coefficient") is None else p["shear_coefficient"]
    young, poisson = float(p["young"]), float(p["poisson"])
    modes = list(dict.fromkeys(p.get("softening") or []))
    replicas = int(p.get("replicas") or 0)
    cvs = [float(c) for c in (p.get("cvs") or [])]
    if replicas:
        if not modes:
            raise ValueError("replicas: of the modes of the softening (choose one at least)")
        if replicas < 2:
            raise ValueError("replicas per CV: at least 2 (0: the coefficients alone)")
        if not cvs or min(cvs) < 0 or (p["distribution"] == "bimodal" and max(cvs) >= 1):
            raise ValueError("coefficients of variation: non-negative, one at least (below 1 "
                             "for the bimodal law)")  # fmt: skip
    ctx.progress(0.05, "the frame of the framework")
    frame = network_frame(p["source"]["micro"], young=young, poisson=poisson,
                          shear_coefficient=kappa, rigid_joints=p.get("rigid_joints"))  # fmt: skip
    dim = len(frame.lattice)
    axis = "xyz".index(p["axis"])
    if modes and axis >= dim:
        raise ValueError("axis of the softening: x or y for a plane network")
    drawn = p.get("draw") or "force"
    draw_axis = "xyz".index(p.get("draw_axis") or "x")
    if draw_axis >= dim:
        raise ValueError("axis of the stress drawn: x or y for a plane network")
    ctx.progress(0.1, f"the periodic problem of {len(frame.beams)} beams")
    result = frame_stiffness(frame)
    rows = result.by_axis()
    summary = result.summary(young)
    plane = dim == 2
    radius = float(np.sqrt(frame.area[0] / np.pi))
    density = "fibre volume per unit area" if plane else "fibre volume fraction"
    values: dict = {
        "E / E_s": summary["frame_young"],
        "Poisson's ratio": summary["frame_poisson"],
        "E / E affine": summary["frame_affinity"],
        "stretching energy": summary["frame_stretching"],
        "non-affinity": summary["frame_nonaffinity"],
        density: result.density,
        "E / (E_s φ)": summary.get("frame_young_per_density"),
        **result.engineering(),
        "beams": len(frame.beams),
        "nodes": len(frame.nodes),
        "fibre radius": radius,
        "mean beam length": result.mean_length,
    }
    if timoshenko:
        cowper = kappa == "cowper"
        values["shear coefficient κ"] = float(cowper_coefficient(poisson) if cowper else kappa)
    tensor = result.stiffness
    units = ("units of the modulus of the fibres", "their inverse")
    if plane:
        units = ("per unit area: units of the modulus of the fibres times a length",
                 "their inverse")  # fmt: skip
    compliance = elastic_tables(ctx, tensor, "of the frame", units=units)
    parts = [k for k in ("stretching", "bending", "torsion", "shear") if k in rows[0]]
    ctx.table(
        [
            {
                "uniaxial stress along": row["axis"],
                "E": row["young"],
                "E / E_s": row["young"] / young,
                "ν (the next axis)": row["poisson"],
                "E / E affine": row["affinity"],
                **{f"{k} energy": row[k] for k in parts},
                "non-affinity": row["nonaffinity"],
            }
            for row in rows
        ],
        "axes",
        "uniaxial stresses: the energy split, the affine ratio and the non-affinity",
    )
    ctx.figure(_young_figure(tensor), "young_modulus", "directional Young's modulus")
    stretching = summary["frame_stretching"]
    kind = "stretching" if stretching >= 0.5 else "bending"
    joints = ""
    if p.get("rigid_joints") is not None:
        joints = f", rigid over {p['rigid_joints']:g} radii at the joints"
    text = [
        f"A {'plane ' if plane else ''}frame of {len(frame.beams)} "
        f"{'Timoshenko' if timoshenko else 'Euler–Bernoulli'} beams of radius {radius:.4g} "
        f"between {len(frame.nodes)} nodes{joints}: E / E_s = {summary['frame_young']:.4g} on "
        f"average over the axes, {100 * stretching:.0f} % of the energy of a uniaxial stress in "
        f"the stretching of the beams ({kind}-dominated), {summary['frame_affinity']:.3g} of "
        f"the affine estimate, non-affinity {summary['frame_nonaffinity']:.3g}.",
    ]
    if plane:
        text.append("In the plane, the stiffness is per unit area and φ the fibre volume per "
                    "unit area.")  # fmt: skip
    out = {"stiffness": tensor, "compliance": compliance, "notation": notation(tensor),
           "engineering": result.engineering(), "axes": rows, "summary": summary,
           "affine": result.affine}  # fmt: skip
    ctx.progress(0.2, "the forces and energies of the beams, the drawing")
    drawing = _draw_frame(frame, drawn, draw_axis, ctx)
    values["beams storing half the energy"] = drawing["half"]
    text.append(drawing["text"])
    out["drawing"] = {k: v for k, v in drawing.items() if k != "text"}
    if modes:
        softened, studies = [], []
        for k, mode in enumerate(modes):
            start, span = 0.3 + 0.65 * k / len(modes), 0.65 / len(modes)
            ctx.progress(start, f"softening: the {mode} of each beam")
            if replicas:

                def follow(done, total, start=start, span=span, mode=mode):
                    ctx.progress(start + span * (0.1 + 0.9 * done / total),
                                 f"replicas of the {mode}: {done} / {total}")  # fmt: skip

                study = softening(frame, mode, cvs, replicas=replicas, law=p["distribution"],
                                  axis=axis, seed=p["seed"], callback=follow)  # fmt: skip
                studies.append(study)
                c = study.coefficients
            else:
                c = softening_coefficients(frame, mode, axis)
            softened.append({"mode": mode, "s": c["mean"], "v": c["variance"], "E₀": c["young"]})
        ctx.table(
            softened,
            "softening",
            f"softening of non-identical beams along {p['axis']}: (E₀ − ⟨E⟩)/E₀ = s CV², "
            "σ_E²/E₀² = v CV²",
        )
        out["softening"] = {"axis": p["axis"], "modes": softened}
        found = ", ".join(f"s = {r['s']:.3g}, v = {r['v']:.3g} ({r['mode']})" for r in softened)
        text.append(f"Ban et al.'s softening along {p['axis']}: {found}.")
        if studies:
            text.append(_replicas_shown(studies, p, ctx))
            out["replicas"] = {"distribution": p["distribution"], "replicas": replicas,
                               "seed": p["seed"], "cv": cvs,
                               "rows": [r for s in studies for r in s.rows()]}  # fmt: skip
    ctx.path("frame_stiffness.json").write_text(
        json.dumps(to_jsonable(out), indent=2) + "\n", encoding="utf-8"
    )
    return {"values": values, "text": " ".join(text)}


#: The columns of the table of the replicas: their names in the page, from the keys of
#: :meth:`morphogen.homogenization.networks.Softening.rows`
REPLICA_COLUMNS = {
    "mode": "mode",
    "cv": "CV",
    "replicas": "replicas",
    "mean": "⟨E⟩/E₀",
    "mean_error": "± (σ/√n)",
    "corrected": "⟨E⟩/E₀ corrected",
    "corrected_error": "± (corrected)",
    "theory": "1 − s CV²",
    "std": "σ_E/E₀",
    "scatter": "σ_E²/E₀²",
    "scatter_error": "± (σ_E²/E₀²)",
    "theory_scatter": "v CV²",
}


def _replicas_shown(studies, p: dict, ctx) -> str:
    """The table and figure of the replicas of Ban et al. (one study per mode) and their
    sentence."""
    from morphogen.viz.figures import softening_figure

    rows = [{REPLICA_COLUMNS[k]: r[k] for k in REPLICA_COLUMNS} for s in studies for r in s.rows()]
    law, n = p["distribution"], studies[0].replicas
    ctx.table(rows, "replicas", f"replicas of non-identical beams along {p['axis']} ({law} law, "
              f"{n} per CV, seed {p['seed']}) against the second order")  # fmt: skip
    ctx.figure(
        softening_figure(studies, title=f"replicas along {p['axis']}: {law} law, {n} per CV"),
        "replicas",
        "replicas: the mean and scatter of E against the second order",
    )
    parts = []
    for study in studies:
        found = ", ".join(f"{1 - c:.4g} ± {e:.1g}" for c, e in zip(study.corrected, study.error,
                                                                   strict=True))  # fmt: skip
        theory = ", ".join(f"{t:.4g}" for t in study.predicted())
        parts.append(f"the {study.mode} softens by {found} (s CV² = {theory})")
    cv = ", ".join(f"{c:g}" for c in studies[0].cv)
    return (f"Replicas ({law} law, {n} per CV, corrected by the control variate) at CV = {cv}: "
            f"{'; '.join(parts)}.")  # fmt: skip


def _draw_frame(frame, drawn: str, axis: int, ctx) -> dict:
    """The drawing of the beams of a frame under a uniaxial stress along ``axis``, coloured
    by :data:`DRAWN` (the figure ``frame``), the share of the beams that store half its
    energy, the largest tension and compression and its sentence."""
    from morphogen.homogenization.networks import beam_forces
    from morphogen.viz.figures import frame_figure

    loads = beam_forces(frame, axis)
    parts = [k for k in ("stretching", "bending", "torsion", "shear") if k in loads]
    energy = sum(loads[k] for k in parts)
    total = float(energy.sum())
    stored = np.cumsum(np.sort(energy)[::-1]) / total
    half = float((np.searchsorted(stored, 0.5) + 1) / len(energy))
    name = "xyz"[axis]
    scale, label = DRAWN[drawn]
    if drawn == "force":
        shown = loads["force"]
    elif drawn == "stretching":
        shown = loads["stretching"] / total
    elif drawn == "bending":
        shown = sum(loads[k] for k in parts if k != "stretching") / total
    else:
        shown = None
    view = "in its plane" if len(frame.lattice) == 2 else "in the cell"
    title = f"{len(frame.beams)} beams {view}"
    caption = "the frame: its beams"
    if shown is not None:
        title += f", uniaxial stress along {name}"
        caption = f"the frame: {dict(DRAWINGS)[drawn]} under a stress along {name}"
    ctx.figure(frame_figure(frame, shown, scale=scale, label=label.format(axis=name), title=title),
               "frame", caption)  # fmt: skip
    force = loads["force"]
    text = (f"Under a uniaxial stress along {name}, {100 * half:.3g} % of the beams store half "
            f"the energy; axial forces from {force.min():.3g} to {force.max():.3g} for a stress "
            "of 1.")  # fmt: skip
    return {"axis": name, "colour": drawn, "half": half, "tension": float(force.max()),
            "compression": float(force.min()), "text": text}  # fmt: skip
