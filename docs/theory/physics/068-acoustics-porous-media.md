# 68. Acoustics of porous media (`homogenization.acoustics`)

Sound in the fluid that saturates a rigid porous frame, at wavelengths much longer than
the pores, is that of an equivalent fluid of complex density `ρ(ω)` and bulk modulus
`K(ω)`. The model of Johnson, Koplik & Dashen (1987), Champoux & Allard (1991) and
Lafarge et al. (1997) interpolates them between their exact limits at low and high
frequencies with six parameters of the pores, each a static problem on the image:

* the porosity `φ`;
* the static viscous permeability `k0` (§67), i.e. the resistivity `σ = η/k0`;
* the tortuosity `α∞ = φ/s*`, `s*` the apparent conductivity of the pores filled with a
  conductor of unit conductivity between insulating walls (the potential flow of an
  inviscid fluid: §59);
* the viscous characteristic length `Λ = 2 ∫_V E² dV / ∫_S E² dS` of the field `E` of that
  problem. The integral over the walls is the rate at which the conductivity falls when
  the walls move into the pores, `d ln s*/dδ = −2/Λ` (Johnson, Koplik & Schwartz 1986),
  which stairs of voxels allow to measure where they do not allow a surface integral:
  the pores are dilated and eroded by one voxel (the voxels within reach of the other
  phase), the mean displacement `δ` of the walls is their change of volume over the area
  of the walls, and `Λ = 2δ / ln(s*₊/s*₋)`; if the erosion closes the pores, the dilation
  alone;
* the thermal characteristic length `Λ' = 2V/S` of the pores, with the area of the walls
  by the Cauchy–Crofton estimate (§8);
* the static thermal permeability `k0' = <θ>`, `Δθ = −1` in the pores and `θ = 0` on the
  walls: finite differences on the voxels with the walls midway (the mirror of a
  parabola leaves `h²/8` on a plane wall, taken out), conjugate gradients. It is also the
  mean survival time of a species that diffuses in the pores and that the walls absorb,
  times its diffusivity and the porosity (Torquato 2002).

With the time dependence `exp(iωt)`,

    ρ(ω) = (α∞ ρ0/φ) [1 + (η φ/(iω ρ0 α∞ k0)) √(1 + i 4 α∞² k0² ρ0 ω/(η Λ² φ²))],
    K(ω) = (γ P0/φ) / (γ − (γ − 1)/[1 + (η φ/(iω ρ0 Pr k0')) √(1 + i 4 k0'² ρ0 ω Pr/(η Λ'² φ²))]),

Darcy's law and an isothermal gas at low frequencies, the fluid itself slowed by the
tortuosity and an adiabatic gas at high ones (without `k0'`: `φΛ'²/8`, the value of
circular pores, which is the model of Johnson, Champoux and Allard). A layer of
thickness `d` on a rigid wall has the surface impedance `Z_s = −i Z_c cot(kd)`, `Z_c =
√(ρK)`, `k = ω√(ρ/K)`, and the absorption coefficient `1 − |(Z_s − Z_0)/(Z_s + Z_0)|²` at
normal incidence.

*Oblique incidence and diffuse fields.* A plane wave at the angle `θ` from the normal of
the layer keeps its wavenumber `k_0 sin θ` along it and is refracted: across the layer
`k_x² = ρ_n (ω²/K − k_0² sin²θ / ρ_t)`, with the densities `ρ_n` across the layer and `ρ_t`
along it of an anisotropic frame (fibres in layers: the parameters of the two axes of
the image; the same for an isotropic one), `Z_s = −i ω ρ_n / (k_x tan(k_x d))` and the
absorption `1 − |(Z_s cos θ − Z_0)/(Z_s cos θ + Z_0)|²`. In a diffuse field, where the
waves come from every direction, Paris' average `∫ α(θ) sin 2θ dθ / ∫ sin 2θ dθ` over the
angles up to a limit (π/2, or the 78° of practice), by Gauss's quadrature. Checked: a
layer of air itself, whose impedance is `−i Z_0 cot(k_0 d cos θ) / cos θ` and which absorbs
nothing; a frame so resistive that the sound in it travels across the layer (a locally
reacting surface): the absorption of its normal impedance at that angle (1 %); Paris'
closed form for a real impedance `ζ Z_0`, `8/ζ² (1 + ζ − 1/(1 + ζ) − 2 ln(1 + ζ))`, 0.951
at its maximum `ζ = 1.567` (1e-9); at normal incidence the frame along the layer does not
matter.

Checked: the thermal permeability of a slit against its parabola (1e-9) and of a tube
drawn in voxels against `R²/8` (2 %), and against the flow along cylinders, which is the
same problem (0.2 %); square arrays of cylinders, whose tortuosity across them is
Rayleigh's `1 + c` (0.6 %) and whose viscous length is `(1 + c)/2` of the thermal one
(within 1 % at the fraction 0.1, on 32² to 64² voxels; the mean of `E²` over the voxels
next to the walls gives 0.72 for 0.55); simple cubic arrays of spheres, `1 + c/2` and
`2(1 + c/2)/3` (Maxwell: 1 % and 1 to 4 %); the model against the exact responses of slits and of circular
tubes (Zwikker & Kosten; Stinson 1991) over three decades of frequency: the density
within 2.7 % (slits) and 5.1 % (tubes), the bulk modulus within 0.8 % and 1.3 %; its
limits at low and high frequencies; the absorption of a thick layer, that of a half
space of the equivalent fluid. An open-cell foam of 8 % of solid and cells of 0.3 mm
(60³ voxels, 26 s) gives a resistivity of 9.4 kPa s/m², a tortuosity of 1.05 and
`Λ'/Λ` = 2.1.

**Perforated panels.** A perforated panel — a micro-perforated panel over a cavity, a
perforated facing — is a thin layer of the equivalent fluid of its holes (Atalla & Sgard
2007; `perforated_panel`): its porosity the open area, its permeability that of the
layer of its static flow resistance, $k_0 = \eta P t$, and its tortuosity that of its
inertance, $\varphi \ell / t$ — both from the flows through the cell of the plate
(`plate_permeance`, `plate_inertance`, §122; `panel_parameters` gives the parameters in SI
units, with the viscous and thermal lengths $2A/P$ of the sections of its holes). The ends of
the holes are thus those of their exact flows, Sampson's resistance at rest and the
inertance of the potential flow, where Maa's model (1998; `maa_panel`) takes the oscillating
flow in a tube (Crandall) with ends of $0.85d$ for the mass and $\sqrt{2}\,x\,d/(32t)$ for the
resistance, which vanishes at rest. The transfer matrix of the layer carries the impedance
of the cavity, $-iZ_0\cot(k_0 D)$, to its face; its transfer impedance $i\omega\rho t$ tends
to $\eta/P$ at low frequencies (to 10⁻⁶) and to $i\omega\rho_0\ell$ at high ones (to 2·10⁻³ at
10⁸ Hz). With the parameters of straight holes and Maa's ends ($k_0 = \varphi r^2/8$,
$\alpha_\infty = 1 + 0.85d/t$, $\Lambda = r$), the first peak of absorption of a panel of holes
of 0.4 mm through 0.4 mm, 1 % open over 50 mm of air, is Maa's within 0.01 (0.877 and 0.870)
at 725 and 775 Hz. With the parameters of the flows through its cell, its resistance at rest
is $0.55\rho_0 c_0$ (Sampson's ends included: Maa's 0.35 lacks them) and its reactance within
2 % of Maa's from 100 Hz to 4 kHz (ends of 0.70 $r$ each: the lattice and the short holes),
its peak 0.93 at 800 Hz. At an angle $\theta$ the holes carry the sound across the panel
whatever its direction, so that its transfer matrix does not change; the cavity behind is
$-iZ_0\cot(k_0 D)$ partitioned (a honeycomb behind the panel: locally reacting) and
$-i(Z_0/\cos\theta)\cot(k_0 D\cos\theta)$ open, crossed obliquely, and the panel reflects
$(Z\cos\theta - Z_0)/(Z\cos\theta + Z_0)$; the diffuse field is Paris' average over the angles.
The resonance over an open cavity rises as it shortens to $D\cos\theta$ (1.44 and 2.08 times
higher at 45° and 60° for the panel above: $1/\cos\theta$ within 5 %, the mass of the holes
unchanged), and in a diffuse field over a partitioned cavity the panel absorbs 0.70 at its
peak (Maa's: 0.70).
