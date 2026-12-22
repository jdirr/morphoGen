# 124. Panels: their sound transmission (`homogenization.acoustics`)

**The infinite panel.** A panel — a plate, a laminate, a sandwich panel — between two
half-spaces of a fluid of density $\rho_0$ and sound speed $c_0$: a plane wave at the angle
$\theta$ from the normal, along the direction $\varphi$ of the plane, drives it at the trace
wavenumber $k = k_0\sin\theta$, $k_0 = \omega/c_0$. Its deflection $w$ and its rotations
$\psi_n$, $\psi_t$ along and across the wave (Mindlin's plate, 1951) obey, its curvatures
$\kappa_{nn} = -ik\psi_n$ and $2\kappa_{nt} = -ik\psi_t$ and its shear strains $\gamma_n =
-ikw + \psi_n$, $\gamma_t = \psi_t$,

$$-ik M_{nn} - Q_n + \omega^2 I \psi_n = 0, \qquad -ik M_{nt} - Q_t + \omega^2 I \psi_t = 0,
\qquad -ik Q_n + p + \omega^2 m w = 0,$$

$M = D\kappa$, $Q = F\gamma$ ($D$ and $F$ turned to the axes of the wave, $D (1 + i\eta)$ and
$F (1 + i\eta)$ with the loss factor $\eta$), $m$ the mass per unit area and $I$ the rotary
inertia; an unsymmetric panel has its membrane forces of the wave condensed out ($N_{nn} =
N_{nt} = 0$, $e_{tt} = 0$: $D - B_f^T A_{ff}^{-1} B_f$). The pressure per unit deflection
$S = p/w$ gives the impedance $Z = S/(i\omega)$ and the transmission

$$\tau(\theta, \varphi) = \Big|1 + \frac{Z\cos\theta}{2\rho_0 c_0}\Big|^{-2}, \qquad
\mathrm{TL} = -10\log_{10}\tau$$

(`panel_transmission`; Cremer 1942; Fahy & Gardonio 2007). An isotropic panel has $S = F k^2
(D k^2 - \omega^2 I)/(D k^2 + F - \omega^2 I) - \omega^2 m$: its bending and its shear in
series; rigid in shear (`shear=None`), Kirchhoff's $D k^4 - \omega^2 I k^2 - \omega^2 m$. The
thick faces of a sandwich bend about their own middles in parallel with the rest, which the
shear of the core softens (Allen 1969): with $D_f$ their part of $D$ (`faces`), $S = D_f k^4 +
F k^2 (D_0 k^2 - \omega^2 I)/(D_0 k^2 + F - \omega^2 I) - \omega^2 m$, $D_0 = D - D_f$ — the
panes of a laminated glass, decoupled by their interlayer, bend alone once it shears
freely; and `loss` may damp the bending and the shear apart (a stiff sheet, a damping core). At
normal incidence the mass law, $\tau = 1/(1 + a^2)$, $a = \omega m/(2\rho_0 c_0)$. The waves of
bending along the panel coincide with the trace of the sound above the critical frequency
$c_0^2/(2\pi)\sqrt{m/D}$, at $\sin^2\theta = f_c/f$, where only the damping holds the sound
back, $\tau = 1/(1 + \eta\omega m\cos\theta/(2\rho_0 c_0))^2$; a panel soft in shear turns its
waves into shear waves of speed $\sqrt{F/m}$, which coincide with no sound when slower than
it (the panels of Kurtze & Watters 1959). A diffuse field averages $\tau$ over the angles
with the weight $\sin 2\theta$ (Paris), up to a limit (78°, the field incidence, or 90°),
and over the directions of the plane for an anisotropic panel (16 points of Gauss): in
$v = \cos^2\theta$, a thousand midpoints and 200 nodes geometric down to $v = 10^{-14}$ —
a heavy panel lets the most sound through at grazing incidence, the random incidence mass
law $\ln(1 + a^2)/a^2$ —, the five cells around the peak of each frequency, a coincidence
narrower than the cells when the panel is little damped, integrated again by 64 points.

**From the homogenized plate.** `plate_stiffness(..., shear=True)` gives $D$ and $F$, and with
the densities of the materials the `mass` per unit area and the `rotary_inertia` about the
middle of the plate (`mass_moments`, the integrals of $\rho$, $\rho(z - z_r)$, $\rho(z -
z_r)^2$ over the cell per unit area, by the rule of degree 3); `transmission_parameters`
turns them into the arguments of `panel_transmission` in SI units (`unit`, `stress_unit`,
`density_unit`: millimetres and gigapascals, `1e-3` and `1e9`; $D$ in GPa mm³ is then in
N m), the membrane stiffness and the coupling of an unsymmetric plate with them.

**A single number.** The weighted sound reduction index $R_w$ of ISO 717-1 rates a panel
between two rooms: its transmission loss in the 16 bands of a third of an octave from 100 Hz
to 3150 Hz (`band_loss`: the transmission, not the decibels, averaged over seven
frequencies across each band), the reference curve moved by steps of 1 dB as high as the
sum of its excess over the loss stays within 32 dB, $R_w$ its value at 500 Hz
(`weighted_reduction`; a flat loss of 30 dB has $R_w = 30$, the reference curve raised by
3 dB $R_w = 57$). The tool *Plate stiffness* of the interface, with the densities of the
phases and the units of the lengths and of the moduli, gives the mass of the plate, its
critical frequency, its $R_w$ in a diffuse field up to 78° and the figure of its
transmission loss with the reference curve; in the runs the property `plate_sound`
(`plates.panel_sound`, the units and the losses in `homogenization.sound`) gives `mass`,
`critical1`, `critical2`, `Rw` and the losses `TL100` ... `TL3150` of the bands, RVE
properties of the ensemble studies (the $R_w$ of random cores).

**Checked** (`tests/test_acoustics.py`). The mass law at normal incidence to round-off; the
random incidence mass law of a limp panel within 10⁻⁴; Cremer's transmission at the
coincidence, and the critical frequency; the diffuse transmission of a plate against an
adaptive quadrature within 0.02 dB, of losses of 0.01 and 0.001; the closed form of
Mindlin's isotropic panel with its rotary inertia to round-off; a panel rigid in bending, a
membrane tensioned by $F$, its shear waves at half the speed of sound coinciding with none:
above the mass law of a panel lighter by $F/c_0^2$ at every angle, a hundred times below
the transmission of a plate of the same bending at the plate's coincidence; an
orthotropic panel bending along $\varphi$ by $D_{11}c^4 + 2(D_{12} + 2D_{66})c^2s^2 +
D_{22}s^4$ to round-off, turned by a quarter of a turn as before; an unsymmetric panel,
$D_{11} - B_{11}^2/A_{11}$ along $x$; thick faces as Allen's sandwich to round-off, their
two limits the plate of the whole $D$ (a core rigid in shear) and the faces alone (a core
that shears freely). A laminated glass of the recipes of the how-to (3 mm, 0.76 mm of PVB,
3 mm, the glass and the PVB damped apart) has $R_w = 34$ dB, a pane of 6.76 mm 30 dB, its
coincidence dip in the band of 2 kHz. The mass moments of a homogeneous plate ($\rho h$,
$\rho h^3/12$) and of a bimetal, to round-off (`tests/test_plates.py`).
