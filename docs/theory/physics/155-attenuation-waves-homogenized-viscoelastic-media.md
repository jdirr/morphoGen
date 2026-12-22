# 155. Attenuation of waves in homogenized viscoelastic media; damped Bloch waves (`homogenization.attenuation`, the property `wave_attenuation`)

**The homogenized medium.** At the angular frequency $\omega$ (the time dependence
$e^{i\omega t}$), the problem of the cell without inertia gives the effective complex
stiffness $C^*(\omega)$ of viscoelastic phases (§62): the regime of wavelengths much longer
than the cell. With the mean density $\bar\rho = \langle\rho\rangle$ (pores weigh nothing),
the homogenized medium $\operatorname{div}(C^* : \nabla u) + \omega^2 \bar\rho\, u = 0$ carries
the plane waves $u = p\, e^{i(\omega t - k\, n\cdot x)}$ of the Christoffel problem

$$
\Gamma^*(n)\, p = M^* p, \qquad \Gamma^*_{ik} = C^*_{ijkl}\, n_j n_l, \qquad
M^* = \bar\rho\, \omega^2 / k^2 .
$$

$\Gamma^* = N C^* N^T$ in Voigt's notation ($N$ the $3 \times 6$ matrix of $n$) is complex
symmetric; its eigenvalues are the moduli of the three waves: the quasi-longitudinal one,
whose polarization is nearest to $n$, and the two quasi-transverse ones ($K^* + \frac43 G^*$
and $G^*$ twice in an isotropic medium). The loss $\operatorname{Im} M^* \ge 0$ (the work of
a cycle is dissipated), so that the root $k = \omega \sqrt{\bar\rho / M^*}$ of positive real
part has $\operatorname{Im} k \le 0$: the wave decays along $n$. Its phase velocity
$v = \omega / \operatorname{Re} k$, its attenuation $\alpha = -\operatorname{Im} k$ (nepers
per unit length; 8.686 dB a neper), its inverse quality factor
$Q^{-1} = \operatorname{Im} M^* / \operatorname{Re} M^*$ and its loss per wavelength
$\alpha\lambda = 2\pi\alpha / \operatorname{Re} k$; for weak losses
$k \approx (\omega / v)(1 - i / 2Q)$, $\alpha \approx \omega / 2Qv$ and
$\alpha\lambda \approx \pi / Q$ (Carcione 2015). The entries of the property `wave_attenuation` are those of
the P and S waves of the isotropic part of $C^*$ (its bulk and shear moduli, §62), at each
frequency.

**Its limit.** The homogenized medium does not scatter: its attenuation is that of the
dissipation alone. The next orders of the homogenization of waves add a dispersion and a
scattering of relative order $(kL)^2$, $L$ the period: the waves of the cell itself tell
where the homogenized ones stop holding.

**Damped Bloch waves.** A cell periodic along the axis $e$ (period $L$) and across it guides
the Bloch waves $u(x + L e) = \lambda\, u(x)$, $\lambda = e^{-ikL}$, of zero wavenumber across
the axis. Its finite elements (the stiffness $K^*(\omega)$ of the laws of the phases at
$\omega$, the consistent mass $M$) give the dynamic stiffness $D = K^* - \omega^2 M$, periodic
across the axis (the map of §11 on the faces parallel to it), condensed on its faces normal to
the axis, left and right:

$$
\begin{pmatrix} f_L \\ f_R \end{pmatrix} =
\begin{pmatrix} D_{LL} & D_{LR} \\ D_{RL} & D_{RR} \end{pmatrix}
\begin{pmatrix} q_L \\ q_R \end{pmatrix}, \qquad
D_{BB} - D_{BI} D_{II}^{-1} D_{IB} .
$$

The next cell continues the displacement, $q_R = \lambda q_L$, and balances the forces,
$f_R = -\lambda f_L$:

$$
\big(\lambda^2 D_{LR} + \lambda (D_{LL} + D_{RR}) + D_{RL}\big)\, q_L = 0 ,
$$

a quadratic eigenproblem solved through its companion pencil, twice the size of a face
(Mace et al. 2005; Waki, Mace & Brennan 2009, who weigh its conditioning). $D$ is symmetric:
the eigenvalues come in pairs $(\lambda, 1/\lambda)$, the waves going forward and back. Of each
pair the one that decays along $e$, $|\lambda| < 1$, is kept, or on the unit circle (no loss)
the one of positive phase velocity; $k = i \ln\lambda / L$, its real part in the first
Brillouin zone, and $\alpha = -\ln|\lambda| / L$. At low frequency the least attenuated waves
are the three plane waves, whose mean displacement over the face is their polarization; the
other waves, evanescent, move the face about it: their coherence
$|\langle q \rangle| / \langle |q|^2 \rangle^{1/2}$ (the means by the mass matrix of the face,
whose corner functions integrate to zero on 6-node triangles) is small. The P (S) wave is
the least attenuated coherent one (coherence above one half) whose mean displacement is
nearer to the axis than across it (farther). Each frequency
factorizes the interior of the cell and solves a dense eigenproblem of twice the degrees of
freedom of a face: cells of a few thousand nodes.

**Rytov's laminate.** Across layers of thicknesses $h_i$, the state $(u, \sigma)$ is carried
by

$$
T_i = \begin{pmatrix} \cos k_i h_i & \sin(k_i h_i) / \omega Z_i \\
-\omega Z_i \sin k_i h_i & \cos k_i h_i \end{pmatrix}, \qquad
k_i = \omega\sqrt{\rho_i / M_i}, \quad Z_i = \sqrt{\rho_i M_i},
$$

complex for viscoelastic layers, $\det T_i = 1$; the Bloch multipliers of a period are the
eigenvalues of $T = T_n \cdots T_1$, $\lambda + 1/\lambda = \operatorname{tr} T$ (Rytov 1956;
§44 for elastic layers). At long wavelengths $k \to \omega \sqrt{\bar\rho \sum_i f_i / M_i}$,
the Reuss mean of the wave moduli: that of the homogenized laminate across its layers. Where
$|\operatorname{tr} T| > 2$ in an elastic laminate, $\lambda$ is real: a band gap, where the
wave decays without loss.

**What runs here.** Against Rytov: a period of two layers normal to $x$ (5/8 of a
viscoelastic phase, 3/8 of an elastic one), sixteen cubes of 10-node tetrahedra along it, give the
damped P and S Bloch waves of the transfer matrices to $10^{-7}$ at three frequencies, the
three plane waves of coherence 1, the next one below one half; with 4-node elements the
error, below $2 \times 10^{-4}$, falls as $h^2$ (a ratio of 4.0 from 16 to 32 cubes). In
the first band gap of an elastic laminate (halves of stiffness ratio 20 and density ratio
3), $\lambda$ is real and negative and its attenuation is Rytov's to $10^{-5}$, where the
homogenized medium has none.

A polymer ($E$ = 3 GPa, $\nu$ = 0.35, $\rho$ = 1.2 g/cm³; shear relaxations of strengths
0.3, 0.3 and 0.2 at 0.1, 1 and 10 µs, a bulk one of 0.2 at 1 µs) holding 30 % of glass
spheres ($E$ = 70 GPa, $\nu$ = 0.22, $\rho$ = 2.5 g/cm³; hard-core, of radius 0.18 mm in a
periodic cube of 1 mm, 12³ voxels, 10 368 4-node tetrahedra): its homogenized waves at nine
frequencies from 0.01 to 100 rad/µs take 51 s. From the relaxed to the unrelaxed regime the
P velocity rises from 2.13 to 2.66 km/s, the S one from 1.02 to 1.49 km/s. The glass halves
the loss of the S wave and flattens its peak ($Q^{-1}$ at most 0.187, against 0.438 for the
polymer alone) but adds to that of the P wave at low frequencies (0.018 against 0.014 at
0.01 rad/µs, 0.092 against 0.084 at 0.1 rad/µs): around the stiff spheres, the compression
of the composite shears the polymer, whose shear is the lossier mode. This small cell is not
isotropic: its S moduli along the three axes differ by 12 % at low frequency (2.5 % at
high frequency, where the contrast falls) — what the statistics of RVEs (§13) weigh.

Along $x$, the damped Bloch waves of the same cell (eight waves at four frequencies, 58 s,
the factorization of its complex interior first) agree with the homogenized plane waves at
long wavelengths and part from them as $(kL)^2$: the relative gap of $k$ is
$1.3 \times 10^{-5}$, $8.3 \times 10^{-4}$, $6.5 \times 10^{-3}$ and $2.4 \times 10^{-2}$
for the P wave at $kL$ = 0.044, 0.40, 1.14 and 2.26 (about $0.005\,(kL)^2$), and
$2.6 \times 10^{-5}$, $1.5 \times 10^{-3}$ and $1.7 \times 10^{-2}$ for the S wave at
$kL$ = 0.094, 0.80 and 2.26 (about $0.003\,(kL)^2$). At $kL \approx 2.3$ the Bloch P wave is
27 % more attenuated than the homogenized one (the S wave 10 %): the dynamics of the cell —
the inertia of the glass, the approach of the edge of the first Brillouin zone — which the
homogenized medium ignores. At 6 rad/µs the S wave has $kL$ = 4.4 > π: its Bloch wavenumber
folds back into the first zone, and no homogenized medium describes it. The coherence of the
three plane waves stays above 0.95 up to $kL \approx 2.3$, that of the next waves between
0.15 and 0.57.
