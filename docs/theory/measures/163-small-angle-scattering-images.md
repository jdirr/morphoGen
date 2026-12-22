# 163. Small-angle scattering of images: the T parameter of bone (`analysis.scattering`)

**The intensity.** A two-phase medium, the indicator $\chi$ of a phase of volume fraction
$\varphi$ and a contrast $\Delta\rho$ of scattering length density with the rest, scatters
per unit volume the intensity
$I(\mathbf q) = \frac{\Delta\rho^2}{V}\left|\int_V (\chi(\mathbf x) - \varphi)\,
e^{-i\mathbf q\cdot\mathbf x}\,d\mathbf x\right|^2$, the Fourier transform of its covariance
less $\varphi^2$ (Debye, Anderson & Brumberger 1957). On a periodic image of $N$ voxels of
volume $v$, at the wavevectors $\mathbf q = 2\pi\mathbf k/L$ of the box,
$I(\mathbf q) = \Delta\rho^2 \frac{v}{N}\,|\mathrm{FFT}(\chi - \varphi)|^2$, averaged in
shells of $q = |\mathbf q|$ from $2\pi/L$ to the Nyquist wavenumber $\pi/h$. Its integral
over reciprocal space is the invariant
$Q = \int I\,d^3q/(2\pi)^3 = \Delta\rho^2\varphi(1-\varphi)$, exact on the voxels
(Parseval), and $J = \int_0^\infty q^2 I(q)\,dq = 2\pi^2 Q$ for the spherical average. At
large $q$ an interface of area $S$ per unit volume gives Porod's law
$I(q) \simeq P/q^4$, $P = 2\pi\Delta\rho^2 S$ (Porod 1951): the constant is the mean of
$q^4 I(q)$ between 0.12 and 0.3 times $\pi/h$, features of ten voxels and more, below the
staircase of the voxels, which scatters too. An image that is not periodic is multiplied by
a Hann window, its edges otherwise scattering as interfaces.

**The T parameter.** $T = 4J/(\pi P) = 4\varphi(1-\varphi)/S$ is a mean thickness of the
phases (Fratzl et al. 1991; Fratzl 1994, Eq. 15): that of plates at $\varphi = 1/2$, the mineral particles
of bone in their collagen (Fratzl 2003; Fratzl & Weinkamer 2007), measured on a curve as on
an image (`T`, from the invariant and Porod's constant; `T_surface`, from the volume
fraction and the Crofton estimate of $S$). For the randomly coloured cells of a
tessellation, the walls between cells of different colours are $2\varphi(1-\varphi)$ of all
the walls, $S_{\text{cells}}$ per unit volume, and $T = 2/S_{\text{cells}}$ whatever
$\varphi$: needles at small $\varphi$ that merge into plates as it grows, the same $T$
(Fratzl 1994: $T = 1/\sqrt c$ for the cells of $c$ Poisson germs per unit area of a
section).

**Detectors.** The detector of a beam along an axis sees, at small angles, the intensity at
the wavevectors normal to it (the plane $k_{\text{axis}} = 0$ of the spectrum), and its
azimuthal profile the orientation of anisotropic particles (Fratzl 2003): fibres scatter
in a streak normal to their axis, from which the tilt of the cellulose fibrils of wood
is read (Lichtenegger et al. 1999).

Checked (`tests/test_scattering.py`): the invariant to $10^{-10}$ and $J$ within 6 % on
64 voxels (the shells stop at the Nyquist wavenumber of the axes); for coloured Voronoi
cells of Poisson germs ($S_{\text{cells}} = 2.9105\,\lambda^{1/3}$) at $\varphi$ = 0.3 and
0.5, $T$ within 2 % of $2/S_{\text{cells}}$ (0.864 and 0.865 against 0.866 for
$\lambda = 0.5$ on $120^3$ voxels) and Porod's surface within 2 % of
$2\varphi(1-\varphi)S_{\text{cells}}$; Boolean spheres of lognormal radii (the oscillations
of the form factor of equal spheres averaged out), Porod's surface within 5 % of the
Crofton estimate of the realization and 8 % of the closed form; fibres along $x$, a streak
along $q_y$ with more than 90 % of the intensity within 10° of it for a beam along $z$, a
ring for a beam along the fibres; a windowed image within 10 % of $T$.
