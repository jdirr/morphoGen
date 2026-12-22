# 162. Sutures: interdigitated seams between bony plates (`models.sutures`)

**The structure.** The bones of the skull and the plates of the turtle carapace meet at
sutures: their edges interdigitate and a seam of unmineralized collagen, some tens of
micrometres thick, joins them. In the red-eared slider turtle the suture zigzags 800 to
1500 µm deep, in segments 150 to 800 µm long that run at 35 to 45° to the normal of the
shell; its unmineralized zone is 50 to 80 µm wide, its collagen fibres cross it obliquely,
and the mineral content of the bone rises away from it (Krauss et al. 2009). The seam lets
the plates move under small loads; when they move further the teeth press on each other
and the joint stiffens (Krauss et al. 2009; Dunlop, Weinkamer & Fratzl 2011): an interface
that lets a stiff material deform (Weinkamer et al. 2013). Sutures loaded in compression
are interdigitated, those loaded in tension flatter (Krauss et al. 2009, citing studies of
the skull).

**The model.** In the cross-section of a suture, $x$ along its line and $y$ across it, the
interface follows a periodic waveform $\Gamma$ of wavelength $\lambda$ and amplitude $A$
(half its height from peak to valley; the interdigitation is $2A$ deep):

* `triangle`: the zigzag, its flanks at $\beta = \arctan(4A/\lambda)$ to the line, its tips
  of angle $\pi - 2\beta$;
* `trapezoid`: flat tips over the fraction $p$ of each half wavelength, the flanks at
  $\arctan(4A/((1-p)\lambda))$ ($p = 1$: square teeth);
* `sine`: $y = A\cos(2\pi x/\lambda)$;
* `jigsaw`: tabs alternately up and down along the line, a circular head of radius $R$ on
  a neck $2a$ wide, the top of the head at $A$ (as the jigsaw interfaces engraved in glass
  reviewed by Libonati & Buehler 2017); the necks rise by $y_a = A - R - \sqrt{R^2 - a^2}$;
* `hierarchical`: self-similar teeth, after the fractal sutures of Li, Ortiz & Boyce
  (2012). The zigzag is cut at its zeros and extrema into straight pieces; each carries
  $q$ (`teeth`) teeth of the next order whose height over their base is that of the first,
  $r = 2A/\lambda$ (the same tip angle), the tooth next to a corner of the order above on its
  convex side, so that the teeth of two pieces never run into the tip they meet at; over
  `orders` orders. All the pieces of an order have one length $l$, and the teeth of the
  last order rise by $r\,l/\sqrt{1/4 + r^2}$; a seam thicker than twice that would bury
  them, and a waveform that crosses itself is refused.

The seam is the set of the points within $w/2$ of $\Gamma$ ($w$: its thickness, normal to
the waveform), the bone of the plates the rest; the bone within $w/2 + g$ of $\Gamma$ may be
split into $k$ bands of their own phases, the peri-sutural gradient of mineral (phases 2,
3, ... from the seam out). The cross-section is extruded along the thickness of the plates,
or along a direction inclined by $i$ toward the normal axis: the distance of a point to the
suture is then its distance to $\Gamma$ in the plane normal to the extrusion, and the trace
of the waveform on a face of the plates is stretched by $1/\cos i$ across the line. Sutures
repeat every $H$ across the line, $H\cos i$ apart normal to their mean planes. A periodic
box holds whole wavelengths along the line and whole spacings across it, and its height
$L$ shifts an inclined suture by a whole number $b$ of spacings, $\tan i = bH/L$ (the
closest to the asked angle): suture $k$ continues across the faces as suture $k + b$, so
that $\gcd(n, b)$ of its $n$ sutures, and as many plates, are distinct. A box that is not
periodic holds one suture through its middle, or the sutures of a spacing over it.

**Exact distances.** The waveforms are made of segments and circular arcs, whose distances
are closed forms (the distance to an arc: $|\,|x - c| - R\,|$ when the direction of $x$
from its centre lies within its sweep, that to its nearer end otherwise), over the copies of
a period within reach. The distance to the cosine is the least of the local minima of
$(x' - x)^2 + (A\cos kx' - y)^2$ over $x'$: sampled at 64 points per wavelength over $x \pm
r$, the two lowest sampled minima are refined by Newton's iterations on the derivative,
safeguarded by bisection, to round-off. The side of a point (which plate it belongs to) is
that of the normal at its foot, or of the pseudonormal (the sum of the normals of the two
pieces) at a corner: it tells the plates apart under the overhanging heads of the jigsaw
too. The implicit functions: $d - w/2$ for the seam, $\max(r_j - d, d - r_{j+1})$ for the
band between $r_j$ and $r_{j+1}$, $w/2 + g - d$ for the bone beyond.

**Labels and fibres.** Each plate is a label (each of its graded bands too), and each piece
of the seam of each suture: a segment, an eighth of a turn of an arc, a sixteenth of the
wavelength of the cosine. The orientation of a piece turns the third axis of a crystal
along its collagen fibres, at `fiber_angle` to its normal toward its tangent, its first
axis along the extrusion, so that a transversely isotropic seam (`Material.hexagonal`)
follows them in the FFT solver (`grains`, `orientations`).

**Arc length and seam fraction.** Per wavelength,

$$l_{\triangle} = 2\sqrt{(\lambda/2)^2 + (2A)^2}, \qquad
l_{\rm trapezoid} = p\lambda + 2\sqrt{\big((1-p)\lambda/2\big)^2 + (2A)^2},$$

$$l_{\sim} = \int_0^\lambda\sqrt{1 + a^2\sin^2\frac{2\pi x}{\lambda}}\,dx
= \frac{2\lambda}{\pi}\sqrt{1 + a^2}\;E\!\left(\frac{a^2}{1 + a^2}\right),
\qquad a = \frac{2\pi A}{\lambda}$$

($\int_0^{2\pi}\sqrt{1 + a^2\cos^2u}\,du = 4\sqrt{1 + a^2}\int_0^{\pi/2}\sqrt{1 -
m\sin^2u}\,du$, $E(m)$ the complete elliptic integral of the second kind), and $\lambda - 4a +
4y_a + 2R\,(2\pi - 2\arcsin(a/R))$ for the jigsaw. Its ratio $l/\lambda$ is the area of
the interface per unit area of its mean plane. The seam of a wavelength takes the area

$$S = w\,l + \frac{w^2}{4}\sum_c\left(\frac{\phi_c}{2} - \tan\frac{\phi_c}{2}\right)$$

over the corners $c$ of turning angle $\phi_c$: at a corner the strips of half-width $\rho =
w/2$ along the two pieces leave a sector $\rho^2\phi/2$ uncovered on the outer side and
overlap on the inner side in a kite of area $\rho^2\tan(\phi/2)$ (its vertices the corner,
the ends of the two normals of length $\rho$ and the crossing of the edges of the strips:
$\frac12\rho^2\,(\tan\frac\phi2(1 - \cos\phi) + \sin\phi) = \rho^2\tan\frac\phi2$). This
holds while the seam is thinner than the radii of curvature of the waveform (the cosine:
$1/(Ak^2)$; the heads: $R$) and reaches no other piece of it; the zigzag loses $\frac{w^2}2
(\tan\beta - \beta)$ per wavelength. The seam fraction is $S/(\lambda H\cos i)$; along a
smooth waveform each graded band of width $g/k$ takes $2(g/k)\,l$ per wavelength
(Steiner's formula).

**Locking of the teeth (Krauss et al. 2009).** Krauss et al. model a suture of pitch $D$,
depth $L$ and gap $w = \epsilon D/2$ in a beam under three-point bending over the span $T$:
each side rotates by $\alpha$ before the teeth touch, at the mid-span deflection

$$2\alpha = \phi - 2\theta, \qquad \theta = \tfrac12\arctan\frac DL, \qquad
\phi = \arctan\frac{D}{(1 - \epsilon)L}, \qquad \Delta = \frac T2\sin\alpha$$

(their Eqs. 1 to 3; $\theta$ the half tooth angle of their sketch, close to the half tip
angle $\arctan(D/2L)$ of the zigzag for slender teeth). The model takes $D = \lambda$, $L =
2A$ and $\epsilon = 2w/\lambda$ (`locking_deflection(span)`); its theory gives $\alpha$ and
$\Delta/T$. The teeth of a thicker seam lock later; without a gap they lock at once.

**Thin seams: the compliance of the plates and their sutures.** Let the bone have the
stiffness $C_b$ (compliance $S_b$), the seam $C_s$, and let $\Sigma$ be the macroscopic
stress. A thin seam is a layer whose faces carry the traction of the bone (equilibrium)
and whose strains in its own plane are those of the bone around it (continuity): on a piece
of normal $n$ its strain is that of the bone plus a jump $\mathrm{sym}(a\otimes n)$, and
the traction condition gives

$$a = (n\cdot C_s\cdot n)^{-1}\,\big(\Sigma - C_sS_b\Sigma\big)\,n.$$

To first order in $w$ the bone keeps the uniform stress $\Sigma$, the stress it has without
the seam, and the compliance gains

$$\Delta\varepsilon = \frac{w}{\lambda H}\int_\Gamma (I - S_bC_s)\,\big(S_b\Sigma +
\mathrm{sym}(a\otimes n)\big)\,ds$$

(the seam replaces bone: $\Delta\varepsilon = f\langle(S_s - S_b)\sigma_s\rangle$ over its
pieces). For a seam far more compliant than the bone, $a \approx (n\cdot C_s\cdot
n)^{-1}\Sigma n$, and the normal and shear compliances of the interface, $w/M_s$ along its
normal and $w/\mu_s$ along its plane for an isotropic seam ($M_s = \lambda_s + 2\mu_s$),
follow from the orientation of each tooth flank:

$$\Delta S = \frac{w}{\lambda H}\int_\Gamma N(n)\left[\frac{n\otimes n}{M_s} +
\frac{I - n\otimes n}{\mu_s}\right]N(n)^{T}\,ds,$$

$N(n)$ the matrix of $a \mapsto \mathrm{sym}(a\otimes n)$ (Voigt notation; its transpose
gives the traction $\Sigma n$). For the zigzag, flanks of normals $(\mp\sin\beta,
\cos\beta)$, each $\lambda/(2\cos\beta)$ long per wavelength:

$$\Delta S_{yyyy} = \frac wH\left(\frac{\cos^3\beta}{M_s} + \frac{\cos\beta\sin^2\beta}
{\mu_s}\right),\quad
\Delta S_{xxxx} = \frac{w}{H\cos\beta}\left(\frac{\sin^4\beta}{M_s} +
\frac{\sin^2\beta\cos^2\beta}{\mu_s}\right),\quad
\Delta S_{\gamma_{xy}} = \frac{w}{H\cos\beta}\left(\frac{\sin^22\beta}{M_s} +
\frac{\cos^22\beta}{\mu_s}\right),$$

and $\Delta S_{xxyy} = \frac wH\cos\beta\sin^2\beta\,(1/M_s - 1/\mu_s) < 0$: a tension
across the suture loads steep flanks in shear, little but over their whole length, and
they close up along the line; a shear along the line loads them in shear too, fully, over
their length $1/\cos\beta$. At $\beta = 45°$ the compliances across and along the line are
equal, and the ratio of the shear compliance to the tensile one, $M_s/\mu_s$ (3.5 for
$\nu_s = 0.3$) for a flat seam, is $4/(1 + M_s/\mu_s) = 0.89$; steep teeth make the suture
stiff across its line and compliant in shear along it (the ratio 14.5 at $\beta = 76°$).
These limits agree with the implemented form for a seam $10^6$ times more compliant than
the bone to 0.1 to 1 % (3.6 % across the suture at 76°, where the seam takes 2 % of the
volume and its own terms count).

The model computes two closed forms of this kind (`interface_compliance(bone, seam)`, or
`thin_seam_compliance` for any pieces, the seam turned by its fibres when its material is
oriented), integrated exactly over the segments and by quadrature over the arcs and the
cosine:

* `uniform_stress`: the least complementary energy of the fields in which the bone carries
  a uniform stress and each piece of the seam the stress of a layer of its orientation
  (the traction of the bone on it, its stresses in its own plane free). These fields are
  statically admissible but at the corners of the seam, where pieces of two orientations
  meet: the form bounds the compliance from above, to the corners (an area of order $w^2$
  each). To first order in $w$ it is the expansion above;
* `uniform_jump`: the least energy of the fields in which the bone strains uniformly and
  the two plates of each suture move apart by one jump $U$, each piece of the seam strained
  by $\mathrm{sym}(U\otimes n)/w$: kinematically admissible but at the corners, a bound from
  below. For a compliant seam the interface stiffnesses of the pieces add, $\bar K =
  \frac1\lambda\int_\Gamma n\cdot C_s\cdot n\,ds/w$, and the plates move as rigid bodies:
  $\Delta S = N(m)\,\bar K^{-1}N(m)^T/H$ ($m$ the normal of the mean plane).

Both are exact for a flat seam, a laminate: their fields contain its solution. Along a
waveform the jumps of the first field differ from flank to flank; the bone must make up the
difference over a tooth, at a cost of relative order $\kappa = (E_b/\mu_s)(w/l_f)$ ($l_f$
the length of a flank): the compliance lies between the two forms, near the first when
$\kappa \ll 1$ (the limit $w \to 0$ at a given contrast) and near the second when $\kappa
\gg 1$ (rigid teeth, the turtle's regime: $\kappa \approx 2.6$ for its suture, $E_b/E_s =
40$, $w = 17$ µm, flanks of 700 µm).

**Checked** (`tests/test_sutures.py`, 24 tests, 8 s). The distances to the five waveforms
against dense samplings of them (within half their spacing), those to the zigzag against
an independent computation (to $2\cdot10^{-16}$); the sides against the parity of the
crossings of a ray. The arc lengths: the zigzag and the trapezoid to $10^{-14}$, the cosine
(elliptic integral) against a quadrature to $10^{-11}$, the jigsaw to $10^{-12}$. The seam
areas against Monte Carlo ($4\cdot10^5$ points, $w = 0.03\lambda$): zigzag +2.4, trapezoid
+1.6, cosine +0.4, jigsaw +0.1, hierarchical (three orders) +0.6 standard errors, the zigzag
+0.04 at $2\cdot10^7$ points; the corners of the zigzag take $\frac{w^2}{2}(\beta -
\tan\beta)$. Krauss et al.'s turtles, $T = 10$ mm and $\epsilon = 0.15$: $D = 230$ µm, $L =
1400$ µm: $\theta = 4.665°$, $\phi = 10.939°$, $\alpha = 0.805°$, $\Delta = 70.2$ µm; $D =
400$ µm, $L = 1000$ µm: $\theta = 10.901°$, $\phi = 25.201°$, $\alpha = 1.700°$, $\Delta =
148.3$ µm: the 4.7, 11, 0.8°, 70 µm and 11, 25, 1.7°, 150 µm printed. A periodic box of two
sutures inclined to $\tan i = 0.8$ (one cycle, one plate): its phases and labels periodic
along the three axes, its seam fraction against Monte Carlo; the plates of a box of two
sutures normal to it on their sides; the level set of the seam its distance less $w/2$; the
graded bands of a cosine, $2(g/k)\,l$ each, against Monte Carlo ($3\cdot10^5$ points, within
four standard errors), its implicit functions negative in their phase only; the shoulders
of the jigsaw heads in the other plate; the pieces of the hierarchical teeth of one length,
$4(2q)^{N-1}$ of them; the fibres at `fiber_angle` to the normals of the pieces, normal to
the extrusion.

The thin-seam forms against the FFT solver (bone $E = 20$, $\nu = 0.3$; seam $\nu = 0.3$;
the compliance of the seam $\Delta S = S - S_b$ on the diagonal: tension across the suture,
shear along its line, tension along it):

* a flat seam ($w = \lambda/16$): both forms equal the exact laminate (Backus 1962) to
  $10^{-10}$, normal to the box or inclined at 45°, and the FFT solver (8 × 128 voxels,
  the faces of the seam on those of the voxels) to $10^{-13}$;
* square teeth ($p = 1$, $A = \lambda/4$, $w = \lambda/16$; 128 × 128 voxels, every face of
  the seam on those of the voxels): $\Delta S_{\rm FFT}$ lies between the two forms within
  3 %, the corners of the seam (a fraction $w/\lambda$ of it) fitting neither field. Its
  position between them, $(\Delta S_{\rm FFT} - \Delta S_{\rm jump})/(\Delta S_{\rm stress} -
  \Delta S_{\rm jump})$, rises as the seam stiffens: 0.23, 0.15, 0.15 for $E_s = 0.2$
  (rigid teeth), 0.40, 0.39, 0.46 for $E_s = 1$, 1.02, 0.79, 0.95 for $E_s = 10$ (1.02:
  0.2 % above the uniform-stress form; over other depths, contrasts and offsets of the teeth
  on the voxels the excursions reached 2.4 % at $w = \lambda/16$ and 1.6 % at
  $\lambda/32$);
* a zigzag at 45° ($A = \lambda/4$, $w = \lambda/16$, $E_s = 1$, 128 × 128 voxels): the
  voxel staircase of the flanks, measured on a flat seam at 45° on the same voxels against
  its exact laminate, gives 91 % of the compliance of the seam (and 97 % of its volume);
  within that error and the corners, $\Delta S_{\rm FFT}$ lies between the forms: 0.735,
  0.824 and 0.313 times the uniform-stress form, 1.045, 1.126 and 4.90 times the
  uniform-jump form; the first gives the same compliance across and along the line (the
  flanks at 45° to both), the second almost none along it (0.09 of that across), the FFT
  0.43. The teeth even out the seam: the ratio of its shear compliance to its tensile
  compliance, 3.5 flat, is 1.10 (uniform stress), 1.14 (uniform jump) and 1.23 (FFT).

Beyond the tests, over zigzags of $\beta = 26.6°$ and 45°, $w = \lambda/16$ and
$\lambda/32$ and $E_s/E_b$ from 0.01 to 0.5, the position of the FFT across the suture runs
from about 0 at $\kappa = 11$ to 29 (−0.09 to +0.06, within the error of the voxels) to
0.83 at $\kappa = 0.23$, rising as $\kappa$ falls, and the voxel fractions of the seams of
inclined flanks differ from the exact ones by 0.6 to 2.7 %. In the
template of the turtle suture (a pitch of 230 µm, 1400 µm deep, $w = 17.25$ µm, $E_b/E_s =
40$, flanks at 85°) the two forms bracket the FFT closely across the suture, 16.66 and 16.91
GPa for 16.74 GPa, the flanks being nearly parallel; the suture is stiffer across its line
than a flat seam of the same thickness (16.21 GPa) though it holds twelve times as much
seam, and far softer along it (9.05 GPa against 19.84).
