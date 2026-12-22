# 151. Homogenization of strands: tension, torsion and bending of a periodic cell (`homogenization.strands`)

The beam behaviour of a strand — its stiffnesses in tension and torsion and their coupling,
its bending, hysteretic under friction — comes from a cell of the strand periodic along its
axis (Saadat & Durville 2023), its wires beams of deformable sections (§149) in contact and
friction (§150).

**The cell.** The wires of a strand periodic over the length $L$ of the cell (§148), each
a fibre of quadratic elements along its helix (24 per lay length, at most four diameters
long), its directors the unit normal toward the axis and the binormal. The end of a wire at
the face $z = L$ is the start of another wire of its layer (or of itself) translated by
$L$: the joints of the cell.

**Macroscopic strains.** The strand deforms as a beam: an axial strain $\varepsilon$ and
the curvatures $k = (\kappa_1, \kappa_2, \tau)$ about the axes $x$, $y$, $z$ ($\tau$ the
twist), uniform along it, carry each section of its axis onto the next by a screw motion;
over the cell, $x \mapsto Rx + d$ with $R = \exp(L[k]_\times)$ and $d = (1 + \varepsilon)
\int_0^L \exp(s[k]_\times)\,e_3\,ds$ (the axis a helix, a circle or a straight line). The
periodic conditions tie the end of each wire to the start of the next by that motion, $x_e
= Rx_s + d$ and $g_e = Rg_s$, exact at finite strains: the fluctuations are periodic.

**Averaging conditions.** The conditions leave free the motions that keep the screw: the
cell may slide toward the centre of its curvature, which shortens its arc under a tension
$N$ and lowers its energy by $N\kappa L$ per unit of the slide — the curvature would no
longer be that of the axis through the centroids. Lagrange's multipliers hold the centroid
of the first section (weighted by the areas of the wires) on the axis. Without friction each
layer slides along its helices and turns about the axis on the layers below at no cost, and
a straight wire spins about itself: the mean slide and turn of the first section of each
layer, and the spin of the core, are held at zero too — the slides of bending, which vary
around the strand, stay free. (Saadat & Durville damp the rigid motions by a viscosity.)

**Resultants.** The axial force and the moments are the virtual work of the forces that the
ends of the wires transmit through the conditions, per unit length: $N = (1/L)\sum f\cdot
\partial u_e/\partial\varepsilon$, $M_i = (1/L)\sum f\cdot\partial u_e/\partial k_i$, and of
the contacts across the faces, whose images move with the strains, $(1/L)\sum \nabla_X
\Pi\cdot\partial X/\partial k_i$ ($X = S^g x$ a particle carried by the image $g$): for an
elastic cell, the derivatives of its energy per unit length (without the second term, the
side contacts of a closed layer, whose normals turn about the axis, leave the coupling of
tension and torsion unsymmetric).

**Tangent.** The tangent stiffness $\partial(N, M)/\partial(\varepsilon, k)$ at a state
(Saadat & Durville 2023, eq. 63, the condensation of the tangent of the cell) by central
differences of the equilibria of the cell under small changes of its strains, its contact
elements and their slips held: that of the elastic potential of the elements, symmetric
without friction; with friction, the mean of the stiffnesses of loading and unloading. The
differences of steps of the whole algorithm would mix the stiffness with the changes of
the elements between two fixed points.

**Thin rods.** `thin_rod_strand` gives the linear stiffness from the thin-rod theory of the
helical wires (Costello 1990): a wire of lay angle $\beta$ on a helix of radius $r$ strains
by $\xi = \varepsilon\cos^2\beta + r\tau\sin\beta\cos\beta + (\Delta r/r)\sin^2\beta$ ($\Delta
r$ the contraction of the layers below and of the wire itself by Poisson's effect); its
helix changes its curvature $\sin^2\beta/r$ and its torsion $\sin\beta\cos\beta/r$, so that
its tension $T = EA\xi$, its bending and twisting moments $G' = EI\Delta\kappa$ and $H =
GJ\Delta\tau$ and Love's shear force $N' = H\kappa - G'\tau$ give the force and the torque on
the strand, $F = \sum (T\cos\beta + N'\sin\beta)$ and $M = \sum (Tr\sin\beta - N'r\cos\beta +
H\cos\beta + G'\sin\beta)$. Papailiou's bounds of the bending stiffness: the wires sliding
freely, $EI_{min} = EI_{core} + \sum EI_{wire}\cos\beta$; stuck together, $EI_{max} =
EI_{min} + \sum E A_{wire} y^2\cos^3\beta$ ($y$ the distance of a wire from the neutral
axis).

**The strand of Utting & Jones** (a core of 2.675 mm and six wires of 2.59 mm at a lay
length of 228.44 mm, $E$ = 210 GPa, $\nu$ = 0.3; the 1-layer cell of Saadat & Durville). The
cell of one period, 38.07 mm, without friction, its tangent under a tension of $10^{-4}$:
$k_{\varepsilon\varepsilon}$ = 30.14 MN against 30.30 by the thin rods (−0.5 %),
$k_{\varepsilon\tau} = k_{\tau\varepsilon}$ = 19.33 MN mm (symmetric within $10^{-9}$; the
thin rods 18.5 and 19.5), $k_{\tau\tau}$ = 56.7 MN mm² (56.1, +1.1 %), the bending 52.32 MN
mm² (Papailiou's $EI_{min}$ 52.52, −0.4 %). Bent under a tension of 30.2 kN without
friction: 51.7 MN mm² at every curvature from $2\times 10^{-7}$ to $10^{-4}$ mm⁻¹. With
friction ($\mu$ = 0.2): stiff at first (316 MN mm² up to $2\times 10^{-6}$ mm⁻¹, every wire
stuck; $EI_{max}$ = 409, the reversible slips of the regularized friction its compliance),
then sliding toward $EI_{min}$ (51.85 from $10^{-4}$, −1.3 %); taken back to zero curvature,
a moment of −2.4 N m is left: the hysteresis of the bending of strands.

**Two layers** (Saadat & Durville: twelve wires of 2.59 mm at 456.88 mm on the strand
above, the same period). Laid the other way (S), each outer wire crosses those below at
points, every 25 mm, which the contact finds exactly: $k_{\varepsilon\varepsilon}$ = 80.81
MN against 81.49 (−0.8 %), $k_{\tau\tau}$ = 243.3 MN mm² against 241.4 (+0.8 %), the
coupling −57.04 MN mm against the mean −57.51 of the thin rods (−0.8 %), alike with twice
the elements. Laid the same way (Z), the outer wires run nearly parallel to those below
(their lay angles 8.17° and 8.24°) and rest on their crowns only every 76 mm, two cells
apart: between, they sag toward the axis under their tension ($p\,\ell^4/384EI$, a hundredth
of a millimetre, against the contraction $\nu r\varepsilon$ of a ten-thousandth that the thin
rods assume) and the strand is 8.5 % softer in tension, 5.7 % in torsion than the thin rods
— the continuous support of the layers that the thin rods assume fails. A strand of finer
wires laid at 18° (1+6+12 of 0.5 mm, lay lengths 20 and 40 mm crossing): 4 % softer in
tension than the thin rods, as its 1+6 alone (3 %): at such lay angles the beams with
deformable sections and the linearized thin rods part by a few percent; the stiffness of the
contacts (relative to $E h$) of 1, 10 and 100 brings it from 0.94 to 0.96 (point contacts:
the penalty, not Hertz's law, gives their compliance).

The template `strand` (the two layers crossing, $\mu$ = 0.2, a tension of $10^{-3}$, a
cycle of bending to $\pm 10^{-4}$ mm⁻¹): $k_{\varepsilon\varepsilon}$ −0.6 %, $k_{\tau\tau}$
+2.9 % (the wires stuck), the bending 1.87 GN mm² stuck, 0.91 over the first step, 0.135
(0.96 $EI_{min}$) sliding, the loop of the hysteresis closed after one cycle.

Validated in `tests/test_beams.py`: two beams crossing at right angles, the contact at the
exact crossing and its force that of the supports; the screw motions; the cell of the
strand of Utting & Jones, its tangent symmetric, in tension and torsion against the thin
rods (1 to 3 %), in bending Papailiou's least stiffness (1 %); bent without friction, that
stiffness within 3 % at two curvatures; with friction, stuck (more than four times
$EI_{min}$, less than $EI_{max}$), then sliding ($EI_{min}$ within 2 %), and the moment left
at zero curvature; the two layers crossing against the thin rods within 2 %.
