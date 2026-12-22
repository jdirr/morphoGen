# 197. Chocolate, the chocolate bar and its snap along a groove (`models.chocolate`, `fracture.bending`)

**The microstructure.** Chocolate is a dense suspension of solid particles, sugar crystals, the
non-fat solids of cocoa and, in milk chocolate, milk powder, in a continuous network of cocoa
butter; the sugar crystals of a milk chocolate are 10 to 40 µm across, about 20 µm on average,
the mass refined to 90 % by volume below 33 µm, and micro-aerated chocolates hold bubbles of 38
µm (sections) to 45 µm (tomography) on average at 10 to 15 % of air (Bikos et al. 2021). A
recipe gives the mass fractions $m_k$ of sugar, fat (cocoa butter and milk fat), non-fat cocoa
solids and non-fat milk solids, and their densities $\rho_k$ the volume fractions

$$\phi_k = (1-\phi_a)\,\frac{m_k/\rho_k}{\sum_j m_j/\rho_j},\qquad \rho = \frac{1-\phi_a}{\sum_j m_j/\rho_j},$$

$\phi_a$ the air. The default recipes are assumptions within the minima of Directive
2000/36/EC (chocolate: 35 % of cocoa solids, 18 % of cocoa butter, 14 % of non-fat cocoa
solids; milk chocolate: 25 % of cocoa solids, 14 % of milk solids, 25 % of fat; white: 20 % of
cocoa butter, 14 % of milk solids): dark (70 % cocoa) 30 % sugar, 42 % fat, 28 % cocoa solids;
milk 45, 31, 6 and 18 % of milk solids; white 45, 33 and 22 % of milk solids (the milk
chocolate of Bikos et al. holds 44 % of sugar and 27 % of cocoa fat). The densities: sucrose
1.587 g/cm³; the solid fat 0.92, the non-fat cocoa solids 1.45 and the non-fat milk solids 1.50
g/cm³ (assumptions). By volume, the dark chocolate is 54.4 % fat, 22.5 % sugar and 23.0 % cocoa
solids; the milk one 43.1 % fat, 36.3 % sugar, 5.3 % cocoa and 15.4 % milk solids; the white
one 45.5 % fat, 35.9 % sugar and 18.6 % milk solids.

**The particles.** The bubbles (spheres of their diameters) and the germs of the particles
(spheres of their equivalent diameters $d_i$ scaled by $c_k$, together filling a third of the
box) are placed by random sequential addition. Their Laguerre cells, of weights the squared
radii of the spheres, hold each its sphere (for disjoint spheres the radical plane of two of
them never cuts either). Each particle is its cell shrunk about its germ by
$s_i = \min(s_{max}, \lambda_k (v_i/V_i)^{1/3})$, $v_i = \pi d_i^3/6$ and $V_i$ the volume of
the cell (on random points, 400 per cell), $s_{max} = 0.96$ (a film of fat between any two
particles) and $\lambda_k$ solved so that the particles of the kind $k$ take exactly
$\phi_k$; a kind whose cells cannot hold it has its germs enlarged and the packing drawn again.
A point $x$ of the cell of germ $g$ lies in its particle when $g + (x-g)/s$ lies in the same
cell; its implicit function is $s$ times the distance of that image to the planes of the cell.

**The bar.** A tablet of squares of side $p$ and thickness $W$, the V-grooves of depth $a$ and
opening $\omega = 2\beta$ between them on one face. A groove is the wedge of half angle $\beta$
opened by a disc of radius $r$ (its rounded root): with $u$ the distance to its line in the
face and $z$ the depth, $w = (a - r) - z$, its signed distance is $u\cos\beta - w\sin\beta - r$
where $u\sin\beta + w\cos\beta \ge 0$, else $\sqrt{u^2+w^2} - r$. The section of a groove is the
triangle of its virtual sharp apex at the depth $a' = a + r(1/\sin\beta - 1)$, of area
$a'^2\tan\beta$, less the part beyond the root circle, $r^2(\cot\beta - (\pi/2 - \beta))$; two
crossing grooves share a pyramid counted once (integrated over the depth): the volume of the bar
is exact.

**The snap.** The section across the grooves, turned grooves down, rests on two supports at
$x_c \pm S/2$ under its lowest face and is pushed by a nose at $x_c$ on its upper face (three
points) or two at $x_c \pm S_i/2$ (four points), single nodes of the pixels: a support holds the
vertical displacement (the left one also the horizontal one), a nose imposes the deflection
$\delta$. The section breaks by the phase-field cohesive zone model of §152 (Wu 2017; Wu &
Nguyen 2018) on bilinear pixels, its boundaries smoothed by the partial volumes of the pixels
(the modulus, strength and toughness of a pixel scaled by its solid fraction):

$$\Pi = \int (\omega(d) + k)\,\psi(\varepsilon)\,dA + \int \frac{G_c}{\pi}\left(\frac{2d - d^2}{\ell} + \ell|\nabla d|^2\right) dA,\qquad \omega = \frac{(1-d)^2}{(1-d)^2 + a_1 d(1 - d/2)},\quad a_1 = \frac{4 E G_c}{\pi \ell f_t^2},$$

the damage driven by the history of $\langle\sigma_1\rangle_+^2/2E$ of the undamaged stress, bound
to $d_n \le d \le 1$, each step solved by alternate minimization until the damage moves less
than $10^{-3}$ (the displacement by a sparse direct solver, the damage by projected Newton on its
free nodes). Within $4\ell$ of the supports and two pixels of the noses nothing breaks. The
closed forms that bracket the breaking force $F$ (per unit width) of a groove of depth $a$ in a
bar of depth $W$: the net section at the strength, $M = f_t (W - a)^2/6$, $F = 4M/(S - S_i)$
($S_i = 0$ in three points); the groove as a crack, $K_I = \sigma\sqrt{\pi a}\,F(a/W) = K_c$,
$\sigma = 6M/W^2$, $K_c = \sqrt{E' G_c}$, $E' = E/(1-\nu^2)$ in plane strain, with
$F = 1.122 - 1.40r + 7.33r^2 - 13.08r^3 + 14.0r^4$ in pure bending (Tada, Paris & Irwin 2000,
$r \le 0.6$) or the factor of the three-point bend specimen of span $4W$ (Srawley 1976); the
beam of Timoshenko for the stiffness, $\delta/F = S^3/(48E'I) + S/(4\kappa GA)$ (three points),
$a^2(3S - 4a)/(12E'I) + a/(2\kappa GA)$ under the noses (four points, $a = (S - S_i)/2$). A
V-notch of opening $\omega$ concentrates the stress as $r^{\lambda - 1}$, $\lambda$ the root in
$[1/2, 1]$ of $\sin(2\lambda\alpha) + \lambda\sin 2\alpha = 0$, $2\alpha = 2\pi - \omega$
(Williams 1952): $\lambda = 1/2$ for a crack, the toughness governs; $\lambda = 1$ for a flat
face, the strength governs; 0.5122 at 60°, 0.5445 at 90°, 0.6157 at 120°.

**Checked** (`tests/test_food_tissues.py`). The recipes: their fractions against the formula,
the minima of the Directive. A milk chocolate aerated at 10 % (sugar crystals of 8 µm, cocoa 3,
milk 6, bubbles 16 in a periodic box of 60 µm): the three kinds of particles at their fractions
to $10^{-9}$ (the volumes of the cells estimated on random points, within a few $10^{-4}$), the
bubbles the closest count; the voxels of 0.94 µm within 0.006 of every fraction; the mean
equivalent diameters those of the laws within 10 %; every point of a particle of the kind of its
cell; the bubbles whole; the implicit functions of the five phases partition the points as the
phases do. The groove: its distance on its axis, beside it and below its root, the rounded root
at its depth. The volume of a bar of 3 × 2 squares with rounded grooves against $10^6$ random
points to 0.03 %; its section of the grooves at their depth. The beam of pixels in four-point
bending: its stiffness that of Timoshenko within 1 % and the stress of its face in tension
between the noses that of Navier within 1 % (supports of several nodes clamp the beam: 22 %
stiffer, hence single nodes). A beam of depth 8 notched to half its depth by a slit one pixel
wide ($E = 450$, $\nu = 0.4$, $f_t = 1$, $G_c = 0.01$, Irwin's length $l_{ch} = E G_c/f_t^2 =
4.5$, pixels of 0.5, $\ell = 1$): a straight crack from the notch; the peak force 0.75 of that of
the notch as a crack (the process zone lengthens the crack: the size effect of quasi-brittle
beams), above the net section at the strength; the energy of the crack 1.20 times $G_c (W - a)$,
the bias $1 + h/2\ell = 1.25$ of linear elements at most. A bar of 4 mm snapped at its middle
groove, a deeper groove at a lower force.

**The snap of a bar** (`examples/food_tissues.py`; the tablet of the template
`food_chocolate_bar`: squares of 20 mm, 8 mm thick, grooves rounded by 0.25 mm; three-point
bending of span 60 mm centred on the middle groove; pixels of 0.25 mm, $\ell = 0.5$ mm; plane
strain; the chocolate of `CHOCOLATE`: a milk chocolate at 20 °C of 450 MPa and 9 J/m² (Bikos et
al. 2021, at 0.2 mm/s), $\nu = 0.45$ and $f_t = 2$ MPa (assumptions), $l_{ch} = 1.0$ mm). The
force per mm of width:

| groove | net section (strength) | groove as a crack | phase field | crack energy / $G_c (W-a)$ |
|---|---|---|---|---|
| 2 mm, 90° | 0.800 N/mm | 0.592 N/mm | 0.509 N/mm | 1.04 |
| 3 mm, 90° | 0.556 | 0.430 | 0.380 | 1.07 |
| 4 mm, 90° | 0.356 | 0.302 | 0.268 | 1.06 |
| 3 mm, 60° | 0.556 | 0.430 | 0.363 | 1.08 |
| 3 mm, 120° | 0.556 | 0.430 | 0.421 | 1.06 |
| 3 mm, 90°, 15 % of bubbles of 1 mm | 0.556 | 0.430 | 0.222 | |

Every crack starts at the root of the middle groove and crosses the net section within a pixel
of its axis (tortuosity 1.06 to 1.12). The breaking force falls with the depth of the groove,
0.86 to 0.88 of that of the groove as a crack: at a depth of 2 to 4 mm and $l_{ch} = 1$ mm the
groove of 90° acts nearly as a crack, its process zone lengthening it. A sharper groove (60°) breaks 4 % below the groove of 90°, a wider one (120°) 11 % above: the exponent of the stress at the root, 0.512, 0.545 and 0.616, measures how much of a crack the groove is. The bubbles
(the section of a bar filled with bubbles of 1 mm at 15 %, holes through the section in plane strain) halve the stiffness of the section, lower the breaking force by 42 % and deflect the crack 0.75 mm from the axis of the groove, as the cracks of aerated chocolates are tortuous (Bikos et al. 2021). The measured toughness and modulus are those of a rate of loading
(Bikos et al. 2021: $G_c$ from 8 to 12 J/m² between 0.02 and 2 mm/s, lower in aerated
chocolates); the strength is an assumption, and the bar is elastic until it breaks (chocolate
yields in compression near 1.5 to 2.5 MPa at 20 °C, Bikos et al. 2021).
