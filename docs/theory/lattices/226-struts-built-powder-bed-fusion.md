# 226. Struts as built by powder bed fusion (`lattices.asbuilt`)

The struts of a lattice built by powder bed fusion are not the cylinders of their design,
and how they differ depends on their angle from the build plate. The layers make stairs
on an inclined strut; under its downward surface the melt pool sinks into the loose
powder (the dross); powder particles stick to its surface, the more on its downward side.
A scan reads such a strut thicker than it bears: the particles add to its volume and to
its width, little to its stiffness. Suard et al. (2015) define its *mechanically
equivalent diameter*, that of the smooth cylinder of the same axial stiffness. The rough
struts of §212 are rough about their core, with a zero mean, and bear nearly as their
core does; this section draws the struts as built, angle by angle, measures them as a
scan does and computes the diameter they bear with.

**The surface.** A strut of radius `r` and axis `t` lies at `α` from the build plate,
`sin α = |t · b|` (`b` the build direction). The outward normal `n(θ)` of its cylinder
faces down by `u(θ) = −n(θ) · b = −(b₁ cos θ + b₂ sin θ)`, `b₁` and `b₂` the components of
`b` along the two axes across the strut: from `−cos α` (up) to `cos α` (down). As built,
the strut is the union of

* its core: the points `x` whose image on the mid-plane of their layer,
  `x' = x + (z_k − x · b) b` with `z_k = (⌊x · b / ℓ⌋ + ½) ℓ` (`ℓ` the layer), lies
  within `ρ(x') ≤ r₀ + (1 − β) t(u) + h(s, θ)` of the axis. `r₀ = r + offset` (the
  contours of the process thicken or thin it); the dross is `t(u) = δ max(u, 0)^p` deep,
  `δ` under a horizontal strut, falling as the power `p` of how much the surface faces
  down, and its part `1 − β` is dense (`β`: `beads`); `h` is the roughness of §212, drawn
  from a random stream of its own (the particles and the beads of a seed the same with it
  or without it). Each layer holds the section of the strut at its mid-height: on a
  surface at `α` from the plate the steps are the sawtooth of height `ℓ cos α` across the
  surface, `Ra = ℓ cos α / 4` (Strano et al. 2013; `stair_step_roughness`); none on an
  upright strut; on a strut lying on the plate the layers run along it, a prism of
  stepped sections;
* the powder particles stuck to it: spheres of the log-normal law of the powder, the
  median `d₅₀` and the standard deviation `σ = ln(d₉₀/d₁₀) / (2 z₀.₉)` of their logarithm
  (`z₀.₉ = 1.2816`), within `d₁₀/2` and `1.5 d₉₀`, sunk into the surface by the fraction
  `e` of their diameter (the neck that holds them): their centres at `ρ + d(½ − e)` from
  the axis. Their discs cover the fraction `c(u)` of the surface, linear in `u` through
  its values `c(−1)`, `c(0)` and `c(1)` on upward, vertical and downward surfaces: in a
  sector of angle `Δθ` around the strut, of radius `ρ` and of length `L`, their number is
  a Poisson variable of mean `c(u) ρ Δθ L / (π E[d²] / 4)`, `E[d²] = d₅₀² e^{2σ²}`, their
  places uniform in it, `ρ = r₀ + (1 − β) t(u)` the dense surface;
* the beads of the dross, its part `β`: the powder that the melt pool fused into lumps
  under the downward surface. They are spheres sunk by the fraction `e` of their diameter
  into the dense surface, of median diameter `D(u) = β t(u) / (1 − e)` (their tops then
  at the depth `t` of the dross), their diameters `D e^{σ ξ}` spread as those of the
  powder (`ξ` normal, within `d₁₀/d₅₀` and `d₉₀/d₅₀` of the median), as many as cover the
  dense surface once over with their discs: in a sector, a Poisson variable of mean
  `ρ Δθ L / (π D² e^{2σ²} / 4)`, none where `D < d₁₀`. Their size follows the depth of
  the dross, their spread that of the powder; they hold to the dense surface by their
  necks and to one another where they happen to meet, so that they add volume and
  roughness under the downward surface and little stiffness. With `β = 0` the dross is
  dense metal, a thickening of the core.

**One seed from one core to the next.** The particles and the beads of a seed are drawn
so that a change of the core changes them least, by thinning (Lewis and Shedler 1979).
Their candidates come in layers, as many in each as a Poisson variable of mean one per
sector, each layer from a random stream of its own (the seed, the strut and the layer);
each candidate has its place in its sector and along the strut and a mark `w`, uniform
from `m` to `m + 1` in the `m`-th layer. A sector of mean `λ` keeps the candidates of
`w < λ`, as many as a Poisson variable of mean `λ`, their places uniform, and gives each
the quantile `1 − w/λ` of the law of its diameter (`ξ = Φ⁻¹(1 − w/λ)` above): uniform and
independent from one candidate kept to the next, so that their diameters have their law.
The means grow with `ρ`: a thicker core keeps the particles and the beads of a thinner
one at their places, their centres moved outward with its surface, and raises their
quantiles, each growing a little (half a percent of its diameter, mostly, for a core
thicker by 1/80); it adds others, `Σ λ / ρ` of them per unit of offset on average, at the
lowest quantile, the smallest of their laws (a bead of half the median diameter at its
depth: 0.0625 mm in radius at most, under a horizontal strut). Drawn anew for each core,
they would all change; kept, but added each at a size of its own, the large beads would
add their volume at once: where the density of O4 with long waves (below, voxels of 0.01
mm, seed 0) rose by 0.011 at a bead of 0.19 mm in radius under a horizontal strut, it now
changes by 36 voxels. The solid fraction of a cell then rises with the offset at every
step, by the voxels its surface crosses, by the particles and the beads that grow and the
smallest that are added (seed 0 and voxels of 0.01 mm in what follows). On O6 it rises at
each of 50 steps of 0.2 µm from −0.025 to −0.015 mm, by 0.0006 to 0.0027 (the median
0.0008; the largest where the voxels cross the surface of the cores in groups, as on the
cores alone), and at each of 12 steps of 2.5 µm from −0.040 to −0.010 mm, by 0.009 to
0.014; drawn anew at each offset, it fell at 13 of the 50 steps and 2 of the 12, and
moved by −0.035 to +0.020 at a step of 0.2 µm. At each of 60 steps of 0.1 µm it rises by
0.0004 to 0.0005 on O4 with long waves, from −0.036 to −0.030 mm (the waves along its
struts part the groups of voxels), and by 0.0003 to 0.0019 on O5, from −0.0215 to −0.0155
mm, its largest steps those of its cores alone. The voxels cross the surface of the cores
in groups, the more where the layers are a whole number of voxels (O1, O3 and O4 at
voxels of 0.01 mm): within a nanometre of offset, about their offsets below, the density
of O1, O4 and O3 rises by steps of up to 0.005, 0.004 and 0.002 (1 % of it at most), that
of the others by 0.0011 at most; at voxels of 0.0099 mm, which divide no layer, those of
O1 and O4 by 0.0010 and 0.0008.

**The diameters of a strut.** One strut is drawn along `z`, the build direction
`(cos α, 0, sin α)` (the downward side toward `−x`), periodic along its axis over a
length that crosses a whole number of layers, `L = round(L₀ sin α / ℓ) ℓ / sin α` (`L₀`
three diameters), the voxels cut off from it by the resolution removed; its voxels lie on
a lattice fixed about the axis (the axis on their corners), so that a change of the core
moves its surface across the voxels, not the voxels. They give what a scan gives: the
*volume* diameter `2 √(V / πL)`; the *caliper* diameter, the width of its sections
averaged over 36 directions and over the sections (their mean Feret diameter); the
*envelope*, the mean of their largest widths; the *inscribed* diameter, that of the
largest cylinder parallel to the axis within the strut over its whole length (the
distance transform of the intersection of its sections); the offset of the centroids of
the sections from the axis, downward, and the aspect of their ellipses of inertia. The
widths and the distances, measured between centres of voxels, take half a voxel more: on
smooth cylinders they are unbiased within a third of a voxel. As scans of struts are also
read (Melancon et al. 2017), a circle is fitted to each section, the nearest in the least
squares of their distances to the midpoints of the faces between the solid and void
voxels of the strut (Gauss-Newton from the algebraic fit): their diameters are the
thickness of the strut along it, the distances of their centres from the axis the
deviation of its centres (`section_circles`; on a smooth cylinder its diameter within
0.3 %, its centres on the axis). The strut, in a section, is the piece of its solid (its
voxels joined through their sides or corners) that holds the axis, or the nearest to it.
The strut holds together, not each of its sections: a particle or a bead of diameter `d`,
sunk by `e d` into the surface, touches the strut in the sections within `d √(e(1 − e))`
of its centre along the axis (0.3 `d` for `e = 0.1`, on a round section) and lies apart
from it in the others that cut it, two fifths of them. Those pieces apart are left out,
as on a scan: with them, the circle is drawn toward them, or flattens toward the line
through the pieces, its radius without bound. Not the largest piece either: under a lying
strut, the beads may cut a piece apart from it larger than the strut's own (in 108 of the
18 016 sections of the horizontal struts of the octets below; 16 seeds, voxels of 5 µm).
The *mechanical* diameter is that of the smooth cylinder of the same axial
stiffness: under a unit axial strain of its periodic box, the strut free across it (the
void around it, §12), the mean stress `Σ₃₃` gives `EA = Σ₃₃ A_box` and `d = 2 √(A/π)`,
exact for a prismatic strut whatever its section. It has two bounds. A stress carried by
the section `A_c` common to all the sections alone is statically admissible: `A ≥ A_c`
(complementary energy). With no Poisson's effect, plane sections, `u = f(z) e_z`, are
kinematically admissible, and in the space of the trilinear elements of the solver:
`A ≤ (⟨1/A(z)⟩)⁻¹`, the sections in series (potential energy), itself below the mean
section, the volume diameter. The *bending* diameters are those of the smooth cylinders
of the same bending stiffness in the vertical plane, that of the axis and the build
direction, and in the horizontal one. Each column of voxels across the plane is a phase
whose expansion along the strut is its coordinate: under a unit change of temperature,
the eigenstrain `κ x e_z ⊗ e_z` of a curvature `κ = 1`, which the periodicity along the
strut prevents. Under no axial force (`Σ₃₃ = 0`, the other strains of the box zero, the
void around the strut), the stress holds the moment `EI κ`, `EI = |∫ σ₃₃ x dV| / L`, and
`d = (64 EI / π E)^{1/4}`. On a prism it is Saint-Venant's pure bending,
`σ₃₃ = −Eκ(x − x̄)`, exact in the elements of the solver with no Poisson's effect: `EI`
is then the second moment of the centres of its voxels about their centroid, within
`(h/d)²` of that of the voxels.

**The structure as built.** The mechanical diameters of a few angles and nominal
diameters (`effective_diameters`, their mean and spread over seeds) change each strut of
a structure (`as_built`): its diameter takes the change `Δd = d_mech − d` of its angle
and its diameter, linear in the angle at each tabulated diameter, then in the diameter
(the nearest beyond the table). The change, not the ratio, is carried from one diameter
to another: the particles, the dross and the steps make a skin of about the same
thickness on every strut. The frames of beams (§209) then bear as the printed struts do.
`as_built_image` draws a whole structure as built for the FFT solver: each strut in its
own frame (`local_axes`), its components `b₁ = e₁ · b` and `b₂ = e₂ · b` of the build
direction, its surface drawn from the seed and its index; the joints spheres of the
largest core of their struts, stepped as the struts are; a periodic cell built along one
of its axes, its layers made a whole number across the period. `offset_for_density` finds
the offset of the cores that gives a periodic cell its measured relative density: the
solid fraction of its images (the mean over seeds) rises with the offset (above), and the
false position (Illinois) brackets it between cores of a tenth of the thinnest strut and
an offset that passes the density, to within `tol`, or to the nearer side of a step that
jumps across it. On the seven octets below (seeds 0, 1 and 2, voxels of 0.01 mm,
`tol = 0.001`), 20 of the 21 searches end within `tol`, after 5 to 11 images; that of O4
for seed 1 ends 0.0017 above, after 27, on a step of 0.004 of its cores.

**A bcc cell as built.** A cell of 1 mm whose struts of 0.2 mm (at 35.26° from the plate,
built along `z`) carry layers of 30 µm, the particles of a powder of 20, 32 and 45 µm
(`d₁₀`, `d₅₀`, `d₉₀`) covering 5, 15 and 40 % of upward, vertical and downward surfaces,
a dense dross of 0.05 mm falling as `u²`, no offset and a roughness of 4 µm (voxels of
1/150 mm, two seeds), a lighter surface than the defaults below: its struts bear axially
as smooth struts of 0.211 mm (their volume diameter 0.226, caliper 0.248, inscribed
0.186) and bend as struts of 0.218 mm in their vertical planes and 0.206 mm in their
horizontal ones. The cell of the mechanical diameters, its modulus `0.00951 E_s` (the
nominal cell `0.00755 E_s`), is softer than the cell as built, `0.01042 E_s` across the
build direction and `0.01266 E_s` along it (+10 % and +33 %, the two seeds within 1 % and
3 %). The struts of a bcc cell bend: under a load along the build direction each bends in
its vertical plane, and even the cell of the vertical bending diameters (`0.01088 E_s`)
falls 14 % short; the rest is in the joints, where the dross and the particles gather.
Each feature alone (the cells in voxels of 0.01 mm, their struts in voxels of 5 µm, seed
0): the dross makes the cell 16 % stiffer along the build direction and 8.5 % softer
across, at the same density; the particles, which add nothing to the struts in tension or
in bending (their diameters within 0.6 % of the nominal one), 7 % and 6 % stiffer through
the joints; the steps, sharp here where the melt pool rounds them, lower the mechanical
diameter by 4 %, yet the cell is 6 % and 15 % stiffer than the cell of that diameter. The
mechanical diameters are those of the struts in tension and compression, of
stretch-dominated cells; a cell whose struts bend is computed as built.

**The defaults, and struts as measured.** The defaults are those of Ti-6Al-4V in layers
of 30 µm from a powder of `d₁₀`, `d₅₀` and `d₉₀` 15, 30 and 55 µm (about those of Suard
et al. 2021 and Lozanovski et al. 2019). Their dross, `δ = 0.3` mm with `p = 5`, three
quarters of it beads (`β = 0.75`), fits the thickness along the build direction that
Bagheri et al. (2017) measured on Ti-6Al-4V struts of 0.2 to 0.4 mm at seven angles
(light microscopy, the mean of the three sizes): over that of the upright strut, 173,
158, 82, 31, 12 and 0 µm at 0, 15, 30, 45, 60 and 75°; struts of 0.3 mm as built (3 mm
long, 64 seeds, voxels of 0.01 mm, the widths of their sections along the build
direction) give 160, 144, 89, 31, 5 and 2 µm, the dross with the steps and the particles,
within 9 µm (rms). The beads, sparse where they are large, make the widths vary from one
seed to the next, by 40 µm at 0° and 30 µm at 15° (their standard deviations; a dense
dross of 0.18 mm gives 177, 149, 86, 32, 8 and 2 µm on struts 0.9 mm long, three seeds,
the same voxels). Under horizontal struts Dallago et al. (2019) found 0.17 mm. A law
`cosᵖ α` under the strut cannot keep the dross to 15° and lose it between 30° and 45°, as
the struts of Jing et al. (2021) do, of a process that leaves twice as much (a dense
dross of 0.3 mm, `p = 4`, on struts of 1 mm whose particles cover 5, 15 and 40 %, no
offset, two seeds, voxels of 0.01 mm: within 66 µm, at 30°). The particles cover 30 % of
vertical surfaces, half that on upward ones and twice that on downward ones: an upright
strut has a profile roughness `Ra` of 12 µm (the mean distance of its outline from its
mean every 10° around it, rays from its centroid through the voxels; struts of 0.3 mm,
three seeds, voxels of 0.01 mm: 11 to 14 µm), about the 13 µm that Murchio et al. (2024)
measured along upright Ti-6Al-4V struts of 0.67 mm (optical profiles, a cut-off of 2.5
mm). No measurement counts the particles by the orientation of the surface. The offset,
from −18 % (Liu et al. 2017) to +6 % (Dallago et al. 2019) on upright struts, is that of
the contours of a process: the default, −0.02 mm, is about the mean of those that give
the octet lattices of the same group their measured densities (−0.007 to −0.032 mm over
three seeds, −0.019 on average, below).

Suard et al. (2021) scanned IN718 struts drawn at 1 mm, upright and at 35.3° in layers of
40 µm (a powder of 15, 29.5 and 54 µm), and computed with the FFT solver the diameter
they bear with, 0.92 and 0.93 mm, against 0.98 and 1.05 mm by volume; over their length
(7 and 6 mm) the section common to all their sections has the area of a disc of 0.69 and
0.71 mm, the union of their sections that of a disc of 1.15 and 1.21 mm; `Ra` 18 and 24
µm, `Rt` 195 and 241 µm. The model with their powder and layers, the particles covering
40 % of the surface and a roughness of `Sq` 10 µm (`H = 0.5`, wavelengths down to 50 µm),
has their `Ra` and nearly their union, 17.0 µm and 1.16 mm about a core of 1 mm (volume
diameter 1.02 mm; two seeds, voxels of 0.01 mm), but its common section is only 0.06 mm
below its volume diameter, and its mechanical diameter only 0.02 mm (0.017 mm with 15 %
of particles and `Sq` 20 µm, `Ra` 19 µm): the measured surfaces are notched deeper than a
Gaussian roughness of their `Ra` (their `Rt` twice the model's), and the notches bear
nothing. At 35.3°, the overmelt adds 0.07 mm to their volume diameter and 0.01 mm to the
mechanical one, a seventh. A dense dross adds to the mechanical diameter seven tenths to
nine tenths of what it adds to the volume one: 0.016, 0.040 and 0.066 mm against 0.022,
0.046 and 0.072 mm for `δ` of 0.18, 0.36 and 0.54 mm (`p = 5`; two seeds). Three quarters
in beads, it adds three eighths: 0.023 and 0.033 mm against 0.063 and 0.088 mm for `δ` of
0.7 and 0.9 mm (two seeds, struts 2 mm long). Their overmelt, powder fused into the melt
pool, bears less still. On such struts the mechanical diameter of the model is high, by
about 4 % upright and 5 % at 35° once its volume is theirs (10 % with a dense dross):
where scans give the mechanical diameter of the struts of a process, the offset and the
dross are best set to give it.

**Struts of other processes.** Sombatmai et al. (2021) scanned Ti-6Al-4V struts drawn at
0.3, 0.5, 1 and 2 mm, upright and at 45°, printed in layers of 20 µm. With the offset
that gives each upright strut its volume diameter (+0.010, −0.0185, −0.060 and −0.076 mm;
two seeds, voxels of 0.01 mm), the defaults make the struts at 45° thicker by volume than
the upright ones by 0.010 to 0.012 mm, where 0.014 to 0.022 mm were measured, and put
their mechanical diameters at 0.941, 0.958, 0.977 and 0.989 times their volume diameters
(0.953, 0.967, 0.982 and 0.992 with a dense dross of 0.18 mm and a powder of 15 to 45 µm,
the strut of 2 mm in voxels of 0.0125 mm). The finite elements on their scans (`E = 100`
GPa, the end faces held) give 0.936, 0.942, 0.975 and 0.989, through the differences of
force they report, read as differences over the force of the scan (the paper does not
define them); upright they give 1.004 to 1.027, above the bound of a uniform strain on
free sides (`E A ≤ E V / L`), through the held end faces or the reading of the
differences: the model lies within 2 % of them, a comparison that holds to about 3 %.
Murchio et al. (2021) printed struts of 0.6 mm in layers of 60 µm (a powder of 15 to 45
µm) at 0, 15, 45 and 90° from the plate: 0.452, 0.572, 0.553 and 0.476 mm by volume
(scans, over a gauge of 3 mm), their downward outlines two to four times rougher than
their upward ones (`Ra` about 40 against 17 µm at 45°, 70 against 25 µm at 15°). With
their layers and powder and the offset that gives the upright strut its volume (−0.07 mm:
0.475 mm; two seeds, voxels of 0.01 mm), a dross falling as `u⁵` leaves the struts at 15°
and 45° thin (0.535 and 0.486 mm, a dense one of 0.18 mm): the dross of that process
falls with the angle as `u`, and a dense dross of `δ = 0.15` mm with `p = 1` gives 0.579
and 0.549 mm (two seeds). The strut at 45° then bears as 0.524 mm; in tension, its strain
read by image correlation, it bore as 0.50 to 0.52 mm (80 ± 11 GPa on its smallest
section, the solid of 110 or 100 GPa). Their lying strut came out thinner than the
upright one, which no dross gives. A dense dross leaves the downward outline no rougher
than the upward one (`Ra` 10 against 14 µm at 45°); a dross of 0.2 mm (`p = 1`), three
quarters beads, makes it two to three times as rough, 30 against 14 µm at 45° and 45
against 16 µm at 15°, on struts of 0.532 and 0.556 mm, and the strut at 45° bears as
0.483 mm, the beads a third of their volume, below the image correlation; all in beads,
the downward outlines are about as rough as measured (45 against 40 µm at 45°, 64 against
70 µm at 15°), the struts thinner (0.519 and 0.538 mm). The overmelt of this strut bears
more than that of Suard et al. (2021): the beads of the defaults lie between the two. The
IN625 struts of Lozanovski et al. (2020), drawn at 0.3 mm, measure about 0.235, 0.269 and
0.33 mm by area (upright, at 45° and at 35.26°; the ellipses fitted to their scans) and
bear, in their Monte Carlo finite elements, as 0.245, 0.261 and 0.31 mm; with an offset
of −0.04 mm and a dense dross of `δ = 0.6` mm (`p = 5`, a powder of 15, 30 and 45 µm; one
seed, voxels of 0.01 mm), the model gives 0.234, 0.278 and 0.336 mm by volume and 0.223,
0.261 and 0.320 mm mechanically. The dross and the offset belong to the process: under
the struts of Bagheri et al. (2017) 0.18 mm dense or 0.3 mm three quarters beads, 0.6 mm
dense in IN625, and a dross falling as the first power in layers of 60 µm. Campoli et al.
(2013) weighed four rhombic dodecahedron lattices of Ti-6Al-4V (cells of 1.72 to 2.02 mm,
struts drawn at 0.134 to 0.258 mm) at 0.16 to 0.33 of the solid, 2.1 to 2.4 times their
density with the defaults (0.068 to 0.155; seed 0, voxels of 0.01 mm): the struts of that
process take an offset of +0.025 to +0.055 mm (`offset_for_density`; with a dense dross
of 0.18 mm, +0.026 to +0.056 mm).

**Cells as built.** Melancon et al. (2017), the group of Bagheri et al. (2017), printed
seven octet lattices of Ti-6Al-4V in layers of 30 µm, cells of 0.83 to 1.41 mm and struts
drawn at 0.2 to 0.34 mm, built and loaded along `z`; they measured their density (scans)
and their modulus in compression (the solid of 114 GPa, `ν = 0.342`). The cells of the
model as designed (voxels of 0.01 mm, the moduli along `z`) have the densities of the
designs and the moduli of their finite elements within 6 % (O1 18 % below); the lattices
tested are 13 to 57 % softer, though as dense or denser (O2, O5 and O6 by 18 to 28 %).
The defaults (seed 0, voxels of 0.01 mm) give the cells densities within −16 and +11 % of
those measured, three within 3 %, and 1.04 to 1.95 times their moduli (a dense dross of
0.18 mm and no offset: 13 to 38 % denser, 1.7 to 3.5 times stiffer). Given the measured
density of each, through the offset of its cores (`offset_for_density`: −0.007 to −0.030
mm, −0.018 on average; seed 0, voxels of 0.01 mm), the model gives 1.09 to 1.70 times the
moduli measured (2.4 for O6, measured at 3 ± 2 GPa): O1, O3 and O4 9 to 20 % above them,
the imperfect finite elements of the paper 10 to 11 %, the struts of 0.2 mm of O2, O5 and
O6 the furthest. The beads change these moduli little: a dense dross of 0.18 mm at the
same density gives 1.07 to 1.52 times (2.3 for O6), the beads 1 % (O3) to 12 % (O5) more;
a dense dross of 0.04 mm, its material in the cores, 1.2 to 2.7 times (seed 0, voxels of
0.01 mm; moduli along `z` in GPa, offsets in mm; the long waves below):

| Octet | `a`, `t` (mm) | measured: density, modulus | as designed | defaults (density) | offset | as built | long waves | offset, dense dross 0.18 | as built | imperfect FE |
|---|---|---|---|---|---|---|---|---|---|---|
| O1 | 1.08, 0.255 | 0.52, 15 ± 2 | 19.6 | 18.1 (0.52) | −0.020 | 18.0 | 17.0 | −0.022 | 16.9 | 16.7 |
| O2 | 0.98, 0.200 | 0.51, 11 ± 2 | 12.6 | 11.4 (0.43) | −0.007 | 16.9 | 15.8 | −0.011 | 15.4 | 12 |
| O3 | 1.41, 0.340 | 0.52, 16 ± 1 | 20.3 | 18.9 (0.52) | −0.021 | 18.5 | 17.8 | −0.023 | 18.3 | 17.6 |
| O4 | 1.32, 0.278 | 0.39, 9 ± 1 | 13.9 | 12.4 (0.43) | −0.030 | 9.8 | 9.1 | −0.033 | 9.6 | 10 |
| O5 | 0.83, 0.200 | 0.59, 14 ± 5 | 20.3 | 19.1 (0.54) | −0.013 | 23.8 | 21.9 | −0.020 | 21.3 | 16 |
| O6 | 1.21, 0.200 | 0.34, 3 ± 2 | 6.9 | 5.9 (0.31) | −0.013 | 7.1 | 6.4 | −0.017 | 6.9 | 4.1 |
| O7 | 1.13, 0.235 | 0.42, 8.1 ± 0.9 | 13.3 | 11.9 (0.43) | −0.022 | 11.1 | 10.2 | −0.026 | 10.5 | 9 |

The struts of these lattices also vary along them, and their axes deviate from the
design: drawing their thicknesses and deviations from the distributions of their scans,
Melancon et al. (2017) brought the error of their finite elements on the octets from 57
to 12 %. On O6 they fitted a circle to each section of the struts: the diagonal struts
measure 0.170 ± 0.031 mm and the horizontal ones 0.229 ± 0.050 mm, the centres of the
circles 13 ± 7 and 19 ± 9 µm off the axes of the design (their table, from sections of
the struts, gives the diagonals of O6 0.21 ± 0.05 mm and those of every octet a spread of
40 to 50 µm). Read in the same way (`section_circles`, each circle fitted to the piece of
its section at the axis; the struts of the cells at the offsets of their measured
densities, drawn from 16 seeds in voxels of 5 µm), the diagonal struts of the model
deviate as much, by 13 to 14 µm, the dross moving their centres 11 to 12 µm downward, but
their thickness varies about four times less, by 7 to 9 µm; the horizontal ones deviate
by 95 to 108 µm, the beads under them (those of O6 measure 0.287 ± 0.084 mm, its
diagonals 0.200 mm). Fitted to every piece of their sections, the circles would come out
wider: by 1.4 µm on the diagonal struts and 3.4 µm on the horizontal ones (the medians
over the struts), by 38 and 41 µm on two horizontal struts of O6 and O5 whose sections
would have circles of 1.1 to 1.9 mm (three of them), and the horizontal struts of O6
would measure 0.295 ± 0.088 mm. One section of a horizontal strut of O5 (seed 8) keeps a
circle of 1.19 mm: a bead, apart from the strut in the section before, holds to it there
through a smaller one, and the circle of the piece flattens toward the line through them.
Long waves in the thickness alone, `Roughness(0.016, modes=(3, 0))` (up to three along
the strut, of a root mean square of 16 µm, which makes the thickness of a smooth strut
vary by twice as much), give the diagonals of O6 and O1 the measured spread, 31 µm
(twelve seeds, voxels of 5 µm), their centres still 14 to 15 µm off the axes.

At the same density these waves make a cell softer, by 11 to 17 %: smooth struts on the
cores of the cells as built (O1, O2 and O6, of densities 0.38, 0.35 and 0.22, two draws
each, voxels of 0.01 mm) lose 12, 16 and 16 % of their modulus to them. As built, at the
measured densities (the offset of each found anew, seed 0, voxels of 0.01 mm; the column
*long waves*), the cells come out 1.01 to 1.56 times as stiff as tested (2.1 for O6), 4
to 9 % below the cells without waves. The draws of the particles and the beads weigh
less: from one seed to the next (seeds 0, 1 and 2, no waves, voxels of 0.01 mm), the
offset that gives each octet its measured density changes by 0.001 to 0.003 mm, and its
modulus at that density stays within 0.4 % (O5) to 3.6 % (O6) of the mean of the three
seeds (23.9 and 6.85 GPa), 2 % on average; drawn anew at each offset, the searches
stopped up to 3 % from their target (`tol = 0.002`), and the offsets of O5 and O6 changed
by up to 0.009 mm and their moduli by up to 7 and 11 %.

O5 and O6 stay the furthest. With its diagonal struts about as thin as the circles fitted
to their scans, O6 comes down to the imperfect finite elements: the offset of −0.029 mm
gives the circles of its diagonals a mean of 0.168 mm (the waves on, six seeds, voxels of
5 µm; its horizontal struts 0.251 mm by the same fits) and the cell 3.9 and 4.2 GPa
(seeds 0 and 1, voxels of 0.01 mm), against 4.1 GPa by those elements and 3 ± 2 measured,
but only 0.27 and 0.29 of the solid against 0.34 measured: the lattice tested would hold
the rest of its mass where it bears little, in its joints or outside the circles fitted
to its struts.

The bcc and bccz lattices of IN625 of Leary et al. (2018), cells of 2 mm and struts drawn
at 0.3 mm, loaded along the build direction, have moduli of 350 and 845 MPa on loading,
590 to above 620 and 1900 to 2060 MPa on unloading (Lozanovski et al. 2020, read on their
charts); frames of beams of the diameters of their Monte Carlo finite elements give 110
and 970 MPa, and 240 and 1260 MPa with joints 40 % thicker. With the surface of their
struts above, its dross dense (voxels of 0.015 mm, seed 0), the model gives 887 and 2747
MPa (290 and 3231 MPa as designed), 40 to 50 % and 30 to 45 % above the moduli of
unloading; the cells of the mechanical diameters, their joints the solid spheres of the
struts, give 373 and 1978 MPa. In the bcc lattice, whose struts bend, the solid joints
make the cell about three times stiffer than the frame of beams, and the dross and the
particles that gather there, of dense metal in the model, add more than the lattice
shows.

On single struts a dense dross bears more than the overmelt of these processes, and beads
less than that of Murchio et al. (2021), more than that of Suard et al. (2021). At their
measured density the cells come out stiffer than tested, with beads or without; the
spread of the thickness of their struts, measured on their scans and given as long waves,
takes 11 to 17 % off at the same density (two draws on three cells, voxels of 0.01 mm),
part of the gap, and the draws of the particles and the beads leave the modulus of one
seed within 4 % of the mean of three. Where the density of the lattices of a process is
known, the offset is best set to give it (`offset_for_density`, over several seeds), and
their moduli read as high; a roughness of long waves carries the varying thickness of the
struts, set by the circles fitted to their sections (`section_circles`) where scans give
them.

**Checked** (`tests/test_lattice_asbuilt.py`, `test_gui_tools_lattices.py`): the law of
the powder (its median and `d₉₀` over 20 000 draws, 3 % and 5 %), the coverage and the
dross by how much the surface faces down, the angles of the struts of bcc and octet
cells; a smooth strut has its diameter by every measure (2 %) at 0°, 35° and 90° and
bears exactly as its section (1e-6); the steps leave an upright strut unchanged, make a
lying one a prism of stepped sections that bears exactly as its section, and on an
inclined strut, of a whole number of layers, are the sawtooth of `stair_step_roughness`
on its upward and downward generatrices (4 %), and lower its axial stiffness; the dross
and the particles face down (the offset and the aspect of a lying strut, its particles
more numerous, as many as their coverage within 25 %), the same strut from the same seed;
the particles add to the volume diameter (1.5 %), not to the mechanical one (1.5 %); the
mechanical diameter between the common section and the sections in series, and Poisson's
ratio of no account (1e-3); the bending diameters exact on a prism (1e-9, 1e-4 with
Poisson's effect), those of a smooth strut its diameter (1e-3), the dross deepening an
inclined strut in its vertical plane; the change of the diameters of a structure, linear
in angle and diameter, its history, the struts too thin refused; a cell as built, its
smooth limit the image of §212, denser than the smooth cell, the same from one run to the
next, its level set; the beads of the dross, none on an upright strut, under a lying one
lighter than a dense dross, the largest beads alone reaching below it, bearing a quarter
of their volume at most, its downward outline rough and its upward one smooth, half beads
between the two; the offset that gives a bcc cell the density of a thicker one (2e-3 mm),
the densities out of reach refused; the particles and the beads of a seed kept as its
core grows, at their places, each larger by less than 1 µm (1 % at the median), those
added the smallest of their laws, their numbers Poisson variables of their means (400
seeds), their places uniform and their sizes of their laws; the density of an octet cell
rising with the offset of its cores, a micrometre adding a skin of 0.5 to 3 % and taking
off less than 0.5 %, and the offset for a density giving it (1e-3); the circles fitted to
the sections, a smooth strut its diameter on its axis (1 %), long waves along it its
thickness varying by twice their root mean square (5 %), its centres on the axis, the
dross moving them toward the downward side, a bead and a particle apart from a strut in
its sections (a bead larger than the strut there) left out of its circles, those of the
strut alone, where the outline of all the pieces draws a circle 0.2 mm off the axis or
flattens it to 1.6 mm; the defaults, the excess thickness of struts of 0.3 mm by angle
that Bagheri et al. (2017) measured (struts of 3 mm, sixteen seeds,
voxels of 0.01 mm: 30 µm at 0°, 15 µm at 30° and 45°); a bcc cell with a dross of 0.05 mm
falling as `u²`, at the same density, stiffer along the build direction than the cell of
its mechanical diameters (8 %) and softer across it (5 %); the tool of the interface, its
table and figure, its voxels refused when too coarse. Slow: struts of 0.3 mm, lying and
upright, two seeds, voxels of 7.5 µm, `mechanical < volume < caliper < envelope`, the
dross lowering a lying strut, flattening it and deepening it in its vertical plane, the
upright one bearing as its nominal diameter (2 %).
