# 195. The espresso puck: a tamped bed of ground coffee and the flow through it (`models.coffee`, `homogenization.packed_beds`)

**Grains.** Ground roasted coffee has a bimodal law of sizes (laser diffraction): coarse
grains, broken until they pass the burrs, whose volume distribution peaks near 300 to 400 um
for espresso grinds, and fines, fragments of the cell walls below 100 um, whose peak lies at 25
to 50 um, the size of the cells (Cameron et al. 2020, Fig. 2; Mo et al. 2023, Table 1: 27.5
and 29.2 % of the volume below 100 um, Sauter diameters of 90.1 and 81.0 um). The model
draws equivalent diameters $d$ from a law for each family, by number, until the spheres of
their volumes fill the shares $(1 - w)\phi V$ and $w\phi V$ of the box ($w$ the share of the
fines, $\phi$ the solid fraction). An irregular grain is a convex polyhedron, the hull of
random points of the surface of an ellipsoid of relative axes $(1, u, v)$, $u, v$ uniform in
$[\beta, 1]$, centred on its centroid and scaled to the volume $\pi d^3/6$; a realization draws
a few such shapes and turns each grain at random.

**Tamping.** The compaction of a powder in a die follows Kawakita & Lüdde (1971): the volume
falls by $C = (V_0 - V)/V_0 = abP/(1 + bP)$ under the pressure $P$, $a$ the largest fall and
$1/b$ the pressure of half of it, so that the solid fraction of a bed poured at $\phi_0$ is
$\phi(P) = \phi_0/(1 - C)$, and the pressure of a fraction is $P = C/(b(a - C))$ with $C = 1 -
\phi_0/\phi$, up to $\phi_0/(1 - a)$. No fit of the law to ground coffee was found: the
defaults $\phi_0 = 0.4$, $a = 0.35$, $b = 0.05$ kPa$^{-1}$ are assumptions, which give $\phi =
0.517$ under the 98 N of the tamp of Cameron et al. (2020) on a basket of 58 mm (37 kPa). A
swelling of 15 % of the diameter would raise it to $0.517 \times 1.15^3 = 0.79$ without the
flattening of the contacts, near the solid fraction of 0.8272 that Cameron et al. (2020) take
for the packed bed (after Moroney 2016). The coarse grains are packed to $(1 - w)\phi$ by
hard-particle Monte Carlo (§176), then the fines are added one after another, the largest
first, each where it overlaps no grain: two lists of cells, the large ones of the coarse
grains and the small ones of the fines, keep the tests local whatever the ratio of their sizes.

**Fines migration.** The fines that the water carries towards the filter (Ellero & Navarini
2019) are graded along the axis $z$ of the puck: each fine draws its height from the density
$\lambda e^{-\lambda t}/(1 - e^{-\lambda})$, $t = z/H$ from the outlet, $\lambda = \ln R$ for the
ratio $R$ of their number densities at the outlet and at the inlet, and its trial positions
stay within an eighth of the puck of that height (reflected at its faces), so that the fines
keep their profile where they crowd; the share of the fines in the lower half is $(1 -
e^{-\lambda/2})/(1 - e^{-\lambda}) = \sqrt R/(1 + \sqrt R)$, less a correction of order
$\lambda w^2/24$ for the slabs of width $w = 1/8$. A fine that finds no room there is placed
where there is room (counted in the summary). Micro-tomographies of spent capsules show the
opposite gradient of porosity after extraction, more porous at the outlet, which Mo et al.
(2023) relate to the erosion of the grains: the migration is an option, not a law.

**Swelling.** Water swells the grains by about 15 % of their diameter within four minutes
(Hargarten, Kuhn & Briesen 2020); other measurements saw no swelling within ten minutes (Maille
et al. 2021). The model scales each grain about its centre by $1 + s$, the bed confined: the
grains in contact overlap, and the solid fraction lies between $\phi$ and $\phi(1 + s)^3$.

**Percolation.** Darcy's law through a bed of height $H$ under the pressure drop $\Delta P$
gives the filtration velocity $q = k\Delta P/(\eta H)$ and the flow rate $Q = qA$; the defaults
are those of an espresso, 9 bar (Cameron et al. 2020), a bed of 8.4 mm and water of 0.315 mPa
s (Grudeva, Moroney & Foster 2026, Table 1), a basket of 58 mm (an assumption). The
permeability of a realization is that of the lattice Boltzmann method on its voxels (§67,
`homogenization.flow`), compared with Kozeny and Carman's, $k = \epsilon^3/(5S_V^2)$ with the
measured porosity $\epsilon$ and area of the walls of the pores per unit volume $S_V$ (Carman
1937; for spheres $k = \epsilon^3 d^2/(180(1 - \epsilon)^2)$). The measured permeabilities of
coffee beds are $10^{-14}$ to $10^{-13}$ m$^2$ (Corrochano et al. 2015); Mo et al. (2023) find
$5.5 \times 10^{-13}$ m$^2$ on micro-tomographies of a capsule and a porosity of 0.17. The flow
of an espresso, near 40 g in 30 s, asks less: $k = Q\eta H/(A\Delta P) \approx 2 \times
10^{-15}$ m$^2$, the gap that swelling, the compaction of the bed by the flow and its inertia
leave open.

**Localization.** With the voxels of the pores sorted by their axial velocity $v$, $F(f)$ is
the share of the flux carried by the fastest fraction $f$ of the pore volume. For a plug flow
$F = f$; between two plates ($v \propto 1 - s^2$), $F = \tfrac32 f - \tfrac12 f^3$, so that the
fastest tenth carries 0.1495 of the flux and half of it passes through $2\cos 80° = 0.347$ of
the pores; in a tube ($v \propto 1 - \rho^2$), $F = 2f - f^2$, 0.19 and $1 - 1/\sqrt2$. The Gini
coefficient $2\int_0^1 F\,df - 1$ is 0, $1/4$ and $1/3$; the participation number of the
kinetic energy $e \propto |v|^2$, $(\sum e)^2/(N\sum e^2)$ (Andrade et al. 1997), is 1, $7/10$
($\langle(1 - s^2)^2\rangle^2/\langle(1 - s^2)^4\rangle = (8/15)^2/(128/315)$) and $5/9$. The
channelling index of a bed is $F(0.1)$.

**Extraction.** After Cameron et al. (2020), the water of the pores (porosity $\epsilon$)
carries the solubles at the concentration $c$, $\epsilon\,\partial_t c + q\,\partial_z c =
\sum_i b_iG_i$, each family of spherical grains of radius $a_i$ and fraction $\phi_i$ of the bed
($b_i = 3\phi_i/a_i$) holding the concentration $c_{s,i}$, which diffuses in it ($D_s$) and
leaves its surface at the rate $G_i = k\,c_{s,i}(c_{s,i} - c)(c_{sat} - c)$, with the constants
fitted by Cameron et al. (2020, Eq. 28), $D_s = 6.25 \times 10^{-10}$ m$^2$/s and $k = 6 \times
10^{-7}$ m$^7$ kg$^{-2}$ s$^{-1}$, $c_{sat} = 212.4$ kg/m$^3$ (their tables, quoted by Lee et al.
2022) and $c_{s,0} = 310$ kg/m$^3$ (Grudeva, Moroney & Foster 2026); the density of the dry
grains, 1000 kg/m$^3$, is an assumption that bounds the yield by $c_{s,0}/\rho = 0.31$, near
the upper limit of about 30 % of Cameron et al. (2020). The bed is cut into finite volumes along
$z$ (upwind) and each grain into spherical shells, the system integrated by a backward
differentiation formula. Without flow, a bed rich in solubles ($\phi c_{s,0} > c_{sat}$, with
$\epsilon + \phi = 1$) saturates its water and keeps $(\phi c_{s,0} - \epsilon c_{sat})/\phi$ in
its grains.

Validated in `tests/test_food_particles.py`: Kawakita's law at zero and infinite pressure, at
half its fall, and its inverse; dry beds of irregular grains without overlap, the fractions of
the coarse grains and of the fines within their last grain, the porosity of the voxels that of
the exact volumes, the exact specific surface within 3 % of the closed form (the mean area of
the polyhedra by 2000 hulls); dilute fines of profiles $R = 1$ and $4$ in the lower half within
four standard deviations of $\sqrt R/(1 + \sqrt R)$, their bands near the exponential; swollen
grains of volumes $(1 + s)^3$ times the dry ones, overlapping, their fraction between $\phi$
and $\phi(1 + s)^3$; Kozeny-Carman for spheres and Darcy's law and its inverse; the
localization of the Poiseuille flows between plates and in a tube against the closed forms
above, and of the lattice Boltzmann flow of a slit against the parabola at its nodes; a dense
packing of spheres (porosity 0.45) whose lattice Boltzmann permeability lies within 20 % of
Kozeny and Carman's; the mass balance of the extraction and the saturated equilibrium without
flow.
