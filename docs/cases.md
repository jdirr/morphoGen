# Case studies

Studies from start to end, each set against published work: two from industry,
where a lattice of titanium is sized and its fatigue is read from tests on specimens;
two from research, where the classical laws of lattices and of packed beds are found
again; one from public tomographies, where the cracks that a record does not mention are
found, measured and costed; the others are validations, where a model of fracture is compared with
beams that were broken and with blocks cracked under tension, shear and rotation, in the terms of ASME
V&V 20, fitted laws of a polymer with tests that they were not fitted to, the beam of a
composite wing box with its bending and twist measured, the stiffness of a foam
computed from its tomography with its compression tests, the lattices of one shape printed
in polyamide at five sizes, learned laws with the loading paths and the network of others,
the tortuosity factors computed on the tomographies of battery electrodes with those
measured on the electrodes, the temperatures and the hardness of walls welded bead by bead with
those of walls that the model had not seen, the stiffness of printed beads with that of the
sheets of a benchmark of NIST, the strength of printed concrete in four tests with the one
predicted from a single kind of bending, the force that a printed lattice passes on under a falling
weight with that of drop-tower tests, the Poisson's ratio of printed auxetic cells with the one
that their drawing gives between the marks of a camera, and the stiffness that zones of softer or
thicker cells take from a lattice or give it with compression tests. Each page
is a script in snippets that follow each other in one session, with the values that
they print and the figures that they draw; the tests of morphoGen run them at smaller
sizes, so that they stay correct. Their data come from the papers cited on each page;
their text and figures are morphoGen's. The [page of verification and
validation](verification.md) says what such comparisons establish, and what the
verification of the code and of the computations adds.

::::{container} gallery tutorials

:::{container} gallery-card
```{image} _static/cases/implant_anisotropy.png
:alt: the Young's modulus of two lattices of titanium along the directions of a plane
```

**[Sizing the porous part of a titanium implant](case_implant.md)** — cubic and diamond
lattices of Ti6Al4V melted by laser, set against their specimens (Ahmadi et al. 2015):
the knock-down factors of the as-built lattices, the density of each cell for a modulus
of 3 GPa, its strength, its modulus in every direction, its pores, its struts and its
permeability; which to choose, and when.

*Industry. About forty minutes; eight compressions in plasticity on 64³ voxels.*
:::

:::{container} gallery-card
```{image} _static/cases/fatigue_tension.png
:alt: the largest principal stress in sections of three cells of a lattice compressed at their yield stress
```

**[The fatigue of titanium lattices in compression](case_fatigue.md)** — why the cubic
lattice outlasts the diamond and the rhombic dodecahedron in the tests of Amin Yavari
et al. (2013, 2015): the tension that bending makes in the struts, three readings of a
cycle (the largest principal stress, Crossland's and Dang Van's criteria), the
collapse of the normalized S–N curves, the endurance of the cells predicted from one of
them, and from coupons of the alloy as built (FatigueData-AM2022).

*Industry. About half an hour.*
:::

:::{container} gallery-card
```{image} _static/cases/lattices_strength.png
:alt: the strength of the octet truss and of the Kelvin cell against their density
```

**[Stretching or bending: the scaling laws of lattices](case_lattices.md)** — Maxwell's
rule, and the laws of Deshpande, Ashby and Fleck (2001) found by frames of beams: the
modulus ρEs/9 and the strength ρσys/3 of the octet truss, the slopes 1 and 2 of
stretching and bending, the buckling of light lattices; and where the solid cells, nodes
included, part from the frames.

*Research. About a quarter of an hour.*
:::

:::{container} gallery-card
```{image} _static/cases/packings_drag.png
:alt: the drag of random packings of spheres against their volume fraction
```

**[The permeability of random packings of spheres](case_packings.md)** — packings from
10 % to 60 % by random addition and by growth, their Stokes flow by the lattice
Boltzmann method, their drag against Carman's law and the fits of van der Hoef et al.
(2005) and Tenneti et al. (2011), with the resolution and the scatter of the
realizations.

*Research. About ten minutes.*
:::

:::{container} gallery-card
```{image} _static/cases/mortar_curves.png
:alt: the force against the deflection of six notched beams of mortar and of the model
```

**[Six notched beams of mortar, computed and measured](case_mortar.md)** — a validation
in the terms of ASME V&V 20: the published curves of six beams in three-point bending,
the phase-field cohesive zone model fed by three readings of the mortar's tests, the
uncertainty of its grids, of its inputs and of the data, and what the comparison says.

*Research. About an hour.*
:::

:::{container} gallery-card
```{image} _static/cases/mixed_mode_forces.png
:alt: the shear and tensile forces of two mixed-mode tests of mortar, measured and computed
```

**[Mixed-mode cracks in mortar, driven by their measured edges](case_mixed_mode.md)** —
five tests of the CARPIUC benchmark: a notched section whose edges follow those
measured by image correlation, image after image, through tension, shear and rotation;
its forces and cracks against the measured ones, and the comparison of V&V 20 of the
peak shear of the first propagation of each test.

*Research. About twenty-five minutes.*
:::

:::{container} gallery-card
```{image} _static/cases/polyurethane_holdout.png
:alt: the curves of eighteen dumb-bells of a polyurethane adhesive and the errors of four laws held out in four ways
```

**[A polyurethane adhesive, fitted and tested on coupons it has not seen](case_polyurethane.md)**
— four hyperelastic laws fitted to eighteen tension tests, then scored on a coupon, a
strain rate and a range of strain held out, and read where their force stops rising; the law
found again from the measured fields of a T-shaped specimen, and judged on the eighteen.

*Research. About a minute.*
:::

:::{container} gallery-card
```{image} _static/cases/wing_box_response.png
:alt: the bending and the twist of a tailored composite wing box under a force at its tip, measured and computed
```

**[A tailored composite wing box, its bend–twist coupling computed and measured](case_wing_box.md)**
— the box of NASA Langley whose covers of unbalanced angle plies twist it as it bends
(Wijayratne 2004): its cross-section homogenized into Timoshenko's beam with its couplings,
against the report's closed-form box and the bending, the twist and the strains of the
test; which of the report's two shear moduli the test takes, what its brackets add, the
twist at the tip that no beam has, and its first ply failure.

*Research. About a minute.*
:::

:::{container} gallery-card
```{image} _static/cases/alsi_foam_moduli.png
:alt: the moduli of three specimens of an aluminium foam, tested and computed from their scans
```

**[A closed-cell aluminium foam, its stiffness from its tomography](case_alsi_foam.md)** —
three plates of an AlSi10Mg foam (Schlüter et al. 2026): their cells and walls from the
scans, their thickness read through the raw scans, the walls' modulus from 306 indents, the
cores of the plates compressed between platens by the FFT solver and the effect of their
voxels, against the tests as the paper measures them, the paper's own computations and
Gibson and Ashby's scaling; and the anisotropy of the tests, from the plates whole, the ends
they stood on and the walls the platens touched.

*Research. About five minutes, the data fetched by range requests from Zenodo; the
anisotropy an hour and a half more, and 12 GB of scans.*
:::

:::{container} gallery-card
```{image} _static/cases/electrodes_tortuosity.png
:alt: the through-plane tortuosity factors of fourteen battery electrodes, computed on their images and measured
```

**[The tortuosity of lithium-ion electrodes, images against measurements](case_electrodes.md)**
— the fourteen electrodes of NMC and graphite of Usseglio-Viretta et al. (2018), their
tomographies completed with carbon and binder: the through-plane tortuosity factor of
their pores computed as TauFactor computes it, against the paper's values and the
impedance of the electrodes, the carbon and binder impermeable or not, the anisotropy,
Bruggeman's relation, and the resolution and size of the volumes.

*Research. About half an hour; 119 MB downloaded once.*
:::

:::{container} gallery-card
```{image} _static/cases/ded_walls_sheet.png
:alt: the middle of a cracked wall straightened out of its tomography, and the cracks found in it
```

**[Thin walls built by laser, sound and cracked](case_ded_walls.md)** — thirteen walls of
316L deposited by laser (Gonzalez-Val et al. 2021), six of them cracked, which their
record does not say: the cracks counted, measured and followed through the thickness, their
cost in stiffness, the walls as built against their drawing, where the thermocouples of
the plate were, and the temperature of three builds predicted from a fourth.

*Research. About a quarter of an hour; one scan of 0.4 GB fetched by range requests from Zenodo.*

```{image} _static/cases/waam_walls_interpass.png
:alt: the temperature of the plates of twelve welded walls as each layer starts, measured and computed
```

**[Twelve steel walls welded bead by bead, their heat, hardness and shape](case_waam_walls.md)**
— the walls of an open repository of wire-arc additive manufacturing, with dwells of 0 to
240 s between their layers: the heat of the growing wall calibrated on one of them and
predicted on the others, within 15 K but for the two without a dwell; and their hardness by
the metallurgy of many thermal cycles, which does no better than a copy of the
profile measured on another wall. Their scans give the thickness, the waves and the flat plate
that each wall holds.

*Research. About ten minutes.*
:::

:::{container} gallery-card
```{image} _static/cases/pa12_lattices_size.png
:alt: the strength of struts and the modulus of cells of polyamide 12 over those of the bulk, against the diameter of the struts
```

**[Why small printed lattices are softer than they should be](case_pa12_lattices.md)** — one
cell of laser-sintered polyamide 12 at five sizes, its struts and its lattices (Cobian et al.
2024): the design computed and the largest cell on it, the smallest four times softer; the
surface and the pores cleared, the loss found in 230 single struts, and most of it recovered in
a block of a thousand cells.

*Research. About two minutes.*
:::

:::{container} gallery-card
```{image} _static/cases/learned_paths_cyclic.png
:alt: the stress along two cyclic paths, by finite elements and by three learned laws
```

**[A learned law on the loading paths of others](case_learned_paths.md)** — the learned laws of
morphoGen on 9,957 published paths of a fibre composite, against the network of their authors
(Wu et al. 2020): 1 % on random walks after minutes of training, up to 37 % on cycles, and what
the domain, the conformal band and a held strain say of it.

*Research. About forty-five minutes, most of it training.*
:::

:::{container} gallery-card
```{image} _static/cases/printed_pc_moduli.png
:alt: the Young's moduli of sheets of printed polycarbonate at three angles from their beads, measured and computed, and their dependence on the height over which the beads are bonded
```

**[Printed polycarbonate, its stiffness from its pores and its bonds](case_printed_polycarbonate.md)**
— NIST's benchmark AMB2018-03 (Cole et al. 2020), sheets of parallel beads: the shape of the
beads from the porosity of the scans, what the scanner loses of their pores, the bonds that a
grid of voxels adds, and the moduli at 0, 45 and 90 degrees against the tests, with the moulded
polymer and with the one that the test along the beads demands.

*Research. About a minute.*
:::

:::{container} gallery-card
```{image} _static/cases/printed_concrete_predictions.png
:alt: the strengths of mixes of printed concrete predicted from three-point bending against those measured in four-point bending and in splitting
```

**[Printed concrete, its layer interfaces from one bending test](case_printed_concrete.md)** — the
interlaboratory study of RILEM TC 304-ADC, 34 mixes: the strengths of the bulk and of the
interface from three-point bending, and from them four-point bending (a tenth too strong),
splitting (30 % too strong across the layers, 42 % in cast concrete) and the moduli, a plain miss.

*Research. About four minutes.*
:::

:::{container} gallery-card
```{image} _static/cases/drop_tower_impacts.png
:alt: the force that a printed lattice passes on under a falling weight at three speeds, computed, with the peaks of the tests
```

**[A striker dropped on a printed lattice](case_drop_tower.md)** — the drop-tower tests of Zhai
et al. (2026) on a re-entrant lattice of a polymer that relaxes while it is hit: a frame in large
rotations under a striker of finite mass gives the growth of the peak with the speed, and a
force 15 to 26 % too high, less than what the thickness of the printed ribs leaves open.

*Research. About two minutes.*
:::

:::{container} gallery-card
```{image} _static/cases/printed_auxetics_ratios.png
:alt: a bow-tie cell with the marks that a camera follows, and the Poisson's ratios of printed cells predicted against measured
```

**[Printed bow-tie cells, a ratio that depends on its marks](case_printed_auxetics.md)** — nine shapes
of auxetic cells in nylon with short or continuous glass fibres (Giorleo et al. 2026): their
Poisson's ratio from the drawing and the marks read on the photographs, right for the cells of 30
and 40 mm and too small for those of 20 mm, the two ratios of a lattice, and the stiffness that a
filament adds where it lies.

*Research. About a minute.*
:::

:::{container} gallery-card
```{image} _static/cases/tensegrity_lattices_tests.png
:alt: the compressions of printed lattices with and without a soft layer, with and without thicker cells under a punch, and the curves of one of them against its frame in large displacements
```

**[Softer or stiffer by zones, two graded lattices](case_tensegrity_lattices.md)** — printed lattices
of tensegrity-inspired cells with a soft layer, or with thicker cells under a punch (Al
Sabouni-Zawadzka et al. 2027): the joints fitted on solid cells, the gain of the thicker cells found
to a quarter, and a stiffness half to a third of that computed, which the buckling of the struts traces,
for two of the four lattices, to a displacement outside them.

*Research. About a minute.*
:::

::::

The [benchmarks](benchmarks.md) go the other way: cases with references of known
uncertainty, open to every code, morphoGen's results among the others.

```{toctree}
:hidden:
:maxdepth: 1

case_implant
case_fatigue
case_lattices
case_packings
case_mortar
case_mixed_mode
case_polyurethane
case_wing_box
case_alsi_foam
case_electrodes
case_ded_walls
case_waam_walls
case_pa12_lattices
case_learned_paths
case_printed_polycarbonate
case_printed_concrete
case_drop_tower
case_printed_auxetics
case_tensegrity_lattices
```
