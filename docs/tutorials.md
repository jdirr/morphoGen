# Tutorials

Twenty-three studies to follow from start to end. All but one are written in Python
snippets that follow each other in one session and run in seconds to a few minutes each,
at sizes chosen for that; the tests of morphoGen run them at each change, so that they
stay correct. One is a tour of the graphical interface, which runs the same functions
from forms. The last three are [applications](#applications): a field each, from the
microstructure to the number that its engineers use. Each page shows the figures of its
own snippets.

::::{container} gallery tutorials

:::{container} gallery-card
```{image} _static/tutorial/study_sections.png
:alt: sections of a Boolean model of spheres
```

**[A whole study](tutorial.md)** — SiC particles in an aluminium alloy, from the
installation to a behaviour learned from its responses: generation (command line,
Python, interface), measures against theory, percolation, apparent moduli and the size
of the representative volume, a plastic loading path, exports for MFront, Abaqus and
AMITEX_FFTP.

*Start here. About a minute in all.*
:::

:::{container} gallery-card
```{image} _static/tutorial/rve_variance.png
:alt: the variance of the volume fraction of spheres and of fibres against the volume
```

**[How large is a representative volume?](tutorial_rve.md)** — the statistics of
Kanit et al.: the variance of a property against the volume for spheres, whose
correlations are short, and for fibres on Poisson lines, whose correlations never stop;
the volumes that a precision asks for; the windows of one large image; the conductivity
and the bulk modulus of a composite from a configuration, with its report.

*About half a minute.*
:::

:::{container} gallery-card
```{image} _static/tutorial/rubber_tests.png
:alt: the tests of a rubber and the laws fitted to them
```

**[A rubber, from its tests to its tearing](tutorial_rubber.md)** — the finite strains:
a hyperelastic law fitted to three tests, the softening of Mullins at a material point,
a filled rubber stretched by half its length, and a cracked strip that tears at the
stretch of Rivlin and Thomas (the phase field in finite strains).

*About two minutes.*
:::

:::{container} gallery-card
```{image} _static/tutorial/geometry_mesh.png
:alt: the cut of a conforming mesh of three phases
```

**[Exact geometry, from implicit functions to meshes](tutorial_geometry.md)** — a
composite of three phases from the implicit function of each phase to its sections,
its surfaces (STL), its conforming mesh, and three solvers on the same geometry:
voxels, finite elements, extended finite elements.

*About forty seconds; needs the mesher MMG (extra `mesh`).*
:::

:::{container} gallery-card
```{image} _static/tutorial/iga_auxetic.png
:alt: a sheet with alternating holes before and after its optimization, and its Poisson's ratio
```

**[Isogeometric analysis, from a patch to an auxetic sheet](tutorial_iga.md)** — the
geometry exact on NURBS patches: Lamé's cylinder at the third order, periodic cells
(square, hexagonal, cut along no straight line), the hole of largest bulk modulus on
the bound of Hashin and Shtrikman, and a perforated sheet whose Poisson's ratio the
shape optimization brings to -0.8 at a given stiffness.

*About twenty seconds.*
:::

:::{container} gallery-card
```{image} _static/tutorial/contact_crush.png
:alt: the stress of a block with a slot against its compression, and the areas in contact
```

**[Contact and damage](tutorial_contact.md)** — a block with a flat pore crushed between
two platens until the pore closes on itself, an indenter that reads its modulus, the
walls of a periodic cell that touch along a loading path; then the damage laws at a
material point (Lemaitre, Kachanov and Rabotnov, Mazars) against their closed forms, and
a composite whose matrix fails.

*About twenty seconds.*
:::

:::{container} gallery-card
```{image} _static/tutorial/fracture_cleavage.png
:alt: the damage of the cleavage planes of a polycrystal, its stress, and the probability of cleavage
```

**[How a microstructure breaks](tutorial_fracture.md)** — interfaces that debond at
their strength and with their fracture energy, a pore that doubles the utilization of a
cyclic load, a crystal of magnesium that twins one way and not the other and a textured
polycrystal that keeps the asymmetry, a crystal and a polycrystal of iron that cleave,
and the probability of cleavage by the local approach of Beremin.

*About half a minute.*
:::

:::{container} gallery-card
```{image} _static/tutorial/texture_poles.png
:alt: the pole figures of an orientation map
```

**[From an orientation map to a textured polycrystal](tutorial_texture.md)** — an EBSD
map read with its axes, its grains and its texture (pole figures, the disorientations of
the boundaries), the stiffness of its polycrystal, a tension in which its lattices turn,
the fibres that a large extension forms, and a polycrystal of space with the texture of
the map.

*About twenty seconds.*
:::

:::{container} gallery-card
```{image} _static/tutorial/morphology_capacities.png
:alt: the capacities of balls and segments of a Boolean model, measured and in closed form
```

**[Mathematical morphology, from random sets to the model of an image](tutorial_morphology.md)**
— the Choquet capacity probed on the exact geometry and Matheron's tests of a Boolean
model, dilation, erosion, opening, closing and granulometry, the four Minkowski
functionals exactly against Miles' formulae, the stereology of sections, and the model of
a tomography found among the candidates.

*About fifteen seconds.*
:::

:::{container} gallery-card
```{image} _static/tutorial/images_envelope.png
:alt: the covariance and the Euler curve of a scan, with the bands of the realizations of two models
```

**[From tomographies and micrographs to stochastic models](tutorial_images.md)** — a scan
segmented and measured, the candidate models fitted and ranked through the same imaging,
the best one tested against the image (a global envelope test), the sizes of spheres from
a micrograph (Saltykov's unfolding), the conductivity of the scan from its model; real
images of rocks from the digital rock benchmark.

*About three minutes.*
:::

:::{container} gallery-card
```{image} _static/tutorial/plane_grains.png
:alt: the triangles of the grains of a sheet grown from seeds of the plane
```

**[Polycrystals of the plane, meshed and solved in their plane](tutorial_plane.md)** — the
grains of a rolled sheet grown from elliptical seeds, their exact polygons meshed by
triangles, the stiffness of the sheet under the three uniform conditions, the section of a
polycrystal of space, an orientation map meshed by its pixels, a plastic path and the files
of Abaqus.

*About a minute.*
:::

:::{container} gallery-card
```{image} _static/tutorial/fibres_section.png
:alt: the triangles of the section of a ply of fibres, its fibres meshed by their discs
```

**[Fibre composites in their plane](tutorial_fibres.md)** — the fibres of a ply packed at
random and meshed by their exact discs, the stiffness and the conductivity of the composite
across and along its fibres under the three conditions, the connections of Hill to round-off
and the bounds of Hashin and Shtrikman, the permeability of the dry preform by the Stokes
flow through its pores, misaligned fibres meshed by their exact contours, the files of
Abaqus.

*About half a minute.*
:::

:::{container} gallery-card
```{image} _static/tutorial/honeycomb_mesh.png
:alt: the triangles of the walls and the lumens of a hexagonal honeycomb
```

**[Honeycombs in their plane](tutorial_honeycombs.md)** — a hexagonal honeycomb of
aluminium meshed by its exact lumens, its stiffness and conductivity in space by the finite
elements of its plane: along its prisms the fraction of the walls of aluminium's, to
round-off; across them isotropic, beside the beams of Gibson and Ashby; the conditions on
the window, the density, random honeycombs and the files of Abaqus.

*About twenty seconds.*
:::

:::{container} gallery-card
```{image} _static/tutorial/plates_warping.png
:alt: the curvatures of two plies cooled after their cure against the angle of the upper ply
```

**[Periodic plates](tutorial_plates.md)** — plates solved on their cells through their
thickness, their stiffness of Kirchhoff and Love: plies from their fibres stacked into
laminates, exactly those of the classical theory, an unsymmetric laminate that warps as it
cools, Timoshenko's bimetal, a sandwich panel over a honeycomb core, isotropic in its plane
and stiffer than its skins alone, a printed hygromorph that curls across its stripes, the
thermal vias of a circuit board, a sieve against Sampson's hole and a micro-perforated panel
against Maa's.

*About a minute.*
:::

:::{container} gallery-card
```{image} _static/tutorial/mre_field.png
:alt: the magnetization, magnetostriction and stiffening of iron spheres in a silicone
```

**[Magnetorheological elastomers](tutorial_mre.md)** — iron spheres in a soft silicone,
in chains along the field or on a cubic lattice: their magnetization curves, the
magnetostriction of a free rod (the field outside loading its faces) and the stiffening of a
film in a rheometer, at finite strains with the displacement and the magnetic potential
solved together; the storage and loss moduli of a viscoelastic silicone; a random
elastomer in a configuration.

*About four minutes.*
:::

:::{container} gallery-card
```{image} _static/tutorial/hierarchy_zoom.png
:alt: sections of the four levels of a lattice of lattices, one inside the other
```

**[Hierarchical structures, four levels deep](tutorial_hierarchy.md)** — an octet truss
whose struts are cubic lattices of cubic lattices of cubic lattices: its levels one inside
the other, its stiffness level by level from the smallest, the stability that the levels
give its struts, and the iterated homogenization against the full image of particles made
of lamellae.

*About two minutes.*
:::

:::{container} gallery-card
```{image} _static/tutorial/domains_platelet.png
:alt: the Landau flux-closure state and the S state of a permalloy platelet
```

**[Magnetic domains](tutorial_domains.md)** — micromagnetics on voxels: the flux-closure
domains of a platelet of permalloy, the hysteresis of a nanocrystalline magnet whose
grains are coupled or not by their exchange (Stoner and Wohlfarth's remanence, and its
enhancement), the precession and reversal in time of a particle of cobalt, and small
particles that the heat turns (superparamagnetism, against Langevin).

*About a minute and a half.*
:::

:::{container} gallery-card
```{image} _static/tutorial/steel_fit.png
:alt: the tests of a steel and the responses of the bricks found for it
```

**[A steel, from its tests to its bricks](tutorial_steel.md)** — a behaviour assembled
from elementary bricks and identified on a tension and cycles: a rheological formula
calibrated by least squares, the search of the bricks that explain the tests with the
fewest parameters, the parameters that the tests tell (standard errors, correlations)
and the test that tells the others, the command line, and the steel as the matrix of
a composite.

*About three minutes.*
:::

:::{container} gallery-card
```{image} _static/tutorial/resin_composite.png
:alt: the creep of a resin alone and with glass beads
```

**[A resin that creeps — springs and dashpots](tutorial_resin.md)** — linear
viscoelasticity: the networks of Maxwell, Zener, Burgers and a Norton element under one
creep, the network of a resin found from its creep and relaxation tests and written
back as its formula, whether it is linear, and glass beads that lower its creep more
than its elastic strain.

*About a minute.*
:::

:::{container} gallery-card
```{image} _static/tutorial/interface_fracture.png
:alt: the tab Fracture of the graphical interface
```

**[A study in the graphical interface](tutorial_interface.md)** — the menus, the
workspace and the search of the page along a small study: a morphology, its measures, a
loading path, a crack, its files.

*No code. A few seconds per step.*
:::

::::

## Applications

Three fields, each from the microstructure to the number that its engineers use — a
tortuosity, an absorption coefficient, a thermal resistance —, set against the relations
of the field and the measurements it publishes. The [case studies](cases.md) go further
still, each against a published study.

::::{container} gallery tutorials

:::{container} gallery-card
```{image} _static/tutorial/battery_flakes.png
:alt: sections of an electrode of spheres and of flakes laid flat, and the tortuosity of flakes against their aspect ratio
```

**[A battery electrode, from its particles to its tortuosity](tutorial_battery.md)** —
the pores of a lithium-ion electrode: packings of spheres against Bruggeman's relation,
flakes of graphite laid flat by the calendering, turned at random or standing on end,
the carbon and the binder that bridge the particles for the electrons and narrow the way
of the ions, and the resistance of an electrode to its ions.

*Energy storage. About seven minutes.*
:::

:::{container} gallery-card
```{image} _static/tutorial/acoustics_layers.png
:alt: the absorption of layers of a foam against the frequency, and their mean absorption against the size of the cells
```

**[A sound absorber, from its cells to its absorption](tutorial_acoustics.md)** — the
six parameters of an open-cell foam from its pores (a Stokes flow, a conduction, a
diffusion), the model of Johnson, Champoux, Allard and Lafarge checked on exact pores,
the absorption of layers on a wall, the size of the cells that each thickness wants, and
the noise reduction coefficient in a room.

*Acoustics. About a minute and a half.*
:::

:::{container} gallery-card
```{image} _static/tutorial/thermal_joints.png
:alt: the conductivity of alumina spheres in silicone, and the temperature across joints of five fillers
```

**[A thermal interface material, from its fillers to its conductivity](tutorial_thermal.md)**
— spheres of alumina in a silicone against Maxwell's formula and the bounds, what the
voxels make of the contacts between particles, flakes of boron nitride (a crystal of
anisotropic conductivity) laid flat or turned at random, and the temperature that a
joint costs a processor.

*Thermal management. About five minutes.*
:::

::::

What the tutorials do not cover is in the [guide to the physics](physics.md) (every
problem of the homogenization module, in snippets that the tests run too), the
[recipes](howto.md) (short answers to "how do I...") and the [gallery](gallery.md) (a
configuration to start from for each model and solver).

```{toctree}
:hidden:
:maxdepth: 1

tutorial
tutorial_rve
tutorial_rubber
tutorial_geometry
tutorial_iga
tutorial_contact
tutorial_fracture
tutorial_texture
tutorial_morphology
tutorial_images
tutorial_plane
tutorial_fibres
tutorial_honeycombs
tutorial_plates
tutorial_mre
tutorial_hierarchy
tutorial_domains
tutorial_steel
tutorial_resin
tutorial_interface
tutorial_battery
tutorial_acoustics
tutorial_thermal
```
