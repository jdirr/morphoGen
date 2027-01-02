# Gallery of examples

Each card below is one of the example configurations of morphoGen, its *templates*: the
image of its first realization, a line of description, the commands that reproduce it and
the configuration itself, to change at will. `morphogen template` lists them, `morphogen
template NAME -o NAME.yaml` writes one, `morphogen run NAME.yaml` runs it (`morphogen
optimize` for the topology optimizations, `morphogen laser` for the laser-architectured
sheets, `morphogen structure` for the parts from CAD files, `morphogen lattice` for the
lattice structures of struts), and the graphical interface (`morphogen gui`)
opens the form of each model filled with its template. The [tutorial](tutorial.md) walks
through a whole study; the [configuration reference](configuration.md) describes the configurations.

The images show the realization that `morphogen run` makes first (the realization 0 of the
seed of the template), in its domain: three faces of its box, each the section of the
microstructure computed in its plane, as the interface draws them (anti-aliased
interfaces, the colours of the phases, a colour per grain of a polycrystal). A planar
structure shows its x-y section, a template that studies a planar section of its volume
(`voxels.section`) that section, an optimization its design, and the thin structures that
the faces barely cut (the vascular tree, the aggregates, the networks of struts or fibres
and the open foams) the surface of their phase 1 in 3D. Some cards show a second
figure, what the run of the template computes: the curve of its loading path, or the
damage of a cell that broke, drawn from the files of the run. They are written by
`python docs/gallery/make_gallery.py`, which writes this page too.

## Point processes and Boolean models

Grains placed at random points: overlapping, penetrable or hard, clustered in aggregates, coated.

::::{container} gallery

:::{container} gallery-card
:name: gallery-boolean-spheres

```{image} _static/gallery/boolean_spheres.png
:alt: boolean_spheres
:loading: lazy
```

**`boolean_spheres`** — Boolean model of spheres: overlapping grains of a porous or granular medium, with its exact covariance and integral range.

```bash
morphogen template boolean_spheres -o boolean_spheres.yaml
morphogen run boolean_spheres.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/boolean_spheres.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-boolean-polyhedra

```{image} _static/gallery/boolean_polyhedra.png
:alt: boolean_polyhedra
:loading: lazy
```

**`boolean_polyhedra`** — The Poisson Boolean model: Poisson polyhedra on Poisson points, the grains of a WC–Co cermet (Jeulin 2021).

```bash
morphogen template boolean_polyhedra -o boolean_polyhedra.yaml
morphogen run boolean_polyhedra.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/boolean_polyhedra.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-penetrable-spheres

```{image} _static/gallery/penetrable_spheres.png
:alt: penetrable_spheres
:loading: lazy
```

**`penetrable_spheres`** — Penetrable spheres with impenetrable cores (Torquato's cherry-pit model), between the Boolean model and hard spheres.

```bash
morphogen template penetrable_spheres -o penetrable_spheres.yaml
morphogen run penetrable_spheres.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/penetrable_spheres.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-hardcore-spheres

```{image} _static/gallery/hardcore_spheres.png
:alt: hardcore_spheres
:loading: lazy
```

**`hardcore_spheres`** — Non-overlapping spheres by random sequential addition (jamming near 0.38).

```bash
morphogen template hardcore_spheres -o hardcore_spheres.yaml
morphogen run hardcore_spheres.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/hardcore_spheres.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-dense-packing

```{image} _static/gallery/dense_packing.png
:alt: dense_packing
:loading: lazy
```

**`dense_packing`** — A dense random packing of hard spheres grown to 0.6 by the Lubachevsky–Stillinger algorithm.

```bash
morphogen template dense_packing -o dense_packing.yaml
morphogen run dense_packing.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/dense_packing.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-cox-nanocomposite

```{image} _static/gallery/cox_nanocomposite.png
:alt: cox_nanocomposite
:loading: lazy
```

**`cox_nanocomposite`** — Particles clustered in the aggregates of a Boolean model (a Cox model), with a bound-rubber phase: carbon black in an elastomer.

```bash
morphogen template cox_nanocomposite -o cox_nanocomposite.yaml
morphogen run cox_nanocomposite.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/cox_nanocomposite.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-sequential-cox-boolean

```{image} _static/gallery/sequential_cox_boolean.png
:alt: sequential_cox_boolean
:loading: lazy
```

**`sequential_cox_boolean`** — Spheres falling five times as often in the union of those already there as outside it: chains and clusters (Jeulin 2021).

```bash
morphogen template sequential_cox_boolean -o sequential_cox_boolean.yaml
morphogen run sequential_cox_boolean.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/sequential_cox_boolean.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-iterated-dead-leaves

```{image} _static/gallery/iterated_dead_leaves.png
:alt: iterated_dead_leaves
:loading: lazy
```

**`iterated_dead_leaves`** — Dead leaves of the classes of dead leaves: the second generation of grains, non-convex and broken, as the leaves of a new tessellation (Jeulin 2021, §11.2.9).

```bash
morphogen template iterated_dead_leaves -o iterated_dead_leaves.yaml
morphogen run iterated_dead_leaves.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/iterated_dead_leaves.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-composite-dead-leaves

```{image} _static/gallery/composite_dead_leaves.png
:alt: composite_dead_leaves
:loading: lazy
```

**`composite_dead_leaves`** — The boundaries of a dead leaves tessellation of spheres dilated by a ball, connected at every fraction: composite leaves, each core laid on top of its ball (Jeulin 2021, ex. 11.13.4).

```bash
morphogen template composite_dead_leaves -o composite_dead_leaves.yaml
morphogen run composite_dead_leaves.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/composite_dead_leaves.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-colour-dead-leaves

```{image} _static/gallery/colour_dead_leaves.png
:alt: colour_dead_leaves
:loading: lazy
```

**`colour_dead_leaves`** — Crystals of two phases germinating in a melt, the second at a rate growing as t³: each point takes the first crystal over it, the rest stays liquid (Jeulin 2021, §11.4.1).

```bash
morphogen template colour_dead_leaves -o colour_dead_leaves.yaml
morphogen run colour_dead_leaves.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/colour_dead_leaves.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-dead-leaves-packing

```{image} _static/gallery/dead_leaves_packing.png
:alt: dead_leaves_packing
:loading: lazy
```

**`dead_leaves_packing`** — The intact grains of dead leaves shrinking with time: spheres that never overlap, a random packing of exact theory.

```bash
morphogen template dead_leaves_packing -o dead_leaves_packing.yaml
morphogen run dead_leaves_packing.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/dead_leaves_packing.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-coated-spheres

```{image} _static/gallery/coated_spheres.png
:alt: coated_spheres
:loading: lazy
```

**`coated_spheres`** — Hard spheres with a coating of constant thickness: three phases, homogenized by FFT.

```bash
morphogen template coated_spheres -o coated_spheres.yaml
morphogen run coated_spheres.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/coated_spheres.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-germ-grain

```{image} _static/gallery/germ_grain.png
:alt: germ_grain
:loading: lazy
```

**`germ_grain`** — Spheres on the germs of a hard-core Gibbs process, by birth and death of points (Jeulin 2021, §5.7).

```bash
morphogen template germ_grain -o germ_grain.yaml
morphogen run germ_grain.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/germ_grain.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-thinned

```{image} _static/gallery/thinned.png
:alt: thinned
:loading: lazy
```

**`thinned`** — A Boolean model of spheres thinned by a retention field: a slab of its full intensity, none in the other half, an inhomogeneous Boolean model (the model that a design of intensity writes).

```bash
morphogen template thinned -o thinned.yaml
morphogen run thinned.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/thinned.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-multi-boolean

```{image} _static/gallery/multi_boolean.png
:alt: multi_boolean
:loading: lazy
```

**`multi_boolean`** — A Boolean model of two components: each germ carries a ball of both, the second seen out of the first, with single balls of the second (Jeulin 2021).

```bash
morphogen template multi_boolean -o multi_boolean.yaml
morphogen run multi_boolean.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/multi_boolean.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-three-phase-boolean

```{image} _static/gallery/three_phase_boolean.png
:alt: three_phase_boolean
:loading: lazy
```

**`three_phase_boolean`** — Three phases of a Boolean random function of flat primary functions: cores, coated cores and grains of a current collector (Jeulin 2021, §9.11.2).

```bash
morphogen template three_phase_boolean -o three_phase_boolean.yaml
morphogen run three_phase_boolean.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/three_phase_boolean.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-thick-slice

```{image} _static/gallery/thick_slice.png
:alt: thick_slice
:loading: lazy
```

**`thick_slice`** — Flat boxes deposited at random in a thick slice, whose image in transmission is a dilution random function of their chords (Jeulin 2021, §15.6).

```bash
morphogen template thick_slice -o thick_slice.yaml
morphogen run thick_slice.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/thick_slice.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-slice-mixture

```{image} _static/gallery/slice_mixture.png
:alt: slice_mixture
:loading: lazy
```

**`slice_mixture`** — Two kinds of particles in a thick slice, large flat boxes and small rods aligned about the beam: the union of two thick slices, its covariance averaged over the kinds (Jeulin 2021, §15.6.3).

```bash
morphogen template slice_mixture -o slice_mixture.yaml
morphogen run slice_mixture.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/slice_mixture.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-hierarchical-boolean

```{image} _static/gallery/hierarchical_boolean.png
:alt: hierarchical_boolean
:loading: lazy
```

**`hierarchical_boolean`** — Boolean models of spheres in the cells of a Voronoi tessellation, at intensities drawn per cell: clusters at the scale of the cells (Jeulin 2021).

```bash
morphogen template hierarchical_boolean -o hierarchical_boolean.yaml
morphogen run hierarchical_boolean.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/hierarchical_boolean.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-boolean-aggregates

```{image} _static/gallery/boolean_aggregates.png
:alt: boolean_aggregates
:loading: lazy
```

**`boolean_aggregates`** — Aggregates of spheres whose germs fall in balls, implanted on Poisson points: non-convex grains (Jeulin 2021).

```bash
morphogen template boolean_aggregates -o boolean_aggregates.yaml
morphogen run boolean_aggregates.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/boolean_aggregates.yaml
:language: yaml
```

</details>
:::

::::

## Dead leaves, Gaussian fields and reconstructions

Random sets defined through random functions, and a random set rebuilt from its correlation functions.

::::{container} gallery

:::{container} gallery-card
:name: gallery-box-aggregates

```{image} _static/gallery/box_aggregates.png
:alt: box_aggregates
:loading: lazy
```

**`box_aggregates`** — Aggregates of rectangles, each the union of rectangles on the Poisson germs of another rectangle, extruded through the thickness (Jeulin 2021, exercise 14.3.1).

```bash
morphogen template box_aggregates -o box_aggregates.yaml
morphogen run box_aggregates.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/box_aggregates.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-dead-leaves

```{image} _static/gallery/dead_leaves.png
:alt: dead_leaves
:loading: lazy
```

**`dead_leaves`** — Dead leaves of spheres: a two-phase mosaic of non-convex grains with random crystal orientations (Jeulin 1997).

```bash
morphogen template dead_leaves -o dead_leaves.yaml
morphogen run dead_leaves.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/dead_leaves.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-sequential-dead-leaves

```{image} _static/gallery/sequential_dead_leaves.png
:alt: sequential_dead_leaves
:loading: lazy
```

**`sequential_dead_leaves`** — Two families of spheroidal leaves, prolate and flat, falling on a background until it is covered 1.5 times.

```bash
morphogen template sequential_dead_leaves -o sequential_dead_leaves.yaml
morphogen run sequential_dead_leaves.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/sequential_dead_leaves.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-dead-leaves-rank

```{image} _static/gallery/dead_leaves_rank.png
:alt: dead_leaves_rank
:loading: lazy
```

**`dead_leaves_rank`** — Dead leaves of rank 3: each point takes the third leaf that covers it, a more fragmented mosaic.

```bash
morphogen template dead_leaves_rank -o dead_leaves_rank.yaml
morphogen run dead_leaves_rank.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/dead_leaves_rank.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-conditional-dead-leaves

```{image} _static/gallery/conditional_dead_leaves.png
:alt: conditional_dead_leaves
:loading: lazy
```

**`conditional_dead_leaves`** — Conditional dead leaves: one colour nucleates in the melt, the other only on the first; the uncovered points a third phase.

```bash
morphogen template conditional_dead_leaves -o conditional_dead_leaves.yaml
morphogen run conditional_dead_leaves.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/conditional_dead_leaves.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-transparent-dead-leaves

```{image} _static/gallery/transparent_dead_leaves.png
:alt: transparent_dead_leaves
:loading: lazy
```

**`transparent_dead_leaves`** — The random function of transparent leaves of random grey levels, thresholded to a volume fraction of 0.35.

```bash
morphogen template transparent_dead_leaves -o transparent_dead_leaves.yaml
morphogen run transparent_dead_leaves.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/transparent_dead_leaves.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-boolean-function

```{image} _static/gallery/boolean_function.png
:alt: boolean_function
:loading: lazy
```

**`boolean_function`** — A Boolean random function (Jeulin 2021, ch. 9): the supremum of cones on Poisson points, cut into three phases by two of its levels, each a Boolean model of the sections of the cones.

```bash
morphogen template boolean_function -o boolean_function.yaml
morphogen run boolean_function.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/boolean_function.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-dead-leaves-function

```{image} _static/gallery/dead_leaves_function.png
:alt: dead_leaves_function
:loading: lazy
```

**`dead_leaves_function`** — The dead leaves random function: the last of the paraboloids to fall on each point, perfectly simulated, its levels three phases.

```bash
morphogen template dead_leaves_function -o dead_leaves_function.yaml
morphogen run dead_leaves_function.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/dead_leaves_function.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-alternate-function

```{image} _static/gallery/alternate_function.png
:alt: alternate_function
:loading: lazy
```

**`alternate_function`** — A sequential alternate random function (Jeulin 2021, ch. 13): cones deposited and dug alternately, the last leaving its trace, cut at its median.

```bash
morphogen template alternate_function -o alternate_function.yaml
morphogen run alternate_function.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/alternate_function.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-coupled-alternate

```{image} _static/gallery/coupled_alternate.png
:alt: coupled_alternate
:loading: lazy
```

**`coupled_alternate`** — Coupled alternate random functions (Jeulin 2021, §13.2.2): the same cones and pits, roles exchanged; the second at its median.

```bash
morphogen template coupled_alternate -o coupled_alternate.yaml
morphogen run coupled_alternate.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/coupled_alternate.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-dilution-function

```{image} _static/gallery/dilution_function.png
:alt: dilution_function
:loading: lazy
```

**`dilution_function`** — Random tokens (Jeulin 2021, ch. 15): the number of cylinders over each point, its levels 1, 2 and 3 the phases.

```bash
morphogen template dilution_function -o dilution_function.yaml
morphogen run dilution_function.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/dilution_function.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-multivariate-function

```{image} _static/gallery/multivariate_function.png
:alt: multivariate_function
:loading: lazy
```

**`multivariate_function`** — Multivariate Boolean random function (Jeulin 2021, §9.14): two components on shared germs, each cut at its level, four phases.

```bash
morphogen template multivariate_function -o multivariate_function.yaml
morphogen run multivariate_function.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/multivariate_function.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-multivariate-alternate

```{image} _static/gallery/multivariate_alternate.png
:alt: multivariate_alternate
:loading: lazy
```

**`multivariate_alternate`** — Multivariate sequential alternate random function (Jeulin 2021, §13.5): deposits and pits of two components of own supports.

```bash
morphogen template multivariate_alternate -o multivariate_alternate.yaml
morphogen run multivariate_alternate.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/multivariate_alternate.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-hybrid-tokens

```{image} _static/gallery/hybrid_tokens.png
:alt: hybrid_tokens
:loading: lazy
```

**`hybrid_tokens`** — Hybrid tokens (Jeulin 2021, ex. 15.12.3): the points under one sphere or one vertical cylinder alone.

```bash
morphogen template hybrid_tokens -o hybrid_tokens.yaml
morphogen run hybrid_tokens.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/hybrid_tokens.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-cox-function

```{image} _static/gallery/cox_function.png
:alt: cox_function
:loading: lazy
```

**`cox_function`** — Two-scale Cox Boolean random function (Jeulin 2021, §9.12): cones gathered in large Boolean spheres.

```bash
morphogen template cox_function -o cox_function.yaml
morphogen run cox_function.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/cox_function.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-hierarchical-function

```{image} _static/gallery/hierarchical_function.png
:alt: hierarchical_function
:loading: lazy
```

**`hierarchical_function`** — Hierarchical Boolean random function (Jeulin 2021, ex. 9.15.2): cones of a random intensity in each Voronoi class.

```bash
morphogen template hierarchical_function -o hierarchical_function.yaml
morphogen run hierarchical_function.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/hierarchical_function.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-markov-jump-function

```{image} _static/gallery/markov_jump_function.png
:alt: markov_jump_function
:loading: lazy
```

**`markov_jump_function`** — Markov jump function (Jeulin 2021, §11.10): each point keeps the first Gaussian field above its level, its upper level the phase 1.

```bash
morphogen template markov_jump_function -o markov_jump_function.yaml
morphogen run markov_jump_function.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/markov_jump_function.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-restricted-function

```{image} _static/gallery/restricted_function.png
:alt: restricted_function
:loading: lazy
```

**`restricted_function`** — Random-phase fields restricted to Poisson balls (Jeulin 2021, §14.2.7): their supremum over a floor, its upper level the phase 1.

```bash
morphogen template restricted_function -o restricted_function.yaml
morphogen run restricted_function.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/restricted_function.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-mosaic-function

```{image} _static/gallery/mosaic_function.png
:alt: mosaic_function
:loading: lazy
```

**`mosaic_function`** — Sum of two Poisson mosaic functions (Jeulin 2021, §8.5): cells of gamma and of uniform values, three levels of the sum the phases.

```bash
morphogen template mosaic_function -o mosaic_function.yaml
morphogen run mosaic_function.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/mosaic_function.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-sequential-cox-function

```{image} _static/gallery/sequential_cox_function.png
:alt: sequential_cox_function
:loading: lazy
```

**`sequential_cox_function`** — Sequential Cox Boolean random function (Jeulin 2021, §12.3): cones on aggregated and repelled spheres, its upper level.

```bash
morphogen template sequential_cox_function -o sequential_cox_function.yaml
morphogen run sequential_cox_function.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/sequential_cox_function.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-cox-mosaic-function

```{image} _static/gallery/cox_mosaic_function.png
:alt: cox_mosaic_function
:loading: lazy
```

**`cox_mosaic_function`** — Sequential Cox mosaic random function (Jeulin 2021, §12.3.4): spheres of two values, each falling where the values let it.

```bash
morphogen template cox_mosaic_function -o cox_mosaic_function.yaml
morphogen run cox_mosaic_function.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/cox_mosaic_function.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-sheet-indentation

```{image} _static/gallery/sheet_indentation.png
:alt: sheet_indentation
:loading: lazy
```

**`sheet_indentation`** — A sheet indented by Poisson impacts, each a crater and its rim of zero volume: a dilution random function with a hole effect (Jeulin 2021, ex. 15.12.4).

```bash
morphogen template sheet_indentation -o sheet_indentation.yaml
morphogen run sheet_indentation.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/sheet_indentation.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-roughness-transfer

```{image} _static/gallery/roughness_transfer.png
:alt: roughness_transfer
:loading: lazy
```

**`roughness_transfer`** — A sheet rolled by a rough cylinder: its peaks imprint the sheet increment by increment, the metal pushed aside into rims (Jeulin 2021, §9.10.2).

```bash
morphogen template roughness_transfer -o roughness_transfer.yaml
morphogen run roughness_transfer.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/roughness_transfer.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-gaussian-excursion

```{image} _static/gallery/gaussian_excursion.png
:alt: gaussian_excursion
:loading: lazy
```

**`gaussian_excursion`** — Excursion set of a Gaussian random field: a bicontinuous porous medium.

*Needs scikit-image (extra `surface`).*

```bash
morphogen template gaussian_excursion -o gaussian_excursion.yaml
morphogen run gaussian_excursion.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/gaussian_excursion.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-gaussian-three-phases

```{image} _static/gallery/gaussian_three_phases.png
:alt: gaussian_three_phases
:loading: lazy
```

**`gaussian_three_phases`** — Three phases cut by two levels of one Gaussian field: a core, a shell and a matrix (Jeulin 2021).

```bash
morphogen template gaussian_three_phases -o gaussian_three_phases.yaml
morphogen run gaussian_three_phases.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/gaussian_three_phases.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-reconstruction

```{image} _static/gallery/reconstruction.png
:alt: reconstruction
:loading: lazy
```

**`reconstruction`** — A Boolean model of spheres rebuilt from its two-point and lineal-path functions by simulated annealing (Yeong & Torquato 1998).

```bash
morphogen template reconstruction -o reconstruction.yaml
morphogen run reconstruction.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/reconstruction.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-image

```{image} _static/gallery/image.png
:alt: image
:loading: lazy
```

**`image`** — The microstructure of an image: a tomography segmented by Otsu's threshold, its phases the iso-surfaces of its interpolated grey levels, in windows drawn at random.

```bash
morphogen template image -o image.yaml
morphogen run image.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/image.yaml
:language: yaml
```

</details>
:::

::::

## Fibres and layers

Straight, curved and bending fibres, with or without overlap, networks of fibres, laminates, woven textiles, and the sandwiches of armour that stack plates, tiles, cores and fabrics.

::::{container} gallery

:::{container} gallery-card
:name: gallery-boolean-cylinders

```{image} _static/gallery/boolean_cylinders.png
:alt: boolean_cylinders
:loading: lazy
```

**`boolean_cylinders`** — Boolean model of finite fibres (cylinders or spherocylinders) of any law of orientations.

```bash
morphogen template boolean_cylinders -o boolean_cylinders.yaml
morphogen run boolean_cylinders.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/boolean_cylinders.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-poisson-fibers

```{image} _static/gallery/poisson_fibers.png
:alt: poisson_fibers
:loading: lazy
```

**`poisson_fibers`** — Infinite fibres on isotropic Poisson lines (Dirrenberger et al. 2014), in a non-periodic domain.

```bash
morphogen template poisson_fibers -o poisson_fibers.yaml
morphogen run poisson_fibers.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/poisson_fibers.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-boolean-varieties

```{image} _static/gallery/boolean_varieties.png
:alt: boolean_varieties
:loading: lazy
```

**`boolean_varieties`** — Balls on Poisson points of Poisson lines drawn in Poisson planes: aligned grains in coplanar rows (Jeulin 2021).

```bash
morphogen template boolean_varieties -o boolean_varieties.yaml
morphogen run boolean_varieties.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/boolean_varieties.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-hardcore-fibers

```{image} _static/gallery/hardcore_fibers.png
:alt: hardcore_fibers
:loading: lazy
```

**`hardcore_fibers`** — Non-overlapping straight fibres by random sequential addition, at a minimal gap: a fibre-reinforced composite.

```bash
morphogen template hardcore_fibers -o hardcore_fibers.yaml
morphogen run hardcore_fibers.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/hardcore_fibers.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-curved-fibers

```{image} _static/gallery/curved_fibers.png
:alt: curved_fibers
:loading: lazy
```

**`curved_fibers`** — Boolean model of curved fibres: worm-like chains whose tangents decorrelate along the contour.

```bash
morphogen template curved_fibers -o curved_fibers.yaml
morphogen run curved_fibers.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/curved_fibers.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-curved-arcs

```{image} _static/gallery/curved_arcs.png
:alt: curved_arcs
:loading: lazy
```

**`curved_arcs`** — Circular arcs of uniform radii of curvature without overlap, lying close to a plane, as in fibrous preforms.

```bash
morphogen template curved_arcs -o curved_arcs.yaml
morphogen run curved_arcs.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/curved_arcs.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-random-walk-fibers

```{image} _static/gallery/random_walk_fibers.png
:alt: random_walk_fibers
:loading: lazy
```

**`random_walk_fibers`** — Bending fibres packed without overlap by forces to 0.35 (Altendorf & Jeulin 2011).

```bash
morphogen template random_walk_fibers -o random_walk_fibers.yaml
morphogen run random_walk_fibers.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/random_walk_fibers.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-contact-fibers

```{image} _static/gallery/contact_fibers.png
:alt: contact_fibers
:loading: lazy
```

**`contact_fibers`** — The same bending fibres drawn into contact by contact forces (Keilmann, Redenbach & Willot 2026).

```bash
morphogen template contact_fibers -o contact_fibers.yaml
morphogen run contact_fibers.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/contact_fibers.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-layered-fibers

```{image} _static/gallery/layered_fibers.png
:alt: layered_fibers
:loading: lazy
```

**`layered_fibers`** — A gas-diffusion layer of carbon fibres (Gaiselmann et al. 2012): layers one fibre thick of curved fibres of 50 mm, plus sampled.

```bash
morphogen template layered_fibers -o layered_fibers.yaml
morphogen run layered_fibers.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/layered_fibers.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-long-fibers

```{image} _static/gallery/long_fibers.png
:alt: long_fibers
:loading: lazy
```

**`long_fibers`** — A unidirectional composite: long fibres of slightly scattered radii at 0.6, their sections a random packing, misaligned by 3 degrees.

```bash
morphogen template long_fibers -o long_fibers.yaml
morphogen run long_fibers.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/long_fibers.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-kidney-fibers

```{image} _static/gallery/kidney_fibers.png
:alt: kidney_fibers
:loading: lazy
```

**`kidney_fibers`** — The bean-shaped carbon fibres of a unidirectional ply at 0.5: arcs thickened on both sides, as measured in its micrograph.

```bash
morphogen template kidney_fibers -o kidney_fibers.yaml
morphogen run kidney_fibers.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/kidney_fibers.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-fibre-bed-plane

```{image} _static/gallery/fibre_bed_plane.png
:alt: fibre_bed_plane
:loading: lazy
```

```{image} _static/gallery/fibre_bed_plane_result.png
:alt: the result of fibre_bed_plane
:loading: lazy
```

**`fibre_bed_plane`** — The permeability of a bed of parallel fibres by the finite elements of the plane: the Stokes flows across and along the fibres through the pores of their sections, meshed by triangles curved along the fibres.

*Needs the mesher MMG (extra `mesh`), VTK and ffmpeg (extra `video`).*

```bash
morphogen template fibre_bed_plane -o fibre_bed_plane.yaml
morphogen run fibre_bed_plane.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/fibre_bed_plane.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-misaligned-ply-plane

```{image} _static/gallery/misaligned_ply_plane.png
:alt: misaligned_ply_plane
:loading: lazy
```

```{image} _static/gallery/misaligned_ply_plane_result.png
:alt: the result of misaligned_ply_plane
:loading: lazy
```

**`misaligned_ply_plane`** — The transverse stiffness and conductivity of a ply of fibres misaligned by 3 degrees in its plane: the exact contours of their sections, each fibre traced on its own distance function, meshed by curved triangles; the bounds of its axial stiffness and conductivity and the estimates of its thermal expansion, from the section turned along the segments of the fibres.

*Needs the mesher MMG (extra `mesh`), VTK and ffmpeg (extra `video`).*

```bash
morphogen template misaligned_ply_plane -o misaligned_ply_plane.yaml
morphogen run misaligned_ply_plane.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/misaligned_ply_plane.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-cross-linked-fibers

```{image} _static/gallery/cross_linked_fibers.png
:alt: cross_linked_fibers
:loading: lazy
```

**`cross_linked_fibers`** — Entangled carbon fibres moulded about a plane, half their contacts bonded by epoxy cross-links (Chatti et al.).

```bash
morphogen template cross_linked_fibers -o cross_linked_fibers.yaml
morphogen run cross_linked_fibers.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/cross_linked_fibers.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-delaunay-network

```{image} _static/gallery/delaunay_network.png
:alt: delaunay_network
:loading: lazy
```

**`delaunay_network`** — A fibre network on the edges of the Delaunay triangulation of random points, cross-linked at every node (Ban et al. 2016).

```bash
morphogen template delaunay_network -o delaunay_network.yaml
morphogen run delaunay_network.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/delaunay_network.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-random-laminate

```{image} _static/gallery/random_laminate.png
:alt: random_laminate
:loading: lazy
```

**`random_laminate`** — A nanolayered film: layers of lognormal thicknesses, the thinner ones broken up by holes (Bironeau et al. 2016).

```bash
morphogen template random_laminate -o random_laminate.yaml
morphogen run random_laminate.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/random_laminate.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-woven-textile

```{image} _static/gallery/woven_textile.png
:alt: woven_textile
:loading: lazy
```

**`woven_textile`** — A 3D orthogonal woven composite: straight warp and weft tows tied through the thickness by binders, each tow turned along its path, its stiffness by finite elements on the conforming mesh of its exact geometry.

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template woven_textile -o woven_textile.yaml
morphogen run woven_textile.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/woven_textile.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-hierarchy-fabric

```{image} _static/gallery/hierarchy_fabric.png
:alt: hierarchy_fabric
:loading: lazy
```

**`hierarchy_fabric`** — A tree of models: a plain-weave fabric whose tows are bundles of long carbon fibres along them and whose resin between the tows holds voids, the spheres of a Boolean model (the model hierarchy, a branch filling the resin): its stiffness level by level, the bundles and the porous resin first.

```bash
morphogen template hierarchy_fabric -o hierarchy_fabric.yaml
morphogen run hierarchy_fabric.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/hierarchy_fabric.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-armour-sandwich

```{image} _static/gallery/armour_sandwich.png
:alt: armour_sandwich
:loading: lazy
```

**`armour_sandwich`** — A hybrid armour of six layers: square tiles of alumina bonded to an aluminium plate on an octet-truss core, backed by plies of woven aramid and a nonwoven felt (the sandwich model).

```bash
morphogen template armour_sandwich -o armour_sandwich.yaml
morphogen run armour_sandwich.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/armour_sandwich.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-composite-laminate

```{image} _static/gallery/composite_laminate.png
:alt: composite_laminate
:loading: lazy
```

**`composite_laminate`** — A sandwich panel of composite laminates: quasi-isotropic faces of T700S/epoxy on an epoxy foam core, its theory the classical lamination theory (2.5 kg/m^2).

```bash
morphogen template composite_laminate -o composite_laminate.yaml
morphogen run composite_laminate.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/composite_laminate.yaml
:language: yaml
```

</details>
:::

::::

## Strands, ropes and wires

Helical wires in layers about a core, periodic along the axis, and ropes of strands laid about a core strand; the mechanics of the cell of a strand, its wires in contact and friction; the conductors of accumulative drawing and bundling, their filaments in a hierarchy of channels homogenized scale by scale, and their three-dimensional counterpart, particles stacked in a hierarchy of walls.

::::{container} gallery

:::{container} gallery-card
:name: gallery-strand

```{image} _static/gallery/strand.png
:alt: strand
:loading: lazy
```

```{image} _static/gallery/strand_result.png
:alt: the result of strand
:loading: lazy
```

**`strand`** — A spiral strand of 19 wires (Saadat & Durville 2023), its outer layer laid the other way: its wires beams whose sections deform, in contact and friction (Durville); its stiffness in tension and torsion against the thin rods, and a cycle of bending under tension, the wires sticking then sliding.

*Needs scikit-image (extra `surface`).*

```bash
morphogen template strand -o strand.yaml
morphogen run strand.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/strand.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-wire-rope

```{image} _static/gallery/wire_rope.png
:alt: wire_rope
:loading: lazy
```

**`wire_rope`** — A wire rope 6x7 with an independent wire rope core: six strands of seven wires laid about a core strand, each wire along a nested helix (regular lay).

*Needs scikit-image (extra `surface`).*

```bash
morphogen template wire_rope -o wire_rope.yaml
morphogen run wire_rope.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/wire_rope.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-coextruded-wire

```{image} _static/gallery/coextruded_wire.png
:alt: coextruded_wire
:loading: lazy
```

**`coextruded_wire`** — A Cu-Nb conductor of accumulative drawing and bundling (Gu et al. 2019): 85^2 niobium filaments in copper channels, the bundles of 85 in theirs, in a jacket; its textured polycrystals, its stages and the wire homogenized one after the other, the conductivities with the size effect of the narrow channels, the proof stress in tension.

```bash
morphogen template coextruded_wire -o coextruded_wire.yaml
morphogen run coextruded_wire.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/coextruded_wire.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-accumulative-stacking

```{image} _static/gallery/accumulative_stacking.png
:alt: accumulative_stacking
:loading: lazy
```

**`accumulative_stacking`** — Accumulative stacking, the three-dimensional counterpart of the bundling: 512 niobium balls in a hierarchy of copper walls, 2 x 2 x 2 elements stacked three times (clusters of clusters); periodic without a can, its stiffness and conductivity by FFT.

```bash
morphogen template accumulative_stacking -o accumulative_stacking.yaml
morphogen run accumulative_stacking.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/accumulative_stacking.yaml
:language: yaml
```

</details>
:::

::::

## Tessellations

Mosaics of cells: polycrystals, computed or measured, multiphase mosaics and closed cells.

::::{container} gallery

:::{container} gallery-card
:name: gallery-voronoi

```{image} _static/gallery/voronoi.png
:alt: voronoi
:loading: lazy
```

**`voronoi`** — A Poisson–Voronoi polycrystal of 343 grains with random crystal orientations.

```bash
morphogen template voronoi -o voronoi.yaml
morphogen run voronoi.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/voronoi.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-laguerre

```{image} _static/gallery/laguerre.png
:alt: laguerre
:loading: lazy
```

**`laguerre`** — A Laguerre (power) tessellation as a two-phase mosaic (Kanit et al. 2003).

```bash
morphogen template laguerre -o laguerre.yaml
morphogen run laguerre.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/laguerre.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-function-tessellation

```{image} _static/gallery/function_tessellation.png
:alt: function_tessellation
:loading: lazy
```

**`function_tessellation`** — The zones of influence of cones in local metrics of their own, random spheroids, with rough boundaries (Jeulin 2021, ch. 10): their growth stopped at a level leaves thick boundaries.

```bash
morphogen template function_tessellation -o function_tessellation.yaml
morphogen run function_tessellation.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/function_tessellation.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-poisson-mosaic

```{image} _static/gallery/poisson_mosaic.png
:alt: poisson_mosaic
:loading: lazy
```

**`poisson_mosaic`** — A Poisson mosaic (Matheron 1975): the cells of isotropic Poisson planes, each of a phase drawn independently; its covariance is exactly exponential.

```bash
morphogen template poisson_mosaic -o poisson_mosaic.yaml
morphogen run poisson_mosaic.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/poisson_mosaic.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-stit-tessellation

```{image} _static/gallery/stit_tessellation.png
:alt: stit_tessellation
:loading: lazy
```

**`stit_tessellation`** — A STIT tessellation (Nagel & Weiss 2005): a box divided at random times by random planes, Poisson polyhedra that are not face to face, with walls of a third phase along their faces, like cracks.

```bash
morphogen template stit_tessellation -o stit_tessellation.yaml
morphogen run stit_tessellation.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/stit_tessellation.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-stit-tree

```{image} _static/gallery/stit_tree.png
:alt: stit_tree
:loading: lazy
```

**`stit_tree`** — The random tree of the divisions of a STIT (Jeulin 2021, Remark 7.2): a branch from each cell to its two halves, tapering by generations.

```bash
morphogen template stit_tree -o stit_tree.yaml
morphogen run stit_tree.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/stit_tree.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-hierarchical-mosaic

```{image} _static/gallery/hierarchical_mosaic.png
:alt: hierarchical_mosaic
:loading: lazy
```

**`hierarchical_mosaic`** — A hierarchical mosaic (Jeulin 2021, §8.9.3): each cell of a STIT filled with its own Boolean model of spheres, of a fraction drawn for the cell.

```bash
morphogen template hierarchical_mosaic -o hierarchical_mosaic.yaml
morphogen run hierarchical_mosaic.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/hierarchical_mosaic.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-concrete

```{image} _static/gallery/concrete.png
:alt: concrete
:loading: lazy
```

**`concrete`** — Concrete of Poisson polyhedra (Jeulin 2021, §7.7): three classes of aggregates, typical Poisson cells sieved by their inscribed balls, packed without overlap, the largest first.

```bash
morphogen template concrete -o concrete.yaml
morphogen run concrete.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/concrete.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-cauwe-tessellation

```{image} _static/gallery/cauwe_tessellation.png
:alt: cauwe_tessellation
:loading: lazy
```

**`cauwe_tessellation`** — A Cauwe tessellation (Matheron 1971): Poisson planes doubled by parallel planes at random distances, the thin slabs of the fragments of milled ores.

```bash
morphogen template cauwe_tessellation -o cauwe_tessellation.yaml
morphogen run cauwe_tessellation.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/cauwe_tessellation.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-geodesic-voronoi

```{image} _static/gallery/geodesic_voronoi.png
:alt: geodesic_voronoi
:loading: lazy
```

**`geodesic_voronoi`** — Zones of influence for a geodesic distance: grains grown five times slower in Boolean spheres than in their matrix, their boundaries bent around the spheres.

```bash
morphogen template geodesic_voronoi -o geodesic_voronoi.yaml
morphogen run geodesic_voronoi.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/geodesic_voronoi.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-microcracks

```{image} _static/gallery/microcracks.png
:alt: microcracks
:loading: lazy
```

**`microcracks`** — The marks of the microcracks of a fast crack in PMMA: each opens when a front comes near its germ, and grows until it meets the others; the crack as a whole goes faster than each of them (Guerra et al. 2012).

```bash
morphogen template microcracks -o microcracks.yaml
morphogen run microcracks.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/microcracks.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-superposed-tessellation

```{image} _static/gallery/superposed_tessellation.png
:alt: superposed_tessellation
:loading: lazy
```

**`superposed_tessellation`** — Two independent STIT tessellations superposed: their cells intersected, each class of a phase drawn independently; no STIT any more, its cells still Poisson polyhedra.

```bash
morphogen template superposed_tessellation -o superposed_tessellation.yaml
morphogen run superposed_tessellation.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/superposed_tessellation.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-seeded-laguerre

```{image} _static/gallery/seeded_laguerre.png
:alt: seeded_laguerre
:loading: lazy
```

**`seeded_laguerre`** — Grains grown from ellipsoidal seeds (Hart & Rimoli 2020): the Laguerre cells of the spheres that fill each seed gathered into its grain, elongated along x as the seeds.

```bash
morphogen template seeded_laguerre -o seeded_laguerre.yaml
morphogen run seeded_laguerre.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/seeded_laguerre.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-seeded-matrix

```{image} _static/gallery/seeded_matrix.png
:alt: seeded_matrix
:loading: lazy
```

**`seeded_matrix`** — Crystals grown from seeds in an amorphous matrix: laths and equiaxed crystals of their own sizes, the seeds of the glass merged into one region; the grains checked against their seeds on their exact cells.

```bash
morphogen template seeded_matrix -o seeded_matrix.yaml
morphogen run seeded_matrix.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/seeded_matrix.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-seeded-plane

```{image} _static/gallery/seeded_plane.png
:alt: seeded_plane
:loading: lazy
```

**`seeded_plane`** — Grains of the plane grown from elliptical seeds: the section of a rolled sheet, grains elongated along x among the smaller equiaxed grains of a second phase, columnar through a thin slice.

```bash
morphogen template seeded_plane -o seeded_plane.yaml
morphogen run seeded_plane.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/seeded_plane.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-seeded-plane-stiffness

```{image} _static/gallery/seeded_plane_stiffness.png
:alt: seeded_plane_stiffness
:loading: lazy
```

```{image} _static/gallery/seeded_plane_stiffness_result.png
:alt: the result of seeded_plane_stiffness
:loading: lazy
```

**`seeded_plane_stiffness`** — The stiffness of the section of a rolled sheet by the finite elements of the plane: the columnar grains of its seeds meshed by triangles in their plane, crystals of copper, periodic, kinematic and static conditions.

*Needs the mesher MMG (extra `mesh`), VTK and ffmpeg (extra `video`).*

```bash
morphogen template seeded_plane_stiffness -o seeded_plane_stiffness.yaml
morphogen run seeded_plane_stiffness.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/seeded_plane_stiffness.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-seeded-precipitates

```{image} _static/gallery/seeded_precipitates.png
:alt: seeded_precipitates
:loading: lazy
```

**`seeded_precipitates`** — Cuboidal precipitates in a matrix (the cubes of gamma prime of a nickel superalloy): seeds of cubes aligned with the box, of lognormal sizes, in a matrix whose seeds merge into one region.

```bash
morphogen template seeded_precipitates -o seeded_precipitates.yaml
morphogen run seeded_precipitates.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/seeded_precipitates.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-nested-grains

```{image} _static/gallery/nested_grains.png
:alt: nested_grains
:loading: lazy
```

**`nested_grains`** — Grains with subgrains: each grain of a polycrystal divided by the germs of a finer tessellation, its subgrains turned by 1 to 3° from its crystal (low-angle boundaries).

```bash
morphogen template nested_grains -o nested_grains.yaml
morphogen run nested_grains.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/nested_grains.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-hyperuniform-cells

```{image} _static/gallery/hyperuniform_cells.png
:alt: hyperuniform_cells
:loading: lazy
```

**`hyperuniform_cells`** — The walls of the Voronoi cells of stealthy hyperuniform germs: disordered but regular closed cells.

```bash
morphogen template hyperuniform_cells -o hyperuniform_cells.yaml
morphogen run hyperuniform_cells.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/hyperuniform_cells.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-ebsd-plane

```{image} _static/gallery/ebsd_plane.png
:alt: ebsd_plane
:loading: lazy
```

```{image} _static/gallery/ebsd_plane_result.png
:alt: the result of ebsd_plane
:loading: lazy
```

**`ebsd_plane`** — A measured polycrystal by the finite elements of the plane: windows of an orientation map meshed by their pixels, each with the grain and the orientation of its pixel, under kinematic and static conditions.

*Needs the mesher MMG (extra `mesh`), VTK and ffmpeg (extra `video`).*

```bash
morphogen template ebsd_plane -o ebsd_plane.yaml
morphogen run ebsd_plane.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/ebsd_plane.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-ebsd

```{image} _static/gallery/ebsd.png
:alt: ebsd
:loading: lazy
```

**`ebsd`** — A measured polycrystal: windows of an orientation map (EBSD, an .ang or a .ctf file), its grains found from the disorientations of its points, each with its mean orientation; their stiffness by FFT.

```bash
morphogen template ebsd -o ebsd.yaml
morphogen run ebsd.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/ebsd.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-laser-grains

```{image} _static/gallery/laser_grains.png
:alt: laser_grains
:loading: lazy
```

**`laser_grains`** — The grains of IN625 printed by laser powder bed fusion, layers scanned along x and y in turn: grown track by track from the crystals at the border of the melt pool, columns along the build direction; their stiffness by FFT.

```bash
morphogen template laser_grains -o laser_grains.yaml
morphogen run laser_grains.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/laser_grains.yaml
:language: yaml
```

</details>
:::

::::

## Metallic alloys

Microstructures of alloys: precipitates of every shape on the variants of their matrix, and the structures that their transformations leave.

::::{container} gallery

:::{container} gallery-card
:name: gallery-precipitates

```{image} _static/gallery/precipitates.png
:alt: precipitates
:loading: lazy
```

**`precipitates`** — Plates of theta prime on the {100} planes of a turned aluminium crystal, their sizes coarsened by Ostwald ripening (the law of Lifshitz, Slyozov and Wagner), placed at random 5 nm apart at least.

```bash
morphogen template precipitates -o precipitates.yaml
morphogen run precipitates.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/precipitates.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-superalloy

```{image} _static/gallery/superalloy.png
:alt: superalloy
:loading: lazy
```

**`superalloy`** — The gamma/gamma-prime structure of a nickel-based superalloy: rounded cuboids of gamma prime at 60 % on the cubic array of the crystal, scattered in size and position, the gamma channels 50 nm wide, tertiary precipitates in them.

```bash
morphogen template superalloy -o superalloy.yaml
morphogen run superalloy.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/superalloy.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-harmonic

```{image} _static/gallery/harmonic.png
:alt: harmonic
:loading: lazy
```

**`harmonic`** — A harmonic structure: powder particles of 100 um whose shells of fine grains join into a network around cores of coarse grains, the shells 40 % of the volume.

```bash
morphogen template harmonic -o harmonic.yaml
morphogen run harmonic.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/harmonic.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-ferrite-pearlite

```{image} _static/gallery/ferrite_pearlite.png
:alt: ferrite_pearlite
:loading: lazy
```

**`ferrite_pearlite`** — A ferrite-pearlite steel: polygonal ferrite and colonies of lamellae of ferrite and cementite in the prior austenite grains, lined with allotriomorphs of ferrite.

```bash
morphogen template ferrite_pearlite -o ferrite_pearlite.yaml
morphogen run ferrite_pearlite.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/ferrite_pearlite.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-lath-martensite

```{image} _static/gallery/lath_martensite.png
:alt: lath_martensite
:loading: lazy
```

**`lath_martensite`** — Lath martensite: packets on the close-packed planes of the prior austenite, blocks of pairs of Kurdjumov-Sachs variants, sub-blocks and laths, each with its crystal, and films of retained austenite.

```bash
morphogen template lath_martensite -o lath_martensite.yaml
morphogen run lath_martensite.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/lath_martensite.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-titanium-lamellar

```{image} _static/gallery/titanium_lamellar.png
:alt: titanium_lamellar
:loading: lazy
```

**`titanium_lamellar`** — A fully lamellar titanium alloy: colonies of alpha lamellae of the Burgers variants of the prior beta grains, ribs of beta between them, grain-boundary alpha.

```bash
morphogen template titanium_lamellar -o titanium_lamellar.yaml
morphogen run titanium_lamellar.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/titanium_lamellar.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-titanium-bimodal

```{image} _static/gallery/titanium_bimodal.png
:alt: titanium_bimodal
:loading: lazy
```

**`titanium_bimodal`** — A bimodal titanium alloy: primary alpha grains among grains of transformed beta, their fine lamellae of Burgers variants.

```bash
morphogen template titanium_bimodal -o titanium_bimodal.yaml
morphogen run titanium_bimodal.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/titanium_bimodal.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-widmanstatten

```{image} _static/gallery/widmanstatten.png
:alt: widmanstatten
:loading: lazy
```

**`widmanstatten`** — Widmanstätten ferrite: allotriomorphs along the austenite boundaries and sideplates growing from them on the habit planes of Kurdjumov-Sachs variants.

```bash
morphogen template widmanstatten -o widmanstatten.yaml
morphogen run widmanstatten.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/widmanstatten.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-octahedrite

```{image} _static/gallery/octahedrite.png
:alt: octahedrite
:loading: lazy
```

**`octahedrite`** — The Widmanstätten pattern of an iron meteorite: kamacite plates on the four {111} planes of a crystal of taenite.

```bash
morphogen template octahedrite -o octahedrite.yaml
morphogen run octahedrite.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/octahedrite.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-defective-polycrystal

```{image} _static/gallery/defective_polycrystal.png
:alt: defective_polycrystal
:loading: lazy
```

**`defective_polycrystal`** — A polycrystal damaged by creep: cavities on the boundaries, carbides along the triple lines, plates of precipitates outside their free zones, microcracks on the boundaries across the load.

```bash
morphogen template defective_polycrystal -o defective_polycrystal.yaml
morphogen run defective_polycrystal.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/defective_polycrystal.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-columnar-dendrites

```{image} _static/gallery/columnar_dendrites.png
:alt: columnar_dendrites
:loading: lazy
```

**`columnar_dendrites`** — Columnar dendrites of a cast alloy: trunks 100 um apart, secondary arms along the <100> of their crystal every 25 um, in columnar grains, the eutectic between them.

```bash
morphogen template columnar_dendrites -o columnar_dendrites.yaml
morphogen run columnar_dendrites.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/columnar_dendrites.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-equiaxed-dendrites

```{image} _static/gallery/equiaxed_dendrites.png
:alt: equiaxed_dendrites
:loading: lazy
```

**`equiaxed_dendrites`** — Equiaxed dendrites: six primary arms along the <100> of each crystal and their secondary arms, stopped at the boundaries of their grains.

```bash
morphogen template equiaxed_dendrites -o equiaxed_dendrites.yaml
morphogen run equiaxed_dendrites.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/equiaxed_dendrites.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-solidification-cells

```{image} _static/gallery/solidification_cells.png
:alt: solidification_cells
:loading: lazy
```

**`solidification_cells`** — The cellular structure of laser powder-bed fusion: columnar cells of 1 um with segregated walls, in grains whose cells share their crystal.

```bash
morphogen template solidification_cells -o solidification_cells.yaml
morphogen run solidification_cells.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/solidification_cells.yaml
:language: yaml
```

</details>
:::

::::

## Auxetic structures

Lattices, rotating units and perforations whose Poisson's ratio is negative, each with the parameter of its mechanism and the closed forms of its ratios.

::::{container} gallery

:::{container} gallery-card
:name: gallery-auxetic-reentrant

```{image} _static/gallery/auxetic_reentrant.png
:alt: auxetic_reentrant
:loading: lazy
```

**`auxetic_reentrant`** — A re-entrant honeycomb at -30 degrees, h / l = 2: kinematic Poisson's ratios of -1, and the flexure and stretching of Masters and Evans, which its frame of beams reproduces.

```bash
morphogen template auxetic_reentrant -o auxetic_reentrant.yaml
morphogen run auxetic_reentrant.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/auxetic_reentrant.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-folded-lattice

```{image} _static/gallery/folded_lattice.png
:alt: folded_lattice
:loading: lazy
```

**`folded_lattice`** — A folded re-entrant honeycomb, the core of an origami panel: each section is the honeycomb itself, moved back and forth along z by 20 degrees.

```bash
morphogen template folded_lattice -o folded_lattice.yaml
morphogen run folded_lattice.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/folded_lattice.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-crossed-lattice

```{image} _static/gallery/crossed_lattice.png
:alt: crossed_lattice
:loading: lazy
```

**`crossed_lattice`** — Strips of a re-entrant honeycomb and the same strips turned by a quarter, which cross in its long ribs: an orthogonal core.

```bash
morphogen template crossed_lattice -o crossed_lattice.yaml
morphogen run crossed_lattice.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/crossed_lattice.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-folded-panel

```{image} _static/gallery/folded_panel.png
:alt: folded_panel
:loading: lazy
```

**`folded_panel`** — A sandwich panel for a blast: faces of 2 mm over three cells of a folded re-entrant honeycomb, which OpenRadioss takes as shells.

```bash
morphogen template folded_panel -o folded_panel.yaml
morphogen run folded_panel.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/folded_panel.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-auxetic-arrowhead

```{image} _static/gallery/auxetic_arrowhead.png
:alt: auxetic_arrowhead
:loading: lazy
```

**`auxetic_arrowhead`** — A double arrowhead: nested chevrons sharing their tips, nu12 = -cot(theta1) cot(theta2) along the opening of the chevrons.

```bash
morphogen template auxetic_arrowhead -o auxetic_arrowhead.yaml
morphogen run auxetic_arrowhead.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/auxetic_arrowhead.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-auxetic-stars

```{image} _static/gallery/auxetic_stars.png
:alt: auxetic_stars
:loading: lazy
```

**`auxetic_stars`** — Four-pointed stars joined at their re-entrant vertices: a Poisson's ratio of -0.69 at sharp points, positive for blunt ones.

```bash
morphogen template auxetic_stars -o auxetic_stars.yaml
morphogen run auxetic_stars.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/auxetic_stars.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-auxetic-chiral

```{image} _static/gallery/auxetic_chiral.png
:alt: auxetic_chiral
:loading: lazy
```

**`auxetic_chiral`** — A hexachiral honeycomb: rings joined by tangent ligaments that wind on them as they turn, a Poisson's ratio of -1 for thin ligaments.

```bash
morphogen template auxetic_chiral -o auxetic_chiral.yaml
morphogen run auxetic_chiral.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/auxetic_chiral.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-auxetic-rotating-squares

```{image} _static/gallery/auxetic_rotating_squares.png
:alt: auxetic_rotating_squares
:loading: lazy
```

**`auxetic_rotating_squares`** — Rotating squares joined by hinges: -1 at every opening, and the modulus of the stiffness of their hinges.

```bash
morphogen template auxetic_rotating_squares -o auxetic_rotating_squares.yaml
morphogen run auxetic_rotating_squares.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/auxetic_rotating_squares.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-auxetic-slits

```{image} _static/gallery/auxetic_slits.png
:alt: auxetic_slits
:loading: lazy
```

**`auxetic_slits`** — A sheet cut by orthogonal slits: the rotating squares of its limit of thin ligaments.

```bash
morphogen template auxetic_slits -o auxetic_slits.yaml
morphogen run auxetic_slits.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/auxetic_slits.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-auxetic-reentrant-3d

```{image} _static/gallery/auxetic_reentrant_3d.png
:alt: auxetic_reentrant_3d
:loading: lazy
```

**`auxetic_reentrant_3d`** — The re-entrant lattice of space: bow-ties in two planes sharing their period along z, negative ratios in every direction.

```bash
morphogen template auxetic_reentrant_3d -o auxetic_reentrant_3d.yaml
morphogen run auxetic_reentrant_3d.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/auxetic_reentrant_3d.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-auxetic-slotted-cube

```{image} _static/gallery/auxetic_slotted_cube.png
:alt: auxetic_slotted_cube
:loading: lazy
```

**`auxetic_slotted_cube`** — Cubes cut by orthogonal slots: a Poisson's ratio of -0.50 in every direction of the cubic cell (FFT).

```bash
morphogen template auxetic_slotted_cube -o auxetic_slotted_cube.yaml
morphogen run auxetic_slotted_cube.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/auxetic_slotted_cube.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-pixelated-cell

```{image} _static/gallery/pixelated_cell.png
:alt: pixelated_cell
:loading: lazy
```

**`pixelated_cell`** — A cell of pixels: a quadrant of 4 x 4 pixels and its mirror images, one of the 1,663 in one piece, which passes on little of the force of a drop.

```bash
morphogen template pixelated_cell -o pixelated_cell.yaml
morphogen run pixelated_cell.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/pixelated_cell.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-kirigami

```{image} _static/gallery/kirigami.png
:alt: kirigami
:loading: lazy
```

**`kirigami`** — Rotating squares cut in a rubber sheet, written as one line of the notation of kirigami: P8x16S1/2O0[H12@0,0;V12@0,1/2]N9E4.

```bash
morphogen template kirigami -o kirigami.yaml
morphogen run kirigami.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/kirigami.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-archimedean-kirigami

```{image} _static/gallery/archimedean_kirigami.png
:alt: archimedean_kirigami
:loading: lazy
```

**`archimedean_kirigami`** — The kirigami of the kagome tiling (Avanzini & Mizzi 2026): slits along the edges turned about each vertex, a ligament between the two slits of each edge; triangles and hexagons turn as it is pulled, a Poisson's ratio of -0.36.

```bash
morphogen template archimedean_kirigami -o archimedean_kirigami.yaml
morphogen run archimedean_kirigami.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/archimedean_kirigami.yaml
:language: yaml
```

</details>
:::

::::

## Cracked, interlocked and granular media

Media of separate pieces: rocks broken by networks of cracks, layers of blocks that hold one another, packings of grains.

::::{container} gallery

:::{container} gallery-card
:name: gallery-rock-cracks

```{image} _static/gallery/rock_cracks.png
:alt: rock_cracks
:loading: lazy
```

**`rock_cracks`** — Microcracks in a rock: penny-shaped cracks of isotropic normals and sizes of a truncated power law at the crack density 0.3 of Budiansky and O'Connell, free to intersect: their clusters, their percolation and the moduli of the cracked rock.

```bash
morphogen template rock_cracks -o rock_cracks.yaml
morphogen run rock_cracks.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/rock_cracks.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-joint-sets

```{image} _static/gallery/joint_sets.png
:alt: joint_sets
:loading: lazy
```

**`joint_sets`** — A fractured rock mass: three sets of hexagonal joints of Fisher's law about their poles, their sizes of a truncated power law, at 1.5 m2 of fractures per m3.

```bash
morphogen template joint_sets -o joint_sets.yaml
morphogen run joint_sets.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/joint_sets.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-interlocked-tetrahedra

```{image} _static/gallery/interlocked_tetrahedra.png
:alt: interlocked_tetrahedra
:loading: lazy
```

**`interlocked_tetrahedra`** — A layer of interlocked tetrahedra, each a quarter turn of its four neighbours, two of which hold it against moves up and two against moves down.

```bash
morphogen template interlocked_tetrahedra -o interlocked_tetrahedra.yaml
morphogen run interlocked_tetrahedra.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/interlocked_tetrahedra.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-interlocked-panel

```{image} _static/gallery/interlocked_panel.png
:alt: interlocked_panel
:loading: lazy
```

**`interlocked_panel`** — A panel of interlocked truncated cubes standing on a body diagonal, their middle sections the hexagons of a tiling: a colour per block.

```bash
morphogen template interlocked_panel -o interlocked_panel.yaml
morphogen run interlocked_panel.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/interlocked_panel.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-platonic-solids

```{image} _static/gallery/platonic_solids.png
:alt: platonic_solids
:loading: lazy
```

**`platonic_solids`** — An interlocked assembly of identical Platonic solids: regular dodecahedra on a threefold axis, translates of one another, each held by six of its faces against those of its six neighbours.

```bash
morphogen template platonic_solids -o platonic_solids.yaml
morphogen run platonic_solids.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/platonic_solids.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-interlocked-icosahedra

```{image} _static/gallery/interlocked_icosahedra.png
:alt: interlocked_icosahedra
:loading: lazy
```

**`interlocked_icosahedra`** — A layer of interlocked icosahedra on a threefold axis: every other face of the twelve through their middle sections rests on a neighbour, three holding each block against moves up and three against moves down.

```bash
morphogen template interlocked_icosahedra -o interlocked_icosahedra.yaml
morphogen run interlocked_icosahedra.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/interlocked_icosahedra.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-osteomorphic

```{image} _static/gallery/osteomorphic.png
:alt: osteomorphic
:loading: lazy
```

**`osteomorphic`** — Two layers of osteomorphic blocks in the bond of bricks: their curved ends, convex and concave in turn, hold each block between its two neighbours along its row.

```bash
morphogen template osteomorphic -o osteomorphic.yaml
morphogen run osteomorphic.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/osteomorphic.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-granular-spheres

```{image} _static/gallery/granular_spheres.png
:alt: granular_spheres
:loading: lazy
```

**`granular_spheres`** — A dense granular packing: polydisperse spheres grown by hard-particle Monte Carlo to 55 % of the box, their contacts, coordination and fabric. A colour per grain.

```bash
morphogen template granular_spheres -o granular_spheres.yaml
morphogen run granular_spheres.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/granular_spheres.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-platonic-packing

```{image} _static/gallery/platonic_packing.png
:alt: platonic_packing
:loading: lazy
```

**`platonic_packing`** — A random packing of the five Platonic solids in equal numbers, turned at random and packed to 45 % of the box. A colour per grain.

```bash
morphogen template platonic_packing -o platonic_packing.yaml
morphogen run platonic_packing.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/platonic_packing.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-jacks

```{image} _static/gallery/jacks.png
:alt: jacks
:loading: lazy
```

**`jacks`** — Jacks, the knucklebones of the game: three orthogonal arms through the centre of each grain, their arms interlaced at 20 % of the box.

```bash
morphogen template jacks -o jacks.yaml
morphogen run jacks.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/jacks.yaml
:language: yaml
```

</details>
:::

::::

## Foams and lattices

Architected materials: strut and plate lattices, regular or not, hierarchical lattices, fractal sponges and foams.

::::{container} gallery

:::{container} gallery-card
:name: gallery-strut-lattice

```{image} _static/gallery/strut_lattice.png
:alt: strut_lattice
:loading: lazy
```

**`strut_lattice`** — An octet-truss strut lattice at 15 % relative density.

*Needs scikit-image (extra `surface`).*

```bash
morphogen template strut_lattice -o strut_lattice.yaml
morphogen run strut_lattice.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/strut_lattice.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-plate-lattice

```{image} _static/gallery/plate_lattice.png
:alt: plate_lattice
:loading: lazy
```

**`plate_lattice`** — The cubic and octet plates of Berger, Wadley & McMeeking (2017) at 10 % relative density, in the ratio of thickness of an isotropic stiffness, which reaches the Hashin–Shtrikman bounds: its stiffness by finite elements on the exact mesh of its plates.

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template plate_lattice -o plate_lattice.yaml
morphogen run plate_lattice.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/plate_lattice.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-graded-lattice

```{image} _static/gallery/graded_lattice.png
:alt: graded_lattice
:loading: lazy
```

**`graded_lattice`** — An octet lattice graded along x and turned by 45° about z, with its STL surface for additive manufacturing.

*Needs scikit-image (extra `surface`).*

```bash
morphogen template graded_lattice -o graded_lattice.yaml
morphogen run graded_lattice.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/graded_lattice.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-random-lattice

```{image} _static/gallery/random_lattice.png
:alt: random_lattice
:loading: lazy
```

**`random_lattice`** — An octet lattice with missing struts and displaced nodes, and the rigidity of its framework (Maxwell–Calladine).

```bash
morphogen template random_lattice -o random_lattice.yaml
morphogen run random_lattice.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/random_lattice.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-hierarchical-lattice

```{image} _static/gallery/hierarchical_lattice.png
:alt: hierarchical_lattice
:loading: lazy
```

**`hierarchical_lattice`** — A hierarchical lattice of hollow tubes: frames of octahedra of generation 1 (Rayneau-Kirkhope, Mao & Farr 2012).

```bash
morphogen template hierarchical_lattice -o hierarchical_lattice.yaml
morphogen run hierarchical_lattice.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/hierarchical_lattice.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-hierarchy

```{image} _static/gallery/hierarchy.png
:alt: hierarchy
:loading: lazy
```

**`hierarchy`** — An octet truss whose struts are cubic lattices running along them, whose struts are cubic lattices in turn (the model hierarchy: any models, four or five levels deep): its stiffness level by level from the smallest.

```bash
morphogen template hierarchy -o hierarchy.yaml
morphogen run hierarchy.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/hierarchy.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-honeycomb-plane

```{image} _static/gallery/honeycomb_plane.png
:alt: honeycomb_plane
:loading: lazy
```

```{image} _static/gallery/honeycomb_plane_result.png
:alt: the result of honeycomb_plane
:loading: lazy
```

**`honeycomb_plane`** — A hexagonal honeycomb of aluminium meshed exactly in its plane, its lumens the cells offset inward by half their walls: its stiffness and conductivity in space by the finite elements of the plane, the axial ones the fraction of the walls of aluminium's, the transverse ones near the beams of Gibson and Ashby.

*Needs the mesher MMG (extra `mesh`), VTK and ffmpeg (extra `video`).*

```bash
morphogen template honeycomb_plane -o honeycomb_plane.yaml
morphogen run honeycomb_plane.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/honeycomb_plane.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-sandwich-plate

```{image} _static/gallery/sandwich_plate.png
:alt: sandwich_plate
:loading: lazy
```

**`sandwich_plate`** — A sandwich panel: skins of aluminium over the exact cells of a hexagonal honeycomb core, the cell of the panel through its thickness solved as a periodic plate — its stiffness of Kirchhoff and Love (A, B, D), isotropic in its plane, stiffer than its skins alone as the walls of the core stretch with them, and its transverse shear by the bending gradient of Lebée and Sab.

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template sandwich_plate -o sandwich_plate.yaml
morphogen run sandwich_plate.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/sandwich_plate.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-scale-rich-network

```{image} _static/gallery/scale_rich_network.png
:alt: scale_rich_network
:loading: lazy
```

**`scale_rich_network`** — A scale-rich network: 500 ligaments of power-law thicknesses grown until they meet, at 40 % relative density (Both et al. 2026).

```bash
morphogen template scale_rich_network -o scale_rich_network.yaml
morphogen run scale_rich_network.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/scale_rich_network.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-scale-rich-plates

```{image} _static/gallery/scale_rich_plates.png
:alt: scale_rich_plates
:loading: lazy
```

**`scale_rich_plates`** — A scale-rich network in space: 400 plates of power-law thicknesses, each splitting a closed cell in two, at 30 % relative density.

```bash
morphogen template scale_rich_plates -o scale_rich_plates.yaml
morphogen run scale_rich_plates.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/scale_rich_plates.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-menger-sponge

```{image} _static/gallery/menger_sponge.png
:alt: menger_sponge
:loading: lazy
```

**`menger_sponge`** — The Menger sponge of level 3, of fractal dimension ln 20 / ln 3.

```bash
morphogen template menger_sponge -o menger_sponge.yaml
morphogen run menger_sponge.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/menger_sponge.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-level-set-foam

```{image} _static/gallery/level_set_foam.png
:alt: level_set_foam
:loading: lazy
```

**`level_set_foam`** — An open-cell copper foam as a level set of distance fields of packed ellipsoids (Degdeg & Dirrenberger 2026).

```bash
morphogen template level_set_foam -o level_set_foam.yaml
morphogen run level_set_foam.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/level_set_foam.yaml
:language: yaml
```

</details>
:::

::::

## Aperiodic tilings

Struts along the edges of tilings that cover the plane or space without any period: quasi-periodic rhombi and rhombohedra and their periodic approximants, pinwheel triangles, and the aperiodic monotiles.

::::{container} gallery

:::{container} gallery-card
:name: gallery-aperiodic-tiling

```{image} _static/gallery/aperiodic_tiling.png
:alt: aperiodic_tiling
:loading: lazy
```

**`aperiodic_tiling`** — The cubic approximant 1/1 of the icosahedral tiling of golden rhombohedra (Ammann, Kramer and Neri), two periods along each axis, at 10 % relative density, with the stiffness of its frame of beams.

```bash
morphogen template aperiodic_tiling -o aperiodic_tiling.yaml
morphogen run aperiodic_tiling.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/aperiodic_tiling.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-penrose-lattice

```{image} _static/gallery/penrose_lattice.png
:alt: penrose_lattice
:loading: lazy
```

**`penrose_lattice`** — A window of a Penrose lattice in the plane: struts along the edges of the thick and thin rhombi of de Bruijn's pentagrid.

```bash
morphogen template penrose_lattice -o penrose_lattice.yaml
morphogen run penrose_lattice.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/penrose_lattice.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-hat-lattice

```{image} _static/gallery/hat_lattice.png
:alt: hat_lattice
:loading: lazy
```

**`hat_lattice`** — A lattice of hats, the aperiodic monotile of Smith, Myers, Kaplan and Goodman-Strauss (2024): a window of a large supertile of its metatiles, one hat in 1 + τ⁴ reflected.

```bash
morphogen template hat_lattice -o hat_lattice.yaml
morphogen run hat_lattice.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/hat_lattice.yaml
:language: yaml
```

</details>
:::

::::

## TPMS and spinodoids

Triply periodic minimal surfaces, as sheets or networks (the stiffness of the gyroid is under Linear homogenization), and the stochastic spinodoids.

::::{container} gallery

:::{container} gallery-card
:name: gallery-tpms

```{image} _static/gallery/tpms.png
:alt: tpms
:loading: lazy
```

**`tpms`** — A sheet gyroid at 20 % relative density, with its watertight STL surface.

*Needs scikit-image (extra `surface`).*

```bash
morphogen template tpms -o tpms.yaml
morphogen run tpms.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/tpms.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-spinodoid

```{image} _static/gallery/spinodoid.png
:alt: spinodoid
:loading: lazy
```

**`spinodoid`** — A cubic spinodoid: the level of a sum of 1000 waves of one wavelength within cones of 30° about the axes (Kumar et al. 2020), at 40 %, its specific surface against Rice's formula.

*Needs scikit-image (extra `surface`).*

```bash
morphogen template spinodoid -o spinodoid.yaml
morphogen run spinodoid.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/spinodoid.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-microgen

```{image} _static/gallery/microgen.png
:alt: microgen
:loading: lazy
```

**`microgen`** — A sheet of Schoen's I-WP surface built by [Microgen](https://github.com/3MAH/microgen) (3MAH), which morphoGen calls: any shape of Microgen with a field (TPMS, spinodoids, primitives) is taken as a model (needs the package microgen; cite Microgen when you use it).

```bash
morphogen template microgen -o microgen.yaml
morphogen run microgen.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/microgen.yaml
:language: yaml
```

</details>
:::

::::

## Additive manufacturing

Architectures made into parts: graded and blended, filling shapes with walls and skins, in layers of several materials, written as STL, 3MF and STEP.

::::{container} gallery

:::{container} gallery-card
:name: gallery-graded-tpms

```{image} _static/gallery/graded_tpms.png
:alt: graded_tpms
:loading: lazy
```

**`graded_tpms`** — A sheet of Schoen's I-WP graded from 10 % to 40 % relative density along z, each height at the level of its fraction, written as STL and as a STEP solid.

*Needs scikit-image (extra `surface`).*

```bash
morphogen template graded_tpms -o graded_tpms.yaml
morphogen run graded_tpms.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/graded_tpms.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-hybrid

```{image} _static/gallery/hybrid.png
:alt: hybrid
:loading: lazy
```

**`hybrid`** — A gyroid sheet that turns into a Schwarz P sheet along a beam, the two blended across its middle by a sigmoid (Yang et al. 2014).

*Needs scikit-image (extra `surface`).*

```bash
morphogen template hybrid -o hybrid.yaml
morphogen run hybrid.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/hybrid.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-part

```{image} _static/gallery/part.png
:alt: part
:loading: lazy
```

**`part`** — A sandwich beam ready to print: a gyroid core between skins, with solid supports at its ends, written as STL and as a STEP solid (cylinders, tubes, spheres and closed surfaces of one's own are filled alike).

*Needs scikit-image (extra `surface`).*

```bash
morphogen template part -o part.yaml
morphogen run part.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/part.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-printed-beads

```{image} _static/gallery/printed_beads.png
:alt: printed_beads
:loading: lazy
```

**`printed_beads`** — The beads of a part printed by material extrusion along a cubic infill at 20 %: three families of lines in each layer, which shift with the height; one period of the pattern and its stiffness by FFT.

*Needs scikit-image (extra `surface`).*

```bash
morphogen template printed_beads -o printed_beads.yaml
morphogen run printed_beads.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/printed_beads.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-tpms-layers

```{image} _static/gallery/tpms_layers.png
:alt: tpms_layers
:loading: lazy
```

**`tpms_layers`** — A composite of three materials in the layers of a gyroid: the closed bodies of the three phases share their surfaces and tile the box, in one 3MF file for multi-material printing and as STEP solids.

*Needs scikit-image (extra `surface`).*

```bash
morphogen template tpms_layers -o tpms_layers.yaml
morphogen run tpms_layers.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/tpms_layers.yaml
:language: yaml
```

</details>
:::

::::

## Automata and tilings

Structures grown on lattices by local rules, and assemblies of building blocks.

::::{container} gallery

:::{container} gallery-card
:name: gallery-cellular-automaton

```{image} _static/gallery/cellular_automaton.png
:alt: cellular_automaton
:loading: lazy
```

**`cellular_automaton`** — A bicontinuous structure coarsened from noise by Vichniac's annealing rule.

```bash
morphogen template cellular_automaton -o cellular_automaton.yaml
morphogen run cellular_automaton.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/cellular_automaton.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-activator-inhibitor

```{image} _static/gallery/activator_inhibitor.png
:alt: activator_inhibitor
:loading: lazy
```

**`activator_inhibitor`** — Turing patterns of Young's activator–inhibitor automaton.

```bash
morphogen template activator_inhibitor -o activator_inhibitor.yaml
morphogen run activator_inhibitor.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/activator_inhibitor.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-lattice-gas

```{image} _static/gallery/lattice_gas.png
:alt: lattice_gas
:loading: lazy
```

**`lattice_gas`** — Three species of a reactive lattice gas separating on a hexagonal lattice (Jeulin 2021, §16.5).

```bash
morphogen template lattice_gas -o lattice_gas.yaml
morphogen run lattice_gas.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/lattice_gas.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-reaction-diffusion

```{image} _static/gallery/reaction_diffusion.png
:alt: reaction_diffusion
:loading: lazy
```

**`reaction_diffusion`** — Turing patterns of the Gray–Scott reaction–diffusion system (Pearson 1993).

*Needs scikit-image (extra `surface`).*

```bash
morphogen template reaction_diffusion -o reaction_diffusion.yaml
morphogen run reaction_diffusion.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/reaction_diffusion.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-tile-assembly

```{image} _static/gallery/tile_assembly.png
:alt: tile_assembly
:loading: lazy
```

**`tile_assembly`** — A compatible assembly of pipe tiles drawn by wave function collapse: a network without dead ends.

```bash
morphogen template tile_assembly -o tile_assembly.yaml
morphogen run tile_assembly.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/tile_assembly.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-patchy-tiles

```{image} _static/gallery/patchy_tiles.png
:alt: patchy_tiles
:loading: lazy
```

**`patchy_tiles`** — Patchy DNA-origami tiles (Lin et al. 2026) bonded by Langevin dynamics as the temperature falls: one patch per edge standing out by 0.6, a branched network of local sixfold motifs after a short anneal.

```bash
morphogen template patchy_tiles -o patchy_tiles.yaml
morphogen run patchy_tiles.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/patchy_tiles.yaml
:language: yaml
```

</details>
:::

::::

## Growth

Structures grown by a process in time: grains, aggregates and trees.

::::{container} gallery

:::{container} gallery-card
:name: gallery-nucleation-growth

```{image} _static/gallery/nucleation_growth.png
:alt: nucleation_growth
:loading: lazy
```

**`nucleation_growth`** — A Johnson–Mehl polycrystal: grains nucleated at a constant rate grow until they impinge (JMAK kinetics).

```bash
morphogen template nucleation_growth -o nucleation_growth.yaml
morphogen run nucleation_growth.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/nucleation_growth.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-aggregation

```{image} _static/gallery/aggregation.png
:alt: aggregation
:loading: lazy
```

**`aggregation`** — Diffusion-limited aggregation: fractal clusters grown by random walkers (Witten & Sander 1981).

```bash
morphogen template aggregation -o aggregation.yaml
morphogen run aggregation.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/aggregation.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-vascular-tree

```{image} _static/gallery/vascular_tree.png
:alt: vascular_tree
:loading: lazy
```

**`vascular_tree`** — A vascular tree grown by space colonization, its radii by Murray's law.

*Needs scikit-image (extra `surface`).*

```bash
morphogen template vascular_tree -o vascular_tree.yaml
morphogen run vascular_tree.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/vascular_tree.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-random-tree

```{image} _static/gallery/random_tree.png
:alt: random_tree
:loading: lazy
```

**`random_tree`** — Random trees of a branching process (Galton–Watson) directed upward from the bottom face, their radii tapering by Murray's law (Jeulin 2021).

```bash
morphogen template random_tree -o random_tree.yaml
morphogen run random_tree.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/random_tree.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-spinodal

```{image} _static/gallery/spinodal.png
:alt: spinodal
:loading: lazy
```

**`spinodal`** — Spinodal decomposition: two interwoven phases of a symmetric mixture by the Cahn–Hilliard equation, at an age of their coarsening.

```bash
morphogen template spinodal -o spinodal.yaml
morphogen run spinodal.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/spinodal.yaml
:language: yaml
```

</details>
:::

::::

## Bio-inspired

Microstructures drawn from biology.

::::{container} gallery

:::{container} gallery-card
:name: gallery-nacre

```{image} _static/gallery/nacre.png
:alt: nacre
:loading: lazy
```

**`nacre`** — Nacre: staggered aragonite tablets bonded by a soft organic mortar (brick and mortar).

```bash
morphogen template nacre -o nacre.yaml
morphogen run nacre.yaml --seed 1
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/nacre.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-bouligand

```{image} _static/gallery/bouligand.png
:alt: bouligand
:loading: lazy
```

**`bouligand`** — A Bouligand twisted plywood: layers of fibres turned by 15° from one to the next (the dactyl club of the mantis shrimp).

```bash
morphogen template bouligand -o bouligand.yaml
morphogen run bouligand.yaml --seed 1
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/bouligand.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-wood

```{image} _static/gallery/wood.png
:alt: wood
:loading: lazy
```

**`wood`** — Softwood: radial files of tracheids through a growth ring, with rays.

```bash
morphogen template wood -o wood.yaml
morphogen run wood.yaml --seed 1
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/wood.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-osteons

```{image} _static/gallery/osteons.png
:alt: osteons
:loading: lazy
```

**`osteons`** — Cortical bone: osteons with their Haversian canals and cement lines, remodelled one after another.

```bash
morphogen template osteons -o osteons.yaml
morphogen run osteons.yaml --seed 1
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/osteons.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-trabecular-bone

```{image} _static/gallery/trabecular_bone.png
:alt: trabecular_bone
:loading: lazy
```

**`trabecular_bone`** — Trabecular bone or an open-cell foam: struts on the edges of relaxed, elongated Voronoi cells.

```bash
morphogen template trabecular_bone -o trabecular_bone.yaml
morphogen run trabecular_bone.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/trabecular_bone.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-tissue-growth

```{image} _static/gallery/tissue_growth.png
:alt: tissue_growth
:loading: lazy
```

**`tissue_growth`** — Bone tissue grown for 21 days into the square channels of a scaffold, at a speed proportional to the curvature of its surface where it is concave: the corners fill first, the surface rounds off (Bidan et al. 2013).

```bash
morphogen template tissue_growth -o tissue_growth.yaml
morphogen run tissue_growth.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/tissue_growth.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-bone-remodelling

```{image} _static/gallery/bone_remodelling.png
:alt: bone_remodelling
:loading: lazy
```

**`bone_remodelling`** — Trabecular bone of a vertebra shaped by its remodelling: packets of bone resorbed at random at its surface and deposited where the strain under the load is high open a dense block into trabeculae along the load, which coarsen (Dunlop et al. 2009; Hartmann et al. 2011).

```bash
morphogen template bone_remodelling -o bone_remodelling.yaml
morphogen run bone_remodelling.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/bone_remodelling.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-prismatic-layer

```{image} _static/gallery/prismatic_layer.png
:alt: prismatic_layer
:loading: lazy
```

**`prismatic_layer`** — The prismatic layer of the shell of Pinna nobilis: calcite prisms in organic walls whose sections coarsen along the growth axis as a polycrystal under grain growth (Bayerlein et al. 2014).

```bash
morphogen template prismatic_layer -o prismatic_layer.yaml
morphogen run prismatic_layer.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/prismatic_layer.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-wood-cells

```{image} _static/gallery/wood_cells.png
:alt: wood_cells
:loading: lazy
```

**`wood_cells`** — Spruce latewood: tracheids whose double walls are a middle lamella and S1, S2 and S3 layers wound at their microfibril angles, each layer turned by its fibrils for homogenization.

```bash
morphogen template wood_cells -o wood_cells.yaml
morphogen run wood_cells.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/wood_cells.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-tesserae

```{image} _static/gallery/tesserae.png
:alt: tesserae
:loading: lazy
```

**`tesserae`** — The tessellated cartilage of sharks and rays: mineralized tiles joined by fibrous joints over a core of cartilage (Jayasankar et al. 2017).

```bash
morphogen template tesserae -o tesserae.yaml
morphogen run tesserae.yaml --seed 1
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/tesserae.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-suture

```{image} _static/gallery/suture.png
:alt: suture
:loading: lazy
```

**`suture`** — A suture of the turtle shell: bony plates interlocked along a zigzag by a seam of collagen, the teeth locking in bending (Krauss et al. 2009).

```bash
morphogen template suture -o suture.yaml
morphogen run suture.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/suture.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-staggered-composite

```{image} _static/gallery/staggered_composite.png
:alt: staggered_composite
:loading: lazy
```

**`staggered_composite`** — The mineral platelets of a collagen fibril as a tension-shear chain: platelets thirty times longer than thick in a running bond, their positions disordered as in Abid et al. (2018), homogenized by FFT against the model of Jäger and Fratzl.

```bash
morphogen template staggered_composite -o staggered_composite.yaml
morphogen run staggered_composite.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/staggered_composite.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-crossed-lamellar

```{image} _static/gallery/crossed_lamellar.png
:alt: crossed_lamellar
:loading: lazy
```

**`crossed_lamellar`** — The crossed-lamellar shell of the conch: three macrolayers 0/90/0 of lamellae whose laths of aragonite dip by 45 degrees in turn, homogenized by FFT against the laminate of laminates (Li et al. 2017).

```bash
morphogen template crossed_lamellar -o crossed_lamellar.yaml
morphogen run crossed_lamellar.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/crossed_lamellar.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-tubules

```{image} _static/gallery/tubules.png
:alt: tubules
:loading: lazy
```

**`tubules`** — The wall of a horse hoof: elliptical tubules around their medullae, their lamellae wound in helices, half of the wall in an intertubular matrix, each sector of each lamella turned by its keratin filaments (Wang et al. 2016).

```bash
morphogen template tubules -o tubules.yaml
morphogen run tubules.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/tubules.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-foam-core-tube

```{image} _static/gallery/foam_core_tube.png
:alt: foam_core_tube
:loading: lazy
```

**`foam_core_tube`** — The quill of the American porcupine: a cortex of keratin around a foam of closed cells that grow from 45 to 81 um towards its centre, homogenized by FFT along the quill (Wang et al. 2016).

```bash
morphogen template foam_core_tube -o foam_core_tube.yaml
morphogen run foam_core_tube.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/foam_core_tube.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-swelling-honeycomb

```{image} _static/gallery/swelling_honeycomb.png
:alt: swelling_honeycomb
:loading: lazy
```

**`swelling_honeycomb`** — The wet keel of an ice plant seed capsule: elongated hexagonal cells whose lignified walls hold a swollen cellulosic layer, which opens them across their long axis (Harrington et al. 2011).

```bash
morphogen template swelling_honeycomb -o swelling_honeycomb.yaml
morphogen run swelling_honeycomb.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/swelling_honeycomb.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-stereom

```{image} _static/gallery/stereom.png
:alt: stereom
:loading: lazy
```

**`stereom`** — The stereom of a sea urchin plate: from the inside of the animal (below), a disordered, a Diamond and a Primitive network of calcite in one connected solid (Jessop et al. 2024).

*Needs scikit-image (extra `surface`).*

```bash
morphogen template stereom -o stereom.yaml
morphogen run stereom.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/stereom.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-graded

```{image} _static/gallery/graded.png
:alt: graded
:loading: lazy
```

**`graded`** — The stem of a palm graded in density from its centre to its periphery: the excursion of one Gaussian field in 16 rings whose solid fraction grows as the square of the radius, 2.44 times as stiff in bending as a uniform stem of the same mass (Liu et al. 2017).

```bash
morphogen template graded -o graded.yaml
morphogen run graded.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/graded.yaml
:language: yaml
```

</details>
:::

::::

## Food microstructures

Ground coffee in an espresso puck, the wheat endosperm, chocolate, the flesh of fruits and the coconut shell: packed grains, dense suspensions, cellular tissues and their pores.

::::{container} gallery

:::{container} gallery-card
:name: gallery-food-coffee-bed

```{image} _static/gallery/food_coffee_bed.png
:alt: food_coffee_bed
:loading: lazy
```

**`food_coffee_bed`** — An espresso puck: irregular coarse grains and fines of ground coffee tamped to the fraction of Kawakita's law, the fines twice as dense at the outlet (below), the grains swollen by water. A colour per grain.

```bash
morphogen template food_coffee_bed -o food_coffee_bed.yaml
morphogen run food_coffee_bed.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/food_coffee_bed.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-food-wheat-endosperm

```{image} _static/gallery/food_wheat_endosperm.png
:alt: food_wheat_endosperm
:loading: lazy
```

**`food_wheat_endosperm`** — A mealy wheat endosperm: lenticular A-type and spherical B-type starch granules in a protein matrix, inside cells walled by thin walls, air spaces between the granules. A colour per granule.

```bash
morphogen template food_wheat_endosperm -o food_wheat_endosperm.yaml
morphogen run food_wheat_endosperm.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/food_wheat_endosperm.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-food-chocolate

```{image} _static/gallery/food_chocolate.png
:alt: food_chocolate
:loading: lazy
```

**`food_chocolate`** — A micro-aerated milk chocolate: sugar crystals, cocoa and milk solids in cocoa butter at the volume fractions of its recipe, and bubbles of 45 um at 10 % of air (Bikos et al. 2021).

```bash
morphogen template food_chocolate -o food_chocolate.yaml
morphogen run food_chocolate.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/food_chocolate.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-food-dark-chocolate

```{image} _static/gallery/food_dark_chocolate.png
:alt: food_dark_chocolate
:loading: lazy
```

**`food_dark_chocolate`** — A dark chocolate of 70 % cocoa: sugar crystals and cocoa solids in cocoa butter, the fat continuous.

```bash
morphogen template food_dark_chocolate -o food_dark_chocolate.yaml
morphogen run food_dark_chocolate.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/food_dark_chocolate.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-food-chocolate-bar

```{image} _static/gallery/food_chocolate_bar.png
:alt: food_chocolate_bar
:loading: lazy
```

**`food_chocolate_bar`** — A chocolate bar: a tablet of squares separated by V-grooves, whose section snaps along a groove in bending by the phase-field cohesive zone model.

```bash
morphogen template food_chocolate_bar -o food_chocolate_bar.yaml
morphogen run food_chocolate_bar.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/food_chocolate_bar.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-food-apple

```{image} _static/gallery/food_apple.png
:alt: food_apple
:loading: lazy
```

**`food_apple`** — The cortex of an apple: cells elongated radially, thin walls and 23 % of air in cavities and in channels along the edges of the cells (Verboven et al. 2008).

```bash
morphogen template food_apple -o food_apple.yaml
morphogen run food_apple.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/food_apple.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-food-pear

```{image} _static/gallery/food_pear.png
:alt: food_pear
:loading: lazy
```

**`food_pear`** — The cortex of a pear: round cells surrounded by a network of channels at 5.1 % of air, and groups of stone cells with thick lignified walls (Verboven et al. 2008).

```bash
morphogen template food_pear -o food_pear.yaml
morphogen run food_pear.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/food_pear.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-food-coconut

```{image} _static/gallery/food_coconut.png
:alt: food_coconut
:loading: lazy
```

**`food_coconut`** — The shell of a young coconut: stone cells with thick walls and small lumens joined by pit canals, crossed by hollow vascular bundles along the meridians (Gludovatz et al. 2017).

```bash
morphogen template food_coconut -o food_coconut.yaml
morphogen run food_coconut.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/food_coconut.yaml
:language: yaml
```

</details>
:::

::::

## Linear homogenization

Apparent elastic and thermal properties, by finite elements on conforming meshes or by the FFT solver on voxels.

::::{container} gallery

:::{container} gallery-card
:name: gallery-homogenization-spheres

```{image} _static/gallery/homogenization_spheres.png
:alt: homogenization_spheres
:loading: lazy
```

**`homogenization_spheres`** — The apparent moduli of stiff spheres in a soft matrix under the four boundary conditions (finite elements: 10-node tetrahedra whose edges follow the spheres).

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template homogenization_spheres -o homogenization_spheres.yaml
morphogen run homogenization_spheres.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_spheres.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-gyroid

```{image} _static/gallery/homogenization_gyroid.png
:alt: homogenization_gyroid
:loading: lazy
```

**`homogenization_gyroid`** — The cubic stiffness tensor and the conductivity of a sheet gyroid cell (finite elements, quadratic tetrahedra).

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template homogenization_gyroid -o homogenization_gyroid.yaml
morphogen run homogenization_gyroid.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_gyroid.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-voronoi

```{image} _static/gallery/homogenization_voronoi.png
:alt: homogenization_voronoi
:loading: lazy
```

**`homogenization_voronoi`** — The apparent moduli and stiffness tensor of a two-phase Voronoi mosaic (FFT).

```bash
morphogen template homogenization_voronoi -o homogenization_voronoi.yaml
morphogen run homogenization_voronoi.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_voronoi.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-polycrystal

```{image} _static/gallery/homogenization_polycrystal.png
:alt: homogenization_polycrystal
:loading: lazy
```

**`homogenization_polycrystal`** — The apparent moduli of a copper polycrystal meshed grain by grain (finite elements).

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template homogenization_polycrystal -o homogenization_polycrystal.yaml
morphogen run homogenization_polycrystal.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_polycrystal.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-polycrystal-inclusions

```{image} _static/gallery/homogenization_polycrystal_inclusions.png
:alt: homogenization_polycrystal_inclusions
:loading: lazy
```

**`homogenization_polycrystal_inclusions`** — A copper polycrystal with an amorphous grain-boundary phase and alumina inclusions (FFT).

```bash
morphogen template homogenization_polycrystal_inclusions -o homogenization_polycrystal_inclusions.yaml
morphogen run homogenization_polycrystal_inclusions.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_polycrystal_inclusions.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-mixed-loading

```{image} _static/gallery/homogenization_mixed_loading.png
:alt: homogenization_mixed_loading
:loading: lazy
```

**`homogenization_mixed_loading`** — Thermo-elastic loadings mixing strains and stresses on a unidirectional glass-epoxy composite.

```bash
morphogen template homogenization_mixed_loading -o homogenization_mixed_loading.yaml
morphogen run homogenization_mixed_loading.yaml --seed 1
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_mixed_loading.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-crystallization

```{image} _static/gallery/homogenization_crystallization.png
:alt: homogenization_crystallization
:loading: lazy
```

**`homogenization_crystallization`** — A partially crystallized material: grains of the Avrami law meshed conformingly (finite elements).

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template homogenization_crystallization -o homogenization_crystallization.yaml
morphogen run homogenization_crystallization.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_crystallization.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-interphase

```{image} _static/gallery/homogenization_interphase.png
:alt: homogenization_interphase
:loading: lazy
```

**`homogenization_interphase`** — Spheres, their interphase and the matrix meshed conformingly from the implicit function of each phase: three phases by finite elements whose nodes lie on the interfaces, with the level sets and the surfaces of the phases.

*Needs the mesher MMG (extra `mesh`), scikit-image (extra `surface`).*

```bash
morphogen template homogenization_interphase -o homogenization_interphase.yaml
morphogen run homogenization_interphase.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_interphase.yaml
:language: yaml
```

</details>
:::

::::

## Nonlinear behaviours

Loading paths of elasto-viscoplastic composites and polycrystals, a rubber in finite strains, a reduced model, a matrix that plasticity damages, and a porous cell whose walls come into contact.

::::{container} gallery

:::{container} gallery-card
:name: gallery-homogenization-viscoplastic

```{image} _static/gallery/homogenization_viscoplastic.png
:alt: homogenization_viscoplastic
:loading: lazy
```

```{image} _static/gallery/homogenization_viscoplastic_result.png
:alt: the result of homogenization_viscoplastic
:loading: lazy
```

**`homogenization_viscoplastic`** — SiC particles in a viscoplastic aluminium alloy: tension, relaxation and unloading (finite elements: 10-node tetrahedra, which do not lock when the matrix flows).

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template homogenization_viscoplastic -o homogenization_viscoplastic.yaml
morphogen run homogenization_viscoplastic.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_viscoplastic.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-crystal-plasticity

```{image} _static/gallery/homogenization_crystal_plasticity.png
:alt: homogenization_crystal_plasticity
:loading: lazy
```

**`homogenization_crystal_plasticity`** — A nickel polycrystal pulled to 10 % in finite strains, Méric–Cailletaud crystal plasticity (finite elements).

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template homogenization_crystal_plasticity -o homogenization_crystal_plasticity.yaml
morphogen run homogenization_crystal_plasticity.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_crystal_plasticity.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-crystal-plasticity-fft

```{image} _static/gallery/homogenization_crystal_plasticity_fft.png
:alt: homogenization_crystal_plasticity_fft
:loading: lazy
```

```{image} _static/gallery/homogenization_crystal_plasticity_fft_result.png
:alt: the result of homogenization_crystal_plasticity_fft
:loading: lazy
```

**`homogenization_crystal_plasticity_fft`** — The same on 24³ voxels of 20 grains, to 5 % (the nonlinear FFT solver).

```bash
morphogen template homogenization_crystal_plasticity_fft -o homogenization_crystal_plasticity_fft.yaml
morphogen run homogenization_crystal_plasticity_fft.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_crystal_plasticity_fft.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-dislocations

```{image} _static/gallery/homogenization_dislocations.png
:alt: homogenization_dislocations
:loading: lazy
```

```{image} _static/gallery/homogenization_dislocations_result.png
:alt: the result of homogenization_dislocations
:loading: lazy
```

**`homogenization_dislocations`** — A nickel polycrystal whose slip is that of dislocations, pulled at 298 K and at 698 K: their density hardens the grains, and thermal activation softens them (the nonlinear FFT solver, 16³ voxels).

```bash
morphogen template homogenization_dislocations -o homogenization_dislocations.yaml
morphogen run homogenization_dislocations.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_dislocations.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-rubber

```{image} _static/gallery/homogenization_rubber.png
:alt: homogenization_rubber
:loading: lazy
```

```{image} _static/gallery/homogenization_rubber_result.png
:alt: the result of homogenization_rubber
:loading: lazy
```

**`homogenization_rubber`** — A filled rubber stretched by half its length, unloaded and stretched again: the eight chains of Arruda and Boyce and the softening of Mullins, in finite strains (the nonlinear FFT solver).

```bash
morphogen template homogenization_rubber -o homogenization_rubber.yaml
morphogen run homogenization_rubber.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_rubber.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-ntfa

```{image} _static/gallery/homogenization_ntfa.png
:alt: homogenization_ntfa
:loading: lazy
```

**`homogenization_ntfa`** — A reduced model (NTFA) of an elasto-plastic composite trained on full-field paths.

```bash
morphogen template homogenization_ntfa -o homogenization_ntfa.yaml
morphogen run homogenization_ntfa.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_ntfa.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-ductile-damage

```{image} _static/gallery/homogenization_ductile_damage.png
:alt: homogenization_ductile_damage
:loading: lazy
```

```{image} _static/gallery/homogenization_ductile_damage_result.png
:alt: the result of homogenization_ductile_damage
:loading: lazy
```

**`homogenization_ductile_damage`** — SiC particles in an aluminium matrix whose plasticity is coupled to Lemaitre's damage: the composite reaches its strength, softens as the matrix is damaged and unloads along its damaged modulus (the nonlinear FFT solver, a delayed damage).

```bash
morphogen template homogenization_ductile_damage -o homogenization_ductile_damage.yaml
morphogen run homogenization_ductile_damage.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_ductile_damage.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-contact

```{image} _static/gallery/homogenization_contact.png
:alt: homogenization_contact
:loading: lazy
```

```{image} _static/gallery/homogenization_contact_result.png
:alt: the result of homogenization_contact
:loading: lazy
```

**`homogenization_contact`** — Plates parted by gaps and held by pillars, compressed until the gaps close: the walls of the pores press on each other (self-contact with Coulomb's friction, in finite strains) and the cell stiffens fivefold.

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template homogenization_contact -o homogenization_contact.yaml
morphogen run homogenization_contact.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_contact.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-intergranular

```{image} _static/gallery/homogenization_intergranular.png
:alt: homogenization_intergranular
:loading: lazy
```

```{image} _static/gallery/homogenization_intergranular_result.png
:alt: the result of homogenization_intergranular
:loading: lazy
```

**`homogenization_intergranular`** — A polycrystal that breaks along its grain boundaries: cohesive interfaces between the grains of a Voronoi tessellation of cubic crystals. The stress passes a peak and falls to zero as a crack crosses the cell from boundary to boundary; the work that broke it is the fracture energy times the area of the crack.

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template homogenization_intergranular -o homogenization_intergranular.yaml
morphogen run homogenization_intergranular.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_intergranular.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-grain-fracture

```{image} _static/gallery/homogenization_grain_fracture.png
:alt: homogenization_grain_fracture
:loading: lazy
```

```{image} _static/gallery/homogenization_grain_fracture_result.png
:alt: the result of homogenization_grain_fracture
:loading: lazy
```

**`homogenization_grain_fracture`** — Cracks between the grains and through them: a polycrystal in crystal plasticity whose grain boundaries are cohesive and whose {100} planes cleave. With boundaries weaker than the planes the crack follows them (intergranular fracture); with strong ones it cuts through the grains along their cleavage planes (transgranular).

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template homogenization_grain_fracture -o homogenization_grain_fracture.yaml
morphogen run homogenization_grain_fracture.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_grain_fracture.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-twinning

```{image} _static/gallery/homogenization_twinning.png
:alt: homogenization_twinning
:loading: lazy
```

```{image} _static/gallery/homogenization_twinning_result.png
:alt: the result of homogenization_twinning
:loading: lazy
```

**`homogenization_twinning`** — The twins of a textured magnesium: a polycrystal whose axes c are near the load. A twin shears in one sense only: pulled, the grains twin and flow at a low stress; compressed, they do not twin and are twice as hard (crystal plasticity with twins, the nonlinear FFT solver).

```bash
morphogen template homogenization_twinning -o homogenization_twinning.yaml
morphogen run homogenization_twinning.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_twinning.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-detwinning

```{image} _static/gallery/homogenization_detwinning.png
:alt: homogenization_detwinning
:loading: lazy
```

```{image} _static/gallery/homogenization_detwinning_result.png
:alt: the result of homogenization_detwinning
:loading: lazy
```

**`homogenization_detwinning`** — The twins of a textured magnesium, there and back: pulled along the axes c of its grains, the polycrystal twins, and the lattices of its points become those of their predominant twins, grain by grain (86 degrees off: the polycrystal hardens), the turned volume of each grain following its twinned volume; brought back, the twins shear back at about the stress of the tension (detwinning), and the lattices turn back to those of their grains.

```bash
morphogen template homogenization_detwinning -o homogenization_detwinning.yaml
morphogen run homogenization_detwinning.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_detwinning.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-cleavage

```{image} _static/gallery/homogenization_cleavage.png
:alt: homogenization_cleavage
:loading: lazy
```

```{image} _static/gallery/homogenization_cleavage_result.png
:alt: the result of homogenization_cleavage
:loading: lazy
```

**`homogenization_cleavage`** — The cleavage of a polycrystal of iron at a low temperature: the {100} planes of its grains open at their strength and soften (a crack band of one voxel), and a crack crosses the grains from plane to plane. With a softer slip the grains flow first: slip shields cleavage.

```bash
morphogen template homogenization_cleavage -o homogenization_cleavage.yaml
morphogen run homogenization_cleavage.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_cleavage.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-slip-cleavage

```{image} _static/gallery/homogenization_slip_cleavage.png
:alt: homogenization_slip_cleavage
:loading: lazy
```

```{image} _static/gallery/homogenization_slip_cleavage_result.png
:alt: the result of homogenization_slip_cleavage
:loading: lazy
```

**`homogenization_slip_cleavage`** — Cleavage that the slip nucleates: a polycrystal of iron whose grains slip far below the strength of their {100} planes. The slip of a crystal lowers that strength, and the damage of the planes eases the slip in return: the polycrystal yields, hardens, and breaks across a section once its grains have slipped enough, under a lower stress and at a smaller strain than with planes of a constant strength.

```bash
morphogen template homogenization_slip_cleavage -o homogenization_slip_cleavage.yaml
morphogen run homogenization_slip_cleavage.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_slip_cleavage.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-cleavage-band

```{image} _static/gallery/homogenization_cleavage_band.png
:alt: homogenization_cleavage_band
:loading: lazy
```

```{image} _static/gallery/homogenization_cleavage_band_result.png
:alt: the result of homogenization_cleavage_band
:loading: lazy
```

**`homogenization_cleavage_band`** — Cleavage across a band of a given width: the {100} planes of a columnar polycrystal of iron regularized by their microdamage, a field that follows their damage over a length. A plane breaks across a band five voxels wide, whatever the grid, where the fracture energy of the planes is dissipated; the crack crosses the grains in a band that winds a little from one to the next, and the planes of its middle are broken through.

```bash
morphogen template homogenization_cleavage_band -o homogenization_cleavage_band.yaml
morphogen run homogenization_cleavage_band.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_cleavage_band.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-crack-closure

```{image} _static/gallery/homogenization_crack_closure.png
:alt: homogenization_crack_closure
:loading: lazy
```

```{image} _static/gallery/homogenization_crack_closure_result.png
:alt: the result of homogenization_crack_closure
:loading: lazy
```

**`homogenization_crack_closure`** — A cleavage crack that closes: a polycrystal of iron pulled until a crack has crossed its grains, then pushed. The opening of the cleavage planes goes back under a low pressure, and once the crack is closed the polycrystal carries the pressure as the sound one, its lips rubbing on each other (the unilateral condition of the planes, Coulomb's friction).

```bash
morphogen template homogenization_crack_closure -o homogenization_crack_closure.yaml
morphogen run homogenization_crack_closure.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_crack_closure.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-beremin

```{image} _static/gallery/homogenization_beremin.png
:alt: homogenization_beremin
:loading: lazy
```

```{image} _static/gallery/homogenization_beremin_result.png
:alt: the result of homogenization_beremin
:loading: lazy
```

**`homogenization_beremin`** — The probability of cleavage of a ferritic steel (the local approach of Beremin): the Weibull stress of the voxels of a polycrystal that have yielded, each driven by the normal stress of the {100} planes of its grain, gives the probability that the weakest link of a tensile bar has failed, from nothing at the yield stress to a certainty as the steel hardens.

```bash
morphogen template homogenization_beremin -o homogenization_beremin.yaml
morphogen run homogenization_beremin.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_beremin.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-fatigue

```{image} _static/gallery/homogenization_fatigue.png
:alt: homogenization_fatigue
:loading: lazy
```

```{image} _static/gallery/homogenization_fatigue_result.png
:alt: the result of homogenization_fatigue
:loading: lazy
```

**`homogenization_fatigue`** — Pores in a cast alloy under a tension that alternates: Dang Van's criterion of multiaxial fatigue on the stresses of a cycle maps the utilization of each point, the largest at the equators of the pores, and gives the factor of safety of the cell.

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template homogenization_fatigue -o homogenization_fatigue.yaml
morphogen run homogenization_fatigue.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_fatigue.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-debonding

```{image} _static/gallery/homogenization_debonding.png
:alt: homogenization_debonding
:loading: lazy
```

```{image} _static/gallery/homogenization_debonding_result.png
:alt: the result of homogenization_debonding
:loading: lazy
```

**`homogenization_debonding`** — Glass beads that debond from their matrix: cohesive interfaces between the phases (a strength, a fracture energy, Coulomb's friction once broken). The composite softens to a matrix with holes in tension and finds most of its stiffness again in compression.

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template homogenization_debonding -o homogenization_debonding.yaml
morphogen run homogenization_debonding.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_debonding.yaml
:language: yaml
```

</details>
:::

::::

## Fracture

Cells that break along a loading path, by the phase-field method: cracks start, run and merge in the phases without being meshed or tracked; a planar section of the volume (`voxels.section`) makes them quick.

::::{container} gallery

:::{container} gallery-card
:name: gallery-fracture-composite

```{image} _static/gallery/fracture_composite.png
:alt: fracture_composite
:loading: lazy
```

```{image} _static/gallery/fracture_composite_result.png
:alt: the result of fracture_composite
:loading: lazy
```

**`fracture_composite`** — Glass beads in a brittle epoxy pulled until a crack crosses the cell: the strength and the work of fracture of the composite.

```bash
morphogen template fracture_composite -o fracture_composite.yaml
morphogen run fracture_composite.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/fracture_composite.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-fracture-rubber

```{image} _static/gallery/fracture_rubber.png
:alt: fracture_rubber
:loading: lazy
```

```{image} _static/gallery/fracture_rubber_result.png
:alt: the result of fracture_rubber
:loading: lazy
```

**`fracture_rubber`** — A perforated rubber sheet that tears at a stretch of 1.45, in finite strains: the ligaments between the holes break one after another.

```bash
morphogen template fracture_rubber -o fracture_rubber.yaml
morphogen run fracture_rubber.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/fracture_rubber.yaml
:language: yaml
```

</details>
:::

::::

## Multiphysics: transport, couplings, harmonic regimes, flow and sound

The other physics of the homogenization module on the same microstructures: transport of a scalar potential, weak and strong couplings (magnetoelasticity at finite strains among them), harmonic regimes, the flow of a fluid through the pores and the acoustics of porous media, and the extended finite elements that cut a regular grid by the interfaces ([guide to the physics](physics.md)).

::::{container} gallery

:::{container} gallery-card
:name: gallery-homogenization-transport

```{image} _static/gallery/homogenization_transport.png
:alt: homogenization_transport
:loading: lazy
```

**`homogenization_transport`** — Thermal and electrical conductivities, permittivity and diffusivity of conducting, impermeable spheres in a polymer (FFT), with their bounds.

```bash
morphogen template homogenization_transport -o homogenization_transport.yaml
morphogen run homogenization_transport.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_transport.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-piezoelectric

```{image} _static/gallery/homogenization_piezoelectric.png
:alt: homogenization_piezoelectric
:loading: lazy
```

**`homogenization_piezoelectric`** — A piezoelectric composite of barium titanate particles in a polymer: the displacement and the electric potential solved together, the constants of the effective law.

```bash
morphogen template homogenization_piezoelectric -o homogenization_piezoelectric.yaml
morphogen run homogenization_piezoelectric.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_piezoelectric.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-viscoelastic

```{image} _static/gallery/homogenization_viscoelastic.png
:alt: homogenization_viscoelastic
:loading: lazy
```

```{image} _static/gallery/homogenization_viscoelastic_result.png
:alt: the result of homogenization_viscoelastic
:loading: lazy
```

**`homogenization_viscoelastic`** — Glass beads in a viscoelastic resin: storage and loss moduli over five decades of frequency, and the relaxation in time.

```bash
morphogen template homogenization_viscoelastic -o homogenization_viscoelastic.yaml
morphogen run homogenization_viscoelastic.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_viscoelastic.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-magnetorheological-elastomer

```{image} _static/gallery/magnetorheological_elastomer.png
:alt: magnetorheological_elastomer
:loading: lazy
```

**`magnetorheological_elastomer`** — A magnetorheological elastomer cured in a field: chains of carbonyl iron spheres in a soft silicone, its magnetization curve, the magnetostriction of a free rod and the stiffening of a film in a rheometer at finite strains, the displacement and the magnetic potential solved together.

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template magnetorheological_elastomer -o magnetorheological_elastomer.yaml
morphogen run magnetorheological_elastomer.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/magnetorheological_elastomer.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-magnet

```{image} _static/gallery/homogenization_magnet.png
:alt: homogenization_magnet
:loading: lazy
```

```{image} _static/gallery/homogenization_magnet_result.png
:alt: the result of homogenization_magnet
:loading: lazy
```

**`homogenization_magnet`** — The magnetic domains of a nanocrystalline Nd-Fe-B magnet along its hysteresis loop (micromagnetics): thirty grains of random easy axes coupled by their exchange, the coercive field and the remanence.

```bash
morphogen template homogenization_magnet -o homogenization_magnet.yaml
morphogen run homogenization_magnet.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_magnet.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-crack-energy

```{image} _static/gallery/homogenization_crack_energy.png
:alt: homogenization_crack_energy
:loading: lazy
```

```{image} _static/gallery/homogenization_crack_energy_result.png
:alt: the result of homogenization_crack_energy
:loading: lazy
```

**`homogenization_crack_energy`** — The effective crack energy of a ply across its fibres: the least energy of a crack through a periodic section for each normal, with bounds, round tough fibres along their weak interfaces.

```bash
morphogen template homogenization_crack_energy -o homogenization_crack_energy.yaml
morphogen run homogenization_crack_energy.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_crack_energy.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-crack-front

```{image} _static/gallery/homogenization_crack_front.png
:alt: homogenization_crack_front
:loading: lazy
```

```{image} _static/gallery/homogenization_crack_front_result.png
:alt: the result of homogenization_crack_front
:loading: lazy
```

**`homogenization_crack_front`** — The toughness of a solid with balls twice as tough as their matrix, by the front of its crack: held by the balls, bowing out between them, and the width of the specimens that measure it.

```bash
morphogen template homogenization_crack_front -o homogenization_crack_front.yaml
morphogen run homogenization_crack_front.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_crack_front.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-bridged-front

```{image} _static/gallery/homogenization_bridged_front.png
:alt: homogenization_bridged_front
:loading: lazy
```

```{image} _static/gallery/homogenization_bridged_front_result.png
:alt: the result of homogenization_bridged_front
:loading: lazy
```

**`homogenization_bridged_front`** — Balls thirty times as tough as their matrix: the front of the crack goes round them and leaves them behind, bridges that hold it until they break in their turn; the load that drives it rises until then.

```bash
morphogen template homogenization_bridged_front -o homogenization_bridged_front.yaml
morphogen run homogenization_bridged_front.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_bridged_front.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-crack-onset

```{image} _static/gallery/homogenization_crack_onset.png
:alt: homogenization_crack_onset
:loading: lazy
```

```{image} _static/gallery/homogenization_crack_onset_result.png
:alt: the result of homogenization_crack_onset
:loading: lazy
```

**`homogenization_crack_onset`** — The stress under which the first crack appears in a porous glass, by the strength and the energy together: the finer the pores, the stronger the glass.

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template homogenization_crack_onset -o homogenization_crack_onset.yaml
morphogen run homogenization_crack_onset.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_crack_onset.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-poroelastic

```{image} _static/gallery/homogenization_poroelastic.png
:alt: homogenization_poroelastic
:loading: lazy
```

**`homogenization_poroelastic`** — The poroelastic law of a porous solid: drained stiffness, tensor and modulus of Biot, undrained response with water in the pores.

```bash
morphogen template homogenization_poroelastic -o homogenization_poroelastic.yaml
morphogen run homogenization_poroelastic.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_poroelastic.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-hygromorph-bilayer

```{image} _static/gallery/hygromorph_bilayer.png
:alt: hygromorph_bilayer
:loading: lazy
```

**`hygromorph_bilayer`** — A printed hygromorph: a passive layer of PLA under a layer of stripes of a soft polymer that swells, solved as a periodic plate — its curvatures per unit content of moisture, across the stripes 3.7 times those along them.

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template hygromorph_bilayer -o hygromorph_bilayer.yaml
morphogen run hygromorph_bilayer.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/hygromorph_bilayer.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-xfem

```{image} _static/gallery/homogenization_xfem.png
:alt: homogenization_xfem
:loading: lazy
```

**`homogenization_xfem`** — Extended finite elements: a regular grid cut by the level set of the spheres, elastic and thermal properties without a mesher.

```bash
morphogen template homogenization_xfem -o homogenization_xfem.yaml
morphogen run homogenization_xfem.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_xfem.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-homogenization-acoustic-foam

```{image} _static/gallery/homogenization_acoustic_foam.png
:alt: homogenization_acoustic_foam
:loading: lazy
```

**`homogenization_acoustic_foam`** — The flow and the sound in an open-cell foam: Darcy's permeability by a Stokes flow through the pores, and the parameters of its equivalent fluid (tortuosity, characteristic lengths).

```bash
morphogen template homogenization_acoustic_foam -o homogenization_acoustic_foam.yaml
morphogen run homogenization_acoustic_foam.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/homogenization_acoustic_foam.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-perforated-panel

```{image} _static/gallery/perforated_panel.png
:alt: perforated_panel
:loading: lazy
```

**`perforated_panel`** — A micro-perforated panel: holes of 0.4 mm through a steel sheet 0.4 mm thick, 1 % open, solved as a periodic plate — its stiffness, the permeance of its holes (their creeping flow) and their inertance (their potential flow), the parameters of the panel as a layer of an equivalent fluid over a cavity of air.

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template perforated_panel -o perforated_panel.yaml
morphogen run perforated_panel.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/perforated_panel.yaml
:language: yaml
```

</details>
:::

::::

## RVE studies

The size of the representative volume element by the ensemble and window methods.

::::{container} gallery

:::{container} gallery-card
:name: gallery-rve-poisson-fibers

```{image} _static/gallery/rve_poisson_fibers.png
:alt: rve_poisson_fibers
:loading: lazy
```

**`rve_poisson_fibers`** — The variance of the volume fraction and specific surface of Poisson fibres at five sizes (ensemble method).

```bash
morphogen template rve_poisson_fibers -o rve_poisson_fibers.yaml
morphogen run rve_poisson_fibers.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/rve_poisson_fibers.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-rve-poisson-fibers-fe

```{image} _static/gallery/rve_poisson_fibers_fe.png
:alt: rve_poisson_fibers_fe
:loading: lazy
```

**`rve_poisson_fibers_fe`** — The RVE sizes of the elastic and thermal properties of Poisson fibres, KUBC and MBC (finite elements).

*Needs the mesher MMG (extra `mesh`).*

```bash
morphogen template rve_poisson_fibers_fe -o rve_poisson_fibers_fe.yaml
morphogen run rve_poisson_fibers_fe.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/rve_poisson_fibers_fe.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-rve-voronoi-windows

```{image} _static/gallery/rve_voronoi_windows.png
:alt: rve_voronoi_windows
:loading: lazy
```

**`rve_voronoi_windows`** — The window method on one large two-phase Voronoi mosaic.

```bash
morphogen template rve_voronoi_windows -o rve_voronoi_windows.yaml
morphogen run rve_voronoi_windows.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/rve_voronoi_windows.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-rve-cellular-automaton

```{image} _static/gallery/rve_cellular_automaton.png
:alt: rve_cellular_automaton
:loading: lazy
```

**`rve_cellular_automaton`** — The window method on a structure grown by a cellular automaton.

```bash
morphogen template rve_cellular_automaton -o rve_cellular_automaton.yaml
morphogen run rve_cellular_automaton.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/rve_cellular_automaton.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-rve-crystal-plasticity-fft

```{image} _static/gallery/rve_crystal_plasticity_fft.png
:alt: rve_crystal_plasticity_fft
:loading: lazy
```

**`rve_crystal_plasticity_fft`** — The RVE sizes of the elastic and viscoplastic responses of a polycrystal (Yang et al. 2019; FFT).

```bash
morphogen template rve_crystal_plasticity_fft -o rve_crystal_plasticity_fft.yaml
morphogen run rve_crystal_plasticity_fft.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/rve_crystal_plasticity_fft.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-rve-multiphysics

```{image} _static/gallery/rve_multiphysics.png
:alt: rve_multiphysics
:loading: lazy
```

**`rve_multiphysics`** — The RVE sizes of several physics at once: bulk modulus, conductivity, swelling, loss modulus and the stress of a loading path of the same realizations (FFT).

```bash
morphogen template rve_multiphysics -o rve_multiphysics.yaml
morphogen run rve_multiphysics.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/rve_multiphysics.yaml
:language: yaml
```

</details>
:::

::::

## Topology optimization

Periodic cells optimized for their homogenized properties; the images show their designs.

::::{container} gallery

:::{container} gallery-card
:name: gallery-optimize-bulk

```{image} _static/gallery/optimize_bulk.png
:alt: optimize_bulk
:loading: lazy
```

**`optimize_bulk`** — A 3D cell of maximal bulk modulus at 30 % of solid (method of moving asymptotes).

```bash
morphogen template optimize_bulk -o optimize_bulk.yaml
morphogen optimize optimize_bulk.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/optimize_bulk.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-optimize-auxetic

```{image} _static/gallery/optimize_auxetic.png
:alt: optimize_auxetic
:loading: lazy
```

**`optimize_auxetic`** — A planar cell of negative Poisson's ratio, near -0.87 (method of moving asymptotes).

```bash
morphogen template optimize_auxetic -o optimize_auxetic.yaml
morphogen optimize optimize_auxetic.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/optimize_auxetic.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-optimize-auxetic-3d

```{image} _static/gallery/optimize_auxetic_3d.png
:alt: optimize_auxetic_3d
:loading: lazy
```

**`optimize_auxetic_3d`** — A 3D cell of negative Poisson's ratio along its three axes, near -0.14 on 24^3 voxels (method of moving asymptotes).

```bash
morphogen template optimize_auxetic_3d -o optimize_auxetic_3d.yaml
morphogen optimize optimize_auxetic_3d.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/optimize_auxetic_3d.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-optimize-conductivity

```{image} _static/gallery/optimize_conductivity.png
:alt: optimize_conductivity
:loading: lazy
```

**`optimize_conductivity`** — A 3D cell of maximal conductivity at 30 % of solid (hybrid cellular automaton).

```bash
morphogen template optimize_conductivity -o optimize_conductivity.yaml
morphogen optimize optimize_conductivity.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/optimize_conductivity.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-optimize-intensity

```{image} _static/gallery/optimize_intensity.png
:alt: optimize_intensity
:loading: lazy
```

**`optimize_intensity`** — The intensity of a Boolean model of spheres designed for its conductivity along x: a random model trained on four realizations at once and checked on four others; the image shows its first realization.

```bash
morphogen template optimize_intensity -o optimize_intensity.yaml
morphogen optimize optimize_intensity.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/optimize_intensity.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-optimize-fracture

```{image} _static/gallery/optimize_fracture.png
:alt: optimize_fracture
:loading: lazy
```

**`optimize_fracture`** — A planar cell designed for its fracture in random directions, its solid of random strength and toughness (stochastic fracture topology optimization, Berkovich & Buehler 2026), then certified in twelve directions; 2 x 2 cells.

```bash
morphogen template optimize_fracture -o optimize_fracture.yaml
morphogen optimize optimize_fracture.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/optimize_fracture.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-optimize-heat-sink

```{image} _static/gallery/optimize_heat_sink.png
:alt: optimize_heat_sink
:loading: lazy
```

**`optimize_heat_sink`** — A plate heated all over and cooled by the middle of one side (on the left), filled with walls whose thicknesses follow the flux of heat, 27.5 % of material; the run certifies the least compliance of any structure of this volume and solves the plate with its cells drawn, as in the image.

```bash
morphogen template optimize_heat_sink -o optimize_heat_sink.yaml
morphogen optimize optimize_heat_sink.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/optimize_heat_sink.yaml
:language: yaml
```

</details>
:::

::::

## Laser-architectured sheets

Steel sheets architectured by localized laser treatment, their tensile test and the optimization of the laser path (`morphogen laser`); the images show the hardness of the parallel part of the specimen through its thickness (the mean, the upper and the lower layers) and the axes of the tracks.

::::{container} gallery

:::{container} gallery-card
:name: gallery-laser-corrugated

```{image} _static/gallery/laser_corrugated.png
:alt: laser_corrugated
:loading: lazy
```

**`laser_corrugated`** — Corrugated tracks of martensite in an annealed 0.23 C steel by a double-sided laser (Wang 2022), and their amplitude and period optimized for the strength-ductility balance (Bayesian optimization).

```bash
morphogen template laser_corrugated -o laser_corrugated.yaml
morphogen laser laser_corrugated.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/laser_corrugated.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-laser-bending

```{image} _static/gallery/laser_bending.png
:alt: laser_bending
:loading: lazy
```

**`laser_bending`** — A strip hardened on one face by longitudinal tracks in three-point bending: the number of tracks and the power optimized for the load at a deflection of 1 mm within a budget of laser energy.

```bash
morphogen template laser_bending -o laser_bending.yaml
morphogen laser laser_bending.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/laser_bending.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-laser-cells

```{image} _static/gallery/laser_cells.png
:alt: laser_cells
:loading: lazy
```

**`laser_cells`** — The corrugated track of Wang et al. (2023) drawn by a 1 mm spot on cells of 0.5 mm and changed by a cellular automaton (neighbour exchanges tested by finite elements) for the failure strain at a tensile strength of 700 MPa, the martensite brittle; its tracks treated by the laser.

```bash
morphogen template laser_cells -o laser_cells.yaml
morphogen laser laser_cells.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/laser_cells.yaml
:language: yaml
```

</details>
:::

::::

## Parts from CAD files

Parts read from their CAD files (STEP, IGES, BREP, meshes, CATIA and SolidWorks files) and computed with the homogenized behaviour of an architecture (`morphogen structure`); the image shows the macroscopic von Mises stress on the part, or that of each of its grains.

::::{container} gallery

:::{container} gallery-card
:name: gallery-structure-gyroid-beam

```{image} _static/gallery/structure_gyroid_beam.png
:alt: structure_gyroid_beam
:loading: lazy
```

**`structure_gyroid_beam`** — A cantilever beam of 316L steel made of a gyroid sheet at 30 %: its STEP file meshed with 10-node tetrahedra, the effective stiffness of the gyroid computed on its cell, the local stresses of the sheet at the most loaded points against the yield strength of the steel, and the beam filled with the gyroid for printing.

*Needs gmsh (extra `cad`).*

```bash
morphogen template structure_gyroid_beam -o structure_gyroid_beam.yaml
morphogen structure structure_gyroid_beam.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/structure_gyroid_beam.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-structure-polycrystal

```{image} _static/gallery/structure_polycrystal.png
:alt: structure_polycrystal
:loading: lazy
```

**`structure_polycrystal`** — The grains of a plate that turns at 26,000 rpm: 2,700 grains of a nickel alloy drawn in the part, finer near its surface, the stress of each from the strain around it, its orientation and its neighbours, without meshing them; the most loaded ones and the law of the largest.

*Needs gmsh (extra `cad`).*

```bash
morphogen template structure_polycrystal -o structure_polycrystal.yaml
morphogen structure structure_polycrystal.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/structure_polycrystal.yaml
:language: yaml
```

</details>
:::

::::

## Lattice structures of struts

Finite lattice structures built cell by cell, computed as frames of beams whose joints are stiffened, and their radii optimized (`morphogen lattice`); the image shows the struts as the optimization leaves them, their width and colour their radius.

::::{container} gallery

:::{container} gallery-card
:name: gallery-lattice-beam

```{image} _static/gallery/lattice_beam.png
:alt: lattice_beam
:loading: lazy
```

**`lattice_beam`** — A beam of 12 x 2 x 4 hybrid cells of titanium (body-centred struts and the edges of the cubes) in three-point bending: Timoshenko beams whose joints are penalized, the radii optimized cell by cell for the stiffness at the same relative density (method of moving asymptotes), and the effective stiffness of its periodic cell.

```bash
morphogen template lattice_beam -o lattice_beam.yaml
morphogen lattice lattice_beam.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/lattice_beam.yaml
:language: yaml
```

</details>
:::

::::

## Couplings and the whole chain

Transient diffusion in a microstructure, and every step from the model to the figures and videos.

::::{container} gallery

:::{container} gallery-card
:name: gallery-diffusion

```{image} _static/gallery/diffusion.png
:alt: diffusion
:loading: lazy
```

**`diffusion`** — Moisture uptake of a composite of hollow flax-like fibres exposed on two faces.

```bash
morphogen template diffusion -o diffusion.yaml
morphogen run diffusion.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/diffusion.yaml
:language: yaml
```

</details>
:::

:::{container} gallery-card
:name: gallery-workflow

```{image} _static/gallery/workflow.png
:alt: workflow
:loading: lazy
```

**`workflow`** — The whole chain: model, voxels, conforming mesh, homogenization, a loading path, tables, figures and videos.

*Needs the mesher MMG (extra `mesh`), VTK and ffmpeg (extra `video`).*

```bash
morphogen template workflow -o workflow.yaml
morphogen run workflow.yaml
```

<details><summary>Configuration</summary>

```{literalinclude} ../src/morphogen/templates/workflow.yaml
:language: yaml
```

</details>
:::

::::
