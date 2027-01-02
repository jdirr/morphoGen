# The library of materials

The phases of a microstructure are made of materials: an epoxy and the glass of its
fibres, a ferritic steel and its cementite, a titanium alloy and its pores. morphoGen has
a library of these constituent materials (`morphogen.library`): metals and alloys, single
crystals and the minerals of rocks and shells, rocks, ceramics and glasses, polymers and
elastomers, fibres, biological tissues and woods, and fluids, each with its properties and
the references they come from. A phase takes a material of the library by its name, in
Python, in configuration files, on the command line and in the graphical interface, and its
properties are then those of every computation: the elastic constants (isotropic, of a
crystal in its axes, of a fibre about its axis, or orthotropic in the axes of a bone or a
wood), the density, the
thermal conductivity and expansion, the electrical conductivity, the permittivity and the
permeability, the refractive index — and, on request, a behaviour of its own.

The values of the library are representative values to start a study from: typical values
of a grade, minimum values of a standard, or the measures of a paper, at room temperature
(each material says which). Those of the material of a study, of its grade, state and
temperature, should replace them where they matter: a phase may take a material of the
library and replace some of its values, and a user may add files of materials of their own.

## What it holds

| Category | Materials | Names |
|---|---|---|
| metal | 19 | `aluminium`, `aluminium_2024_t3`, `aluminium_6061_t6`, `aluminium_7075_t6`, `copper`, `gold`, `inconel_718`, `iron`, `magnesium`, `magnesium_az31b`, `nickel`, `niobium`, `silver`, `stainless_304`, `stainless_316l`, `steel_s235`, `steel_s355`, `titanium_ti6al4v`, `tungsten` |
| crystal | 23 | `aluminium_crystal`, `aragonite_crystal`, `calcite_crystal`, `cobalt_crystal`, `copper_crystal`, `corundum_crystal`, `diamond`, `gold_crystal`, `halite_crystal`, `hydroxyapatite_crystal`, `ice_crystal`, `iron_crystal`, `magnesium_crystal`, `nickel_crystal`, `niobium_crystal`, `olivine_crystal`, `periclase_crystal`, `quartz_crystal`, `silicon_crystal`, `silver_crystal`, `titanium_crystal`, `tungsten_crystal`, `zirconium_crystal` |
| ceramic | 3 | `alumina`, `silicon_carbide`, `zirconia_3y` |
| glass | 3 | `borosilicate_glass`, `fused_silica`, `soda_lime_glass` |
| rock | 5 | `basalt`, `granite`, `limestone`, `marble`, `sandstone` |
| polymer | 10 | `abs`, `epoxy`, `epoxy_3501_6`, `pla`, `pmma`, `polycarbonate`, `polyethylene_hd`, `polypropylene`, `polystyrene`, `ptfe` |
| elastomer | 2 | `natural_rubber`, `pdms_sylgard_184` |
| fibre | 7 | `carbon_as4`, `carbon_t300`, `carbon_t700s`, `e_glass`, `s2_glass`, `silkworm_silk`, `spider_dragline_silk` |
| biological | 6 | `cortical_bone`, `dentin`, `enamel`, `mycelium_hemp`, `nacre`, `trabecular_bone_tissue` |
| wood | 2 | `douglas_fir`, `sitka_spruce` |
| fluid | 2 | `air`, `water` |

The metals are polycrystals without texture, isotropic. The single crystals give their
elastic constants in their own axes (cubic `C11, C12, C44`; hexagonal `C11, C12, C13,
C33, C44`, the axis c along the axis 3; trigonal `C11, C12, C13, C14, C33, C44`, the axis
c along the axis 3 and a diad along the axis 1; orthorhombic `C11, C12, C13, C22, C23,
C33, C44, C55, C66` in the axes of the crystal): the grains of a polycrystal turn them by
their orientations. Among them are the minerals of rocks and shells — quartz and calcite
(trigonal), aragonite and olivine (orthorhombic), corundum, periclase and halite — whose
Hill averages are the moduli of their aggregates without texture. The rocks are isotropic,
typical values of their class (a granite, a basalt, a sandstone, a limestone, a marble):
a rock varies by a factor of two or more with its porosity, cracks, saturation and
weathering, and its note gives the ranges. Cortical bone is orthotropic in its radial (1),
circumferential (2) and longitudinal (3) axes, from the technical constants measured by
Ashman et al.; the woods are orthotropic in their radial (1), tangential (2) and
longitudinal (3) axes, at 12 % moisture (the Wood Handbook); the tissues of trabecular
bone, dentin, enamel and nacre are isotropic, and the silks are fibres. A light composite of hemp
shives bound by mycelium is there too, its modulus deduced from a comparison in its source. The carbon fibres
are transversely isotropic about their axis, the axis 3 of their material, which the tows
of woven textiles turn along their paths (and the aligned fibres of a unidirectional tow
keep along its axis). The fluids carry no stress: their materials hold their transport
coefficients, and air gives the acoustics of porous media its fluid. The names are found in
any case, with spaces or hyphens for the underscores, and by their aliases
(`Aluminum 6061-T6`, `ti64`, `t300`, `hdpe`, `pyrex`, `quartz`, `sapphire`...).

Each material holds the values that its sources give, among these, in SI units (the
permittivity and the permeability relative to the vacuum):

| Value | What it is |
|---|---|
| `young`, `poisson` (or `bulk`, `shear`); `cubic`, `hexagonal`, `trigonal`, `orthorhombic`, `transversely_isotropic`, `orthotropic`, `stiffness` | the elastic constants |
| `density` | the density |
| `conductivity`, `expansion`, `specific_heat` | the thermal conductivity, the coefficient of linear thermal expansion, the specific heat |
| `electrical_conductivity`, `permittivity`, `permeability`, `refractive_index` | the electrical conductivity, the relative permittivity and permeability, the refractive index `n` or `(n, k)` |
| `yield_strength`, `tensile_strength`, `compressive_strength`, `flexural_strength`, `elongation` | the strengths and the elongation at break |
| `toughness`, `fracture_energy` | the fracture toughness `K_IC`, the critical energy release rate `G_c` |
| `melting_point`, `glass_transition` | the temperatures of melting (the solidus of alloys) and of glass transition |
| `viscosity`, `sound_speed`, `heat_ratio`, `prandtl`, `pressure` | the fluids: their viscosity, speed of sound, ratio of the specific heats, Prandtl number, pressure |

and derives others: the isotropic moduli of a crystal or of an orthotropic material (the
Hill average over uniform orientations: for a crystal, its polycrystal without texture) and
of a fibre (its Young's modulus and Poisson's ratio along its axis), the volumetric heat
capacity `rho c_p`, the thermal
diffusivity `k / (rho c_p)`, and the fracture energy of the toughness in plane strain,
`G_c = K_IC^2 (1 - nu^2) / E`. The [theory notes](theory.md#126-the-library-of-materials-its-units-and-the-checks-of-its-values-library)
check the values against each other: the single crystals against the polycrystals of the
same metals, the fibres against their engineering constants, the crystals of lower symmetry
against their symmetry, cortical bone against the stiffness measured, the woods against
their engineering constants, the fluids against the gas of the acoustics.

## In Python

```python
import morphogen as mg
from morphogen import library

epoxy = library.entry("epoxy")  # its values, sources and note
print(epoxy.value("young", "GPa"), epoxy.value("expansion"), epoxy.sources)
# 3.35 5.8e-05 ('soden_1998', 'typical')

materials = {
    0: library.material("epoxy", "GPa"),  # Material, moduli in GPa
    1: library.material("e_glass", "GPa"),
}
micro = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3).generate(
    mg.Domain.cube(6.0, periodic=True), seed=1
)
out = mg.homogenization.homogenize(
    micro.voxelize(shape=24), materials, properties=["bulk_modulus", "conductivity"]
)
print(out["bulk_modulus.periodic"].value, out["conductivity.periodic"].value)
# 6.1 (GPa) 0.38 (W/(m K))
```

`library.material(name, units, behaviour=..., isotropic=..., **changes)` gives the
`Material` of a phase: `changes` replace values of the library in the same units
(`library.material("epoxy", "GPa", young=3.0)`; `young` and `poisson` in place of the
constants of a crystal), `behaviour` adds one of its behaviours (the Ogden law of the
natural rubber of Treloar: `library.material("natural_rubber", "MPa",
behaviour="hyperelasticity")`), `isotropic=True` makes a crystal the polycrystal of its
Hill average. The other modules take them too: the tows of a woven textile from a fibre and
a matrix of the library (`model.tow_material("carbon_as4", "epoxy_3501_6", units="GPa")`),
explicit dynamics in the consistent system of its run (`dynamics.explicit_materials({1:
"aluminium_6061_t6"})`: Mg mm s by default, the moduli in MPa and the densities in
Mg/mm³; the files of `morphogen radioss export --materials` name them likewise), the
acoustics of porous media its air (`library.entry("air").fluid()`).
`library.names(category)`, `library.search(text, category=..., has=...)` and
the entries' `value`, `rows` and `config` read the library; `default_library().table(...)`
puts its materials side by side and `default_library().ashby(path, x, y)` draws them on an
Ashby chart, a family per category.

## In configuration files

A phase names a material of the library, or a mapping of `library` (its name) with values
of its own, `behaviour` or `isotropic`; `units` says in which units the library gives its
values, and `libraries` adds files of materials of one's own (relative to the
configuration):

```yaml
homogenization:
  materials:
    units: GPa                                  # the moduli in GPa, the rest in SI units
    libraries: [my_materials.yaml]              # optional: materials of one's own
    0: epoxy                                    # the epoxy of the library
    1: {library: e_glass, young: 72.0}          # E-glass, its modulus replaced (GPa)
    2: {library: copper_crystal}                # a crystal, turned by its grains
    3: {unidirectional: {fibre: carbon_as4, matrix: epoxy_3501_6, fibre_fraction: 0.6}}
    4: void
```

When the phases mix values of the library with values written by hand (a phase of its own
values, or values that replace the library's), the units must be given: the library cannot
know those of the hand-written values, and a run that mixes GPa and pascals would compute
nonsense. The run records the materials of the library it took, their units and the values
they gave, in its manifest (`run.json`, `library`), so that a later version of the library
cannot change them silently. The units of the materials are also the default units of the
moduli and densities of the sound of panels (`homogenization.sound`).

## Units

morphoGen imposes no units: a study chooses its own and gives every value in them. The
library keeps its values in SI units and gives them in the units of the study, chosen
kind by kind (`morphogen.library.Units`):

| `units` | The values given |
|---|---|
| `SI` (the default) | Pa, kg/m³, W/(m K), 1/K, J/(kg K), S/m, the relative permittivity and permeability |
| `GPa` | the moduli and stresses in GPa, the rest in SI units (as the templates of morphoGen write them) |
| `MPa mm` | the stresses in MPa and the lengths in mm: the toughnesses in MPa mm^1/2, the fracture energies in MPa mm (N/mm), as the phase field of fracture takes them with a morphology in mm |
| `{stress: MPa, density: g/cm^3, permittivity: F/m}` | a unit for each kind named, the others in SI units; a unit may be the SI value of the unit (`{conductivity: 1.0e3}`: W/(mm K), a thousand W/(m K)) |

The kinds that are products of others follow them: the toughness is a stress times the
square root of a length, the fracture energy a stress times a length, the viscosity a
stress times a time, the diffusivity a squared length per time. The permittivity and the
permeability are given relative to the vacuum (the dielectric and magnetic problems and the
photonic bands take them so) unless the units ask for the absolute ones (`F/m`, `H/m`: the
coupled piezoelectric problems in SI units).

## On the command line

```bash
morphogen materials                                   # the table of the library
morphogen materials --category polymer --units GPa    # one category, the moduli in GPa
morphogen materials alumina carbon_t300               # their values, sources and notes
morphogen materials epoxy e_glass --config --units GPa  # a block 'materials' to paste
morphogen materials --chart library.png --x density --y young
morphogen homogenize spheres.vti --material 0=epoxy 1=e_glass --units GPa
morphogen homogenize spheres.vti --material 0=epoxy,young:3.0 1=e_glass --units GPa
```

The commands that take `--material` take the name of a material of the library
(`PHASE=NAME`), one with values of its own (`PHASE=NAME,key:value`), `--units` and
`--material-library FILE` (files of materials of one's own).

## In the interface

The tab *Materials* lists the materials of the library with their values side by side and
on an Ashby chart (*Library of materials*), and gives the values, the sources and the
configuration of one of them (*A material of the library*). The editors of the materials of
the phases, in the other tabs, give a phase a material of the library by its name: its
moduli in GPa (those typed for the other phases are then in GPa) and its other values in SI
units, which the tools take — the tool *Linear tensors* the expansions and conductivities of
the phases, the tool *Plate stiffness* their densities, conductivities and expansions, when
their fields leave them blank. An editor whose moduli are in another unit says it beside its
name, and gives the moduli of the library in it: those of *Explicit dynamics* are in MPa
(the system Mg mm s), its densities those of the library. The editors offer the materials of isotropic elasticity; the
crystals and the fibres come from configurations and from Python.

## Materials of one's own

A file of materials (YAML or JSON) has the form of those of morphoGen
(`morphogen/library/data/*.yaml`): a mapping of its `materials` and of the `sources` they
cite. Each value is a number in SI units or a string of the number and its unit:

```yaml
materials:
  my_resin:
    title: my resin, cured 2 h at 120 °C
    category: polymer
    temperature: 23 °C
    young: 2.9 GPa
    poisson: 0.36
    density: 1.15 g/cm^3
    conductivity: 0.21 W/(m K)
    expansion: 62 ppm/K
    plasticity: {yield: 60 MPa, isotropic: [{Q: 20 MPa, b: 50}]}
    sources: [lab_2026]
    note: tensile tests at 1e-3 /s, three specimens
sources:
  lab_2026: The measures of our laboratory, report 2026-17.
```

Its materials are added by `default_library().extended(path)`, by the `libraries` of a
configuration, by `--material-library` on the command line, or for every study by the
environment variable `MORPHOGEN_LIBRARY` (files and folders, separated as the paths of the
system are); they replace those of morphoGen of the same names. The library refuses the
keys it does not know (and suggests the right ones), the sources it cannot find, the values
of the wrong sign, and the tensors of the wrong symmetry. A material of isotropic elasticity
may give a `plasticity` (von Mises: `yield`, `hardening`, `isotropic`, `kinematic`) and a
`hyperelasticity` (any law of the [behaviours](behaviours.md)), their stresses converted to
the units of the study.

## The materials of the library

`morphogen materials NAME` (or the tool *A material of the library*) gives every value of a
material, what it is and where it comes from; the sources of the library are those of
`morphogen/library/data/sources.yaml`: the handbooks of the elements and of the alloys (CRC,
ASM, Kaye and Laby), the standards of steels and glasses (EN 10025, EN 1993, EN 572, ASTM
A240), the measures of the elastic constants of single crystals (Simmons and Wang, and the
papers of each crystal), the evaluations of ceramics of Munro, the constituents of the
World-Wide Failure Exercise (Soden, Hinton and Kaddour), the data of producers (fibres,
glasses, silicone) and of IAPWS (water), the measures of the elastic constants of minerals
(Bechmann and Ogi et al. for quartz, Chen et al. for calcite, Liu et al. for aragonite,
Abramson et al. for olivine, Wachtman et al. for corundum, Spetzler for periclase), of bone,
teeth, nacre and silks (Ashman et al., Reilly and Burstein, Bayraktar et al., Kinney et al.,
Habelitz et al., Jackson et al., Gosline et al.), and the Wood Handbook of the Forest
Products Laboratory; the polymers and the rocks are typical values of their class, which
the material of a study should replace.
