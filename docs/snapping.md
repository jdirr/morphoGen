# Soft sheets that snap

A rubber sheet with holes does not press like a spring. Its ligaments buckle together, the
holes close in a pattern, and the force may stop growing, fall, or jump. `morphogen.snapping`
computes such sheets: loaded in stages, followed through the points where their equilibrium turns
back, with the edges of their holes pressing on each other when they close. It then reads
from the path what a test would show: the snaps, the energy that a cycle dissipates, the states that
the sheet can rest in. The theory is in the [theory notes](theory.md), §422 to §425.

The example of this page is the *confined biholar sheet* of Florijn, Coulais and van Hecke (2014,
2016): holes of two sizes in turn, squeezed from the sides, then pressed from above. The squeeze
chooses the response.

![The stress of the sheet against its vertical strain in its four regimes, each with its own scale, and the sheets at the largest strain](_static/snapping/regimes.png)

*Dashed: states that a machine imposing its displacement cannot hold. Arrows: the snaps, down when
the press comes down, up when it goes back.*

## The confined sheet in a few lines

```python
from morphogen.snapping import Biholar, ConfinedBiholar, Rubber

holes = Biholar(pitch=10.0, large=9.5, small=7.5, rows=5, columns=5)  # mm
sheet = ConfinedBiholar(holes, Rubber(0.22, plane="generalized"))  # E in MPa, thick

answer = sheet.compress(squeeze=0.155, to=0.045)  # lateral strain, then the vertical one
answer.regime                   # "iii"
answer.strain, answer.stress    # the curve, folds included
answer.reading.loop             # the energy of a cycle (mJ, for a thickness of 1 mm)
print(answer.reading.report())  # folds, snaps, loop, states of rest
```

The regime is read on the curve: the stress grows (i), falls on a stretch (ii), the path snaps back
(iii), the sheet keeps the pattern of its squeeze (iv). Between (iii) and (iv), a part of the sheet may snap while the
pattern stays: the loop is then small, and `answer.polarization` keeps its sign.

A path takes 5 to 20 s. The same from the command line, for several squeezes, with the curves in a
table:

```bash
morphogen biholar --ligament 0.15 --difference 0.2 \
    --squeeze 0.10 0.14 0.155 0.204 -o curves.csv
```

`--ligament` and `--difference` are the thickness of the ligaments and the difference of the two
diameters, over the pitch. `--decompress` presses first, then squeezes, and releases the press.

**Three states across the thickness.** `Rubber(plane=...)` is `"stress"` for a thin sheet (exactly
incompressible), `"strain"` for a slab held between two walls, and `"generalized"` for a thick slab
whose faces are free.

**Three ways to squeeze.** `hold="arcs"` moves short arcs of the side holes together, as Florijn et
al. compute; `"rods"` presses rigid rods without friction in the side holes; `"glued"` ties the rods
to the edge. `plates="free"` lets the two plates follow the sheet during the squeeze.

## The limits between the regimes

```python
from morphogen.snapping import transitions

limits = transitions(sheet, low=0.10, high=0.165)
limits.falls, limits.turns, limits.strain   # 0.131, 0.147, 0.017
```

For the slab of Florijn et al., 35 mm thick, the tests give 0.143 and 0.163. **The plane models put
the limits 0.014 to 0.025 of squeeze too low**, and keep their distance, their order and their trends
with the holes. The shift is that of the plane: computed in three dimensions, the slab has the
regimes of the tests. `morphogen.validation.confined_biholar` holds the published values, the sheet
with the clamps of the authors (limits at 0.129 and 0.146) and the comparison:

```python
from morphogen.validation.confined_biholar import compare

print(compare().report())   # a few minutes
```

## Holes that close

![The stress with and without the contact of the edges, and the middle of the two sheets at a strain of 35 %](_static/snapping/closed.png)

Pressed by a quarter of its height, the sheet closes its holes, and their edges carry a part of the
load that grows fast. Without contact they would pass through each other. The contact is on by
default. Its skin and stiffness are those of `Touch`:

```python
from morphogen.snapping import Touch

deep = ConfinedBiholar(holes, Rubber(0.22, plane="stress"), touch=Touch(skin=0.05))
state = deep.squeezed(0.10)
path = deep.loading.drive(state, "press", 0.33 * deep.travel, steps=12, jump=True)
deep.sheet.contact_force(path.last.u)   # the force through the edges that touch (N)
deep.sheet.crossings(path.last.u)       # 0: no edge goes through another
```

The contact has no friction, and is that of a hole with itself. A closed hole ends in two creases,
which stay open over four skins from their tips. Each crease closes by small snaps, so that the
steps are short there: allow half a minute per per cent of strain.

## Two orders of loading, two answers

Following a path never leaves the states connected to its start. At a strong squeeze another branch
exists. Pressing first and squeezing afterwards reaches it:

```python
from morphogen.snapping import compare_orders

moves = {"squeeze": sheet.push(0.20), "press": 0.03 * sheet.travel}
orders = compare_orders(sheet.loading, moves)
orders.one        # False: the sheet remembers which came first
released = sheet.decompress(0.20)   # that branch, followed as the press is released
```

## Any sheet, any path

The confined sheet is one use of three pieces that stand alone. A `SoftSheet` takes any mesh of a
sheet with holes, a `Loading` names what moves it, and `read_path` reads the path:

```python
import numpy as np

from morphogen.kirigami.mesh import mesh_sheet
from morphogen.snapping import Control, Loading, Rubber, SoftSheet, read_path

t = 2 * np.pi * np.arange(48) / 48
hole = "X(" + ";".join(f"{4 * np.cos(a):.6f},{2 * np.sin(a):.6f}" for a in t) + ")"
mesh = mesh_sheet(hole, 12.0, 12.0, h_cut=0.5, h_far=1.5)
block = SoftSheet(mesh, Rubber(0.22, plane="stress"))
bottom, top = block.bottom(), block.top()
press = Control.along(block, top, (0, -1))
held = np.concatenate([bottom, block.n + bottom, top])
loading = Loading(block, {"press": press}, fixed=held)

path = loading.follow(loading.start(), "press", within=(-0.1, 2.0), step=0.1)
read_path(path).regime
block.write("block.vtu", path.last.u)      # for ParaView
```

* `drive` moves a control as a machine does. At a fold it stops, or snaps with `jump=True` and records
  the energy released.
* `follow` goes through the folds by the arc length. It checks at each step that the work of the force
  is the change of the energy, and adds states or shortens its steps until it is.
* `relax` lets a state fall to a stable one.

`read_path(path, machine="force")` reads the same path for a dead load instead of an imposed
displacement.

## Holes for a given energy

```python
from morphogen.snapping import design_loop

design = design_loop(0.1, [Biholar.of(0.125, 0.3), Biholar.of(0.15, 0.3)],
                     Rubber(0.22, plane="stress"), bracket=(0.07, 0.20), to=0.08)
design.biholar, design.squeeze   # holes of 10.25 and 7.25 mm, squeezed by 0.131
design.loop, design.error        # 0.1 mJ, changed by 42 % at most
```

The squeeze gives the energy; the holes are those whose loop changes least when the ligaments are
0.05 mm off.

**The energy of a small loop is hard to hold.** For 0.02 mJ per mm of thickness, 0.05 mm of ligament
changes the energy by 84 % at best, among six sheets; for 0.1 mJ/mm, by 42 %. On a real sheet, set the
energy by adjusting the squeeze.

## Solids in three dimensions

An arch or a dome that snaps is followed in the same way by the solids of
[fracture](fracture.md#cohesive-zones-and-cracks) and of contact, with
`control=ArcLengthControl(step=0.1)` ([theory notes](theory.md) §426).

## Limits

* Statics: a snap ends in the state found by going down the energy; the dynamics between the two is
  not computed.
* The rubber is elastic: a real cycle also dissipates by viscosity.
* Buckling out of the plane is not seen: the sheet is thick, or guided.
* Between the regimes (iii) and (iv), parts of the sheet may snap one after the other: the path then
  wanders through many states before it advances, and may stop at its largest number of steps.
* The states of a path keep the symmetry of the mesh as far as the mesh has it. `relax` leaves an
  unstable state along its softest mode.
