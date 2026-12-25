# 137. Hierarchical structures and their homogenization level by level (`models.hierarchy`, `homogenization.hierarchy`)

**The levels.** A hierarchy is a list of levels `0, 1, …, K` from the largest scale to the
smallest (Lakes 1993; Rayneau-Kirkhope, Mao & Farr 2012; Meza et al. 2015). Level 0 is a
realization of its model in the domain; each level `k ≥ 1` is a realization of its model
in a periodic cell `Y_k` (edges `c_k`, in the units of its model), whose units measure
`s_k` units of the level above (its scale: 1 when its parameters are in the units of the
domain). A point `x` of the domain has the phase `p_0(x)` of level 0; where it is the phase
`f_1` that level 1 fills, the point has the local coordinates

    y_1 = R_e (x − o_e) / s_1 + t_e,

`e` the element of level 0 that holds `x` (a sphere or a segment of a union of them, the
grain of a tessellation), `R_e` its rotation (its rows the axes of the cell in the frame
of the level above), `o_e` its reference point (the centre of a sphere, the start of a
segment, the germ of a cell, in the periodic image that holds the point) and `t_e` a
random translation in `Y_1`, and the phase `p_1(y_1)` of level 1, wrapped into `Y_1`; and
so on down the levels. The frames: `global` (`R = I`, `o = 0`, one translation for the
level), `members` (the axis of a segment as the third row of `R_e`, turned about it by a
uniform angle; a uniform rotation in a sphere), `grains` (the rotation `g` of the Bunge
angles of the grain, crystal = `g` sample; the segments of the yarns of a woven textile
are such grains, their third axis along the segment and their first across the width of
the yarn, `o` the start of the segment: fibres along the tows; and the visible leaves of
dead leaves, `o` the centre of the leaf) and `random` (a uniform rotation of `SO(3)`
for each element: the normalized quaternion of four Gaussian variables). The phase 0 of
a level takes the phase `pores` of the hierarchy (0 by default); the phases that the
next level does not fill are kept. In the global frame the cells of a level tile the
periodic box of the level above, `L_{k−1} / (s_k c_k)` integers; in the others each
periodic image of an element carries its frame: the hierarchy is periodic.

A voxel image of edge `h` resolves the levels whose cells, at their scale `S_k = s_1 ⋯
s_k`, span 8 voxels or more, `S_k min(c_k) ≥ 8h`, and those above them: the points of the
phase that a finer level fills keep that phase (its material: the effective law of the
levels below). The function of phase 1 of a hierarchy of two phases whose levels fill
their phase 1 is the largest of the functions of the levels at the local coordinates,
in the units of the domain, `φ(x) = max_k S_k φ_k(y_k)` (each where the levels above hold
the point): the intersection of their phases 1; that of its phase 0, the opposite. In the
other hierarchies a phase may be in several places `j`: the phases of the levels and of the
branches that nothing fills and that take its number. The function `φ_pj` of a place is the
same maximum over the levels down to it, those in the global frame being read beyond what
they fill too. Out of the phase `p` its function is the least of them, `F_p = min_j φ_pj`,
and in it `−min_{q ≠ p} F_q`: `min_j φ_pj` would vanish on the faces between two of its
places that touch, which are no boundary. A level whose model has no point queries is read
on the voxels of an image of its cell: `texture` of them along its longest edge, or as fine as
those of the grid, up to `256³`. So are, on a grid, the functions of the levels that have them
on grids only (superposed tessellations, plates of alloys), interpolated between these voxels;
the exact meshes, which ask them at points, refuse these. Where the phases of the level are known
at points, each point keeps the side of the boundary where its phase is: they are asked at every
point of the grid, 4 s for the plates of a titanium on `128³` voxels, 30 s for transparent dead
leaves. The others follow the interpolated values, on the other side than their image at some of the
voxels along the boundaries: the grains of a `function_tessellation`, 1 to 9 % of the voxels; the
layer around a structure known by its voxels, 1.5 % at most. A plate thinner than two voxels is made
thinner by the surfaces and the cut elements that follow these functions: the closed surface of the
β plates of a titanium in a gyroid holds 15 % less than they do for plates of 1.6 voxels, 27 % for
1.2, 60 % for 0.8 (7, 15 and 34 % without the gyroid).

**Theory.** The levels are independent (each translated at random): the volume fraction
of the phase 1 of a hierarchy whose levels fill their phase 1 is the product `p = Π_k
p_k`, and its specific surface that of the intersection of independent random sets
(Matheron 1975), `S_V = Σ_k (S_V,k / S_k) Π_{j≠k} p_j`, the surfaces of the levels in the
units of the domain. In the frames of the elements the levels are not stationary
together near the boundaries of the elements, and the formulas hold to their share.
Copies of the last level (`generations`, each `r` times smaller, its fraction `p`) make a
pre-fractal: over the scales of the copies, the boxes of edge `ℓ = r^n` that hold solid
number `p^n / ℓ³ = ℓ^(−D)`, its mass dimension `D = 3 − ln p / ln r` — 2.727 for the
Menger sponge (`p = 20/27`, `r = 1/3`), 1.93 for cubic lattices of 18 % in cells five
times smaller.

**Homogenization level by level.** The cell of the last level is voxelized and
homogenized with the materials of its phases (FFT, periodic conditions): its stiffness
`C_K`, its transport tensors `κ_K`, its thermal expansion and its density (the mean of
those of its phases). In the cell of level `K − 1` the phase that level `K` fills takes
that law, turned in each element by its rotation: the elements are the grains of the
solver, the rotations their orientations,

    C_ijkl(x) = R_pi R_qj R_rk R_sl C_K,pqrs,    κ_ij(x) = R_pi R_qj κ_K,pq    (R = R_e),

and so on up to level 0, whose effective law is that of the whole structure: `K + 1`
problems of `n³` voxels in the place of one of `(n / Π s_k)³`. The volume fractions of
the phases of the hierarchy in each cell are those of its own phases, the fraction of
the phase it fills shared as the phases of the level below are. Iterated homogenization
is exact when the scales separate (Bensoussan, Lions & Papanicolaou 1978), each cell
small before the members of the level above: the corrector of the level below is then
uniform over the members it fills. For laminates of laminates it is exact at any scales
whose layers are flat: the iterated formula of lamination (Milton 2002, ch. 9), which
the FFT solver gives on the voxels of layers. Where the scales are close, the levels
interact near the boundaries of the members, and a voxel image of a few levels (`depth`)
measures the error.

**Trees.** The levels of the chain each fill one phase of the level above; `branches`
fill its other phases with other models: a branch is a model in its periodic cell, at
its scale, in its frame, which fills the phase `f` of the level `a` of the chain (not the
phase that level `a + 1` fills), the elements of level `a` turning it as they turn the
next level. A branch may be a hierarchy itself: the tree has any depth and any
breadth — the tows of a fabric made of fibres and its matrix of a porous resin, the
osteons of a bone and its interstitial lamellae. The phases of the model of a level or
of a branch become phases of the hierarchy by its mapping (`maps`, `phases`: by default
its own numbers, its phase 0 that of `pores`): the spheres of a Boolean model in a
branch the voids of the hierarchy, its matrix the resin of the tows. A point of the
phase `f` of level `a` takes the phase of the branch at its local coordinates, resolved
from the depth `a + 1`: the branches that fill phases of the last level are one depth more
than the chain, which a voxel image resolves as it does a level, by the largest of their
cells. The homogenization of level `a` takes the effective law of each
branch (that of its cell; for a branch that is a hierarchy, that of its own levels) as
the material of the phase it fills, turned in each element by the rotation of the
branch: the grains of the solver are then the elements of each phase that a level or a
branch fills, the identity elsewhere.

**Checked** (`tests/test_hierarchy.py`). Layers normal to x whose layers of phase 1 are
layers normal to y: the stiffness and the conductivity of each level, those of Backus'
and Maxwell's averages of the layers below, to `10⁻¹²`, the fractions of the phases of
the hierarchy their products. A single grain whose cell is a laminate: the law of the
grain, that of the laminate turned by the orientation of the grain (`10⁻¹²`), and the
layers alternate along the third axis of the grain's frame and not across it. A lattice
whose struts are laminates along them: the layers alternate along each strut. An octet
truss filled with a gyroid: the volume fraction, the product of theirs (`10⁻¹²`), the voxels
within 3 %; the phases at the periodic images of points the same, in the global frame
and in that of the members; a realization written and read back the same; the function
of phase 1 negative exactly in phase 1, at points and on grids; a level read on the
voxels of its cell (its texture) within 5 % of the voxels of its exact interfaces. An
octet truss whose struts are cubic lattices along them: cubic, softer than the octet
truss of their solid. Trees: layers normal to x whose phase 1 is filled by layers normal
to y and whose phase 0 by layers normal to z (a branch) — the phases at points those of
each, the realization written and read back, and the stiffness and the conductivity
those of the iterated lamination of the two branches (`10⁻¹²`); a branch that is a
hierarchy (layers of layers): the lamination of rank three (`10⁻¹²`); the phases of the
levels renamed (`maps`, `phases`): the laminates of the renamed phases (`10⁻¹²`); a branch
in the last level: the fractions of the phases in an image, those of the levels (`10⁻¹²`).
A tree of layers whose phase 1 is in two places that touch: the function of each phase
negative in it alone, at points and on grids, and within it, to a voxel, no more than the
distance to its boundary and no less than `1/√2` of it (at the corners, the largest of the
distances to their two faces).

**Buckling, level by level** (`homogenization.hierarchy_buckling`). When every level is a
lattice of struts and every level but the first lies along the struts above (the frame
`members`), a strut of level `k` is a column of the lattice of level `k + 1`. Each level
is a periodic frame of Timoshenko beams (the frames of §45), its struts of the moduli of
the lattice inside them along their axis — `E_k = 1 / S₃₃` and `G_k = 1 / S₄₄` of its
effective compliance (the solid for the last level) —: `EA`, `EI` and `GJ` from `E_k` and
`G_k`, the transverse shear `κ G_k A` (`κ = 6/7`). The stiffness passes up, from the last
level to the first. The load passes down: under the macroscopic stress `Σ`, the frame of
level 0 takes the strain `S₀ : Σ`; the stresses of the most compressed and of the most
stretched fibres of its struts, `c₀ = max(−N / A + |M| r / I)` and `t₀ = max(N / A + |M|
r / I)` over the beams and their ends, are the largest uniaxial compression and tension
of the lattice of level 1 along its axis. A lattice under a unit compression along its
axis has fibres `a_k` (compressed) and `b_k` (stretched) — under a unit tension, the
reverse —, so that level `k + 1` carries `c_{k+1} = max(c_k a_k, t_k b_k)` and `t_{k+1} =
max(c_k b_k, t_k a_k)` per unit of `Σ`: a strut in tension stretches the lattice inside
it, whose transverse struts the tension compresses. Level `k` buckles at the factor `λ_k
= min(λ_k⁻ / c_k, λ_k⁺ / t_k)`, `λ_k^∓` the least factors of the linear buckling of its
frame under a unit compression and a unit tension, over the Bloch waves `(n/m) b` of its
cubic cell
(`n ∈ {0, …, m−1}³`; `m = 2` by default: the periodic modes of two cells along each axis,
which hold the alternate modes); the structure buckles at `min_k λ_k`, its weakest level,
and the solid of its last level yields at `σ_y / max(c_K, t_K)` (`yield_stress`): the
structure fails at the least of both. The yield of a stretch-dominated lattice of slender
struts is `ρ σ_y / 3` for the octet truss (Deshpande, Fleck & Ashby 2001), a third again
for each level below.
For stretch-dominated lattices each level knocks the modulus down by a factor of its solid
fraction `ρ_k` and buckles under a stress `∝ E_{k+1} ρ_k` in its struts: the levels of an
optimal hierarchy share the solid fraction `ρ = ∏ ρ_k` and its critical stress scales as
`E ρ^((n+1)/n)` with `n` levels (Lakes 1993) — `ρ²` for one level (Gibson & Ashby's
elastic buckling of stretch-dominated lattices), `ρ^1.5` for two. `optimal_levels` finds
the fractions `ρ_k` of a given `ρ` that maximize `min_k λ_k` (a bounded search over the
logarithm of `ρ₀` for two levels, the simplex of Nelder and Mead beyond). A lattice soft
in shear inside a strut — a cubic lattice, which shears by the bending of its struts, `G
∝ E ρ²` — makes a column that buckles in shear, at Engesser's `P_E / (1 + P_E / κGA)`
(Timoshenko & Gere 1961): the hierarchy pays with lattices stiff in shear at each level.

*Tubes.* The struts of the last level may be tubes of outer radius `R` and wall `t`:
`A = π (R² − r²)`, `I = π (R⁴ − r⁴) / 4`, `r = R − t`, the shear coefficient of Cowper
(1966) for a tube, `6 (1 + m²)² / (7 (1 + m²)² + 20 m²)` at `m = r / R` (`ν = 0`, as the
`6/7` of the solid: 1/2 for a thin tube), the outer fibre at `R`. For the same solid a
wider tube of thinner wall resists the buckling of the strut better, until its wall
buckles locally, as a cylindrical shell under axial compression, at `σ_s = k E t / (R_m
√(3 (1 − ν²)))`, `R_m = R − t/2` (Timoshenko & Gere 1961; `k = 1` the classical value of
Lorenz, Timoshenko and Southwell; real thin shells, imperfect, buckle at a fraction `k`
of it, `knockdown`): the structure fails at `σ_s / c_K` too, `c_K` the most compressed
fibre of its last level. With the ratio `w = t / R` free as well (`tubes=True` in `optimal_levels`),
the struts and the walls of an optimal lattice buckle together: for thin tubes of a
level of solid fraction `ρ_K ∝ R t ∝ R² w`, the Euler stress of the struts `∝ E R² ∝ E
ρ_K / w` and the stress of the walls `∝ E w`, so that `w ∝ ρ_K^(1/2)` and a lattice of
tubes scales as `E ρ^(3/2)` — as two levels of solid struts —, and `n` levels whose last
are tubes as `E ρ^((n+2)/(n+1))`: the tubes are worth a level (Rayneau-Kirkhope, Mao &
Farr 2012).

**Checked** (`tests/test_hierarchy_buckling.py`). One level: the linear buckling of its
frame under the strain of the stress (`10⁻¹⁰`). Two levels: the struts of the first of
the moduli of the lattice of the second, its factor that of its frame of such struts,
that of the second its critical stress over the fibre stress of the first (`10⁻¹⁰`); the
fibre stress without the moments the axial stress. The columns of a cubic lattice under a
compression along them buckle in alternate cells at Euler's load of a pinned column of
the length of the cell (0.5 %), at Engesser's with the shear of Timoshenko's beams, four
times below the periodic mode of one cell. Optimal octet trusses: the exponent 2.000 for
one level, 1.47 for two (`ρ` from 2.5 × 10⁻⁴ to 10⁻³, the struts of finite slenderness;
1.5 asymptotically), both levels buckling together; five times the critical stress of
one level at 10⁻³. The yield of an octet truss of slender struts, `ρ σ_y / 3` (0.3 %);
under a tension along z, its struts in the plane xy buckle, and the lattice inside its
stretched struts first. The levels of a model `hierarchy` of lattices and of its
realization. Tubes: the columns of a cubic lattice of tubes at Euler's load of their
inertia (0.05 %), at Engesser's with Cowper's coefficient of a tube (0.3 %); the local
buckling of their walls under the stress of the struts along z over their area
(`10⁻¹⁰`), first for thin walls; their solid fraction (`10⁻¹²`). Optimal octet trusses of
tubes, their struts and their walls buckling together (`10⁻³`): the exponents 1.493 for
one level and 1.335 for two (`ρ` from 2.5 × 10⁻⁴ to 10⁻³, without the moments at the
nodes: 3/2 and 4/3 asymptotically; with them, 1.47 and 1.28 at these fractions, the
moments a correction of the order of the slenderness of the struts, `∝ ρ^(1/6)` for two
levels); fifty times the critical stress of solid struts at 10⁻³.
