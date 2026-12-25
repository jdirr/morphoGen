# 341. Stacking sequences by integer programming (`laminates.optimize`)

The genetic algorithm of §230 finds good stacks and proves none of them. Haftka & Walsh
(1992; its report, Haftka & Walsh 1991) wrote the buckling load of a stacking sequence as an
integer linear program in binary variables of its plies, and Nagendra, Haftka & Gürdal
(1992) added constraints on its strains. `milp_laminate` solves the designs of §230 so, to
a proven optimum, by the branch and bound of HiGHS (scipy's `milp`; Huangfu & Hall 2018);
the strains of Nagendra et al. are not among its constraints (see *Against the papers*
below).

**The stack as a path.** The empty genes drop out and the plies close up towards the outer
face (§230), so the innermost ply of a symmetric stack lies on its mid-plane, and the height
of a ply above the mid-plane is the thickness of the plies inward of it. A symmetric stack
is then a path from the mid-plane outwards: the binary `x[u, j]` lays the allele `j` (an
option at one of its angles; a pair `±θ`, two plies) from the height `u` to `u + L_j`, the
flow is conserved at every height, the path starts at 0, and it holds at most `slots`
alleles. The heights are counted in plies, or, where the bending stiffness counts and the
plies differ in thickness, in the largest thickness `τ` of which all are multiples
(0.025 mm for T700S/epoxy and E-glass/MY750, of 0.15 and 0.125 mm). Every ply lies at a
known height, and

$$A = 2\sum_{u,j} x_{u,j} \sum_r \bar Q_{jr}\, t_j,\qquad
D = \frac{2\tau^3}{3} \sum_{u,j} x_{u,j}
\sum_r \bar Q_{jr}\left[(u_{jr} + m_j)^3 - u_{jr}^3\right]$$

are linear in `x` (`u_jr` the height of the `r`-th ply of the allele laid from `u`, `m_j`
its thickness in `τ`), as are the mass, the thickness, the cost and the numbers of plies and
of alleles: one program holds every number of plies. An unsymmetric stack is laid from its
lower face. Its mid-plane lies at half its thickness `H`, so its `D` is linear in `x` only
for a given `H`: the program holds one path for each total thickness, its `D` about `H/2`,
and takes one of them. Where `D` does not count (no buckling, no bending stiffness), one
path, in plies, serves every stack.

**Buckling.** Whitney's load factor (§230) is the least of `K_mn(D)/L_mn` over the modes
with `L_mn = −(Nx α² + Ny β²) > 0`. The largest load factor is the largest `t` with
`t L_mn ≤ K_mn` for every mode of every load case, and a load factor of at least `λ0` is
`K_mn ≥ λ0 L_mn`. `D11`, `D22` and `D12 + 2 D66` are columns of the program, each defined by
a row, so that the row of a mode holds four terms at most. The program starts with the 64
modes `m, n ≤ 8` of each load case (where none of them loads the panel, with the critical
mode of an isotropic plate). The rows of some of the modes make a relaxation: the load
factor of a stack is at most the least of its rows, so no stack that every mode allows is
cut off, and the optimum of the program is at least the best of every mode. Each optimum
is evaluated with the load factor of every mode (§230), and its critical mode checked
against the rows. Where they lack it and it counts, its row is added and the program
solved again, the stack not cut off: with the buckling objective, the critical mode of the
load case of least load factor; under a load factor of at least `λ0`, those of the load
cases below `λ0`. An optimum whose critical modes are among the rows has its own load
factor in the program, that of every mode, so it is the optimum. A mode is added once and
the stacks have finitely many critical modes: none is added on the panels of the papers
below, three on the long panel after them.

**The rules.** Each rule of §230 is a set of rows:
- the balance: `A16 = A26 = 0`;
- at most `M` plies of one kind (an option at an angle) in a row: `Σ_(q=0..M) σ_k(u + q m_k)
  ≤ M` at every height `u`, `σ_k(u)` the ply of kind `k` laid from `u`; across the
  mid-plane, where the innermost plies double, `Σ_(q<p) σ_k(q m_k) + Σ_(q<M+1−p) σ_k(q m_k)
  ≤ M`;
- the shares: `n_θ ≥ s_θ n`, `n` the plies that are not isotropic in their plane;
- the outer angles: an allele whose outer ply may not lie on the face has another laid on
  it;
- the positions: at every height, the allele laid on another is not of a later class in the
  order outer, any, inner (from the face inwards);
- the numbers of plies.

**What is not linear.** The strength of the load cases (at the first or the last ply
failure), the moduli of the membrane and the buckling of `buckling="ritz"` are not linear in
`x`. Each optimum of the program is evaluated as in §230; one that fails is cut off and the
program solved again. The stacks of the program hold every stack that meets all the
constraints, and each optimum is the best of those left, so the first stack that passes is
the optimum. A cut removes the sequence of plies, `Σ_i σ_(k_i)(u_i) − Σ_j x[H, j] ≤ n − 1`
over its `n` plies (a stack that goes on beyond its height `H` is another stack). Where the
failure does not depend on the order of the plies (the strength at the first failure of a
symmetric stack under resultants alone, or of a stack held flat; the moduli of the
membrane of a symmetric stack; the balance, the shares and the numbers of plies), and
misses by more than 10⁻⁹, the cut removes every stack of the same numbers of plies of each
kind: `Σ_k w[k, n_k] ≤ K − 1`, the binaries `w[k, c]` telling the count of each of the `K`
kinds (`Σ_c w[k, c] = 1`, `Σ_c c w[k, c] = n_k`). An objective that is not linear (a
function, the strength, the buckling of `"ritz"`) takes every stack that meets the linear
rules in turn, the best kept, until none is left (Ritz's buckling in the order of Whitney's
load factor). The loop stops after `cuts` cuts (500).

**The report** (`MILPReport`) gives the status (`optimal`, `infeasible`, `cut limit`,
`time limit`, or `failed` where HiGHS gives no answer), the bound (the dual bound of the
last program: no stack that meets the constraints does better), the gap between them, and
the numbers of programs, cuts, nodes and modes added. The programs are solved to a relative
gap of 10⁻⁹. The tolerances of HiGHS are absolute (10⁻⁶), so each row of quantities that have
a unit is divided by its largest coefficient, `D11`, `D22` and `D12 + 2 D66` are counted in
thousandths of the largest that one allele gives, and `t` in the load factor of an isotropic
plate of that stiffness: the program does not depend on the units.

**Results.** The stack of §230, 24 plies of 0°, 90° or ±45° in six slots, all ±45° at 3.14
times the load, is proven in one program at the root of its tree (49 columns), one stack
evaluated; the enumeration evaluates 1092 stacks, the algorithm 398. Under `Nx = −1000`,
`Ny = −250` kN/m, balanced, at most four plies of one angle in a row, a tenth of them at 0°
and at 90°, ±45° on the faces:
- 64 plies of stacks of two, 0₂, ±45° and 90₂ (3¹⁶ stacks of 16 slots), on 0.508 × 0.127 m:
  proven in 17 nodes (0.05 s), a load factor of 8.640, 0.053 % above the best of the
  algorithm (2109 stacks, seed 0);
- 32 plies of 0°, 45°, −45° and 90° (4¹⁶ stacks), a tenth at ±45° too, on 0.508 × 0.254 m:
  proven in 2305 nodes (0.7 s), 0.021 % above the algorithm.

Single plies at `+θ` and `−θ` have the same `D11`, `D22`, `D12` and `D66`, which Whitney's
load factor reads: only the rules tell them apart, many stacks share the value of the
optimum, and the tree grows quickly, 55, 2305 and 11 476 nodes for 24, 32 and 40 plies.
Stacks of two take 0, 17 and 100 nodes for 48, 64 and 80 plies.

The lightest symmetric stack of glass and carbon at 0° and 90° in five slots that carries
`(300, 100)` kN/m times 1.5 at its first ply failure, `[0/0/90/90/0/0]` of carbon, takes 12
programs, 11 sets of plies cut off (the enumeration evaluates 1364 stacks). At the last ply
failure the plies are discounted one at a time, the stack turns unsymmetric, and each stack
is cut off alone. Unsymmetric, at the first failure, the same design takes 309 programs
(35 s, against 0.7 s for the enumeration): where a failure depends on the order of the
plies, the loop costs a program for each lighter stack that fails. With the foam core of
the page of laminates (its section 3: carbon, glass and an inner foam, 12 slots, `τ` = 0.025 mm,
the foam 400 of them), the lightest stacks hold two carbon plies on each face of the foam,
3.35 kg/m²: 0/0, 0/90 or 90/0 from the face, one of which is proven in one to three
programs, those of ±45° and 90/90, as light but too weak, being cut off if they come first.

**Against the papers.** The values below are those of the report of Haftka & Walsh (1991,
NASA TM-104033, also AIAA Paper 91-0970; the paper of 1992 bears its title) and of Nagendra
et al. (1992). Both take a graphite-epoxy of `E1` = 18.5·10⁶ psi, `E2` = 1.89·10⁶ psi,
`G12` = 0.93·10⁶ psi, `ν12` = 0.3 and plies of 0.005 in, and the tests keep their units
(psi, in, lb/in; the load factor has none). The formulation is theirs but for two points,
the ties and the strains:
- *The variables.* Haftka & Walsh number the plies of the half stack from the mid-plane
  outwards and give each four binaries, `o_i`, `n_i`, `f_i^p`, `f_i^m` (a 0°, 90°, 45° or
  −45° ply; their Eqs. 11–12); Nagendra et al. give each stack of two plies (0₂, ±45°, 90₂)
  three, `o_j`, `n_j`, `f_j` (their Eq. 12). With plies of one thickness, `x[u, j]` is the
  binary of the ply `u + 1` at the angle `j`, and a stack of two plies is an allele of two
  plies: the path lays one allele at each height it reaches, as their binaries of a ply sum
  to one, and its free end leaves their outer plies empty, none inward of a full one (the
  last row of Haftka & Walsh's Eq. 13).
- *The buckling* is their Eq. 1, `D` the same through the integrals `V0`, `V1` and `V3`
  (Haftka & Walsh, Eqs. 2–5 and 11; Nagendra et al., Eqs. 2–3); the largest load factor is
  their Eq. 12, the fewest plies under a load factor of 1 their Eq. 13. They search the
  half-waves up to `m_f` and `n_f`, not given. The program starts with `m, n ≤ 8`, which
  holds the critical mode of every stack of their panels (`a/b` = 2 and 4: at most 7
  half-waves along `a`, one across), so it adds no mode and their programs are those of
  the 64 modes. Longer panels of 90° plies need more: under `Nx` alone, the 64 modes
  overrate an all-90° stack by 1.4 %, 11 % and 51 % at `a/b` = 5, 6 and 8 (§230), and a
  transverse tension raises the number of half-waves. There the program adds the critical
  modes that its optima lack (*Long panels* below).
- *The balance* is `Σ(f^p − f^m) = 0` there, `A16 = A26 = 0` here: the same for plies of
  one material. *The contiguity*: Haftka & Walsh bound one window, `n4 + … + n8 ≤ 4` (the
  second of their two Eqs. 14), on the one stack that broke the rule; Nagendra et al. every
  window of three stacks, `n3 + n4 + n5 ≤ 2` (their Eq. 16), and the two stacks at the
  mid-plane, `n1 + n2 ≤ 1` (Eq. 17). The
  rows above are those of Nagendra et al. counted in plies, at every height and for every
  kind; they imply the one window of Haftka & Walsh, whose optimum meets them all.
- *The ties.* Haftka & Walsh take `0.001 λ` off the number of plies (their p. 3), so that
  among the thinnest stacks the one of largest load factor wins; `milp_laminate` returns
  one of the thinnest stacks, and theirs is a second program, the largest load factor at
  that number of plies.
- *The strains.* Nagendra et al. maximize the load factor of failure, `λc ≤ λ_mn` and
  `λc ε_i ≤ ε_i^u / f` (their Eqs. 12–13): the strains of the plies at `λ = 1` (their
  Eqs. 5–6, from `A11`, `A12`, `A22`), the limits `ε1^u` = 0.008, `ε2^u` = 0.029 and
  `γ12^u` = 0.015, the safety factor `f` not given (1.5 by their Table 1, whose strains
  along the 0° fibres stop at 0.00533 = 0.008/1.5). The product with `λc` is
  linearized about the design before (`λ0`, their Eqs. 14–15), the strains by a Taylor
  series in `A11`, `A12`, `A22` (Eqs. 9–11), and the programs repeated within move limits on
  `A_ij` (Eq. 18). `milp_laminate` has neither strain limits (the strength of its load
  cases is that of the failure criteria of the plies) nor an objective of failure, the
  least of the buckling and the strength: open. The strains of a symmetric stack under
  resultants depend only on its numbers of plies of each angle, so the exact optimum of
  Nagendra et al. is the best composition, each taken once in the order of its strain
  factor `λs` (the limits over the strains of the plies present, in their axes), the
  largest buckling load `λb` of its stacks proven by a program whose shares fix the
  composition, `λc = min(λb, λs)`, until no `λs` is above the best `λc` (in the tests, 23
  to 55 programs, 0.5 to 1.3 s).
- *Their numbers.* Haftka & Walsh print load factors with two decimals, which the stacks
  they print bear within 0.01 (within 1.6·10⁻⁴ for the loads of 31 to 154 of their Figs. 2
  to 4); Nagendra et al. print seven digits, which their stacks bear within 6·10⁻⁶
  (16 120.55 against 16 120.46: the last digits are not reproduced, as by the constants or
  the precision of their solver). One load factor of Haftka & Walsh's Fig. 5 and the
  strains of four rows of Nagendra et al.'s Table 1 are not those of the stacks printed
  (below).

Haftka & Walsh, the plate of 20 × 10 in:
- 16 plies of 0°, ±45° or 90°, `Nx` = 1 lb/in (their Fig. 2): the twelve stacks printed
  for `Ny/Nx` from 0.125 to 2.45, from all ±45° (154.06) to all 90° (31.06), are optima of
  the program (each in 0.01 to 0.2 s), unique but for the signs of the ±45° plies, which
  Whitney's load factor does not see. Two patterns of angles tie at 0.24 and 0.5, where
  their 90° plies lie at heights of equal sums of `k³ − (k−1)³` (7 + 91 = 37 + 61, so the
  same `D`), and at 2.45, where the mode `(2, 1)` of `α = β` reads `D11 + D22` alone, the
  innermost ply at 0° or 90° alike;
- at `Ny/Nx` = 2 (Figs. 3 and 4): no more than four plies in a row, (90₄/45/90₂/−45)s
  (36.59); `A11` at least half that of 16 plies at 0° (their first Eq. 14, linear in the
  plies by their appendix), (90₄/0₄)s (33.77); both,
  (90₃/0₂/90/0₂)s (31.36): the stacks printed. Unbalanced, the optimum has three ±45° and
  five 90° plies a half and gains 0.00995 %, the paper's "less than one hundredth of one
  percent";
- the fewest plies under `Nx` = 30 lb/in and `Ny` from 0 to 75 lb/in (Fig. 5): 10, 10, 12,
  12, 14, 14, 16 and 16 plies, as printed, and the stacks printed of largest load factor at
  those numbers. The load factor printed for `Ny` = 45 lb/in, 1.02, is not that of the
  stack printed, (90₃/45/90/−45/90)s, which bears 1.033 by their Eq. 1, but that of
  (90₃/±45/90₂)s (1.021), another stack of 14 plies.

Nagendra et al., 48 plies in stacks of two on 20 × 5 in, `Nx` = 1 lb/in, `Ny/Nx` = 0.125,
0.25 and 0.5 (their Table 1 and Fig. 2); every optimum is that of an enumeration of the 3¹²
stacks by their formulas (in the tests, implemented there on their own):
- buckling alone: the stacks printed at 0.125 (([±45]₁₂)s, 16 120.55) and at 0.5 (9999.37,
  one of several stacks of that load factor). At 0.25 the program finds
  (±45₄/90₂/±45₂/90₂/±45/90₆)s, 13 444.19, 0.017 % above the stack printed: that one,
  (±45₄/90₂/±45/90₂/±45₅)s, 13 441.90, is the optimum with no more than four plies in a row,
  which the paper reports changed nothing at 0.125 and 0.25; the better stack has twelve
  90° plies in a row across the mid-plane;
- with the contiguity, at 0.5: the stack printed, (90₂/±45₃/90₂/±45/90₄/[±45/90₂]₂)s,
  9999.15, unique. It exceeds the shear strain of the ±45° plies by 7.7 % (the paper's
  "only 7 %"); every stack printed for the buckling alone exceeds the strain limits;
- with the strains: the stacks printed at the three ratios, (±45₆/0₁₂)s (14 977.99),
  (±45₂/90₂/±45₄/0₁₀)s (12 859.40) and (90₂/±45₂/90₂/±45/90₂/±45₆)s (9998.20), each
  buckling before its strains reach their limits;
- with the strains and the contiguity: at 0.5 the same stack. At 0.125 and 0.25 the optima,
  13 518.66 and 12 678.78, are those of the strain along the 0° fibres, 0.034 % and
  0.031 % above the stacks of the genetic algorithm that the paper calls the global optima
  (13 514.13 and 12 674.84), 0.054 % and 0.45 % above those of its linearized programs
  (13 511.33 and 12 622.44). The stacks of the genetic algorithm have the compositions of
  the optima (five 0₂, six ±45° and one 90₂ stacks a half at 0.125; four, seven and one at
  0.25, as the linearized program's), and buckle just below their strain limits; the
  program finds stackings of the same plies that buckle above them.

The strains of Table 1 are those of the stacks printed but in four rows: for the two stacks
of the genetic algorithm, and in `ε22` of the strained stack at 0.25, they break their own
relation `ε1 = ε2 = (εx + εy)/2` of the ±45° plies; those of the buckling alone at 0.25,
0.01385 and −0.00223 along the axes, are those of seven ±45° and five 90₂ stacks a half,
the composition of the better stack that the program finds, not of the stack printed (ten
and two).

**Long panels.** On 42.5 × 5 in (`a/b` = 8.5), 16 plies of 0° and 90° graphite-epoxy under
`Nx` alone, the first optimum is all 90°: 465.5 times the load by the 64 modes, 283.0 by
every mode, in 15 half-waves. The program adds that mode, then those of 11 and 9 half-waves
of the next two optima, and proves (0/90₂/0/90/0₃)s at 431.0 in four programs, the optimum
of the 256 stacks; its own critical mode, of 9 half-waves, is beyond the 64 too. On 40 × 5
in (`a/b` = 8) under `Nx` = −150 lb/in, the fewest plies that do not buckle are 12: the
first optimum, 12 plies at 90°, passes the 64 modes and buckles at 0.80 of the load in 14
half-waves, and the program proves the fewest plies once it holds that mode, by one of the
51 stacks of 12 plies that do not buckle, (90₃/0₃)s at 1.004 (1.021 under a transverse
tension of 5 lb/in; with `Ny` = −20 lb/in, by one of 34, (90/0₅)s at 1.028). With the 64
modes alone, the stacks of 90° plies were the answers. On 40 × 5 in under `Nx` alone, the
mode `(8, 1)` has `α = β`, and its load factor reads `D11 + 2 (D12 + 2 D66) + D22` alone,
the same for every stack of 0° and 90° plies: 57 stacks share the optimum, 428.6.

**The genes of a symmetric stack.** Until this section, the laminate of a symmetric string
of genes was mirrored about its first gene, the outer face at the core, while its rules (the
outer angles, the positions, the contiguity mirrored about the last gene) read the genes
from the outer face. It is mirrored about its last gene now. The results of §230 do not
change: the stacks of ±45° pairs have the same `D11`, `D22`, `D12` and `D66` either way.

**Checked** (`tests/test_laminates.py`): the stack of §230 proven (its bound the optimum
within 10⁻⁹), as the enumeration finds it; on seven designs small enough to enumerate (363
or 1364 stacks: the largest buckling load and the least mass under a buckling load, with and
without the rules of contiguity and shares; unsymmetric and balanced; two thicknesses;
positions, outer angles and a smallest `D66` for the least thickness), the optimum of the
enumeration within 10⁻⁹, and its stack where no other comes within 10⁻⁶ of it; three small
designs in metres, millimetres, micrometres, kilometres and inches, with Pa, MPa and psi, the
optimum of the enumeration proven in each; the cut loop
at the first ply failure (sets of plies cut off) and at the last (stacks cut off) against
the enumeration, and a loop cut short, its bound below the optimum; the objectives of the
strength and of a function against the enumeration; the two designs too large to enumerate
above, proven, no worse than the algorithm, their rules counted on the laminate itself, and
no better stack one swap of two genes or one other allele away; the refusals (plies of no
common thickness where `D` counts, a buckling objective without compression, an unknown
stiffness, a cost without costs), a program that HiGHS refuses, nothing proven, and a design
without a stack, proven infeasible as the enumeration finds it; a symmetric stack's first gene
on its faces. Against the papers: the
twelve stacks of Haftka & Walsh's Fig. 2 among the optima, their load factors within 0.01
of those printed, and the stack itself where the optimum is unique but for the signs of
the ±45° plies; the three stacks of their Figs. 3 and 4 and the unbalanced optimum of
their p. 4; the numbers of plies of their Fig. 5 and its stacks among those of largest load
factor at those numbers, within 0.01 of the load factors printed but at `Ny` = 45 lb/in
(1.033 for the 1.02 printed, which is 90₃/±45/90₂'s); the twelve stacks of Nagendra et
al.'s Table 1 and Fig. 2 within 10⁻⁵ of their load factors (of the failure where the
strains count), the ones of the buckling alone beyond the strain limits (by 7.7 % in shear
at 0.5 with the contiguity); and their optima at the three ratios, of the buckling, with
the contiguity, the strains and both, each that of the enumeration of the 3¹² stacks within
10⁻⁹, the stack printed found (or one of its load factor) where the paper's optimum is
one, passed by more than 10⁻⁴ where it is not (the buckling alone at 0.25, the strains and
the contiguity at 0.125 and 0.25). On long panels, against the enumeration of every stack
of 0° and 90° plies by Whitney's load factor written in the test on its own (100
half-waves each way): the largest buckling load of 16 plies on 42.5 × 5 in, its stack, the
first optimum all 90° and the modes added, and on 42.5 × 5 and 40 × 5 in under `Nx` alone
and with a transverse tension; the fewest plies on 40 × 5 in under `Nx` = −150 lb/in,
alone, with a transverse tension and with a compression, the first optimum buckling below
the load and its critical mode added, the stack proven above it; and a square panel under a
transverse tension so strong that no mode `m, n ≤ 8` is loaded, the program started from
the critical mode of an isotropic plate.
