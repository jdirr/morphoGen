# 300. The record of Lin et al. (2026): their descriptors recomputed, their targets made exact, their inverse design set against every run (`validation.patchy_assembly`)

Lin et al. published the 10,430 runs behind their paper and the descriptors that their code
computed from them. Since the record holds every design, it can check §297–§299 against the
paper, and the paper against itself. The record is the final snapshots on Figshare
(doi:10.6084/m9.figshare.33456571, 2.8 GB) and, in the repository of their code, the
descriptors, the split into 8,344 runs for training and 2,086 for the test, and the
descriptors of the targets. `fetch` downloads them at run time and checks their SHA-256 sums.
Neither states a licence, so morphoGen ships none of it and copies nothing of their code; it
reads the files itself.

**The record.** It holds 1043 designs x 10 protrusion ratios: the empty tile is not among
them (§299). The snapshots answer what the paper leaves out:
- The twelve bits of a file name read the sites clockwise around the tile. A lone patch of
  code 4, 2 or 1 lies at the tangent −1, 0 or +1 of its edge (the outward normal turned by
  −90°, `y` up). A tile whose codes 2 and 1 are on consecutive edges (`21000`) has the
  code-1 edge clockwise after the code-2 edge.
- The patch centres lie at `(1 + p) D` from the centre of the tile (1.1 at `p = 0.1`, 1.7 at
  0.7). The central bead of a tile has its own type, 3, and its 400 tiles fill a square of
  `80 sqrt(2) D`.
- Every snapshot was written at step 50,600,001, 1.4 x 10⁶ steps before the end of the
  paper's schedule (10⁶ + 10⁶ + 5 x 10⁷).

**The descriptors recomputed.** `paper_descriptors` computes the 193 values of each snapshot
by the published definitions (`analysis.order`; RDF in rings 1.5 `D` wide, the positions of
its peaks further divided by 9). Against the authors' values, over the 10,430 runs:

| | identical | differ by one tile (1/400) | by two | median of the largest gap |
|---|---|---|---|---|
| RDF (18) | 10,428 | | | 0 |
| BO (140) | 9,139 | 1,259 | 32 | 0 |
| VC (35) | 63 | 0 | | 0.16 |

Two runs differ in RDF, by up to 0.044. The gaps of BO are ties among the `k` nearest
neighbours, which freud and morphoGen break in different orders.

VC is another matter: it differs in 10,367 runs, at every protrusion ratio. In the twelve runs
examined closely, the authors' law has the shape of the published one (one cell apart) but
under another scale, 1 to 1.6 times the disc of the median distance to the nearest neighbour,
varying from run to run. No length tried gives it: the median, mean, mode or 5th percentile of
the nearest distances, the first peak of `g(r)` in rings of 0.1, 0.5 or 1.5 `D`, the least
area. Their targets, on the other hand, follow the published definition: morphoGen's exact
tilings fall in the same bins (§297). So the surrogate learns VC on one scale, and is asked
for targets on another.

**The targets.** Their descriptors are those of finite patches of the tilings in a box that
does not fit them, with BO kept as the largest bin of each order. Against morphoGen's exact
periodic tilings (`exact_targets`, §297):
- VC agrees bin for bin for 13 targets.
- Their gyrated hexagonal target has no Voronoi cell in `[1, 3]`: its VC is all zeros. With
  the paper's proportions it is the snub hexagonal tiling 3⁴.6 (§297).
- Their BO lies 0.86 to 2.35 (Euclidean) from the exact laws.

**The surrogate retrained.** `design.adjoint` (§298) trained on their training runs (BO + VC,
175 outputs): a network of four hidden layers of 512 ReLU (884,911 weights), the four
rotations of each design, 300 epochs at most, 380 s on one core. On their test runs, with the
paper's measure (the mean square of the gaps scaled by the minima and maxima of the training
descriptors, as Fig. 5):

| | mean | median | 95th percentile |
|---|---|---|---|
| here | 2.60 x 10⁻³ | 1.48 x 10⁻³ | 8.2 x 10⁻³ |
| paper | 2.33 x 10⁻³ | | |

The paper's networks are wider and deeper, chosen by a sweep.

**The inverse design against every run.** The true loss of a candidate is that of its run in
the record (`true_losses`: any rotation, `p` to the nearest tenth, as the paper matched it).
The best run of the record for a target (`oracle`) bounds what any inverse design over the
record can reach. For each of the 14 targets (their descriptors), the search ran with the
paper's settings: 5000 starts, 500 steps, the temperature from 10 to 1, the top 20 distinct
designs up to rotation, `p` on its grid of 0.1. The candidates were selected two ways: as the
paper selects them (`discrete=False`), and by morphoGen's default, which also keeps the best
discrete design that each start passed through. The table gives each one's best true loss
among its 20 and the rank of that run among the 10,430:

| target | best run | its loss | paper's way | morphoGen's |
|---|---|---|---|---|
| 4.4.4.4 | 33330.20 | 0.063 | 0.128 (224) | 0.063 (1) |
| 3.3.3.3.3.3 | 52500.90 | 0.039 | 0.039 (1) | 0.039 (1) |
| 3.4.6.4 | 33320.20 | 0.144 | 0.144 (2) | 0.144 (1) |
| 4.8.8 | 30120.50 | 0.499 | 0.512 (2) | 0.512 (2) |
| 3.12.12 | 42121.00 | 1.530 | 1.530 (1) | 1.530 (1) |
| 4.6.12 | 50031.00 | 0.207 | 0.245 (14) | 0.207 (1) |
| 3.6.3.6 | 20200.60 | 0.050 | 0.082 (118) | 0.050 (1) |
| 6.6.6 | 66010.50 | 0.265 | 0.276 (6) | 0.265 (1) |
| 3.3.3.3.6 | 64051.00 | 0.060 | 0.061 (3) | 0.061 (3) |
| 3.3.4.3.4 | 51200.10 | 0.207 | 0.240 (2) | 0.240 (2) |
| 3.3.3.4.4 | 42120.40 | 0.073 | 0.073 (1) | 0.073 (1) |
| Pythagorean | 32200.10 | 0.034 | 0.059 (19) | 0.034 (1) |
| GTH | 31000.10 | 0.398 | 0.483 (5) | 0.483 (5) |
| GH | 52500.80 | 0.038 | 0.038 (1) | 0.038 (1) |

- On this surrogate, the paper's way finds the best run for 4 targets, and a run among the 20
  best of the record for 12. It misses the square lattice and kagome, which the paper's own
  networks found: the selection is fragile, its outcome hangs on the surrogate.
- morphoGen's way finds the best run for 10 targets, and a run among the 5 best for the
  others.
- The surrogate's ranking does not settle it: another of the 20 beats the candidate it ranks
  first for 9 targets (the paper's way) or 11 (morphoGen's). So the 20 candidates must be
  simulated, as the paper did.

The best losses also tell which targets the record holds:
- The triangular, kagome, Pythagorean, 3³.4², 3⁴.6 and square targets have runs at 0.03 to
  0.07.
- The tilings that the paper found absent have none below 0.14: 3.4.6.4 0.14, 4.6.12 0.21,
  6³ 0.26, 4.8.8 0.50 and 3.12.12 1.53, which is barely better than the median run.
- GTH and 3².4.3.4, which the paper found, lie at 0.40 and 0.21.

The losses depend on the scales of the targets' values (their one-hot BO falls outside the
range of the runs), so they rank runs for a target but do not compare targets.

The best runs also depend on the inconsistent VC. Taking VC by the published definition,
the best run changes for 4 targets: 3⁶, 3⁴.6, 3³.4² (`p` from 0.4 to 0.2) and GTH. Taking the
exact targets as well, it changes for 8.

**The model against the record.** For the best runs of eight targets, `patchy_tiles` (§299)
ran with the same design, protrusion ratio and box: 400 tiles, seed 7. The descriptors of
its assembly (BO + VC, the published definitions) were set against every run of the record,
recomputed alike. The table gives the rank of the paper's own run of the design among the
10,430, by Euclidean distance to morphoGen's assembly (1: the paper's run is the nearest):

| run | target | 1.2 x 10⁵ steps (default) | 1.2 x 10⁶ | 5.2 x 10⁷ |
|---|---|---|---|---|
| 33330.20 | 4⁴ | 99 | 11 | |
| 52500.90 | 3⁶ | 2,773 | 141 | 1 |
| 20200.60 | 3.6.3.6 | 10,253 | 9,901 | 1 |
| 32200.10 | Pythagorean | 10,252 | 10,092 | 2 |
| 42120.40 | 3³.4² | 5,576 | 2,752 | 1 |
| 51200.10 | 3².4.3.4 | 6,500 | 6,955 | 11 |
| 64051.00 | 3⁴.6 | 8,249 | 5,742 | 2 |
| 31000.10 | GTH | 9,513 | 2,542 | 2 |

The last column is the paper's whole schedule, 43 times the one before. As the anneal grows,
the designs that bond in one step (the square and triangular lattices) approach their runs
first. At the whole schedule the hierarchical ones reach theirs too: the paper's own run is
the nearest or the second nearest for six of the seven designs run, and the 11th for
3².4.3.4. These runs took 3.4 hours (kagome) to 7.3 hours (3².4.3.4) each, on one core of a
laptop under Windows, 11 to 15 runs sharing its 14 cores. The square lattice, eight patches a
tile, runs five times slower than kagome (86 s against 16 s for 1.2 x 10⁵ steps, alone): it
is not run at the whole schedule.

Kagome shows the reason. Its tiles dimerize, then three dimers meet at their patches:

| anneal (steps) | patches touching two others | rank of the paper's run |
|---|---|---|
| 1.2 x 10⁵ | 42 % | 10,253 |
| 1.2 x 10⁶ | 61 % | 9,901 |
| 5.2 x 10⁶ | 72 % | 7,362 |
| 1.2 x 10⁷ | 80 % | 10 |
| 1.2 x 10⁷, seeds 7 to 10 | 80 to 84 % | 3 to 613 |
| 5.2 x 10⁷ (here), seeds 7 to 10 | 86 to 91 % | 1 |
| 5.2 x 10⁷ (the paper's run) | 92 % | |

The rows of seeds 7 to 10 ran on the laptop, the others in the container. One seed does not
give the same trajectory on both, since the dynamics is chaotic and the rounding differs. At
the default schedule, seeds 7 to 13 on the laptop give 37 to 41 % and ranks 10,219 to 10,271.

Its assembly moves toward the paper's as the anneal lengthens, so the gap is one of kinetics.
At a quarter of the paper's schedule (`steps: [200000, 200000, 11600000]`, 40 to 50 minutes on
one core), the tiles form the paper's kagome lattice, but the rank of the paper's run depends
on the seed. At the whole schedule, the paper's own run is the nearest of the 10,430 to
morphoGen's assembly for all four seeds, and 86 to 91 % of the patches meet in threes (88 % on
average, 81 % at a quarter of the schedule), against 92 % in the paper's run.
