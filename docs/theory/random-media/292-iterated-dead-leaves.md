# 292. Iterated dead leaves: the classes of a tessellation as the grains of the next (`models.iterated_leaves`, `kernels.voxel_leaves`)

The classes of a dead leaves tessellation are the visible parts of its leaves: grains that
are neither convex nor even connected. Jeulin (2021, §11.2.9, p. 340–341) lays them as the
leaves of a new tessellation, whose classes are a second generation of grains, and so on;
§14.2.4 (p. 516–517) uses them as the grains of other models.

**The law of the generations.** A dead leaves tessellation of grains `A'` holds a compact
set `K` in one class with the probability `μ(A' ⊖ Ǩ) / μ(A' ⊕ Ǩ)` (11.8). Its typical class
`A'_1` therefore has `E μ(A'_1 ⊖ Ǩ) / E μ(A'_1)` equal to it, and by iteration (11.23)

    P(K ⊂ A'_k) = μ(A' ⊖ Ǩ)/μ(A' ⊕ Ǩ) · μ(A'_1)/μ(A'_1 ⊕ Ǩ) ⋯ μ(A'_(k−1))/μ(A'_(k−1) ⊕ Ǩ).

For two points the reduced covariogram of the grains of generation `k` is (11.22, 14.26)

    r_k(h) = r(h) / (2^k − r(h) (2^k − 1)),

`r` that of the leaves: `r_k = r_(k−1) / (2 − r_(k−1))`, the probability that two points lie
in one class of the tessellation of the grains of generation `k − 1`. Hence, for the
tessellation of generation `k` (its classes the grains `A'_k`):
- two points `h` apart in one class: `r_k(h)`;
- a mosaic of phases of probabilities `p_i` on it: `C_ii(h) = p_i r_k + p_i² (1 − r_k)`;
- a Boolean model of the grains `A'_k` of fraction `p = 1 − q`: `Q(h) = q^(2 − r_k(h))`.

**The simulation.** The grains are sets of cells of a lattice of `cell_size`. Each
generation is a perfect simulation of the dead leaves on a periodic lattice (Kendall &
Thönnes 1999): each new leaf falls under those already there and takes the cells still
free, until every cell is covered. Its classes, unwrapped about the centres of their
leaves, are the grains of the next generation, drawn uniformly (the typical class counted
by number). The leaves of generation 0 are spheres of random radii, or cubes of random sides
with their axes along `z`, turned at random about it: the polycrystalline salt of §11.2.8,
whose sections are dead leaves of squares. Each leaf is centred anywhere in its cell, so
that its cells are on average its volume. The Boolean model draws its germs at the
intensity `−ln(1 − p) / E μ(A'_k)`, the mean volume of the grains cut out.

**Checked** (`tests/test_iterated_leaves.py`):
- the recursion of the classes against (11.22) exactly;
- realizations of generations 1 and 2 against `r_k` within 0.02 (the lattice reproduces
  the law within 0.003 when its own covariogram of the leaves replaces the continuous one;
  generation 3 within 0.013);
- the Boolean model of the grains of generation 1 against `q^(2 − r_1)`;
- cubes turned about `z` against their covariograms along `x` (averaged over the angle)
  and along `z`.
