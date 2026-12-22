# 248. Dead leaves of rank m (`models.deadleaves`, `rank`)

Each point takes the `m`-th leaf that covers it instead of the first (Jeulin 2021, §11.7):
a more fragmented tessellation, the cells pieces of the leaves between the `(m - 1)`-th and
the `m`-th layer. The simulation draws the leaves until every centre of a check grid has
`m` of them; complete coverage only, voxel images only beyond rank 1.

**The theory.** A connected `K` lies in one cell with the probability `(μ(A' ⊖ Ǩ) / μ(A' ⊕
Ǩ))^m` (11.144), p. 395, and the phases keep their fractions. For two points, the leaves
over them come in a sequence of three kinds: over both (rate `a = Σ q_i κ_i(h)`), over one
or the other (`b` each, `a + b = 1`). The `m`-th leaf over each point is one leaf when a leaf
over both brings both counts to `m` at once; otherwise each is a leaf over both points or
over that one only. A recursion over the two counts gives the probability of one leaf,
`P_m(h)`, the book's polynomials for `m = 2` to 6 (p. 397), and the types of the `m`-th
leaves, whose families have the probabilities `q_i κ_i / a` and `q_i (1 - κ_i) / b`: the
bivariate law of the phases. The book's covariances of rank `m` (p. 397–398) multiply those
of rank 1 by `P_m / r`, which does not tend to `p^2` at long range for `m >= 2`.

**Checked**: rank 1 gives back the closed forms; `P_m` is the book's for `m = 2` to 6;
realizations of rank 2 and 3 against the covariance and the probability of one leaf.
