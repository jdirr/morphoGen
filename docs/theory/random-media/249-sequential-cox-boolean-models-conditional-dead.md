# 249. Sequential Cox Boolean models and conditional dead leaves (`models.sequential`)

Spheres fall one after the other, and the state of the space where the germ of each falls
decides whether it is kept and of which kind it is (Jeulin 2021, ch. 12): the models
condition the grains on those already there.

**Sequential Cox Boolean** (`sequential_cox_boolean`, §12.2): grains of the first kind fall
where the union of the grains (or an initial set) already is, at the coverage `c1 = θ1 E[V1]
t`, and grains of the second kind outside it at `c2`. The union aggregates as the first kind
prevails, and repels as the second does. Variants: a standard Boolean model of the first
kind, the second kind kept outside its grains (§12.2.4) or outside all the grains (§12.2.5).

**Conditional dead leaves** (`conditional_dead_leaves`, §12.4–12.5): spheres of `n`
colours, whose germs fall on the uncovered points or on each colour at the coverages of a
matrix `c_ji` (row: the state where the germ falls; column: the colour of the grain). Each
point keeps the first colour over it (definition i: germination in a melt) or the last
(definition ii: the coverage of the dead leaves). The grains are the cells of a
tessellation, their colours the phases, the uncovered points a phase 0. With the same
coverages in every state, the colour dead leaves of a finite coverage come back exactly.

The simulation implants the candidates of each kind at its largest intensity, in their order
of time, and keeps each with the probability of the state of its germ. The kept grains are
found through cells of the size of the largest radius. It is exact in a periodic box; a
window three radii wider reduces the effects of the edges of a box that is not periodic.

**The theory.** The book neglects the fluctuations of `μ(A'_i ⊕ Ǩ ∩ A_j(t))`, so that a germ
falls in the state `j` with the probability `P_j(t)` whatever the points around it.
- For the Cox model this gives closed forms: `q = c1 e^{-c1} / ((c1 - c2) q0 e^{-c1} + c1 -
  (c1 - c2) q0)` with `q0` the space outside the initial set ((12.8), (12.10), (12.11),
  p. 422–428; the book's "q0 = P{x ∈ A0}", p. 424, means outside it). Each compact set
  follows: `Q(K) = exp(-c1 k1(K) J1 - c2 k2(K) J2)`, `k = μ(A' ⊕ Ǩ) / μ(A')` and `J` the
  integrals of the probabilities that a germ of each kind is kept ((12.4), (12.13)).
- For the conditional dead leaves it gives equations for the `P_i` ((12.72), (12.74),
  p. 465–467), and, with the same rates, equations for the bivariate probabilities. Those
  of definition ii) are the book's covariances (12.79)–(12.80). Those of definition i)
  correct (12.77)–(12.78), whose factor `1 - r_i(h)` leaves out the grains over both points
  that colour the uncovered one: even without conditions, where the covariances are those
  of the colour dead leaves, the book's are 20 to 45 % low.

The simulations confirm the shape of a Boolean model, `Q(h) = q^{2 - r(h)}` with the measured
`q`, which the book checks (p. 423, 425, 430). But at the first order the fractions are 10 to
70 % off as soon as the intensities depend on the state: the germ of a grain over an
uncovered point is more likely uncovered than a point taken at random. A closure on pairs
takes the germ at the distance `d` from the point it covers: in the state `j`, knowing the
point's state `a`, with the probability `E[P_aj(d)] / P_a`. The pair probabilities come from
the first-order form of a Boolean model (Cox) or are solved along (conditional dead leaves).
The fractions come within a few per cent of the simulations, against 0.02 to 0.14 off at the
first order (tables in `examples/dead_leaves_sequences.py`).

**Checked**:
- the kernel against a brute-force implantation, in its three states (first colour, last
  colour, set of kinds), periodic or not;
- the first-order equations against the book's closed forms, and the Boolean model when
  the intensities are equal;
- the colour dead leaves exactly when the coverages do not depend on the state (fractions,
  bivariate law, one grain);
- realizations against the closure (0.02).
