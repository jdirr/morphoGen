# 263. Three-phase media by a Boolean random function of flat primary functions (`models.three_phase_boolean`)

Current collectors hold grains of a phase `A1` partly coated by a phase `A2`, both in contact
with pores `A3` (Jeulin 2021, §9.11.2, p. 293–296). A Boolean random function of cylinder
primary functions of two levels `Z1 > Z2`, thresholded twice, makes them:
- cores of radius `R1` at `Z1`, at the intensity `θ1`;
- coated cores, `Z1` on a ball `R1` and `Z2` on the shell of thickness `R2` about it, at `θ2`;
- grains of the second phase, `Z2` on a ball `R3`, at `θ3`.

`A1` is a Boolean model of the balls `R1` at `θ1 + θ2`, and `A1 ∪ A2` one of the balls `R1`
(`θ1`), `R1 + R2` (`θ2`) and `R3` (`θ3`). Every probability of two points follows from three:
`Q1(h)` (both outside `A1`), `Q3(h)` (both in the pores) and `M(h)` (one outside `A1`, the
other in the pores), whose exponents are measures of unions of two balls: the covariograms of
the balls and the lens of a ball `R1` and a ball `R1 + R2` (14.58). `bivariate(h)` gives the
3 × 3 law of the phases at two points. The book's cross covariance `C23(h)` (p. 295) writes the
exponent of `M` without the factor `4π/3` of the measures of the balls. The lineal path
functions `P(l ⊂ A1^c)` and `P(l ⊂ A3)` are exponentials in `l`, the book's tests of the model.

**Checked** (`tests/test_jeulin_applications.py`): the fractions of p. 295; the law at 0 and
far; realizations against the bivariate law within 0.012 (0.003 in the example: fractions
0.5445, 0.2222, 0.2333 against 0.5418, 0.2252, 0.2330); the book's `C23` against the corrected
one.
