# 284. Coupled sequential alternate random functions (Jeulin 2021, §13.2.2)

The same germs drive two sequential alternate random functions, the roles of their
primary functions exchanged (13.7): a germ of `P_1` (the share `p`: deposits of `Z^a`)
takes `Z^a` to `Z^a ∨ H f` and `Z^b` to `Z^b ∧ H f`; a germ of `P_2` (pits of `Z^a`) takes
`Z^a` to `Z^a ∧ (top − H f)` and `Z^b` to `Z^b ∨ (top − H f)`, each within the support of
its function (the values `∓∞` outside it exchanged). From `Z_0^a = −∞` and `Z_0^b = +∞`
(or the reverse), after the germs of a coverage `c` (the mean number of supports over a
point), the last germ that touches a point at the level `z` settles it there, and

`P(Z^a ≥ z) = a_1/(a_1 + a_2) (1 − e^{−(a_1 + a_2)}) + [Z_0^a ≥ z] e^{−(a_1 + a_2)}` (13.9),

`a_1 = p c E[m(R r(z/H))]/E[m(R)]` (the deposits above `z`), `a_2 = (1 − p) c E[m(R
r((top − z)/H))]/E[m(R)]` (the pits below it), `r` the radius of the section of the unit
profile. `Z^b` is the same with `b_1 = (1 − p) c E[m(R) − m(R r((top − z)/H))]/E[m(R)]`
(the rims of the pits, which lift it above `z`) and `b_2 = p c E[m(R) − m(R r(z/H))]/E[m(R)]`
(the flanks of the deposits, which bring it below `z`). As `c → ∞` both are sequential
alternate functions; `Z^b` is not `Z^a` with the levels reversed: the rims and flanks of
the supports drive it, the centres of the bumps and pits drive `Z^a`.

Proposition 13.2 states that `Z^a ∨ Z^b` is a `∨`-Boolean random function of the primary
functions `H f` and `top − H f` for the initial values `−∞` and `+∞` (and `Z^a ∧ Z^b` a
`∧`-BRF for the reverse). It does not hold. Its proof takes the input of `[t, t + dt]` to
the supremum as an infinitesimal `∨`-BRF, but a germ of `P_1` gives the supremum `(Z^a ∨ H
f) ∨ (Z^b ∧ H f) = Z^a ∨ H f`, not `(Z^a ∨ Z^b) ∨ H f`: it forgets `Z^b` whenever `Z^b > Z^a ∨
H f`. A deposit of value 0.9, a pit of value 0.3 then a deposit of value 0.6 at a point
leave `Z^a = Z^b = 0.6`, below the supremum 0.9 of the three primary functions; a point
that no germ touched keeps `Z^b = +∞` (a share `e^{−c}` of space). On realizations (radii
uniform in [0.6, 1.4], cones of height 1, `top` 1, `p` 1/2, `c` 3), `P(Z^a ∨ Z^b < 0.5) =
0.39` against `0.22` for the Boolean random function of the proposition, `exp(−p c E[m(H f
≥ z)] − (1 − p) c E[m(top − H f ≥ z)])/E[m(R)]` (given by `claimed_supremum_law`).
