The panels of Ritz (`homogenization.panels`: `panel_buckling`, `panel_frequencies`,
`panel_deflection`, `panel_result`, and so `Laminate.buckling`, `LaminateDesign(...,
buckling="ritz")`, the property `plate_panel` and the tool *Plate buckling and strength*;
`shells.panel.Panel`) had ten Legendre polynomials along each edge, which follow about
four half-waves, and overrated the buckling of long and wide panels: an all-90° stack of
graphite-epoxy (16 plies, `b` = 5 in) under `Nx` by 4.0 %, 6.3 % and 39 % at `a/b` = 4, 5
and 8, where it buckles in 7, 9 and 14 half-waves, its clamped panels by up to 320 %, and
their deflections and frequencies less. `order` is a number or a pair (along `x`, along
`y`), and by default (`None`, `panel_orders`) as many as the half-waves of the modes need
([theory notes](../docs/theory.md) §132): `m = f (a/b)(D22/D11)^(1/4)` half-waves along `x`,
`f` 1 between simply supported edges across, 1.28 with one clamped and 1.53 with both, `D`
that of the plate free in its plane; `2m + 2` polynomials for the deflection alone,
`2m + 4` with the rotations of the transverse shear or the displacements of the plane of a
coupled plate, at least 10 and at most 60 (a warning beyond); along `y` alike. The rule
comes from a convergence study of 686 panels (against Whitney's exact factor where it is
exact, against a converged Ritz for clamped edges, the transverse shear, `D16`, `D26` and
the coupling), within 1.6 × 10⁻⁴ of the converged factor on all of them; the 90° panel
above now within 10⁻⁴ of Whitney's factor without the shear, 0.5 % below it with it, at
every `a/b`. A call takes 0.016 to 0.15 s from `a/b` = 1 to 10 for that stack (clamped, up
to 0.34 s; 0.07 s before at every size, and 24 polynomials along both edges took 4 to
7 s): the matrices are sums of Kronecker products of integrals along `x` and along `y`
(the plate is the same over the panel), and the buckling is condensed onto the deflection
(exactly, as its geometric stiffness holds the deflection alone: the load factors those of
the whole problem to 1.2 × 10⁻¹²), its eigenproblem of a third or a fifth of the unknowns. Square panels keep ten polynomials along
each edge (up to four half-waves of the deflection alone, three with the shear or the
coupling), their results the same to round-off; the results of the theory notes and of the
pages do not change (their panels are square or nearly so, or give their order). The
shells' panels sample the stiffness of their plate at 8 × 8 points for the rule.
The orders follow the load too. A compression with a tension across it shortens the
half-waves: they take those of the plane waves of its least load factor (Whitney's
half-waves, with `D16`, `D26` and `N12`), where the plate's rule takes fewer. Where the load
has a tension they are checked as well, a quarter more polynomials along each edge in turn
until more change the critical factor (or the lowest frequency) by less than 5 × 10⁻⁵:
tensions across clamped edges, and shears with a tension across them, need more than their
half-waves. Before, the orders of the plate alone overrated a 0°-rich stack under `Ny =
-2 Nx` at `a/b` = 4 by 14 %, a long panel under a shear with a tension across it by 11 %;
the defaults come within 1.02 × 10⁻⁴ of the converged factors on the 584 panels of the
study (theory notes §132). A compression alone or two keep the rule. `panel_orders` takes the
load (`resultants`, `temperature`, `content`, `held`). The shells' panels follow the
membrane forces of their state before buckling (`buckling`, `frequencies` under loads,
`path`) on a panel of more polynomials, kept for the loads that need it.
The orders follow the modes asked as well. With more than one load factor or frequency
asked (four and six by default) they also take the half-waves of the lowest modes `sin ·
sin` of the plate under its load and are checked as above on every eigenvalue asked: the
fourth load factor of a square 90° panel, clamped, was 2.1 % above with the orders of its
critical mode, the sixth frequency of a long panel 0.86 %; the defaults come within 8.1 ×
10⁻⁵ of every mode asked on the 192 panels of a second study. A call asking several modes
takes several solves (the four load factors of a square panel 0.07 s, where one takes
0.016 s; 0.49 s at `a/b` = 8); one mode asked keeps the rule, and `LaminateDesign(...,
buckling="ritz")` asks one. `PanelModes.orders` gives the orders a call took, and
`panel_orders(..., modes=..., vibrations=...)` those it starts from. The shells' modes
name their panel (`PanelBuckling.panel`), and `path` takes the coefficients of any of a
panel's own. The Legendre polynomials are evaluated by their recurrences. Where the
transverse shear softens the plate at the scale of the panel (a sandwich over foam: the
bending stiffness of the critical wave over its shear stiffness above 2 %), the orders are
checked too, whatever the load and the modes asked: near the shear crimping of its core,
ten polynomials left the clamped squares of the sandwich of the tutorial of plates 0.3 %
above (0.649, where 0.6465 converges).
