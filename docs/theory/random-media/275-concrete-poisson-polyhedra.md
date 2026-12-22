# 275. Concrete of Poisson polyhedra (`models.concrete`)

Escoda et al. (2015; Jeulin 2021, §7.7) model concrete by classes of aggregates — sand, fine
gravels, gravels — each of Poisson polyhedra, packed. In `concrete`, each class is a
population of typical Poisson polyhedra of its chord intensity `λ_i`, sampled exactly
(§271), sieved by the radius of their largest inscribed ball between `Λ_(i−1)` and `Λ_i`,
until it takes its share `w_i` of the volume of the aggregates; the polyhedra are placed one
after another, the largest first, where they overlap none placed before (random sequential
addition of convex particles). The book's fit of a concrete (Fig. 7.7) mixes three truncated
opening distributions of Poisson polyhedra (Eq. 7.35, corrected, §271): `λ_3 = 0.518`,
`0.0695`, `0.0418` per mm (`λ = π λ_3`), `Λ_1 = 2.41` mm, `Λ_2 = 6.15` mm, shares 0.41, 0.17,
0.42; `Concrete.granulometry` gives that mixture. The book's packing moves each polyhedron
towards the others and reaches 64 % after a watershed that disconnects touching aggregates;
random addition stops at about 30 to 40 %.

**Checked:** the class of each polyhedron by its inscribed ball, the fraction of a periodic
box, the granulometry of the fit at the sieves.
