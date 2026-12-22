Delamination of laminates (`morphogen.laminates.delamination`; [theory notes](../docs/theory.md)
§331, §332; [the guide](../docs/laminates.md#8-delamination)): plies as solid-like shells
(Parisch 1995; Remmers, Wells & de Borst 2003: eight nodes on the faces of a sublaminate,
four stretches through its thickness, transverse shears assumed natural, plies
integrated layer by layer, exact tangent), split where they may delaminate into
sublaminates joined by cohesive interfaces, precracks whose lips meet in smoothed contact
(`LaminatePlate`); the double cantilever beam, the end-notched flexure and the mixed-mode
bending test (`double_cantilever_beam`, `end_notched_flexure`, `mixed_mode_bending`)
followed past their snap-backs under the control of the dissipation, with their closed
forms. A thin strip bends as Euler and Bernoulli's within 1.3 % on ten elements; the
double cantilever beam of AS4/PEEK follows the corrected beam theory. Against the tests
of Camanho & Dávila (2002, NASA/TM-2002-211737; `morphogen.validation.delamination`):
the largest loads of the double cantilever beam, the end-notched flexure and the
mixed-mode bending at 20, 50 and 80 % within −4.8, −0.8, −14.8, −6.3 and −9.6 % of those
measured (their model: +4.2, −5.2, −19.6, −14.1, −7.5 %; under the nonlinear measure of
the dissipation, above). `fracture.control.follow_path`: the dissipation control for any
system that gives its forces and tangent, with a tangent predictor.
