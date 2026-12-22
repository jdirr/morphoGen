The compressive strength of plies by kinking, from the law of their misalignment
(`morphogen.laminates.kinking`; [theory notes](../docs/theory.md) §326; [the page of
laminates](../docs/laminates.md#7-compressive-strength-by-kinking)): Ramberg & Osgood's shear
law and its fit (`ShearLaw`), Budiansky & Fleck's strength of one angle (`peak`), the path
of the ply turned by the band, its fibres softening in compression (`kink_curve`), and
the strength of a law of angles, measured in an image (`FibreOrientation`), a law of
`orientations`, a normal law or one angle, by the curves of its angles summed at equal
strains (`kinking_strength`, `misalignment_weights`); `KinkingResult.ply` gives the ply
with that `Xc`. IM7/8552 in the catalog of plies (`im7_8552`), from NASA's
characterization (Maurya et al. 2023): its moduli and strengths, no `Xc` (its specimens
crushed at their ends), its three in-plane shear curves read from the vector figure of
the report (`im7_8552_shear_curves`, their peaks those of its table within 0.02 %) and
its shear law fitted to them (`ply.extra["shear_law"]`), its fibres softening as Murphey et
al. (2015) measured (`ply.extra["softening"]`): a normal misalignment of 1° gives 1716 MPa.
`ShearLaw.from_coefficient` and `from_matrix` take the laws as the papers write them, the
shear of the turned ply is at its secant or tangent `modulus`, `gauge` gives the strains of
a strain gauge, and `peak` a band inclined to the fibres. Against the papers: Ueda et al.
(2021, Table 1) within 0.7 %, Ichihara et al. (2026, Table 2) to the digit, Ueda et al.
(2023) within 0.2 % with their tangent modulus; the `K` printed in Ueda et al. (2021, Fig.
5) is 0.00006, not 0.0006, and their matrix row uses the two-dimensional fibre fraction.
