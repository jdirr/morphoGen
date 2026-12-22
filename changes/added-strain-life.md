Strain–life (`morphogen.homogenization.strain_life`; §316): Coffin, Manson and Basquin's
curve with Morrow's mean stress and Smith, Watson and Topper's parameter, the torsion
curve after von Mises or given, the cyclic curve of the compatibility (`StrainLife`);
its fit to strain-controlled tests, with their stresses as ASTM E606 or with their
strains alone (`fit_strain_life`); a von Mises plasticity with four kinematic
hardenings that follows the cyclic curve on stabilized cycles (`cyclic_plasticity`);
three criteria of a critical plane on the strains and stresses of the points along a
cycle (`SmithWatsonTopper`, `FatemiSocie`, `BrownMiller`), a period counted as one
cycle or by rainflow (`rainflow`, ASTM E1049) with Miner's sum. `fatigue` and
`path_fatigue` read the strains for them (`strain=`), and a configuration takes
`criterion: fatemi_socie` with its `curve`; the lives of the points of a cell that
yields along a cycle.
