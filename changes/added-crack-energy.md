The effective crack energy of a microstructure (`fracture.CrackEnergyProblem`,
`effective_crack_energy`; [theory notes](../docs/theory.md) §397): the least energy of a crack
through a periodic cell for each normal, from the toughness of the phases, of the cleavage planes
of the grains and of the interfaces, by maximum flow with FFTs (Schneider 2020; Ernesti &
Schneider 2021, 2022). It comes between two bounds, to a tolerance, with the crack itself.
The property `crack_energy` of `homogenize` and of the configurations, which needs no elastic
moduli; the template `homogenization_crack_energy`; `examples/crack_energy.py` against the
published values; and `graph_cut_energy`, an independent check.
