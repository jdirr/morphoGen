The energy absorbed by composites: the paths record the work done in each phase (`W_0`, `W_1`...),
which add up to the total; `compression_test` reads the curve of a test (machine, toe, modulus,
yield stress at 0.2 %), `plastic_law` finds the law of a solid from its modulus, its mean stress and
its energy, and `EnergyAbsorption.energy_to` and `mean_stress` read a curve up to any compression
([theory notes](../docs/theory.md) §475, [how to](../docs/behaviours.md#the-energy-absorbed)).
