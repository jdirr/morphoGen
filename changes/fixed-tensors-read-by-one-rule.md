A conductivity, a permittivity or an expansion is read by one rule in every module: one value,
three principal values or a symmetric 3 x 3 tensor. `continua.transport` and `continua.electric`
take the three principal values, which they refused; they refuse a tensor that is not symmetric,
negative or not a number, which they solved, and `coupling.thermochemoelastic` one that is not
symmetric, of which it took the mean. `Material.anisotropic` and `Material.hexagonal` keep three
different conductivities below 1e-8, which became one.
