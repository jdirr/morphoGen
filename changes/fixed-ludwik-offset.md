Ludwik's flow law given by its parameters, `laser.FlowLaw("ludwik", σ0, K, n)`, is `σ0 + K p^n`
(`offset=0`, the new default). It was `σ0 + K((p + δ)^n − δ^n)` with `δ = 10⁻⁴`, the form of
the laws fitted to tensile properties, which put parameters of the literature `K δ^n` too low:
5 MPa for `K` = 504 MPa and `n` = 0.51, 79 MPa for 500 MPa and 0.2. The laws fitted to tensile
properties or to a hardness keep their offset and do not change. `laser.Membrane` (a new
argument `offset`), the cells, the architectures and `laser.solid.flow_plasticity` follow the
offset of each law, which they ignored.
