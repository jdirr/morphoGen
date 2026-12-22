The test of the neural adjoint on automaton rules trains its surrogate in float64 and
runs its top 20 candidates, as the example does. In float32 the surrogate changed with
the processor's BLAS kernels: the best candidate cost 2.13 on some runners of the CI,
below 0.15 on others. The docstring of `train_surrogate` and the theory notes (§298) now
say that only float64 reproduces a surrogate across processors, and how many training
seeds reach the test's bound.
