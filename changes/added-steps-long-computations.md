A program that runs a long computation in a thread can follow it as well as stop it:
`morphogen.stopping.stoppable(event, report)` hands the fraction done and a message of each
step to `report`. Every solver that goes by steps, along a loading path or in time, calls the
new `morphogen.stopping.step` there. The `RuntimeError` of a loading path of
`morphogen.micromorphic` that no longer converges carries the steps before it, in its
attribute `partial`.
