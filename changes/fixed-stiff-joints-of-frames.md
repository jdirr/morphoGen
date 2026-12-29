The Newton iterations of `NonlinearFrame` (`morphogen.lattices.nonlinear`) no longer reject good steps
at small loads when the ends of the struts are rigid: the line search allows for the round-off of
the energy.
