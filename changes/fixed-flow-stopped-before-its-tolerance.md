The flow in the pores of an image (`stokes_flow`, `hydraulic_permeability` on voxels) that `max_steps`
stops before its tolerance says so, with what is left of its error: its velocity was given as that of
the others. Pores without any wall are refused by `stokes_flow`: their fluid accelerates without end,
and its velocity only told the number of steps.
