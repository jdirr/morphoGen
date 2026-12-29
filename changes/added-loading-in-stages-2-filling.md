A deformed cell is filled with a new material and loaded again (`homogenization.DeformedCell`,
§432; [an example](../docs/behaviours.md#a-deformed-cell-filled-and-loaded-again)): the deformed solid
and its pores are meshed again, the filler starts free of stress and the solid goes on from its own
residual stresses and hardening (`start` of `NonlinearFEProblem`). For skeletons folded before their
filling, foams crushed and then injected.
