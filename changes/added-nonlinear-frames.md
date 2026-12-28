Geometrically nonlinear frames of struts (`morphogen.lattices.NonlinearFrame`;
[theory notes](../docs/theory.md) §350): corotational Timoshenko beams on the frames of the
buckling analysis, large rotations, rigid, stiffened or pinned joints, paths of prescribed
displacements through buckling and beyond (a predictor, descent steps and a line search
on the energy keep them on stable equilibria), imperfections of buckling modes, and the
strains of the struts, rotations of the nodes and deflections that Latture et al. (2018)
measured; their octet trusses in compression reproduced with their beam models, and
compared, sharp and filleted, with the continuum at finite strains. Struts that break
(`NonlinearFrame.path(rupture=...)`, `NonlinearFrame.surface_strains`): a beam whose
surface reaches a rupture strain in tension keeps a residual of its stiffness, and the
frame finds its equilibrium again at the same displacements until no other breaks.
Latture et al.'s trusses rerun between frictionless platens, their resin plastic and
breaking: they fail as the tests did, by their edge struts normal to the load, at strains
of 0.030 to 0.038; fillets raise the peak by 7 to 9 % in the continuum, against the 20 %
measured.
