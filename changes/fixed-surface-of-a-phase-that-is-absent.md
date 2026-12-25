A run that writes the surface of each phase (`outputs: {surface: stl}` for a structure of three
phases or more, `phases: all`) goes on when a realization has no voxel of one of them, as happens
with rare inclusions: the phase is left out of its files and a warning names it, where the run
stopped at this realization by `no surface in this image`. A phase asked for by its number (`phases:
[2]`) and absent still stops the run, with the name of the realization and of the phase.
