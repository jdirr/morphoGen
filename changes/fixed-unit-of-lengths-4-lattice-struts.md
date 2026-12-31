`morphogen lattice` writes the struts of `outputs.beams_3mf` (`structure.3mf`) in the unit of the
lengths of `units`. The file said `millimeter` whatever they were: a beam 10 mm long was read as
0.01 mm long with `units: MPa m`, as 10 m with `MPa um` and as 1 mm with `MPa cm`. Write again the
files of such runs, and scale them no longer by hand. `units: SI` means metres; `MPa` alone and no
`units` stay in millimetres, and so does, with a warning, a unit that 3MF does not have (nm).
