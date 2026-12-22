# 287. Two-scale tessellations of random functions: the probability of a set in one class, and the watershed classes (`models.function_tessellation`)

With two scales (Jeulin 2021, §10.4.2), the fine functions raised by `fine_offset` compete with
the coarse ones (composite functions, 10.22), or each fine cell goes to the coarse zone of its
germ. No flower formula holds for `P(K)`: the fine germs of a zone depend on the coarse
tessellation. `two_scale_probability` estimates it as the frequency with which the points of
`K` fall in one class over local realizations of the germs about `K`: the fine germs within the
fine margin of the bounding box of `K`, the coarse germs within that and the coarse margin (the
margins of the realizations, beyond which a germ owns a point with a probability below
`e^-30`), only the zones of the fine germs that are least at the points computed; it returns
the standard error. Checked against the fraction of pairs of voxels in one class of periodic
realizations: 0.4927 ± 0.013 against 0.4852 ± 0.003 at `h = 0.8`, 0.1953 ± 0.010 against
0.1983 ± 0.003 at `h = 1.6`.

The classes may also be the catchment basins of the watershed of the function (§10.4.2;
`watershed`), flooded from its minima, the function first eroded by segments along the axes if
`watershed_length` is given: computed once on a lattice of the whole box (and of the extent of
the germs if not periodic), and read by every grid at its nearest lattice point, so that the
voxels, the sections and the labels agree. Without erosion the basins are the zones of
influence but for the voxels at their boundaries (95 % of the voxels on a lattice of 48 cells);
eroded, they merge.
