The periodic frames of `morphogen.homogenization.frames` count both ends of a beam that joins a
node to its own image; one of them was left out. This concerns the square, triangular and cubic
lattices with one beam per wall (`elements=1`, "beams per wall" in the interface): for walls ten
times as long as thick, their critical strain at half a wave per cell was 2.50, 2.50 and 2.04 % and
is 0.83, 1.92 and 0.63 %. It also concerns networks of a few nodes per box: axial forces up to 19 %
off for a `delaunay_network` of 5 points, and their `macroscopic_stiffness` and buckling. Make
these again; `effective_stiffness` and the default numbers of beams per wall were right. One beam
per wall stays a coarse mesh: a single square cell buckles at 5.0 %, 4 beams give 3.3 %.
