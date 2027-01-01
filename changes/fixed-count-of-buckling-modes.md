`morphogen.homogenization.bifurcation` counts the motions of small cells without their
translations: some symmetries of these cells hold nothing else, and round-off was taken for a
motion. In frames with one beam per wall (`elements=1`) `post_bifurcation` gave the first load of
the square and triangular lattices of one node 2 modes for 1, that of the cubic lattice 6 for 3; it
counted 12 motions for 10 in a square cell of 2 x 2, and gave 5 patterns for 3 in a honeycomb of
two nodes. Count again the modes and patterns of such cells. This changes no first load (those of
the lattices of one node change by the beams on their own image), and nothing with the default
numbers of beams per wall.
