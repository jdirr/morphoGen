# 181. Microstructures of steels (`models.steel`)

The constituents of a steel are the products of the decomposition of its austenite
(Bhadeshia & Honeycombe 2017), each a constituent of §180 in the prior austenite grains:

* **ferrite**: a polygonal grain of a random crystal;
* **pearlite**: colonies of lamellae of ferrite and cementite, of a random normal and
  crystal each, of an interlamellar spacing (a law per colony) and the fraction of
  cementite of the lever rule between ferrite and cementite, $(c - 0.02)/(6.67 - 0.02)$,
  0.12 at the eutectoid (0.8 %);
* **lath martensite**: packets on the four $\{111\}$ of the austenite, blocks of pairs of
  KS (or NW) variants, sub-blocks of the two variants in turn and laths, the hierarchy of
  Morito et al. (2003, 2006): blocks of 1 to 2 μm, laths of 0.2 μm in low-carbon steels;
  films of retained austenite between the laths, of the crystal of the parent;
* **bainite**: sheaves of laths of bainitic ferrite of one variant each (a packet of one
  block of one sub-block); upper bainite with films of cementite between the laths, lower
  bainite with platelets of cementite inside them, inclined at 60° to their plane;
* **retained austenite**: a block of the crystal of the parent.

Grains of pearlite and of bainite may be lined with allotriomorphs of ferrite. The phases: 1
ferrite, 2 cementite, 3 martensite, 4 bainitic ferrite, 5 austenite. The theory gives the
fractions of the phases of the fractions of the constituents: pearlite $f_P(1 - f_\theta)$ of
ferrite and $f_P f_\theta$ of cementite, the films $t/w$ of the laths of width $w$ (to first
order), the carbides of lower bainite $t_c/s_c$ of its laths (thickness over spacing), the
allotriomorphs left out.

Validated in `tests/test_transformed.py`: a pearlitic steel at the fraction of cementite of
its colonies within 0.01, along the normal of a colony the cementite and ferrite in
alternation, $f\lambda$ and $(1 - f)\lambda$ long; lath martensite whose laths are each a KS
variant of their prior grain (within round-off), the laths of a packet of one close-packed
group, the normal of the packet the plane of the group, films of austenite at $t/w$ within
0.03 and the theory; lower bainite whose carbides make 60° with the plane of their laths, at
the fraction $t_c/s_c$.
