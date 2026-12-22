# 291. Concrete packed by sequential absorption (`models.concrete`, `models.particles`)

Jeulin (2021, §7.7; Escoda et al. 2015) packs the aggregates by a sequential absorption:
in the order of their decreasing volumes, each polyhedron is set at a uniform point and
moved along a uniform direction by small steps, towards the first aggregate it meets when
it is free there (attraction), away until it is free when it overlaps one (repulsion). It
comes to rest in contact, the last step halved until within `2^-10` of it. A typical
Poisson polyhedron has an isotropic law, so each trial takes uniform axes. Contacts let
the bodies pack beyond random sequential addition before they jam: 42.9 % of identical
aligned cubes against 38.1 %, 45 % of the default concrete classes in a periodic box of
side 8 against 30 %. The book's 64 % needs its range of sizes in a large box (the sand
filling the gaps of the gravels) and a disconnection of the aggregates by a watershed
after tests of overlap on voxels.
