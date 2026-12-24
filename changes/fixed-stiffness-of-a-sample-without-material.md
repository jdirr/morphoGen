A sample without material, a realization of a dilute structure without inclusions in a void matrix for
instance, no longer stops the study that draws it. Its stiffness and its moduli are zero, by voxels, by
meshes in space or in the plane and by cut grids (XFEM), and so are its conductivities; it has no
compliance, no Poisson's ratio and no expansion (NaN), it follows a path of strains without any stress,
and its permeability is infinite. A property that it does not have is NaN, with a warning. It stopped at
its first property by an error of NumPy (`Singular matrix`, `need at least one array to concatenate`).

Layers, fibres or grains that void separates bear some stresses only. The modulus of a stress that they
do not bear is zero, that of `bulk_modulus`, `shear_modulus` and `conductivity` too (a study made RVE
sizes of the scatter of its round-off), and so are the stresses under a strain that nothing holds; the
ratios, the expansion, the swelling and the piezoelectric constants along it are NaN, and so are the
strains of a loading by it, with a warning (the periodic element refuses it).
These values were read in the inverse of what the solver leaves in the strains that nothing holds: its
round-off, its tolerance or, with finite elements and cut grids, the small stiffness that keeps a porous
sample from moving. What they bear keeps its value, whatever the solver and its tolerance: the modulus
of fibres along them, the `d33` and the `k33` of piezoelectric rods, the Seebeck coefficient and the
figure of merit of films in their plane, the undrained bulk modulus of layers. The connections of the
solid tell which strains nothing holds, not the size of a modulus: a gel that holds stiff fibres, thin
walls in bending or a foam relaxed at low frequency keep their small moduli. So it is on faces that do
not match, and for the thousands of hinges of a noisy picture whose pixels meet by their corners. Of a
network that is too large to solve (a noise in space of more than some 80 voxels a side, near the
threshold where it percolates), all the strains count as held, with a warning.

The windows of a study of one large sample (`rve.method: windows`) follow the same rule: what the
sample does not bear is zero in each of them and its compliance NaN, where the report gave the inverse
of round-off, 1e15, with an RVE size. So it is for the windows that only a loose grain, or a fibre in
a channel, crosses in a sample that bears everything, and for those about a dead end of a porous
solid, that nothing pulls and where the solver leaves its errors: what is less than a hundred times
its residual there is not told from zero, and a finer `homogenization.tolerance` tells more of it.

The compliance of a stiffness that has no inverse is NaN, instead of an error. A layer of a plate that
does not bear the stresses of its plane (`Layer.from_microstructure`) is refused, and the averages of a
ply of misaligned fibres count zero for what its section does not bear (those of its expansion that
depend on an expansion across bare fibres are NaN: all but that under a uniform strain).
