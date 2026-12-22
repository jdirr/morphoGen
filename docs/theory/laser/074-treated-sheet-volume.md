# 74. A treated sheet in its volume (`laser.solid`)

The finite elements of the treated sheets (§58) are those of a membrane in plane stress
whose layers share the strains of its plane: no stress across the thickness, no layer
that holds its neighbours back. `sheet_volume` draws the periodic cell of a sheet treated
all over in its volume, for the solvers of three-dimensional fields: voxels along the two
vectors of the lattice of the pattern (at right angles) and through the thickness, whose
phases are classes of hardness and whose two faces are free; `case_volume` takes the
hardness that the laser path of a case leaves in each layer (the first under the beam).

*Phases.* The hardnesses of the voxels are sorted into classes of equal width; the phase
of a class has the elastic constants of the sheet and the flow law of the mean hardness
of its voxels (a sheet of two hardnesses keeps both). The flow laws of the sheets become
the isotropic hardening of von Mises plasticity (§31), `R(p) = R₀ + H p + Σ Qᵢ (1 −
exp(−bᵢ p))`: Voce's law `σ₀ + a (1 − exp(−b p))` is one of its terms; Ludwik's `σ₀ + a
((p + δ)^b − δ^b)` and Swift's `a (ε₀ + p)^b` power laws are fitted over the plastic
strains up to 0.3 by a linear term and three exponentials, their amplitudes by
non-negative least squares (the fitted law hardens and is concave, as the power law),
their rates the triple that leaves the least error among 27 (a fast, a middle and a slow
one, each among three).

*Free faces.* A layer of void voxels separates the sheet from its periodic image across
the thickness. The pores carry no integration point in the solvers of the voxels (§12,
§34): the two faces of the sheet are free of traction, and its thickness changes in the
gap. The strains `E₃₃`, `E₂₃` and `E₁₃` of the cell are then those of the gap, which
nothing holds: left free (their stresses prescribed, zero), they make the tangent of the
macroscopic unknowns singular, and the Newton iterations of a path divide their steps or
stop. `volume_tension` prescribes them with the strain along the tension, and leaves free
the two other stresses of the plane; the stress of the sheet is the mean stress of the
cell over the fraction of its height that the sheet fills.

Checked (`tests/test_laser_solid.py`): Voce's law exactly, the power laws of AISI 430
between 160 and 320 HV and three others within 1.5 % up to a plastic strain of 0.3; a
sheet of one hardness in tension: its flow law in uniaxial stress (7e-8), its width
shrinking by 0.48 of the strain at 4 %, no stress across it; hard and soft halves side by
side along the tension, or one above the other: the mean of their two laws (5e-5 and
3e-4: the stresses that their unequal contractions raise count at the second order), what
the membrane assumes of its layers; the same stripes across the tension: 0.91 of that
mean at 4 %, 1.26 times the soft half alone; the cell of an annealed 0.23 C steel 1 mm
thick treated by straight tracks 6 mm apart (four layers; 167 HV between the tracks,
504 HV in them, a fifth of the sheet) against its membrane (true stresses, up to a strain
of 3 %): within 1.3 % along the tracks on voxels of 0.5, 0.25 and 0.125 mm, 1 to 3 %
above it across them, where the membrane lets each layer thin as it flows, and the width
shrinking by 0.48 and 0.16 of the strain for 0.47 and 0.16. In finite strains
(`volume_tension(..., kinematics="finite")`) the flow laws hold between the Kirchhoff
stress and the logarithmic strain (a sheet of one hardness to 20 %: 1e-5), and the
measures are those of a tensile test and of the membrane, forces over the initial
section and elongations over the initial length: up to 8 % the volume is within 1 % of
the membrane along the tracks and 2 % across them, where the small strains are 9 % and
13 % above it.
