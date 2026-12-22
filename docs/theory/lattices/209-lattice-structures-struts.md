# 209. Lattice structures of struts: frames of beams with stiffened joints (`lattices`)

**The structure.** A block of `n_x × n_y × n_z` cells, the edges of each along an axis set
by the sizes of the cells (graded or not), holds in each cell the struts of its families
(Cadart et al. 2026): segments between points of the unit cube, mapped into the cell.
The nodes of neighbouring cells within `10⁻⁷` of the smallest width of a cell are merged, and a strut
on a face or an edge of several cells (the edges of a cubic cell, the diagonals of a face)
is kept once, its radius the mean of those of the cells that hold it. Each family has a
radius in each cell (`cell_radii`, cells × families); a strut takes the mean of those of
the cells that hold it, times its gradient factor: `r = W r_cells`, `W` sparse. The gradients
multiply the radii, sizes or materials by a law of the reduced coordinate along an axis
(linear, power, exponential, steps, sigmoid, parabolic, sine) or by an expression of the
positions. Removed cells drop the struts that no present cell holds; trims keep the
struts inside a shape (a box, a cylinder, a tube, a sphere, a closed surface or a signed
distance), cutting those that cross its surface at the root of the distance along them
(40 bisections).

**A strut.** A strut of length `L` and radius `r` is the chain of up to three beams: its
ends `[0, a₁]` and `[L − a₂, L]` and its middle. Its flexibility, clamped at its first
node and loaded at its second by the forces and moments `P` in its local axes, is

$$F = \int_0^L B^{\mathsf T}(x)\,D^{-1}(x)\,B(x)\,dx,\qquad
D = \operatorname{diag}(EA,\ \kappa GA,\ \kappa GA,\ GJ,\ EI,\ EI),$$

`B(x)P` the axial force, shear forces, torque and bending moments of the section at `x`
(`M_y = P_{θy} − (L − x)P_z`, `M_z = P_{θz} + (L − x)P_y`), `D` constant on each beam (no
compliance on a rigid end; `κGA` infinite for Euler–Bernoulli beams), Cowper's
`κ = 6(1 + ν)/(7 + 6ν)` (Cowper 1966). Its stiffness is `Hᵀ F⁻¹ H`, `H` the motion of the
second node relative to the rigid motion of the first: exact for beams loaded at their
ends, the two-node Timoshenko beam (`Φ = 12EI/κGAL²`) for a uniform strut, and the end
loads give the forces and moments of every section.

**The joints.** Where struts meet, the material of the joint stiffens the beams that
overlap there. At each end of a strut, the neighbours `k` at the angle `γ_k` set the
length

$$L_p = \max_k \frac{r_k}{\tan(\gamma_k/2)}$$

(Cadart et al. 2025): that over which a cylinder of radius `r_k` at the angle `γ_k`
overlaps the strut; `rule = c` gives `L_p = c r` instead. Neighbours aligned with the
strut (`γ > 170°`) set none, and the two ends together take at most 90 % of the strut,
both scaled down beyond. *Penalized* ends are beams of radius `1.5 r`, the factor that
fits solid lattices of many cells (Cadart et al. 2025); *rigid* ends have no compliance;
with *none* the strut is a beam from node to node.

**Sensitivities.** The compliance `J = fᵀu − ūᵀr̄` (the work of the forces less that of
the reactions of the prescribed displacements) is self-adjoint:

$$\frac{dJ}{d\rho} = -u^{\mathsf T}\frac{\partial K}{\partial\rho}u
= \sum_{\text{struts}} P^{\mathsf T}\frac{\partial F}{\partial\rho}P,$$

and any linear function of the displacements has `dJ/dρ = −λᵀ(∂K/∂ρ)u` with its adjoint
state `λ`. The flexibility depends on the radius of the strut, `∂D⁻¹/∂r = −pD⁻¹/r` (`p =
2` for `EA` and `κGA`, 4 for `GJ` and `EI`), and on the lengths of its ends (the
integrands of the two beams on either side of each boundary), which the radii of their
neighbours set: `∂L_p/∂r_k = 1/tan(γ_k/2)` for the neighbour that sets the maximum. Where
several neighbours set it together (equal radii, symmetric angles) the maximum is not
differentiable; its derivative is shared equally among them, a subgradient that is exact
along a change of their radii together (the radii of a family, or all of them), not along
the change of one neighbour alone. Gravity adds `ρ g π r² L / 2` to each node of a strut,
and its derivative to the gradient.

**The factorization.** The stiffness on the free degrees of freedom is factorized by
SuperLU, ordered by minimum degree on its symmetric pattern, with its pivots on its
diagonal: those of its Cholesky factorization, stable without pivoting, so that the factors
do not depend on the unit of length. SuperLU's default partial pivoting takes a coupling of
a translation and a rotation as pivot wherever it outweighs the rotation's diagonal, as it
does once the beams are short in that unit, the struts small in it or curved (eight beams
each): in metres, a column of 6 × 6 × 8 octet cells of 10 mm (8,112 unknowns) took five
times the fill and twenty times the time (24 s instead of 1.2 s), and its rotations lost
five digits (2e-8 against the same column in units of the cell, rescaled; 1e-13 now); a
column of 3 × 3 × 4 curved octet cells (19,320 unknowns) took 125 times the fill and 52 s
instead of 0.05 s. The periodic cells, the interface problem of §210 solved
directly and the frames of §218 are factorized the same way.

**Periodic cells.** The effective stiffness of a periodic cell is that of the frame whose
nodes move by `Ex + w` and turn by `θ`, `w` and `θ` periodic, the nodes of opposite faces
identified and each strut once: `C_IJ = (1/V) Σ u_Iᵀ K_e u_J` in morphoGen's Voigt order
with engineering shears.

**Checked** (`tests/test_lattice_beams.py`, `tests/test_lattice_structures.py`): a uniform
strut in any direction is the exact two-node beam of the periodic frames
(`homogenization.frames`, §23, §45), with and without shear, to 1e-12; a clamped column of a custom cell under a tip force deflects
by `PL³/3EI + PL/κGA` to 1e-12, turns by `PL²/2EI`, its moment at the clamp `PL`, its
largest stress `PLr/I`, its compliance twice its energy; the joints of the centre of a
BCC cell, whose diagonals meet at 70.5°, are `√2 r` long, a free corner and aligned
struts have none, a rule `c r` is scaled to 90 % of the struts; the periodic cells of
cubic, BCC and octet struts without joints are morphoGen's periodic frames to 1e-12,
and with rigid ends of `c = 1` its frames with rigid joints; penalized cells are stiffer
and keep their cubic symmetry; the sensitivities of the compliance and of a displacement by its
adjoint against central differences (1e-5), and where the lengths tie, with gravity, the
derivative along the radii of a family together (1e-7); the merged nodes, shared
struts and their mean radii, the gradients, removed cells, random radii and nodes,
mappings (the seam of a closed cylinder merged) and trims (the struts cut on a sphere);
the factors of the stiffness of a column as sparse with cells of 0.01 as of 1, and those
of curved struts with their pivots on the diagonal.
