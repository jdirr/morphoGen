# 34. Loading paths on voxel images: the nonlinear FFT solver (`homogenization.fft_nonlinear`)

**Discretization.** The voxels are the trilinear hexahedra of the FFT solver (§12); their
$2\times2\times2$ Gauss points are the integration points of the behaviours (§31–33). The
unknowns of a step are the periodic nodal fluctuation $w$ (three per voxel) and the
components $E_U$ of the macroscopic strain prescribed as stresses, with the equations of
the periodic element (§31): $R_w = \sum_e \int B^T\sigma = 0$ and
$R_E = \int\sigma\,dV - V\Sigma_U = 0$. Pores have no integration points: as in the
linear solver, no ersatz material is needed.

**Newton–Krylov.** The iterations are those of §31 (condensation of the macroscopic
block, inexact corrections, $Y = K_{ww}^{-1}K_{wE}$ refreshed after slow iterations, line
search, division of the steps), shared with the finite elements; only the linear solver
differs. Each system $K_t\,x = b$ is solved by conjugate gradients preconditioned by the
inverse of the stiffness $K^0$ of a homogeneous elastic reference medium, applied in
Fourier space (§12; the preconditioner is built once per path), from the previous $Y$ for
the macroscopic coupling (Gélébart & Mondon-Cancel 2013; Kabel, Böhlke & Schneider 2014).
$K_t$ is applied without assembly: the stress increments $C_t : B\,v$ at the 8 points of
each voxel, then the nodal forces gathered node by node (no atomic operations). The point
tangents of laws that are all symmetric are symmetrized (§31), so that conjugate
gradients apply while they are positive definite; full ones are solved by GMRES (below,
the composite of this paragraph forced onto the symmetrized tangents). Softening points
make them indefinite (a GTN matrix with a weak
hardening above a stress triaxiality of about 4: its voids grow faster than the matrix
hardens), and $K_t$ with them: the conjugate gradients meet a direction of negative
curvature, $p^T K_t\,p \le 0$, and their iterate may then leave a residual larger than
the right-hand side (78 times on a porous composite whose lateral strains are held).
MINRES (Paige & Saunders 1975), which minimizes the residual for a symmetric indefinite
operator with the same positive definite preconditioner, then takes over from that
iterate or from zero, whichever is better; it stops on the residual in the norm of the
preconditioner and checks the Euclidean one, starting again while it is above the
tolerance. On $8^3$ voxels of that composite (stiff spheres in GTN with a nucleation, a
uniaxial strain of 2 %) the solves converge, no step is divided (two were) and the
Newton iterations fall from 55 to 50; on $16^3$ voxels from 91 to 84 with five
divisions instead of six, for twice the linear iterations. Positive definite tangents
keep the conjugate gradients alone. The reference medium (the means of the extreme
elastic moduli) is the best of those tried on that composite: a shear modulus halved or
quartered, a doubled $\lambda_0$ or the moduli of the matrix alone take 10 to 30 % more
linear iterations for the same Newton iterations. The divided steps of its path come
from the line search: at the softening points the Newton corrections reach tens of
times the converged strains (159 % where 5 % is reached), beyond the six halvings of
the correction, and the local integration fails there; ten halvings spare one division
of five for twice the linear iterations. The damage localizes, as GTN does without an
internal length (its solutions depend on the voxels), which the micromorphic damage of
§50 regularizes. The translations
(the kernel of $K_t$) are removed by the zero frequency of the preconditioner; the
right-hand sides lose the round-off of their mean, and nodal forces below $10^{-12}$ of
the norm of their contributions (uniform stresses: a homogeneous medium) are zero.

**Full tangents: GMRES.** With the full tangents of §31 the operator $K_t$ is not
symmetric (the terms that B-bar and F-bar add are, being those of an energy) and its
corrections are solved by GMRES (Saad & Schultz 1986),
preconditioned on the right by the same Fourier inverse of $K^0$ (on the GPU too, its
basis in the memory of the GPU): the residual it minimizes over each Krylov space is that
of the system, which stops it at the relative residual of the conjugate gradients. The
basis is orthogonalized by classical Gram–Schmidt (one sweep of the basis for all the dot
products of a vector, summed by blocks of fixed size so that the sums do not depend on
the threads), passed again where it cancels most of the vector (Daniel, Gragg, Kaufman &
Stewart 1976: twice is enough), and the method restarts after 50 iterations
(`solvers.GMRES_RESTART`: 51 vectors of the nodal unknowns, 1.2 kB per voxel, the size
of the arrays of one or two of its 8 points). Its restarts are deflated (Morgan 2002,
GMRES-DR; `solvers.GMRES_DEFLATE`): the next cycle starts from the harmonic Ritz vectors
of the 20 harmonic Ritz values of least modulus, the eigenvectors of
$H_m + h_{m+1,m}^2 H_m^{-T} e_m e_m^T$ ($H_m$ the square part of the Hessenberg matrix
$\bar H_m$ of the cycle; a complex pair kept whole by the real and imaginary parts of its
vectors), and from the residual of the cycle, to which their harmonic residuals are all
parallel, so that the Arnoldi relation holds on them: with $P_{k+1}$ the orthonormal
basis of the $k$ vectors and of the residual in the coordinates of the cycle and
$W_{k+1} = V_{m+1} P_{k+1}$, $A M^{-1} W_k = W_{k+1}\,P_{k+1}^T \bar H_m P_k$ ($A$ the
tangent, $M^{-1}$ the preconditioner). The approximate eigenvectors of the eigenvalues
nearest zero, which a plain restart loses and the next cycle must find again (restarted
GMRES stalls on them), stay in the space. The first block of the Hessenberg matrix of a
deflated cycle is full (factorized by Householder reflections, its next columns by
rotations), and the kept vectors replace the first ones of the basis, combined in place
(on the GPU one thread per component, the sums in the order of the basis): the memory is
that of the plain restarts. A solve that does not restart is that of the plain GMRES to
the bit; after deflated restarts the residual that reaches the tolerance is computed
again (one product) and a plain cycle follows if it is above it. GMRES was chosen over
BiCGSTAB: each of its
iterations is one product by the tangent and one by the preconditioner, and the residual
it reaches is the least over the space they span, while BiCGSTAB takes two of each per
iteration with no such optimality. On the nearly symmetric operators of morphoGen's laws
GMRES takes about as many products as the conjugate gradients of the symmetrized
operator, for the same Newton iterations (2,235, 1,129 and 1,250 against 2,414, 1,174 and
1,338 on a GTN composite in tension, an Armstrong–Frederick composite and a polycrystal
with slip hardening, $8^3$ voxels), and BiCGSTAB 1.3 to 1.4 times more than GMRES (3,145,
1,498 and 1,793; 1,061 against 819 for the recurrent network of §31); GMRES does not
break down, its residual decreases monotonically, and it is to nonsymmetric operators
what MINRES is to the symmetric indefinite ones. Plain restarts cost where the solves
need hundreds of iterations: at the softening points of a Rousselier matrix around stiff
spheres ($8^3$ voxels, a triaxial strain), restarted GMRES takes 54,025 products with 30
vectors, 41,068 with 50 and 19,149 with 120 (twelve solves stalling above their
tolerance with 50), BiCGSTAB 29,679, the conjugate gradients and MINRES on the
symmetrized tangents 9,763, for the same Newton iterations (89 and 87). With deflated
restarts GMRES takes 11,064 products with 50 vectors (13,309 keeping 10 of them, 10,049
keeping 30; 16,074 with 30 vectors keeping 10), no solve stalling, along the same curve:
21 s instead of 48 s on the CPU (12 s for the conjugate gradients), 45 s instead of 175 s
on the GPU (29 s), the same 11,064 products there (47,072 with plain restarts); on $6^3$
voxels 3,792 against 6,919, and 4,454 for the conjugate gradients. An iteration of GMRES
costs more than one of the conjugate gradients, its Gram–Schmidt passes growing with the
basis: 1.3 ms with plain restarts and 1.5 ms with deflated ones against 0.8 ms on $8^3$
voxels, 9.3 and 10.4 ms against 6.5 ms on $24^3$ voxels (the threads sweep vectors of two
blocks or more: 15.7 and 21.9 ms on one thread).

**Recycling.** From the first solve of a path that restarts on, GMRES recycles the space
of its last deflated restart from a solve to the next (GCRO-DR: Parks, de Sturler, Mackey,
Johnson & Maiti 2006; `solvers.Recycling`): the vectors $U$ of the harmonic Ritz values of
least modulus and their images $C = A M^{-1} U$, orthonormal, which the Arnoldi relation
of that restart gives without a product. Each later solve projects its residual out of
$C$, builds the Krylov vectors $V$ of $(I - CC^T)\,A M^{-1}$ (orthogonal to $C$ by the
same Gram–Schmidt passes, whose coefficients on $C$ complete the matrix of the cycle) and
minimizes the residual over $[U, V]$: the least squares problem of GMRES, with a diagonal
first block (the inverse norms of $U$) and the same rotations. Each of its full cycles
keeps the harmonic Ritz vectors of $[U, V]$ with respect to its images (the solutions of
$G^T G z = \theta\, G^T W^T V z$, $G$ the matrix of the cycle from $[U, V]$ to its image
space $W$), combined in place with their images and the residual that starts the next
cycle ($m + k + 2$ vectors at most, 72 instead of 51; $2k = 40$ kept between the solves).
The columns of $Y$ reuse the images of the correction of their tangent; a new tangent
computes them again ($k = 20$ products) if the last solve filled a cycle, and drops the
space otherwise, so that the solves of a path that never restart are those of GMRES-DR to
the bit and cost nothing more (the learned laws, the other laws of morphoGen). On $8^3$
voxels the Rousselier composite takes 8,678 products instead of 11,064 (9,763 for the
conjugate gradients and MINRES), for the same 89 Newton iterations and curve, 14.1 s
instead of 17.2 s on the CPU and 40.1 s instead of 50.2 s on the GPU (the same products):
its columns of $Y$ take 27 to 240 iterations instead of 88 to 454, the corrections of new
tangents about as many; the localizing GTN composite above 3,312 instead of 4,263 (53
Newton iterations instead of 61, the same solution; 6.1 s instead of 7.2 s, 16.0 s instead
of 17.7 s on the GPU); on $6^3$ voxels 3,380 instead of 3,792 (23 solves recycled, 121
products for the images). Recycling only between the solves of a same tangent (no image
computed again) takes 8,510 and 3,775 products on $8^3$ voxels.

**Stagnation.** On $16^3$ voxels the deflation barely helped (55,869 products against
56,871 with plain restarts, 54,804 with 100 vectors keeping 40): 31 solves ran to their
1,320 iterations above their tolerance, all in one step, the third (from 0.4 to 0.6 % of
strain), whose 25 Newton iterations decreased the residual by a fifth before it was
divided: 41,000 of the products. The tangents of that step are beyond the Krylov solvers:
the preconditioned operator has dozens of eigenvalues of both signs near zero (34 of the
harmonic Ritz values of 400 Arnoldi iterations have negative real parts, about 10 of 600
on $8^3$ voxels; the least in modulus $1.2\cdot10^{-3}$, the largest 1.3), and its
symmetric part as many. GMRES without restart reaches the tolerance $10^{-2}$ of a
correction after 1,535 iterations and not the $3\cdot10^{-4}$ of a column of $Y$ in 3,000;
GMRES-DR(80, 30) and (100, 40) stagnate at $1.3$ and $1.2\cdot10^{-2}$ (the restart length
is not the cause); MINRES on the symmetrized tangent takes 2,600 iterations to $10^{-2}$,
and its solution leaves 11 % of the residual of the full one (a fallback to it would not
pay); reference media of halved or quartered moduli, or of other ratios, change MINRES by
$-2$ to $+16$ % and leave GMRES-DR at 1.6 to $2.0\cdot10^{-2}$ (the indefiniteness lies in
the softening voxels, which a homogeneous medium does not see); recycling does not help
either. The conjugate gradients and MINRES stall there too (14 solves at 1,320
iterations), that path leaving the step after 8 Newton iterations at a failed local
integration. Along the paths GMRES therefore stops a solve whose residual has not halved
over its last 8 cycles (`solvers.GMRES_STAGNATION`, 240 iterations: on these composites it
stops the 35 solves that would end at their 1,320 iterations, after about 300, and none of
the 95 that converge after restarts, up to 528 iterations; 6 cycles would stop three of
these, 3 cycles eight), an inexact correction, and a step whose GMRES corrections stop
above their tolerance at three Newton iterations in a row is divided
(`nonlinear._STALLED`). On $16^3$ voxels the Rousselier composite then takes 14,947
products instead of 55,869, for the same Newton iterations (127 and 128), divided steps
(9) and curve (to $6\cdot10^{-7}$), against 35,244 for the conjugate gradients and MINRES
(without dividing the steps 22,291, and 22,273 without recycling; with recycling alone
47,395): 106 s instead of 819 s on the CPU (8 threads, on a machine shared with another
job), 76 s instead of 508 s on the GPU (the same 14,947 products; 54,380 for GMRES-DR
there). The GTN composite takes 8,887 instead of 13,655 (13,430 for the conjugate
gradients, which reach the same curve on that grid; without dividing the steps 11,593,
with recycling alone 10,697), 63 s instead of 87 s on the CPU and 101 s instead of 133 s
on the GPU. Larger steps reproduce the stall on coarser grids: in four increments the
Rousselier composite takes 7,501 products instead of 19,028 on $6^3$ voxels (21,293 for
the conjugate gradients and MINRES, the same divided steps and stresses to $10^{-7}$;
8,522 without recycling, 12,740 with recycling alone) and 13,948 instead of 24,692 on
$8^3$ voxels (28,672), for the same Newton iterations and divided steps.

The softening GTN composite above bifurcates at its third step (a strain of 0.6 %): from
the same converged state, the symmetrized and the full tangents reach two solutions of
the same increment, their residuals $2.5\cdot10^{-7}$ and $2.6\cdot10^{-7}$ of the nodal
forces (the tolerance $10^{-6}$; $4.4\cdot10^{-9}$ and $3.6\cdot10^{-9}$ with a tolerance
of $10^{-8}$, where the paths part at the same step towards the same two solutions),
their fluctuations 60 % apart and their stresses 1.1 %. The symmetric part of the
tangent operator of the fluctuations is positive definite at the solution of the
symmetric path (its least eigenvalue, the translations aside, $1.0\cdot10^{-3}$ of the
largest) and has a negative eigenvalue at that of the full one ($-3.0\cdot10^{-3}$, a
real eigenvalue of the full operator too): the symmetric path finds the stable solution,
GMRES on the full tangents an unstable equilibrium, which a minimal residual does not
tell apart. Each path then stays on its branch ($\Sigma_{11}$ = 694 and 715 MPa at 2 %,
the stresses 4.6 % apart). By default `auto` symmetrizes these tangents ($a \le
3.8\cdot10^{-3}$ for the matrix, $1.7\cdot10^{-3}$ for the whole, §31) and follows the
stable branch.

**Locking: B-bar and F-bar.** A fully integrated trilinear voxel has 8 volumetric
constraints for about 3 degrees of freedom: it locks under isochoric plastic flow. Elastic
cubes (21.6 %, $E = 400$ GPa) in a plastic matrix ($E = 70$ GPa, $R_0 = 100$ MPa,
$H = 200$ MPa) pulled to 2 % carry $\Sigma_{11} = 358$ MPa on $10^3$ voxels and 231 MPa on
$20^3$ voxels with full integration, against 166 and 163 MPa with quadratic tetrahedra of
the same geometry ($10^3$ and $15^3$ cells). By default (`integration: bbar`) the
volumetric part of the measures is averaged over each voxel:

* in small strains (B-bar, Hughes 1980), $\bar\varepsilon = \varepsilon +
  \tfrac13(\langle\mathrm{tr}\,\varepsilon\rangle_e - \mathrm{tr}\,\varepsilon)\,1$ at each
  point, $\langle\cdot\rangle_e$ the mean over the 8 points of the voxel;
* in finite strains (F-bar, de Souza Neto, Perić, Dutko & Owen 1996),
  $\bar F = \alpha F$ with $\alpha = (\bar J/J)^{1/3}$ and $\ln\bar J = \langle\ln
  J\rangle_e$: the trace of the logarithmic strain is averaged, which is B-bar in the
  logarithmic strain space.

The forces are the derivatives of the energy $\Pi(u) = \sum_g w_g\,W(\bar F_g(u))$ (the
variational form), so that the tangent is its second derivative, symmetric with symmetric
point tangents. The stresses of the points are replaced by their conjugates: in small
strains $s + \langle p\rangle_e 1$ (the deviator of the point, the mean pressure of the
voxel); in finite strains

$$P^* = \alpha\bar P + (\langle\tau\rangle_e - \tau)\,F^{-T},\qquad \tau = \tfrac13\alpha\,
\bar P : F,$$

$\bar P$ being the stress of the behaviour at $\bar F$ and $\tau$ the Kirchhoff pressure.
Their derivatives in a direction $\delta u$ are, with $c = F^{-T}:\delta F$,
$\delta\alpha = \tfrac13\alpha(\langle c\rangle_e - c)$ and
$\delta\bar F = \alpha\,\delta F + \delta\alpha\,F$,

$$\delta P^* = \delta\alpha\,\bar P + \alpha\,\mathbb A : \delta\bar F + (\langle\delta\tau
\rangle_e - \delta\tau)\,F^{-T} - (\langle\tau\rangle_e - \tau)\,F^{-T}\delta F^T F^{-T},
\quad \delta\tau = \tfrac13\big(\delta\alpha\,\bar P : F + \alpha\,(\mathbb A:\delta\bar
F) : F + \alpha\,\bar P : \delta F\big).$$

The macroscopic stress is the mean of the conjugate stresses (in small strains their
means over each voxel are those of the stresses of the points). With B-bar the composite
above carries 170, 161 and 157 MPa on $10^3$, $20^3$ and $30^3$ voxels (F-bar: 166, 157
and 153 MPa of nominal stress), converging as the quadratic tetrahedra do.
`integration: full` keeps the discretization of the linear solver: with linear behaviours
one path then reaches the condensed linear solution.

**Validation.** The tangent applied matrix-free, its coupling with the macroscopic strain
and the macroscopic tangent match finite differences of the forces and of the integral of
the stress to $10^{-6}$ (small and finite strains, B-bar, F-bar and full integration, an
anisotropic heterogeneous image), and the operator is symmetric to $10^{-10}$. With the
full tangents of a GTN matrix in a plastic state, the operator, the coupling and
$K_{Ew}$ (the derivative of the integral of the stress by the fluctuation, voxels and
finite elements) match finite differences to $10^{-6}$, the operator and the coupling not
symmetric. The full tangents of every law on the GPU are those of the CPU to $10^{-10}$,
and its GMRES follows the CPU's along paths (Armstrong–Frederick composites in small and
finite strains, the recurrent network) to $10^{-6}$ of the stresses. A
homogeneous image follows its material point to $2\cdot10^{-6}$ of the stresses (von
Mises along a cyclic path mixing a strain, a shear stress and a change of temperature;
single crystals in small and finite strains). With full integration and linear
behaviours, a path gives the condensed linear FFT solution of a porous random image to
$10^{-9}$. A periodic laminate of voxels follows its exact layer solution to
$5\cdot10^{-8}$ of the stresses. A voxel polycrystal has its flow stress between the
Sachs and Taylor estimates, and in finite strains a uniaxial Cauchy stress (the other
components below $10^{-6}$ of it) and rotating lattices.

**Cost.** A Voronoi polycrystal of 12 grains on $24^3$ voxels (110,592 points, 41,477
unknowns) pulled to 2 % in 20 steps with crystal plasticity in small strains takes 65
Newton iterations, 2,277 conjugate gradient iterations (about 30 per solve) and 25 s on 20
threads (Intel i9-13900H); the integration of the crystals takes about half of it, the
products of the tangent a fifth, the FFTs a twentieth. The template
`homogenization_crystal_plasticity_fft` (20 grains, $24^3$ voxels, finite strains, 50
steps to 5 %) takes 149 Newton iterations, 3,535 conjugate gradient iterations and 90 s,
without any divided step. The memory is that of the points (the measure of strain, the
stress, the tangent and twice the internal variables): about 1 kB per point for a crystal
with 12 slip systems in small strains and 1.8 kB in finite strains, 8 points per voxel
(about 2 GB for $64^3$ voxels in small strains).
