# 12. FFT solver on voxel images

Voxel images are homogenized under periodic conditions by an FFT-preconditioned solver
of the trilinear finite element discretization (Schneider, Merkert & Kabel 2017):

* each voxel is an 8-node hexahedron (2×2×2 Gauss points), so the discrete problem is
  that of voxel finite elements, without the ringing of the spectral (Moulinec–Suquet)
  discretization; pores have zero stiffness, no ersatz material is needed;
* the stiffness operator $K$ is applied matrix-free, node by node;
* the preconditioner is the inverse of the stiffness $K^0$ of a homogeneous reference
  medium on the same periodic grid: $K^0$ is a convolution, diagonal ($3\times3$ blocks)
  in Fourier space, inverted frequency by frequency with real FFTs; its Lamé
  coefficients are the means of the extreme coefficients of the phases;
* conjugate gradients on $K w = f$, from $w = 0$, to a relative residual of $10^{-8}$.

The number of iterations grows with the contrast between the phases (as its square
root at worst), not with the number of voxels. Loads that cancel to round-off (the
affine field solves the problem: homogeneous medium, laminate loaded along its
layers) are recognized and not iterated on. The solver is checked against a direct
solution of the same operator, against the Backus formulas for laminates, and for
translation invariance. Nonlinear behaviours along loading paths: §34; on the GPU: §35.
