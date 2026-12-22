# 66. Scalar Bloch waves (`homogenization.bloch`)

A field that obeys `div(a grad u) + ω² b u = 0` has the Bloch problem of §44 with one
unknown per node, the stiffness of the coefficient `a` (that of the conduction problems)
and the consistent mass of `b`:

| waves | field | `a` | `b` |
|---|---|---|---|
| `acoustic` | pressure of a fluid | `1 / ρ` | `1 / K` |
| `shear` | antiplane displacement | `μ` | `ρ` |
| `tm` | electric field `E_z` | `1 / μ_m` | `ε` |
| `te` | magnetic field `H_z` | `1 / ε` | `μ_m` |

The last three are the waves of a medium invariant along an axis, with wave vectors in
its plane (a cell one voxel thick): the two polarizations of the light of photonic
crystals of rods and of holes decouple into two scalar problems (`band_structure`
refuses them a cell that varies along the axis or a wave vector out of its plane); in
three dimensions the shear waves are those of the elastic solid (§44) and light is the
vector wave of §69. A phase whose `a` is zero is left
out of the mesh, its boundary free of flux: the rigid scatterers of a sonic crystal, the
perfect conductors of `te` waves. At long wavelengths the first band is that of the
homogenized medium, `ω² = k · a* · k / <b>` (`long_wavelength_speeds`): for a mixture of
fluids, Wood's law `1 / K* = <1 / K>` with the effective density tensor `(a*)⁻¹`.

Checked: two fluids in layers against the exact dispersion `cos(qd) = cos(ω d1 / c1)
cos(ω d2 / c2) − ½ (Z1 / Z2 + Z2 / Z1) sin(ω d1 / c1) sin(ω d2 / c2)` (residuals 1e-7,
2e-4 and 6e-4 for the first three bands on 16 voxels, 10-node elements), the edges of
its first gap (1e-3) and Wood's law (1e-9); the antiplane shear waves of a homogeneous
solid against the transverse branch of its elastic waves; alumina rods (`ε = 8.9`,
radius `0.2 a`) on a square lattice, whose TM gap is found from 0.323 to 0.443 on 16²
voxels and from 0.319 to 0.437 on 24² (0.32 to 0.44 in Joannopoulos et al. 2008), with
no TE gap; rigid cylinders in air, which slow the sound to `c0 / √(1 + f)` at long
wavelengths (0.9107 for 0.9150, the cylinders drawn in voxels).
