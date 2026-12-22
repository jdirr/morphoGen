# 212. Rough struts (`lattices.roughness`)

A strut of length `L` and radius `r` has the surface `ρ = r₀ + h(s, θ)` (`s` along its
axis, `θ` around it),

$$h(s,\theta) = \sum_{m=0}^{M}\sum_{n=-N}^{N} a_{mn}\cos\!\left(\frac{2\pi m s}{L} + n\theta + \varphi_{mn}\right)\qquad(n \ge 1 \text{ for } m = 0),$$

`φ_mn` uniform in `[0, 2π)` and `a_mn = A ξ_mn |q_mn|^{−(1+H)}`, `ξ_mn` normal and `q_mn =
(2πm/L, n/r)`: the power spectral density `∝ |q|^{−2(1+H)}` of a self-affine surface of
Hurst exponent `H` (after the rough surfaces of Iteney et al. 2024), `A` set so that the
root mean square of `h` over the strut is `Sq` exactly, `Sq² = Σ a²/2`. Each strut draws
its field from the seed and its index, so that the images of a strut of a periodic cell
are the same. The volume of the strut is `πL(r₀² + Sq²)`: keeping the volume, `r₀ =
√(r² − Sq²)`, isolates the effect of the roughness; keeping the radius, `r₀ = r`, adds its
material. Spheres of the largest `r₀` of their struts fill the joints. On a grid of
voxels the function `ρ − r₀ − h` of each strut (where `0 ≤ s ≤ L`, negative inside) and
the distances to the spheres are reduced by their minimum: the phases (or a level set) of
the struts, periodic when the structure is (indices wrapped), for the FFT solver with
the pores void.

**Checked** (`tests/test_lattice_roughness.py`): the heights of a strut have the root mean
square `Sq` (2 %) and a zero mean, and are periodic along it; with `Sq = 0` the images are
the voxelization of the struts with round caps, periodic or not; keeping the volume keeps
the density of the voxels within the resolution; the rough BCC cell (`Sq = r/4`) is softer
than the smooth one, `E1` 3 % lower at least, at the same density (6 %, the voxels as
large as the roughness).
