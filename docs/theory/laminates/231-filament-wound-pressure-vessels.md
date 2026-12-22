# 231. Filament-wound pressure vessels: netting, geodesic isotensoid domes and the burst of the wall (`laminates.vessels`)

A filament-wound vessel is a cylinder between two domes, wound on a liner with helical
layers that cross the domes and hoop layers on the cylinder.

**Netting.** The fibres alone carry the loads. A cylinder of radius `R` under the pressure
`p` carries `N_x = pR/2` along its axis and `N_y = pR` around it. Helical layers at `±α`,
`h_h` thick, and hoop layers `h_c` thick, their fibres at the stress `σ`, carry
`N_x = σh_h cos²α` and `N_y = σ(h_h sin²α + h_c)`:

$$h_h = \frac{pR}{2\sigma\cos^2\alpha},\qquad h_c = \frac{pR\,(2 - \tan^2\alpha)}{2\sigma},$$

the hoop layers vanishing at `tan²α = 2`, 54.74°.

**Geodesic isotensoid domes.** A fibre wound without slipping follows a geodesic of the
dome. Clairaut's relation `r sin α = r0` sets its angle to the meridian, `r0` the radius of
the polar opening where the fibres turn round. On the cylinder `sin α = r0/R`. The fibres
crossing a parallel are conserved, `2πr h cos α = const`, so the helical layer is
`h = h_h √(R² − r0²)/√(r² − r0²)` thick, thicker towards the opening.

The netting shell carries `N_φ = σh cos²α` along its meridians and `N_θ = σh sin²α` around
them, and an isotensoid dome keeps `σ` the same everywhere. At the opening the fibres turn
round and the shell has no meridional resultant, so the pressure on the boss is carried by
the boss. The equilibrium of the dome beyond a parallel, `2πr N_φ sin ψ = πp(r² − r0²)`
(`ψ` the angle of the normal to the axis), then gives, with `ρ = r/R` and `ρ0 = r0/R`,

$$\sin\psi = \frac{\rho\sqrt{\rho^2 - \rho_0^2}}{\sqrt{1 - \rho_0^2}},\qquad
\frac{dz}{dr} = -\tan\psi$$

(Vasiliev 2009). The meridian is flat at the opening and vertical at the cylinder. With
`1/R1 = cos ψ dψ/dr` and `R2 = r/sin ψ`, Laplace's equation `N_φ/R1 + N_θ/R2 = p` holds
exactly, and `R2/R1 = (2r² − r0²)/(r² − r0²)`: the dome is convex all along. Were the
pressure on the boss carried by the shell, its equilibrium would give
`R2/R1 = 2 − tan²α`: an inflexion where `tan α = √2`, and a meridian turning vertical again
before the opening.

The height, volume and area of the dome, and the volume of its helical layer, are
integrals over `ρ`. Their singularities at the cylinder and at the opening are removed by
`ρ = 1 − u²` and `ρ = ρ0 + v²`. Without an opening the height is
`R ∫₀¹ ρ²/√(1 − ρ⁴) dρ = R B(3/4, 1/2)/4 = 0.599 R`.

**The vessel.** `IsotensoidVessel` designs a vessel from the radius and length of its
cylinder, its polar openings, its burst pressure and its plies. It gives:
- the helical angle, geodesic on the cylinder;
- the netting thicknesses and their numbers of plies (pairs `±α`, rounded up);
- the dome, the volume, and the mass of the composite (the hoop layers stop at the
  cylinder);
- the wall of the cylinder as a laminate, whose first and last failures under `(pR/2, pR)`
  (curvatures held, §229) give the pressure at which its matrix cracks and its burst.

**A hydrogen tank** (`examples/isotensoid_tank.py`, [laminates.md](../../laminates.md) §4): 700
bar, a burst ratio of 2.25 (157.5 MPa), `R = 0.2` m, a cylinder 0.9 m long, `r0 = 0.04` m,
wound with T700S/epoxy.

| | |
|---|---|
| helical angle | 11.54° |
| netting thicknesses | helical 6.70 mm (46 plies of 0.15 mm), hoop 12.59 mm (84 plies) |
| domes | 116 mm high, 10.8 L each |
| volume | 134.7 L |
| composite | 35.0 kg on the cylinder, 7.0 kg on the domes |
| hydrogen at 70 MPa and 15 °C (40.172 kg/m³, NIST) | 5.41 kg, 11.4 % of the mass of hydrogen and composite |
| matrix cracking (first ply failure) | 66.8 MPa, just below the working pressure |
| burst (last ply failure) | 157.6 MPa, 1.001 of the design |
| wound with E-glass/MY750 | 101 kg of composite, burst 1.001 of the design |

The cracking at the working pressure is why tanks of this type need a tight liner. At the
burst every matrix has failed and the wall is a net of three families of fibres. That net
is statically determinate under `(N_x, N_y, N_xy)`, so the failure of the plies gives
netting back.

**Checked** (`tests/test_laminates.py`):
- the netting thicknesses carrying `pR/2` and `pR`, and no hoop layer at 54.74°;
- the height without an opening against `B(3/4, 1/2)/4` (10⁻⁹);
- along a meridian of 4001 points with `r0/R = 1/4`:
  - Clairaut's relation, `ψ` from 0 to 90°;
  - Laplace's equation of the netting resultants (2·10⁻³);
  - `R2/R1` against `(2r² − r0²)/(r² − r0²)` (2·10⁻³), the curvatures by finite
    differences;
  - the volume and the area of the dome against the integrals of its meridian (10⁻³);
- the tank: its geodesic angle, an even number of helical plies covering netting, its burst
  by the failure of its plies within 2 % above netting, its matrix cracking first, its
  volume, the parts of its mass, and glass over twice as heavy and bursting at netting too;
- the figures of the page.
