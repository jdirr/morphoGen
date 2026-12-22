# 131. Periodic plates: their prestressed waves (`homogenization.bloch`, `homogenization.plates`)

**The geometric stiffness.** A prestress $\sigma^0$ — of membrane forces, moments, a change
of temperature or of content, the plate held or not (§128, §130) — adds its initial-stress
matrix to the stiffness of the Bloch waves of the cell, $(K + K_G(\sigma^0))\varphi =
\omega^2 M\varphi$ (`plate_band_structure(..., resultants=, temperature=, content=,
held=)`). Compressed, the plate's flexural waves soften, and their frequencies vanish
where it buckles: at a wave vector, the lowest $\omega^2$ under $\lambda$ times the
loading falls to zero at the load factor of §128, the same $K_G$; stretched, they stiffen
toward the waves of a membrane, $\omega^2 \approx N k^2/m$. In a laminate
(`laminate_waves`) the geometric stiffness $\int (k\cdot\sigma^0\cdot k) N N\,dz$ of each
layer adds to $K(k)$; for a homogeneous layer under $\sigma^0_{11}$ it is $\sigma^0_{11}
k^2/\rho$ times its mass, so that every wave has its $\omega^2$ shifted by
$\sigma^0_{11}k^2/\rho$ — the relation between the waves and the buckling of a uniform
plate that the vibration correlation of buckling uses, exact here. The homogenized plate
(`plate_waves`) adds $N{:}k\otimes k$ to the stiffness of its deflection: Kirchhoff's
flexural wave $\omega^2 = (Dk^4 + N{:}k\otimes k)/(m + Ik^2)$ with its rotary inertia,
zero at the factor of its global buckling (`homogenized_buckling`, the same rank-one
update of $K(k)$). Beyond the buckling the frequencies are imaginary, the modes unstable:
they are clipped to zero.

**The interface.** The tool *Plate waves*, option *prestressed plate*: its bands and the
waves of its homogenized plate under membrane forces, or held in its plane or flat under a
change of temperature or of content. The command `bands --plate` takes `--forces N11 N22
N12`, and `--temperature` with `--held plane` or `flat`.

**Checked** (`tests/test_plate_waves.py`). A homogeneous plate prestressed by half the
force of its buckling along $x$: the $\omega^2$ of every guided wave of its laminate
shifted by $\sigma k^2/\rho$ (to $10^{-6}$, the round-off of the small $\omega^2$ of the
flexural wave), the Bloch waves of its cell those of the laminate folded into its zone
within 2 × 10⁻³ (1 % for the flexural wave folded from $k - 2\pi/L$, whose wavelength is
the cell's); its homogenized plate Kirchhoff's $(Dk^4 + Nk^2)/(m + Ik^2)$ to $10^{-10}$,
compressed, unloaded and stretched; the flexural waves of the three zero at the load
factors of their buckling (their $\omega^2$ below $10^{-6}$ of the unloaded one); held in
its plane and heated, the waves of its laminate those of the equibiaxial compression; a
tension stiffens them. The tool *Plate waves*: the bands of a sandwich prestressed by a
compression, those of its cell (`tests/test_gui_tools_mechanics.py`); the
command `bands --plate --forces`, and `--temperature` with `--held`, its flexural wave
softened.
