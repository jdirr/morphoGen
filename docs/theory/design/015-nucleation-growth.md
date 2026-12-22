# 15. Nucleation and growth (Johnson–Mehl–Avrami–Kolmogorov)

Nuclei appear in the untransformed volume, all at $t = 0$ with density $N$ (site
saturation) or at a constant rate $I$ per unit volume and time (continuous
nucleation), and grow at velocity $G$ with the shape $K$ of volume $c\,r^d$ at radius
$r$ ($c = \frac43\pi$, 8 and $\frac43$ for spheres, cubes and octahedra in 3D; $\pi$, 4
and 2 in 2D). The extended volume fraction counts overlaps and phantom nuclei:

$$X_{ext}(t) = N c (G t)^d \quad\text{or}\quad X_{ext}(t) = \frac{I c G^d t^{d+1}}{d+1},
\qquad X(t) = 1 - e^{-X_{ext}(t)}$$

(Kolmogorov 1937; Johnson & Mehl 1939; Avrami 1939–41): Avrami exponents $d$ and $d+1$.
After a complete transformation with continuous nucleation, the grain density is
$N_g = \int_0^\infty I e^{-a t^{d+1}} dt = I\,\Gamma\!\left(1 + \frac{1}{d+1}\right)
a^{-1/(d+1)}$ with $a = I c G^d / (d+1)$.

**Event-driven automaton.** A cell is transformed by the first grain reaching it, at
$t_i + \|x - x_i\| / G$ (norm of the growth shape, rotated by the grain orientation for
faceted grains). Grains are propagated from cell to neighbouring cell (26 neighbours)
in a priority queue ordered by arrival time, each carrying its nucleus. A grain is
star-shaped with respect to its nucleus (if $x$ is reached first by grain $i$, so is
every point of the segment from $x_i$ to $x$, by the triangle inequality), so the
propagation finds the first grain at every cell: arrival times equal the exact
distances (checked to round-off against a k-d tree). A nucleus whose cell is already
transformed is a phantom and is discarded.

Validation: transformed fractions within 0.01 of the Avrami law (site saturation and
continuous nucleation, 2D and 3D, faceted grains), Johnson–Mehl grain densities within
the statistical error.

**Grain growth** (Anderson, Srolovitz & Grest 1984): Monte Carlo Potts model with the
energy $E = \sum_{\langle ij \rangle} [g_i \ne g_j]$ over Moore neighbours. A cell
proposes the label of a random neighbour; the change is accepted if $\Delta E \le 0$, or
with probability $e^{-\Delta E / T}$. Cells are swept by colour classes (parity, and a
third colour for the last cell of odd periodic axes) in which no two cells are
neighbours, in parallel, with counter-based random numbers (results independent of the
number of threads). At $T = 0$ the energy never increases (tested); the mean grain size
grows as $t^{1/2}$.
