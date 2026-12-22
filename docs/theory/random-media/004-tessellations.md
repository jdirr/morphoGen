# 4. Tessellations

* **Voronoi cells:** $C_i = \{x : |x - g_i| \le |x - g_j|\ \forall j\}$.
* **Laguerre (power) cells:** $C_i = \{x : |x-g_i|^2 - w_i \le |x-g_j|^2 - w_j\}$ with
  $w_i = r_i^2$. They are the Voronoi cells, restricted to $\mathbb R^3$, of the lifted
  points $(g_i, \sqrt{w_{max} - w_i}) \in \mathbb{R}^4$.
* **Poisson–Voronoi cells** (germ intensity $\theta$):
  * mean cell volume $1/\theta$;
  * $\mathrm{Var}(V)/\mathbb{E}[V]^2 = 0.1790$ (Gilbert 1962);
  * mean number of faces $2 + 48\pi^2/35 \approx 15.535$ (Meijering 1953);
  * boundary area per unit volume $S_V = \tfrac12 (256\pi/3)^{1/3}\,\Gamma(5/3)\,\theta^{1/3} \approx 2.910\,\theta^{1/3}$.
* **Mosaic random functions.** If each cell independently takes the value $Z_i$ (phase
  indicator, property), the integral range is the mean volume of the cell containing a
  given point: $A_3 = \mathbb{E}[V^2]/\mathbb{E}[V] = 1.179/\theta$ (Kanit et al. 2003).
