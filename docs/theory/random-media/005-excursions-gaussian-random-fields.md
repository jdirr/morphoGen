# 5. Excursions of Gaussian random fields

$Y$ is a stationary Gaussian field with unit variance and covariance
$\rho(h) = \exp(-h^2/2\ell^2)$, and the excursion is $A = \{Y > \lambda\}$.

* **Volume fraction:** $p = 1 - \Phi(\lambda)$.
* **Covariance:** $C(h) = P(Y(0) > \lambda, Y(h) > \lambda) = (1-\Phi(\lambda))^2 + \frac{1}{2\pi}\int_0^{\arcsin\rho(h)} e^{-\lambda^2/(1+\sin t)}\,dt$.
* **Specific surface** (Rice formula): crossings per unit length
  $\frac1\pi\sqrt{\lambda_2}\,e^{-\lambda^2/2}$ with $\lambda_2 = -\rho''(0) = 1/\ell^2$, hence
  $S_V = \frac{2}{\pi\ell}\, e^{-\lambda^2/2}$.

**Representation.** $Y(x) = \sum_{m \in H} A_m\cos(k_m\cdot x) + B_m\sin(k_m\cdot x)$, where:

* $k_m = 2\pi m / L$ are wave vectors of the generation box, kept in a half space and
  with $|k_m|\ell \le 6$;
* $A_m, B_m \sim \mathcal N(0, s_m^2)$ with $s_m^2 \propto e^{-|k_m|^2\ell^2/2}$, normalized
  so that $\sum s_m^2 = 1$.

The field is exactly periodic on the generation box and has the same values at any
resolution. Periodic boxes should be at least about 10 correlation lengths wide.
