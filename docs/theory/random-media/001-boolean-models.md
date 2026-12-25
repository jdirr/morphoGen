# 1. Boolean models

A Boolean model is the union $A = \bigcup_i (x_i + K_i)$ of random grains $K_i$
implanted on a Poisson point process $\{x_i\}$ of intensity $\theta$. Its Choquet
capacity is $T(B) = 1 - \exp(-\theta\,\mathbb{E}|K \oplus \check B|)$ (Matheron 1975).

* **Volume fraction:** $p = 1 - q$ with $q = \exp(-\theta\,\mathbb{E}[V(K)])$. Given
  $p$, morphoGen uses $\theta = -\ln(1-p)/\mathbb{E}[V(K)]$.
* **Specific surface** (convex grains): $S_V = \theta\, q\, \mathbb{E}[S(K)]$.
* **Covariance:** $Q(h) = P(x \notin A, x + h \notin A) = q^2 \exp(\theta\, \mathbb{E}[K(h)])$,
  where $K(h) = |K \cap (K + h)|$ is the geometric covariogram of the grain. Then
  $C(h) = P(x \in A, x+h \in A) = 1 - 2q + Q(h)$. For a sphere of radius $R$,
  $K_R(h) = \frac{\pi}{12}(4R + h)(2R - h)^2$ for $h < 2R$, and 0 beyond.
* **Integral range** of the indicator:
  $A_3 = \frac{1}{p q}\int_{\mathbb{R}^3} (C(h) - p^2)\,dh = \frac{q}{p}\int_0^{2R_{max}} 4\pi h^2 \left(e^{\theta \mathbb{E}[K(h)]} - 1\right) dh$.
  When $p \to 0$, $A_3$ tends to the grain volume (tested).
* **Random radii.** Expectations over the radius distribution are sums over the middles of $n = 96$
  equal parts of its probability. The largest grains of
  a law without an upper bound (lognormal, gamma, Weibull, normal), a few in a hundred, bear much of
  the volume and nearly all of its square, which the integral range measures: $n/2$ nodes up to the
  largest radius that is drawn, the quantile $1 - 10^{-9}$, take the place of the last sixteenth of
  the parts, each with the probability of its part of the law and the mean of $R^3$ there. Against
  an independent integration, the integral range of lognormal spheres is right within 0.2 % for
  standard deviations up to 0.6 of the mean and 0.6 % for 1 (19 %, 64 % and 98 % too small without
  these nodes, for 0.375, 0.6 and 1). The covariogram of a cylinder needs every pair of a radius and
  a length: their sums are grouped into 64 radii and 32 lengths (`distributions.grouped_sizes`).
  Each group holds an equal share of $\mathbb{E}[R^2]$ and $\mathbb{E}[R^6]$, and two sizes keep
  its number, mean, variance and third moment. The integral range is then within 0.6 % for standard
  deviations up to the mean, for both kinds of caps and lengths of 0.5 to 50 radii. Lists of
  thousands of measured sizes are grouped likewise.
* **Spheres:** $\mathbb{E}[V] = \frac43\pi\mathbb{E}[R^3]$ and $\mathbb{E}[S] = 4\pi \mathbb{E}[R^2]$.
* **Cylinders** of radius $r$ and length $\ell$:
  * flat caps: $V = \pi r^2 \ell$ and $S = 2\pi r \ell + 2\pi r^2$;
  * round caps: $V = \pi r^2\ell + \frac43 \pi r^3$ and $S = 2\pi r\ell + 4\pi r^2$.
