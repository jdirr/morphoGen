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
  $A_3 = \frac{1}{p q}\int_{\mathbb{R}^3} (C(h) - p^2)\,dh = \frac{q}{p}\int \left(e^{x(h)} - 1\right) dh$
  with $x(h) = \theta\,\mathbb{E}[K(h)]$. The integral of $x$ is $\theta\,\mathbb{E}[V^2]$, whatever
  the shape of the grains and their axes. That of $e^x - 1 - x$, which vanishes like $x^2$, is taken
  over the distances: eight Gauss–Legendre nodes in each of the pieces that end at the size of a
  grain, at twice and four times this size and so on, and at the largest extent of a grain
  (`theory.boolean_integral_range`). Where $m = \theta\,\mathbb{E}[V(K)]$ grains cover a point, $x$
  falls by one within about the size of a grain over $m$: the first piece ends there, those up to a
  grain at twice and four times this distance and so on. When $p \to 0$, $A_3$ tends to
  $\mathbb{E}[V^2]/\mathbb{E}[V]$, the grain volume for grains of one size (tested).
* **Random radii.** Expectations over the radius distribution are sums over the middles of $n = 96$
  equal parts of its probability (256 for $\mathbb{E}[V^2]$). The largest grains of a law without an
  upper bound (lognormal, gamma, Weibull, normal), a few in a hundred, bear much of the volume and
  nearly all of its square, which the integral range measures: $n/2$ nodes up to the largest radius
  that is drawn, the quantile $1 - 10^{-9}$, take the place of the last sixteenth of the parts, each
  with the probability of its part of the law and the mean of $R^3$ there. Against an independent
  integration over the radii that are drawn (the largest for all those beyond it), the integral
  range of lognormal spheres is right within 0.06 % for standard deviations up to 0.6 of the mean
  and 0.13 % for 1 (19 %, 64 % and 98 % too small without these nodes, for 0.375, 0.6 and 1). That
  of the law without a largest radius is 0.2 % larger for 0.6, 2.6 % for 0.8 and 14 % for 1: a
  volume that shows it holds $10^9$ grains.
* **Lists of measured sizes** count every value. Where the cost of an integral grows with the
  square of their number, or where it is that of a costly function, a long list or rule is cut into
  cells, and two sizes keep the number, the mean, the variance and the third moment of each cell
  (`distributions.grouped_sizes`).
* **Spheres:** $\mathbb{E}[V] = \frac43\pi\mathbb{E}[R^3]$ and $\mathbb{E}[S] = 4\pi \mathbb{E}[R^2]$.
* **Cylinders** of radius $r$ and length $\ell$:
  * flat caps: $V = \pi r^2 \ell$ and $S = 2\pi r \ell + 2\pi r^2$;
  * round caps: $V = \pi r^2\ell + \frac43 \pi r^3$ and $S = 2\pi r\ell + 4\pi r^2$.
