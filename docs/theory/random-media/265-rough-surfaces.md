# 265. Rough surfaces: shot peening and electro-discharge texturing (`examples/rough_surfaces.py`)

Two textures of surfaces made by random impacts (Jeulin 2021, §9.10.1 and §13.4):
- **shot peening**: the map of the largest Hertz pressure (9.30)–(9.32) after `N` impacts per
  unit area is a Boolean random function of half ellipsoids, of law `exp(−N π a² (1 − (p /
  p0)²))` (9.6 in the plane): the simulations follow it after 100 to 3000 impacts (0.488
  against 0.493 at `p = 0.8 p0` after 1000 impacts);
- **electro-discharge texturing**: each arc digs a crater and raises its rim on the same point,
  `Z_{t+dt} = [Z_t ∧ Z'_1] + Z'_2` (13.27), the rim `k d exp(−β d²)` of (9.33) holding the
  volume of the crater. The variogram of the heights overshoots its sill (the hole effect of
  Fig. 13.11) by 14 % on Poisson points and 29 % on hard-core points: the rims cause it, and
  the hard core of the book's final model adds to it. The book says Poisson points cannot show
  it.

The book's (9.30)–(9.31) give `p0 = E a / Rb`, Hertz's contact `2 E* a / (π R)`.
