"""Rough surfaces by random functions: shot peening and electro-discharge texturing (Jeulin
2021, §9.10.1 and §13.4).

1. **Shot peening** (§9.10.1, p. 290-292): balls of radius ``Rb`` hit a surface at random.
   Hertz's theory gives the radius ``a`` of the contact and the largest pressure ``p0`` of
   each impact (9.30, 9.31) and the pressure ``p(r) = p0 sqrt(1 - (r/a)^2)`` under it (9.32).
   The map of the largest pressure after ``N`` impacts per unit area is a Boolean random
   function of these half ellipsoids, of law ``P(Z < p) = exp(-N π a^2 (1 - (p/p0)^2))`` (9.6
   in the plane): the script sets it against simulations after 100 to 3000 impacts, as Fig.
   9.5 does.
2. **Electro-discharge texturing** (§13.4, p. 499-502): each arc digs a crater and raises its
   rim on the same point, ``Z_{t+dt}(x) = [Z_t(x) ∧ Z'_1(x - x_k)] + Z'_2(x - x_k)`` (13.27),
   the rim ``k d exp(-β d^2)`` at the distance ``d`` beyond the crater (the rims of the
   roughness transfer, 9.33), ``k`` such that the rim holds the volume of the crater. The
   script measures how far the variogram of the heights overshoots its sill (the hole effect
   of Fig. 13.11) on Poisson points and on hard-core points, the craters kept a diameter
   apart, as many arcs on each: the rims already make it overshoot on Poisson points, and
   the hard core makes it overshoot more.

Usage: python examples/rough_surfaces.py   (about twenty seconds)
"""

import math
import time

import numpy as np

start = time.time()
rng = np.random.default_rng(2021)

# -- 1. shot peening: Hertz pressures under random impacts ---------------------------------
# steel balls on steel (SI units): radius, density, velocity, effective stiffness
Rb, rho, V, E = 0.3e-3, 7800.0, 50.0, 115e9
a = Rb / (2.5 * math.pi * rho * V**2 / E) ** -0.2  # (9.30): a = (5/2 π ρ V^2 / E)^(1/5) Rb
p0 = (2.5 * math.pi * rho * V**2 * E**4) ** 0.2  # (9.31)
print(f"shot peening: contact radius {a * 1e6:.1f} um, largest pressure {p0 / 1e9:.2f} GPa")
n, side = 512, 40.0 * a  # a periodic square of 40 contact radii
h = side / n
x = (np.arange(n) + 0.5) * h
X, Y = np.meshgrid(x, x, indexing="ij")
levels = np.array([0.2, 0.5, 0.8, 0.95]) * p0
for impacts in (100, 1000, 3000):
    Z = np.zeros((n, n))
    for cx, cy in rng.random((impacts, 2)) * side:  # the BRF: the supremum of the caps
        w = math.ceil(a / h) + 1
        i0, j0 = int(cx / h), int(cy / h)
        ii = np.arange(i0 - w, i0 + w + 1) % n
        jj = np.arange(j0 - w, j0 + w + 1) % n
        dx = (x[ii] - cx + side / 2) % side - side / 2
        dy = (x[jj] - cy + side / 2) % side - side / 2
        r2 = dx[:, None] ** 2 + dy[None, :] ** 2
        cap = p0 * np.sqrt(np.maximum(1.0 - r2 / a**2, 0.0))
        Z[np.ix_(ii, jj)] = np.maximum(Z[np.ix_(ii, jj)], cap)
    theta = impacts / side**2
    law = np.exp(-theta * math.pi * a * a * (1.0 - (levels / p0) ** 2))
    measured = [(Z < level).mean() for level in levels]
    print(
        f"  {impacts:5d} impacts: P(Z < p) at p/p0 = 0.2, 0.5, 0.8, 0.95: "
        + ", ".join(f"{m:.3f} ({t:.3f})" for m, t in zip(measured, law, strict=True))
    )

# -- 2. electro-discharge texturing: craters and rims in turn -------------------------------
n, side = 384, 48.0
h = side / n
x = (np.arange(n) + 0.5) * h
R, depth, beta = 1.5, 0.6, 1.2  # crater radius and depth, decay of the rim
d = np.linspace(0.0, 6.0, 2001)
rim_unit = d * np.exp(-beta * d * d)  # the rim (9.33) beyond the crater, k = 1
crater_volume = math.pi * R * R * depth / 2.0  # a paraboloidal dish
k = crater_volume / np.trapezoid(2.0 * math.pi * (R + d) * rim_unit, d)


def texture(points):
    Z = np.zeros((n, n))
    w = math.ceil((R + 6.0) / h) + 1
    for cx, cy in points:
        i0, j0 = int(cx / h), int(cy / h)
        ii = np.arange(i0 - w, i0 + w + 1) % n
        jj = np.arange(j0 - w, j0 + w + 1) % n
        dx = (x[ii] - cx + side / 2) % side - side / 2
        dy = (x[jj] - cy + side / 2) % side - side / 2
        r = np.sqrt(dx[:, None] ** 2 + dy[None, :] ** 2)
        crater = -depth * (1.0 - (r / R) ** 2)  # below the mean surface
        crater = np.where(r < R, crater, np.inf)
        beyond = np.maximum(r - R, 0.0)
        rim = np.where(r >= R, k * beyond * np.exp(-beta * beyond**2), 0.0)
        block = Z[np.ix_(ii, jj)]
        Z[np.ix_(ii, jj)] = np.minimum(block, crater) + rim  # (13.27)
    return Z


def hard_core(count, gap):
    """Poisson points thinned in their order: each kept if no kept point is within ``gap``."""
    pts = []
    for p in rng.random((count, 2)) * side:
        if all(np.hypot(*((p - q + side / 2) % side - side / 2)) >= gap for q in pts[-400:]):
            pts.append(p)
    return np.array(pts)


def variogram(Z, lags):
    return np.array([0.5 * np.mean((np.roll(Z, -m, axis=0) - Z) ** 2) for m in lags])


repulsed = hard_core(4000, 2.0 * R)  # saturated near 0.55 of the surface by craters
poisson = rng.random((len(repulsed), 2)) * side  # as many arcs
lags = np.arange(1, 64)
for name, points in (("Poisson", poisson), ("hard core", repulsed)):
    Z = texture(points)
    g = variogram(Z, lags)
    sill = Z.var()
    peak = int(np.argmax(g))
    print(
        f"electro-discharge texture on {name} points ({len(points)} arcs): mean height "
        f"{Z.mean():+.3f}, sill {sill:.4f}, largest variogram {g[peak]:.4f} at "
        f"{lags[peak] * h:.2f} ({g[peak] / sill:.3f} of the sill)"
    )

print(f"\n{time.time() - start:.0f} s")
