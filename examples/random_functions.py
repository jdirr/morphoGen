"""Jeulin's random functions against their closed forms (Jeulin 2021, ch. 9, 10, 11, 13, 15).

Primary functions (cones, paraboloids, cylinders, Gaussian bumps) of random radii fall on
the Poisson points of space, and are combined into a random function: their supremum (the
Boolean random function), the last to fall (dead leaves), deposits and abrasions in turn
(the sequential alternate random function) or their sum (the dilution random function and
its random tokens); the least of cones in local metrics defines random tessellations. Their
laws are known in closed form: each one is set here against simulations, on 12 to 24
periodic boxes of 12³ (the slow tests of tests/test_random_functions.py and
tests/test_function_tessellation.py do the same with tighter tolerances):

1. the Boolean random function: its law (9.6), the covariance of a threshold (9.7) and the
   law of its supremum over balls (9.8), from the exact cones of the realizations;
2. the dead leaves function: its law (11.75), bivariate law (11.79), the law of its infimum
   over balls (11.95) and the density of the visible summits (11.105);
3. the alternate function of cones of power 3 hanging from 1: the uniform law of the
   exercise 13.8 (as corrected, theory notes), and the bivariate law (13.15) of cylinders;
4. the dilution function: the mean and covariance (15.8, 15.10) of Gaussian bumps; the
   random tokens, the Poisson law of the number of grains over a point, its bivariate law
   (15.20), the balls inside its levels (15.23), and Theorem 15.4, a lower bound only;
5. the tessellations of ch. 10: two points in the same cell (10.21, the flowers), for
   Voronoi, Johnson-Mehl and Laguerre cells in local metrics, and the points no germ
   reaches when the growth stops (thick boundaries).

    python examples/random_functions.py [output folder]      # about two minutes
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import morphogen as mg
from morphogen.models import (
    AlternateFunction,
    BooleanFunction,
    DeadLeavesFunction,
    DilutionFunction,
    FunctionTessellation,
)

out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/random_functions")
out.mkdir(parents=True, exist_ok=True)
start = time.time()
LENGTH = 12.0
BOX = mg.Domain.cube(LENGTH, periodic=True)
UNIFORM = {"type": "uniform", "low": 0.6, "high": 1.4}
rng = np.random.default_rng(2021)
rows = []


def report(model, quantity, simulated, theory, source):
    """A line of the table: the simulated value against the closed form."""
    rows.append({"model": model, "quantity": quantity, "simulated": float(simulated),
                 "theory": float(theory), "source": source})  # fmt: skip
    print(f"{model:22s} {quantity:34s} {simulated:9.4f} {theory:9.4f}   {source}")


def directions(n):
    e = rng.normal(size=(n, 3))
    return e / np.linalg.norm(e, axis=1)[:, None]


def in_ball(n, rho):
    """``n`` points of the ball of radius ``rho`` about 0, a third on its sphere."""
    p = directions(n)
    p[n // 3 :] *= rng.random(n - n // 3)[:, None] ** (1 / 3)
    return rho * p


print(f"{'model':22s} {'quantity':34s} {'simulated':>9s} {'theory':>9s}   source")

# 1. Boolean random function of cones
brf = BooleanFunction(radius=UNIFORM, coverage=1.5, volume_fraction=0.4)
t = float(brf.field_thresholds()[0])
law, cov, ball = [], [], []
for seed in range(16):
    micro = brf.generate(BOX, seed=seed)
    x = rng.random((3000, 3)) * LENGTH
    v = micro.values_at(x)
    law.append([np.mean(v <= z) for z in (0.1, 0.3, 0.6)])
    cov.append(np.mean((v > t) & (micro.values_at(x + 0.8 * directions(3000)) > t)))
    d = x[:1500, None, :] - micro.centers[None, :, :]
    d -= LENGTH * np.round(d / LENGTH)
    dist = np.linalg.norm(d, axis=2)
    top = micro.heights * (1.0 - np.clip(dist - 0.5, 0.0, None) / micro.radii)
    ball.append(np.mean(np.where(dist - 0.5 <= micro.radii, top, 0.0).max(1) <= t))
for z, value in zip((0.1, 0.3, 0.6), np.mean(law, axis=0), strict=True):
    report("boolean_function", f"P(Z < {z})", value, brf.distribution(z), "(9.6), p. 279")
report("boolean_function", "P(Z > t, Z(x + 0.8) > t)", np.mean(cov),
       brf.excursion_covariance(0.8), "(9.7), p. 279")  # fmt: skip
report("boolean_function", "P(sup of Z on B(0.5) < t)", np.mean(ball),
       brf.supremum_on_ball(0.5, t), "(9.8), p. 279")  # fmt: skip

# 2. dead leaves of cones
dl = DeadLeavesFunction(radius=UNIFORM, volume_fraction=0.4)
pairs = [(0.1, 0.3), (0.3, 0.3)]
law, biv, summits, ero = [], [], [], []
ball = in_ball(300, 0.3)
for seed in range(12):
    micro = dl.generate(BOX, seed=seed)
    x = rng.random((3000, 3)) * LENGTH
    v = micro.values_at(x)
    w = micro.values_at(x + 0.8 * directions(3000))
    law.append([np.mean(v > z) for z in (0.1, 0.3, 0.6)])
    biv.append([np.mean((v > a) & (w > b)) for a, b in pairs])
    inside = np.nonzero(np.all((micro.centers >= 0) & (micro.centers < LENGTH), axis=1))[0]
    peaks = micro.heights[inside] - micro.values_at(micro.centers[inside])
    summits.append(np.sum(np.abs(peaks) < 1e-12) / LENGTH**3)
    z = micro.values_at((x[:600, None, :] + ball[None]).reshape(-1, 3)).reshape(600, -1)
    ero.append(np.mean(z.min(1) > 0.1))
for z, value in zip((0.1, 0.3, 0.6), np.mean(law, axis=0), strict=True):
    report("dead_leaves_function", f"P(Z > {z})", value, dl.exceedance(z), "(11.75), p. 371")
for (a, b), value in zip(pairs, np.mean(biv, axis=0), strict=True):
    report("dead_leaves_function", f"P(Z > {a}, Z(x + 0.8) > {b})", value,
           dl.bivariate(0.8, a, b), "(11.79), p. 373")  # fmt: skip
report("dead_leaves_function", "P(inf of Z on B(0.3) > 0.1)", np.mean(ero),
       dl.infimum_on_ball(0.3, 0.1), "(11.95), p. 378")  # fmt: skip
report("dead_leaves_function", "visible summits per unit volume", np.mean(summits),
       dl.summit_density(), "(11.105), p. 382")  # fmt: skip

# 3. alternate functions: cones of power 3 (uniform law), cylinders (bivariate law)
alt = AlternateFunction(radius=1.0, height=1.0, exponent=3.0, top=1.0, volume_fraction=0.5)
q = (0.25, 0.5, 0.75)
law = [[np.mean(f > z) for z in q] for f in
       (alt.generate(BOX, seed=s).field(shape=40).data for s in range(12))]  # fmt: skip
for z, value in zip(q, np.mean(law, axis=0), strict=True):
    report("alternate_function", f"P(Z > {z}), cones of power 3", value, alt.exceedance(z),
           "ex. 13.8, p. 507")  # fmt: skip
cyl = AlternateFunction(radius=1.0, height={"type": "uniform", "low": 0.0, "high": 1.0},
                        primary="cylinder", top=1.0, volume_fraction=0.5)  # fmt: skip
biv = []
for seed in range(8):
    micro = cyl.generate(BOX, seed=seed)
    x = rng.random((3000, 3)) * LENGTH
    v, w = micro.values_at(x), micro.values_at(x + 0.7 * directions(3000))
    biv.append(np.mean((v > 0.3) & (w > 0.6)))
report("alternate_function", "P(Z > 0.3, Z(x + 0.7) > 0.6)", np.mean(biv),
       cyl.bivariate(0.7, 0.3, 0.6), "(13.15), p. 495")  # fmt: skip

# 4. dilution functions: Gaussian bumps, and the random tokens
gauss = DilutionFunction(radius=1.2, coverage=2.0, primary="gaussian", volume_fraction=0.3)
stats = []
for seed in range(8):
    f = gauss.generate(BOX, seed=seed).field(shape=60).data.astype(float)
    f0 = f - f.mean()
    lags = [np.mean([np.mean(f0 * np.roll(f0, -k, a)) for a in range(3)]) for k in (0, 2)]
    stats.append([f.mean(), *lags])
stats = np.mean(stats, axis=0)
report("dilution_function", "mean of the Gaussian bumps", stats[0], gauss.mean(),
       "(15.8), p. 535")  # fmt: skip
for k, value in zip((0, 2), stats[1:], strict=True):
    h = k * LENGTH / 60
    report("dilution_function", f"covariance at {h:.1f}", value, gauss.covariance(h),
           "(15.10), p. 535")  # fmt: skip
tokens = DilutionFunction(radius=UNIFORM, height=1.0, primary="cylinder", coverage=2.0,
                          thresholds=[0.5, 1.5, 2.5])  # fmt: skip
levels, pairs, balls, lower = [], [], [], []
rho, sphere = 0.3, in_ball(200, 1.0)
for seed in range(8):
    micro = tokens.generate(BOX, seed=seed)
    x = rng.random((4000, 3)) * LENGTH
    n0, n1 = micro.values_at(x), micro.values_at(x + 0.6 * directions(4000))
    levels.append([np.mean(n0 == k) for k in range(3)])
    pairs.append(np.mean((n0 == 1) & (n1 == 1)))
    d = x[:, None, :] - micro.centers[None, :, :]
    d -= LENGTH * np.round(d / LENGTH)
    dist = np.linalg.norm(d, axis=2)
    hits, holds = dist < micro.radii + rho, dist <= micro.radii - rho
    balls.append(np.mean(np.all(hits == holds, axis=1) & (holds.sum(1) == 1)))
    near = micro.values_at((x[:500, None, :] + rho * sphere[None]).reshape(-1, 3))
    lower.append(np.mean(near.reshape(500, -1).max(1) < 2))
c = tokens.mean_coverage
for k, value in enumerate(np.mean(levels, axis=0)):
    report("dilution_function", f"P(N = {k})", value, math.exp(-c) * c**k / math.factorial(k),
           "Poisson, p. 543")  # fmt: skip
report("dilution_function", "P(N = 1, N(x + 0.6) = 1)", np.mean(pairs),
       tokens.count_covariance(0.6, 1), "(15.20), p. 543")  # fmt: skip
report("dilution_function", "P(N = 1 on all of B(0.3))", np.mean(balls),
       tokens.level_on_ball(rho, 1), "(15.23), p. 544")  # fmt: skip
R, _, w = tokens._nodes()
mu = tokens.theta * float(np.sum(w * 4 / 3 * math.pi * (R + rho) ** 3))
report("dilution_function", "P(N < 2 on B(0.3)), Th. 15.4", np.mean(lower),
       math.exp(-mu) * (1 + mu), "p. 547: a lower bound")  # fmt: skip

# 5. tessellations of random functions: two points in the same cell, and the boundaries
for params in (
    {},
    {"aspect_ratio": 3.0},
    {"growth": "johnson_mehl", "birth_time": 2.0},
    {"growth": "laguerre", "radius": {"type": "uniform", "low": 0.2, "high": 1.2}},
):
    model = FunctionTessellation(intensity=0.1, phase_fractions=(1.0,), **params)
    same = []
    for seed in range(6):
        labels = model.generate(BOX, seed=seed).labels(shape=60).data
        same.append(np.mean([np.mean(labels == np.roll(labels, -8, a)) for a in range(3)]))
    name = params.get("growth", "voronoi") + (", aspect 3" if "aspect_ratio" in params else "")
    report("function_tessellation", f"same cell at 1.6 ({name})", np.mean(same),
           model.same_class_probability(1.6), "(10.21), p. 320")  # fmt: skip
for params in ({"reach": 0.9}, {"reach": 0.9, "roughness": 0.4, "modes": 4}):
    model = FunctionTessellation(intensity=0.12, **params)
    found = [np.mean(model.generate(BOX, seed=s).voxelize(shape=48).data == model.boundary)
             for s in range(4)]  # fmt: skip
    name = "rough" if "roughness" in params else "cones"
    report("function_tessellation", f"not reached at 0.9 ({name})", np.mean(found),
           model.unreached_fraction(), "§10.4.3, p. 323")  # fmt: skip

(out / "results.json").write_text(json.dumps(rows, indent=1))
print(f"\n{len(rows)} checks in {time.time() - start:.0f} s, written to {out / 'results.json'}")
