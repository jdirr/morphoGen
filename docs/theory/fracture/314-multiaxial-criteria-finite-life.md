# 314. Multiaxial criteria in finite life (`homogenization.fatigue.FiniteLife`)

The five criteria of §85 are calibrated on two fatigue limits: `f` in fully reversed
bending (or tension) and `t` in fully reversed torsion, or `t` and the repeated tension
`f_0` for Sines. In finite life, each limit becomes the S–N curve of its test (§313),
`f(N)`, `t(N)` and `f_0(N)`, and the criterion at a life `N` is the one calibrated on the
stresses of the curves there (Socie & Marquis 2000; Papuga 2011):

| criterion | coefficient at `N` | limit at `N` |
|---|---|---|
| Crossland | `α(N) = 3 t(N)/f(N) − sqrt(3)` | `t(N)` |
| Sines | `α(N) = 6 t(N)/f_0(N) − sqrt(3)` | `t(N)` |
| Dang Van | `α(N) = 3 t(N)/f(N) − 3/2` | `t(N)` |
| Findley | `k(N) = (2 − r)/(2 sqrt(r − 1))`, `r = f(N)/t(N)` | `t(N) sqrt(1 + k(N)²)` |
| Matake | `k(N) = 2 t(N)/f(N) − 1` | `t(N)` |

The life of a point is the `N` at which its utilization `u(N)` (its equivalent stress at
`N` over the limit at `N`) reaches 1: the first life of a grid a twentieth of a decade
apart where `u ≥ 1`, then bisection on `log N` within that step (40 halvings). What
`u(N)` needs of the cycle does not depend on `N` and is computed once: the amplitude and
the largest (Crossland) or mean (Sines) hydrostatic stress, Tresca's shear of the
shaken-down deviator and the hydrostatic stress at each step (Dang Van), the shear
amplitude and the largest normal stress of the critical plane (Matake, whose plane, that
of the largest shear amplitude, does not depend on `N`). Findley's plane does: it is
searched at the `k` of the design life, the life is found on it, the plane is searched
again at the `k` of that life for the points where `k` moved, until it no longer does — a
fixed point at which the plane is that of the criterion at the life found. A cell's
result then holds the life of each point (`fatigue_life`), the shortest (`life`), and the
utilization at the design life `cycles` (by default that of the torsion curve).

The ratio of the two curves must keep the criterion meaningful (§85: `t/f` above
`1/sqrt(3)` for Crossland, above 1/2 for Dang Van and Matake, between 1/2 and 1 for
Findley; `α ≥ 0` for Sines). Curves of different slopes leave that range at some lives:
the lives are then searched only over the longest run of the range `[lowest, highest]`
(10³ to 10¹⁰ cycles by default) where the criterion has a meaning (`span`), and a life
that falls outside it is NaN rather than a bound.

*Checked.* Both tests of the curves found again by the five criteria, whatever their
slopes (10 and 11): the tension (or the repeated tension for Sines) and the torsion to
`1e-9` for the criteria of the invariants, `1e-5` for Findley and `2e-2` for Matake (the
accuracy of their plane searches); below the endurance limits of both curves, beyond
their knees, an infinite life; above the stress of the lowest life searched, that life. A
tension and a torsion in phase against the root of Crossland's equation found by Brent's
method (`1e-9`); Findley's fixed point against the criterion searched again at each life
(`1e-4`); a tension and a torsion a quarter of a cycle apart outlasting the same in phase,
for the criteria of the invariants. Curves whose ratio leaves Crossland's range below
5 × 10⁵ cycles: the span begins at the first life of the grid where the ratio is back in
it, a point that fails before is NaN, one that fails after has the life of the curves. In
a run: the field of the lives and the shortest of them as a quantity of the statistics of
volume elements, shorter than the life of the matrix alone.

*Limits.* A cycle is the common period of its components, counted as one cycle: cycles
within it (a component at twice the frequency of another) are not counted apart (no
rainflow counting on the planes), so that asynchronous loads are judged by the amplitude
of the whole period. The criteria stay those of an elastic shakedown: a cycle whose
stresses pass the yield (a large mean shear) is judged on the stresses given.
