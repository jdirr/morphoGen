"""Heat of a part built by directed energy deposition: a plate heated along a toolpath, the
thermocouples placed on it found from what they read, and a wall that grows on it.

Units: those of :mod:`morphogen.laser.heat` (mm, s, °C, W; thermal properties in SI units).

**The plate** (:func:`path_temperature`). The absorbed power follows any path on the upper face
of a plate of thickness ``h``, wide against the path, its faces adiabatic but for the uniform
loss rate ``β`` of :mod:`morphogen.laser.heat`: the temperature is the sum of what each
instant of the path has left,

``T(x, t) − T0 = 1/ρc ∫₀^t P(t − τ) G(x − X(t − τ); τ) Z(z; τ) exp(−βτ) dτ``,

exact for constant properties, integrated on delays spaced so that neither the spread of the heat
nor the way of the source is skipped.

**The thermocouples** (:func:`locate_sensors`). A sensor near the path rises when the source
passes, the later and the less the farther it lies, and, where the travel is reversed from layer to
layer, at instants that tell on which part of the path. The first layers, a wall lower than the
plate is thick, are fitted by the response of the plate: the place of each sensor, and the
diffusivity, the thickness, the loss rate and the absorbed power that they share.

**The growing wall** (:func:`grow_wall`). Averaged along its length ``L``, a wall of thickness
``t`` built at the rate ``U`` (height per time) conducts the absorbed power down to its base and
loses it by its faces and its top. Far from the base, the profile below the top moves with it:
material goes down at ``U``, ``α θ″ − U θ′ − b θ = 0`` in the depth ``ζ``, ``b = 2 h_f / (ρc t)``,
so that (:func:`growing_wall_profile`)

``θ(ζ) = P / (L t (k λ + ρc U + h_f)) exp(−λ ζ)``, ``λ = (√(U² + 4 α b) − U) / (2 α)``,

without losses a wall uniformly at ``P / (ρc U L t)``: the heat brought by each layer stays with it.
A wall that does not grow is Harper and Brown's fin (:func:`fin_profile`). :func:`grow_wall` solves
the transient, layer after layer, with radiation at the temperature of each point, on a base held at
a temperature, insulated, or that warms up with the plate (:class:`BasePlate`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from morphogen.laser.heat import STEFAN_BOLTZMANN, Beam, ThermalProperties, _depth, _plane


def _delays(longest: float, a: float, s0: float, speed: float, share: float) -> np.ndarray:
    """Delays from almost 0 to ``longest``, each longer than the one before by ``share`` of
    itself or by the time the source takes to go half the spread of the heat, the least."""
    out = [1e-4 * s0 * s0 / a]
    while out[-1] < longest:
        tau = out[-1]
        spread = math.sqrt(s0 * s0 + 2.0 * a * tau)
        out.append(tau + min(share * tau, 0.5 * spread / max(speed, 1e-9)))
    return np.array(out)


def _primitive(t, samples, on, lit) -> np.ndarray:
    """The time lit until ``t`` of a power that goes linearly between its samples."""
    t = np.clip(t, samples[0], samples[-1])
    k = np.clip(np.searchsorted(samples, t, side="right") - 1, 0, len(samples) - 2)
    d = t - samples[k]
    slope = (on[k + 1] - on[k]) / (samples[k + 1] - samples[k])
    return lit[k] + d * (on[k] + 0.5 * slope * d)


def path_temperature(points, times, path, beam: Beam, thickness: float,
                     props: ThermalProperties, *, ambient: float = 20.0,
                     share: float = 0.05) -> np.ndarray:  # fmt: skip
    """The temperature (°C) of a plate at ``points`` and ``times`` under a beam that follows a
    path on its upper face: an array ``(points, times)``.

    ``points``: ``(x, y)`` or ``(x, y, z)``, ``z`` the depth under the upper face; ``path``:
    the rows ``(t, x, y)`` or ``(t, x, y, on)`` of its samples, joined by straight lines, ``on``
    the share of the power of the beam (1 by default), 0 before the first sample and after the
    last; ``beam``: its power, radius, profile and absorptivity (its speed only sets the steps
    of the integral); ``share``: the ratio of a step of the delays to the delay itself."""
    p = np.atleast_2d(np.asarray(points, dtype=float))
    q = np.atleast_2d(np.asarray(path, dtype=float))
    t = np.atleast_1d(np.asarray(times, dtype=float))
    h = float(thickness)
    if p.shape[1] not in (2, 3) or q.shape[1] not in (3, 4) or len(q) < 2:
        raise ValueError("path_temperature: points (x, y[, z]) and a path of rows (t, x, y[, on])")
    if not h > 0 or np.any(np.diff(q[:, 0]) <= 0):
        raise ValueError("path_temperature: a thickness above 0 and increasing times")
    z = p[:, 2] if p.shape[1] == 3 else np.zeros(len(p))
    on = q[:, 3] if q.shape[1] == 4 else np.ones(len(q))
    out = np.zeros((len(p), len(t)))
    longest = float(t.max() - q[0, 0])
    if longest <= 0:
        return out + ambient
    a, beta = props.diffusivity, props.loss_rate(h, ambient)
    s0 = 0.5 * (beam.radius if beam.length is None else min(beam.radius, beam.length))
    edges = np.concatenate([[0.0], _delays(longest, a, s0, beam.speed, share)])
    # each step at the middle of the roots of its ends: exact for a kernel in 1 / sqrt(delay)
    root = np.sqrt(edges)
    tau = (0.5 * (root[1:] + root[:-1])) ** 2
    damp = np.exp(-beta * tau)
    depth = np.array([_depth(np.full(len(tau), d), tau, a, h) for d in z]) * damp
    # the time spent on until each sample: its differences are exact whatever the switches
    lit = np.concatenate([[0.0], np.cumsum(0.5 * (on[1:] + on[:-1]) * np.diff(q[:, 0]))])
    for low in range(0, len(t), 512):
        now = t[low : low + 512, None]
        x, y = (np.interp(now - tau[None, :], q[:, 0], q[:, k]) for k in (1, 2))
        burnt = -np.diff(_primitive(now - edges[None, :], q[:, 0], on, lit), axis=1)
        for i in range(len(p)):
            g = _plane(p[i, 0] - x, p[i, 1] - y, tau[None, :], a, beam)
            out[i, low : low + 512] = (g * burnt) @ depth[i]
    return ambient + beam.absorbed / props.rho_c * out


@dataclass(frozen=True)
class SensorFit:
    """Sensors found on a plate (:func:`locate_sensors`): their ``positions`` (mm) and the
    standard errors of these, the ``diffusivity`` (mm²/s) of the plate, its ``thickness`` (mm),
    its ``loss_rate`` (1/s) and the ``rise`` ``P / ρc`` (K mm³ s⁻¹) of the absorbed power; the
    temperatures of the ``model`` at the times fitted, the median of its absolute ``errors``
    (K), sensor by sensor, and the ``cost`` of the fit, by which fits of the same readings begun
    from other places are compared."""

    positions: np.ndarray
    uncertainty: np.ndarray
    diffusivity: float
    thickness: float
    loss_rate: float
    rise: float
    model: np.ndarray
    errors: np.ndarray
    cost: float

    def absorptivity(self, power: float, rho_c: float) -> float:
        """The share of ``power`` (W) absorbed, for a volumetric heat ``rho_c`` (J mm⁻³
        K⁻¹)."""
        return self.rise * float(rho_c) / float(power)

    def distances(self, path) -> np.ndarray:
        """The distances of the sensors to the samples of a path ``(x, y)``."""
        path = np.asarray(path, dtype=float)
        return np.array([np.hypot(*(path - p).T).min() for p in self.positions])

    def predict(self, times, path, radius: float, *, speed: float) -> np.ndarray:
        """The rises (K) of the sensors at other times of a path (:func:`path_temperature`)."""
        return _rises(self.positions, times, path, radius, speed, self.diffusivity,
                      self.thickness, self.loss_rate, self.rise)  # fmt: skip


def _rises(positions, times, path, radius, speed, a, h, beta, rise) -> np.ndarray:
    """The rises of points of a plate given its diffusivity, thickness and loss rate, and the
    absorbed power over the volumetric heat."""
    # a unit volumetric heat (1 J mm⁻³ K⁻¹): a conductivity a, a power equal to the rise
    props = ThermalProperties(conductivity=1e3 * a, density=1e6, heat_capacity=1e3,
                              convection=0.5e6 * beta * h)  # fmt: skip
    beam = Beam(power=rise, speed=speed, radius=radius, absorptivity=1.0)
    return path_temperature(positions, times, path, beam, h, props, ambient=0.0)


def locate_sensors(times, rises, path, start, *, radius: float, speed: float,
                   diffusivity: float = 4.0, thickness: float = 10.0, loss_rate: float = 1e-3,
                   rise: float | None = None, noise: float = 3.0, search: float = 6.0,
                   hold=()) -> SensorFit:  # fmt: skip
    """The places of thermocouples on the plate under a part, from the first layers of its
    process log.

    ``times`` (s) and ``rises`` ``(sensors, times)``: what they read above the start, NaN where
    a reading is lost; ``path``: the rows ``(t, x, y, on)`` of the laser; ``start``: a guess
    of each place, ``(sensors, 2)`` (mm), around which it is sought within ``search`` first;
    ``radius`` and ``speed``: those of the source; ``diffusivity``, ``thickness``,
    ``loss_rate`` and ``rise`` (the absorbed power over the volumetric heat; by default that
    which fits best at the guess): the start of the values shared. ``noise``: the errors (K) beyond
    which a reading weighs less and less (flashes of the laser, a contact lost); ``hold``: the
    names of the values shared kept at their start (``"diffusivity"`` where the plate is of a
    known steel).

    A sensor on one side of the path reads much as one on the other side does, somewhat
    farther: the fit keeps to the side of its ``start``. Fits begun on each side are told apart by
    their cost, by how well they predict (:meth:`SensorFit.predict`) the layers that they were not
    fitted to, and by the thickness of the plate, where it is known."""
    from scipy.optimize import least_squares

    t = np.asarray(times, dtype=float)
    y = np.atleast_2d(np.asarray(rises, dtype=float))
    places = np.array(start, dtype=float).reshape(-1, 2)
    if y.shape != (len(places), len(t)):
        raise ValueError("locate_sensors: rises (sensors, times) and one start per sensor")
    seen = np.isfinite(y)
    if not np.all(seen.sum(axis=1) >= 10):
        raise ValueError("locate_sensors: ten readings of each sensor at least")
    y = np.where(seen, y, 0.0)

    def rough(r, axis=-1):
        return (np.sqrt(1.0 + (r / noise) ** 2) - 1.0).sum(axis=axis)

    names = ("diffusivity", "thickness", "loss_rate", "rise")
    if set(hold) - set(names):
        raise ValueError(f"locate_sensors: hold some of {', '.join(names)}")
    held = [names.index(name) for name in hold]
    shared = (float(diffusivity), float(thickness), float(loss_rate))
    grid = np.arange(-search, search + 1e-9, max(search / 6.0, 1e-3))
    moves = np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1).reshape(-1, 2)
    some = slice(None, None, max(1, len(t) // 200))
    ys, ok = y[:, None, some], seen[:, None, some]

    def around(centres, shared, amount):
        """The best places about ``centres`` on the grid, for given shared values."""
        unit = np.stack([_rises(p + moves, t[some], path, radius, speed, *shared, 1.0)
                         for p in centres])  # fmt: skip
        if amount is None:  # one amplitude for all: the best of a range
            peaks = [
                v[k].max() / max(m.max(), 1e-30) for v, k, m in zip(y, seen, unit, strict=True)
            ]
            trials = np.geomspace(0.1, 10.0, 33) * float(np.median(peaks))
            cost = [rough(np.where(ok, r * unit - ys, 0.0)).min(axis=1).sum() for r in trials]
            amount = float(trials[int(np.argmin(cost))])
        best = rough(np.where(ok, amount * unit - ys, 0.0)).argmin(axis=1)
        return centres + moves[best], amount

    def unpack(q):
        return (q[4:].reshape(-1, 2), *np.exp(q[:4]))

    def rest(q):
        place, a, h, beta, amount = unpack(q)
        return np.where(
            seen, _rises(place, t, path, radius, speed, a, h, beta, amount) - y, 0.0
        ).ravel()

    guess, fit, amount = places, None, rise
    for _ in range(4):  # the places sought again about the guess once the plate is better known
        places, amount = around(guess, shared, amount)
        first = np.concatenate([np.log([*shared, amount]), places.ravel()])
        low, high = first - math.log(20.0), first + math.log(20.0)
        low[4:], high[4:] = first[4:] - 2.0 * search, first[4:] + 2.0 * search
        for k in held:
            low[k], high[k] = first[k] - 1e-6, first[k] + 1e-6
        scale = np.concatenate([[0.2, 0.3, 1.0, 0.2], np.full(len(first) - 4, 2.0)])
        trial = least_squares(rest, first, loss="soft_l1", f_scale=noise, x_scale=scale,
                              bounds=(low, high), max_nfev=40)  # fmt: skip
        if fit is not None and trial.cost > (1.0 - 1e-3) * fit.cost:
            break
        fit = trial
        _, *shared, amount = unpack(fit.x)
    place, a, h, beta, amount = unpack(fit.x)
    model = _rises(place, t, path, radius, speed, a, h, beta, amount)
    free = max(int(seen.sum()) - len(fit.x), 1)
    covariance = np.linalg.pinv(fit.jac.T @ fit.jac) * 2.0 * fit.cost / free
    error = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    errors = np.array([np.median(np.abs(m - v)[s]) for m, v, s in zip(model, y, seen, strict=True)])
    return SensorFit(place, error[4:].reshape(-1, 2), a, h, beta, amount, model, errors,
                     float(fit.cost))  # fmt: skip


# -- the wall ------------------------------------------------------------------------------


def growing_wall_profile(depth, power: float, length: float, thickness: float, growth: float,
                         props: ThermalProperties, *,
                         ambient: float = 20.0) -> np.ndarray:  # fmt: skip
    """The temperature (°C) at ``depth`` under the top of a tall wall that grows at ``growth``
    (mm/s), averaged along its ``length``, under the absorbed ``power`` (W), far from its base:
    exact for constant properties, its two faces and its top cooled by ``props.film``, the
    material fed at the ambient temperature."""
    if not (length > 0 and thickness > 0 and growth > 0):
        raise ValueError("growing_wall_profile: a length, a thickness and a growth above 0")
    a, u = props.diffusivity, float(growth)
    b = props.loss_rate(thickness, ambient)
    rate = (math.sqrt(u * u + 4.0 * a * b) - u) / (2.0 * a)
    taken = props.k * rate + props.rho_c * u + props.film(ambient)
    top = float(power) / (length * thickness * taken)
    return ambient + top * np.exp(-rate * np.asarray(depth, dtype=float))


def fin_profile(height, power: float, length: float, thickness: float, total: float,
                props: ThermalProperties, *, ambient: float = 20.0) -> np.ndarray:  # fmt: skip
    """The steady temperature (°C) at ``height`` above the base of a wall ``total`` high, its base
    at the ambient temperature, the absorbed ``power`` (W) at its top: the fin,
    ``θ = P sinh(m z) / (L t (k m cosh(m H) + h_f sinh(m H)))``, ``m² = 2 h_f / (k t)``."""
    film = props.film(ambient)
    m = math.sqrt(props.loss_rate(thickness, ambient) / props.diffusivity)
    z = np.asarray(height, dtype=float)
    if m == 0:
        share = z / props.k
    else:
        most = props.k * m * math.cosh(m * float(total)) + film * math.sinh(m * float(total))
        share = np.sinh(m * z) / most
    return ambient + float(power) / (length * thickness) * share


@dataclass(frozen=True)
class BasePlate:
    """What a wall stands on: a plate at one temperature, of heat ``capacity`` (J/K; infinite:
    held at its temperature) that loses ``loss`` (W/K) to its surroundings, reached through
    the ``resistance`` (K/W; infinite: insulated) of the metal around the foot of the wall."""

    capacity: float = math.inf
    loss: float = 0.0
    resistance: float = 0.0

    def __post_init__(self):
        if not self.capacity > 0 or self.loss < 0 or self.resistance < 0:
            raise ValueError("BasePlate: a capacity above 0, a loss and a resistance of 0 or more")


def foot_resistance(distance: float, length: float, thickness: float, conductivity: float) -> float:
    """The resistance (K/W) from the foot of a wall of ``length`` to a point of its plate
    ``distance`` away (mm), the heat leaving on both sides through the ``thickness`` of the
    plate: ``d / (2 k h L)``, ``conductivity`` in W m⁻¹ K⁻¹."""
    return float(distance) / (2.0 * 1e-3 * conductivity * thickness * length)


@njit(cache=True)
def _grow(  # pragma: no cover - compiled
    power, area, face, dz, per, layers, period, heating, k, rho_c, film, radiation, capacity,
    loss, resistance, ambient, start, step, times, temperature, base, foot,
):  # fmt: skip
    """Explicit steps of the wall, ``per`` cells per layer, each layer added at the ambient
    temperature when its pass begins; the temperatures of the cells, that of the plate and the
    heat that enters it, at ``times``."""
    n = layers * per
    t = np.full(n, ambient)
    plate = start
    now, row = 0.0, 0
    t0 = ambient + 273.15
    heat = rho_c * area * dz
    while row < len(times):
        layer = min(int(now / period + 1e-9), layers - 1)
        built = (layer + 1) * per
        since = now - layer * period
        # steps end at the instants wanted, at the end of a pass and at the start of a layer
        end = times[row]
        if since < heating - 1e-12:
            end = min(end, layer * period + heating)
        if layer < layers - 1:
            end = min(end, (layer + 1) * period)
        dt = min(step, max(end - now, 0.0))
        source = power / per if since < heating - 1e-12 else 0.0
        below = 0.0
        if resistance < 1e30:
            below = (plate - t[0]) / (resistance + 0.5 * dz / (k * area))
        into = below
        for i in range(built):
            above = k * area * (t[i + 1] - t[i]) / dz if i < built - 1 else 0.0
            kelvin = t[i] + 273.15
            h = film + radiation * (kelvin * kelvin + t0 * t0) * (kelvin + t0)
            lost = h * (2.0 * face * dz + (area if i == built - 1 else 0.0)) * (t[i] - ambient)
            gain = into + above - lost + (source if i >= built - per else 0.0)
            into = -above
            t[i] += dt * gain / heat
        if capacity < 1e30:
            plate += dt * (-below - loss * (plate - ambient)) / capacity
        now += dt
        if now >= times[row] - 1e-9:
            temperature[row, :built] = t[:built]
            base[row] = plate
            foot[row] = -below
            row += 1


@dataclass(frozen=True)
class WallHeat:
    """The heat of a growing wall (:func:`grow_wall`): the ``times``, the ``heights`` of the
    middles of its cells, the ``temperature`` ``(times, heights)`` (NaN above the top), that of
    the ``plate`` under it and the heat (W) that goes ``down`` into it."""

    times: np.ndarray
    heights: np.ndarray
    temperature: np.ndarray
    plate: np.ndarray
    down: np.ndarray

    @property
    def top(self) -> np.ndarray:
        """The temperature of the top of the wall at each time."""
        last = np.isfinite(self.temperature).sum(axis=1) - 1
        return self.temperature[np.arange(len(self.times)), last]


def grow_wall(power: float, length: float, thickness: float, layer: float, layers: int,
              period: float, props: ThermalProperties, *, heating: float | None = None,
              plate: BasePlate | None = None, ambient: float = 20.0, start: float | None = None,
              times=None, cells: int = 2) -> WallHeat:  # fmt: skip
    """The heat of a wall built layer after layer, averaged along its length.

    ``power``: the absorbed power (W); ``length`` and ``thickness`` of the wall (mm); ``layer``:
    the height of its ``layers``, one every ``period`` (s), heated during ``heating`` (the
    period by default) as it is added at the ambient temperature; ``props``: its thermal
    properties (convection on its two faces and its top, radiation by ``emissivity`` at the
    temperature of each point, not linearized); ``plate``: what it stands on (held at its
    temperature ``start``, the ambient one by default); ``times``: the instants returned, by
    default the end of each period, before the next layer; ``cells``: per layer."""
    if not (length > 0 and thickness > 0 and layer > 0 and period > 0) or layers < 1:
        raise ValueError("grow_wall: a wall and a period above 0, one layer or more")
    heating = float(period) if heating is None else float(heating)
    if not 0 < heating <= period:
        raise ValueError("grow_wall: a heating within the period")
    plate = plate or BasePlate()
    when = np.asarray(
        period * np.arange(1, layers + 1) - 1e-6 * period if times is None else times, dtype=float
    )
    if np.any(np.diff(when) <= 0) or not when[0] > 0:
        raise ValueError("grow_wall: increasing times above 0")
    n, dz = layers * int(cells), layer / int(cells)
    area = length * thickness
    # a third of the longest stable step, the losses at 1500 °C counted
    hot = props.convection * 1e-6 + props.emissivity * STEFAN_BOLTZMANN * 1e-6 * 4 * 1773.0**3
    rate = 4 * props.diffusivity / dz**2 + 2.0 * hot * (1 / thickness + 1 / dz) / props.rho_c
    step = 2.0 / (3.0 * rate)
    if math.isfinite(plate.capacity):
        contact = 1.0 / (plate.resistance + 0.5 * dz / (props.k * area))
        step = min(step, 0.3 * plate.capacity / (contact + plate.loss))
    temperature = np.full((len(when), n), np.nan)
    base, foot = np.empty(len(when)), np.empty(len(when))
    _grow(float(power), area, float(length), dz, int(cells), int(layers), float(period), heating,
          props.k, props.rho_c, props.convection * 1e-6,
          props.emissivity * STEFAN_BOLTZMANN * 1e-6, min(plate.capacity, 1e300), plate.loss,
          min(plate.resistance, 1e300), float(ambient), float(ambient if start is None else start),
          step, when, temperature, base, foot)  # fmt: skip
    return WallHeat(when, (np.arange(n) + 0.5) * dz, temperature, base, foot)
