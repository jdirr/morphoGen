"""The failure criteria of plies in plane stress and their strength ratios.

The stresses of a ply are ``(sigma_1, sigma_2, tau_12)`` in its axes (1 along its fibres or
its warp). A criterion gives a failure index, at least 1 where the ply fails, and the mode
of the failure. The strength ratio ``R`` of a stress ``sigma`` added to a residual stress
``sigma_r`` (of a change of temperature) is the factor at which ``sigma_r + R sigma``
reaches the criterion: ``1 / FI`` for the criteria of degree one in the stresses when
nothing is residual, the root of a quadratic equation for Tsai-Wu's, a root found by
bisection otherwise.

* ``max_stress``: ``sigma_1 / Xt`` (or ``-sigma_1 / Xc``), ``sigma_2 / Yt`` (or ``-sigma_2 /
  Yc``), ``|tau_12| / S``, the largest;
* ``tsai_hill``: ``(sigma_1 / X)^2 - sigma_1 sigma_2 / X^2 + (sigma_2 / Y)^2 + (tau_12 /
  S)^2`` (Azzi & Tsai 1965, ``X`` and ``Y`` those of the signs of ``sigma_1`` and
  ``sigma_2``), its square root as the index;
* ``tsai_wu``: ``F1 sigma_1 + F2 sigma_2 + F11 sigma_1^2 + F22 sigma_2^2 + F66 tau_12^2 + 2
  F12 sigma_1 sigma_2`` (Tsai & Wu 1971) with ``F1 = 1/Xt - 1/Xc``, ``F11 = 1/(Xt Xc)``,
  ``F66 = 1/S^2`` and ``F12 = -sqrt(F11 F22) / 2`` (Tsai & Hahn 1980) by default;
* ``hashin``: the four modes of Hashin (1980) in plane stress, as tabulated by Davila &
  Camanho (2003, NASA/TM-2003-212663): fibre tension ``(sigma_1 / Xt)^2 + (tau_12 / S)^2``,
  fibre compression ``-sigma_1 / Xc``, matrix tension ``(sigma_2 / Yt)^2 + (tau_12 / S)^2``,
  matrix compression ``(sigma_2 / (2 St))^2 + ((Yc / (2 St))^2 - 1) sigma_2 / Yc + (tau_12 /
  S)^2``, the transverse shear strength ``St`` half of ``Yc`` by default;
* ``von_mises``: ``sqrt(sigma_1^2 - sigma_1 sigma_2 + sigma_2^2 + 3 tau_12^2) / Xt`` (metals
  and polymers, ``Xt`` the yield stress);
* ``principal``: the largest principal stress over ``Xt``, or the smallest over ``-Xc``
  (materials isotropic in their plane: mats);
* ``mohr_coulomb``: ``sigma_I / Xt - sigma_III / Xc`` with the principal stresses of plane
  stress and 0 (brittle materials, ceramics; ``principal`` in tension where ``Xc`` is
  unknown);
* ``deshpande_fleck``: ``sqrt((sigma_e^2 + alpha^2 sigma_m^2) / (1 + (alpha / 3)^2)) / Xc``
  with ``alpha = 3 / sqrt(2)`` (Deshpande & Fleck 2000, a plastic Poisson's ratio of 0: the
  crushing of foams, ``Xc`` the plateau stress).
"""

from __future__ import annotations

import math

import numpy as np

#: The criteria
CRITERIA = ("max_stress", "tsai_hill", "tsai_wu", "hashin", "von_mises", "principal",
            "mohr_coulomb", "deshpande_fleck")  # fmt: skip
#: The criteria that need the five strengths of an orthotropic ply
ORTHOTROPIC = ("max_stress", "tsai_hill", "tsai_wu", "hashin")
_INFINITE = 1e30


def _need(ply, *keys) -> list[float]:
    values = [getattr(ply, k) for k in keys]
    missing = [k for k, v in zip(keys, values, strict=True) if v is None]
    if missing:
        raise ValueError(f"{ply.name}: the strengths {', '.join(missing)} are unknown")
    return [float(v) for v in values]


def _principal(s1: float, s2: float, t: float) -> tuple[float, float]:
    m, r = 0.5 * (s1 + s2), math.hypot(0.5 * (s1 - s2), t)
    return m + r, m - r


def failure_index(ply, stress, criterion: str | None = None, *, f12: float | None = None,
                  transverse_shear: float | None = None) -> tuple[float, str]:  # fmt: skip
    """The failure index of the ``stress`` ``(sigma_1, sigma_2, tau_12)`` of a ``ply`` and
    its mode (see the module): ``fibre tension``, ``fibre compression``, ``matrix tension``,
    ``matrix compression``, ``shear``, ``yield``, ``fracture`` or ``crushing``. ``f12``: the
    interaction coefficient of Tsai-Wu, normalized (``F12 / sqrt(F11 F22)``, -0.5 by
    default); ``transverse_shear``: the strength ``St`` of Hashin's matrix compression."""
    criterion = criterion or ply.criterion
    s1, s2, t = (float(x) for x in stress)
    if criterion == "max_stress":
        xt, xc, yt, yc, s = _need(ply, "Xt", "Xc", "Yt", "Yc", "S")
        r = {"fibre tension": s1 / xt if s1 >= 0 else 0.0,
             "fibre compression": -s1 / xc if s1 < 0 else 0.0,
             "matrix tension": s2 / yt if s2 >= 0 else 0.0,
             "matrix compression": -s2 / yc if s2 < 0 else 0.0,
             "shear": abs(t) / s}  # fmt: skip
        mode = max(r, key=r.get)
        return r[mode], mode
    if criterion == "tsai_hill":
        xt, xc, yt, yc, s = _need(ply, "Xt", "Xc", "Yt", "Yc", "S")
        x = xt if s1 >= 0 else xc
        y = yt if s2 >= 0 else yc
        parts = {"fibre": (s1 / x) ** 2, "matrix": (s2 / y) ** 2 - s1 * s2 / x**2,
                 "shear": (t / s) ** 2}  # fmt: skip
        value = math.sqrt(max(sum(parts.values()), 0.0))
        return value, _mode(parts, s1, s2)
    if criterion == "tsai_wu":
        f = _tsai_wu(ply, f12)
        value = _tw_value(f, np.array([s1, s2, t]))
        parts = {"fibre": f[0] * s1 + f[2] * s1 * s1, "matrix": f[1] * s2 + f[3] * s2 * s2,
                 "shear": f[4] * t * t}  # fmt: skip
        return value, _mode(parts, s1, s2)
    if criterion == "hashin":
        xt, xc, yt, yc, s = _need(ply, "Xt", "Xc", "Yt", "Yc", "S")
        st = 0.5 * yc if transverse_shear is None else float(transverse_shear)
        if s1 >= 0:
            fibre = ("fibre tension", math.sqrt((s1 / xt) ** 2 + (t / s) ** 2))
        else:
            fibre = ("fibre compression", -s1 / xc)
        if s2 >= 0:
            matrix = ("matrix tension", math.sqrt((s2 / yt) ** 2 + (t / s) ** 2))
        else:
            q = (s2 / (2 * st)) ** 2 + ((yc / (2 * st)) ** 2 - 1.0) * s2 / yc + (t / s) ** 2
            matrix = ("matrix compression", math.sqrt(max(q, 0.0)) if q > 0 else q)
        mode, value = max((fibre, matrix), key=lambda m: m[1])
        return value, mode
    if criterion == "von_mises":
        (y,) = _need(ply, "Xt")
        return math.sqrt(s1 * s1 - s1 * s2 + s2 * s2 + 3.0 * t * t) / y, "yield"
    if criterion == "principal":
        xt, xc = _need(ply, "Xt", "Xc")
        p1, p2 = _principal(s1, s2, t)
        return max(p1 / xt, -p2 / xc, 0.0), "fracture"
    if criterion == "mohr_coulomb":
        (xt,) = _need(ply, "Xt")
        p1, p2 = _principal(s1, s2, t)
        hi, lo = max(p1, 0.0), min(p2, 0.0)
        if ply.Xc is None:
            return hi / xt, "fracture"
        return hi / xt - lo / float(ply.Xc), "fracture"
    if criterion == "deshpande_fleck":
        (plateau,) = _need(ply, "Xc")
        alpha = 3.0 / math.sqrt(2.0)
        mean = (s1 + s2) / 3.0
        eq2 = s1 * s1 - s1 * s2 + s2 * s2 + 3.0 * t * t
        return math.sqrt(
            (eq2 + alpha**2 * mean**2) / (1.0 + (alpha / 3.0) ** 2)
        ) / plateau, "crushing"
    raise ValueError(f"criterion: one of {', '.join(CRITERIA)}, got {criterion!r}")


def _mode(parts: dict, s1: float, s2: float) -> str:
    """The mode of a quadratic criterion: its largest share."""
    key = max(parts, key=parts.get)
    if key == "fibre":
        return "fibre tension" if s1 >= 0 else "fibre compression"
    if key == "matrix":
        return "matrix tension" if s2 >= 0 else "matrix compression"
    return "shear"


def _tsai_wu(ply, f12: float | None) -> tuple[float, ...]:
    xt, xc, yt, yc, s = _need(ply, "Xt", "Xc", "Yt", "Yc", "S")
    f1, f2 = 1 / xt - 1 / xc, 1 / yt - 1 / yc
    f11, f22, f66 = 1 / (xt * xc), 1 / (yt * yc), 1 / s**2
    f12 = (-0.5 if f12 is None else float(f12)) * math.sqrt(f11 * f22)
    return f1, f2, f11, f22, f66, f12


def _tw_value(f, s: np.ndarray) -> float:
    f1, f2, f11, f22, f66, f12 = f
    return float(f1 * s[0] + f2 * s[1] + f11 * s[0] ** 2 + f22 * s[1] ** 2 + f66 * s[2] ** 2
                 + 2 * f12 * s[0] * s[1])  # fmt: skip


#: The criteria whose index is of degree one in the stresses along a ray of loading
_DEGREE_ONE = ("max_stress", "tsai_hill", "von_mises", "principal", "mohr_coulomb",
               "deshpande_fleck")  # fmt: skip


def strength_ratio(ply, stress, residual=None, criterion: str | None = None,
                   **kwargs) -> tuple[float, str]:  # fmt: skip
    """The factor ``R`` by which ``stress`` reaches the criterion when added to the
    ``residual`` stress, and the mode of that failure (``inf`` if it never fails, 0 if the
    residual stress alone fails the ply)."""
    criterion = criterion or ply.criterion
    s = np.asarray(stress, dtype=float)
    r = np.zeros(3) if residual is None else np.asarray(residual, dtype=float)
    if not np.any(s):
        return math.inf, ""
    if criterion == "tsai_wu":
        f = _tsai_wu(ply, kwargs.get("f12"))
        f1, f2, f11, f22, f66, f12 = f
        lin = np.array([f1, f2, 0.0])
        quad = np.array([[f11, f12, 0.0], [f12, f22, 0.0], [0.0, 0.0, f66]])
        a = float(s @ quad @ s)
        b = float(lin @ s + 2.0 * r @ quad @ s)
        c = _tw_value(f, r) - 1.0
        if c >= 0.0:
            return 0.0, failure_index(ply, r, criterion, **kwargs)[1]
        if a > 0.0:
            root = (-b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)
        elif b > 0.0:
            root = -c / b
        else:
            return math.inf, ""
        return root, failure_index(ply, r + root * s, criterion, **kwargs)[1]
    if not np.any(r) and criterion in _DEGREE_ONE:
        value, mode = failure_index(ply, s, criterion, **kwargs)
        return (1.0 / value if value > 0.0 else math.inf), mode
    return _bisect(ply, s, r, criterion, kwargs)


def _bisect(ply, s, r, criterion, kwargs) -> tuple[float, str]:
    def index(x: float) -> float:
        return failure_index(ply, r + x * s, criterion, **kwargs)[0]

    if index(0.0) >= 1.0:
        return 0.0, failure_index(ply, r, criterion, **kwargs)[1]
    hi = 1.0
    while index(hi) < 1.0:
        hi *= 2.0
        if hi > _INFINITE:
            return math.inf, ""
    lo = 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if index(mid) >= 1.0:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-12 * hi:
            break
    return hi, failure_index(ply, r + hi * s, criterion, **kwargs)[1]


def discount(ply, mode: str) -> str:
    """How a ply is discounted after a failure of ``mode``: ``matrix`` (a unidirectional ply
    whose matrix failed, or a fabric or weave failing in shear, keeps its stiffness along
    its fibres) or ``all``."""
    if ply.kind == "ud" and (mode.startswith("matrix") or mode == "shear"):
        return "matrix"
    if ply.kind in ("fabric", "woven_3d") and mode == "shear":
        return "matrix"
    return "all"


def _indices(ply, s: np.ndarray, criterion: str, kwargs) -> tuple[np.ndarray, np.ndarray]:
    """The failure indices of the criteria of degree one along a ray, at many stresses
    (rows ``(sigma_1, sigma_2, tau_12)``), and their modes."""
    s1, s2, t = s[:, 0], s[:, 1], s[:, 2]
    n = len(s)
    if criterion == "max_stress":
        xt, xc, yt, yc, sh = _need(ply, "Xt", "Xc", "Yt", "Yc", "S")
        r = np.stack([np.where(s1 >= 0, s1 / xt, 0.0), np.where(s1 < 0, -s1 / xc, 0.0),
                      np.where(s2 >= 0, s2 / yt, 0.0), np.where(s2 < 0, -s2 / yc, 0.0),
                      np.abs(t) / sh], axis=1)  # fmt: skip
        names = np.array(["fibre tension", "fibre compression", "matrix tension",
                          "matrix compression", "shear"])  # fmt: skip
        k = np.argmax(r, axis=1)
        return r[np.arange(n), k], names[k]
    if criterion == "tsai_hill":
        xt, xc, yt, yc, sh = _need(ply, "Xt", "Xc", "Yt", "Yc", "S")
        x = np.where(s1 >= 0, xt, xc)
        y = np.where(s2 >= 0, yt, yc)
        parts = np.stack([(s1 / x) ** 2, (s2 / y) ** 2 - s1 * s2 / x**2, (t / sh) ** 2], axis=1)
        value = np.sqrt(np.maximum(parts.sum(axis=1), 0.0))
        return value, _modes(parts, s1, s2)
    if criterion == "hashin":
        xt, xc, yt, yc, sh = _need(ply, "Xt", "Xc", "Yt", "Yc", "S")
        st = (
            0.5 * yc
            if kwargs.get("transverse_shear") is None
            else float(kwargs["transverse_shear"])
        )
        fibre = np.where(s1 >= 0, np.sqrt((s1 / xt) ** 2 + (t / sh) ** 2), -s1 / xc)
        q = (s2 / (2 * st)) ** 2 + ((yc / (2 * st)) ** 2 - 1.0) * s2 / yc + (t / sh) ** 2
        comp = np.where(q > 0, np.sqrt(np.maximum(q, 0.0)), q)
        matrix = np.where(s2 >= 0, np.sqrt((s2 / yt) ** 2 + (t / sh) ** 2), comp)
        fmode = np.where(s1 >= 0, "fibre tension", "fibre compression")
        mmode = np.where(s2 >= 0, "matrix tension", "matrix compression")
        pick = fibre >= matrix
        return np.where(pick, fibre, matrix), np.where(pick, fmode, mmode)
    if criterion == "von_mises":
        (y,) = _need(ply, "Xt")
        return np.sqrt(s1 * s1 - s1 * s2 + s2 * s2 + 3.0 * t * t) / y, np.full(n, "yield")
    m, r = 0.5 * (s1 + s2), np.hypot(0.5 * (s1 - s2), t)
    p1, p2 = m + r, m - r
    if criterion == "principal":
        xt, xc = _need(ply, "Xt", "Xc")
        return np.maximum(np.maximum(p1 / xt, -p2 / xc), 0.0), np.full(n, "fracture")
    if criterion == "mohr_coulomb":
        (xt,) = _need(ply, "Xt")
        value = np.maximum(p1, 0.0) / xt
        if ply.Xc is not None:
            value = value - np.minimum(p2, 0.0) / float(ply.Xc)
        return value, np.full(n, "fracture")
    if criterion == "deshpande_fleck":
        (plateau,) = _need(ply, "Xc")
        alpha = 3.0 / math.sqrt(2.0)
        mean = (s1 + s2) / 3.0
        eq2 = s1 * s1 - s1 * s2 + s2 * s2 + 3.0 * t * t
        value = np.sqrt((eq2 + alpha**2 * mean**2) / (1.0 + (alpha / 3.0) ** 2)) / plateau
        return value, np.full(n, "crushing")
    raise ValueError(f"criterion: one of {', '.join(CRITERIA)}, got {criterion!r}")


def _modes(parts: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    k = np.argmax(parts, axis=1)
    return np.where(k == 0, np.where(s1 >= 0, "fibre tension", "fibre compression"),
                    np.where(k == 1, np.where(s2 >= 0, "matrix tension", "matrix compression"),
                             "shear"))  # fmt: skip


def strength_ratios(ply, stresses, residuals=None, criterion: str | None = None,
                    **kwargs) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """:func:`strength_ratio` at many stresses of one ply at once (rows ``(sigma_1,
    sigma_2, tau_12)``, the ``residuals`` likewise): the ratios and their modes."""
    criterion = criterion or ply.criterion
    s = np.atleast_2d(np.asarray(stresses, dtype=float))
    n = len(s)
    r = None if residuals is None else np.atleast_2d(np.asarray(residuals, dtype=float))
    if r is not None and not np.any(r):
        r = None
    if criterion == "tsai_wu":
        f1, f2, f11, f22, f66, f12 = _tsai_wu(ply, kwargs.get("f12"))
        quad = np.array([[f11, f12, 0.0], [f12, f22, 0.0], [0.0, 0.0, f66]])
        lin = np.array([f1, f2, 0.0])
        a = np.einsum("pi,ij,pj->p", s, quad, s)
        if r is None:
            b, c = s @ lin, np.full(n, -1.0)
        else:
            b = s @ lin + 2.0 * np.einsum("pi,ij,pj->p", r, quad, s)
            c = r @ lin + np.einsum("pi,ij,pj->p", r, quad, r) - 1.0
        disc = np.maximum(b * b - 4.0 * a * c, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            root = np.where(a > 0, (-b + np.sqrt(disc)) / (2.0 * np.where(a > 0, a, 1.0)),
                            np.where(b > 0, -c / np.where(b > 0, b, 1.0), np.inf))  # fmt: skip
        root = np.where(c >= 0, 0.0, root)
        root = np.where(np.any(s != 0, axis=1), root, np.inf)
        at = s * np.where(np.isfinite(root), root, 0.0)[:, None] + (0.0 if r is None else r)
        parts = np.stack([f1 * at[:, 0] + f11 * at[:, 0] ** 2, f2 * at[:, 1] + f22 * at[:, 1] ** 2,
                          f66 * at[:, 2] ** 2], axis=1)  # fmt: skip
        return root, _modes(parts, at[:, 0], at[:, 1])
    if r is None and criterion == "hashin":
        each = mode_ratios(ply, s, criterion, **kwargs)
        names = np.array(list(each), dtype=object)
        every = np.stack(list(each.values()))
        k = np.argmin(every, axis=0)
        return every[k, np.arange(n)], names[k]
    if r is None and criterion in _DEGREE_ONE:
        value, modes = _indices(ply, s, criterion, kwargs)
        with np.errstate(divide="ignore"):
            return np.where(value > 0, 1.0 / np.where(value > 0, value, 1.0), np.inf), modes
    return _by_points(ply, s, r, criterion, kwargs)


def mode_ratios(ply, stresses, criterion: str | None = None, **kwargs) -> dict[str, np.ndarray]:
    """The strength ratio of each mode of failure apart, at many stresses of one ply (rows
    ``(sigma_1, sigma_2, tau_12)``), ``inf`` where the mode does not occur: where the fibres
    break, whether or not the matrix has cracked before. The criteria that do not tell the
    modes apart (Tsai-Hill, Tsai-Wu) give each stress to the mode of its largest share."""
    criterion = criterion or ply.criterion
    s = np.atleast_2d(np.asarray(stresses, dtype=float))
    if criterion not in ("max_stress", "hashin"):
        ratios, modes = strength_ratios(ply, s, None, criterion, **kwargs)
        return {str(m): np.where(modes == m, ratios, np.inf) for m in np.unique(modes) if m}
    xt, xc, yt, yc, sh = _need(ply, "Xt", "Xc", "Yt", "Yc", "S")
    s1, s2, t = s[:, 0], s[:, 1], s[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        if criterion == "max_stress":
            out = {"fibre tension": xt / s1, "fibre compression": -xc / s1,
                   "matrix tension": yt / s2, "matrix compression": -yc / s2,
                   "shear": sh / np.abs(t)}  # fmt: skip
            return {m: np.where(np.isfinite(r) & (r > 0), r, np.inf) for m, r in out.items()}
        st = kwargs.get("transverse_shear")
        st = 0.5 * yc if st is None else float(st)
        # the matrix in compression: (σ2/2St)² + ((Yc/2St)² - 1) σ2/Yc + (τ/S)² = 1 along the ray
        a = (s2 / (2 * st)) ** 2 + (t / sh) ** 2
        b = ((yc / (2 * st)) ** 2 - 1.0) * s2 / yc
        root = np.sqrt(b * b + 4.0 * a)
        pressed = np.where(b > 0, 2.0 / (b + root), (root - b) / (2.0 * a))
        out = {"fibre tension": np.where(s1 >= 0, 1.0 / np.hypot(s1 / xt, t / sh), np.inf),
               "fibre compression": np.where(s1 < 0, -xc / s1, np.inf),
               "matrix tension": np.where(s2 >= 0, 1.0 / np.hypot(s2 / yt, t / sh), np.inf),
               "matrix compression": np.where(s2 < 0, pressed, np.inf)}  # fmt: skip
    return out


def _by_points(ply, s, r, criterion, kwargs) -> tuple[np.ndarray, np.ndarray]:
    out, modes = np.empty(len(s)), []
    for i in range(len(s)):
        value, mode = strength_ratio(ply, s[i], None if r is None else r[i], criterion, **kwargs)
        out[i] = value
        modes.append(mode)
    return out, np.array(modes, dtype=object)
