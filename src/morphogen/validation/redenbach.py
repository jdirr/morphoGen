"""The Laguerre models of the cells of foams of Redenbach (2009): the statistics of the cells
of the Laguerre tessellations of dense packings of spheres, and their fit to two open
foams.

Redenbach, C. (2009). Microstructure models for cellular materials. *Computational
Materials Science* 44, 1397–1407, doi:10.1016/j.commatsci.2008.09.018.

The spheres, 10 000 in the periodic unit cube, are packed by the force-biased algorithm
(Bezrukov, Bargieł & Stoyan 2002) to the volume fractions ``V_V`` of 30, 40, 50 and 60 %,
their volumes of a lognormal or a gamma law of coefficient of variation ``c`` (0.2 to 2):
their Laguerre cells, whose mean volume is ``1 / N_V = 10^-4``, are measured by their volume
``v``, surface area ``s``, mean width ``d`` and number of faces ``F_C`` (and of edges per
face ``E_F``). The paper gives:

* :data:`FACES` and :data:`FACE_EDGES` (Tables 1 and 2): the statistics of ``F_C`` and
  ``E_F`` at the corners of the design and of the Poisson–Voronoi tessellation;
* :data:`POLYNOMIALS` (Tables 6 and 7): the cubic polynomials in ``c`` of the means and
  standard deviations of ``v``, ``s``, ``d`` and ``F_C`` for each law and fraction
  (:func:`polynomial`, :func:`scale_free`: the values of cells of unit mean volume);
* :data:`FOAMS` (Tables 3 and 4): the moments of the cells of an open aluminium foam and
  of an open polymer foam, reconstructed from tomographies, and the models fitted to them,
  :data:`FITS`, which :func:`fit_foam` reproduces from the polynomials (Sec. 5).

:func:`cell_moments` takes the statistics of the cells of a tessellation
(:meth:`~morphogen.models.tessellation.Tessellation.cell_statistics`) to compare a model
of morphoGen with the paper or to fit real cells. The models of morphoGen are the
``laguerre`` tessellations of germs ``packing`` with ``packing_method: force_biased`` and
the radii of the volumes of a law (``radius: {type: radius_of_volume, volume: ...}``).
"""

from __future__ import annotations

import numpy as np

#: The laws of the volumes of the spheres and the volume fractions of the packings
LAWS = ("lognormal", "gamma")
FRACTIONS = (0.3, 0.4, 0.5, 0.6)
#: The number of cells per unit volume of the simulations (the mean cell volume ``1 / N_V``)
CELLS = 10_000
#: The characteristics of the polynomials, in the order of the eight moments of the fits
MOMENTS = ("mean_v", "std_v", "mean_s", "std_s", "mean_d", "std_d", "mean_F", "std_F")

#: Table 1: the statistics of ``F_C`` (mean, std, min, max, most frequent) by law, fraction
#: and ``c``; ``("poisson_voronoi", None, None)`` the Poisson–Voronoi tessellation (Kumar et
#: al. 1992; the maximum 71 of gamma, 60 %, 0.2 as printed: a misprint, 20 to 21 elsewhere)
FACES = {
    ("lognormal", 0.3, 0.2): (13.946, 1.359, 9, 20, 13),
    ("lognormal", 0.3, 2.0): (13.587, 5.752, 5, 129, 10),
    ("lognormal", 0.6, 0.2): (14.145, 1.429, 9, 21, 13),
    ("lognormal", 0.6, 2.0): (13.371, 6.001, 4, 131, 9),
    ("gamma", 0.3, 0.2): (13.947, 1.368, 9, 20, 14),
    ("gamma", 0.3, 2.0): (13.783, 6.535, 4, 71, 10),
    ("gamma", 0.6, 0.2): (14.156, 1.444, 9, 71, 14),
    ("gamma", 0.6, 2.0): (12.912, 7.427, 4, 861, 8),
    ("poisson_voronoi", None, None): (15.535, 3.335, 4, 36, 15),
}

#: Table 2: the statistics of ``E_F``, the number of edges per face, as :data:`FACES`
FACE_EDGES = {
    ("lognormal", 0.3, 0.2): (5.135, 0.805, 3, 10, 5),
    ("lognormal", 0.3, 2.0): (5.117, 1.126, 3, 11, 5),
    ("lognormal", 0.6, 0.2): (5.146, 0.944, 3, 10, 5),
    ("lognormal", 0.6, 2.0): (5.104, 1.104, 3, 11, 5),
    ("gamma", 0.3, 0.2): (5.135, 0.806, 3, 10, 5),
    ("gamma", 0.3, 2.0): (5.129, 1.359, 3, 11, 5),
    ("gamma", 0.6, 0.2): (5.147, 0.951, 3, 10, 5),
    ("gamma", 0.6, 2.0): (5.077, 1.276, 3, 11, 5),
    ("poisson_voronoi", None, None): (5.228, 1.5763, 3, 15, 5),
}

#: Tables 6 (lognormal) and 7 (gamma): the coefficients ``(a0, a1, a2, a3)`` of the cubic
#: ``a0 + a1 c + a2 c^2 + a3 c^3`` of each characteristic (units of the simulations: cells
#: of mean volume ``10^-4``; the mean volume is not a polynomial), by law and fraction
POLYNOMIALS = {
    "lognormal": {
        "std_v": {
            0.3: (1.3161e-6, 6.3970e-5, -3.4098e-6, -1.1145e-6),
            0.4: (1.1067e-6, 7.0422e-5, -5.4062e-6, -4.3726e-7),
            0.5: (-9.6604e-8, 7.9530e-5, -9.5563e-6, 9.7729e-7),
            0.6: (-1.3124e-6, 8.9323e-5, -1.4843e-5, 2.9713e-6),
        },
        "mean_s": {
            0.3: (1.1567e-2, -1.9645e-4, -9.1712e-5, 4.1074e-5),
            0.4: (1.1589e-2, -2.5290e-4, -1.4496e-4, 5.4395e-5),
            0.5: (1.1625e-2, -2.9410e-4, -2.2602e-4, 7.8692e-5),
            0.6: (1.1655e-2, -3.4980e-4, -2.8571e-4, 9.6400e-5),
        },
        "std_s": {
            0.3: (-6.8615e-6, 5.1487e-3, -1.5146e-3, 1.7784e-4),
            0.4: (-2.2614e-5, 5.6652e-3, -1.7838e-3, 2.3981e-4),
            0.5: (-4.1122e-5, 6.0703e-3, -1.8805e-3, 2.4927e-4),
            0.6: (-7.0395e-5, 6.5335e-3, -2.0383e-3, 2.7782e-4),
        },
        "mean_d": {
            0.3: (6.3032e-2, -9.9379e-4, -1.7109e-4, 1.3159e-4),
            0.4: (6.3183e-2, -1.2959e-3, -4.2287e-4, 1.9873e-4),
            0.5: (6.3331e-2, -1.3494e-3, -9.7520e-4, 3.6410e-4),
            0.6: (6.3507e-2, -1.7405e-3, -1.1689e-3, 4.2936e-4),
        },
        "std_d": {
            0.3: (5.2893e-4, 1.2483e-2, -4.2217e-3, 5.3007e-4),
            0.4: (4.9682e-4, 1.3888e-2, -5.0914e-3, 7.2047e-4),
            0.5: (5.2187e-4, 1.4679e-2, -5.1513e-3, 6.7098e-4),
            0.6: (4.8492e-4, 1.5801e-2, -5.5565e-3, 7.3205e-4),
        },
        "mean_F": {
            0.3: (14.0672, -0.5366, 0.1088, 0.0212),
            0.4: (14.1037, -0.3827, -0.0299, 0.0370),
            0.5: (14.1905, -0.3862, -0.0825, 0.0465),
            0.6: (14.2240, -0.3124, -0.2262, 0.0857),
        },
        "std_F": {
            0.3: (0.5411, 4.1188, -0.7604, -0.0010),
            0.4: (0.6214, 3.8959, -0.6470, -0.0088),
            0.5: (0.6392, 3.9078, -0.6394, -0.0067),
            0.6: (0.6304, 3.9897, -0.6420, -0.0067),
        },
    },
    "gamma": {
        "std_v": {
            0.3: (5.8730e-7, 6.8589e-5, -7.1334e-6, 1.7881e-7),
            0.4: (6.8166e-7, 7.2119e-5, -4.6427e-6, -4.0185e-7),
            0.5: (7.5362e-7, 7.5510e-5, -2.8699e-6, -4.2969e-7),
            0.6: (-3.8865e-8, 8.3531e-5, -6.8872e-6, 1.4845e-6),
        },
        "mean_s": {
            0.3: (1.1571e-2, -2.0433e-4, -1.3293e-4, 5.0227e-5),
            0.4: (1.1581e-2, -1.6254e-4, -3.5745e-4, 1.1192e-4),
            0.5: (1.1602e-2, -1.2160e-4, -5.6154e-4, 1.5954e-4),
            0.6: (1.1624e-2, -1.3455e-4, -6.9351e-4, 1.8402e-4),
        },
        "std_s": {
            0.3: (-1.2036e-5, 5.1447e-3, -1.0443e-3, 5.1349e-5),
            0.4: (-1.6573e-5, 5.5224e-3, -1.0256e-3, 2.6530e-5),
            0.5: (-1.0656e-5, 5.8095e-3, -9.3196e-4, -5.6180e-6),
            0.6: (-4.4855e-5, 6.2940e-3, -1.0718e-3, 3.3691e-5),
        },
        "mean_d": {
            0.3: (6.3038e-2, -1.0515e-3, -3.3075e-4, 1.7518e-4),
            0.4: (6.3079e-2, -7.1186e-4, -1.5932e-3, 5.3538e-4),
            0.5: (6.3234e-2, -5.8558e-4, -2.5898e-3, 7.8237e-4),
            0.6: (6.3306e-2, -5.4686e-4, -3.4009e-3, 9.5329e-4),
        },
        "std_d": {
            0.3: (4.6326e-4, 1.2601e-2, -2.5566e-3, -2.6642e-5),
            0.4: (4.4324e-4, 1.3708e-2, -2.6101e-3, -9.6015e-5),
            0.5: (4.8614e-4, 1.4415e-2, -2.2076e-3, -2.6409e-4),
            0.6: (4.4636e-4, 1.5356e-2, -1.9692e-3, -3.9188e-4),
        },
        "mean_F": {
            0.3: (14.1312, -0.9164, 0.5423, -0.0844),
            0.4: (14.1440, -0.4866, -0.0749, 0.0787),
            0.5: (14.1789, -0.2101, -0.4977, 0.1811),
            0.6: (14.2116, -0.1171, -0.7065, 0.2209),
        },
        "std_F": {
            0.3: (0.5143, 4.2020, -0.3393, -0.1304),
            0.4: (0.6199, 3.7731, 0.1132, -0.2162),
            0.5: (0.6629, 3.6388, 0.3382, -0.2692),
            0.6: (0.6565, 3.7028, 0.3961, -0.2804),
        },
    },
}

#: Tables 3 and 4: the mean and standard deviation of the volume (mm³), surface area (mm²),
#: mean width (mm) and number of faces of the cells of the two open foams (1038 cells of
#: the aluminium foam, 275 of the polymer foam), as in :data:`MOMENTS`
FOAMS = {
    "aluminium": (20.174, 2.7505, 41.015, 3.6708, 3.649, 0.1740, 13.838, 1.2030),
    "polymer": (59.183, 13.986, 84.000, 14.595, 5.218, 0.568, 13.722, 1.921),
}

#: Sec. 5: the fraction and the ``c`` fitted to each foam for each law, on the eight
#: moments (``"all"``) and on the four means only (``"means"``)
FITS = {
    ("aluminium", "lognormal", "all"): (0.6, 0.172),
    ("aluminium", "gamma", "all"): (0.6, 0.169),
    ("aluminium", "lognormal", "means"): (0.3, 0.138),
    ("aluminium", "gamma", "means"): (0.3, 0.192),
    ("polymer", "lognormal", "all"): (0.6, 0.342),
    ("polymer", "gamma", "all"): (0.6, 0.338),
    ("polymer", "lognormal", "means"): (0.3, 0.273),
    ("polymer", "gamma", "means"): (0.3, 0.292),
}


def _check(law: str, fraction: float) -> tuple[str, float]:
    if law not in LAWS:
        raise ValueError(f"redenbach: a law among {', '.join(LAWS)}, got {law!r}")
    fraction = round(float(fraction), 6)
    if fraction not in FRACTIONS:
        raise ValueError(f"redenbach: a fraction among {FRACTIONS}, got {fraction}")
    return law, fraction


def polynomial(law: str, characteristic: str, fraction: float, c) -> np.ndarray:
    """The polynomial of Tables 6–7 of a characteristic (one of :data:`MOMENTS`) for a law
    and a fraction, at the coefficients of variation ``c`` of the volumes of the spheres
    (units of the simulations: cells of mean volume ``10^-4``)."""
    law, fraction = _check(law, fraction)
    c = np.asarray(c, dtype=float)
    if characteristic == "mean_v":
        return np.full(c.shape, 1.0 / CELLS)
    try:
        a = POLYNOMIALS[law][characteristic][fraction]
    except KeyError:
        raise ValueError(f"redenbach: a characteristic among {MOMENTS}") from None
    return a[0] + c * (a[1] + c * (a[2] + c * a[3]))


def model_moments(law: str, fraction: float, c: float) -> np.ndarray:
    """The eight moments of :data:`MOMENTS` of the model of a law, a fraction and a ``c``
    (units of the simulations)."""
    return np.array([float(polynomial(law, m, fraction, c)) for m in MOMENTS])


def scale_free(law: str, fraction: float, c: float) -> dict[str, float]:
    """The characteristics of the model, for cells of unit mean volume: the coefficient of
    variation of the volumes, the mean and standard deviation of ``s / v̄^(2/3)``, of
    ``d / v̄^(1/3)`` and of the number of faces."""
    m = model_moments(law, fraction, c)
    v = 1.0 / CELLS
    return {
        "cv_volume": float(m[1] / v),
        "mean_area": float(m[2] / v ** (2 / 3)),
        "std_area": float(m[3] / v ** (2 / 3)),
        "mean_width": float(m[4] / v ** (1 / 3)),
        "std_width": float(m[5] / v ** (1 / 3)),
        "mean_faces": float(m[6]),
        "std_faces": float(m[7]),
    }


def cell_moments(statistics: dict) -> np.ndarray:
    """The eight moments of :data:`MOMENTS` (volume, surface area, mean width and number of
    faces: their mean and standard deviation) of the cells measured in the statistics of
    :meth:`~morphogen.models.tessellation.Tessellation.cell_statistics`."""
    inside = np.asarray(statistics["inside"], dtype=bool)
    out = []
    for key in ("volume", "area", "mean_width", "faces"):
        x = np.asarray(statistics[key], dtype=float)[inside]
        out += [float(x.mean()), float(x.std())]
    return np.array(out)


def fit_foam(moments, law: str, *, means_only: bool = False, steps: int = 2001):
    """The model of Redenbach (2009, Sec. 5) closest to the moments of real cells (as
    :data:`MOMENTS`: the means and standard deviations of their volume, surface area, mean
    width and number of faces, in any unit of length): the cells scaled to the mean volume
    ``10^-4`` (lengths by ``a = (10^-4 / v̄)^(1/3)``), the relative distance
    ``d_e = (Σ_i ((m_i - p_i(c)) / m_i)²)^(1/2)`` to the polynomials of each fraction
    minimized over ``c`` in ``[0, 2]`` (on a grid of ``steps`` values), the fraction of
    least distance kept. With ``means_only``, the four means only. Returns the fraction,
    ``c``, the distance and the moments of the model in the units of the data."""
    m = np.asarray(moments, dtype=float).reshape(8)
    a = (1.0 / (CELLS * m[0])) ** (1.0 / 3.0)
    powers = np.array([3, 3, 2, 2, 1, 1, 0, 0])
    scaled = m * a**powers
    use = np.array([0, 2, 4, 6]) if means_only else np.arange(8)
    grid = np.linspace(0.0, 2.0, int(steps))
    best = None
    for fraction in FRACTIONS:
        p = np.array([polynomial(law, key, fraction, grid) for key in MOMENTS])  # (8, k)
        d = np.sqrt((((scaled[use, None] - p[use]) / scaled[use, None]) ** 2).sum(axis=0))
        k = int(np.argmin(d))
        if best is None or d[k] < best[2]:
            best = (fraction, float(grid[k]), float(d[k]), p[:, k] / a**powers)
    return best


def compare(statistics: dict, law: str, fraction: float, c: float) -> dict[str, tuple]:
    """The characteristics of cells measured by
    :meth:`~morphogen.models.tessellation.Tessellation.cell_statistics` beside those of the
    model of the paper at the same law, fraction and ``c`` (:func:`scale_free`): for each,
    the value of the cells and that of the paper."""
    inside = np.asarray(statistics["inside"], dtype=bool)
    v = np.asarray(statistics["volume"], dtype=float)[inside]
    mean = float(v.mean())
    s = np.asarray(statistics["area"], dtype=float)[inside] / mean ** (2 / 3)
    d = np.asarray(statistics["mean_width"], dtype=float)[inside] / mean ** (1 / 3)
    faces = np.asarray(statistics["faces"], dtype=float)[inside]
    ours = {
        "cv_volume": float(v.std() / mean),
        "mean_area": float(s.mean()),
        "std_area": float(s.std()),
        "mean_width": float(d.mean()),
        "std_width": float(d.std()),
        "mean_faces": float(faces.mean()),
        "std_faces": float(faces.std()),
    }
    paper = scale_free(law, fraction, c)
    return {key: (ours[key], paper[key]) for key in ours}


def face_relation(mean_faces: float) -> float:
    """The mean number of edges of the faces of a normal tessellation of mean number of
    faces per cell ``F̄_C``: ``6 - 12 / F̄_C`` (each vertex in four cells, each edge in
    three)."""
    return 6.0 - 12.0 / float(mean_faces)


__all__ = [
    "CELLS",
    "FACES",
    "FACE_EDGES",
    "FITS",
    "FOAMS",
    "FRACTIONS",
    "LAWS",
    "MOMENTS",
    "POLYNOMIALS",
    "cell_moments",
    "compare",
    "face_relation",
    "fit_foam",
    "model_moments",
    "polynomial",
    "scale_free",
]
