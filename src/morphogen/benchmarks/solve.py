"""morphoGen's own solutions of the benchmarks: :func:`solve` computes the quantities of
a case by finite elements on a periodic conforming mesh of 10-node tetrahedra, by the
FFT solver on a voxel image (spheres, lattices) or by the lattice Boltzmann method
(flow), at a given resolution."""

from __future__ import annotations

import math
import time

import numpy as np

from morphogen.benchmarks.definitions import (
    FLOW_FRACTIONS,
    INCLUSION,
    MATRIX,
    SOLID,
    SPHERES_FRACTION,
    benchmark,
    microstructure,
    sphere_radius,
)

#: The methods of each benchmark, the first its default: ``"fe"`` (finite elements on a
#: periodic conforming mesh, 10-node tetrahedra; Taylor-Hood for the flow), ``"fft"``
#: (the FFT solver on voxels), ``"lbm"`` (the lattice Boltzmann method on voxels)
METHODS = {"spheres": ("fe", "fft"), "lattices": ("fe", "fft"), "flow": ("fe", "lbm")}

#: The resolution of each case and method: the size of the elements (``fe``) or the number
#: of voxels along an edge of the cell (``fft``, ``lbm``)
RESOLUTIONS = {
    ("spheres", "simple_cubic"): {"fe": 0.05, "fft": 128},
    ("spheres", "random"): {"fe": 0.07, "fft": 128},
    ("lattices", "octet"): {"fe": 0.025, "fft": 128},
    ("lattices", "gyroid"): {"fe": 0.04, "fft": 128},
    ("flow", "simple_cubic"): {"fe": 0.07, "lbm": 96},
    ("flow", "face_centred"): {"fe": 0.05, "lbm": 96},
    ("flow", "random"): {"fe": 0.09, "lbm": 96},
}

#: Coarse resolutions, for a check in seconds (the values within some per cent)
QUICK = {
    ("spheres", "simple_cubic"): {"fe": 0.2, "fft": 24},
    ("spheres", "random"): {"fe": 0.12, "fft": 32},
    ("lattices", "octet"): {"fe": 0.06, "fft": 32},
    ("lattices", "gyroid"): {"fe": 0.12, "fft": 32},
    ("flow", "simple_cubic"): {"fe": 0.2, "lbm": 24},
    ("flow", "face_centred"): {"fe": 0.15, "lbm": 24},
    ("flow", "random"): {"fe": 0.14, "lbm": 32},
}

#: The Hausdorff distance between the interfaces of the meshes and the surfaces of the
#: phases, as a share of the size of the elements (the 10-node elements then put their
#: nodes on the surfaces themselves)
HAUSDORFF = 0.1


def hausdorff_of(name: str, case: str, size: float) -> float:
    """The Hausdorff distance of the conforming meshes of a case of element size ``size``."""
    return HAUSDORFF * float(size)


#: The methods as the results files describe them
METHOD_TITLES = {
    "fe": "morphoGen, finite elements: periodic conforming meshes of 10-node tetrahedra, "
    "curved along the interfaces (Taylor-Hood P2-P1 for the flow)",
    "fft": "morphoGen, FFT solver: trilinear hexahedra on the voxels (Schneider, Merkert "
    "and Kabel 2017), conjugate gradients",
    "lbm": "morphoGen, lattice Boltzmann method: two relaxation times on the voxels "
    "(D3Q19), bounce-back walls",
}

#: The diagonals of the cube, along which the lattices give E111
DIAGONALS = ((1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1))


def _materials(name: str) -> dict:
    from morphogen.homogenization import VOID, Material

    if name == "spheres":
        return {0: Material(**MATRIX), 1: Material(**INCLUSION)}
    if name == "lattices":
        return {0: VOID, 1: Material(**SOLID)}
    return {0: VOID, 1: Material(**SOLID)}  # flow: the pores (0) and the spheres (1)


def stiffness_quantities(tensor, names) -> dict[str, float]:
    """The elastic quantities ``names`` of a 6 x 6 stiffness (Voigt order 11 22 33 23 31
    12, engineering shears): the components ``Cij`` (when ``C22`` is among the names), or
    else the means ``C11``, ``C12`` and ``C44`` of a cubic cell, ``bulk_modulus`` and
    ``shear_modulus`` (Voigt's projections), ``E100`` and ``E111`` (the Young's moduli
    along the edges and the diagonals, averaged over them) and ``zener_ratio``."""
    c = np.asarray(tensor, dtype=float)
    cubic = {
        "C11": float(np.mean(np.diag(c)[:3])),
        "C12": float(np.mean([c[0, 1], c[0, 2], c[1, 2]])),
        "C44": float(np.mean(np.diag(c)[3:])),
    }
    s = np.linalg.inv(c)

    def young(direction) -> float:
        n = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
        a = np.array([n[0] ** 2, n[1] ** 2, n[2] ** 2, n[1] * n[2], n[2] * n[0], n[0] * n[1]])
        return float(1.0 / (a @ s @ a))

    components = "C22" in names  # all the components, or the means of a cubic cell
    out = {}
    for name in names:
        if len(name) == 3 and name[0] == "C" and name[1:].isdigit():
            i, j = int(name[1]) - 1, int(name[2]) - 1
            out[name] = float(c[i, j]) if components else cubic[name]
    if "bulk_modulus" in names:
        out["bulk_modulus"] = float(
            (c[0, 0] + c[1, 1] + c[2, 2] + 2 * (c[0, 1] + c[0, 2] + c[1, 2])) / 9
        )
    if "shear_modulus" in names:
        normal = c[0, 0] + c[1, 1] + c[2, 2] - c[0, 1] - c[0, 2] - c[1, 2]
        out["shear_modulus"] = float((normal + 3 * (c[3, 3] + c[4, 4] + c[5, 5])) / 15)
    if "E100" in names:
        out["E100"] = float(np.mean([young(e) for e in np.eye(3)]))
    if "E111" in names:
        out["E111"] = float(np.mean([young(d) for d in DIAGONALS]))
    if "zener_ratio" in names:
        out["zener_ratio"] = 2.0 * cubic["C44"] / (cubic["C11"] - cubic["C12"])
    return out


def von_mises(stress) -> np.ndarray:
    """The von Mises stress of stresses in Voigt notation (``(..., 6)``)."""
    s = np.asarray(stress, dtype=float)
    d = (s[..., 0] - s[..., 1]) ** 2 + (s[..., 1] - s[..., 2]) ** 2 + (s[..., 2] - s[..., 0]) ** 2
    return np.sqrt(0.5 * d + 3.0 * (s[..., 3] ** 2 + s[..., 4] ** 2 + s[..., 5] ** 2))


def weighted_percentile(values, weights, q: float) -> float:
    """The value below which lies the fraction ``q`` of the total weight (the weights the
    volumes of the elements or voxels): the inverse of the cumulative distribution,
    interpolated between the midpoints of the sorted values."""
    v = np.asarray(values, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    order = np.argsort(v)
    v, w = v[order], w[order]
    cumulative = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, cumulative, v))


def stress_quantities(response, phase: int = 1) -> dict[str, float]:
    """``mean_von_mises`` and ``von_mises_99`` of the phase ``phase`` from a response to
    a uniaxial macroscopic stress ``Sigma_11`` solved with its fields (element means on a
    mesh, voxel values on an image), both over ``Sigma_11``."""
    sol = response.solution
    sigma = float(response.components()["S11"])
    stress = np.asarray(sol.fields["stress"], dtype=float)
    support = sol.support
    if stress.ndim == 2:  # a mesh: the element means, weighted by their volumes
        weights = np.abs(support.volumes())
        keep = np.asarray(support.phase) == phase
    else:  # an image: its voxels
        stress = stress.reshape(-1, 6)
        keep = np.asarray(support.data).ravel() == phase
        weights = np.ones(len(keep))
    vm = von_mises(stress[keep]) / sigma
    w = weights[keep]
    return {
        "mean_von_mises": float(np.sum(vm * w) / np.sum(w)),
        "von_mises_99": weighted_percentile(vm, w, 0.99),
    }


def _discretization(method: str, resolution, sample) -> tuple[str, int]:
    if method == "fe":
        n = len(sample.elements)
        return f"periodic conforming mesh of 10-node tetrahedra, size {resolution}: {n} elements", n
    n = int(np.prod(sample.shape))
    return f"{resolution}^3 voxels", n


def solve(name: str, case: str, *, method: str | None = None, resolution=None,
          quick: bool = False) -> dict:  # fmt: skip
    """The quantities of a case computed by morphoGen: ``method`` one of
    :data:`METHODS` of the benchmark (its first by default), ``resolution`` the size of
    the elements or the number of voxels along an edge (:data:`RESOLUTIONS`, or
    :data:`QUICK` with ``quick``).

    Returns ``{"method", "resolution", "discretization", "unknowns", "time_s",
    "values"}``, ``values`` the quantities of the case by their names."""
    from morphogen.homogenization import Loading, homogenize
    from morphogen.mesh import conforming_mesh

    bench = benchmark(name)
    spec = bench.case(case)
    methods = METHODS[name]
    method = method or methods[0]
    if method not in methods:
        raise ValueError(f"benchmark {name}: method one of {list(methods)}, got {method!r}")
    if resolution is None:
        resolution = (QUICK if quick else RESOLUTIONS)[(name, case)][method]
    names = [q.name for q in spec.quantities]
    micro = microstructure(name, case)
    materials = _materials(name)
    t0 = time.perf_counter()
    if method == "fe":
        phases = "solid" if name == "lattices" else "all"
        sample = conforming_mesh(micro, size=float(resolution), order=2, phases=phases,
                                 sharp_edges=False,
                                 hausdorff=hausdorff_of(name, case, resolution))  # fmt: skip
    else:
        resolution = int(resolution)
        sample = micro.voxelize(shape=resolution)
    values: dict[str, float] = {}
    if name == "spheres":
        out = homogenize(sample, materials, properties=["stiffness", "conductivity_tensor"])
        values.update(stiffness_quantities(out["stiffness.periodic"]["tensor"], names))
        k = np.asarray(out["conductivity_tensor.periodic"]["tensor"], dtype=float)
        values.update(
            {f"K{i + 1}{i + 1}": float(k[i, i]) for i in range(3) if f"K{i + 1}{i + 1}" in names}
        )
        values["conductivity"] = float(np.trace(k) / 3.0)
    elif name == "lattices":
        pull = {"pull": Loading("stress", (1.0, 0.0, 0.0, 0.0, 0.0, 0.0))}
        out = homogenize(sample, materials, properties=["stiffness"], loadings=pull, fields=True)
        values.update(stiffness_quantities(out["stiffness.periodic"]["tensor"], names))
        if method == "fe":
            values["relative_density"] = float(
                np.abs(sample.volumes()).sum() / np.prod(sample.size)
            )
        else:
            values["relative_density"] = float(np.mean(np.asarray(sample.data) == 1))
        values.update(stress_quantities(out["pull.periodic"]))
    else:
        values.update(_flow(name, case, method, sample, materials, names))
    elapsed = time.perf_counter() - t0
    text, unknowns = _discretization(method, resolution, sample)
    return {
        "method": method,
        "resolution": resolution,
        "discretization": text,
        "unknowns": unknowns,
        "time_s": round(elapsed, 1),
        "values": {n: values[n] for n in names if n in values},
    }


def _flow(name, case, method, sample, materials, names) -> dict[str, float]:
    from morphogen.homogenization.flow import permeability_tensor
    from morphogen.homogenization.mesh_flow import mesh_permeability

    if case == "random":
        a, c, axes = sphere_radius(SPHERES_FRACTION, 50), SPHERES_FRACTION, (0, 1, 2)
    elif case == "face_centred":
        a, c, axes = sphere_radius(FLOW_FRACTIONS[case], 4), FLOW_FRACTIONS[case], (0,)
    else:
        a, c, axes = sphere_radius(FLOW_FRACTIONS[case]), FLOW_FRACTIONS[case], (0,)
    if method == "fe":
        res = mesh_permeability(sample, materials, axes=axes)
    else:
        res = permeability_tensor(sample, materials, axes=axes, tol=1e-7)
    k = np.asarray(res["tensor"], dtype=float)
    diagonal = [float(k[i, i]) / a**2 for i in axes]
    out = {}
    if case == "random":
        out.update({f"K{i + 1}{i + 1}": diagonal[i] for i in range(3)})
    out["permeability"] = float(np.mean(diagonal))
    out["drag"] = 2.0 / (9.0 * c * out["permeability"])
    if not math.isfinite(out["drag"]):
        raise ArithmeticError("the permeability is zero")
    return {n: v for n, v in out.items() if n in names}


def document(name: str, *, cases=None, method: str | None = None, resolution=None,
             quick: bool = False, progress=None) -> dict:  # fmt: skip
    """The results document of morphoGen for the benchmark ``name`` (see
    :mod:`morphogen.benchmarks.results`): the cases ``cases`` (all by default) solved by
    :func:`solve` with ``method``, ``resolution`` (one for every case, or those of
    :data:`RESOLUTIONS`) and ``quick``; ``progress(case, solution)`` is called after each
    case."""
    import datetime

    import morphogen
    from morphogen.benchmarks.results import template

    bench = benchmark(name)
    method = method or METHODS[name][0]
    if method not in METHODS[name]:
        raise ValueError(f"benchmark {name}: method one of {list(METHODS[name])}, got {method!r}")
    chosen = [c.name for c in bench.cases] if cases is None else list(cases)
    doc = template(name, code="morphoGen")
    doc["code_version"] = morphogen.__version__
    doc["date"] = datetime.date.today().isoformat()
    doc["method"] = METHOD_TITLES[method]
    doc["cases"] = {}
    for case in chosen:
        res = solve(name, case, method=method, resolution=resolution, quick=quick)
        doc["cases"][case] = {
            "discretization": res["discretization"],
            "time_s": res["time_s"],
            "values": res["values"],
        }
        if progress is not None:
            progress(case, res)
    return doc
