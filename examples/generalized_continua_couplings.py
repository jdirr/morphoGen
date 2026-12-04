"""Multiphysical couplings of generalized continua: three studies against their closed forms.

1. Thermoelasticity: the twist of a heated chiral Cosserat cylinder against its radius, the
   thermal bending of a plate with the gradient of entropy (Forest & Amestoy 2008) by the
   elements and in closed form, and the effective thermal expansion of a Cosserat cell
   against Levin's exact relation.
2. Flexoelectricity: the apparent piezoelectric coefficient of a bent plate against its
   thickness, and the apparent piezoelectricity of cells of triangular inclusions in a
   non-piezoelectric solid, which vanishes as the cell grows.
3. Scalar transport: the second gradient tensor of a laminate and the dispersion of its
   lowest Bloch branch, from the correctors and exactly.

    python examples/generalized_continua_couplings.py
"""

import numpy as np

from morphogen._platform import full_speed
from morphogen.continua import (
    CosseratElasticity,
    FlexoelectricElasticity,
    GeneralizedProblem,
    HypertemperatureElasticity,
    ThermalExpansion,
    chiral_twist,
    dispersion,
    effective_thermal_expansion,
    electromechanical_cell,
    flexoelectric_plate,
    hypertemperature_plate,
    laminate_dispersion,
    laminate_transport_gradient,
    transport_gradient,
)
from morphogen.continua.meshes import tensor_mesh
from morphogen.mesh.triangles import rectangle_mesh


def plate_curvature(law, h, n=32, gradient=0.5):
    """The curvature of a free plate under a linear temperature (cylindrical bending: the
    elements periodic along the plate, the energy minimized over stretching and bending)."""
    size = h / n
    p = GeneralizedProblem(rectangle_mesh((0, -h / 2), (2 * size, h / 2), (2, n), order=2), law)
    x = p.mesh.nodes
    units = []
    for e0, kappa in ((1.0, 0.0), (0.0, 1.0)):
        u = np.column_stack([(e0 - kappa * x[:, 1]) * x[:, 0], 0.5 * kappa * x[:, 0] ** 2])
        units.append(p.solve(periodic=(0,), macro=p.space.vector(displacement=u)).values)
    k = p.stiffness()
    load = p.body_load(lambda y: np.stack([0 * y[..., 0], 0 * y[..., 0], gradient * y[..., 1]], -1))
    q = np.array([[a @ k @ b for b in units] for a in units])
    return np.linalg.solve(q, [a @ load for a in units])[1] / gradient


def study_thermoelasticity():
    print("1. Thermoelasticity of generalized continua")
    law = CosseratElasticity(1.3, 1.2, 0.2, 0.07, 0.035, 0.015)
    for radius in (0.03, 0.3, 3.0, 30.0):
        twist = chiral_twist(law, 0.5, radius, 1.0)
        print(
            f"   chiral cylinder of radius {radius:5.2f}: twist {twist:.3e} per kelvin and length"
        )
    law = HypertemperatureElasticity(1.0, 1.0, 0.1, 1.0, 1.0, 0.0369)
    for h in (0.3, 1.0, 3.0):
        ref = hypertemperature_plate(law, h)
        fe = plate_curvature(law, h) / ref["classical"]
        print(
            f"   plate of thickness {h}: curvature / classical {ref['ratio']:.4f} (elements "
            f"{fe:.4f}), length {ref['length']:.3f}"
        )
    xs = np.linspace(0, 1, 9)
    mesh = tensor_mesh(xs, xs, lambda c: (np.linalg.norm(c - 0.5, axis=1) < 0.3).astype(int))
    laws = {0: CosseratElasticity(1.0, 0.5, 0.5, 0.0, 0.01, 0.01),
            1: CosseratElasticity(10.0, 5.0, 5.0, 0.0, 0.1, 0.1)}  # fmt: skip
    cell = effective_thermal_expansion(
        mesh,
        laws,
        {
            0: ThermalExpansion.isotropic("cosserat", 3e-5),
            1: ThermalExpansion.isotropic("cosserat", 1e-5),
        },
    )
    c1, c2 = (
        np.array([[l + 2 * m, l, 0], [l, l + 2 * m, 0], [0, 0, m]]) for l, m in ((1, 0.5), (10, 5))
    )
    b1, b2 = 4.0 * 3e-5 * np.array([1, 1, 0]), 40.0 * 1e-5 * np.array([1, 1, 0])
    levin = b1 + (cell.stiffness - c1) @ np.linalg.solve(c2 - c1, b2 - b1)
    print(f"   Cosserat cell: thermal stress {cell.stress[0]:.6e}, Levin {levin[0]:.6e}")


def study_flexoelectricity():
    print("2. Flexoelectricity")
    law = FlexoelectricElasticity.isotropic(1.0, 1.0, 1.0, 0.3, 0.1, length=0.1)
    for h in (0.1, 1.0, 10.0):
        ref = flexoelectric_plate(law, h)
        print(
            f"   plate of thickness {h:5.1f}: apparent piezoelectric coefficient "
            f"{ref['apparent_piezoelectric']:.4e}, open-circuit voltage per curvature "
            f"{ref['voltage']:.4e}"
        )
    matrix = FlexoelectricElasticity.isotropic(1.0, 1.0, 1.0, 0.05, 0.02, length=0.02)
    inclusion = FlexoelectricElasticity.isotropic(10.0, 10.0, 5.0, 0.0, 0.0, length=0.02)
    for size in (1.0, 2.0, 4.0):
        n = 24
        xs = np.linspace(-size / 2, size / 2, n + 1)

        def phase(c, xs=xs, size=size, n=n):
            i = np.clip(np.searchsorted(xs, c) - 1, 0, n - 1)
            x, y = (0.5 * (xs[i] + xs[i + 1]) / size).T
            return ((y > -0.2) & (y < 0.4) & (np.abs(x) < (0.4 - y) / np.sqrt(3))).astype(int)

        cell = electromechanical_cell(tensor_mesh(xs, xs, phase), {0: matrix, 1: inclusion})
        e = cell.piezoelectric[1, 1]
        print(
            f"   triangular inclusions, cell {size}: e*_222 {e:.4e}, times the size {e * size:.4e}"
        )


def study_transport():
    print("3. Higher-order homogenization of conduction")
    k = {0: 1.0, 1: 10.0}
    mesh = rectangle_mesh((0, 0), (0.125, 1.0), (2, 16), order=2)
    yc = mesh.nodes[mesh.elements[:, :3]].mean(axis=1)[:, 1]
    mesh.phase[:] = np.where(np.abs(yc - 0.5) < 0.25, 0, 1)
    t = transport_gradient(mesh, k)
    kh, a = laminate_transport_gradient([10.0, 1.0, 10.0], [0.25, 0.5, 0.25])
    print(
        f"   laminate: k^h {t.conductivity[1, 1]:.6f} ({kh:.6f}), "
        f"A {t.gradient[2, 2]:.6f} ({a:.6f})"
    )
    l2, l4 = dispersion(mesh, k, 1.0, direction=(0, 1))
    q = np.array([0.5, 1.0, 2.0])
    exact = laminate_dispersion([10.0, 1.0, 10.0], 1.0, [0.25, 0.5, 0.25], q)
    for qi, ex in zip(q, exact, strict=True):
        print(
            f"   q = {qi}: exact {ex:.6f}, second order {l2 * qi**2:.6f}, fourth order "
            f"{l2 * qi**2 + l4 * qi**4:.6f}"
        )


if __name__ == "__main__":
    full_speed()
    study_thermoelasticity()
    study_flexoelectricity()
    study_transport()
