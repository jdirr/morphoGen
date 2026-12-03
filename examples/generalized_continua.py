"""Generalized continua: three studies against their closed forms.

1. The hole of a Cosserat plate: its stress concentration against the ratio of its radius to
   the length of the couple stresses, by the elements and by the formula of Kaloni &
   Ariman.
2. The laminate of a soft channel between hard walls in single slip: the size effect of its
   Cosserat and micromorphic crystal plasticity (Cordero et al. 2010), in closed form and by
   the elements at one period.
3. The plane cell of square inclusions of Forest, Dendievel & Canova (1999): its effective
   Cosserat moduli by the two schemes, and the strain gradient tensor of its classical
   counterpart.

    python examples/generalized_continua.py
"""

import numpy as np

from morphogen.continua import (
    CauchyElasticity,
    CosseratElasticity,
    GeneralizedProblem,
    PlasticProblem,
    SlipCrystal,
    cosserat_hole_concentration,
    cosserat_laminate,
    generalized_cell,
    micromorphic_laminate,
    size_effect,
    strain_gradient,
)
from morphogen.continua.meshes import graded, plate_with_hole, tensor_mesh


def hole(law, width=40.0):
    """The hoop stress at the top of the hole of a quarter plate pulled along x."""
    p = GeneralizedProblem(plate_with_hole(1.0, width, radial=56, angular=48, grading=1.1), law)
    x = p.mesh.nodes
    left = np.flatnonzero(np.abs(x[:, 0]) < 1e-12)
    bottom = np.flatnonzero(np.abs(x[:, 1]) < 1e-12)
    corner = p.space.corner
    held = [
        (left, [0], 0.0),
        (bottom, [1], 0.0),
        (left[corner[left]], [2], 0.0),
        (bottom[corner[bottom]], [2], 0.0),
    ]
    edges = p.space.boundary_edges()
    right = edges[np.abs(x[edges[:, 2], 0] - width) < 1e-9]
    pull = p.space.edge_load(right, lambda pos, n: np.tile([1.0, 0.0, 0.0], (len(pos), 1)))
    s = p.solve(held, pull)
    top = int(np.argmin(np.linalg.norm(x - [0.0, 1.0], axis=1)))
    around = np.flatnonzero((p.mesh.elements[:, :3] == top).any(axis=1))
    lam = (p.mesh.elements[around, :3] == top).astype(float)
    return float(p.fields_at(s.values, around, lam)[1][:, 0].mean())


def study_hole():
    print("1. Hole of a Cosserat plate (plane strain, nu = 0.25, N^2 = 0.5)")
    classical = hole(CosseratElasticity(1.0, 1.0, 0.0, 0.0, 1e-6, 1e-6))
    print(f"   classical plate of the same mesh: {classical:.4f}")
    for ell in (0.1, 0.3, 1.0, 3.0):
        law = CosseratElasticity(1.0, 1.0, 1.0, 0.0, 2 * ell**2, 2 * ell**2)
        fe = 3.0 * hole(law) / classical
        exact = cosserat_hole_concentration(law, 1.0)
        print(f"   l/a = {ell:4.1f}: elements {fe:.4f}, Kaloni & Ariman {exact:.4f}")


def study_laminate():
    print("2. Laminate in single slip (mu = 35 GPa, tau_c = 40 MPa, f_s = 0.7)")
    mu, mu_c, tau_c = 35000.0, 1e6, 40.0
    lengths = np.logspace(-5, -1, 81)  # periods, mm

    def hardening(period):
        return micromorphic_laminate(
            0.01, 0.7 * period, 0.3 * period, tau_c, mu, 133829.0, 2e-2, 2e-5
        ).hardening

    stress, lc, n = size_effect(hardening, lengths, tau_c=tau_c)
    for period, value in zip(lengths[::20], stress[::20], strict=True):
        print(f"   period {period:.0e} mm: flow stress at 0.2 % of slip {value:.1f} MPa")
    print(f"   transition length {lc:.2e} mm, scaling exponent {n:.3f}")
    # the elements at one period of 1 µm, Cosserat crystals
    period, fs = 1e-3, 0.7
    s, h = fs * period, (1 - fs) * period
    soft_x = np.linspace(-s / 2, s / 2, 21)
    half = graded(s / 2, period / 2, 20, 1.25)
    xs = np.unique(np.round(np.concatenate([-half[::-1], soft_x, half]), 15))
    strip = tensor_mesh(xs, [0.0, period / 50], lambda c: (np.abs(c[:, 0]) > s / 2).astype(int))
    law = CosseratElasticity(2 * mu, mu, mu_c, 0.0, 1e-5, 1e-5)
    channel = SlipCrystal(law, (0.0,), tau_c, viscosity=0.04, exponent=20.0)
    problem = PlasticProblem(strip, {0: channel, 1: SlipCrystal(law)})
    y = problem.mesh.nodes[:, 1] - period / 100
    shear = problem.space.vector(displacement=np.column_stack([y, np.zeros_like(y)]))
    path = problem.run(np.linspace(0.0005, 0.01, 20), macro=shear, periodic=(0, 1))
    exact = cosserat_laminate(0.01, s, h, tau_c, mu, mu_c, 1e-5, 1e-5)
    print(
        f"   Cosserat at 1 µm, mean glide 0.01: stress {path.means[-1]['stress'][1, 0]:.2f} MPa "
        f"(closed form {exact.stress:.2f}), mean slip {path.means[-1]['p']:.5f} "
        f"({exact.mean_slip:.5f})"
    )


def study_cell():
    print("3. Cell of square inclusions (Forest, Dendievel & Canova 1999)")

    def lame(e, nu):
        return e * nu / ((1 + nu) * (1 - 2 * nu)), e / (2 * (1 + nu))

    li, mi = lame(600000.0, 0.4)
    lm, mm = lame(40000.0, 0.3)
    half = 0.5 * np.sqrt(0.6)
    xs = np.concatenate(
        [
            np.linspace(-0.5, -half, 7)[:-1],
            np.linspace(-half, half, 19)[:-1],
            np.linspace(half, 0.5, 7),
        ]
    )
    cell = tensor_mesh(xs, xs, lambda c: (np.abs(c) < half).all(axis=1).astype(int))
    inclusion = CosseratElasticity(li, mi, 200000.0, 0.0, mi * 0.36, mi * 0.36)
    matrix = CosseratElasticity(lm, mm, 10000.0, 0.0, mm * 1.44, mm * 1.44)
    for method in ("periodic", "asymptotic"):
        m = generalized_cell(cell, {0: matrix, 1: inclusion}, method=method).cosserat_moduli()
        print(
            f"   {method:10s}: D1111 {m['D1111']:.0f}, D1212 {m['D1212']:.0f}, "
            f"D1221 {m['D1221']:.0f}, C3131 {m['C3131']:.0f} MPa mm2, length {m['length']:.3f} mm"
        )
    tensors = strain_gradient(cell, {0: CauchyElasticity.isotropic(lm, mm),
                                     1: CauchyElasticity.isotropic(li, mi)})  # fmt: skip
    a, distance = tensors.isotropic_fit()
    print(f"   classical cell: C11 {tensors.stiffness[0, 0]:.0f} MPa; strain gradient moduli")
    print("   a1..a5 " + ", ".join(f"{v:.0f}" for v in a) + f" MPa mm2 (anisotropy {distance:.2f})")


if __name__ == "__main__":
    study_hole()
    study_laminate()
    study_cell()
