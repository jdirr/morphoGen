# 65. Weak couplings: swelling and poroelasticity (`homogenization.poroelastic`)

**Swelling.** A phase that absorbs a species strains by `β c`: `σ = C : (ε − β c)`, the
problem of the thermal expansion (§26) with the `swelling` of the materials for the
eigenstrain. The apparent tensor `B` of `E = S : Σ + B c` obeys Levin's relation; for
two isotropic phases of any arrangement, `B* = β_1 1 + (β_2 − β_1)(S* : 1 − 1 / (3K_1))
/ (1 / (3K_2) − 1 / (3K_1))`.

**Poroelasticity.** For a porous solid whose pores hold a fluid at the pressure `p`
(Biot 1941; Coussy 2004),

    Σ = C_d : E − b p,    φ − φ_0 = b : E + p / N,

with the drained stiffness `C_d`, the tensor of Biot `b` and the modulus of Biot `N` of
the solid. The pressure on the walls of the pores is, in the solid, the uniform stress
`−p 1` and the eigenstrain `−p S_s : 1` of each solid phase: with `σ' = σ + p 1`, `σ' =
C_s : (ε + p S_s : 1)` and `σ' n = 0` on the walls. One solution of the elastic problem
at zero macroscopic strain, for a unit pressure, gives the mean stress `Σ'` and

    b = 1 − Σ',    1 / N = −(1 − φ_0) <tr ε>_s,

the volume the pores gain being that the solid loses. The grains that touch nothing lose
theirs too: the elastic problem of a mesh leaves out its pieces without any node on the
faces of the box, which bear nothing, and one more solution gives their strain. A
homogeneous solid recovers `b = 1 − C_d : S_s : 1` and `1 / N = (b − φ_0 1) : S_s : 1`
(`b = 1 − K_d / K_s`, `1 / N = (b − φ_0) / K_s` when isotropic), since the uniform strain
`−p S_s : 1` is then a solution; the solid may hold several phases or crystals, where
these formulas fail but the reciprocity `b = 1 − (1 − φ_0) 1 : <A>_s` with the strain
localization `A` of the drained problems still holds. A fluid of bulk modulus `K_f` that
cannot drain (Gassmann 1951): `1 / M = 1 / N + φ_0 / K_f`, `C_u = C_d + M b ⊗ b`, and a
stress raises its pressure by `p = −B : Σ / 3` with the tensor of Skempton
`B = 3 M S_u : b`.

Checked: Levin's relation for two random phases (1e-6, the tolerance of the solver) and
the closed form of layers by finite elements (1e-8); phases that swell alike strain
without stress; `b`, `N` and Gassmann's modulus of a spherical pore in an isotropic
solid (2e-10), the tensor `b` of an oblate pore and of a pore in a hexagonal crystal,
whose hydrostatic strain is not spherical; the tensor of Biot of a solid of two phases
against the reciprocity above (1e-7), where the formula of either phase alone errs by
more than 0.02; the same relations by finite elements (periodic and kinematic uniform
conditions) and by extended finite elements; on meshes, a grain alone (`b = 1`, `1 / N =
(1 − φ_0) / K_s`) and the law of a cell from two origins, a grain of two phases being
inside the box or cut by its faces (1e-11).
