# 26. Thermo-elasticity

Each phase may expand: $\sigma = C : (\varepsilon - \alpha\,\Delta T)$, with an isotropic
expansion $\alpha I$, or a tensor turned by the orientation of each grain. The thermal
strains act as eigenstrains: forces $\int_\Omega B^T C\,\alpha\,\Delta T$ in finite
elements, a polarization in the FFT solver. The macroscopic law is

$$\Sigma = C^* : (E - A^*\,\Delta T),\qquad A^* = -C^{*-1} r,$$

$A^*$ being the strain of a stress-free heating by one degree. For two isotropic phases
of bulk moduli $k_1 \neq k_2$, Levin's exact relation (Levin 1967; Rosen & Hashin 1970)
gives $A^*$ from the effective compliance $S^*$:

$$A^* = \bar\alpha\, i + \frac{\alpha_1 - \alpha_2}{1/(3k_1) - 1/(3k_2)}\,(S^* - \bar S) : i,$$

with $i$ the identity, $\bar\alpha$ and $\bar S$ the averages of the expansions and of the
compliances of the phases; for statistically isotropic composites
$\alpha^* = \langle\alpha\rangle + (\alpha_1 - \alpha_2)(1/k^* - \langle 1/k\rangle) /
(1/k_1 - 1/k_2)$, and the Hashin–Shtrikman bounds of $k^*$ bound $\alpha^*$ (Schapery
1968). A uniform expansion of all phases is free of stress. The FFT and finite element
solutions satisfy Levin's relation to $10^{-9}$ (unidirectional fibre composite of the
template `homogenization_mixed_loading`).
