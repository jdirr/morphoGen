A cross-check of morphoGen's mean-field estimates against TFEL/Material
(`morphogen.validation.tfel_mean_field`, `examples/tfel_mean_field.py`;
[theory notes](../docs/theory.md) §335), through the Python bindings of TFEL 5.2: Hill's
polarization tensors of spheroids of aspects 0.2, 1 and 5 in a turned crystal of copper
agree within 5e-9, the self-consistent estimates of polycrystals of copper of spherical
and elongated grains within 1.1e-8 (TFEL's adaptive integration stops near 1e-9), and
Hashin and Shtrikman's bounds of isotropic phases, well ordered or not, to round-off.
TFEL 5.1.0's bounds of the shear modulus of phases that are not well ordered are too
narrow, and it has no polycrystal without a matrix: the check asks for TFEL 5.2. The
scheduled job of the programs runs it (it says so and skips while conda-forge's TFEL is
5.1.0).
