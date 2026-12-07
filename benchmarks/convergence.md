# The convergence of the references of the benchmarks

Written by `benchmarks/compute_references.py write` from `convergence.jsonl`.

## spheres / simple_cubic

| quantity | fe h=0.1 | fe h=0.07 | fe h=0.05 | fe extrapolated | order | fft 32 | fft 64 | fft 128 | fft limit | deviation |
|---|---|---|---|---|---|---|---|---|---|---|
| `C11` | 8.44604 | 8.44518 | 8.44475 | 8.44427 ± 0.0005 | 1.87 | 8.75032 | 8.60366 | 8.52607 | 8.44848 | +0.05 % |
| `C12` | 3.40594 | 3.40624 | 3.40639 | 3.4066 ± 0.0002 | 1.70 | 3.37284 | 3.39136 | 3.39956 | 3.40775 | +0.03 % |
| `C44` | 1.89019 | 1.88991 | 1.8898 | 1.88972 ± 8e-05 | 2.56 | 1.94063 | 1.91752 | 1.90442 | 1.89132 | +0.08 % |
| `conductivity` | 0.32548 | 0.325476 | 0.325475 | 0.325474 ± 9e-07 | 2.73 | 0.328475 | 0.327144 | 0.326366 | 0.325587 | +0.03 % |

Rayleigh's formula: conductivity 0.325427 W/(m K), -0.014 % from the reference.

code_aster (the finest mesh of morphoGen's series, size 0.05: 135152 10-node tetrahedra): C11 +0.006 %, C12 -0.006 %, C44 +0.004 %, conductivity +0.000 %.

code_aster against morphoGen's elements on the same mesh: within 3.9e-07 relative (C11).

## spheres / random

| quantity | fe h=0.12 | fe h=0.09 | fe h=0.07 | fe extrapolated | order | fft 32 | fft 64 | fft 128 | fft limit | deviation |
|---|---|---|---|---|---|---|---|---|---|---|
| `C11` | 7.96934 | 7.9883 | 7.99336 | 8.00111 ± 0.008 | 2.00 | 9.2661 | 8.51868 | 8.243 | 7.96732 | -0.42 % |
| `C22` | 7.94461 | 7.95849 | 7.96371 | 7.96815 ± 0.004 | 3.09 | 9.29369 | 8.47686 | 8.20982 | 7.94277 | -0.32 % |
| `C33` | 7.88832 | 7.90496 | 7.91017 | 7.91348 ± 0.003 | 3.76 | 9.15164 | 8.40393 | 8.14401 | 7.88408 | -0.37 % |
| `C44` | 2.14571 | 2.14932 | 2.15045 | 2.15116 ± 0.0007 | 3.77 | 2.62204 | 2.3273 | 2.23574 | 2.14417 | -0.33 % |
| `C55` | 2.13592 | 2.14051 | 2.14155 | 2.14313 ± 0.002 | 2.00 | 2.58908 | 2.31621 | 2.22479 | 2.13336 | -0.46 % |
| `C66` | 2.11081 | 2.11509 | 2.11618 | 2.11786 ± 0.002 | 2.00 | 2.57046 | 2.28737 | 2.19835 | 2.10933 | -0.40 % |
| `C12` | 3.64754 | 3.65542 | 3.65888 | 3.66277 ± 0.004 | 2.53 | 3.73309 | 3.67886 | 3.67224 | 3.66561 | +0.08 % |
| `C13` | 3.67211 | 3.67927 | 3.68268 | 3.68723 ± 0.005 | 2.23 | 3.75676 | 3.70712 | 3.69826 | 3.68939 | +0.06 % |
| `C23` | 3.68728 | 3.69431 | 3.69755 | 3.70153 ± 0.004 | 2.37 | 3.79393 | 3.72718 | 3.71597 | 3.70477 | +0.09 % |
| `bulk_modulus` | 5.09068 | 5.10108 | 5.10505 | 5.1085 ± 0.003 | 3.05 | 5.58656 | 5.29176 | 5.19664 | 5.10152 | -0.14 % |
| `shear_modulus` | 2.13151 | 2.13584 | 2.13684 | 2.13839 ± 0.002 | 2.00 | 2.65149 | 2.3386 | 2.23246 | 2.12633 | -0.56 % |
| `K11` | 0.325757 | 0.326495 | 0.326732 | 0.326889 ± 0.0002 | 3.66 | 0.341768 | 0.334191 | 0.330494 | 0.326798 | -0.03 % |
| `K22` | 0.325512 | 0.326091 | 0.326336 | 0.326595 ± 0.0003 | 2.66 | 0.342064 | 0.333694 | 0.33011 | 0.326527 | -0.02 % |
| `K33` | 0.324759 | 0.325444 | 0.325681 | 0.325855 ± 0.0002 | 3.41 | 0.340854 | 0.332987 | 0.329347 | 0.325706 | -0.05 % |
| `conductivity` | 0.325343 | 0.32601 | 0.32625 | 0.326439 ± 0.0002 | 3.26 | 0.341562 | 0.333624 | 0.329984 | 0.326344 | -0.03 % |

code_aster (the finest mesh of morphoGen's series, size 0.07: 247845 10-node tetrahedra): C11 -0.100 %, C22 -0.058 %, C33 -0.045 %, C44 -0.039 %, C55 -0.079 %, C66 -0.084 %, C12 -0.105 %, C13 -0.123 %, C23 -0.107 %, bulk_modulus -0.069 %, shear_modulus -0.078 %, K11 -0.048 %, K22 -0.079 %, K33 -0.054 %, conductivity -0.058 %.

code_aster against morphoGen's elements on the same mesh: within 5.7e-05 relative (C55).

## lattices / octet

| quantity | fe h=0.07 | fe h=0.05 | fe h=0.035 | fe extrapolated | order | fft 64 | fft 96 | fft 128 | fft limit | deviation |
|---|---|---|---|---|---|---|---|---|---|---|
| `relative_density` | 0.114048 | 0.114004 | 0.113989 | 0.113984 ± 6e-06 | 3.43 | 0.105835 | 0.113462 | 0.112839 | 0.112839 (finest) | -1.00 % |
| `C11` | 0.0269932 | 0.0268894 | 0.0268274 | 0.0267502 ± 8e-05 | 1.65 | 0.0250158 | 0.0269669 | 0.0267332 | 0.0267332 (finest) | -0.06 % |
| `C12` | 0.0133796 | 0.0133193 | 0.0132749 | 0.0131771 ± 0.0001 | 1.05 | 0.012499 | 0.0134629 | 0.0132489 | 0.0132489 (finest) | +0.55 % |
| `C44` | 0.0125575 | 0.0125159 | 0.0124876 | 0.012439 ± 5e-05 | 1.29 | 0.0116706 | 0.0126071 | 0.0123973 | 0.0123973 (finest) | -0.34 % |
| `E100` | 0.0181251 | 0.0180652 | 0.0180387 | 0.0180204 ± 2e-05 | 2.52 | 0.0166871 | 0.0180008 | 0.0179526 | 0.0179526 (finest) | -0.38 % |
| `E111` | 0.0305383 | 0.0304321 | 0.0303601 | 0.030237 ± 0.0001 | 1.29 | 0.0283875 | 0.0306511 | 0.0301663 | 0.0301663 (finest) | -0.23 % |
| `zener_ratio` | 1.84485 | 1.84463 | 1.84286 | 1.83289 ± 0.008 (derived) | 2.00 | 1.86478 | 1.86717 | 1.83878 | 1.83878 (finest) | +0.32 % |
| `mean_von_mises` | 21.1049 | 21.1581 | 21.1797 | 21.1926 ± 0.01 | 2.77 | 22.8624 | 21.274 | 21.3031 | 21.3031 (finest) | +0.52 % |
| `von_mises_99` | 38.0379 | 38.4144 | 38.5369 | 38.588 ± 0.05 | 3.43 | 39.162 | 38.8397 | 39.0482 | 39.0482 (finest) | +1.19 % |

code_aster (the finest mesh of morphoGen's series, size 0.035: 415473 10-node tetrahedra): relative_density +0.005 %, C11 +0.288 %, C12 +0.742 %, C44 +0.391 %, E100 +0.101 %, E111 +0.407 %, zener_ratio +0.544 %.

code_aster against morphoGen's elements on the same mesh: within 2.6e-06 relative (E100).

## lattices / gyroid

| quantity | fe h=0.04 | fe h=0.028 | fe h=0.02 | fe extrapolated | order | fft 64 | fft 96 | fft 128 | fft limit | deviation |
|---|---|---|---|---|---|---|---|---|---|---|
| `relative_density` | 0.193448 | 0.193448 | 0.193448 | 0.193448 ± 2e-07 | 2.00 | 0.191284 | 0.194083 | 0.192657 | 0.192657 (finest) | -0.41 % |
| `C11` | 0.0977914 | 0.0977858 | 0.0977843 | 0.0977837 ± 6e-07 | 3.65 | 0.0933805 | 0.0958848 | 0.0956817 | 0.0956817 (finest) | -2.15 % |
| `C12` | 0.045956 | 0.0459574 | 0.0459578 | 0.0459579 ± 1e-07 | 3.77 | 0.0438874 | 0.04515 | 0.044948 | 0.044948 (finest) | -2.20 % |
| `C44` | 0.0287004 | 0.0286949 | 0.0286934 | 0.0286928 ± 6e-07 | 3.60 | 0.0274301 | 0.0282257 | 0.0280992 | 0.0280992 (finest) | -2.07 % |
| `E100` | 0.0684072 | 0.0683989 | 0.0683967 | 0.0683958 ± 9e-07 | 3.67 | 0.065317 | 0.0669767 | 0.0669492 | 0.0669492 (finest) | -2.12 % |
| `E111` | 0.0747867 | 0.0747741 | 0.0747707 | 0.0747692 ± 1e-06 | 3.59 | 0.0714687 | 0.0735299 | 0.0732121 | 0.0732121 (finest) | -2.08 % |
| `zener_ratio` | 1.10737 | 1.10731 | 1.10729 | 1.10728 ± 8e-06 (derived) | 3.42 | 1.10844 | 1.11268 | 1.10771 | 1.10771 (finest) | +0.04 % |
| `mean_von_mises` | 8.10509 | 8.12087 | 8.12872 | 8.13786 ± 0.009 | 1.84 | 8.27021 | 8.13369 | 8.19741 | 8.19741 (finest) | +0.73 % |
| `von_mises_99` | 14.5504 | 14.6062 | 14.6624 | 14.7209 ± 0.06 | 2.00 | 15.7035 | 15.292 | 15.2369 | 15.0713 | +2.38 % |

code_aster (a mesh of morphoGen's series, size 0.028: 158183 10-node tetrahedra): relative_density +0.000 %, C11 +0.002 %, C12 -0.001 %, C44 +0.007 %, E100 +0.005 %, E111 +0.007 %, zener_ratio +0.002 %.

code_aster against morphoGen's elements on the same mesh: within 8.7e-07 relative (C44).

## flow / simple_cubic

| quantity | fe h=0.1 | fe h=0.07 | fe h=0.05 | fe extrapolated | order | lbm 48 | lbm 64 | lbm 96 | lbm limit | deviation |
|---|---|---|---|---|---|---|---|---|---|---|
| `permeability` | 0.163892 | 0.163954 | 0.16397 | 0.163976 ± 6e-06 | 3.72 | 0.159794 | 0.160912 | 0.161777 | 0.163507 | -0.29 % |
| `drag` | 6.77952 | 6.77697 | 6.77632 | 6.77606 ± 0.0003 (derived) | 3.73 | 6.95338 | 6.90507 | 6.86815 | 6.79431 | +0.27 % |

openfoam (48^3 to 96^3 voxels, a cell per voxel of the pores, their limit as for the voxels of morphoGen): permeability -0.312 %, drag +0.303 %.

openfoam against the lbm on the same images, permeability: +0.50 % (48^3), +0.35 % (64^3), +0.23 % (96^3).

## flow / simple cubic arrays of the literature

morphoGen's elements on simple cubic arrays of spheres at the fractions of the literature, on meshes as those of the references and extrapolated alike, against the drag `K` of the sources (`LITERATURE` of `compute_references.py`).

| fraction | source | K of the source | fe h: K | fe extrapolated | order | deviation |
|---|---|---|---|---|---|---|
| 0.1250 | Zick and Homsy (1982) | 4.292 | 0.1: 4.29416, 0.07: 4.29233, 0.05: 4.29186 | 4.29167 ± 0.0002 | 3.74 | -0.008 % |
| 0.2160 | Zick and Homsy (1982) | 7.442 | 0.1: 7.44572, 0.07: 7.44313, 0.05: 7.44236 | 7.44198 ± 0.0004 | 3.32 | +0.000 % |
| 0.1131 | Sangani and Acrivos (1982) | 3.9742 | 0.1: 3.97599, 0.07: 3.97449, 0.05: 3.97396 | 3.97363 ± 0.0003 | 2.85 | -0.013 % |
| 0.1796 | Sangani and Acrivos (1982) | 6.0022 | 0.1: 6.00665, 0.07: 6.00507, 0.05: 6.00435 | 6.00364 ± 0.0007 | 2.08 | +0.024 % |
| 0.2681 | Sangani and Acrivos (1982) | 10.05 | 0.1: 10.0588, 0.07: 10.0555, 0.05: 10.0547 | 10.0544 ± 0.0003 | 3.79 | +0.044 % |
| 0.3817 | Sangani and Acrivos (1982) | 19.162 | 0.07: 19.1644, 0.05: 19.1622, 0.035: 19.1614 | 19.161 ± 0.0004 | 3.04 | -0.007 % |

## flow / face_centred

| quantity | fe h=0.1 | fe h=0.07 | fe h=0.05 | fe h=0.04 | fe h=0.035 | fe extrapolated | order | lbm 48 | lbm 64 | lbm 96 | lbm limit | deviation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `permeability` | 0.00923569 | 0.00906865 | 0.0092615 | 0.00926365 | 0.00926423 | 0.00926613 ± 2e-06 | 2.00 | 0.00901494 | 0.00896674 | 0.00908554 | 0.00908554 (finest) | -1.95 % |
| `drag` | 48.1225 | 49.0089 | 47.9884 | 47.9773 | 47.9742 | 47.9644 ± 0.01 (derived) | 2.00 | 49.3009 | 49.5659 | 48.9178 | 48.9178 (finest) | +1.99 % |

openfoam (48^3 to 96^3 voxels, a cell per voxel of the pores, their limit as for the voxels of morphoGen): permeability -1.865 %, drag +1.901 %.

openfoam against the lbm on the same images, permeability: +0.09 % (48^3), +0.21 % (64^3), +0.09 % (96^3).

## flow / face-centred cubic arrays of the literature

morphoGen's elements on face-centred cubic arrays of spheres at the fractions of the literature, on meshes as those of the references and extrapolated alike, against the drag `K` of the sources (`LITERATURE` of `compute_references.py`).

| fraction | source | K of the source | fe h: K | fe extrapolated | order | deviation |
|---|---|---|---|---|---|---|
| 0.2160 | Zick and Homsy (1982) | 7.758 | 0.1: 7.76817, 0.07: 7.76192, 0.05: 7.75922 | 7.75683 ± 0.002 | 2.25 | -0.015 % |
| 0.3430 | Zick and Homsy (1982) | 16.6 | 0.1: 16.6605, 0.07: 16.6483, 0.05: 16.6436 | 16.6402 ± 0.003 | 2.56 | +0.242 % |
| 0.4500 | Zick and Homsy (1982) | 33.5 | 0.05: 33.4989, 0.04: 33.4954, 0.035: 33.4935 | 33.4873 ± 0.006 | 2.00 | -0.038 % |
| 0.5236 | Zick and Homsy (1982) | 57.4 | 0.05: 57.3962, 0.04: 57.3821, 0.035: 57.3766 | 57.361 ± 0.02 | 2.29 | -0.068 % |

## flow / random

| quantity | fe h=0.14 | fe h=0.11 | fe h=0.09 | fe h=0.07 | fe extrapolated | order | lbm 64 | lbm 96 | lbm 128 | lbm 192 | lbm limit | deviation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `K11` | 0.0697836 | 0.068993 | 0.0688051 | 0.0686744 | 0.0685348 ± 0.0001 | 2.63 | 0.0669387 | 0.0668044 | 0.0671011 | 0.0675108 | 0.0683301 | -0.30 % |
| `K22` | 0.0680549 | 0.0671939 | 0.0669984 | 0.0668682 | 0.0667426 ± 0.0001 | 2.83 | 0.0651037 | 0.0650629 | 0.0653355 | 0.0657298 | 0.0665185 | -0.34 % |
| `K33` | 0.0679796 | 0.0671664 | 0.0670234 | 0.0669331 | 0.0668557 ± 8e-05 | 3.07 | 0.0651195 | 0.0652325 | 0.0654019 | 0.0658228 | 0.0666647 | -0.29 % |
| `permeability` | 0.0686061 | 0.0677845 | 0.067609 | 0.0674919 | 0.0673785 ± 0.0001 | 2.82 | 0.0657206 | 0.0656999 | 0.0659462 | 0.0663545 | 0.0671711 | -0.31 % |
| `drag` | 10.797 | 10.9279 | 10.9562 | 10.9753 | 10.9937 ± 0.02 (derived) | 2.80 | 11.2711 | 11.2746 | 11.2325 | 11.1634 | 11.0252 | +0.29 % |

openfoam (48^3 to 96^3 voxels, a cell per voxel of the pores, their limit as for the voxels of morphoGen): K11 -3.029 %, K22 -2.711 %, K33 -2.149 %, permeability -2.634 %, drag +2.694 %.

openfoam against the lbm on the same images, permeability: +1.11 % (64^3), +0.71 % (96^3).

## flow / random packings of the literature

Packings of the hard-sphere fluid in the box and with the spheres of the benchmark's random packing (50 spheres, 30 %), grown by the Lubachevsky-Stillinger algorithm without a gap, as those of van der Hoef, Beetstra and Kuipers (2005), and with the benchmark's gap of a quarter of the radius, solved by the lattice Boltzmann method along the three axes as the benchmark's packing (`PACKINGS` of `compute_references.py`). Their drag `K` is scaled to the reference by its ratio to the benchmark's packing on the same voxels, and set against van der Hoef et al.'s Table 1 at 0.3: `F = (1 - c) K` = 7.22 ± 0.06 (`K` = 10.314 ± 0.09), packings of 54 spheres of the hard-sphere fluid.

| gap (radii) | voxels | packings | pairs closer than a quarter of the radius | K | ratio to the benchmark's packing | the same packings on the coarsest voxels | K scaled to the reference | F = (1 - c) K | from van der Hoef et al. |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 64^3 | 8 | 52 | 10.4634 ± 0.046 | 0.9283 | - | 10.2060 ± 0.045 | 7.1442 | -1.05 % |
| 0.25 | 64^3 | 8 | 0 | 11.8267 ± 0.055 | 1.0493 | - | 11.5357 ± 0.053 | 8.0750 | +11.84 % |
| 0 | 96^3 | 2 | 56 | 10.3354 ± 0.11 | 0.9167 | 0.9173 | - | - | - |

The benchmark's packing (no pair closer than a quarter of the radius): `K` 10.9937 (the reference), `F = (1 - c) K` = 7.6956, +6.59 % from van der Hoef et al.; their fit (31) gives `F` = 7.0150 at 0.3.
