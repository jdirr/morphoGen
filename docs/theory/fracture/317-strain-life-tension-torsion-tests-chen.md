# 317. Strain–life against the tension–torsion tests of Chen et al. (2024) (`validation.multiaxial_fatigue.strain_life_ratios`)

The 914 tests under strain control of the archive of Chen et al. (2024; §315), in 34
materials, each a path of the axial and engineering shear strains over a period and its
life, with the modulus, the strengths and Poisson's ratio of its material. Each material
is calibrated on its own tests: the strain–life curve on its fully reversed uniaxial
tests (the strains alone: the archive gives no stresses), the torsion curve on its
torsion tests where it has three at two lives (von Mises' otherwise), Fatemi and Socie's
`k` on its uniaxial tests (least squares on `log N` through the torsion curve, `k` in
`[0, 3]`), `S = 0.3` for Brown and Miller. The stresses are those of a material point of
the plasticity of the cyclic curve (§316) driven by the axial and shear strains of each
test over three periods, the hoop and radial stresses free as in a thin tube; the
strains and stresses of the third period are judged. Twenty materials have three uniaxial
tests or more; fourteen do not and are not judged. The archive's lives of the tests of
Pejkowski and Skibicki (X5CrNi18-10, E355, CuZn37, PA38-T6) are twice those of their
paper's tables (reversals): a factor common to a material's tests cancels in its ratios.

The median of the predicted over the measured lives (the tests that calibrate a
criterion left out), and the share within a factor 2:

| tests | Smith, Watson and Topper | Fatemi and Socie | Brown and Miller |
|---|---|---|---|
| proportional (114) | 1.07 (81 %) | 0.71 (68 %) | 0.67 (73 %) |
| a quarter of a cycle apart, synchronous (176) | 5.0 (16 %) | 2.0 (44 %) | 1.6 (55 %) |
| asynchronous (171) | 4.6 (14 %) | 1.1 (56 %) | 1.3 (50 %) |
| torsion (123; 5 for Fatemi and Socie, which most calibrate on it) | 6.2 (15 %) | 0.81 (80 %) | 0.77 (59 %) |

Smith, Watson and Topper's tensile cracks hold under proportional loads and miss shear:
torsion and non-proportional cycles, whose largest normal strain is smaller than their
shear, last six and five times shorter than it predicts. The criteria of shear predict
within a factor 2 for about half the non-proportional tests: their stresses come from a
plasticity without the additional hardening of non-proportional cycles (stainless steels
and brasses have it), so Fatemi and Socie's normal stress is too low and its lives too
long where the cycle is a quarter of a cycle apart (median 2.0). On the 158
asynchronous tests of the five materials of Pejkowski and Skibicki, the rainflow count
does not do better than the block: Fatemi and Socie's median 1.29 against 1.05, its share
within a factor 3 down from 82 % to 68 %; Brown and Miller's 1.15 against 1.26, within a
factor 3 down from 79 % to 65 %. One large non-proportional cycle of the shear damages
more than the smaller cycles its projections count. The `k`
fitted run from 0 to 3, the bound reached by six materials whose uniaxial tests the
torsion curve already meets.

*Checked* (on a small archive of the record's form): lives drawn from a strain–life
curve, the uniaxial tests found again by Smith, Watson and Topper and by Brown and Miller
through the material point within 15 %, the torsion curve fitted and Fatemi and Socie's
torsion tests within 15 %, the multiaxial tests predicted, a material without uniaxial
tests left with its reason.

*Limits.* The stresses are those of the cyclic curve's plasticity, not measured; the
paths are those of the archive, resampled to 96 steps per period; the lives of the
archive are taken as it gives them, cycles or reversals within each material.
