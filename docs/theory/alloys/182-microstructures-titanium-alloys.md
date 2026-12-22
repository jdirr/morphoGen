# 182. Microstructures of titanium alloys (`models.titanium`)

The α (hexagonal) of titanium alloys forms in their β (body-centred cubic) in the variants of
Burgers' relationship (Lütjering & Williams 2007), each a constituent of §180 in the prior β
grains:

* **lamellar** (colony): colonies of parallel α lamellae of one variant, $t_\alpha$ thick (a
  law), separated by ribs of retained β $t_\beta$ thick, of the crystal of the parent: the
  period $t_\alpha + t_\beta$ and the fraction of β $t_\beta/(E[t_\alpha] + t_\beta)$; the
  lamellae on the $\{110\}_\beta$ parallel to the basal plane of their variant (the axis $c$ of
  the α along their normal), or on the plane of a family nearest it (`habit`); the
  grain-boundary α along the prior β boundaries, of a Burgers variant of its grain;
* **basketweave**: colonies of at most six periods, so that the lamellae of many variants
  interweave;
* **bimodal** (duplex): a fraction of primary α grains of random crystals among grains of
  transformed β;
* **equiaxed**: α grains with a layer of intergranular β along their boundaries;
* **α' martensite**: plates of the Burgers variants in packets of their $\{110\}$ planes;
* **β**: β-annealed grains.

The phases: 1 α, 2 β, 3 α'.

Validated in `tests/test_transformed.py`: every α of a lamellar alloy a Burgers variant of
the β of its colony (within round-off), its axis $c$ along the normal of its lamellae, the
fraction of β $t_\beta/(t_\alpha + t_\beta)$ within 0.015; bimodal at $(1 - f_p)$ times that
within 0.02; the intergranular β of an equiaxed alloy at its thickness times the area of the
boundaries per unit volume within 10 % (the first order of a thin layer).
