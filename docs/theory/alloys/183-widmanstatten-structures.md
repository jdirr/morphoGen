# 183. Widmanstätten structures (`models.widmanstatten`)

Widmanstätten (1808) saw in etched iron meteorites the octahedral pattern of plates of
kamacite on the four $\{111\}$ of their taenite; steels (Widmanstätten ferrite in
austenite), titanium alloys (α in β) and copper alloys form such plates on the habit
planes of their parent crystal (Bhadeshia & Honeycombe 2017). The model `widmanstatten`
is the constituent of plates of §180 in parent grains:

* **sideplates**: colonies of parallel plates of thickness $t$, a spacing $s$ apart (a law
  per colony), each of a variant of the relationship (its normal the parent plane of the
  variant, or the nearest plane of the habit family), in the points within a growth length
  $L$ of the boundaries of the parent: the plates grow from the boundaries, lined with
  allotriomorphs; the fraction of plates is $t/E[s]$ in the region they fill, which is $2LS_V$
  of the volume to first order;
* **intersecting**: the plates of every plane of the habit family across the parent, each
  family at a random offset, of a variant whose parent plane is that of the family.

The phases: 0 the parent, 1 the plates and allotriomorphs.

Validated in `tests/test_transformed.py`: sideplates nowhere farther than their growth length
from the boundaries, at $t/s$ within 0.02 nearer; the four families of an octahedrite, each
of a KS variant on its own $\{111\}$, their union between the fraction of independent families
and the sum of theirs.
