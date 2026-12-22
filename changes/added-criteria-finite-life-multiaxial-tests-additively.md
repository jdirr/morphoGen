The criteria in finite life against the multiaxial tests of an additively manufactured
steel (`morphogen.validation.multiaxial_fatigue`; [theory notes](../docs/theory.md) §319):
the 313 tests of Karolczuk & Kurek (2025, Mendeley Data, CC BY 4.0) on thin-walled tubes
of 18Ni300 maraging steel built by laser powder bed fusion, aged, as built, in 22
axial–torsional load paths in phase and a quarter of a cycle apart, fully reversed and
with means; fetched at run time from Mendeley Data or, where it refuses a script, from a
copy of the same file, checked by the SHA-256 sum Mendeley publishes (`fetch_karolczuk`,
`KAROLCZUK_*`), and read as documented (`karolczuk_tests`: amplitudes, not ranges; the
nine tests without a crack as run-outs). In `life_ratios` each criterion now judges the
tests but those of its own two curves (Sines the fully reversed tensions, the others the
repeated ones), and the rows hold the `family` of their test; the lives of the two
records before are unchanged. In phase, the four criteria calibrated on tension and
torsion predict 0.58 to 0.82 times the lives measured; a quarter of a cycle apart,
Findley 0.72 (72 % within a factor 2), Crossland 1.8 and Dang Van 2.4; a torsion from
zero lasts 4.4 times less than the criteria of the invariants predict (Findley 0.64).
