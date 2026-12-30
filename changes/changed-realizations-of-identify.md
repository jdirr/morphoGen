`identify` (`morphogen.morphology.identification`, `morphogen identify`) ranks every candidate on
two realizations, then the first, and those too near it to tell, on eight. Two for all, the
default until now, often put a wrong model first on a small section, and gave the right one a
wrong length: the luck of the seeds 0 and 1, which every image shared. On 64 images of each of
eight known structures, the right family now comes first for 89 % of the sections, against
78 %, and for 98 % of the volumes, against 94 % ([theory notes](../docs/theory.md) §106, §442).
Scores, lengths and some rankings change; `realizations=2` ranks all of them on two, as before. The
table of the candidates tells the realizations of each. Through an `imaging`, a candidate ranked
again goes on from its first calibration, which was too short for coarse scans. A ranking takes half
to twice the time that it took in 1.6.0.
