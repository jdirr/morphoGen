# 199. The coconut endocarp: stone cells, pits and vascular bundles (`models.coconut`)

**The shell.** The endocarp of *Cocos nucifera* is a dense matrix of sclereids crossed by the
remnants of the vascular bundles, whose sclereid fibres run mainly along the bundles, 0.22 ±
0.14 mm across by tomography (Schmier, Hosoda & Speck 2020). In the young shell the sclereids
are hollow cells of elliptic sections about 37 × 17 µm with walls 7 µm thick, channels about 1
µm across cross the walls between the cells, and the old shell has its lumens mostly filled; the
bundles are hollow channels of elliptic sections 340 × 140 µm lined by hollow fibres of 20 × 13
µm, half a millimetre to a millimetre apart; the old shell is 1.74 GPa stiff along the
meridians and 1.92 GPa along the latitudes in tension (rehydrated), 26.6 and 48.5 MPa strong,
the young one 0.56 and 0.71 GPa (Gludovatz et al. 2017, Table 1); its peak toughness 3.2 MPa
m$^{1/2}$ across the latitudes. Palm endocarps of the same kind grade their sclereids across the
shell (Flores-Johnson et al. 2018).

**The model.** The sclereids are the cells of §198 elongated along the axis of the bundles (the
meridian), not rounded: each is a lumen beyond half the wall thickness from each face of its
cell, in a wall. The pairs of neighbouring cells are those whose power distances are equal at a
point of the segment between their germs that lies in one of them; each pair is joined with a
probability by a pit canal, the cylinder of the pit diameter about that segment (in the space of
the tissue), which crosses their shared wall. The bundles are prisms along the axis over ellipses
of axes $2a$ and $2b$ placed without overlap (random sequential addition of the discs of the
section scaled by $a/b$) at a fraction of the section: a channel, the ellipse $1 - s/a$ times
smaller, inside a sheath of fibres ($s$ the sheath thickness along the major axis).

**Closed forms.** The fractions of the bundles: $\pi a b$ each, $(1 - s/a)^2$ of it in the
channel. A canal crossing a wall of thickness $w$ normally has the volume $\pi d^2 w/4$: $n_p$
canals per unit volume take about $n_p\pi d^2 w/4$ (more for oblique ones).

**Checked** (`tests/test_food_tissues.py`). Cells of 12 elongated by 2 along the bundles,
walls of 4, every pair of neighbours joined by a canal of 1.5, bundles of 120 × 60 with sheaths
of 10 at 0.12 of the section: the sheaths and channels at their exact fractions within 0.005 on
random points, their sum $n\pi ab$ over the section; at the middle of more than 80 % of the
shared faces (the point of equal power distances), the canal open; the canals adding 0.5 to 3
times $n_p\pi d^2 w/4$ to the lumens; the chords of the cells along the bundles twice those
across within 30 %.

**The stiffness by FFT** (`examples/food_tissues.py`; the template `food_coconut`: the young
shell, cells of 22 ± 5 µm elongated by 2.2, walls of 14 µm between two lumens, canals of 1 µm,
bundles of 340 × 140 µm with sheaths of 20 µm at 6.6 % of the section; the prolate cells, the
pits and the sheaths are assumptions). The tissue alone (a cube of 120 µm, voxels of 2 µm, the canals not resolved): 1.7 % of lumens, near the porosity of about 1 % of the young shell, and $E/E_w$ = 0.965, 0.966 across and 0.978 along the meridians. The shell (a slab of 1500 × 1500 × 100 µm, voxels of 10 µm, the tissue an isotropic phase of $0.970 E_w$, the sheaths as the walls, the channels void; channels 5.17 % and sheaths 1.45 % on the voxels, 5.17 and 1.47 % exact): $E/E_w$ = 0.886 across along the major axes of the bundles, 0.736 along their minor axes, 0.920 along them. Against the young shell (0.56 GPa along the meridians, 0.71 GPa along the latitudes), walls of 0.61 GPa along the meridians and 0.80 to 0.96 GPa across give the moduli measured: soft for lignified walls, which the hydration of the specimens may explain. The model is stiffer along the bundles, while the young shell measured is stiffer along the latitudes, and the larger channels of the old shell run more along the latitudes (Gludovatz et al. 2017): the orientation of the bundles in the specimens is an open question.
