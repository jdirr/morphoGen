# 224. The mixed-mode tests of the CARPIUC benchmark: a section driven by its measured edges (`fracture.section`, `validation.mixed_mode`)

**The driven section.** A section of square pixels of side `h`, each of a phase that is
elastic, breaks or is void, as in the sections in bending (§197, §220), whose nodes stand
at `origin + (i h, j h)` in the frame of a test. Sets of its nodes are driven: an edge of
the image (`"top"`, `"bottom"`: the highest or lowest solid node of each column of nodes;
`"left"`, `"right"`: the outermost of each row) or a mask of nodes, no node in two sets.
At the step `k` both displacements of the nodes `a` of a set take the values
`u_a = m(k, x_a, y_a)` of its motion, a function of the step and of the coordinates or an
array of values per step. Partitioned into free (`f`) and prescribed (`p`) degrees of
freedom, the equilibrium at the damage `d` is

$$K_{ff}(d)\,u_f = -K_{fp}(d)\,u_p,\qquad r_p = K_{pf}(d)\,u_f + K_{pp}(d)\,u_p,$$

`r_p` the reactions, the forces that the drives exert on the section. A set carries the
force `F = Σ_a r_a` and the moment about its pivot `p`, `M = Σ_a (x_a − p_x) r_{a,y} −
(y_a − p_y) r_{a,x}` (counterclockwise, per unit thickness; the centroid of the set by
default). Each step is solved by alternate minimization, as a step of a section in
bending: the displacement at fixed damage by a sparse direct solver, the damage at fixed
history by projected Newton steps, bound below by the damage of the step before and driven
by the history of the Rankine measure `⟨σ̄₁⟩²/2E` of the undamaged stress, until the damage
moves by less than `staggered_tol`. The whole stress is degraded, in compression as in
tension: a crack does not close. The pixels whose centres lie within `guard` of a driven
node do not break (four lengths `ℓ` by default): the layers that benchmarks with measured
edges recommend, since the noise of the edges would localize damage there. The sections in
bending and the driven sections share this solver (a private base of
`fracture.bending`): only their boundary conditions differ.

**The patch and the tractions.** Bilinear pixels hold affine fields: a section whose
boundary nodes follow `u = A x` has `u = A x` at every node, the strain `sym(A)` at every
Gauss point and the uniform stress `σ = C ε`. The reaction of a boundary node is then
`f_a = ∫_Ω ∇N_a · σ dA = ∮ N_a σ n ds`. Summed over the nodes of an edge of width `W` with
its two corners, `Σ N_a` is 1 along the edge and the contributions of the two sides cancel,
so that `F = W σ·n` exactly; over a side of height `H` without its corners, `Σ N_a`
integrates to `H − h`. A plate driven by the uniaxial field of plane stress, `u_x = −ν ε x`,
`u_y = ε y`, on its upper and lower edges is uniform, its sides free: its upper edge carries
`E ε W` and no moment.

**The edges measured** (Poncelet 2018; Carpiuc 2015). Two blocks of mortar 200 × 200 ×
50 mm, of the batch of the six beams of §220, glued between the plates of a hexapod, the
lower plate fixed and the upper one moved in the plane of the faces by tension, shear and
rotation. Test 1 has one notch 25 mm long and 5 mm wide at mid-height of one side; test 2
two notches 40 mm long, one in each side. The correlation of every 10th image (test 1) or
20th (test 2), taken every 5 s, gives the displacements (mm) of 49 to 66 nodes along the
upper and lower edges of a section 200 × 150 mm on each face, for 668 and 228 images from
the unloaded reference; a load cell (a passive hexapod) gives the shear force `F_Y` and the
tensile force `F_Z` of each image, and the torques about the centre of the upper face, at
about 1 Hz (within 80 N and 20 N m). `prepare_mixed_mode_tests` reduces each edge of each
face and image to the affine field of least squares `u_y = a + b y`, `u_z = c + t y` (`y`
along the edge from its middle) and keeps the root mean square residual over the nodes:
1.7 to 2.1 µm in median in test 1, at most 5.3 µm, below the noise of the correlation (1.3
and 2.4 µm along z and y); below 0.01 µm in test 2, whose files are already affine. A
rigid motion alone would leave out stretches of up to 129 µm/m, 12 µm at the ends of an
edge. The time of the image `n` is `5(n − 1)` s (the reference at 0), the torque `M_X`
interpolated at it; the forces end two (test 1) and three (test 2) images before the
last. `mixed_mode_tests` reads the 142 kB of the package; `fetch_mixed_mode_tests`
downloads the twelve raw files and checks their MD5 sums. The section is driven by the
mean of the two faces (`MixedModeTest.motion`), the motion of the mid-plane if the block
deforms linearly through its thickness; the faces differ by up to 12 µm and 89 µrad in
the relative motion of their edges.

**The case study** (`docs/case_mixed_mode.md`). The section, on pixels of 2.5 mm, in plane
stress, with the benchmark's mortar (`E` = 20.03 GPa, `f_t` = 4.1 MPa, `G_F` = 114.6 N/m,
`ν` = 0.2, Cornelissen's softening, `ℓ` = 5 mm) and a guard of 20 mm. The elastic pre-tests
fit the modulus by least squares, the computed forces per unit modulus against the measured
ones: 23.6 and 18.1 GPa from the shear and tensile forces of test 1, 19.0 and 31.4 GPa from
those of test 2, 22.9 GPa together; the benchmark's 20.03 GPa is kept, and the distance to
the joint fit, 2.8 GPa, is the standard uncertainty of `E` (the standard deviation of the
mean of the four fits is 3.0 GPa). The whole tests (333 steps of two images, 227 of one)
take 94 and 56 s; the page, with its three grids, about fifteen minutes (952 s on a shared
machine).

**Observed** (the peak of the shear force over the first propagation, to the correlated
images 300 and 91, at 4.2 and 2.5 h; `S` on the finest grid; in kN):

| Test | Grids 2.5, 1.25, 0.83 mm | `S` | `D` | `E = S − D` | `u_num` | `u_input` | `u_D` | `u_val` | `E ± 2 u_val` |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 5.130, 5.117, 5.112 | 5.112 | 4.084 | +1.028 (+25 %) | 0.010 | 0.687 | 0.080 | 0.692 | [−0.36, 2.41] |
| 2 | 5.326, 5.288, 5.278 | 5.278 | 4.183 | +1.096 (+26 %) | 0.017 | 0.490 | 0.080 | 0.497 | [0.10, 2.09] |

Both errors are a quarter of the measured peak. The interval of test 1 holds zero only
through the uncertainty of `E` (0.64 of its 0.69 kN; without it `u_val` = 0.26 kN); that
of test 2 does not: the model over-predicts its peak by at least 0.10 kN, and still by
0.06 kN with the scatter of single specimens for `f_t` and `G_F` (0.4 MPa and 18.8 N/m:
`u_input` = 0.51 kN). The numerics do not limit the comparison: the peaks converge
monotonically with the pixels (GCI 0.23 and 0.30 %), and halving the steps or dividing the
tolerance by ten moves them by 0.014 kN at most. The peak is mostly elastic: `E` raised by
14 % raises it by 12.5 and 8.6 %, `f_t` and `G_F` raised by their uncertainties by 1.4 %
at most, the damage of the model being 0.3 and 0.5 at most at the end of the first
propagations; the pre-tests point to a stiffer mortar, so that the block softens before
its peak more than the model. Over the whole tests the forces follow the measured ones
through the pre-tests and the first propagations (root mean square differences of 1.75
and 1.93 kN on the shear force, 3.1 and 3.0 kN on the tensile force, ragged by the noise
of the edges); where the cracks of the block are sheared, closed (the reversed steps of
test 1) or opening (the last step of test 2), the model, its stress degraded whole,
carries a third to a half of the measured shear force, and it misses the torque of test 1
(2.4 kN m root mean square, against 0.27 kN m in test 2). The cracks, read by eye on the
maps of the record (it gives no coordinates), start from the tips of the notches and turn
the same ways as the measured ones: in test 1 the crack runs to the middle, turns up after
the second reversal and branches down at the end, 10 to 20 mm behind the measured one, its
last branch parallel to the block's and 25 mm higher; in test 2 the two cracks run
up-left and down-right from the notches, shorter and flatter (to about (+30, +10) and
(−20, −12.5) mm, against (+17, +23) and (−13, −19) mm), their damage 0.54 at most, and the
last step, which links those of the block along an arch, leaves them as they were.

**Checked** (`tests/test_fracture_section.py`): an elastic patch whose boundary follows an
affine field, in plane stress and strain: the displacement of every node and the strain of
every Gauss point exact to 1e-12, the reactions of the upper edge `W σ·n`, of the lower
`−W σ·n`, of a side without its corners `−(H − h) σ·n`, all four in balance; a plate driven
by the uniaxial field through `affine_motion`: its upper edge carrying `E ε W` at three
strains, no shear, no moment about the centroid, the lower edge the opposite, and under an
arbitrary affine motion of one edge the forces and the moments of the two edges about one
point in balance; a plate with two notches pulled apart, its characteristic length twelve
times its ligament: the peak at the strength times the ligament within the bias of the
pixels (0.98 to 1.08), softened past it, its damage across the ligament between the notches,
and the peak moved by less than 3 % when the regularization length doubles; sets that share
nodes, unknown faces, masks of the wrong shape, pivots of no set, missing motions, snapshots
off the path and affine tables of the wrong shape refused. On the shared solver, the
sections in bending pass their tests unchanged (`tests/test_food_tissues.py`,
`tests/test_validation.py`). The data (`tests/test_validation.py`): the mixed-mode tests
shipped, every image (668 and 228), times growing by 50 and 100 s from 150 s, the edges of
both faces from rest, the residuals of test 1 in the noise of the correlation and nil in
test 2, the forces recorded but for the last images, the peaks of the first propagations
(4.084 and 4.183 kN), the provenance, the licence and the size of the file; the sections on
pixels (the notches on whole pixels, refused otherwise) and the motions of the edges image
after image; raw files of two small tests written and processed: the affine fields found
again within the rounding of the file, the residual of a noise without affine part, the
times, the forces with empty fields past their last, the torque interpolated, the text read
back as written, and files of no test refused; the twelve raw files downloaded once and
checked against their MD5 sums, a file of a wrong sum refused and removed. The case study
(`tests/test_cases.py`, slow, at a few steps): the joint modulus of the pre-tests between 15
and 35 GPa, both tests run through with their damage and snapshots, the measured peaks, and
the comparison of V&V 20 of each test with all its parts, `u_D` the 80 N of the load cell.
