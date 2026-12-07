# A creeping flow along x between walls normal to z, for OpenFOAM alone

The case that the benchmark `flow` of morphoGen led to (the
[installation guide](../../docs/installation.md); the theory, §111): the two builds of
OpenFOAM v2412 of conda-forge that were tried (`openfoam 2412 h946d6a9_1` and
`h9f65adc_0`) solve it wrongly. It needs nothing of morphoGen.

The cell is the unit cube between two plates normal to z, at z = 0.25 and 0.75 (the
patch `WALLS`), meshed by `blockMesh` into 8 x 8 x 8 cells; x and y are periodic (cyclic
pairs). The fluid is Newtonian (nu = 1), the flow laminar and steady (`simpleFoam`,
inertia negligible), driven along x by a jump of the kinematic pressure of -0.043 across
the pair `XMIN`/`XMAX` (`fixedJump`; `system/fvOptions` is empty).

```bash
sh Allrun    # blockMesh, checkMesh, simpleFoam; their logs in log.*
```

The mean velocity along x over the cells (all of one volume), from the last time written:

```bash
python3 -c "import re, sys; t = open(sys.argv[1]).read().split('boundaryField')[0]; \
v = [float(x) for x in re.findall(r'\(([-+.\deE]+) \S+ \S+\)', t)]; print(sum(v) / len(v))" \
"$(ls -d [1-9]* | sort -g | tail -1)/U"
```

| | mean `Ux` |
|---|---|
| finite volumes, 8 cells across the gap (the exact discrete solution) | 9.238281e-04 |
| OpenFOAM v1912 of Ubuntu 24.04, `simpleFoam` | 9.238281e-04 |
| OpenFOAM v2412 of conda-forge, `icoFoam` | 9.238281e-04 |
| OpenFOAM v2412 of conda-forge, `simpleFoam` | 6.398437e-04 (0.693), `Ux` alternating from cell to cell along x and y, by up to 68 % within a layer of cells parallel to the walls |

With the plates normal to y instead (the flow still along x), or the flow along y
between the same plates, both versions give 9.238281e-04. Driving the flow by a uniform
source of momentum (`meanVelocityForce` or a body force in `fvOptions`) in place of the
jump, or solving it with `pimpleFoam`, gives the same fault; so do SIMPLE in place of
SIMPLEC (`consistent no`, the relaxation of U 0.7 and of p 0.3), `PCG` in place of `GAMG`
for p (0.693 both), and symmetry planes in place of the cyclic pair along y (0.693). The
solver converges to the wrong field (the initial residual of `Ux` falls to 1e-16), and
`Uy` and `Uz` stay at round-off.
