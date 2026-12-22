The control, the laws and the shell checked against their papers ([theory
notes](../docs/theory.md) §333, §336): the dissipation of Verhoosel, Remmers & Gutiérrez
(2009) for paths of large rotations, `DissipationControl(measure="nonlinear")`, by the
dissipative forces `f − f*` of the system (`LaminatePlate.dissipative_forces`: the
damaging points of the interfaces alone); the tests of delamination run under it, the
mixed-mode bending at 20 % refusing no step (58 under the secant measure), and their
largest loads are now within −3.8, −0.9, −15.4, −6.3 and −9.6 % of those measured (the
double cantilever beam, the end-notched flexure, the mixed-mode bending at 20, 50, 80 %),
beside those of the journal version of Camanho et al. (2003). `follow_path(strict=False)`
ends a path where no step converges. The laws of Yang & Thouless (`YangThouless`:
unrelated trapezoids of the two modes, failed by the sum of their works over their
toughnesses) and of Camacho & Ortiz (`CamachoOrtiz`: initially rigid, the tractions of
its onset encoded as Papoulia et al. 2003 and falling linearly), by name in the cells
(`"yang_thouless"`, `"camacho_ortiz"`); the state of an interface point holds 8 values.
