`morphogen view CONFIGURATION`, with `--animate` too, draws the first realization that `morphogen
run` computes: it drew another structure of the same law, so that its pictures change (no result
does). For an ensemble study, `morphogen printability` and `frame-stiffness` take the realization
`--realization K` of the run, counted over its sizes; they took one that the run does not have.
One function gives the domain and the seed of a realization to all of them and to the
[interface](../docs/interface.md), `morphogen.parallel.realization(cfg, k)`. The interface keeps a
seed of 0: the configurations that it writes held the seed 1, and did not give the morphology
again.
