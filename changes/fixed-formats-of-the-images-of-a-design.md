`morphogen optimize` refuses the format of an image that it cannot write when it reads the
[configuration](../docs/configuration.md#configuration-files): it accepted `raw`, and the
design was lost after its last iteration. It writes `xdmf` images, like the runs. The results
of a design (`optimization.json` or `fracture_design.json`, `history.csv`, `rose.csv`) are
written before its images and its geometry, and are kept if one of these cannot be written.
