The model `hybrid` keeps the density of its two models through the transition between them
(`junction: density`, the default), where the blend used before thinned it, down to half of it or
less: the same configuration gives another solid within the transition. `junction: blend` gives
the former one, and saved realizations are read back as they were
([theory notes](../docs/theory.md) §142 and §477).
