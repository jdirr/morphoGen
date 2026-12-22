An MFront source is compiled again when MFront changes (`compile_mfront`: the key of
its cache holds the path and the `--version` of `mfront` beside the source): a library
compiled by TFEL 5.1.0 links `libTFELMaterial.so.5.1.0` and the other libraries of that
version, which an update to TFEL 5.2.0 removes, and the cache served it all the same.
The libraries already in the cache are compiled once more. morphoGen's MFront tests pass
with TFEL 5.2.0 (18/12/2026, built from its sources; MGIS 3.1 loads its libraries), and
the behaviours that morphoGen writes give the stresses of TFEL 5.1.0 within 1e-10 along
the paths of those tests.
