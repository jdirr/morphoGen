TFEL 5.2 (18/12/2026) in morphoGen's MFront behaviours ([theory notes](../docs/theory.md)
§36): `compile_mfront` compiles the sources in MFront's compatibility mode 5.2.0 from
TFEL 5.2 on (`COMPATIBILITY_MODE`, `compatibility_mode=`; a source that declares its own
mode keeps it), so that later versions of TFEL give them the same results; the library
records it (`declared_compatibility_mode`), and so does the law that MGIS loads, with
the version of TFEL that generated it (`MFrontLaw.compatibility_mode`, `.tfel`);
`morphogen info` shows it. TFEL 5.1 has no modes and is served as before.
