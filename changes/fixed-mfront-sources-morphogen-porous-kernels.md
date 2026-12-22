The MFront sources of morphoGen's own porous kernels (Rousselier's criterion, the
elliptic one, the nucleations and tables outside MFront's brick) compile again: they
called `porous_update` without the argument that symmetrizes its tangent, which they
now pass, as they declare a symmetric tangent. The exports to AMITEX_FFTP and Abaqus that
hold them compile too.
