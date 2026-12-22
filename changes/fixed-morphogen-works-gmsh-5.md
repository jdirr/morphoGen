morphoGen works with gmsh 5 (5.0.0, 18/12/2026): the extra `cad` asks for `gmsh>=4.13`
again (also in the conda recipe), gmsh 4 and 5 alike. gmsh 5 writes the solids that
share faces as one non-manifold product of a STEP file
(`Geometry.OCCWriteSTEPNonManifold`, on by default), and its solids were read back
without their names: `shape_step` and the parts of the verification write a product for
each solid again, as with gmsh 4. gmsh 5 meshes the same `size` with 10 to 30 % fewer
nodes (the optimizer of its Netgen no longer splits the longest edges): the benchmarks
of `morphogen verify` stay within their tolerances on their default meshes, and their
values extrapolated from finer meshes agree with those of gmsh 4 within 0.06 % (T1
50.449 MPa against 50.475). Seven checks of the tests had bounds set on the meshes of
gmsh 4: those of gmsh 5 missed five (the stresses recovered at the nodes of LE11 and T1
and at the rim of a hole, the last on macOS only, the temperature across the slab of T4,
the change of the cantilever from a mesh to the next) and barely met two (the spread of
σzz along the circle of LE11, the nodes of T3).
Their bounds hold now on the meshes of both (the cantilever's elements 0.4 and 0.2
instead of 0.5 and 0.25). The types of the faces come from `getEntityType` where gmsh
has it, instead of `getType`, deprecated since gmsh 4.14. The CI tests gmsh 4 on its
Ubuntu job of Python 3.12 and gmsh 5 on the others
([structures](../docs/structures.md#verification), [theory notes](../docs/theory.md) §200,
§219, §222).
