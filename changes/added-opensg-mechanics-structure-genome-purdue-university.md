OpenSG, the Mechanics of Structure Genome of Purdue University: `morphogen.io.opensg`
writes the structure genome of a mesh of tetrahedra or of triangles of the plane with the
materials of its phases (their frames, their voids) as the SG of a solid, a plate or a
beam (`write_opensg`, `morphogen opensg export`), reads OpenSG's files back as morphoGen's
meshes and materials (`read_opensg`; the strips, voxels, plate cells and laminates whose
problems are those of its line elements, regular grids, 2-D plates and layups), runs it
(`run_opensg`, `opensg` on the PATH or `MORPHOGEN_OPENSG`; `morphogen doctor opensg`) and
reads its results (`read_opensg_output`: the law, its compliance, the expansion, the thermal
resultants, the conductivity, the mass). `morphogen.validation.opensg_cases` fetches the
cases of OpenSG's test suite at a pinned commit (SHA-256 sums) and solves them with
morphoGen's laminates, plate cells, beams and periodic finite elements: 26 of the 34 cases
agree with their references to the eight digits printed (the honeycomb sandwich beam of
6,640 triangles, Timoshenko's 6 x 6, to 1.4 x 10⁻⁸), the eight others differ by their
discretizations (quadrilaterals and hexahedra cut into triangles and tetrahedra), explained
case by case against converged values; `beam_case` gives the beam cases to another beam
solver; `cross_check` runs OpenSG on a cell of a plate and a section that morphoGen writes
(as a solid and as a beam), the same laws to the digits printed, the transverse shear of
the plate another theory (0.6 to 0.7 %); `examples/opensg_cases.py` runs both
([theory notes](../docs/theory.md) §307).
