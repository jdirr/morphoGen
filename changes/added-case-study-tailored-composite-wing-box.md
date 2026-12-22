A case study, [a tailored composite wing box](../docs/case_wing_box.md): the box of NASA
Langley whose covers of unbalanced angle plies twist it as it bends (Wijayratne 2004,
NASA/CR-2004-212650), its cross-section meshed ply by ply and homogenized into
Timoshenko's beam with its couplings, set against the report's closed-form box (within
2.6 %, which its code, run again, reproduces to the digits of its tables) and against the
bending, twist and strains measured. The test takes the shear modulus of the report's text
(0.64 Msi, not the 1.53 Msi of its Table 3-1) and brackets that the report does not
dimension, read on the strains of the root; the beam then bends and twists the box under a
force at the middle of the chord within 4 and 12 %, while under the torque the box twists
ten times as much as any beam: its open tip loaded at a corner changes the shape of its
sections. `morphogen.validation.wing_box` holds the record transcribed from the report
(`WING_BOX`, the geometry, layups, material, the tables of the tests), fetches the report
and checks its SHA-256 sum (`fetch_wing_box_report`), meshes the section with its brackets
(`box_section`), runs the report's closed-form code (`closed_form`) and the prismatic
cantilever of a 6 x 6 stiffness (`cantilever`).
