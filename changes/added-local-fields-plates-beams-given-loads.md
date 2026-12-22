The local fields of plates and beams under given loads: `PlateProblem.fields` and
`BeamProblem.fields` take generalized strains or resultants, shear forces and a change of
temperature, and give the strain, stress and energy of each element of the cell;
`homogenization.plates.write_cell_fields` writes them to a `.vtu` file (§306).
