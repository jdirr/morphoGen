Four public records of NIST's Materials Data Repository measured again, each with its example:
  * the elastic strains of the 605 grains of a Ti-7Al specimen under load (Turner et al. 2016;
    `morphogen.validation.grain_strains`, `examples/ti7al_grains.py`, §382). The neighbours of a
    grain raise the rank correlation from 0.42 to 0.71 at 181 MPa where the shapes are known; at
    496 MPa slip gives the strains their spread, and hardly ranks the grains better;
  * a carbon-fibre ply from the constants of its fibre and resin (`morphogen.validation.carbon_ply`,
    `examples/carbon_ply.py`, §384), its bean-shaped sections measured on a micrograph: with the
    shear modulus of the resin by torsion every constant is within the spread of the tests; the
    beans raise the axial shear modulus by 3 %, and nothing else;
  * the pole figures of a 1008 steel sheet stretched along five paths (Creuziger et al. 2014;
    `morphogen.validation.steel_texture`, `examples/steel_texture.py`, §385), against crystal
    plasticity in the full field and the authors' self-consistent model;
  * an open-cell aluminium foam and two printed copies of it, crushed (Matheson et al. 2017;
    `morphogen.validation.foam_crush`, `examples/foam_crush.py`, §386): their scale, their likeness
    and the loads of their first collapse, 9 % above the test for the cast foam.
