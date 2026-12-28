Four public datasets to check morphoGen against, each with its module and its example:
  * the 120,000 plane cells grown by reaction and diffusion of Deng et al. (2026;
    `morphogen.validation.reaction_cells`, `examples/reaction_cells.py`, §407): what the moduli of
    the record are over (two scales are mixed in its shear moduli), the stiffness of its cells
    converged (−0.9 % at the median) and, with the elements of its authors, its published moduli
    to a millionth (`as_published`), and cells grown from its parameters with its densities and
    its wavelengths;
  * the permeability of two sandstones (Andrä et al. 2013; Esteves Ferreira et al. 2023;
    `morphogen.validation.digital_rocks`, `examples/rock_permeability.py`, §408): the Fontainebleau
    image between the two published codes, and what its voxels add, about a quarter; a Castlegate
    plug, 1.9 times its laboratory value (1.4 to 1.5 without the error of the voxels);
  * a polyurethane foam compressed under the scanner (Ruf & Steeb 2023;
    `morphogen.validation.foam_scans`, `examples/foam_scans.py`, §409): its struts measured on the
    gray levels of the scan and compressed as a frame. An elastic polymer does not give the shape
    of the load curve. The three-pointed, flared sections of the ligaments of Gong et al.
    (2005; `flare`, `kelvin_modulus`) would make the frame 3.4 times stiffer;
  * a porous polycrystal of ice in creep (Védrine et al. 2025; `morphogen.validation.porous_ice`,
    `examples/porous_ice.py`, §410): one crystal exact, and a bound on the stress of a dense
    polycrystal (`uniform_strain`), which the published stress passes: the law of the record is not
    the one that was computed.
