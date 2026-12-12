"""Synthetic images of the structures of morphoGen for digital volume correlation (DVC):
grey-level volumes rendered from the exact geometry, in their reference configuration and
deformed by known displacement fields, with the optics and the noise of a microscope or a
tomograph, their texture and the noise floor of a correlation in closed form; after the DVC
Challenge 2.0 of Tong et al. (2026), whose datasets they extend to any model.

* :mod:`morphogen.imaging.optics`: Gaussian point spread functions (given, or those of
  widefield and confocal microscopes from their wavelengths and numerical aperture), the
  recording of intensities in 8 or 16 bits with shot noise and Gaussian noise (``k`` of the
  full scale, Eq. 3 of the paper);
* :mod:`morphogen.imaging.render`: the images of realizations, of voxel images of phases
  and of fluorescent beads: partial volumes, the deformed geometry mapped back exactly, the
  blur;
* :mod:`morphogen.imaging.deformations`: displacement fields and their inverses:
  translations, rotations, stretches, the sinusoidal field of the paper, the fields on
  grids, among them the periodic elastic field of a microstructure (the FFT solver);
* :mod:`morphogen.imaging.dvc`: series of a reference and deformed images with their
  ground truth, the cases of the paper, written as its datasets (TIFF stacks, MATLAB files,
  metadata);
* :mod:`morphogen.imaging.autocorrelation`: the radial autocorrelation of grey levels, its
  lengths at ``1/e``, 0.10 and 0.01, the representative volume of the texture by the
  criterion of the paper, the subsets of its fit;
* :mod:`morphogen.imaging.registration`: displacements measured by local DVC (subsets
  matched by the inverse compositional Gauss-Newton method), their bias and noise floor
  (Eqs. 1-2 of the paper), and the noise floor in closed form: the checks of the images.

The names of the modules are imported when first used:
``from morphogen.imaging.dvc import synthetic_series``.

Tong, Z. et al. (2026). Digital volume correlation challenge 2.0: an open, multimodal
benchmark dataset. *Exp. Mech.* doi:10.1007/s11340-026-01385-0.
"""
