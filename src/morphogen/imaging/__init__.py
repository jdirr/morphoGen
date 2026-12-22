"""Synthetic images of the structures of morphoGen for digital volume correlation (DVC):
grey-level volumes rendered from the exact geometry, in their reference configuration and
deformed by known displacement fields, with the optics and the noise of a microscope or a
tomograph; their texture; the displacement fields measured between volumes, and their
noise floor in closed form. After the DVC Challenge 2.0 of Tong et al. (2026), whose
datasets they extend to any model.

* :mod:`morphogen.imaging.optics`: Gaussian point spread functions (given, or those of
  widefield and confocal microscopes from their wavelengths and numerical aperture), the
  recording of intensities in 8 or 16 bits with shot noise and Gaussian noise (``k`` of the
  full scale, Eq. 3 of the paper);
* :mod:`morphogen.imaging.render`: the images of realizations, of voxel images of phases
  and of fluorescent beads: partial volumes, the deformed geometry mapped back exactly, the
  blur;
* :mod:`morphogen.imaging.tomography`: virtual X-ray tomography by TomoJAX: the
  attenuation of the phases projected in parallel beam, laminography or cone beam, the
  photon noise, the reconstruction, against the exact structure (optional: ``tomojax``,
  Linux and macOS);
* :mod:`morphogen.imaging.deformations`: displacement fields and their inverses:
  translations, rotations, stretches, the sinusoidal field of the paper, the fields on
  grids, among them the periodic elastic field of a microstructure (the FFT solver);
* :mod:`morphogen.imaging.series`: series of a reference and deformed images with their
  ground truth, the cases of the paper, written as its datasets (TIFF stacks, MATLAB files,
  metadata);
* :mod:`morphogen.imaging.correlation`: digital volume correlation of two volumes: subsets
  on a grid from an affine guess of the whole images, rejected by convergence, correlation
  and the median test, the compatible field that best fits them, strains and series;
* :mod:`morphogen.imaging.autocorrelation`: the radial autocorrelation of grey levels, its
  lengths at ``1/e``, 0.10 and 0.01, the representative volume of the texture by the
  criterion of the paper, the subsets of its fit;
* :mod:`morphogen.imaging.registration`: subsets matched by the inverse compositional
  Gauss-Newton method, the bias and noise floor of displacements (Eqs. 1-2 of the paper),
  and the noise floor in closed form, the noise clipped or not.

The names of the modules are imported when first used:
``from morphogen.imaging.series import synthetic_series``.

Tong, Z. et al. (2026). Digital volume correlation challenge 2.0: an open, multimodal
benchmark dataset. *Exp. Mech.* doi:10.1007/s11340-026-01385-0.
"""

from morphogen import _lazy

__getattr__, __dir__ = _lazy.attributes(__name__)
