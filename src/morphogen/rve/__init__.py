"""Statistical size of the representative volume element (RVE).

* :mod:`morphogen.rve.scaling`: point variance, ensemble statistics, scaling law
  ``D_Z^2(V) = K V^-gamma``, RVE volume and number of realizations, window method.
* :mod:`morphogen.rve.study`: analysis of several properties and boundary conditions
  following Dirrenberger et al. (2014): intervals, relative errors, fitted and imposed
  exponents, RVE sizes with bootstrap intervals, isotropy, discrepancy between
  boundary conditions; the mean stiffness and compliance per volume of each boundary
  condition (:class:`TensorStatistics`: ``Cbar``, ``S = Cbar^-1``, the standard deviation
  of each component, their RVE sizes).
* :mod:`morphogen.rve.windows`: the window method for tensors, the stiffness and the
  conductivity of the windows of one periodic realization solved once per unit load by the
  FFT solver (:class:`WindowTensors`: their mean mutual energies), and their statistics.
* :mod:`morphogen.rve.report`: Markdown, LaTeX and JSON reports, figures, the table of the
  mean tensors per volume (``rve_stiffness.csv``).
* :mod:`morphogen.rve.spherical`: balls and cubes cut from a microstructure, the balls
  under antipodal conditions (Glüge, Weber and Bertram 2012), and the comparison of the
  shapes (:func:`shape_study`: the statistics of their moduli, the logarithmic
  anisotropy of their mean stiffness).
* :mod:`morphogen.rve.reliability`: the parameters of a random model for which a part of a
  given size misses a requirement with a given probability at most: the laws of the mean
  and of the scatter of its properties, from one realization per point.
"""

from morphogen.rve.reliability import (
    ModelProperties,
    PropertyLaws,
    ReliableDesign,
    Requirement,
    design_by_rounds,
    fit_laws,
    realize,
    sample_points,
)
from morphogen.rve.scaling import (
    ScalingLaw,
    SizeStatistics,
    ensemble_statistics,
    fit_scaling_law,
    fit_statistics,
    point_variance,
    point_variance_multiphase,
    rve_table,
    rve_volume_classic,
    window_statistics,
)
from morphogen.rve.spherical import ShapeStudy, cubic_window, shape_study, spherical_window
from morphogen.rve.study import (
    Series,
    SeriesAnalysis,
    StudyOptions,
    StudyReport,
    TensorStatistics,
    analyze_series,
    analyze_statistics,
    analyze_study,
    discrepancy,
    is_tensor,
    series_from_rows,
    tensor_statistics,
    tensors_from_rows,
)
from morphogen.rve.windows import WindowTensors, window_tensors

__all__ = [
    "ModelProperties",
    "PropertyLaws",
    "ReliableDesign",
    "Requirement",
    "ScalingLaw",
    "Series",
    "SeriesAnalysis",
    "ShapeStudy",
    "SizeStatistics",
    "StudyOptions",
    "StudyReport",
    "TensorStatistics",
    "WindowTensors",
    "analyze_series",
    "analyze_statistics",
    "analyze_study",
    "cubic_window",
    "design_by_rounds",
    "discrepancy",
    "ensemble_statistics",
    "fit_laws",
    "fit_scaling_law",
    "fit_statistics",
    "is_tensor",
    "point_variance",
    "point_variance_multiphase",
    "realize",
    "rve_table",
    "rve_volume_classic",
    "sample_points",
    "series_from_rows",
    "shape_study",
    "spherical_window",
    "tensor_statistics",
    "tensors_from_rows",
    "window_statistics",
    "window_tensors",
]
