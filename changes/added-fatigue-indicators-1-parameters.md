Fatigue indicator parameters of crystal plasticity
(`morphogen.homogenization.fatigue_indicators`; §388): the net slips and the stresses normal
to the slip planes at the peak and the valley of a cycle, kept along the paths of the finite
element and FFT solvers (`SlipHistory`); the crystallographic parameter of Fatemi and Socie
(`fatemi_socie_indicator`, `cycle_indicators`); its means over the slip bands of the grains
of a voxel image, their sub-bands and the grains (`SlipBands`), the highest grains of an
ensemble; Gumbel's and Fréchet's laws of the extremes (`fit_extremes`, `ExtremeValueLaw`)
by maximum likelihood, by the highest values of a sample and by the plotted line, and what
they give over larger volumes. The steps given to a `monitor` carry the internal variables
(`StepState.state`).
