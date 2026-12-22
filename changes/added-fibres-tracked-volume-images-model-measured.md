Fibres tracked through volume images, and the model of the fibres measured
(`morphogen.morphology.fibre_tracking`; [theory notes](../docs/theory.md) §327; [the page
of measures](../docs/measures.md#fibres-tracked-through-a-scan)): `track_fibres` links the
sections of each slice (a phase, or a grey image above a threshold, smoothed or not;
touching sections split by the watershed, now public as
`analysis.stereology.separate_sections`) to the predictions of the fibres, bridges the
slices missed, shares merged sections among the fibres they hold and passes by those
left whole; `FibreTracks` gives the centre lines, radii, angles and the fibres clear of
the frame, `structure` the fibres measured as a realization, and `identify` the
parameters of `long_fibers` (fraction, radius, waviness length, transverse correlation,
misalignment calibrated on a realization) with the model, about the mean direction of
the fibres (`mean_tilt`), as Emerson et al. (2017) turn their scans; the links are the
one-to-one set of least cost (`assignment`), as Czabaj et al. (2014) take theirs;
`model_centrelines` gives the exact centre lines of a realization of `long_fibers`.
Against them, on images of partial volumes and virtual scans of 2000 photons, no fibre
is lost or swapped and the misalignment and the waviness length are found within 15 %.
