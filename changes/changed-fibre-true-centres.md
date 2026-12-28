`track_fibres` gives the fibres cut by the sides of the image their true centres: `centre` holds
that of the whole section, from the fibre's radius and direction (`FibreTracks.uncut`,
`whole_centres`; §327), where it held the centroid of the part in the image, now in `centroid`. On
the scans of Creveling et al. (2019) at 8.8 pixels a fibre and more, the centres of cut sections
are 2 to 4 % of a diameter off instead of 5 to 11 %, and the mean error of the directions of
oblique plies falls five to seven times (§383). A centre may now lie out of the image. The radius
of a fibre whose every section is cut is the median of the others', and `FibreTracks.periodic`
uses these centres instead of its own correction from the area.
