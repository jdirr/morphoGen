Fibres found by templates in `track_fibres` (`detect="templates"`): a disc of the fibre's
radius (given or found) against its surround, matched to the grey levels, its peaks moved
to the centroids of their cells; or the likelihood score of Creveling, Whitacre & Czabaj
(2019) (`score="likelihood"`). It holds where the watershed of the sections fails: at four
pixels across a fibre and in noise, and on the hand-marked slice of Emerson et al. (2017),
99.7 % of the fibres found against 97.3 %. Broken tracks are stitched (`stitch`, two
diameters by default), and the assignment of the links is solved cluster by cluster, so
that slices of thousands of fibres cost little.
