The functions of the phases of a `function_tessellation` are those of every germ that counts within
their band (four voxels, or twice the mean size of a cell where that is less) and are clipped to it:
with stretched metrics (`aspect_ratio`), rough boundaries or two scales, a germ of another phase could
stand beyond the distance searched, and the function came out too large (up to 13 % of the voxels of
the band, in examples). So could the values of the function (`function_values`) beyond the `reach`.
The cells are the same, and take up to eight times less time with stretched and rough metrics; an image
of one voxel through the box no longer looks for its germs as far as the box is thick (1,000 cells on
256 × 256 pixels in 0.02 s instead of 1.4 s). In a box where no germ fell, the function of the phase
that fills the image said that nothing was in it; the queries of points of the other tessellations now
say that such a box has no cell, where they stopped by an `IndexError`.
