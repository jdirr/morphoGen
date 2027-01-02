The meshes that follow the sharp edges of a combination of shapes (`conforming_mesh`) keep the
shapes joined that meet at a plane they share: pins standing on a base were meshed apart from it,
behind a slit. Such a plane is now cut once for all its shapes, which takes three to six times less
time with many of them, and the edges of a combination of more than 64 surfaces are rounded, with a
warning, where the mesh was refused ([theory notes](../docs/theory.md) §344).
