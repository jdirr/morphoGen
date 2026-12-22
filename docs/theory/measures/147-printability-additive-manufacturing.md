# 147. Printability by additive manufacturing (`analysis.printability`)

Before a part is printed, a slicer or a process engineer checks that each of its layers
stands on the one below and that its features are within reach of the process.
`printability` makes these checks on the voxels and the surface of a realization (its
implicit surface) or of an image (the surface of the signed distance of its voxels,
smoothed over one voxel), built along a direction $b$ of the six of the axes.

**Walls and holes.** The local thickness of the solid at a point is the diameter of the
largest ball within the solid that contains it (Hildebrand & Rüegsegger 1997; §21); the
walls thinner than the thinnest the process builds (`min_wall`: about 0.3 mm in laser
powder-bed fusion, 0.5 mm in stereolithography) are a share of the solid, and the local
thickness of the void against the narrowest channel that drains (`min_hole`) a share of
the void. The thinnest walls and holes are the first percentiles of their thickness over
their volumes (the slivers that the faces of the box cut from a TPMS do not set them). A
voxel image resolves a thickness of three voxels at least: thinner walls are flagged.

**Overhangs.** A face of outward normal $n$ facing down ($n\cdot b < 0$) makes the angle
$\arccos(-n\cdot b)$ with the horizontal; below the self-supporting angle $\theta_c$
(`overhang_angle`, 45° by default) it needs supports: $-n\cdot b > \cos\theta_c$. The faces
lying on the build plate (the face of the box where the build starts) are supported. The
share of the overhangs in the area of the surface off the plate is computed for the six
directions; the one with the fewest is proposed. On a horizontal cylinder of radius $R$ and
length $L$ the faces within 45° of straight down are a quarter of its side, a share
$\tfrac14\,2\pi RL/(2\pi RL + 2\pi R^2)$ of its surface (0.208 for $R = 2$, $L = 10$); the
surface of its level set gives 0.194 on $64^3$ voxels and 0.202 on $128^3$. The terraces
of the surface of the voxels themselves give half of it (their facets are horizontal,
vertical or at 45°, on the threshold): the smoothed signed distance of a voxel image gives
0.198.

**Islands and trapped powder.** The components of the solid connected by their faces
(6-connectivity) that do not reach the layer of the build plate grow on nothing; the
components of the void that reach no face of the box are closed cavities whose powder or
resin cannot drain. The part is printable with no island, no trapped void and thin walls
below `tolerance` of its solid (1 %); it needs supports when its overhangs exceed
`tolerance` of its surface.

Validated in `tests/test_printability.py`: the overhangs of the smooth surface of a
horizontal cylinder converging to the share of the quarter of its side, those of its
voxels within 0.015 of it, none along its axis, which is proposed, the cylinder an island,
its median wall its diameter within 0.5; a plate with a cube hollowed by a closed cavity
and a floating cube (one island, one trapped void, the share of the cavity; built from
the top, two islands); the walls of a sheet gyroid under-resolved on coarse voxels,
resolved on fine ones, thin walls and narrow holes against the process; a sandwich of a
gyroid between skins printable without islands nor trapped voids; a run writing the report
and its columns, the errors of the configuration.
