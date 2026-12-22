# 102. Rigid bodies of Blender (`interop.blender`)

Blender's rigid bodies (the Bullet library) drop the particles of a phase into a box. The
scene: the exact spheres as spheres of Bullet; the spherocylinders as its capsules, the axis
of the body (its local z) turned onto that of the segment by the quaternion $(\cos\frac\alpha2,
\sin\frac\alpha2\,(e_z \times \hat a)/|e_z \times \hat a|)$, $\alpha$ the angle of $\hat a$ to
$e_z$, the capsule of the bounding box of a cylinder of radius $r$ and height $l + 2r$; the
other particles, their surfaces (vertices about their centroids), as convex hulls (or
meshes). Each is moved inside the walls across x and y (by its reach) and above the floor; its
mass is the density times its volume. The box: five passive slabs (the floor and four walls)
outside the domain, 5 % of its width thick, `height` times its height. Bullet's world steps
`substeps` times per frame with `iterations` of its solver, the friction and restitution of
every body; the margins of spheres and capsules are theirs, those of hulls 0.1 % of the box.
The scene is scaled by $s$ so that the box is `scene_size` units wide (rigid bodies behave
best between 0.1 and 10 units), the gravity $gs$. The script steps the frames (24 per second)
and writes the final transform of each body, its location $t$ and its quaternion $(w, x, y,
z)$; read back, a sphere's centre is $t/s$, a capsule's axis $R(q)(0, 0, \pm l/2)$ about it, a
surface $R(q)v + t/s$. The packing is a window of the box up to the top of the highest
particle (or a height given): a union of spheres and segments, or particles given by their
surfaces (§100).

**Scenes of microstructures and their flows** (`write_blender_scene`). Each phase of a
realization becomes the closed surface of its tetrahedra in the mesh conforming to the
interfaces (§11, §94; linear elements of the size asked, the exact route when the
structure has one, else the implicit functions on a grid): the faces of the tetrahedra of
the phase that no other tetrahedron of the phase shares, each turned away from the
opposite corner of its tetrahedron (outward normals); the faces on the box close the
surface, and their volume is that of the tetrahedra of the phase. Without MMG, the
marching cubes of the implicit function of the phase, closed on the box (§11). Blender
merges the vertices of each binary STL (their float32 coordinates), makes a mesh object
of each phase and scales the scene so that its longest edge is two units. With a fluid,
the domain of Mantaflow (Thuerey & Pfaff's solver in Blender) is the box of the sample
extended by a quarter of its length upstream and downstream along the axis of the flow;
the four faces along the axis are walls (`use_collision_border_*`: left and right for x,
front and back for y, bottom and top for z, the borders that Mantaflow opens otherwise),
its two ends open; the phases are its obstacles (effectors of collision), an inflow slab
in the upstream extension sets the velocity (`use_initial_velocity`) and an outflow slab
in the downstream one takes the fluid away; gravity is nil (the flow driven by the
inflow), and the smoke of a gas has no buoyancy (`alpha`, `beta` nil) and no vorticity
confinement; a liquid takes its kinematic viscosity as Blender writes it, `base
10^-exponent` m2/s. Mantaflow caches its grids (`.uni`: gzip, the header `MNT3` of the
sizes, the type and size of the elements, 252 bytes of information, a fourth dimension
and a time stamp, then float32 values x fastest), which `read_blender_flow` reads on the
cells of the domain (its lower corner and the extent of a cell along each axis, in the
units of the microstructure); the velocities are those of Mantaflow's grid, not
converted. Mantaflow solves the inviscid equations of a gas (and those of liquids with
FLIP particles) for visual effects: the streams it shows run through the pores around the
obstacles, but no viscous (Stokes, Darcy) flow is computed; the surfaces are the geometry
of the sample for Blender and for the add-ons that drive OpenFOAM from it.

**Verification** (`tests/test_blender.py`). The scene (spheres inside the walls, the box),
the transforms read back (translations, the quarter turns of a capsule), the surfaces moved;
with the module `bpy` (Blender 5.3): 36 hard spheres (radius 0.1, fraction 0.15) dropped for
150 frames onto the floor, inside the walls, overlapping by less than 1 % of their radius ($10^{-4}$ measured),
their mean height from 0.52 to 0.16; 45 hard-core fibres (radius 0.04, length 0.3), their lengths
and radii kept, lower than they started. The closed surfaces of the
phases (each edge of two triangles running along it in opposite directions) and their
volumes, the two balls of the exact route within 3 % of $\frac43\pi(r_1^3 + r_2^3)$, the
phases of a mosaic of three phases by marching cubes within 0.02 of their voxel fractions,
the marching cubes without MMG; the boxes of the fluid along x and z (the domain, the
inflow and the outflow inside the walls), the scale; grids written as Mantaflow writes
them and read back (vectors and scalars, the last frame and a given one, the location of
the cells, the images); the archive of the tab Export; with Blender 5.3, the scene built
(the volume of the object of the phase that of its file, the domain of volume 1.5, the
obstacle, the inflow of velocity (1, 0, 0), the outflow, the walls and the ends open) and
a gas baked on 24 x 16 x 16 cells for six frames: the speed in the obstacles below 5 % of
that in the pores, the velocity along the axis positive there.
