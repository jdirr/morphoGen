# 100. The particles of a phase for the discrete element method (`io.dem`, `models.mesh_particles`)

**The particles.** The voxels of a phase, where its function is negative on a grid (§94), are
labelled by connectivity (6, 18 or 26 neighbours) inside the box. In a periodic box the
labels that meet across a face are joined with the translation of the copy met (union–find
with frames, as the wrapping of the percolation, `analysis.connectivity`): the frame $f_a$ of
a label is the translation, in boxes, of its copy in the frame of its root; a pair of
neighbours across a face, the copy of $v$ in the box $s$ beside that of $u$, joins two roots
(the root of $v$ takes the frame $f_u + s - f_v$ in that of the root of $u$), and in one root
closes a winding when $f_u + s \ne f_v$:
the component winds around the box, an unbounded cluster, not a particle. The voxels of a
particle are put back together, each label moved by its frame: a whole particle reaches
beyond the faces.

**Their surfaces.** On the bounding box of a particle (its voxels and one more), the function
of the phase, the voxels of the other particles (and of the other copies of itself) made
positive ($|\phi| + 10^{-6}$: two particles that touch part in the middle of their voxels),
padded by positive values; marching cubes at level 0 (Lewiner et al. 2003), the normals
outward: a closed surface per particle. A particle cut by the faces of a window, and a cluster
that winds around a periodic box, are closed by those faces (the vertices beyond the centres
of the outer voxels moved onto them, as the watertight surfaces of the phases). The volume,
area and centroid of a particle are those of its surface (the divergence theorem; the
centroid of the signed tetrahedra on the origin), its equivalent radius $(3V/4\pi)^{1/3}$.

**Exact spheres.** A union of spheres and segments gives its primitives: each sphere once, its
centre in the periodic box; a segment, a clump of spheres of its radius along its axis at most
`clump_spacing` radii apart, its ends at its ends (its caps exact; between two beads a groove
$r - \sqrt{r^2 - s^2/4}$ deep, 3 % of the radius for $s = r/2$). Their surfaces, for the
surface files: icospheres of two subdivisions (320 triangles) scaled by
$(4\pi/3V_{ico})^{1/3}$ to the volume of their sphere (the mass of the particle kept); a
segment, the closed surface of its spherocylinder (a capsule): two hemispherical caps of
$q = 2^l + 1$ rings of latitude and $4q$ meridians ($l$ the subdivisions, 5 and 20 for 2),
the cylinder between them in bands about as high as the rings. Its prism holds $c_2 s^2$
and its caps $c_3 s^3$ for a radius $s$ ($c_2 = 2q\sin(\pi/2q)\,l_s$, the area of the
polygon of the meridians times the length $l_s$ of the segment): the radius that holds
$\pi r^2 l_s + \frac43\pi r^3$ is the root of a cubic (Newton's iterations), a little above
$r$.

**Files.** STL, an ASCII solid per particle (`solid particle_k`) or a binary STL each; OBJ, an
object each; VTU, the triangles with the number of their particle and whether it is whole;
tables of the particles (volume, area, centroid, equivalent radius, voxels, whole) or of the
spheres; the data files of LAMMPS and LIGGGHTS (`read_data`; Thompson et al. 2022, Kloss et
al. 2012), atom style `sphere` (`id type diameter density x y z`), or `hybrid sphere
molecular` (`id type x y z diameter density molecule`) with the clumps as molecules, rigid by
`fix rigid/small molecule`, in the box of a periodic domain or one that holds the spheres;
YADE's columns `x y z r` (`ymport.text`) or `x y z r clumpId` (`ymport.textClumps`).
Gmsh 2.2 (ASCII; Geuzaine & Remacle 2009), the triangles of each particle (type 2) or its
tetrahedra (type 4), its elements in the elementary entity $k$ and the physical group $k$,
named `particle_k` (`particle_k_cut` when it is not whole), without a blank line: LMGC90
(Dubois et al. 2011) reads it (`pre.readMesh`, whose reader splits every line), gives a
mesh per entity (`separateMeshes(dim, entity_type="geometricalEntity")`) and makes rigid
bodies of polyhedra (`POLYR`) of them, from their triangles (`surfacicMeshToRigid3D`, their
volume and inertia from the closed surface) or their tetrahedra (`volumicMeshToRigid3D`,
the skin of the mesh and the volume and inertia of its tetrahedra), or deformable bodies
of the tetrahedra (`buildMeshedAvatar`); the contacts of non-convex polyhedra need its
detection `PRPRx_UseNcDetection`.

**Tetrahedra.** gmsh fills each closed surface: its triangles a discrete surface, the
volume of the kernel geo bounded by it meshed by Delaunay's 3D mesher, the surface its
boundary (the skin of the tetrahedra is the surface, their volume its volume, checked to
$10^{-9}$). Without the module gmsh, the fan of the triangles to the centre $c$ of the
particle, the tetrahedra $(c, v_0, v_1, v_2)$ of its faces: when they are all positive,
each ray from $c$ crosses the surface once (the solid angles of the faces seen from $c$,
all positive, add up to $4\pi$, the winding number of a closed surface about an inner
point), so that the particle is star-shaped about $c$ and the fan fills it, without
overlap; a particle that is not (a curved cluster) asks for gmsh. The fan gives the exact
volume and inertia of the polyhedron, enough for rigid bodies; its elements are thin, and
deformable bodies want gmsh's.

**Remeshed surfaces** (`size`). The triangles that the cubes of the voxels leave are thin
where the surface passes near the nodes of the grid (a quality $4\sqrt3A/\sum l^2$ of
$4\cdot10^{-3}$ at the least, 0.03 for the worst percent, on a sphere of 6 voxels), and
many (a thousand or more per particle). MMG's surface remesher (`mmgs`, Dapogny, Dobrzynski
& Frey 2014) remeshes each surface at the edge $h$ (`-hmax`), down to $h/4$ (`-hmin`), the
Hausdorff distance to the surface $h/10$ (`-hausd`: an edge of length $h$ on a radius of
curvature $\rho$ deviates by $h^2/8\rho$, so that edges of $h$ follow the radii above $1.25h$),
the sizes of neighbouring edges in a ratio below 1.3, its ridges kept (the faces of the box
that close a cut particle): triangles of qualities above 0.7, fewer faces for a coarser
$h$, which the detections of contacts of polyhedra visit the faster; the volumes move by a
fraction of a percent. The surfaces are remeshed at once, a process of MMG each.

**Particles given by their surfaces** (`MeshParticles`). Closed triangle surfaces, whatever the
orientation of their faces: a voxel is inside when the column of its centre along z crosses
the surface an odd number of times below it. Each face crossed by the column of a centre (the
barycentric coordinates of the centre in the projection of the face non-negative) toggles the
first voxel above the crossing, the toggles summed modulo 2 up the column; the columns pass
$10^{-6}$ and $1.3\cdot10^{-6}$ of a voxel off the centres, so that none meets an edge or a
vertex. Particle by particle on its bounding box, then wrapped into a periodic box or cut by a
window (`kernels.meshes`). Their function: the signed distance of their voxels, $d_{out} -
h/2$ outside and $-(d_{in} - h/2)$ inside (exact Euclidean distances, across the faces of a
periodic box, clipped to a band of four voxels), within half a voxel of the distance to the
surfaces.

**Verification** (`tests/test_dem.py`). Two spheres, one across a face of the periodic box:
two whole particles, their volumes within 1 % (0.2 % at 80 voxels), their areas within 2 %,
their centroids within 0.01 of the centres (beyond the face), the equivalent radii within
0.5 %; a window that cuts a sphere: the volume of the cap $\pi h^2(3R - h)/3$ within 1 %; a
fibre through the periodic faces, a winding cluster of volume $\pi R^2L$; the matrix around
spheres, one cluster; a phase image, the same particles; the clumps of a segment; the files
read back (solids, objects, numbers, atoms and box, columns); the Gmsh files read as LMGC90's
pre-processor reads them (its `readGmshv2` and `separateMeshes`: one entity and one
physical group per particle, closed triangles of outward normals of the volume of the
particle to $10^{-9}$, positive tetrahedra that fill it, their skin its triangles, the cut
particles named so), and by gmsh and meshio; the capsules of the exact volumes of their
segments to $10^{-12}$, the fans of a capsule and a sphere without gmsh, and the error for
two balls apart in one surface; the surfaces remeshed at $h = 0.2$ (their median edges
between $0.4h$ and $1.2h$, their qualities above 0.3, fewer faces, their volumes within
2 %); the icospheres of the volumes of their spheres to $10^{-12}$; the voxels of icospheres of four subdivisions those of their
spheres on 99.99 % of the voxels, across the periodic faces too (`tests/test_blender.py`).
