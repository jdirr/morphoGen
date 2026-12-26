"""Voxels that a gap thinner than themselves crosses: beads that touch, homogenized.

Two rounded beads that touch part along a cusp, whose thin end is thinner than any voxel. An
image sampled at the centres of its voxels closes it: the beads look bonded beyond the height
over which they touch, by a length that falls with the square root of the voxel only, and the
stiffness across them comes out too large, by 10 to 30 % for solid layers of beads of rounding
0.5 at 8 to 32 voxels per layer. The stiffness along the beads, that of their section, is
right.

:func:`gap_sample` gives the voxels that such a gap crosses the behaviour of what they hold: a
sheet of the material of the bead cut by a parallel gap, that carries the stresses of its own
plane in proportion to the part of the voxel left to the material, and nothing across the gap
(the exact laminate of a layer of material and a layer of void). Together they lose the volume
of the gap, and no load passes between two beads by their edges, whatever the angle of the gap.
A joint open without thickness, where two beads are bonded over less than they touch, is such a
gap of no width. The normal of each sheet is that of the gap; a voxel where two gaps of
different directions meet keeps the stiffness of a strand along the line where they do. The
realization finds the gaps from its exact geometry
(:meth:`morphogen.models.beads.BeadStructure.thin_gaps`)::

    import morphogen as mg
    from morphogen.homogenization import VOID, Material, homogenize
    from morphogen.homogenization.gaps import gap_sample

    raster = mg.models.PrintedBeads(width=0.5, height=0.25, angles=(45, -45))
    beads = raster.generate(raster.cell())
    sample = gap_sample(beads, {0: VOID, 1: Material(young=2300.0, poisson=0.36)}, shape=64)
    found = homogenize(**sample, properties=("stiffness",), tol=1e-5)
"""

from __future__ import annotations

import numpy as np

from morphogen.homogenization.materials import Material
from morphogen.orientations import matrix_to_euler

__all__ = ["gap_sample", "isotropic"]

#: What a sheet keeps of its stiffness and conductivity across the gap (none, but for the
#: solver)
ACROSS = 1e-4


def isotropic(material: Material) -> bool:
    """Whether :func:`gap_sample` takes the material of a bead: an isotropic elasticity, an
    isotropic conductivity or both, and nothing in the axes of a crystal."""
    crystal = material.stiffness is not None or material.conductivities is not None
    return not crystal and (material.young is not None or material.conductivity is not None)


def _strand(material: Material, share: float) -> Material:
    """The strand of an isotropic material that fills ``share`` of a voxel along the axis 3,
    its sides free."""
    options = {}
    if material.young is not None:
        e = float(material.young)
        options["stiffness"] = np.diag([ACROSS * e] * 2 + [share * e] + [ACROSS * e] * 3)
    if material.conductivity is not None:
        k = float(material.conductivity)
        options["conductivity"] = (ACROSS * k, ACROSS * k, share * k)
    return Material.anisotropic(options.get("stiffness"), conductivity=options.get("conductivity"))


def _sheet(material: Material, share: float) -> Material:
    """The sheet of an isotropic material that fills ``share`` of a voxel, the gap across the
    axis 3."""
    options = {}
    if material.young is not None:
        e, nu = float(material.young), float(material.poisson)
        plane = share * e / (1.0 - nu**2)
        shear = share * e / (2.0 * (1.0 + nu))
        c = np.diag([plane, plane, ACROSS * e, ACROSS * e, ACROSS * e, shear])
        c[0, 1] = c[1, 0] = nu * plane
        options["stiffness"] = c
    if material.conductivity is not None:
        k = float(material.conductivity)
        options["conductivity"] = (share * k, share * k, ACROSS * k)
    return Material.anisotropic(options.get("stiffness"), conductivity=options.get("conductivity"))


def _classes(normals: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Directions gathered in classes about ``step`` degrees wide: the class of each and the
    rotation of each class, whose axis 3 is its mean direction."""
    key = np.round(np.degrees(normals) / step).astype(np.int64)
    first = np.argmax(key != 0, axis=1)  # n and -n are the same sheet
    key *= np.where(np.take_along_axis(key, first[:, None], axis=1) < 0, -1, 1)
    key, index = np.unique(key, axis=0, return_inverse=True)
    index = index.ravel()
    sign = np.where(np.sum(normals * key[index], axis=1) < 0, -1.0, 1.0)
    mean = np.zeros((len(key), 3))
    np.add.at(mean, index, sign[:, None] * normals)
    mean /= np.linalg.norm(mean, axis=1)[:, None]
    other = np.eye(3)[np.argmin(np.abs(mean), axis=1)]
    a = np.cross(other, mean)
    a /= np.linalg.norm(a, axis=1)[:, None]
    return index, np.stack([a, np.cross(mean, a), mean], axis=1)


def gap_sample(beads, materials: dict[int, Material], shape=None, *, voxel_size=None, grid=None,
               step: float = 10.0, levels: int = 5) -> dict:  # fmt: skip
    """The arguments of :func:`~morphogen.homogenization.apparent.homogenize` for beads whose
    thin gaps are kept (see the module): ``sample`` (the image of the phases, the voxels
    crossed by a gap in phases of their own after those of the beads), ``materials``,
    ``grains`` and ``orientations``; ``homogenize(**gap_sample(...), properties=...)``.

    ``beads``: a realization that gives its :meth:`~morphogen.models.beads.BeadStructure.
    thin_gaps`; ``materials``: those of its phases, isotropic (elasticity, conductivity) or
    void, the phase 0 a void; ``shape``, ``voxel_size`` or ``grid``: the voxels. The normals
    of the sheets are gathered by ``step`` degrees, the parts of the voxels left to them in
    ``levels`` levels, each given their mean: ``gap_shares``, by phase, in the metadata of the
    image."""
    if 0 in materials and not materials[0].void:
        raise ValueError("gap_sample: gaps of void (the phase 0)")
    grid = beads.grid(shape, voxel_size=voxel_size, grid=grid)
    image = beads.voxelize(grid=grid)
    phases = np.array(image.data)
    width, normals, edges = beads.thin_gaps(grid=grid)
    spacing = np.asarray(grid.spacing, dtype=float)
    empty = np.nonzero((width > 0.0) & (phases == 0))  # their centre in the gap
    if len(empty[0]):  # the bead on either side of it
        centres = np.asarray(grid.origin) + (np.stack(empty, axis=1) + 0.5) * spacing
        way = width[empty][:, None] * (1.0 + 1e-3) * normals[empty]
        there = np.asarray(beads.phase_of(centres - way))
        phases[empty] = np.where(there > 0, there, beads.phase_of(centres + way))
    crossed = np.nonzero((width > 0.0) & (phases > 0))
    out = {"sample": image, "materials": dict(materials)}
    if not len(crossed[0]):
        return out
    for phase in np.unique(phases[crossed]):
        given = materials.get(int(phase))
        if given is None or given.void or not isotropic(given):
            raise ValueError(f"gap_sample: phase {phase}: beads of an isotropic material "
                             "(young and poisson, conductivity)")  # fmt: skip
    normal = np.asarray(normals[crossed], dtype=float)
    # the extent of a voxel along the normal, the mean thickness of the layer of voxels that a
    # plane crosses: together they lose the volume of the gap
    thickness = np.abs(normal) @ spacing
    lost = np.clip(width[crossed] / thickness, 0.0, 1.0)
    level = np.minimum((lost * levels).astype(np.int64), levels - 1)
    level[lost < 1e-4] = levels  # a joint without thickness: all the material, cut
    base = int(max(phases.max(), *materials)) + 1
    edge = np.asarray(edges[crossed], dtype=float)
    strand = np.any(edge != 0.0, axis=1)
    kind = np.asarray(phases[crossed], dtype=np.int64) * (levels + 1) + level
    kind = 2 * kind + strand
    kinds, index = np.unique(kind, return_inverse=True)
    if base + len(kinds) > 255:
        raise ValueError("gap_sample: too many phases and levels for an image")
    index = index.ravel()
    phases[crossed] = base + index
    shares = 1.0 - np.bincount(index, weights=np.where(level == levels, 0.0, lost)) / np.bincount(
        index)  # fmt: skip
    for k, value in enumerate(kinds):
        kept = max(float(shares[k]), ACROSS)
        phase = int(value) // 2 // (levels + 1)
        out["materials"][base + k] = (_strand if value % 2 else _sheet)(materials[phase], kept)
    axis = np.where(strand[:, None], edge, normal)  # the axis 3 of the materials
    index, rotations = _classes(axis, float(step))
    grains = np.zeros(phases.shape, dtype=np.int32)
    grains[crossed] = 1 + index
    out["sample"] = image.with_data(phases)
    out["sample"].metadata = {**image.metadata, "gap_shares": {
        base + k: float(v) for k, v in enumerate(shares)}}  # fmt: skip
    out["grains"] = grains
    out["orientations"] = matrix_to_euler(np.concatenate([np.eye(3)[None], rotations]))
    return out
