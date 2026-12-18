"""Series of synthetic images for digital volume correlation: a reference and the images of
the same structure deformed by known displacement fields, recorded with their noise, and
the ground truth, written as the datasets of Tong et al. (2026) are.

Every image of a series is rendered from the exact geometry (:mod:`morphogen.imaging.
render`): the reference, and each deformed image by mapping its points back into the
reference (:mod:`morphogen.imaging.deformations`). Each is recorded with its own draw of
the noise, so that a deformation of zero (a static pair: the first of each case of
:func:`challenge_deformations`) gives the noise floor of a correlation code on that
structure and imaging. The true displacement of the
centre of each voxel of the reference is ``u(X)`` in voxels, which a code measures at the
centres of its subsets (:meth:`Series.truth`).

**The cases of the paper** (:func:`challenge_deformations`; Tong et al. 2026, Section
3.2.1): rigid translations of 0 to 1 voxel by steps of 0.1 along one axis, rotations of 0 to
25 degrees by steps of 5 about an axis through the centre, uniaxial stretches of 1 to 1.3
by steps of 0.05, and the sinusoidal field whose wavelength falls from 200 to 10 voxels
across the image (the paper gives no amplitude: 0.5 voxel by default, so that its gradient
stays below 1, ``2 π A / λ = 0.31`` at 10 voxels).

**Tomography** (``tomograph``: a :class:`~morphogen.imaging.tomography.Tomograph`). Each
image is then the reconstruction of a virtual scan of the structure (:mod:`morphogen.
imaging.tomography`), with its own draw of the photon noise, stretched over the full scale
from the window of the attenuations of the phases and recorded on the bits of the
acquisition: the noise of the images is that of a reconstruction, correlated from voxel to
voxel, with the artefacts of the geometry.

**Files** (:meth:`Series.write`): ``tiff_files/reference.tif`` and ``deformed_01.tif``,
... (z, y, x pages, as ImageJ reads them), the same volumes as MATLAB files
(``mat_files/``) on request, the ground truth (``ground_truth.npz`` and ``.mat``: the voxel
centres sampled every ``truth_step`` voxels, their displacements in voxels and their
displacement gradients, per image) and ``metadata.json`` (the structure, the imaging, the
deformations, the seeds, morphoGen's version), as the folders of the NIST data of the
paper.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen._version import __version__
from morphogen.domain import Grid
from morphogen.image import VoxelImage
from morphogen.imaging import deformations as dfm
from morphogen.imaging.render import Beads, Imaging, image_grid, render

#: The cases of the synthetic beads of Tong et al. (2026)
CASES = ("translation", "rotation", "stretch", "sinusoidal")


def challenge_deformations(
    case: str, grid: Grid, *, axis: int = 0, amplitude: float = 0.5
) -> list[dfm.Deformation]:
    """The deformations of a case of Tong et al. (2026, Section 3.2.1) for the images of
    ``grid``, the zero first: ``"translation"`` (0 to 1 voxel by 0.1 along ``axis``),
    ``"rotation"`` (0 to 25 degrees by 5 about ``axis`` through the centre), ``"stretch"``
    (1 to 1.3 by 0.05 along ``axis``), ``"sinusoidal"`` (no displacement, then the component
    ``axis`` of amplitude ``amplitude`` voxels along it, the wavelength falling linearly
    from 200 to 10 voxels across the image)."""
    h = np.asarray(grid.spacing, float)
    centre = tuple(grid.domain.center)
    if case == "translation":
        out = []
        for t in np.round(np.arange(0.0, 1.0 + 1e-9, 0.1), 10):
            v = np.zeros(3)
            v[axis] = t * h[axis]
            out.append(dfm.translation(v))
        return out
    if case == "rotation":
        a = np.zeros(3)
        a[axis] = 1.0
        return [dfm.rotation(angle, a, centre) for angle in range(0, 26, 5)]
    if case == "stretch":
        out = []
        for lam in np.round(np.arange(1.0, 1.3 + 1e-9, 0.05), 10):
            s = np.ones(3)
            s[axis] = lam
            out.append(dfm.stretch(s, centre))
        return out
    if case == "sinusoidal":
        length = float(grid.domain.lengths[axis])
        wave = dfm.Sinusoidal(
            amplitude=float(amplitude) * h[axis],
            wavelength=(200.0 * h[axis], 10.0 * h[axis]),
            length=length,
            component=axis,
            along=axis,
            start=float(grid.domain.lower[axis]),
        )
        return [dfm.translation((0.0, 0.0, 0.0)), wave]
    raise ValueError(f"case: one of {CASES}")


@dataclass
class Series:
    """A reference image and its deformed images (recorded grey levels), the
    ``deformations`` that made them (the first image deformed by the first), the
    ``imaging`` and the ``grid``, the ``intensities`` before the recording (with
    ``keep_intensities``; with a ``tomograph``, the reconstructed attenuations) and the
    ``metadata``."""

    reference: VoxelImage
    deformed: list[VoxelImage]
    deformations: list[dfm.Deformation]
    imaging: Imaging
    grid: Grid
    intensities: list[VoxelImage] = field(default_factory=list, repr=False)
    metadata: dict = field(default_factory=dict)
    tomograph: object = None

    def points(self, step: int = 1) -> np.ndarray:
        """The voxel indices of the reference sampled every ``step`` voxels (n x 3)."""
        axes = [np.arange(0, n, int(step)) for n in self.grid.shape]
        g = np.meshgrid(*axes, indexing="ij")
        return np.stack([a.ravel() for a in g], axis=1)

    def positions(self, points) -> np.ndarray:
        """The positions of the centres of voxels (indices) of the reference."""
        idx = np.asarray(points, dtype=float).reshape(-1, 3)
        return np.asarray(self.grid.origin) + (idx + 0.5) * np.asarray(self.grid.spacing)

    def truth(self, image: int, points=None) -> np.ndarray:
        """The true displacement (voxels) of the deformed image ``image`` (0: the first) at
        the centres of the voxels ``points`` (indices, or fractional voxel coordinates) of
        the reference (all of them by default)."""
        points = self.points() if points is None else points
        u = self.deformations[int(image)].displacement(self.positions(points))
        return u / np.asarray(self.grid.spacing)

    def truth_gradient(self, image: int, points=None) -> np.ndarray:
        """The true displacement gradient (voxels per voxel: the gradient in lengths with
        anisotropic voxels scaled, ``h_j / h_i``) at the centres of ``points``."""
        points = self.points() if points is None else points
        g = self.deformations[int(image)].gradient(self.positions(points))
        h = np.asarray(self.grid.spacing)
        return g * h[None, None, :] / h[None, :, None]

    def write(self, folder, *, formats=("tiff",), truth_step: int = 4) -> Path:
        """Write the series in ``folder`` (see the module): the volumes in ``formats``
        (``"tiff"``, ``"mat"``, ``"npy"``), the ground truth every ``truth_step`` voxels and
        the metadata. TIFF files need the optional ``tifffile``."""
        from scipy import io as sio

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        names = ["reference"] + [f"deformed_{i + 1:02d}" for i in range(len(self.deformed))]
        images = [self.reference, *self.deformed]
        for fmt in formats:
            if fmt == "tiff":
                from morphogen.io.tiff import write_tiff

                sub = folder / "tiff_files"
                sub.mkdir(exist_ok=True)
                for name, img in zip(names, images, strict=True):
                    write_tiff(sub / f"{name}.tif", img)
            elif fmt == "mat":
                sub = folder / "mat_files"
                sub.mkdir(exist_ok=True)
                for name, img in zip(names, images, strict=True):
                    sio.savemat(
                        sub / f"{name}.mat", {"vol": np.asarray(img.data)}, do_compression=True
                    )
            elif fmt == "npy":
                sub = folder / "npy_files"
                sub.mkdir(exist_ok=True)
                for name, img in zip(names, images, strict=True):
                    np.save(sub / f"{name}.npy", np.asarray(img.data))
            else:
                raise ValueError(f"formats: 'tiff', 'mat' or 'npy', not {fmt!r}")
        pts = self.points(truth_step)
        truth = {
            "points": pts.astype(np.int32),
            "positions": self.positions(pts),
            "spacing": np.asarray(self.grid.spacing),
        }
        for i in range(len(self.deformed)):
            truth[f"displacement_{i + 1:02d}"] = self.truth(i, pts).astype(np.float32)
            truth[f"gradient_{i + 1:02d}"] = self.truth_gradient(i, pts).astype(np.float32)
        np.savez_compressed(folder / "ground_truth.npz", **truth)
        sio.savemat(folder / "ground_truth.mat", truth, do_compression=True)
        meta = dict(self.metadata)
        meta.update(
            {
                "morphogen": __version__,
                "shape": [int(n) for n in self.grid.shape],
                "spacing": [float(v) for v in self.grid.spacing],
                "origin": [float(v) for v in self.grid.origin],
                "imaging": self.imaging.to_dict(),
                "tomograph": None if self.tomograph is None else self.tomograph.to_dict(),
                "images": names,
                "deformations": [d.to_dict() for d in self.deformations],
                "axes": "arrays [x, y, z]; TIFF pages (z, y, x); displacements in voxels, x y z",
                "truth_step": int(truth_step),
            }
        )
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        nodal = [d for d in self.deformations if isinstance(d, dfm.NodalField)]
        if nodal:
            np.savez_compressed(
                folder / "nodal_fields.npz",
                **{
                    f"values_{i + 1:02d}": d.values
                    for i, d in enumerate(self.deformations)
                    if isinstance(d, dfm.NodalField)
                },
            )
        return folder


def _describe(structure) -> dict:
    if isinstance(structure, Beads):
        return {
            "structure": "beads",
            "count": structure.count,
            "brightness": structure.brightness,
            "background": structure.background,
        }
    if isinstance(structure, VoxelImage):
        return {"structure": "image", "shape": list(structure.shape)}
    model = getattr(structure, "model", None)
    return {
        "structure": "realization",
        "model": None if model is None else model.to_config(),
        "seed": getattr(structure, "seed", None),
        "domain": structure.domain.to_dict(),
    }


def synthetic_series(
    structure,
    deformations,
    *,
    imaging: Imaging | None = None,
    shape=None,
    voxel_size=None,
    grid: Grid | None = None,
    seed=None,
    keep_intensities: bool = False,
    tomograph=None,
) -> Series:
    """The reference image of a structure (a realization, a voxel image of phases or
    :class:`~morphogen.imaging.render.Beads`) and its images deformed by each of
    ``deformations``, on ``grid`` (or the box of the structure cut into ``shape`` voxels or
    voxels of ``voxel_size``), recorded by the ``imaging``, each with its own noise drawn
    from ``seed``. With a ``tomograph``
    (:class:`~morphogen.imaging.tomography.Tomograph`), each image is the reconstruction of
    a virtual scan, recorded on the bits of the imaging's acquisition (whose levels and
    point spread function are then not used)."""
    imaging = Imaging() if imaging is None else imaging
    if tomograph is not None and isinstance(structure, Beads):
        raise ValueError("tomograph: a realization or a voxel image of phases, not beads")
    grid = image_grid(structure, shape=shape, voxel_size=voxel_size, grid=grid)
    deformations = list(deformations)
    seeds = np.random.SeedSequence(seed).spawn(len(deformations) + 1)
    acq = imaging.acquisition
    intensities = []
    recorded = []
    for k, d in enumerate([None, *deformations]):
        rng = np.random.default_rng(seeds[k])
        if tomograph is None:
            inten = render(structure, imaging=imaging, deformation=d, grid=grid)
            data = acq.record(inten.data, rng)
        else:
            from morphogen.imaging.tomography import scan

            run = scan(structure, tomograph, deformation=d, grid=grid, seed=rng)
            inten = run.reconstruction
            data = acq.record(run.intensity(), rng)
        recorded.append(VoxelImage(data, spacing=inten.spacing, origin=inten.origin, name="grey"))
        if keep_intensities:
            intensities.append(inten)
    meta = _describe(structure)
    meta["noise_seed"] = None if seed is None else (int(seed) if np.ndim(seed) == 0 else None)
    return Series(
        reference=recorded[0],
        deformed=recorded[1:],
        deformations=deformations,
        imaging=imaging,
        grid=grid,
        intensities=intensities,
        metadata=meta,
        tomograph=tomograph,
    )
