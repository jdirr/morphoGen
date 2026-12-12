"""A non-woven gas-diffusion layer of carbon fibres: the layered model of curved fibres of
Gaiselmann, Thiedmann, Manke, Lehnert & Schmidt (2012), checked against their paper, and
the law of the geometric tortuosity along the skeleton of the pores (Thiedmann, Hartnig,
Manke, Schmidt & Lehnert 2009), checked against theirs.

1. The published parameters: the stationary means of the three autoregressive processes,
   the intensity of the germs and the fibre fraction it gives.
2. Single fibres: the kinds of their parts (fig. 15), their curvature measure (figs. 13-14).
3. The stack of layers (r = 4.75 µm, fibres of 50 mm, 8.067e-7 germs per µm²) in windows
   of 600 x 600 x 190 µm: its fibre fraction, the spherical contact distribution of its
   pores (fig. 19) and its geometric tortuosity (table 1).
4. The multilayer model of Thiedmann et al. (2009): Poisson lines dilated by squares in
   layers of 7.5 µm, binder in random cells, on 512 x 512 x 100 voxels of 1.5 µm, and the
   tortuosity of its pores against their table II.

Run: ``python examples/gas_diffusion_layer.py`` (some ten minutes on two cores; the results
as JSON in ``gas_diffusion_layer.json``). Needs scikit-image for the skeletons.
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

import morphogen as mg
from morphogen.analysis.morphology import geometric_tortuosity, skeleton_tortuosity
from morphogen.image import VoxelImage
from morphogen.models.layered_fibers import (
    GAISELMANN_2012,
    LayeredFibers,
    curvature,
    fibre_courses,
    gaiselmann_intensity,
    intensity_from_fraction,
    midplane_fraction,
    slab_fraction,
)

R, L, LAM = 4.75, 50_000.0, 8.067e-7  # µm, µm, per µm²

#: Fig. 19 of Gaiselmann et al. (2012), read from the figure (+-0.02): H(t), t in µm
FIG19 = {1: (0.12, 0.12), 2: (0.25, 0.25), 3: (0.41, 0.40), 4: (0.53, 0.50), 5: (0.66, 0.63),
         6: (0.76, 0.73), 7: (0.83, 0.80), 8: (0.88, 0.86), 10: (0.945, 0.94)}  # fmt: skip
#: Table 1 of Gaiselmann et al. (2012): geometric tortuosity, mean and standard deviation
TABLE1 = {"real": (1.60, 0.079), "model": (1.52, 0.076)}
#: Table II of Thiedmann et al. (2009), without weighting: (r_B in µm, p) -> (mean, sd)
TABLE2 = {(math.inf, 0.059): (1.73, 0.25), (30.0, 0.081): (1.66, 0.16),
          (18.0, 0.116): (1.64, 0.15), (6.0, 0.555): (1.62, 0.14)}  # fmt: skip


def thiedmann_layers(nxy=512, layers=20, voxel=1.5, gamma=0.025, rf=3.75, p=0.059,
                     rb=math.inf, seed=0) -> np.ndarray:  # fmt: skip
    """The multilayer model of Thiedmann et al. (2008, 2009) on voxels (1: fibres and
    binder, 0: pores): in each layer 2 rf thick, Poisson lines of length ``gamma`` per
    unit area dilated by squares of side 2 rf, and binder in the cells of their
    tessellation chosen with probability ``p``, filling them within ``rb`` of their edges
    (``rb`` infinite: whole). A cell is named by the exclusive or of random keys of the
    lines it lies on the positive side of."""
    rng = np.random.default_rng(seed)
    side = nxy * voxel
    per = round(2 * rf / voxel)
    img = np.zeros((nxy, nxy, layers * per), np.uint8)
    c = (np.arange(nxy) + 0.5) * voxel - side / 2
    x, y = np.meshgrid(c, c, indexing="ij")
    radius = math.sqrt(2.0) * side / 2  # the lines hitting the disc around the window
    golden = np.int64(-7046029254386353131)  # 0x9E3779B97F4A7C15 as a signed integer
    for k in range(layers):
        n = rng.poisson(2.0 * gamma * radius)
        phi = rng.uniform(0.0, math.pi, n)
        dist = rng.uniform(-radius, radius, n)
        keys = rng.integers(0, 2**62, n)
        nearest = np.full(x.shape, np.inf)
        key = np.zeros(x.shape, np.int64)
        for i in range(n):
            d = math.cos(phi[i]) * x + math.sin(phi[i]) * y - dist[i]
            nearest = np.minimum(nearest, np.abs(d))
            key ^= np.where(d > 0, keys[i], 0)
        u = ((key * golden) & np.int64(2**53 - 1)).astype(float) / 2.0**53
        fibre = nearest <= rf
        binder = ~fibre & (u < p) & (nearest <= rb)
        img[:, :, k * per : (k + 1) * per] = (fibre | binder)[:, :, None]
    return img


def published_parameters() -> dict:
    eta = GAISELMANN_2012.means()
    print("1. Published parameters")
    print("   stationary means (I - A1 - A2)^-1 mu:", np.round(eta, 4).tolist())
    print("   printed:                             [[-0.01, 2.51], [0.26, 51.94], [0.0003, 76.84]]")
    lam25 = gaiselmann_intensity(0.25, R, L)
    out = {
        "stationary_means": eta.tolist(),
        "intensity_eq12": lam25,
        "slab_fraction": slab_fraction(LAM, R, L),
        "midplane_fraction": midplane_fraction(LAM, R, L),
        "intensity_for_0.235": intensity_from_fraction(0.235, R, L),
    }
    print(
        f"   eq. 12 for 0.25: lambda = {lam25:.4e} per µm² (printed 8.067e-7); stated fraction "
        f"0.235; slab average {out['slab_fraction']:.4f}, middle plane "
        f"{out['midplane_fraction']:.4f}; 0.235 needs {out['intensity_for_0.235']:.3e}"
    )
    return out


def single_fibres() -> dict:
    print("2. Single fibres (400 courses of 20 mm)")
    courses = fibre_courses(400, 20_000.0, seed=3)
    kinds = courses.kind_fractions()
    print(
        f"   parts right/straight/left: {kinds['right']:.3f}/{kinds['straight']:.3f}/"
        f"{kinds['left']:.3f}  (fig. 15: 0.29/0.44/0.27)"
    )
    sizes = np.bincount(courses.sizes) / len(courses.sizes)
    print(
        f"   segments per part: 3: {sizes[3]:.3f}, 4: {sizes[4]:.3f}, mean "
        f"{courses.sizes.mean():.2f}; segment length {courses.segment_lengths().mean():.1f} µm"
    )
    bins = np.arange(0.0, 0.45, 0.05)
    out = {"kinds": kinds, "segments_per_part": float(courses.sizes.mean())}
    for kind, name in ((1, "left"), (-1, "right"), (0, "straight")):
        b = np.array([curvature(p) for p in courses.part_polylines(kind)])
        b = b[np.isfinite(b)]
        dens, _ = np.histogram(b, bins=bins, density=True)
        out[f"beta0_{name}"] = dens.tolist()
        print(
            f"   beta0 of {name} parts: median {np.median(b):.3f}, density by 0.05: "
            f"{np.round(dens[:4], 2).tolist()}"
        )
    for length in (300.0, 500.0, 1000.0):
        vals = []
        for f in range(len(courses)):
            v = courses.polyline(f)
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))])
            for a in np.arange(0.0, s[-1] - length, length):
                piece = v[np.searchsorted(s, a) : np.searchsorted(s, a + length) + 1]
                if len(piece) > 2:
                    vals.append(curvature(piece))
        vals = np.array(vals)
        dens, _ = np.histogram(vals[np.isfinite(vals)], bins=bins, density=True)
        out[f"beta0_tracks_{int(length)}"] = dens.tolist()
        print(
            f"   beta0 of tracks of {length:.0f} µm: density by 0.05 "
            f"{np.round(dens[:3], 2).tolist()}  (fig. 13: 11.6/11.2, 3.2/2.8)"
        )
    return out


def stacks(realizations: int = 3) -> dict:
    print(f"3. Stacks of 20 layers, 600 x 600 x 190 µm, {realizations} realizations")
    model = LayeredFibers(intensity=LAM)
    domain = mg.Domain(size=(600.0, 600.0, 190.0), periodic=False)
    fractions, h_values, tort, tort_raw, geo = [], [], [], [], []
    t_grid = sorted(FIG19)
    for seed in range(realizations):
        start = time.time()
        micro = model.generate(domain, seed=seed)
        img = micro.voxelize(voxel_size=1.5)
        fractions.append(float(img.data.mean()))
        rng = np.random.default_rng(seed)
        pts = np.column_stack([rng.uniform(150, 450, 100_000), rng.uniform(150, 450, 100_000),
                               rng.uniform(20, 170, 100_000)])  # fmt: skip
        d = micro.signed_distance(pts, 30.0)
        d = d[d > 0.0]
        h_values.append([float(np.mean(d <= t)) for t in t_grid])
        t = skeleton_tortuosity(img, phase=0, axis=2, starts=400, margin=100.0, seed=seed)
        tort.append((t.mean(), t.std()))
        raw = skeleton_tortuosity(img, phase=0, axis=2, starts=400, margin=100.0, seed=seed,
                                  simplify=0.0)  # fmt: skip
        tort_raw.append((raw.mean(), raw.std()))
        # the geodesic tortuosity of all the voxels of the pores, on the middle third of the
        # window (its graph of every voxel takes some 6 GB on the whole)
        crop = VoxelImage(img.data[133:267, 133:267, :], spacing=tuple(img.spacing))
        geo.append(geometric_tortuosity(crop, phase=0, axis=2))
        print(
            f"   seed {seed}: fraction {fractions[-1]:.4f}, tortuosity {t.mean():.3f} +- "
            f"{t.std():.3f} (voxel steps {raw.mean():.3f}), geodesic {geo[-1]:.3f} "
            f"({time.time() - start:.0f} s)",
            flush=True,
        )
    h = np.mean(h_values, axis=0)
    print(
        f"   fibre fraction {np.mean(fractions):.4f} (closed form "
        f"{model.theory()['volume_fraction']:.4f}; stated 0.235)"
    )
    print("   H(t)   t:  " + "  ".join(f"{t:5d}" for t in t_grid))
    print("   ours:      " + "  ".join(f"{v:5.3f}" for v in h))
    print("   fig. 19:   " + "  ".join(f"{FIG19[t][1]:5.3f}" for t in t_grid) + "  (simulated)")
    print("   real:      " + "  ".join(f"{FIG19[t][0]:5.3f}" for t in t_grid))
    tm = np.mean(tort, axis=0)
    print(
        f"   geometric tortuosity {tm[0]:.3f} +- {tm[1]:.3f} (table 1: model 1.52 +- 0.076, real "
        f"1.60 +- 0.079); geodesic in the pores {np.mean(geo):.3f}"
    )
    return {"fractions": fractions, "H": dict(zip(t_grid, h.tolist(), strict=True)),
            "tortuosity": tort, "tortuosity_voxel_steps": tort_raw, "geodesic": geo}  # fmt: skip


def thiedmann_check() -> dict:
    print("4. Thiedmann et al. (2009): 512 x 512 x 100 voxels of 1.5 µm, 20 layers")
    out = {}
    for (rb, p), (mean, sd) in TABLE2.items():
        img = thiedmann_layers(p=p, rb=rb, seed=0)
        t = skeleton_tortuosity(VoxelImage(img, spacing=(1.5, 1.5, 1.5)), phase=0, axis=2,
                                starts=500, margin=96.0, seed=1)  # fmt: skip
        out[f"rB={rb:g}"] = {"porosity": float(1.0 - img.mean()), "mean": t.mean(),
                             "std": t.std(), "paper": (mean, sd)}  # fmt: skip
        print(
            f"   rB {rb:>4g}, p {p:.3f}: porosity {1 - img.mean():.3f}, tortuosity "
            f"{t.mean():.3f} +- {t.std():.3f}  (table II: {mean} +- {sd})",
            flush=True,
        )
    return out


def main() -> None:
    try:
        import skimage  # noqa: F401
    except ImportError:
        sys.exit("this example needs scikit-image: pip install 'morphogen[surface]'")
    results = {"parameters": published_parameters(), "fibres": single_fibres(),
               "stacks": stacks(), "thiedmann": thiedmann_check()}  # fmt: skip
    with open("gas_diffusion_layer.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, default=float)


if __name__ == "__main__":
    main()
