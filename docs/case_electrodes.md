# Case study: the tortuosity of lithium-ion electrodes, images against measurements

The ions of a lithium-ion cell cross each electrode through the electrolyte that fills its
pores, and the pores wind. The electrolyte in an electrode conducts κ₀ ε / τ: its own
conductivity κ₀ times the porosity ε over the tortuosity factor τ (the MacMullin number
N_M = τ / ε is the ratio of the two conductivities). The models of cells take τ from
Bruggeman's relation, τ = ε^−1/2, or fit it to discharges; in the thick electrodes that
store more energy, it decides how much of that energy a fast charge reaches.

Usseglio-Viretta et al. (2018) estimated τ in three independent ways for fourteen
electrodes, positive electrodes of NMC532 and negative electrodes of graphite at four
loadings each, calendered or not: by computing it on their tomographies, with the finite
differences of TauFactor and with finite elements; by fitting a porous-electrode model to
their discharges; and by measuring the impedance of symmetric cells filled with an
electrolyte that the electrodes block. The tomographies resolve the active particles but
not the carbon and binder that hold them together and conduct the electrons, 5 to 15 %
of the volume. The authors generated it in the pores by a model of its deposition, at the
two extremes of its morphology, and multiplied the tortuosity factor of the pores and the
carbon and binder together by a corrective factor of 1.35 to 1.81 to estimate that of the
pores alone.

The battery microstructure library of NLR (the National Laboratory of the Rockies,
formerly NREL) publishes their volumes with the carbon and binder. This case study
computes the tortuosity factor on them with morphoGen, as TauFactor computes it, and sets
it against the paper's computations and against the measurements; then it asks what the
comparison depends on: the carbon and binder, its morphology and whether the ions cross
it; the direction; the resolution and the size of the volumes.

The snippets follow each other in one session and take about half an hour on four cores,
most of it in 54 solves on the whole volumes, of 16 million voxels each; the 28 volumes,
119 MB, are downloaded once. The data come from NLR under its terms of use
(`be.LICENCE`), which ask any publication that uses them to credit the U.S. Department of
Energy, NLR and the Alliance for Energy Innovation; the values of the paper
(`be.ELECTRODES`) are those of its Tables I and III.

## 1. The fourteen volumes

Each volume is a stack of TIFF pages of 0.4 µm voxels for the NMC, cubes of 100 µm (the
thin 4-CAL: 188 × 188 × 28 µm), and of 0.126 µm voxels for the graphite, cubes of 32 µm:
0 the pores, 1 the active material, 2 the carbon and binder, generated with the
morphology parameter ω = 0.01 (films on the particles) or 0.99 (fingers grown on the
carbon and binder already deposited). `be.fetch` downloads them and checks them against
their SHA-256 sums; `be.read_volume` reads one with its z axis through the electrode,
normal to the current collector. That axis is not stored alike in every volume: it is
along the columns of the stacks for five of them (`be.COLUMNS_THROUGH_PLANE`) and along
the pages for the others, as section 2 shows. The fractions of the phases are printed
beside those of the recipe (Table I) and, for the pores and the carbon and binder
together, of the segmentation of the paper (Table III):

```python
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from morphogen.homogenization import bruggeman_fit, tortuosity_factor
from morphogen.image import VoxelImage
from morphogen.structures.verification import grid_convergence
from morphogen.validation import battery_electrodes as be
from morphogen.validation import compare, input_uncertainty, numerical_uncertainty

NAMES = list(be.ELECTRODES)  # 1-UNCAL to 4-CAL: NMC; 5-UNCAL to 8-CAL: graphite
EDGE = None  # the whole volumes; an edge in voxels: their central cubes of that edge


def central(image, edge=EDGE):
    """The central cube of an image, ``edge`` voxels along each axis (the whole if None)."""
    if edge is None:
        return image
    start = [max((n - edge) // 2, 0) for n in image.shape]
    return image.crop(start, [s + min(edge, n) for s, n in zip(start, image.shape, strict=True)])


paths = be.fetch(NAMES, "nlr_electrodes")  # 28 volumes, 119 MB, downloaded once
volumes = {key: central(be.read_volume(path)) for key, path in paths.items()}
PORE, ACTIVE, CBD = be.PHASES["pore"], be.PHASES["active"], be.PHASES["cbd"]
for name in NAMES:
    row, data = be.ELECTRODES[name], volumes[name, 0.01].data
    pores, active, cbd = (float(np.mean(data == phase)) for phase in (PORE, ACTIVE, CBD))
    print(f"{name:8s} {volumes[name, 0.01].shape}  pores {pores:.3f} ({row['porosity']:.3f})  "
          f"active {active:.3f} ({row['active']:.3f})  carbon and binder {cbd:.3f} "
          f"({row['cbd']:.3f})  both {1 - active:.3f} ({row['segmented']:.3f})")  # fmt: skip

COLOURS = ListedColormap(["white", "0.55", "C3"])  # pores, active material, carbon and binder
fig = Figure(figsize=(9.0, 2.9), layout="constrained")
axes = fig.subplots(1, 4)
for ax, (name, omega) in zip(axes, [(n, w) for n in ("1-CAL", "6-CAL") for w in be.OMEGAS],
                             strict=True):  # fmt: skip
    image = volumes[name, omega]
    nx, ny, nz = image.shape
    h = image.spacing[0]
    ax.imshow(image.data[:, ny // 2, :].T, origin="lower", cmap=COLOURS, vmin=0, vmax=2,
              interpolation="nearest", extent=(0, nx * h, 0, nz * h))  # fmt: skip
    ax.set(title=f"{name}, ω = {omega}", xlabel="x (µm)")
axes[0].set_ylabel("z, through the electrode (µm)")
fig.savefig("electrodes_sections.png", dpi=110)
```

![sections through the thickness of a positive electrode of NMC and a negative electrode of graphite, their pores, active particles and carbon and binder of the two morphologies](_static/cases/electrodes_sections.png)

The pores and the carbon and binder together take the fraction of the paper's segmentation
to the third decimal in all fourteen volumes: their active skeletons are those on which
the paper computed its tortuosity factors. Within them the generated carbon and binder
holds up to 0.9 point more of the volume than the recipe gives it, and the pores up to
2.4 points less (5-CAL and 6-UNCAL: 0.8 and 0.2 more). The sections show the two morphologies: at ω = 0.01 the
carbon and binder coats the particles with a film a voxel or two thick, at ω = 0.99 it
grows from them into the pores in fine branched clusters. The flakes of graphite lie in
the plane of the electrode, and its carbon and binder, 5 to 7 % of the volume, is a
scatter of small grains along them.

## 2. The pores and the carbon and binder together: the code against TauFactor

The tomography sees the particles and the rest. TauFactor's tortuosity factor of the rest,
the pores and the carbon and binder together, is in Table III. `tortuosity_factor`
solves the same problem: the concentration held at 1 and at 0 on the two faces of the
volume normal to an axis, half a voxel outside its first and last layers, no flux through
the four other faces, and finite volumes that exchange their fluxes through the faces of
the voxels only, with the harmonic mean of the diffusivities of the two neighbours — the
scheme of TauFactor. The voxels that are not joined to both faces carry no flux and are
left out. It solves the system by conjugate gradients preconditioned by smoothed
aggregation, and reads the flux from the energy of the field, whose error is of the order
of the square of the residual:

```python
SKELETON = {PORE: 1.0, CBD: 1.0}  # what the tomography sees: the complement of the particles
PORES = {PORE: 1.0}  # the carbon and binder impermeable


def through_plane(image, phases, **options):
    """The tortuosity factor through the electrode (along z) and its porosity."""
    out = tortuosity_factor(image, phases, axes=(2,), **options)
    return out.tortuosity[2], out.porosity


skeleton = {}
for name in NAMES:
    skeleton[name] = through_plane(volumes[name, 0.01], SKELETON)
    row = be.ELECTRODES[name]
    low, high = row["fenics"]
    print(f"{name:8s} τ {skeleton[name][0]:.3f}   TauFactor {row['taufactor']:.2f}   "
          f"finite elements {low:.2f}-{high:.2f}")  # fmt: skip
gaps = [skeleton[n][0] / be.ELECTRODES[n]["taufactor"] - 1.0 for n in NAMES]
print(f"against TauFactor: {min(gaps):+.2%} to {max(gaps):+.2%}")
```

All fourteen come within 0.25 % of TauFactor, within the rounding of Table III (0.005 on
factors of 1.43 to 4.88):

| | NMC | | | | | | | graphite | | | | | | |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| electrode | 1-UNCAL | 1-CAL | 2-UNCAL | 2-CAL | 3-UNCAL | 3-CAL | 4-CAL | 5-UNCAL | 5-CAL | 6-UNCAL | 6-CAL | 7-UNCAL | 7-CAL | 8-CAL |
| morphoGen | 1.466 | 1.869 | 1.429 | 1.720 | 1.451 | 1.688 | 1.914 | 3.620 | 4.617 | 3.262 | 4.727 | 3.139 | 4.106 | 4.883 |
| TauFactor | 1.47 | 1.87 | 1.43 | 1.72 | 1.45 | 1.69 | 1.91 | 3.62 | 4.62 | 3.26 | 4.73 | 3.14 | 4.11 | 4.88 |

The two codes solve the same discrete problem: the comparison verifies the code, not the
model. The finite elements of the paper (FEniCS, linear and quadratic, the faces held,
mixed or under a flux) depart from both by up to 11 % on the graphite (5-UNCAL: 3.73 to
4.01 for 3.62) and by −5 to +32 % on the thinnest electrode (4-CAL, 71 voxels thick: 1.82
to 2.52 for 1.91): elements on the voxels are another model of the same pores, and
section 7 measures what the voxels themselves leave open. The same comparison fixes the
orientation of the volumes: the five of `be.COLUMNS_THROUGH_PLANE` give the factors of the
paper along the columns of their stacks only; along their pages, the factors of four of
them (section 5) are 6 % (1-UNCAL) to 60 % (6-CAL) lower.

## 3. The carbon and binder in the way

Section 2 is the factor that the tomography gives: the carbon and binder counted as pore.
The ions cross it far more slowly than the electrolyte, if at all. The paper's estimate
of the pores alone, τmicro, multiplies the factors of section 2 (the range of TauFactor
and the finite elements) by a corrective factor k = τ_pores / τ_pores+binder of 1.42 to
1.81 for the NMC and 1.35 to 1.60 for the graphite, found on skeletons of spheres and of
flakes generated to resemble the electrodes, from ω = 0.01 to 0.99 (Table III). In the
volumes of the library the carbon and binder is there: with it impermeable, the factor of
the pores alone is computed directly, for both morphologies:

```python
pores = {(name, omega): through_plane(volumes[name, omega], PORES) for name in NAMES
         for omega in be.OMEGAS}  # fmt: skip
for name in NAMES:
    row = be.ELECTRODES[name]
    film, fingers = pores[name, 0.01][0], pores[name, 0.99][0]
    k = (film / skeleton[name][0], fingers / skeleton[name][0])
    measured = "-" if row["measured"] is None else "{:.2f}-{:.2f}".format(*row["measured"])
    print(f"{name:8s} τ {film:.2f} (ω 0.01) to {fingers:.2f} (ω 0.99), k {k[0]:.2f}-{k[1]:.2f}   "
          f"paper {row['micro'][0]:.2f}-{row['micro'][1]:.2f}   measured {measured}")  # fmt: skip

fig = Figure(figsize=(10.0, 4.2), layout="constrained")
for ax, material in zip(fig.subplots(1, 2), ("NMC", "graphite"), strict=True):
    names = [n for n in NAMES if be.material(n) == material]
    for i, name in enumerate(names):
        row = be.ELECTRODES[name]
        ax.fill_between([i - 0.35, i + 0.35], *row["micro"], color="0.85", lw=0,
                        label="the paper's estimate" if i == 0 else None)  # fmt: skip
        ax.plot([i, i], [pores[name, 0.01][0], pores[name, 0.99][0]], color="C3", lw=6,
                solid_capstyle="butt",
                label="morphoGen, ω 0.01 to 0.99" if i == 0 else None)  # fmt: skip
        ax.plot(i, skeleton[name][0], "o", color="C0", ms=5,
                label="morphoGen, pores and binder together" if i == 0 else None)  # fmt: skip
        ax.plot(i, row["taufactor"], "x", color="k", ms=6,
                label="TauFactor (the paper)" if i == 0 else None)  # fmt: skip
        if row["measured"] is not None:
            flagged = bool({"c", "d"} & set(row["notes"]))
            ax.errorbar(i + 0.25, np.mean(row["measured"]), yerr=np.ptp(row["measured"]) / 2,
                        fmt="s", color="0.5" if flagged else "k", ms=5, capsize=3,
                        label="measured" if i == 0 else None)  # fmt: skip
    ax.set_xticks(range(len(names)), names, fontsize=8)
    ax.set(title=f"{material}: through-plane tortuosity factor", ylabel="τ", ylim=(0, None))
fig.axes[0].legend(fontsize=7, loc="lower right")  # grey squares: the measurements in doubt
fig.savefig("electrodes_tortuosity.png", dpi=110)
```

| Electrode | τ, ω 0.01 | τ, ω 0.99 | k | the paper's τmicro | measured |
|---|---|---|---|---|---|
| 1-UNCAL | 1.84 | 2.13 | 1.25–1.45 | 2.06–2.68 | 2.07–2.27 |
| 1-CAL | 2.79 | 3.30 | 1.49–1.76 | 2.57–3.38 | 2.92–3.06 |
| 2-UNCAL | 1.74 | 1.97 | 1.22–1.38 | 2.02–2.59 | not measured |
| 2-CAL | 2.45 | 2.97 | 1.42–1.73 | 2.43–3.17 | not measured |
| 3-UNCAL | 1.84 | 2.08 | 1.27–1.44 | 2.06–2.64 | 2.24–2.38 |
| 3-CAL | 2.53 | 2.99 | 1.50–1.77 | 2.31–3.06 | 3.69–3.83 |
| 4-CAL | 3.31 | 3.57 | 1.73–1.86 | 2.58–4.56 | 2.47–2.61 |
| 5-UNCAL | 4.06 | 4.30 | 1.12–1.19 | 4.89–6.42 | 6.24–6.38 |
| 5-CAL | 5.69 | 6.18 | 1.23–1.34 | 5.99–7.76 | 5.40–5.54 (cracked) |
| 6-UNCAL | 3.63 | 3.86 | 1.11–1.18 | 4.33–5.28 | 6.56–6.70 |
| 6-CAL | 5.97 | 6.66 | 1.26–1.41 | 6.06–7.62 | 7.98–8.12 |
| 7-UNCAL | 3.52 | 3.75 | 1.12–1.19 | 4.05–5.23 | 5.89–6.03 |
| 7-CAL | 5.03 | 5.52 | 1.23–1.34 | 5.41–7.25 | 5.85–5.99 |
| 8-CAL | 5.96 | 6.48 | 1.22–1.33 | 6.21–8.29 | 4.08–4.22 (less reliable) |

With the carbon and binder impermeable, the pores alone are 1.11 to 1.86 times as
tortuous as the pores and the carbon and binder together. For the calendered electrodes k
lies between 1.42 and 1.86 for the NMC and between 1.22 and 1.41 for the graphite, where
the paper found 1.39 to 1.83 and 1.21 to 1.41 on the same volumes (p. A3418, its Fig. 7b);
for the uncalendered ones it is smaller, 1.22 to 1.45 and 1.11 to 1.19: the same carbon
and binder fills a smaller share of larger pores, as the paper notes. The morphology
moves the factor by 8 to 21 % in the NMC and 6 to 12 % in the graphite, fingers (ω 0.99)
closing more paths than films. The paper's estimates for the graphite lie above the
factors of its own volumes: the corrective factors of its generated flakes, 1.35 to 1.60,
exceed those of the real ones, as it says (it kept the generated ones, easier to
reproduce).

Against the measurements, the factors of the images:

* bracket the measurement of 1-CAL (2.79 to 3.30 for 2.92–3.06), and reach that of 1-UNCAL
  at their upper end (2.13 with ω 0.99, for 2.07–2.27);
* fall short of 7-CAL, 3-UNCAL, 6-CAL and 3-CAL, measured 6, 8, 20 and 23 % above the
  upper end of the range of the two morphologies, and of the three uncalendered
  graphites, measured 1.45 (5-UNCAL), 1.57 (7-UNCAL) and 1.70 (6-UNCAL) times that upper
  end;
* exceed the measurement of 4-CAL, the thinnest electrode (34 µm), by 27 to 45 %, and
  those of the two electrodes whose measurements the paper doubts: 5-CAL, whose sample was
  cracked, and 8-CAL, measured at 4.08–4.22 by impedance but 4.7 and 5.3 on two more
  samples by polarization interrupt (Table III, notes c and d).

![the through-plane tortuosity factors of the fourteen electrodes: computed on the images with the carbon and binder impermeable, the paper's estimate, and the measurements](_static/cases/electrodes_tortuosity.png)

## 4. A carbon and binder that lets the ions through

The carbon and binder is porous itself: its nanopores hold electrolyte, and the ions
cross it more slowly than the pores, not never. Given a diffusivity relative to the free
electrolyte, it opens paths that the impermeable one closed; the tortuosity factor stays
that of the pores (`porosity=` their fraction). With ω = 0.99, for a calendered positive
and a calendered negative electrode, from impermeable to as open as the pores:

```python
DIFFUSIVITIES = (0.1, 0.3)  # of the carbon and binder, relative to the free electrolyte
CASES = ("1-CAL", "6-CAL")
conducting = {}
for name in CASES:
    image = volumes[name, 0.99]
    eps = pores[name, 0.99][1]
    taus = [tortuosity_factor(image, {PORE: 1.0, CBD: d}, axes=(2,), porosity=eps).tortuosity[2]
            for d in DIFFUSIVITIES]  # fmt: skip
    # at 0 the pores alone; at 1 the skeleton, its factor referred to the pores alone
    ends = (pores[name, 0.99][0], eps / skeleton[name][1] * skeleton[name][0])
    conducting[name] = np.array([ends[0], *taus, ends[1]])
    print(f"{name}: τ " + ", ".join(f"{t:.2f}" for t in conducting[name]) + "   measured "
          + "{:.2f}-{:.2f}".format(*be.ELECTRODES[name]["measured"]))  # fmt: skip
```

The factor of 1-CAL falls from 3.30 (impermeable) to 2.47 at a diffusivity of 0.1, 1.92 at
0.3 and 1.34 at 1, where the carbon and binder is pore (the factor of section 2 referred to
the pores alone): its measurement, 2.92–3.06, lies between 0 and 0.1. That of 6-CAL falls
from 6.66 to 3.99, below its measurement, 7.98–8.12, at every diffusivity. A carbon and
binder that lets the ions through only widens the gap of the graphite: what separates it
from its measurement is not a path that the images close. For a nanoporous carbon and
binder half pores, Bruggeman's relation within would give a diffusivity of 0.5^1.5 = 0.35;
at 0.3 already both electrodes, 1.92 and 4.90, come out more than a third below their
measurements. The volume of
the generated carbon and binder is that of its solids in the recipe; a nanoporous one
would fill more of the pores, which this sweep does not model.

## 5. In the plane and through it

Calendering presses the particles, and lays the flakes of graphite flat: the paper
computed the factor in the plane of the electrodes too, and the anisotropy, the factor
through the electrode over the mean of the two in the plane (its Fig. 5a, without a
table). For a calendered and an uncalendered electrode of each material, the pores and the
carbon and binder together:

```python
PAIRS = ("1-UNCAL", "1-CAL", "6-UNCAL", "6-CAL")
anisotropy = {}
for name in PAIRS:
    out = tortuosity_factor(volumes[name, 0.01], SKELETON, axes=(0, 1))
    in_plane = float(np.mean([out.tortuosity[0], out.tortuosity[1]]))
    anisotropy[name] = skeleton[name][0] / in_plane
    print(f"{name:8s} in the plane {out.tortuosity[0]:.2f}, {out.tortuosity[1]:.2f}   "
          f"through it {skeleton[name][0]:.2f}   anisotropy {anisotropy[name]:.2f}")  # fmt: skip
```

The NMC is nearly isotropic, 1.06 uncalendered and 1.21 calendered; the graphite is twice
as tortuous through the electrode as along it, 2.01 and 2.43: its flakes lie in the plane,
and calendering lays them flatter, as the paper concludes from its covariances and
factors (p. A3410, p. A3424). The factor through the electrode is the one that the ions
cross; a law of the porosity alone, isotropic, cannot hold both directions of the
graphite.

## 6. Bruggeman's relation

Bruggeman's relation for insulating spheres, τ = ε^−1/2 (p = 1.5 in D_eff = ε^p D0), and
its generalization with a prefactor γ, τ = γ ε^(1−α) (Archie's law, the paper's eq. 3),
fitted for each material to the seven factors through its electrodes, by least squares on
their logarithms (`bruggeman_fit`):

```python
laws = {}
for material in ("NMC", "graphite"):
    names = [n for n in NAMES if be.material(n) == material]
    for label, values in (("pores and binder", [skeleton[n] for n in names]),
                          ("pores, ω 0.01", [pores[n, 0.01] for n in names]),
                          ("pores, ω 0.99", [pores[n, 0.99] for n in names])):  # fmt: skip
        tau, eps = np.array(values).T
        fit = bruggeman_fit(eps, tau)
        alone = bruggeman_fit(eps, tau, prefactor=False)
        laws[material, label] = fit
        print(f"{material:8s} {label:16s} τ = {fit['gamma']:.2f} ε^{1 - fit['alpha']:+.2f} "
              f"(rms {fit['rms']:.1%});  γ = 1: p = {alone['alpha']:.2f} "
              f"(rms {alone['rms']:.1%})")  # fmt: skip

fig = Figure(figsize=(10.0, 4.0), layout="constrained")
left, right = fig.subplots(1, 2)
d = np.array([0.0, *DIFFUSIVITIES, 1.0])
for name, colour in zip(CASES, ("C0", "C2"), strict=True):
    left.plot(d, conducting[name], "o-", color=colour, label=f"{name}, computed")
    left.axhspan(*be.ELECTRODES[name]["measured"], color=colour, alpha=0.3, lw=0,
                 label=f"{name}, measured")  # fmt: skip
left.set(xlabel="diffusivity of the carbon and binder / that of the electrolyte",
         ylabel="τ of the pores", title="the carbon and binder of ω 0.99 conducting")  # fmt: skip
left.legend(fontsize=7)
for material, marker in (("NMC", "o"), ("graphite", "s")):
    names = [n for n in NAMES if be.material(n) == material]
    for label, colour in (("pores and binder", "C0"), ("pores, ω 0.99", "C3")):
        values = [skeleton[n] if colour == "C0" else pores[n, 0.99] for n in names]
        tau, eps = np.array(values).T
        right.plot(eps, tau, marker, color=colour, mfc="white", label=f"{material}, {label}")
        line = np.linspace(eps.min(), eps.max(), 20)
        fit = laws[material, label]
        right.plot(line, fit["gamma"] * line ** (1.0 - fit["alpha"]), color=colour, lw=1)
line = np.linspace(0.3, 0.62, 20)
right.plot(line, line**-0.5, "k:", lw=1, label="Bruggeman, τ = ε^-1/2")
right.set(xlabel="porosity ε", ylabel="τ through the electrode", title="the laws fitted")
right.legend(fontsize=7)
fig.savefig("electrodes_binder.png", dpi=110)
```

| Fitted to | NMC: τ = γ ε^(1−α) | NMC: p (γ = 1) | graphite: τ = γ ε^(1−α) | graphite: p (γ = 1) |
|---|---|---|---|---|
| the pores and the carbon and binder | 0.81 ε^−1.13 (2.7 %) | 1.80 (4.2 %) | 1.56 ε^−1.29 (7.3 %) | 2.89 (10.3 %) |
| the pores, ω 0.01 | 0.71 ε^−1.28 (4.1 %) | 1.92 (7.6 %) | 1.53 ε^−1.31 (7.5 %) | 2.79 (10.7 %) |
| the pores, ω 0.99 | 0.75 ε^−1.38 (3.1 %) | 2.08 (5.9 %) | 1.38 ε^−1.51 (7.5 %) | 2.88 (9.3 %) |

(in brackets, the root mean square of the relative misfit). The exponents of the images,
1.8 to 2.1 for the NMC and 2.8 to 2.9 for the graphite, are far above Bruggeman's 1.5: at
the porosity of 1-CAL (0.353) his relation gives 1.68, against 2.79–3.30 computed; at that
of 6-CAL (0.348), 1.70 against 5.97–6.66. The macro-homogeneous model of the paper, fitted
to discharges, found p ≈ 2–2.3 for 1-CAL and 3.0 to 3.3 for the calendered graphites
5-CAL and 7-CAL (p. A3420). The graphite does not lie on one curve of its porosity: a law
of ε alone misses it by 7 to 11 %, against 3 to 8 % for the NMC.

![the tortuosity factor of a positive and a negative electrode against the diffusivity given to their carbon and binder, and the through-plane tortuosity factors of the fourteen electrodes against their porosity with the laws fitted to them](_static/cases/electrodes_binder.png)

## 7. The resolution and the size of the volumes

Two things the volumes cannot settle by themselves: whether their voxels are fine enough,
and whether they are large enough. The paper took the representative volume of the
tortuosity factor to be 50 µm for the NMC and 30 µm for the graphite (p. A3407), its
volumes 100 and 32 µm. For 1-CAL and 6-CAL, the pores and the carbon and binder coarsened
twice and four times (the phase most frequent in each block of 2³ or 4³ voxels) give an
order of convergence and Roache's grid convergence index (`grid_convergence`); the pores
with the carbon and binder of ω 0.99, coarsened twice and cut into octants, show what the
carbon and binder and the size add:

```python
def coarsened(image, factor=2):
    """The image on voxels ``factor`` times as large: the phase most frequent in each block
    (a tie goes to the lower label, the pores first)."""
    n = [s // factor for s in image.shape]
    data = image.data[: n[0] * factor, : n[1] * factor, : n[2] * factor]
    blocks = data.reshape(n[0], factor, n[1], factor, n[2], factor)
    counts = np.stack([(blocks == p).sum(axis=(1, 3, 5)) for p in (PORE, ACTIVE, CBD)])
    return VoxelImage(np.argmax(counts, axis=0).astype(np.uint8),
                      spacing=tuple(factor * h for h in image.spacing))  # fmt: skip


def octants(image):
    """The eight blocks of an image cut in two along each axis."""
    half = [n // 2 for n in image.shape]
    return [image.crop([i * half[0], j * half[1], k * half[2]],
                       [(i + 1) * half[0], (j + 1) * half[1], (k + 1) * half[2]])
            for i in (0, 1) for j in (0, 1) for k in (0, 1)]  # fmt: skip


resolution, size = {}, {}
for name in CASES:
    image = volumes[name, 0.99]
    values = [skeleton[name][0]] + [through_plane(coarsened(volumes[name, 0.01], f), SKELETON)[0]
                                    for f in (2, 4)]  # fmt: skip
    h = image.spacing[0]
    resolution[name] = grid_convergence([h, 2 * h, 4 * h], values)
    binder = through_plane(coarsened(image), PORES)[0]
    blocks = np.array([through_plane(block, PORES)[0] for block in octants(image)])
    crossed = blocks[np.isfinite(blocks)]  # the octants whose pores join their two faces
    size[name] = crossed.std(ddof=1) / np.sqrt(len(crossed))
    print(f"{name}: pores and binder at {h:.3f}, {2 * h:.3f}, {4 * h:.3f} µm: "
          + ", ".join(f"{v:.2f}" for v in values)
          + f" (order {resolution[name]['order']:.2f}, GCI {resolution[name]['gci']:.1%});  "
          f"pores (ω 0.99) at {2 * h:.3f} µm {binder:.2f} for {pores[name, 0.99][0]:.2f};  "
          f"{len(crossed)} octants crossed, {crossed.min():.2f} to {crossed.max():.2f} "
          f"(mean {crossed.mean():.2f})")  # fmt: skip
```

The factor of 1-CAL converges at an order of 1.40 (1.87, 2.01 and 2.40 on voxels of 0.4,
0.8 and 1.6 µm), with an index of 6.0 %; that of 6-CAL, whose flakes and pores are a few
voxels thick, converges at 1.24 from further (4.73, 5.66 and 7.88), with an index of
18.1 %: a tomography on finer voxels might find the graphite less tortuous, by as much as
the index. Coarsened
twice, the pores with the carbon and binder lose tortuosity instead (3.09 for 3.30, 6.42
for 6.66): the carbon and binder, a voxel or two thick, is drawn at the limit of the
finest voxels already. The octants of 1-CAL, 50 µm wide, scatter from 3.10 to 3.71 about
a mean of 3.34, near the factor of the whole; those of 6-CAL, 16 µm wide, from 5.93 to 9.24
about 7.38, above the whole's 6.66: the graphite needs its whole volume, as the paper's 30
µm say.

## 8. The comparison, electrode by electrode

In the terms of V&V 20 (`compare`, [verification and validation](verification.md)): S is
the factor of the pores with the carbon and binder impermeable, the middle of the two
morphologies; its input uncertainty comes from the morphology (uniform between the two:
the half-range over √3) and from the porosity of the segmentation, within 0.01 (the
slope of the law of section 6; the paper's estimate of the error of a segmentation,
p. A3419); its numerical uncertainty from the resolution (the index of section 7, read as
two standard uncertainties) and the size (the scatter of the octants over √8), both
relative and taken from the electrode of its material in section 7; D is the middle of
the measured range, u_D its half-width:

```python
comparisons = {}
for name in NAMES:
    row = be.ELECTRODES[name]
    if row["measured"] is None:
        continue
    material = be.material(name)
    case = "1-CAL" if material == "NMC" else "6-CAL"
    film, fingers = pores[name, 0.01][0], pores[name, 0.99][0]
    simulated = 0.5 * (film + fingers)
    # the morphology of the binder, uniform between its two extremes; the porosity of the
    # segmentation, within 0.01 (the slope of the law of section 6)
    fit = laws[material, "pores, ω 0.99"]
    eps = pores[name, 0.99][1]
    slope = (1.0 - fit["alpha"]) * simulated / eps
    spread = (fingers - film) / 2.0 / np.sqrt(3.0)
    u_input = input_uncertainty({"omega": 1.0, "porosity": slope},
                                {"omega": spread, "porosity": 0.01})  # fmt: skip
    # the resolution (the index of the skeleton of the case of its material) and the size
    # (the octants of that case, relative)
    gci = resolution[case]["gci"]
    u_num = np.hypot(numerical_uncertainty(gci, simulated),
                     size[case] / pores[case, 0.99][0] * simulated)  # fmt: skip
    measured = np.mean(row["measured"])
    comparisons[name] = compare(simulated, measured, numerical=u_num, inputs=u_input,
                                data=np.ptp(row["measured"]) / 2)  # fmt: skip
    out = comparisons[name]
    low, high = out.interval(2.0)
    print(f"{name:8s} S {simulated:.2f}  D {measured:.2f}  E {out.error:+.2f}  u_num {u_num:.2f}  "
          f"u_input {u_input:.2f}  u_D {out.data:.2f}  E ± 2 u_val [{low:+.2f}, {high:+.2f}]"
          + ("" if out.consistent() else "  apart") + ("  (" + ", ".join(row["notes"]) + ")"
          if {"c", "d"} & set(row["notes"]) else ""))  # fmt: skip
```

| Electrode | S | D | E = S − D | E ± 2 u_val | |
|---|---|---|---|---|---|
| 1-UNCAL | 1.98 | 2.17 | −0.19 | −0.51 to +0.14 | |
| 1-CAL | 3.04 | 2.99 | +0.05 | −0.41 to +0.51 | |
| 3-UNCAL | 1.96 | 2.31 | −0.35 | −0.62 to −0.08 | apart |
| 3-CAL | 2.76 | 3.76 | −1.00 | −1.42 to −0.58 | apart |
| 4-CAL | 3.44 | 2.54 | +0.90 | +0.46 to +1.34 | apart |
| 5-UNCAL | 4.18 | 6.31 | −2.13 | −3.10 to −1.16 | apart |
| 5-CAL | 5.94 | 5.47 | +0.47 | −0.94 to +1.87 | cracked |
| 6-UNCAL | 3.74 | 6.63 | −2.89 | −3.75 to −2.02 | apart |
| 6-CAL | 6.31 | 8.05 | −1.74 | −3.28 to −0.20 | apart |
| 7-UNCAL | 3.63 | 5.96 | −2.33 | −3.17 to −1.48 | apart |
| 7-CAL | 5.28 | 5.92 | −0.64 | −1.91 to +0.62 | |
| 8-CAL | 6.22 | 4.15 | +2.07 | +0.59 to +3.55 | apart, less reliable |

The model and the measurements cannot be told apart for 1-UNCAL, 1-CAL and 7-CAL, nor for
5-CAL, whose measurement the paper doubts. They differ for the eight others: the model is
the less tortuous for 3-UNCAL, 3-CAL and 6-CAL, by 0.35 to 1.74, and for the three
uncalendered graphites by 2.13 to 2.89, a third or more of their measured factors; it is
the more tortuous for the thin 4-CAL, by 0.90, and for 8-CAL, whose measurement the paper
doubts. For the graphite the resolution, an index of 18 %, dominates the uncertainty of
the validation (u_num 0.40 to 0.69); for the NMC the morphology of the carbon and binder
and the porosity of the segmentation do (u_input 0.09 to 0.19, u_num 0.07 to 0.13); the
half-widths of the measured ranges, 0.07 to 0.10, are the smallest part.

## 9. What the comparison establishes, and what it does not

* **The code.** On the paper's own images, the tortuosity factors of morphoGen are those
  of TauFactor within the rounding of the published table, 0.25 %, for factors of 1.4 to
  4.9 on volumes of 16 million voxels: the same discrete problem, solved twice. This
  verifies the code and the reading of the volumes, whose orientation it settles; the
  finite elements of the paper, another discretization of the same voxels, spread by up to
  a third around both.
* **The carbon and binder.** The images do not contain it: it is a model, generated in
  the pores, and the main input of the comparison. Impermeable, it multiplies the factor
  of the tomography by 1.11 to 1.86 — the corrective factors that the paper found on the
  same volumes — and its morphology moves the factor by another 6 to 21 %. A carbon and
  binder that lets the ions through lowers every factor, and widens the gaps where the
  model is already the less tortuous.
* **The measurements.** With the carbon and binder impermeable, the factors of the images
  agree with the measurements of 1-UNCAL, 1-CAL and 7-CAL within the uncertainties of the
  validation, and miss the eight others both ways: the uncalendered graphites are measured
  1.5 to 1.8 times as tortuous as computed, and the thinnest electrode, 4-CAL, a quarter
  less. No one choice of the carbon and binder closes these gaps together.
* **What it does not establish** is the cause of the gaps. The comparison cannot separate
  the resolution of the images (an index of 18 % for the graphite, section 7), the wetting
  of the electrodes by the blocking electrolyte (which the paper raises for the thick ones,
  p. A3423), the heterogeneity of a coating over the 4 cm² of a measurement, which a volume
  of 32 to 100 µm does not sample (p. A3405), the porosity with which each measured
  conductivity was turned into a factor (measured, not given in the paper), and the
  transmission line that reads the impedance.
* **What it gives a user.** On a tomography of an electrode like these, the factor of
  the pores and the carbon and binder together is computed to the accuracy of the voxels;
  the factor of the pores is that times 1.2 to 1.9 for such NMC and 1.1 to 1.4 for such
  graphite, more when calendered; and the measurements of the paper say that the
  uncalendered graphites can be more tortuous still, by a margin that the images do not
  explain. Bruggeman's p = 1.5 describes none of these electrodes: their exponents are 1.8
  to 2.1 (NMC) and 2.8 to 2.9 (graphite).

## References

* F. L. E. Usseglio-Viretta, A. Colclasure, A. N. Mistry, K. P. Y. Claver, F.
  Pouraghajan, D. P. Finegan, T. M. M. Heenan, D. Abraham, P. P. Mukherjee, D. Wheeler,
  P. Shearing, S. J. Cooper, K. Smith, Resolving the discrepancy in tortuosity factor
  estimation for Li-ion battery electrodes through micro-macro modeling and experiment,
  *Journal of The Electrochemical Society* 165 (2018) A3403–A3426,
  doi:10.1149/2.0731814jes (CC BY-NC-ND 4.0).
* Battery Microstructure Li-Ion Cathode and Anode Data Samples, U.S. Department of Energy
  (DOE)/National Laboratory of the Rockies (NLR, formerly NREL)/Alliance for Energy
  Innovation, <https://www.nlr.gov/transportation/battery-microstructure-library-data>;
  terms of use: <https://www.nlr.gov/disclaimer>.
* S. J. Cooper, A. Bertei, P. R. Shearing, J. A. Kilner, N. P. Brandon, TauFactor: an
  open-source application for calculating tortuosity factors from tomographic data,
  *SoftwareX* 5 (2016) 203–210.
* A. N. Mistry, K. Smith, P. P. Mukherjee, Secondary-phase stochastics in lithium-ion
  battery electrodes, *ACS Applied Materials & Interfaces* 10 (2018) 6317–6326.
* J. Landesfeind, J. Hattendorff, A. Ehrl, W. A. Wall, H. A. Gasteiger, Tortuosity
  determination of battery electrodes and separators by impedance spectroscopy, *Journal
  of The Electrochemical Society* 163 (2016) A1373–A1387.
* D. A. G. Bruggeman, Berechnung verschiedener physikalischer Konstanten von heterogenen
  Substanzen, *Annalen der Physik* 416 (1935) 636–664.
* E. A. MacMullin, G. A. Muccini, Characteristics of porous beds and structures, *AIChE
  Journal* 2 (1956) 393–403.
