"""Properties in every direction: three materials against their closed forms.

1. A copper crystal of the library of materials: its Young's modulus along <100>, <110> and
   <111> (Nye 1957), its shear moduli between (C11 - C12) / 2 and C44, its negative
   Poisson's ratio for a stretch along [110] and the contraction along [1-10] (Baughman et
   al. 1998), the speeds of its plane waves along [100], [110], [111], its anisotropy, the
   combined figure of its moduli and the surface of its least Poisson's ratio for ParaView.
2. A unidirectional ply of carbon fibres T300 in epoxy (60 % of fibres, the composite
   cylinder assemblage of morphoGen): its Young's modulus against the angle from the
   fibres (transversely isotropic: S11 sin^4 t + S33 cos^4 t + (2 S13 + S44) sin^2 t cos^2 t)
   and its thermal expansion, a quadric negative along the fibres.
3. A poled piezoelectric ceramic (class 6mm, illustrative coefficients): its longitudinal
   coefficient d(t) = cos t ((d31 + d15) sin^2 t + d33 cos^2 t), positive along the poling
   axis and negative against it.

    python examples/directional_properties.py                    # figures in ./directional
    python examples/directional_properties.py docs/_static/directional --docs

The second form writes the two figures of the page docs/properties.md.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from morphogen.homogenization.directional import (
    ElasticTensor,
    ThirdOrderTensor,
    direction_label,
    directional_tensor,
)
from morphogen.homogenization.materials import Material
from morphogen.viz.export import save_figure
from morphogen.viz.figures import directional_figure


def copper(out: Path, docs: bool) -> None:
    print("1. Copper crystal (library, moduli in GPa)")
    cu = directional_tensor("copper_crystal", units="GPa")
    c11, c12, c44 = cu.stiffness[0, 0], cu.stiffness[0, 1], cu.stiffness[3, 3]
    s = cu.compliance
    s0 = s[0, 0] - s[0, 1] - 0.5 * s[3, 3]
    for name, share in (("100", 0.0), ("110", 0.25), ("111", 1.0 / 3.0)):
        exact = 1.0 / (s[0, 0] - 2.0 * s0 * share)
        print(f"   E[{name}] = {cu.young([int(d) for d in name]):.4f}, closed form {exact:.4f}")
    shear = cu.extremes("shear")
    print(f"   G from {shear.minimum:.4f} ((C11 - C12) / 2 = {(c11 - c12) / 2:.4f}) to "
          f"{shear.maximum:.4f} (C44 = {c44:.4f})")  # fmt: skip
    a = (c11 + 2.0 * c12) * (c11 - c12)
    baughman = (a - 2.0 * c11 * c44) / (a + 2.0 * c11 * c44)
    nu = cu.poisson([1, 1, 0], [1, -1, 0])
    print(f"   nu([110], [1-10]) = {nu:.4f}, closed form {baughman:.4f}: auxetic")
    poisson = cu.extremes("poisson")
    print(f"   least Poisson's ratio {poisson.minimum:.4f} along "
          f"{direction_label(poisson.min_direction)}, contraction along "
          f"{direction_label(poisson.min_second)}")  # fmt: skip
    # the waves: the density in g/cm^3 with the moduli in GPa gives km/s
    rho = 8.96
    waves = ElasticTensor(cu.stiffness, density=rho)
    closed = {"100": (c11, c44, c44), "110": ((c11 + c12 + 2 * c44) / 2, c44, (c11 - c12) / 2),
              "111": ((c11 + 2 * c12 + 4 * c44) / 3, (c11 - c12 + c44) / 3,
                      (c11 - c12 + c44) / 3)}  # fmt: skip
    for name, moduli in closed.items():
        v = waves.velocities([int(d) for d in name])
        exact = np.sqrt(np.array(moduli) / rho)
        print(f"   speeds along [{name}]: {np.round(v, 4)} km/s, closed forms {np.round(exact, 4)}")
    anisotropy = cu.anisotropy()
    index, zener = anisotropy["universal_anisotropy"], anisotropy["zener_ratio"]
    print(f"   universal anisotropy index {index:.4f}, Zener ratio {zener:.4f}, "
          f"E max / E min {anisotropy['young_ratio']:.4f}")  # fmt: skip
    units = {"stress": "GPa", "speed": "km/s"}
    if docs:
        fig = directional_figure(cu, ["young", "poisson"], planes=("xy", [1, 1, 0]), units=units)
        _keep(fig, out / "copper_moduli.png")
        fig = directional_figure(waves, ["velocity_p", "velocity_s2"], planes=("xy", [1, 1, 1]),
                                 units=units)  # fmt: skip
        _keep(fig, out / "copper_waves.png")
        return
    fig = directional_figure(cu, ["young", "linear_compressibility", "shear", "poisson"],
                             units=units, title="copper crystal")  # fmt: skip
    print(f"   figure: {save_figure(fig, out / 'copper_moduli.png')}")
    fig = directional_figure(waves, "velocity", units=units, title="copper crystal")
    print(f"   figure: {save_figure(fig, out / 'copper_waves.png')}")
    print(f"   surface: {cu.surface('poisson_min').save(out / 'copper_poisson_min.vtp')}")


def ply(out: Path) -> None:
    print("2. Unidirectional ply of carbon T300 in epoxy (60 % of fibres, along z)")
    spec = {"unidirectional": {"fibre": {"library": "carbon_t300"},
                               "matrix": {"library": "epoxy"}, "fibre_fraction": 0.6}}  # fmt: skip
    material = Material.from_config(spec, units="GPa")
    tensor = directional_tensor(material)
    s = tensor.compliance
    for degrees in (0, 15, 45, 90):
        t = math.radians(degrees)
        exact = 1.0 / (s[0, 0] * math.sin(t) ** 4 + s[2, 2] * math.cos(t) ** 4
                       + (2 * s[0, 2] + s[3, 3]) * math.sin(t) ** 2 * math.cos(t) ** 2)  # fmt: skip
        e = tensor.young([math.sin(t), 0.0, math.cos(t)])
        print(f"   E at {degrees:2d} degrees from the fibres: {e:.3f} GPa, closed form {exact:.3f}")
    expansion = directional_tensor(material, "expansion")
    ext = expansion.extremes()
    low, high = ext.minimum * 1e6, ext.maximum * 1e6
    print(f"   expansion from {low:.3f} ppm/K along {direction_label(ext.min_direction)} to "
          f"{high:.3f} ppm/K across")  # fmt: skip
    fig = directional_figure(expansion, label="1/K", title="expansion of the ply")
    print(f"   figure: {save_figure(fig, out / 'ply_expansion.png')}")


def ceramic(out: Path) -> None:
    print("3. Poled ceramic of class 6mm (illustrative coefficients, pC/N)")
    d31, d33, d15 = -170.0, 370.0, 580.0
    d = np.zeros((3, 6))
    d[2, 0], d[2, 1], d[2, 2], d[0, 4], d[1, 3] = d31, d31, d33, d15, d15
    tensor = ThirdOrderTensor(d)
    for degrees in (0, 30, 60, 120):
        t = math.radians(degrees)
        exact = math.cos(t) * ((d31 + d15) * math.sin(t) ** 2 + d33 * math.cos(t) ** 2)
        value = tensor.longitudinal([math.sin(t), 0.0, math.cos(t)])
        print(f"   d at {degrees:3d} degrees from the poling axis: {value:8.3f}, closed form "
              f"{exact:8.3f}")  # fmt: skip
    ext = tensor.extremes()
    print(f"   largest {ext.maximum:.3f} along {direction_label(ext.max_direction)}; least "
          f"{ext.minimum:.3f}")  # fmt: skip
    fig = directional_figure(tensor, ["longitudinal", "transverse"], planes=("zx",),
                             units={"tensor": "pC/N"})  # fmt: skip
    print(f"   figure: {save_figure(fig, out / 'ceramic_piezoelectric.png')}")


def _keep(fig, path: Path) -> None:
    """A figure of the documentation, reduced to a palette of 96 colours."""
    from PIL import Image

    save_figure(fig, path, dpi=110)
    picture = Image.open(path).convert("RGB")
    picture = picture.quantize(96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    picture.save(path, optimize=True)
    print(f"   figure: {path} ({path.stat().st_size // 1024} kB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", nargs="?", default="directional", help="the folder of the files")
    parser.add_argument("--docs", action="store_true", help="the figures of docs/properties.md")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    copper(out, args.docs)
    if not args.docs:
        ply(out)
        ceramic(out)


if __name__ == "__main__":
    main()
