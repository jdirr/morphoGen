# 130. Periodic plates: their thermal and hygral buckling (`homogenization.plate_buckling`)

**The loading.** A change of temperature $\Delta T$, or of the content $\Delta c$ of an
absorbed species, strains each phase by its eigenstrain $\varepsilon^* = \alpha\,\Delta T$
($\beta\,\Delta c$, its swelling). Held flat — its generalized strains $e$ zero —, the cell
of the plate takes the periodic displacement $u_T$ of $K u_T = \int B^T D \varepsilon^*$
(its faces free: it thickens), the stress $\sigma_T = D(\varepsilon(u_T) -
\varepsilon^*)$ and the resultants $R = -\tfrac1A U^T\!\int B^T D\varepsilon^*$ (Levin's
relation of §122: `thermal_resultants`, `swelling_resultants`). Under the resultants
$\Sigma$ its generalized strains are $e = K^{-1}(\Sigma - R)$ and its stress $\sigma^0 =
\sum_j s_j e_j + \sigma_T$. Held in its plane — between edges that do not move —, its
membrane strains are zero and its membrane forces are the reactions, $N = R_N - B D^{-1}
R_M$ where its curvatures are free ($R_N$ for a symmetric plate); held flat, the six;
`held` names the components of $e$ held at zero by their resultants, the resultants given
on the others. The prestress carries both the membrane forces of the held plate and the
stresses that the mismatch of the expansions of its phases leaves within its cell, free
or held; its initial-stress matrix (§128) is that of $\sigma^0 = D(\varepsilon(u) -
\varepsilon^*)$, and the load factors multiply the whole loading: under $\Delta T$ alone,
$\lambda\,\Delta T$ is the critical change of temperature (Thornton 1993).

**The laminate and the homogenized plate.** In a laminate of homogeneous layers, the
prestress of a layer is $Q(e + z\kappa - \varepsilon^*_p)$, $\varepsilon^*_p$ its
eigenstrain in its plane, turned with it (the plane stress leaves it as it is), and its
resultants held flat are $R = -\sum\int Q\varepsilon^*_p\,(1, z)\,dz$
(`laminate_buckling`). The homogenized plate takes the membrane forces of its generalized
strains, which alone load its deflection (`homogenized_buckling`). Simply supported on a
rectangle $a \times b$ and held in its plane, an isotropic plate buckles first at
$(\pi/a, \pi/b)$, at Kirchhoff's critical change $\Delta T_c = \pi^2 h^2 (1/a^2 +
1/b^2)/(12(1 + \nu)\alpha)$: the global buckling of its homogenized plate at that wave
vector.

**The interface.** The tool *Plate buckling and strength*, under *local buckling of the plate*: the
plate free (under the membrane forces), held in its plane or held flat, and the changes of
temperature and of content with the thermal expansions and the swellings of its phases;
its load factors and the membrane forces that it takes. In `homogenize`, the runs and the
RVE studies, `homogenization.buckling` takes `temperature`, `content` and `held` (the
forces then zero unless given).

**Checked** (`tests/test_plate_buckling.py`). A homogeneous plate held in its plane and
heated: the factors of its cell and of its laminate those of the equibiaxial compression
$-E\alpha h\Delta T/(1 - \nu)$ (to $10^{-7}$ and $10^{-9}$: the same stress by two paths),
the reactions of its cell that compression and its strains zero; held flat, the same; its
swelling, the same as its expansion; free, nothing loads it (refused). Its square simply
supported: Kirchhoff's critical change to $10^{-10}$ through the homogenized plate, the
laminate's below it by the shear and the rotations of the sections, $(kh)^2(1/(5(1-\nu)) +
1/12)$, within 5 × 10⁻⁵. A sandwich (faces 1,000 times stiffer than its core, the core
expanding twice as much) held and heated: the wrinkling of its faces the laminate's within
1 %, its membrane forces $-\sum Q\alpha t$ within $10^{-6}$. A bimetal (a layer that
expands on one that does not) held in its plane, its curvature free, or held flat: its
reactions those of its stiffness to $10^{-9}$, the factors of its cell its laminate's
within 2.5 × 10⁻³ from a twentieth of the way to X to X, those of its homogenized plate
within $10^{-3}$ at $kh = 0.08$ and 2 % at 0.4. Free, a bimetal is loaded by its own
stresses alone, balanced across its thickness: no global buckling, and the surface modes
of its compressed layer, at strains of order one, bound nothing physical (they follow the
mesh). `plate_buckling` measures the largest elastic strain of the cell under its loading
(`PlateBuckling.strain`, the norm of $\varepsilon(u) - \varepsilon^*$ at the Gauss points,
per unit load factor), flags the factors that strain it beyond the small strains of the
linear buckling (`small()`, above `SMALL_STRAIN` = 0.1) and warns when its lowest factor
does: those of the free bimetal (its expansion $10^{-3}$ per kelvin) at about 1,180 K strain
it by one; held in its plane, its global buckling at the long waves by $1.4 \times
10^{-3}$, its modes at X by a third. The tool *Plate buckling and strength* notes the factors beyond
them under its table. Plies of carbon and epoxy turned about $z$ (their expansion along the fibres a
fiftieth of that across): the factors of the unturned ply along the turned direction to
$10^{-9}$ (the expansion turned with the stiffness), its swelling the same. A run of the
sandwich over foam of §128 held and heated by 1 K: its local minimum the laminate's at the
same wave vectors within 1 %. The tool *Plate buckling and strength*: skins of aluminium over a
laminate of aluminium and steel held in its plane and heated by 100 K, the factors and the
membrane forces those of its cell (`tests/test_gui_tools_mechanics.py`).
