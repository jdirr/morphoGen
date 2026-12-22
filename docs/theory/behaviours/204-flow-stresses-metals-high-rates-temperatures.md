# 204. Flow stresses of metals at high rates and temperatures (`homogenization.flow_stress`)

The von Mises plasticity of §31 hardens with the plastic strain and, by Norton's law, with
its rate. Impacts, ballistics, crashes, machining and fast forming ask for more: a yield
stress that is a function of the cumulated plastic strain $p$, of its rate $\dot p$ and of
the temperature $T$, the heat of the plastic work softening the metal where it is made. The
`flow_stress` of a material is such a law, a behaviour in closed form as those of §61: at a
material point, by finite elements and on the voxels of the FFT solver (§34), in small
strains and in finite strains, in the logarithmic strain space (§33); and the law of
Johnson and Cook is written for OpenRadioss.

**The laws.** Stresses are in the units of the elastic moduli, rates in the inverse of the
time of the loading path, temperatures in kelvins. Johnson and Cook (1983) multiply a
hardening, a rate factor and a softening by the temperature,

$$\sigma_y = (A + B p^n)\,(1 + C \ln \dot p^*)\,(1 - T^{*m}),\qquad \dot p^* = \frac{\dot p}{\dot p_0},\qquad T^* = \frac{T - T_r}{T_m - T_r},$$

the rate factor 1 below the reference rate $\dot p_0$ (where the logarithm would soften the
metal), the homologous temperature $T^*$ between the room temperature $T_r$ and the melting
point $T_m$ clipped to $[0, 1]$ (no softening without $m$). Zerilli and Armstrong (1987)
derive theirs from the thermal activation of the dislocations: the temperature and the
rate change the yield stress of the body-centred cubic metals, where the Peierls barrier
rules, and the hardening of the face-centred cubic ones, where the forest of dislocations
does,

$$\sigma_y^{\mathrm{bcc}} = C_0 + C_1\,e^{-C_3 T + C_4 T \ln \dot p^*} + C_5\,p^n,\qquad \sigma_y^{\mathrm{fcc}} = C_0 + C_2\,\sqrt p\;e^{-C_3 T + C_4 T \ln \dot p^*}.$$

Cowper and Symonds (1957) give the overstress of a viscous metal, $(A + B p^n)(1 + (\dot
p / D)^{1/q})$ ($D = 40.4$ /s and $q = 5$ for a mild steel); Ludwik's $A + B p^n$ (1909),
Swift's $K(\varepsilon_0 + p)^n$ (1952) and the saturating law of Hockett and Sherby,
$S - (S - A)\exp(-b p^m)$ (1975), harden without rate nor temperature.

**Heating.** The temperature of a point is its initial `temperature` (the room temperature
of the law of Johnson and Cook, 293.15 K for the others), plus the change of temperature
of the loading path, plus the heat of its plastic work. At the rates of impacts the heat
has no time to leave the point where it is made: a share $\beta$ of the plastic work turns
into heat (Taylor and Quinney 1934, $\beta = 0.9$ by default), which heats the point by

$$dT = \frac{\beta}{\rho c}\,\sigma_y\,dp,$$

$\rho c$ the heat capacity per unit volume (`heat_capacity`, 3.7 MPa/K for a steel); none
without it. This adiabatic heating is what softens a steel pulled at 1000 /s below the
same steel pulled as fast at a constant temperature, and what localizes the adiabatic
shear bands of impacts and machining.

**Integration.** The step is backward Euler, the return radial (Wilkins 1964; Simo and
Taylor 1985): the elastic trial stress, of von Mises equivalent $\sigma_{tr}$, returns onto
the yield surface by the increment $\Delta p$, the root of the scalar equation

$$\sigma_{tr} - 3G\,\Delta p = \sigma_y\!\left(p_n + \Delta p,\ \frac{\Delta p}{\Delta t},\ T_n + \kappa\,(\sigma_{tr} - 3G\,\Delta p)\,\Delta p\right),\qquad \kappa = \frac{\beta}{\rho c},$$

the rate and the heating of the step those of its end, solved by Newton's method
safeguarded by bisection on $[0, \sigma_{tr}/3G]$; the elastic domain is that of the rate
zero (where the thermal part of the bcc law of Zerilli and Armstrong vanishes), and a path
without times is at the reference rate. The plastic strain grows by $\Delta p\,\mathbf n$,
$\mathbf n = \tfrac32\,\mathbf s_{tr}/\sigma_{tr}$, and the consistent tangent is symmetric,

$$\mathbb C_{ep} = K\,\mathbf I\otimes\mathbf I + 2G'\,\mathbb I_{\mathrm{dev}} - 4G^2\left(a - \frac{\Delta p}{\sigma_{tr}}\right)\mathbf n\otimes\mathbf n,\qquad G' = G\left(1 - \frac{3G\Delta p}{\sigma_{tr}}\right),$$

$a = \partial\Delta p/\partial\sigma_{tr} = (1 - \kappa\,\Delta p\,\sigma_{,T})/(3G + H)$ and
$H = \sigma_{,p} + \sigma_{,\dot p}/\Delta t + \kappa\,\sigma_{,T}\,(\sigma_{tr} - 6G\,\Delta p)$, of
the partial derivatives of the flow stress.

**Failure.** The failure of Johnson and Cook (1985) sums the damage $D = \sum \Delta p /
\varepsilon_f$ along the path, of the strain to failure

$$\varepsilon_f = \left(D_1 + D_2\,e^{D_3 \sigma^*}\right)(1 + D_4 \ln \dot p^*)(1 + D_5 T^*),\qquad \sigma^* = \frac{\sigma_m}{\sigma_{eq}},$$

at the triaxiality $\sigma^*$ of the end of the step, none below $-1/3$, where the voids
close (Bao and Wierzbicki 2005). The damage does not soften the point, which breaks when
$D$ reaches 1: it then keeps a `residual` share ($10^{-6}$) of its elastic stiffness about
its plastic strain and carries almost no stress, as an element deleted in explicit
dynamics (the damages of §83 and the micromorphic damage of §50, of the same
triaxialities, soften the solid before it breaks, and regularize it).

**Explicit dynamics.** OpenRadioss's LAW2 is the law of Johnson and Cook with the same
temperatures ($m$, $T_m$, $\rho c_p$, $T_r$), which `ExplicitMaterial` writes from a
`flow_stress` of that law. Radioss heats a point by all its internal energy, which the
plastic work makes up at large strains: the heat capacity is written divided by $\beta$, so
that both heat alike; a point starts at the room temperature. The other laws and the
failure of Johnson and Cook are not written (`failure_strain` deletes the elements at a
plastic strain).

**Checked.** A 4340 steel of Johnson and Cook pulled at 1000 /s in 150 steps: at each step
the stress is the flow stress of its plastic strain, plastic strain rate and temperature
within $10^{-9}$, the temperature rising by $\beta\int\sigma\,dp/\rho c$ (some 80 K at a
plastic strain of 0.29), its lateral stresses below $10^{-6}$ of the axial one; pulled
slowly it follows $A + B p^n$, and at a constant temperature the same curve times $1 + C
\ln \dot p^*$, above the heated bar. An iron of Zerilli and Armstrong heated by 200 K by
the path loses more than a fifth of its stress. The steel pulled and sheared breaks at the strains to
failure of the triaxialities 1/3 and 0, then carries less than 1 MPa. The tangents of the
six laws, with heating, failure and rate, agree with the differences of the stresses
within $2\cdot10^{-6}$ of the elastic stiffness. Stiff particles in a matrix of Johnson and
Cook pulled at 1000 /s by the FFT solver are stiffer than when pulled slowly by the rate
factor of the matrix, in small and finite strains.
