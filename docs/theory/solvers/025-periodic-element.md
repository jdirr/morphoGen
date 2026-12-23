# 25. The periodic element: macroscopic strains and stresses as unknowns

The periodic element adds the components of the macroscopic strain $E$ to the
unknowns of the problem; their reactions are $V\Sigma$, so that each component can be
prescribed either as a strain or as a stress. morphoGen solves such mixed loadings
(`Loading`: strain components where `controls` is true, stress components elsewhere)
by condensation. For a linear problem the averages of the dual field are affine in the
native components $x$ of the boundary condition (strains under KUBC and PBC, stresses
under SUBC) and in the change of temperature $\Delta T$:

$$\text{dual} = M\,x + r\,\Delta T,$$

where the columns of $M$ (the apparent stiffness, or compliance under SUBC) are the
responses to unit native loadings and $r$ the response to a unit $\Delta T$ at zero $x$.
With $P$ the prescribed native components and $U$ the others, whose duals are
prescribed,

$$x_U = M_{UU}^{-1}\left(\text{dual}_U - M_{UP}\,x_P - r_U\,\Delta T\right),$$

and the field is the sum of the unit fields weighted by $x$ and $\Delta T$. Where void
separates parts of the sample, $M_{UU}$ is singular: the strains that nothing holds are zero,
and a prescribed stress that would work with them is not borne (§11). The unit
solutions are cached by the problem: after the six (three in conduction) solutions of
the apparent tensor, any loading costs no further solve. This is exact for linear
behaviours, keeps the linear systems and their solvers (algebraic multigrid, FFT)
unchanged, and gives the same solutions as the extra degrees of freedom. A uniaxial
stress $\Sigma_{11}$ gives back $E_1 = 1/S_{11}$ and the Poisson ratios of the compliance;
a heating at zero macroscopic stress gives the thermal expansion tensor. Nonlinear
behaviours need the extra degrees of freedom themselves: they are unknowns of the Newton
iterations of the loading paths (§31). The element of a mesh of any shape of one cell, with
the macroscopic components among its own degrees of freedom, couplings and hypotheses of
the plane, is that of §207.
