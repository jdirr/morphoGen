The stiffness of a porous architecture for any solid from one computation
(`morphogen.homogenization.change_solid`): exact in the plane, also for cells of several solids, and
for the whole stiffness of prismatic cells (`prism_stiffness`). In space, `any_solid` solves an image
for two Poisson's ratios and gives the stiffness for every other, with an estimate that is a bound
from below and one from above, within 1 % of each other between the two ([theory
notes](../docs/theory.md) §509).
