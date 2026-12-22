# 81. Friction of interfaces and of the lips of cracks (`fracture.cohesive`, `fracture.mixed`)

*Law* (Alfano & Sacco 2006). A point of an interface of damage `d` (§46) is a share `1 - d`
of sound interface, which carries the traction of its law, and a share `d` of broken
interface, whose lips touch where the normal separation is negative and rub. The broken
share is pressed by `p = K <-δ_n>` (the penalty), sticks elastically, `τ = K_t (δ_s - δ_s^p)`,
within Coulomb's cone `|τ| <= μ p`, and slides beyond it by a slip `δ_s^p` along `τ` (a
non-associated flow: sliding opens nothing). The slip is integrated by a radial return over
each step, from the slip at its start: `τ_trial = K_t (δ_s - δ_s^p)`, then `τ = τ_trial` if
`|τ_trial| <= μ p`, else `τ = μ p τ_trial / |τ_trial|` and `δ_s^p = δ_s - τ / K_t`. The shear
traction of the point is `(1 - d) K δ_s + d τ`, its normal traction that of §46 (`K δ_n` in
compression, whatever the damage): the sound law alone while the interface is intact,
Coulomb's `μ p` once it is broken, a mixture in between. The three laws take the
coefficient `μ` (`friction`): the bilinear law (`K_t = K`), the exponential law (`d = 1 -
exp(-κ/δ_c)`, `K_t` its penalty in compression) and the contact of the lips of a crack
(`Contact`: `d = 1`, `K_t` the `tangential` stiffness, by default that of the penalty). Lips
apart carry nothing and forget their slip. Each point keeps, with the history of its law,
its slip (two components in its frame, which turns with the interface in finite strains:
the law is frame-indifferent as in §46) and the energy that friction dissipated there per
unit area, `∫ d τ · dδ_s^p`; summed over the interfaces, it is the part `"friction"` of
their work. The tangent of the radial return is not symmetric where the lips slide
(`∂τ/∂δ_n = -μ K τ/|τ|`: the matrix is solved as it is, by its LU factors).

*Steps.* Lips that touch without pressing carry no friction, and their first tangent has
no stiffness along them: from a state at rest, Newton's method first opens or slides them
freely, and comes back from the slip to the stick in tens of iterations (24 for lips that
a compression and a shear grown together hold). The first tangent of each step is
therefore that of a predictor in which the lips that touched at its start (a normal
separation of 0 or less: every lip at rest) stay closed and stick; the forces remain those
of the law. Lips that stick then take two iterations a step, lips that slide three or
four. The prescribed displacements and the forces of the solver may be functions of the
load factor: a pressure applied, then held while a shear grows.

*Checks.* At a point: the stick, the slip along the trial traction, the lips apart; a
cycle of amplitude `D` at a constant pressure dissipates `4 μ p (D - μ p / K_t)` (to 1e-12);
a cohesive point sheared under a pressure carries `(1 - d) K δ_s + d min(K δ_s, μ p)`, and
`μ p` once broken. Two blocks pressed, then sheared by their upper face: no tangential
force while they are pressed; they stick, then slide at `T / N = μ` (0.4000 for 0.4 in small
strains, with 4- and 10-node elements; 0.3955 in finite strains, where the frame of the
interface turns with the blocks by 0.004 rad and the reactions are not along it); the
work of friction is `T` times the sliding (to 1e-3), and the works of the bulk and of the
interfaces add up to that of the grips (1e-6). A bilinear interface sheared under a
pressure breaks, then keeps `μ N`; its work less that of friction is `G_IIc` times its area
(5 %, with the energy of the penalty); broken from the start (`history=1`), it slides at
`μ N` at once.

*Closed cracks.* A crack closed by a pressure `σ` and sheared by `τ` carries Coulomb's
traction `μ σ`, uniform along its lips while they all slide the same way: it slides as a
crack under the shear `τ - μ σ`, and not at all when `μ σ > τ`. A crack of half-length `a` in
a plate in plane strain (12 `a` wide, four linear elements along `a`): the slip at its
centre is 0.6255 of that of frictionless lips for `τ = 8`, `σ = 10`, `μ = 0.3` (0.625); with
10-node elements it is 0.984 of the `4 (1 - ν²) (τ - μ σ) a / E` of the infinite plane, and
with `μ = 0.9` the lips move by the elastic stick `τ / K_t` alone.

*Stress intensity factors of lips that rub.* The interaction integral of §48 subtracts the
work of the tractions of the lips in the auxiliary fields, `∫ t · (∇u' θ) dS`, which now
has the shear of the lips, and the G-θ integral their work in the actual field, `-∫ t ·
(∇[u] θ) dS` with the jump `[u]` of the displacement (its gradient along each face). Two
points of numerics decide their accuracy. The auxiliary gradient is singular at the front,
as `r^(-1/2)`: each face of the lips is integrated at 5 x 5 points graded towards its
corner nearest the front, then towards the next (`s = v²`, `t = w²` in the triangle
collapsed on that corner: the integrand is smooth whether the face touches the front by a
corner or an edge), with the tractions of the linear field through those of its three
points. And lips whose nodes of the front are shared cannot press on each other there:
the separation of a shared node is zero, the pressure of the penalty and Coulomb's limit
with it, so that the friction of the last half element is lost and the tractions carried
by the nodes of the front instead. For lips that a compression holds stuck, which carry
the stress of the uncracked plate and should have no factor, the interaction integral
kept 19 % of the `K_II` of the shear alone on elements of 1 and 15 % on elements of 0.5 (an
edge crack of 4.5 in a plate of 16 x 32): an error in `sqrt(h)`. With friction, the faces of
the crack surface ahead of the front that touch it (the ligament: one row) are therefore
opened too and bonded by the same penalty, in tension as in compression (the points of a
`Contact` whose history is negative): the nodes of the front are split, and the lips rub
up to it. The same plate, elements of 0.5, a compression and a shear of 1: `K_II` of 0.587
and 0.173 of that of the shear alone for `μ = 0.4` and 0.8 (0.6, 0.2), `G` of 0.359 and 0.0391
of it (0.36, 0.04), and for `μ = 1.5` lips that stick in two iterations a step with -3 % of
`K_II` and 0.2 % of `G`. `K_I` is zero when the lips press on each other at all their points
within an element of the front.
