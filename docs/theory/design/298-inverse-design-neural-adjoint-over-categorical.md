# 298. Inverse design by a neural adjoint over categorical and continuous variables (`design.adjoint`)

Lin et al. (2026) design patchy tiles that assemble into prescribed superlattices by
inverting a neural network rather than the simulations: the *neural adjoint* of Ren, Padilla
& Malof (2020), extended to designs that mix discrete and continuous variables. A network
`f̂` learns the map `f(x) = y` from designs `x` to the descriptors `y` of what they produce,
on a dataset of simulations; a target `y*` is then met by descending the gradients of the
network with respect to its inputs, from many starts at once, without simulating again
(eq. 1, `f̂(x*) ≈ y*`).

**Designs.** `DesignSpace` holds categorical variables of `c` categories (a bit has two) and
continuous variables within bounds. The network sees a bit as the probability of its
category 1, a variable of more categories as the probabilities of all of them, and the
continuous values.

**Surrogate.** A perceptron of hidden layers of `relu` (He's initialization) or `tanh`
(Glorot's), with a linear output, its gradients written out with respect to the weights
(training) and to the inputs (the adjoint). It has no batch normalization (Lin et al. put
one after each activation): at inference that is an affine map that the next layer absorbs,
and the shallow, wide networks used here converge without it. The descriptors are scaled to
`[0, 1]` per component by the least and greatest values of the training set, and the loss
is their mean square error. Training uses:
- Adam (Kingma & Ba 2015) on shuffled mini-batches, with an `L2` penalty of the weights;
- the rate halved after 5 epochs without a better validation loss, and the weights of the
  best epoch kept, the training stopping after 25 epochs without one;
- the symmetries of the designs, which add their images with the same descriptors
  (`CyclicBlocks`: the four quarter turns of a square tile, whose edges listed clockwise
  are shifted cyclically, as Lin et al. augmented their data).

On one core, in float32, a surrogate of 175,774 weights (13 inputs, three layers of 256, 158
outputs) trains on 26,700 designs at 0.52 s per epoch, and one of 613,534 weights (layers of
512) at 1.7 s per epoch.

**Relaxation.** Each categorical variable has logits `l_j` (two for a bit), drawn from
`N(0, 1)`. At step `t` the relaxed categories are the Gumbel-softmax (Jang, Gu & Poole 2017;
Maddison, Mnih & Teh 2017; eq. 2 of Lin et al.):

$$s_j = \frac{\exp\big((l_j + g_j)/\tau_t\big)}{\sum_k \exp\big((l_k + g_k)/\tau_t\big)},\qquad
g_j \sim \mathrm{Gumbel}(0, 1),\qquad \tau_t = \tau_1\,(\tau_0/\tau_1)^{1 - t/(T-1)}.$$

The noise is fresh at every step, and `τ` falls geometrically from `τ₀ = 10` to `τ₁ = 1`. The
argmax of `s` is a sample of the categories with probabilities `softmax(l)` (the Gumbel-max
trick), and `s` tends to that one-hot sample as `τ` falls. The gradient reaches the logits
through the softmax: `∂L/∂l_j = s_j (∂L/∂s_j − Σ_k s_k ∂L/∂s_k)/τ`.

**Search.** The loss of a start is (eqs. 3–4, the squared norm divided by the number `d` of
descriptors)

$$L = \frac{1}{d}\,\big\| y^* - \hat f(x_{soft}) \big\|^2
+ \lambda \sum_i \mathrm{ReLU}\big(|p_i - \mu_i| - R_i/2\big),$$

with `μ_i` and `R_i` the mean and range of the continuous variable `i` in the training set.
The penalty keeps the search where the surrogate was trained.
- Adam (rate 0.01, 500 steps) moves the logits and the continuous values, which are clamped
  to their bounds after each step. The continuous values start from rows of given designs
  (Lin et al. started from training designs) or uniformly within their bounds.
- A warm start (`warm`, none by default) begins some starts at the given designs of least
  surrogate loss instead, one design each: the logit of its category at 3, the others at 0,
  its continuous values as they are. Its noise-free design at the first step is that
  design.
- Each start yields the categories (argmax of the logits) of its iterate of least relaxed
  loss and of its last iterate. morphoGen adds a third candidate: the noise-free argmax design
  is evaluated at every step, and the best one it took is kept (`discrete=True`, one more
  evaluation of the network per step; `discrete=False` gives the candidates of Lin et al.).
- The continuous values may be rounded to the grid of the simulations (`grid`).
- Designs of one class (`equivalent`, e.g. the quarter turns of a tile) count once.
- The distinct candidates are ranked by `|y* − f̂(x)|²/d` of the discrete design, and the
  `top` are returned to be simulated: the surrogate errs, so its ranking is a shortlist.

**Checked** (`tests/test_design_adjoint.py`):
- **Gradients** of the network with respect to weights, biases and inputs (`relu` and `tanh`)
  agree with central finite differences to 1e-9.
- **Gumbel-softmax.** On 20,000 draws, the frequencies of the argmax are `softmax(l)` within
  0.015. The mean of the largest component grows as `τ` falls from 3 to 0.01 and exceeds 0.99
  at 0.01, where 95 % of the draws are one-hot to 0.01 (the rest are near ties of the noisy
  logits).
- **A design of known optimum.** Four bits, a variable of three categories and a value `p`
  on a grid of 0.1 (528 designs) map to descriptors that identify them. The surrogate
  (validation error below 2e-3) returns the design of the target first, exactly, from 200
  starts of 300 steps.
- **The warm start.** On the same design space, one step from five warm starts returns
  their five designs, ranked by the surrogate. With the target's value of `p` absent from
  the given designs, 25 warm starts of 50 return the target first.
- **The bound penalty.** A surrogate trained on `p ∈ [0.3, 0.7]` and asked for descriptors
  of `p = 0.9`:
  - without the penalty, it extrapolates to `p > 0.8`;
  - with `λ = 10`, it stays below 0.72;
  - a target out of reach leaves `p` clamped at its bound.
- **Reproducibility.** Training and search are reproducible from their seeds, and a saved
  surrogate predicts the same. Across processors, only in float64. In float32 (the
  default) the BLAS kernels of each processor round the products differently, and the
  surrogate trained changes: on the test below, the best of 10 candidates costs 2.127 or
  2.151 with the Haswell or Sandybridge kernels of OpenBLAS. In float64 the weights agree
  to 17 digits under the Haswell, Sandybridge and Nehalem kernels, with or without fused
  multiply-add.
- **Against the genetic algorithm of `fit_rule`** (`examples/neural_adjoint_rules.py`).
  Rules of the plane (Moore neighbourhood: 18 bits of birth and survival, and the density of
  the initial noise in `[0.02, 0.98]`) are run for 15 steps on 48 × 48 cells from one noise.
  A surrogate of 36,358 weights (three layers of 128) learns their six descriptors from 20,000
  rules (half threshold rules with a few bits flipped, half uniform; 54 s of runs, 16 s of
  training, validation error 4.6e-3). It is inverted for the descriptors of four known
  rules, and the top 20 candidates are run for their true `descriptor_cost`. `fit_rule` runs
  354 rules a target (three seeds); "lookup" is the best rule of the 20,000 by its true cost:

  | target (density) | adjoint | candidates of Lin et al. | genetic algorithm (3 seeds) | lookup |
  |---|---|---|---|---|
  | B5678/S45678 (0.5) | 0.022 | 0.257 | 0.010, 0.047, 0.093 | 0.000 |
  | B3/S23 (0.35) | 0.048 | 0.237 | 0.002, 0.007, 0.025 | 0.004 |
  | B678/S2345678 (0.55) | 0.023 | 0.080 | 0.005, 0.013, 0.042 | 0.001 |
  | B45678/S5678 (0.6) | 0.052 | 0.551 | 0.068, 0.084, 0.096 | 0.000 |

  The adjoint matches the genetic algorithm (better than its median on two targets, worse
  on two). Its 20,000 runs serve every target, against 354 per target: it pays from about
  sixty targets, or when the dataset is already there. The best rule of the dataset by its
  true cost does better than both: here the dataset is dense where the targets lie, and the
  surrogate, whose error is 4.6e-3, ranks the candidates less well than the descriptors
  themselves.
  - The search itself falls short on the surrogate. Even with the noise-free candidate, it
    ends above the least surrogate loss of the dataset's own rules on three targets of four
    (1.5e-3 against 1.1e-4 for B5678/S45678). The candidates of Lin et al. (best relaxed and
    last iterate) are 3 to 10 times worse in true cost: with 18 bits, 500 steps of 0.01
    hardly lift the logits above the Gumbel noise at `τ = 1`. The warm start (below) ends
    at or below that loss.
  - Lin et al.'s design space was small and fully simulated (1043 tiles × 10 protrusion
    ratios, all 10,430 run), so their surrogate interpolates.
  - The test runs a smaller version: 3000 rules of 32 × 32 cells, a surrogate of two
    layers of 96 trained in float64, its top 20 candidates run. The best costs 0.133. That
    depends on the surrogate: 9 training seeds of 20 reach a cost below 0.15 (5 of 20
    among their top 10), the others stop between 0.15 and 2.7. Their candidates often sit
    at a bound of the density, where the surrogate extrapolates. At 0.02, sparse noise
    under a rule of birth from 3 neighbours or more does not grow: B345678/S0345678
    reaches a volume fraction of 0.03, where the surrogate predicts 0.52.
- **The warm start, on the rules of the test.** From random logits, the search ends above
  the least surrogate loss of the rules given: by a factor of 2.3 (median over 20 training
  seeds) with 3000 rules, 8 with 10,000. Of its top 10 candidates, 18 % sit at a bound of
  the density, many of them rules of birth from 0 or 1 neighbour at 0.98, where the
  surrogate extrapolates. Warm starts for half of the 400 starts, at the 200 rules of least
  surrogate loss, end at 0.6 times that loss, and 3 % of their top 10 at a bound. Their
  top 10 holds 8 % of rules given at their own density, 58 % of rules given at another
  density and 34 % of new rules, all within two bits of a rule given. Shares of 20
  training seeds (surrogates of two layers of 96 trained in float64, 400 starts of 300
  steps) whose top 10 candidates reach a cost below 0.15:

  | target (density), data | random starts | warm starts | 10 given rules of least surrogate loss |
  |---|---|---|---|
  | B5678/S45678 (0.5), 3000 rules | 25 % | 85 % | 100 % |
  | the same, another seed of the search | 15 % | 85 % | 100 % |
  | B5678/S45678 (0.5), 10,000 rules | 60 % | 100 % | 100 % |
  | B3/S23 (0.35), 3000 rules | 55 % | 95 % | 95 % |
  | B678/S2345678 (0.55), 3000 rules | 35 % | 95 % | 100 % |
  | B45678/S5678 (0.6), 3000 rules | 30 % | 30 % | 85 % |
  | B5678/S45678 (0.5), the 2176 of the 3000 rules more than 3 bits from it | 10 % | 15 % | 100 % |

  - The share hardly depends on the warm starts: a quarter, half or all of the starts, at
    a logit of 1, 2, 3 or 5, give 75 to 85 % on the first target.
  - Other changes to the search, on the first target, do not help. A learning rate of 0.05
    for the logits, or of 0.002 for the density: 15 to 25 %. A temperature falling from 3,
    or held at 1: 30 and 25 %. Greedy bit flips on the surrogate from each candidate: 40 %,
    at 0.6 times the least loss of the rules given, 11 % of the candidates at a bound of the
    density. The mean loss of an ensemble of 3 or 5 surrogates, which penalizes their
    disagreement: 30 and 20 % (85 % with the warm starts, 5 % without the rules near the
    target).
  - Ranking the candidates of the warm starts by the mean loss of five surrogates (four
    more training seeds), the search unchanged, gives 95 % on the first target, 100 % on
    B3/S23, on B678/S2345678 and with 10,000 rules, 75 % on B45678/S5678 and 15 % without
    the rules near the target. `invert` does not offer this ranking.
  - At the example's scale (20,000 rules, three layers of 128 trained in float64, training
    seeds 0 to 2, 1000 starts), the best of the top 20 costs, from random starts and with
    500 warm starts: 0.04 to 0.15 and 0.000 for B5678/S45678; 0.002 to 0.052 and 0.004 to
    0.012 for B3/S23; 0.013 to 0.028 and 0.000 to 0.006 for B678/S2345678; 0.03 to 1.45
    and 0.000 to 0.025 for B45678/S5678. The lookup of the data by true cost gives 0.000,
    0.004, 0.001 and 0.000.
  - Where the warm starts fail, the search again leaves the rules given for a bound of the
    density, and its top 10 fills with one rule at densities a few thousandths apart. The
    rules of least surrogate loss among those simulated remain the better shortlist there:
    their descriptors are what the surrogate learned, while a search that lowers the
    surrogate's loss beyond them (validation error 0.017) finds its errors. Added to the
    candidates of the random starts, the 20 rules of least surrogate loss give 85, 70 and
    65 % on the first target, without its neighbours and on B45678/S5678: the search's own
    candidates displace them from the top 10. A shortlist of simulated designs is better
    made from their simulated descriptors anyway.
