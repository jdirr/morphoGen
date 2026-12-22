# 252. Random trees (`models.random_tree`)

Ureteric trees of kidneys, glands and vessels grow by branching. Jeulin (2021, §5.9,
pp. 150–159) models them by a binary branching process. Exercise 5.10.2 (p. 163) embeds the
process in space by random walks.

**The branching process.** A branch ends by splitting into two, with probability `p`, or
stops, with probability `q = 1 − p`. This is a Galton–Watson process with offspring
generating function `G(x) = q + p x²` (5.49, p. 151). Counting the root branch as
generation 0, generation `k` has `N_k` branches (5.50, p. 151):

$$E N_k = m^k,\quad m = 2p;\qquad \operatorname{Var}N_k = \sigma^2 m^{k-1}\frac{1-m^k}{1-m},\quad \sigma^2 = 4pq\quad(k\ \text{if}\ m=1).$$

The tree dies out with probability `min(1, q/p)`, the smallest root of `s = G(s)`. For
`p ≤ 1/2`, a whole tree has `Y` branches (5.51–5.52, p. 153):

$$P(Y = 2n-1) = C_{n-1}\,p^{n-1}q^n,\qquad E Y = \frac{1}{1-2p},\qquad \operatorname{Var}Y = \frac{\sigma^2}{(1-m)^3},$$

where `C` are the Catalan numbers (the book writes them `1·3·5···(2n−3)/(4·6···2n)·4^(n−1)`).
Above `p = 1/2`, the tree is drawn up to a number of generations (at most 40).

**Continuous lengths** (§5.9.2, pp. 154–157). Give the branches exponential lengths of rate
`λ + μ`, with `p = λ/(λ + μ)`. Along the paths from the root, the tree is then the Markov
birth-and-death process of rates `λ` and `μ`. The number `N(t)` of branches that cross the
distance `t` from the root has (5.55, p. 155; Kendall 1948):

$$E N(t) = e^{(\lambda-\mu)t},\qquad \operatorname{Var}N(t) = \frac{\lambda+\mu}{\lambda-\mu}\,e^{(\lambda-\mu)t}\big(e^{(\lambda-\mu)t}-1\big).$$

Other laws of the lengths give Bellman–Harris processes. `theory()` reports the birth,
death and growth rates when the lengths are exponential.

**The embedding** (exercise 5.10.2). Each branch is an independent vector:
- `gaussian`: normal coordinates of standard deviation `s`. A node at depth `d` (the
  number of branches from the root) has `|X|²/(d s²) ~ χ²₃`. Two nodes of depths `d_1`,
  `d_2` whose last common node is at depth `k` have `|X_1 − X_2|²/((d_1 + d_2 − 2k) s²)
  ~ χ²₃`.
- `directed`: the `z` of each branch is exponential of mean `s` (a renewal process along
  `z`), and its `x` and `y` are normal. The height of a node at depth `d` is `Γ(d, s)`, and
  its horizontal distance satisfies `|X_xy|²/(d s²) ~ χ²₂`.
- `isotropic`: a uniform direction, with a length drawn from a law (exponential lengths give
  the Markov tree).

The branches are capsules whose radius is multiplied by `taper` at each generation
(Murray's law: `2^(−1/3)`). The trees are rooted at uniform points of the box
(`roots: volume`) or of its bottom face (`roots: bottom`).

**Checked.**
- `E N_k` and `Var N_k`, from 20 000 trees with `p = 0.7`:

  | k | `E N_k` theory | realizations | `Var N_k` theory | realizations |
  |---|---|---|---|---|
  | 1 | 1.400 | 1.397 ± 0.006 | 0.84 | 0.84 |
  | 4 | 3.842 | 3.850 ± 0.029 | 16.37 | 16.54 |
  | 8 | 14.758 | 14.796 ± 0.124 | 304.6 | 308.2 |
  | 12 | 56.694 | 56.859 ± 0.489 | 4736 | 4773 |

- The extinction probability `q/p` (trees dead by generation 25).
- `P(Y = 2n − 1)` and `E Y = 1/(1 − 2p)` below `p = 1/2`.
- The Markov moments (5.55) at several `t`.
- The χ²₃ law of the normal walk, and the Gamma law of the heights of the directed walk
  (Kolmogorov–Smirnov tests).
