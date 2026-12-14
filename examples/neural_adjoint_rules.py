"""The inverse design of automaton rules by a neural adjoint, against the genetic algorithm
of ``design.fit_rule`` (theory notes §298).

A rule of the plane (Moore neighbourhood, 8 neighbours) is 18 bits (birth and survival
for 0..8 neighbours) and the density of its initial noise, a continuous value: a mixed
design. A surrogate learns the descriptors of ``design.structure_descriptors`` (volume
fraction, interface density, correlation at lags 1-4) of 4000 rules run once each from
the same noise; it is then inverted for the descriptors of known rules, and the top 20
candidates are run to get their true cost (``design.descriptor_cost``). ``fit_rule``
searches the same rules from the same noise by its genetic algorithm (354 runs per
target). The surrogate's runs serve every target; the genetic algorithm starts again for
each one.
"""

import time

import numpy as np

from morphogen import design
from morphogen.automata.engine import CellularAutomaton
from morphogen.automata.lattice import offsets
from morphogen.automata.rules import LifeRule

SHAPE, STEPS, SEED = (48, 48, 1), 15, 5
K = len(offsets("moore", 1, dims=2))  # 8 neighbours: 18 bits
SPACE = design.DesignSpace.binary(2 * (K + 1), [(0.02, 0.98)])
NOISE = np.random.default_rng(SEED).random(SHAPE)  # fit_rule's first draw from that seed


def describe(row) -> np.ndarray:
    """The descriptors of the rule of a design (18 bits, the initial density)."""
    bits = np.asarray(row[:-1]) > 0.5
    rule = LifeRule(np.flatnonzero(bits[: K + 1]), np.flatnonzero(bits[K + 1 :]))
    ca = CellularAutomaton(rule, neighbourhood="moore", radius=1, dims=2)
    evo = ca.run((NOISE < row[-1]).astype(np.uint8), STEPS, None, record=False)
    return design.structure_descriptors(evo.state, 4)


def design_of(rule: str, density: float) -> np.ndarray:
    r = LifeRule.parse(rule)
    bits = np.zeros(2 * (K + 1))
    bits[sorted(r.birth)] = 1
    bits[[K + 1 + s for s in r.survival]] = 1
    return np.append(bits, density)


def random_rules(n: int, rng) -> np.ndarray:
    """Half threshold rules (birth above b, survival from s neighbours) with a few bits
    flipped, as the genetic algorithm starts from; half uniform bits."""
    rows = SPACE.random(n, rng)
    for row in rows[: n // 2]:
        b, s = rng.integers(K // 4, 3 * K // 4 + 1, size=2)
        bits = np.zeros(2 * (K + 1))
        bits[b + 1 : K + 1] = 1
        bits[K + 1 + s :] = 1
        flip = rng.random(bits.size) < 1.5 / bits.size
        row[:-1] = np.where(flip, 1 - bits, bits)
    return rows


TARGETS = {"B5678/S45678 (anneal)": ("B5678/S45678", 0.5),
           "B3/S23 (life)": ("B3/S23", 0.35),
           "B678/S2345678": ("B678/S2345678", 0.55),
           "B45678/S5678": ("B45678/S5678", 0.6)}  # fmt: skip


def main(n_data: int = 20000, seeds=(0, 1, 2)) -> list[dict]:
    rng = np.random.default_rng(1)
    t0 = time.perf_counter()
    x = random_rules(n_data, rng)
    y = np.array([describe(r) for r in x])
    t_data = time.perf_counter() - t0
    sur = design.train_surrogate(SPACE, x, y, hidden=(128, 128, 128), epochs=600,
                                 learning_rate=2e-3, batch=128, patience=60, seed=0)  # fmt: skip
    print(f"{n_data} runs in {t_data:.1f} s; surrogate of {sur.history['n_weights']} weights "
          f"trained in {sur.history['time_s']} s, validation error "
          f"{sur.history['best_loss']:.2e}")  # fmt: skip
    rows = []
    for name, (rule, density) in TARGETS.items():
        goal = describe(design_of(rule, density))
        row = {"target": name}
        for mode, discrete in (("adjoint", True), ("paper", False)):
            inv = design.invert(sur, goal, top=20, initial=x, seed=0, discrete=discrete)
            costs = [design.descriptor_cost(describe(c), goal) for c in inv.designs]
            best = int(np.argmin(costs))
            row[mode] = (costs[best], _rule(inv.designs[best]), inv.designs[best][-1])
        # the nearest design of the data by its true cost: a lookup, no surrogate
        row["lookup"] = min(design.descriptor_cost(v, goal) for v in y)
        ga = [design.fit_rule(goal, neighbourhood="moore", radius=1, dims=2, shape=SHAPE,
                              steps=STEPS, rng=np.random.default_rng([SEED, s]))
              for s in seeds]  # fmt: skip
        row["ga"] = sorted(g.cost for g in ga)
        row["ga_runs"] = ga[0].evaluations
        rows.append(row)
        print(f"{name}: neural adjoint {row['adjoint'][0]:.4f} ({row['adjoint'][1]} at "
              f"{row['adjoint'][2]:.2f}), as in the paper {row['paper'][0]:.4f}; "
              f"genetic algorithm {', '.join(f'{c:.4f}' for c in row['ga'])} "
              f"({row['ga_runs']} runs each); lookup of the data {row['lookup']:.4f}")  # fmt: skip
    return rows


def _rule(row) -> str:
    bits = np.asarray(row[:-1]) > 0.5
    return LifeRule(np.flatnonzero(bits[: K + 1]), np.flatnonzero(bits[K + 1 :])).describe()


if __name__ == "__main__":
    main()
