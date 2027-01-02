"""Trees of smooth leaves: the implicit functions of combinations by minima and maxima,
the faces that each leaf bounds and the sharp edges where two faces meet.

A combination of implicit functions (negative inside) by minima (unions), maxima
(intersections) and negations (complements) is a tree: its leaves are smooth functions —
the surface of a shape, a wall, a plate, a smooth piece of a union of primitives
(:mod:`morphogen.models.pieces`), the function of a model —, its inner nodes the minima,
maxima and negations, its root the function ``F`` of the phase (the parts of
:mod:`morphogen.models.part`, the combinations of :mod:`morphogen.models.combination`). A
sharp minimum or maximum passes one of its arguments on: near any point of the boundary,
``F`` is the function of one leaf transported to the root, the *active* leaf, which wins
every minimum and maximum on its way (the active zones of Rossignac and Voelcker 1989).
The boundary of the phase is made of the *faces* of the leaves, where a leaf vanishes and
is active; its *sharp edges* are the lines where two faces meet, where two leaves vanish
and both are active; its corners the points where three do. A mesher that follows only
``F`` rounds these edges over a cell of its grid: the function has a crease there, which
no sampling holds.

**The winning margin** of a leaf ``v`` (Aebersold, Bräunlich and Fuge 2026),

    m_v(x) = min over the minima and maxima Π on the way of v to the root of
             s_Π (f_c'(x) - f_c(x)),

``f_c`` the value of the child of ``Π`` on that way, ``f_c'`` the combination of its
other children (their minimum under a minimum, their maximum under a maximum) and
``s_Π`` 1 for a minimum and -1 for a maximum, is positive where the leaf is active and
negative where it is not: by how much it wins, or loses, its way to the root. The faces
are where ``f_v = 0`` and ``m_v >= 0``, the edges where two margins vanish
(:meth:`Tree.margins`, :meth:`Tree.active`). The faces take the names of their leaves,
which follow from the tree and not from the geometry: the shell of a part stays the shell
whatever its thickness, even where it vanishes.

**Signs.** Whether a point is in the phase depends on the signs of the leaves alone: a
minimum holds a point that one of its arguments holds, a maximum a point that all of them
hold, a negation a point that its argument does not (:meth:`Tree.inside`). A mesher that
cuts its elements by the zero of each leaf in turn and keeps on which side of each cut
every element lies classifies them by these rules, and its sharp edges are the lines
where two cuts meet on the boundary (:func:`morphogen.mesh.conforming.conforming_mesh`).

**Domination.** A leaf need not be cut where its sign changes nothing: where one of the
other arguments of a minimum on its way holds the point by more than ``ε`` (``f_c' <
-ε``), or one of those of a maximum leaves it out by more than ``ε`` (``f_c' > ε``), that
argument decides the minimum or the maximum, and everything above it, whatever the leaf.
The strength of the strongest such argument, ``d_v(x) = max over Π of -s_Π f_c'(x)``
(:meth:`Tree.domination`), is positive where the leaf is *dominated*; the cuts of a leaf
are left out where ``d_v > ε``, so that the surface of a wall is not cut through the
solid infill it lies in, nor the infill outside the shape.

The values of the leaves are clipped to a band (``[-band, band]``): clipping commutes
with the minima, the maxima and the negations, so that the tree of clipped leaves is the
clipped function of the phase, and the margins and dominations are exact wherever the
values involved lie within the band.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

#: The operations of the inner nodes of a tree
OPERATIONS = ("min", "max", "neg")


@dataclass
class Leaf:
    """A smooth leaf of a tree: ``function(points, band)``, negative inside, exact within
    ``band`` of its zero set (and at least ``band`` beyond it), of slope at most
    ``lipschitz``."""

    name: str
    function: Callable
    lipschitz: float = 1.0

    def at(self, points, band: float) -> np.ndarray:
        """The function of the leaf at ``points``, clipped to ``[-band, band]``."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        band = float(band)
        values = np.asarray(self.function(pts, band), dtype=float).reshape(-1)
        return np.clip(values, -band, band)


def _check(expression, count: int, seen: set) -> None:
    """Raise unless ``expression`` is a node of a tree of ``count`` leaves, each leaf once."""
    if not isinstance(expression, tuple) or len(expression) != 2:
        raise ValueError(f"tree: a node is ('leaf', i) or (operation, children): {expression!r}")
    op, arg = expression
    if op == "leaf":
        if not isinstance(arg, (int, np.integer)) or not 0 <= int(arg) < count:
            raise ValueError(f"tree: leaf index {arg!r} out of range")
        if int(arg) in seen:
            raise ValueError(f"tree: leaf {arg} used twice (a tree uses each leaf once)")
        seen.add(int(arg))
    elif op == "neg":
        _check(arg, count, seen)
    elif op in ("min", "max"):
        if not isinstance(arg, tuple) or len(arg) < 1:
            raise ValueError(f"tree: {op} of at least one child")
        for child in arg:
            _check(child, count, seen)
    else:
        raise ValueError(f"tree: unknown node {op!r} (leaf, min, max, neg)")


def _shifted(expression, offset: int):
    """The node with its leaf indices shifted by ``offset``."""
    op, arg = expression
    if op == "leaf":
        return ("leaf", int(arg) + offset)
    if op == "neg":
        return ("neg", _shifted(arg, offset))
    return (op, tuple(_shifted(child, offset) for child in arg))


#: What makes the negation, the minimum and the maximum of functions (:func:`_folded`)
_FUNCTIONS = (np.negative, np.minimum, np.maximum)


def _folded(node, values, negative, least, most, cache: dict | None = None):
    """A node of an expression from the ``values`` of the leaves, by the operations given for the
    negation, the minimum and the maximum; ``cache``: the nodes known, by their ``id``. (A function
    defined in another that calls itself would keep the arrays alive after it.)"""
    if cache is not None and id(node) in cache:
        return cache[id(node)]
    op, arg = node
    if op == "leaf":
        out = values[int(arg)]
    elif op == "neg":
        out = negative(_folded(arg, values, negative, least, most, cache))
    else:
        parts = [_folded(child, values, negative, least, most, cache) for child in arg]
        out = (least if op == "min" else most).reduce(parts)
    if cache is not None:
        cache[id(node)] = out
    return out


def _lowered(node, above, kind: str, values, cache: dict, out) -> None:
    """The margins (``kind="margin"``) or the dominations of the leaves under a node, from that
    ``above`` it, in the rows of ``out``."""
    op, arg = node
    if op == "leaf":
        out[int(arg)] = above
        return
    if op == "neg":
        _lowered(arg, above, kind, values, cache, out)
        return
    children = [_folded(child, values, *_FUNCTIONS, cache) for child in arg]
    sign = 1.0 if op == "min" else -1.0
    for child, own, other in zip(arg, children, _others(children, op), strict=True):
        if other is None:  # a single argument: no competition
            here = above
        elif kind == "margin":
            here = np.minimum(above, sign * (other - own))
        else:
            here = np.maximum(above, -sign * other)
        _lowered(child, here, kind, values, cache, out)


def _others(values: list, op: str) -> list:
    """For each argument of a minimum (maximum), the minimum (maximum) of the others."""
    n = len(values)
    if n == 1:
        return [None]
    reduce = np.minimum if op == "min" else np.maximum
    before = [values[0]]
    for v in values[1:-1]:
        before.append(reduce(before[-1], v))
    after = [values[-1]]
    for v in values[-2:0:-1]:
        after.append(reduce(after[-1], v))
    after = after[::-1]  # after[j]: the combination of the arguments j + 1 ... n - 1
    out = []
    for j in range(n):
        if j == 0:
            out.append(after[0])
        elif j == n - 1:
            out.append(before[n - 2])
        else:
            out.append(reduce(before[j - 1], after[j]))
    return out


class Tree:
    """A tree of smooth leaves (see the module): ``leaves`` (:class:`Leaf`) and the
    ``expression`` that combines them, nested tuples ``("leaf", i)``, ``("min",
    children)``, ``("max", children)`` and ``("neg", child)``, each leaf used once."""

    def __init__(self, leaves, expression) -> None:
        self.leaves = list(leaves)
        if not self.leaves:
            raise ValueError("tree: at least one leaf")
        seen: set = set()
        _check(expression, len(self.leaves), seen)
        if len(seen) != len(self.leaves):
            raise ValueError("tree: every leaf must appear in the expression")
        self.expression = expression

    # -- construction ------------------------------------------------------------------------

    @classmethod
    def leaf(cls, name: str, function: Callable, lipschitz: float = 1.0) -> Tree:
        """The tree of a single leaf."""
        return cls([Leaf(str(name), function, float(lipschitz))], ("leaf", 0))

    @classmethod
    def combine(cls, operation: str, trees) -> Tree:
        """The minimum (``"min"``, union) or maximum (``"max"``, intersection) of trees;
        the arguments that are themselves of that operation are merged into it."""
        if operation not in ("min", "max"):
            raise ValueError("operation: 'min' (union) or 'max' (intersection)")
        trees = [t for t in trees if t is not None]
        if not trees:
            raise ValueError("combine: at least one tree")
        if len(trees) == 1:
            return trees[0]
        leaves, children = [], []
        for tree in trees:
            node = _shifted(tree.expression, len(leaves))
            leaves.extend(tree.leaves)
            if node[0] == operation:
                children.extend(node[1])
            else:
                children.append(node)
        return cls(leaves, (operation, tuple(children)))

    def negated(self) -> Tree:
        """The complement: the negation of the tree."""
        op, arg = self.expression
        return Tree(self.leaves, arg if op == "neg" else ("neg", self.expression))

    def renamed(self, prefix: str) -> Tree:
        """The tree with the names of its leaves prefixed by ``prefix/``."""
        if not prefix:
            return self
        leaves = [
            Leaf(f"{prefix}/{leaf.name}" if leaf.name else prefix, leaf.function, leaf.lipschitz)
            for leaf in self.leaves
        ]
        return Tree(leaves, self.expression)

    # -- description -------------------------------------------------------------------------

    @property
    def size(self) -> int:
        """The number of leaves."""
        return len(self.leaves)

    @property
    def names(self) -> list[str]:
        """The names of the leaves."""
        return [leaf.name for leaf in self.leaves]

    @property
    def lipschitz(self) -> float:
        """A bound of the slopes of the leaves (and of the function of the tree)."""
        return max(float(leaf.lipschitz) for leaf in self.leaves)

    def path(self, leaf: int) -> list[tuple[str, int]]:
        """The minima, maxima and negations from the root to a leaf: ``(operation, index
        of the child taken)`` (the index is 0 for a negation)."""

        def find(node, trail):
            op, arg = node
            if op == "leaf":
                return trail if int(arg) == leaf else None
            if op == "neg":
                return find(arg, [*trail, ("neg", 0)])
            for j, child in enumerate(arg):
                found = find(child, [*trail, (op, j)])
                if found is not None:
                    return found
            return None

        found = find(self.expression, [])
        if found is None:
            raise ValueError(f"leaf {leaf}: not in the tree")
        return found

    def __repr__(self) -> str:
        def text(node):
            op, arg = node
            if op == "leaf":
                return self.leaves[int(arg)].name or f"#{arg}"
            if op == "neg":
                return f"-({text(arg)})"
            return f"{op}({', '.join(text(c) for c in arg)})"

        return f"Tree({text(self.expression)})"

    # -- evaluation --------------------------------------------------------------------------

    def values(self, points, band: float) -> np.ndarray:
        """The leaves at ``points``, clipped to ``[-band, band]``: ``(leaves, points)``."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        out = np.empty((self.size, len(pts)))
        for k, leaf in enumerate(self.leaves):
            out[k] = leaf.at(pts, band)
        return out

    def evaluate(self, values: np.ndarray) -> np.ndarray:
        """The function of the tree from the values of its leaves (``(leaves, ...)``)."""
        return _folded(self.expression, np.asarray(values, dtype=float), *_FUNCTIONS)

    def at(self, points, band: float) -> np.ndarray:
        """The function of the tree at ``points``, clipped to ``[-band, band]``."""
        return self.evaluate(self.values(points, band))

    def inside(self, inside: np.ndarray) -> np.ndarray:
        """Whether points are in the phase, from whether they are inside each leaf
        (``(leaves, ...)`` booleans): a minimum holds what one of its arguments holds, a
        maximum what all hold, a negation what its argument does not."""
        inside = np.asarray(inside, dtype=bool)
        return _folded(self.expression, inside, np.logical_not, np.logical_or, np.logical_and)

    def _down(self, values: np.ndarray, kind: str) -> np.ndarray:
        """The margins (``kind="margin"``) or the dominations (``"domination"``) of the
        leaves, from the root down."""
        values = np.asarray(values, dtype=float)
        out = np.empty((self.size, *values.shape[1:]))
        start = np.full(values.shape[1:], np.inf if kind == "margin" else -np.inf)
        _lowered(self.expression, start, kind, values, {}, out)
        return out

    def margins(self, values: np.ndarray) -> np.ndarray:
        """The winning margins of the leaves (see the module), ``(leaves, ...)``: positive
        where a leaf is active, ``inf`` for the leaf of a tree of one leaf."""
        return self._down(values, "margin")

    def domination(self, values: np.ndarray) -> np.ndarray:
        """The strength of the strongest argument that decides a minimum or a maximum on
        the way of each leaf to the root, whatever the leaf (see the module): ``(leaves,
        ...)``, positive where the leaf is dominated; ``-inf`` where nothing competes."""
        return self._down(values, "domination")

    def active(self, values: np.ndarray) -> np.ndarray:
        """The active leaf: the leaf of largest margin."""
        return np.argmax(self.margins(values), axis=0)


def _point_function(micro) -> Callable | None:
    """The function of phase 1 of a structure at points, ``(points, band)``, or None."""
    from morphogen.models.implicit import point_functions

    if not point_functions(micro):
        return None

    def function(points, band, micro=micro):
        return np.asarray(micro.level_set_at(points, float(band)), dtype=float)

    return function


def tree_of(micro, depth: float = 0.0, name: str = "") -> Tree | None:
    """The tree of the phase 1 of a structure of the phases 0 and 1: its own
    (:meth:`~morphogen.models.base.Microstructure.implicit_tree`), the minimum of its smooth
    pieces (:meth:`~morphogen.models.base.Microstructure.implicit_pieces`, when they are
    all of phase 1 in what phase 0 leaves), or a single leaf, its point-wise function; the
    leaves named after ``name``. None for the structures of more phases and those whose
    functions are known on grids only."""
    from morphogen.models.implicit import implicit_phases_of

    if implicit_phases_of(micro) != [0, 1]:
        return None
    own = getattr(micro, "implicit_tree", None)
    if callable(own):
        tree = own(depth)
        if tree is not None:
            return tree.renamed(name)
    found = getattr(micro, "implicit_pieces", lambda depth: None)(depth)
    if found is not None:
        pieces, rest = found
        if pieces and int(rest) == 0 and all(int(p.phase) == 1 for p in pieces):
            if len(pieces) == 1:
                return Tree.leaf(name, pieces[0].at)
            leaves = [Tree.leaf(str(k), piece.at) for k, piece in enumerate(pieces)]
            return Tree.combine("min", leaves).renamed(name)
    function = _point_function(micro)
    if function is None:
        return None
    return Tree.leaf(name, function, float(getattr(micro, "lipschitz", 1.0) or 1.0))


def plane(axis: int, offset: float, side: int) -> Callable:
    """The signed distance to the half-space ``x_axis <= offset`` (``side`` 1) or ``x_axis
    >= offset`` (``side`` -1): a function of a leaf."""
    axis, offset, side = int(axis), float(offset), 1.0 if side > 0 else -1.0

    def function(points, band):
        return side * (np.asarray(points, dtype=float)[:, axis] - offset)

    return function


#: The names of the faces of a box along each axis
AXES = "xyz"


__all__ = ["AXES", "OPERATIONS", "Leaf", "Tree", "plane", "tree_of"]
