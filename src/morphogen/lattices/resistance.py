"""Electrical resistance of a network of struts, and its change at each broken strut: what a
conducting lattice can tell of its own damage (theory notes §466).

**The network.** Each strut of length ``L``, section ``A`` and resistivity ``ρ`` is a resistor of
conductance ``g = A/(ρ L)``; its joints have one potential each, and resist nothing themselves.
A current ``I`` enters by the joints of one electrode, held at one potential, and leaves by
those of another. Kirchhoff's laws ``K φ = I`` give the potentials, the current of every strut
``i_e = g_e (φ_first − φ_second)`` and the resistance ``R`` between the two.

**A broken strut.** Its loss changes ``K`` by a matrix of rank one, so that the change of the
resistance is known without another solution (Sherman & Morrison 1950)::

    ΔR_e = (i_e/I)² / g_e / (1 − g_e r_e)

``r_e`` the resistance that the whole network, its electrodes at one potential each, opposes
between the two ends of the strut (the resistance distance of Klein & Randić 1993).
``g_e r_e`` runs from 0, a strut among many others, to 1, a strut that nothing bypasses: a
*bridge*, whose loss opens the circuit if it carries a current. A strut without current
(``i_e = 0``) breaks unnoticed by these electrodes: several pairs of them see more
(:meth:`StrutNetwork.detected`), and the changes they read together, their signature, tell
which strut it may be (:meth:`StrutNetwork.locate`).

The joints of a network resist nothing: short, thick struts conduct better than their
length between joints says. Nothing here is a strain gauge either: the struts keep their shape.

Typical use::

    from morphogen.lattices import StrutNetwork

    ends = ({"plane": {"x": "min"}}, {"plane": {"x": "max"}})
    sides = ({"plane": {"y": "min"}}, {"plane": {"y": "max"}})
    network = StrutNetwork(structure, [ends, sides], resistivity=1.7e-5)   # Ω mm, lengths in mm
    network.resistance                  # of each pair (Ω)
    network.changes                     # ΔR/R of each pair (columns) at each broken strut
    network.detected(1e-3)              # the struts whose loss some pair sees
    network.locate(measured)            # the struts that a measured change tells of, best first
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from morphogen.lattices.buckling import as_frame
from morphogen.lattices.conditions import NodeSelection
from morphogen.lattices.damage import Hit

#: ``1 − g r`` below which nothing bypasses a strut (the rounding of the solution is above)
BRIDGE = 1e-9
#: The potentials solved for at once
COLUMNS = 512


class _Pair:
    """The network between two electrodes (indices of their joints), each at one potential:
    the unknowns are the potentials of the first one and of the joints joined to it."""

    def __init__(self, n, struts, conductance, source, sink):
        self.source, self.sink = int(source[0]), int(sink[0])
        label = np.arange(n)
        label[source], label[sink] = self.source, self.sink
        ends = label[struts]
        graph = sp.coo_matrix((np.ones(len(ends)), ends.T), shape=(n, n))
        piece = connected_components(graph, directed=False)[1]
        self.label = label
        self.live = piece[ends[:, 0]] == piece[self.sink]  # the struts joined to the electrodes
        self.closed = bool(piece[self.source] == piece[self.sink])
        self.resistance = np.inf
        if not self.closed:
            return
        # the last entry stands for the second electrode, at zero
        here = np.flatnonzero((piece == piece[self.sink]) & (label == np.arange(n)))
        here = here[here != self.sink]
        m = len(here)
        self.place = np.full(n, -1, dtype=np.int64)
        self.place[here], self.place[self.sink] = np.arange(m), m
        self.ends = self.place[ends[self.live]]
        i, j = self.ends.T
        g = conductance[self.live]
        matrix = sp.coo_matrix(
            (np.r_[g, g, -g, -g], (np.r_[i, j, i, j], np.r_[i, j, j, i])), shape=(m + 1, m + 1)
        ).tocsc()[:m, :m]
        self.factors = splu(
            matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )  # fmt: skip
        b = np.zeros(m)
        b[self.place[self.source]] = 1.0
        self.unit = np.append(self.factors.solve(b), 0.0)
        self.resistance = float(self.unit[self.place[self.source]])

    def potentials(self) -> np.ndarray:
        """Those of the joints for a unit current, NaN without a path to the electrodes."""
        out = np.full(len(self.label), np.nan)
        if self.closed:
            k = self.place[self.label]
            out = np.where(k >= 0, self.unit[k], np.nan)
        return out

    def differences(self) -> np.ndarray:
        """The potential of the first end of each strut over the second, for a unit current."""
        out = np.zeros(len(self.live))
        if self.closed:
            out[self.live] = self.unit[self.ends[:, 0]] - self.unit[self.ends[:, 1]]
        return out

    def between(self) -> np.ndarray:
        """The resistance of the whole network between the two ends of each strut."""
        out = np.zeros(len(self.live))
        if not self.closed:
            return out
        m = len(self.unit) - 1
        i, j = self.ends.T
        own, cross = np.zeros(m + 1), np.zeros(len(i))
        order = np.argsort(i, kind="stable")
        start = np.searchsorted(i[order], np.arange(m + 1))
        for s in range(0, m, COLUMNS):
            k = np.arange(s, min(s + COLUMNS, m))
            b = np.zeros((m, len(k)))
            b[k, k - s] = 1.0
            x = np.vstack([self.factors.solve(b), np.zeros(len(k))])
            own[k] = x[k, k - s]
            e = order[start[s] : start[k[-1] + 1]]  # the struts that leave from these joints
            cross[e] = x[j[e], i[e] - s]
        out[self.live] = np.where(i == j, 0.0, own[i] + own[j] - 2 * cross)
        return out


class StrutNetwork:
    """The struts of a ``structure`` (a :class:`~morphogen.lattices.structure.LatticeStructure`
    or a :class:`~morphogen.lattices.buckling.StrutFrame`) as resistors (see the module).
    ``electrodes``: the pairs between which the resistance is measured, a list or a mapping
    by name, each of two selections of joints (``{"plane": {"x": "min"}}``, as in the load
    cases, or indices); ``resistivity``: one, or one per strut, in the units of the lengths;
    ``areas``: the conducting sections where they are not those of the struts (a coating)."""

    def __init__(self, structure, electrodes, *, resistivity=1.0, areas=None):
        frame = as_frame(structure)
        if frame.links:
            raise ValueError("StrutNetwork: a frame without rigid links")
        self.frame = frame
        m = frame.n_struts
        areas = np.pi * frame.radii**2 if areas is None else areas
        for name, value in (("resistivity", resistivity), ("areas", areas)):
            v = np.asarray(value, dtype=float)
            if v.shape not in ((), (m,)) or not np.all(np.isfinite(v)) or np.any(v <= 0):
                raise ValueError(f"{name}: positive, one or {m} (the struts)")
        self.conductance = np.broadcast_to(
            np.asarray(areas, dtype=float) / (np.asarray(resistivity) * frame.lengths()), (m,)
        ).copy()
        named = isinstance(electrodes, dict)
        pairs = list(electrodes.values() if named else electrodes)
        if not pairs or any(
            not isinstance(p, (list, tuple, np.ndarray)) or len(p) != 2 for p in pairs
        ):
            raise ValueError("electrodes: pairs of two selections of joints")
        names = list(electrodes) if named else [f"pair {k}" for k in range(len(pairs))]
        self.names = [str(name) for name in names]
        used = np.zeros(frame.n_nodes, dtype=bool)
        used[frame.struts.ravel()] = True
        self.electrodes = [
            tuple(self._joints(e, used, name) for e in pair)
            for name, pair in zip(self.names, pairs, strict=True)
        ]
        for name, (a, b) in zip(self.names, self.electrodes, strict=True):
            if len(np.intersect1d(a, b)):
                raise ValueError(f"electrodes: those of {name} have a joint in common")
        self._pairs = [self._pair(a, b) for a, b in self.electrodes]

    def _joints(self, where, used, name) -> np.ndarray:
        """The joints of an electrode."""
        if isinstance(where, (dict, NodeSelection)):
            base = self.frame.base if self.frame.base is not None else self.frame
            out = NodeSelection.from_config(where).select(base)
        else:
            out = np.unique(np.atleast_1d(np.asarray(where, dtype=np.int64)))
            if len(out) and not (0 <= out[0] and out[-1] < len(used)):
                raise ValueError(f"electrodes: {name}: indices of the joints")
        out = out[used[out]]
        if not len(out):
            raise ValueError(f"electrodes: {name}: no joint of a strut")
        return out

    def _pair(self, a, b, kept=slice(None)) -> _Pair:
        return _Pair(
            self.frame.n_nodes, self.frame.struts[kept], self.conductance[kept], a, b
        )  # fmt: skip

    @property
    def resistance(self) -> np.ndarray:
        """The resistance between each pair of electrodes (infinite where nothing joins them)."""
        return np.array([p.resistance for p in self._pairs])

    @cached_property
    def potentials(self) -> np.ndarray:
        """The potentials of the joints (pairs x n) for a unit current from the first
        electrode of each pair to the second (at zero); NaN without a path to them."""
        return np.array([p.potentials() for p in self._pairs])

    @cached_property
    def currents(self) -> np.ndarray:
        """The current of each strut (pairs x m) for a unit current between the electrodes,
        positive from its first joint to its second."""
        return self.conductance * np.array([p.differences() for p in self._pairs])

    @cached_property
    def sharing(self) -> np.ndarray:
        """``g_e r_e`` of each strut (pairs x m): the share of a current between its two ends
        that it would carry itself, 1 for a bridge."""
        return self.conductance * np.array([p.between() for p in self._pairs])

    @property
    def bridges(self) -> np.ndarray:
        """Whether nothing bypasses a strut (pairs x m, a mask): the circuit is open without
        it, if it carries a current."""
        return 1.0 - self.sharing < BRIDGE

    @cached_property
    def changes(self) -> np.ndarray:
        """The relative change ``ΔR/R`` of the resistance of each pair at the loss of each
        strut (pairs x m), infinite where it opens the circuit."""
        i = self.currents
        i = np.where(np.abs(i) > 1e-12, i, 0.0)  # (rounding)
        left = np.where(self.bridges, 0.0, 1.0 - self.sharing)
        with np.errstate(divide="ignore", invalid="ignore"):
            rise = i**2 / self.conductance / left / self.resistance[:, None]
        return np.where(i == 0, 0.0, rise)

    def without(self, hit) -> np.ndarray:
        """The resistance of each pair without the joints and struts of a ``hit``
        (:class:`~morphogen.lattices.damage.Hit`, or a list of struts), solved anew."""
        hit = hit if isinstance(hit, Hit) else Hit((), hit)
        struts = self.frame.struts
        kept = ~np.isin(np.arange(len(struts)), hit.struts)
        kept &= ~np.isin(struts, hit.joints).any(axis=1)
        out = []
        for a, b in self.electrodes:
            a, b = (e[~np.isin(e, hit.joints)] for e in (a, b))
            out.append(self._pair(a, b, kept).resistance if len(a) and len(b) else np.inf)
        return np.array(out)

    def detected(self, threshold: float) -> np.ndarray:
        """The struts (a mask) whose loss changes the resistance of some pair by more than
        ``threshold`` (relative)."""
        return (self.changes > float(threshold)).any(axis=0)

    def signatures(self) -> np.ndarray:
        """The relative loss of conductance of each pair at the loss of each strut (pairs x
        m), ``ΔR/(R + ΔR)``: 1 for an open circuit."""
        with np.errstate(invalid="ignore"):
            return np.where(np.isinf(self.changes), 1.0, self.changes / (1.0 + self.changes))

    def locate(self, resistances) -> tuple[np.ndarray, np.ndarray]:
        """The struts in the order in which their loss explains the ``resistances`` measured
        (one per pair), and the distance of their signatures to the measured one (the root
        mean square over the pairs)."""
        r = np.asarray(resistances, dtype=float).reshape(-1)
        if r.shape != (len(self.names),) or np.any(~(r > 0)):
            raise ValueError(f"resistances: {len(self.names)}, positive (one per pair)")
        read = 1.0 - self.resistance / r
        miss = np.sqrt(np.mean((self.signatures() - read[:, None]) ** 2, axis=0))
        order = np.argsort(miss, kind="stable")
        return order, miss[order]

    def summary(self, threshold: float = 1e-3) -> dict:
        """The resistances, the struts whose loss opens a circuit or is seen above
        ``threshold``, and the median change of each pair."""
        return {
            "pairs": list(self.names),
            "resistance": self.resistance.tolist(),
            "struts": self.frame.n_struts,
            "open": int(np.isinf(self.changes).any(axis=0).sum()),
            "threshold": float(threshold),
            "detected": int(self.detected(threshold).sum()),
            "median_change": np.median(self.changes, axis=1).tolist(),
        }

    def plot(self, ax=None, *, pair: int = 0, width: float = 2.0):
        """The struts coloured by the change of the resistance of a ``pair`` at their loss
        (Matplotlib, 3D; on a logarithmic scale of four decades)."""
        from matplotlib.colors import LogNorm
        from matplotlib.figure import Figure
        from mpl_toolkits.mplot3d.art3d import Line3DCollection

        nodes = self.frame.nodes
        if ax is None:
            ax = Figure(figsize=(8, 5), layout="constrained").add_subplot(projection="3d")
        value = self.changes[pair]
        finite = value[np.isfinite(value)]
        top = float(finite.max(initial=0.0)) or 1.0
        shown = np.clip(value, 1e-4 * top, top)
        lines = Line3DCollection(
            nodes[self.frame.struts], cmap="viridis_r", norm=LogNorm(1e-4 * top, top),
            linewidths=width,
        )  # fmt: skip
        lines.set_array(shown)
        ax.add_collection3d(lines)
        ax.figure.colorbar(lines, ax=ax, shrink=0.6, label="ΔR/R at the loss of the strut")
        lo, hi = nodes.min(axis=0), nodes.max(axis=0)
        span = np.maximum(hi - lo, 1e-3 * (hi - lo).max())
        ax.set(xlim=(lo[0], lo[0] + span[0]), ylim=(lo[1], lo[1] + span[1]))
        ax.set_zlim(lo[2], lo[2] + span[2])
        ax.set_box_aspect(tuple(span))
        ax.set_axis_off()
        return ax
