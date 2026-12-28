"""Waves through a finite number of cells: the transmission of a row, and where the power of a
wave goes.

A band gap is a property of the endless medium. What is built has a few cells, in which the
wave of a gap decays by ``exp(-kappa L)`` per cell without vanishing, resonances of the whole
row, and two ends that reflect. A row of ``N`` cells side by side along an axis (one cell
repeated, or cells that differ: a graded row) is solved exactly from the dynamic stiffness of
each cell on its two faces (:mod:`morphogen.homogenization.condensed`): with ``Z_n`` the
stiffness that all that lies beyond the section ``n`` opposes to it,

    Z_(n-1) = D_LL - D_LR (D_RR + Z_n)^(-1) D_RL,    q_n = -(D_RR + Z_n)^(-1) D_RL q_(n-1),

from the far end (``Z_N = 0``: free) to the near one. The cost is that of one cell, whatever
their number.

**A row shaken at its base** (:func:`row_transmissibility`): the first section moves by a unit
displacement along a direction, the last one is free or held. The motion of each section and,
at the free end, the transmissibility, ``20 log10 |u_N / u_0|`` in decibels: that of a mount or
of a metamaterial beam on a shaker. For cells symmetric about their middle whose sections move
in one way (a wave normal to layers), it is ``1 / cosh(kappa N L)``.

**A wave met by the row** (:func:`row_scattering`): the row lies between two uniform
half-spaces (or beams) that continue its end sections. The incident wave of the first one is
partly reflected and transmitted, and dissipated in the cells:

    reflected + transmitted + sum of the dissipated shares of the cells = 1,

each a share of the incident power. The power through a section is ``omega / 2 Im(q_n^H Z_n
q_n)``, so that the share of a cell is the difference between its two sections.

**Cells with piezoelectric patches** (``electrodes``, ``shunts``:
:mod:`morphogen.homogenization.shunts`) turn part of this power into electricity. That of the load
resistances of their circuits is counted apart (``harvested``), what is left being dissipated. A
cell is condensed once whatever the circuits that close it, so that a row whose circuits differ
from cell to cell (a graded row) costs no more.

**Cells under load**: :func:`~morphogen.homogenization.loaded_waves.loaded_cell` gives a cell at a
state of a loading path in finite strains, which :func:`row_transmissibility` takes in place of a
mesh.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
from scipy.spatial import cKDTree

from morphogen.homogenization.condensed import (
    CondensedCell,
    Lead,
    LoadedCell,
    cell_mesh,
    direction_of,
)
from morphogen.homogenization.shunts import Shunt, wired_cell

ENDS = ("free", "held")


@dataclass
class RowTransmissibility:
    """The harmonic motion of a row of cells whose first section moves by a unit displacement
    along ``direction``: ``motion`` (frequencies x sections x 3), the complex mean displacement
    of each section, the base first; ``dissipated`` (frequencies x cells), the mean power
    dissipated in each cell for that unit displacement, and ``harvested`` that of the load
    resistances of its shunts; ``voltages`` (frequencies x cells x pairs of electrodes)."""

    frequencies: np.ndarray
    direction: np.ndarray
    motion: np.ndarray
    dissipated: np.ndarray
    period: np.ndarray
    harvested: np.ndarray
    voltages: np.ndarray

    @property
    def n_cells(self) -> int:
        return self.motion.shape[1] - 1

    @property
    def transmissibility(self) -> np.ndarray:
        """``|u_n . d| / |u_0 . d|`` of each section (frequencies x sections)."""
        return np.abs(self.motion @ self.direction)

    @property
    def decibels(self) -> np.ndarray:
        """``20 log10`` of the transmissibility of the last section."""
        return 20.0 * np.log10(np.maximum(self.transmissibility[:, -1], 1e-300))

    def attenuated(self, decibels: float = 0.0) -> list[tuple[float, float]]:
        """The intervals of the frequencies at which the last section moves less than the base
        by at least ``decibels``."""
        return _intervals(self.frequencies, self.decibels <= -abs(float(decibels)))

    def plot(self, ax=None, *, scale: float = 1.0, xlabel: str = "angular frequency", **options):
        """The transmissibility of the end of the row in decibels against the frequency (times
        ``scale``)."""
        ax = _axes(ax)
        ax.axhline(0.0, color="0.6", lw=0.8)
        ax.plot(self.frequencies * scale, self.decibels, **options)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"transmissibility over {self.n_cells} cells (dB)")
        return ax


@dataclass
class RowScattering:
    """The shares of the power of a wave that meets a row of cells between two uniform media:
    ``reflected``, ``transmitted`` (frequencies), ``dissipated`` and ``harvested``, that of the
    load resistances of the shunts (frequencies x cells); ``motion`` (frequencies x sections x
    3) the complex mean displacement of each section for an incident wave of unit mean
    displacement along its direction, ``voltages`` (frequencies x cells x pairs of electrodes)
    those of the electrodes and ``power`` that of this wave; ``wavenumber`` its wavenumber."""

    frequencies: np.ndarray
    wavenumber: np.ndarray
    reflected: np.ndarray
    transmitted: np.ndarray
    dissipated: np.ndarray
    motion: np.ndarray
    period: np.ndarray
    harvested: np.ndarray
    voltages: np.ndarray
    power: np.ndarray

    @property
    def n_cells(self) -> int:
        return self.motion.shape[1] - 1

    @property
    def balance(self) -> np.ndarray:
        """The sum of the shares: one."""
        absorbed = self.dissipated + self.harvested
        return self.reflected + self.transmitted + absorbed.sum(axis=1)

    @property
    def insertion_loss(self) -> np.ndarray:
        """``-10 log10`` of the transmitted share, in decibels."""
        return -10.0 * np.log10(np.maximum(self.transmitted, 1e-300))

    def plot(self, ax=None, *, scale: float = 1.0, xlabel: str = "angular frequency"):
        """The shares stacked against the frequency (times ``scale``)."""
        ax = _axes(ax)
        shares = [("transmitted", self.transmitted, "#4c78a8"),
                  ("harvested", self.harvested.sum(axis=1), "#54a24b"),
                  ("dissipated", self.dissipated.sum(axis=1), "#e45756"),
                  ("reflected", self.reflected, "#bab0ac")]  # fmt: skip
        if not np.any(self.harvested):
            del shares[1]
        x = self.frequencies * scale
        ax.stackplot(x, [np.clip(v, 0.0, None) for _, v, _ in shares],
                     labels=[name for name, _, _ in shares],
                     colors=[c for _, _, c in shares])  # fmt: skip
        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("share of the incident power")
        ax.legend(loc="best", fontsize=8)
        return ax


def _axes(ax):
    if ax is None:
        from matplotlib.figure import Figure

        ax = Figure(figsize=(5.6, 4.0), layout="constrained").subplots()
    return ax


def _intervals(x: np.ndarray, inside: np.ndarray) -> list[tuple[float, float]]:
    """The runs of the points where ``inside`` holds, as ``(first, last)``."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], inside, [False]]).astype(int)))
    return [(float(x[a]), float(x[b - 1])) for a, b in edges.reshape(-1, 2)]


class _Row:
    """The cells of a row, those that are the same condensed once: ``cells``, the ``sequence``
    of their numbers along the row, and the ``links``, the number of the cell and the shunts of
    each (``wires``: the number of the link of each place of the row)."""

    def __init__(self, cells, materials, count, options: dict, what: str):
        several = isinstance(cells, (list, tuple))
        meshes = list(cells) if several else [cells]
        if not meshes:
            raise ValueError(f"{what}: at least one cell")
        electrodes, shunts = options.pop("electrodes"), options.pop("shunts")
        if several and isinstance(electrodes, (list, tuple)):
            if len(electrodes) != len(meshes):
                raise ValueError(f"{what}: electrodes: one entry per cell ({len(meshes)})")
            pairs = list(electrodes)
        else:
            pairs = [electrodes] * len(meshes)
        losses = options.pop("dielectric_losses")
        if all(e is None for e in pairs) and (shunts is not None or losses):
            raise ValueError(f"{what}: shunts and dielectric losses need electrodes")
        order, phases = options.pop("order"), options.pop("phases")
        given = list(materials) if isinstance(materials, (list, tuple)) else [materials]
        if len(given) not in (1, len(meshes)):
            raise ValueError(f"{what}: materials: one mapping, or one per cell ({len(meshes)})")
        given = given * len(meshes) if len(given) == 1 else given
        count = int(count)
        if count < 1:
            raise ValueError(f"{what}: count: at least 1, got {count}")
        self.what = what
        self.cells: list[CondensedCell] = []
        known: dict = {}
        self.sequence = []
        axis = options.pop("axis")
        for sample, m, e in zip(meshes, given, pairs, strict=True):
            key = (id(sample), id(m), id(e))
            if key not in known:
                known[key] = len(self.cells)
                tangents = None if e is None else losses
                loaded = isinstance(sample, LoadedCell)
                if m is None and not loaded:
                    raise ValueError(f"{what}: materials: none for a cell in its natural state")
                if loaded and order is not None and int(order) != sample.mesh.order:
                    raise ValueError(f"{what}: order: that of a loaded cell is that of its path")
                mesh = sample if loaded else cell_mesh(sample, order, phases, what)
                cell, _ = wired_cell(mesh, m, axis, e, None, dielectric_losses=tangents,
                                     what=what, **options)  # fmt: skip
                self.cells.append(cell)
            self.sequence.append(known[key])
        self.sequence *= count
        self._wire(shunts, len(meshes), count)
        self.first, self.last = (self.cells[self.sequence[i]] for i in (0, -1))
        self._match()
        self.periods = np.array([self.cells[i].period for i in self.sequence])

    def _wire(self, shunts, size: int, count: int) -> None:
        """The circuits of the cells of the row: one for all, one per cell of the list or one
        per cell of the row."""
        total = len(self.sequence)
        if shunts is None or isinstance(shunts, Shunt):
            given = [shunts] * total
        else:
            given = list(shunts)
            if len(given) not in (size, total):
                raise ValueError(f"{self.what}: shunts: one for all the cells, or one per cell "
                                 f"({total})")  # fmt: skip
            given = given if len(given) == total else given * count
        self.links: list[tuple] = []
        self.wires = []
        for i, s in zip(self.sequence, given, strict=True):
            cell = self.cells[i]
            if hasattr(cell, "shunts_of"):
                link = (i, cell.shunts_of(s))
            elif s is None or isinstance(shunts, Shunt):
                link = (i, ())
            else:
                raise ValueError(f"{self.what}: shunts: a cell without electrodes has one")
            if link not in self.links:
                self.links.append(link)
            self.wires.append(self.links.index(link))
        self.pairs = max(len(s) for _, s in self.links)

    def _match(self) -> None:
        """The order of the nodes of the faces of each cell that puts them in front of those
        of the first one."""
        reference = self.first
        self.orders = []
        for cell in self.cells:
            size = float(max(np.max(reference.mesh.size), np.max(cell.mesh.size)))
            wrong = f"{self.what}: the faces of neighbouring cells must match, node for node"
            if len(cell.places) != len(reference.places):
                raise ValueError(wrong)
            gap, near = cKDTree(cell.places).query(reference.places)
            if np.any(gap > 1e-7 * size) or np.unique(near).size != near.size:
                raise ValueError(wrong)
            self.orders.append((3 * near[:, None] + np.arange(3)).ravel())

    def blocks(self, omega: float) -> list:
        """The four blocks of each link, on the nodes of the faces of the first cell, and the
        matrix that gives its voltages from the displacements of its two faces."""
        n = self.first.n_face
        reduced = [cell.condense(omega) for cell in self.cells]
        out = []
        for i, shunts in self.links:
            cell, order = self.cells[i], self.orders[i]
            if shunts:
                faces, voltages = cell.close(reduced[i], omega, shunts)
            else:
                faces, voltages = reduced[i], np.zeros((0, 2 * n))
            grid = np.ix_(order, order)
            both = np.concatenate([order, n + order])
            out.append((*(block[grid] for block in cell.split(faces)), voltages[:, both]))
        return out

    def outputs(self, omega: float, blocks: list, sections: list) -> tuple[np.ndarray, np.ndarray]:
        """The voltages of the electrodes of each cell, and the power that the load
        resistances of its circuits take."""
        voltages = np.zeros((len(self.wires), self.pairs), dtype=complex)
        power = np.zeros(len(self.wires))
        for place, link in enumerate(self.wires):
            shunts = self.links[link][1]
            if not shunts:
                continue
            v = blocks[link][4] @ np.concatenate(sections[place : place + 2])
            voltages[place, : v.size] = v
            power[place] = sum(s.harvested(omega, u) for s, u in zip(shunts, v, strict=True) if s)
        return voltages, power

    def sweep(self, blocks: list, end: np.ndarray | None) -> tuple[list, list]:
        """From the far end, of dynamic stiffness ``end`` (None: held): the stiffness ``Z_n``
        beyond each section and the matrices ``G_n`` with ``q_n = G_n q_(n-1)``."""
        n = self.first.n_face
        beyond, gains = [end], []
        for i in reversed(self.wires):
            ll, lr, rl, rr, _ = blocks[i]
            if beyond[0] is None:  # held: no motion of the section
                gain, stiffness = np.zeros((n, n), dtype=complex), ll
            else:
                gain = -sla.solve(rr + beyond[0], rl, check_finite=False)
                stiffness = ll + lr @ gain
            gains.insert(0, gain)
            beyond.insert(0, stiffness)
        return beyond, gains


def _powers(omega: float, sections: list, beyond: list) -> np.ndarray:
    """The mean power that crosses each section towards the far end."""
    return np.array([
        0.0 if z is None else 0.5 * omega * float(np.imag(np.vdot(q, z @ q)))
        for q, z in zip(sections, beyond, strict=True)
    ])  # fmt: skip


def row_transmissibility(
    cells,
    materials,
    frequencies,
    *,
    count: int = 1,
    direction="P",
    end: str = "free",
    axis: int = 0,
    free=(),
    loss_factors=None,
    dtemp: float = 0.0,
    order: int | None = None,
    phases=None,
    integration: str = "full",
    electrodes=None,
    shunts=None,
    dielectric_losses=None,
) -> RowTransmissibility:
    """The motion of a row of cells along ``axis`` whose first face is shaken, at the angular
    ``frequencies``. ``cells``: a cell (a :class:`~morphogen.mesh.tetra.TetMesh` of its box
    whose faces normal to the axis match, or a voxel image) or a list of them, the whole
    repeated ``count`` times; ``materials``: their phases, with densities (one mapping, or one
    per cell of the list). A cell under load
    (:func:`~morphogen.homogenization.loaded_waves.loaded_cell`) brings its own materials:
    ``None``. The faces along the row are periodic (a slab, normal incidence) but
    for those of the axes ``free`` (``"yz"``: a beam). The first face moves as a rigid body by
    a unit displacement along ``direction`` (``"P"``: the axis, ``"S"``: across it, or a
    vector), the last one is ``end`` ``"free"`` or ``"held"``. Viscoelastic phases have their
    complex moduli (at the change of temperature ``dtemp``), those of ``loss_factors``
    (``{phase: eta}``) their moduli times ``1 + i eta``: an undamped row resonates without
    bound. ``order`` 1 or 2: that of the elements (that of the mesh by default).

    Piezoelectric patches (:mod:`morphogen.homogenization.shunts`): ``electrodes``, an
    :class:`~morphogen.homogenization.shunts.Electrodes` or a list of pairs for one cell, an
    entry per cell for a list of cells (None: none); ``shunts``, a
    :class:`~morphogen.homogenization.shunts.Shunt` for all the patches, or a list with an
    entry per cell of the row (None: open circuit; a list for a cell with several pairs);
    ``dielectric_losses`` (``{phase: tan delta}``)."""
    from morphogen.homogenization.harmonic import _frequencies

    what = "row_transmissibility"
    if end not in ENDS:
        raise ValueError(f"{what}: end: among {', '.join(ENDS)}, got {end!r}")
    freqs = _frequencies(frequencies)
    options = {"axis": axis, "free": free, "loss_factors": loss_factors, "dtemp": dtemp,
               "integration": integration, "order": order, "phases": phases,
               "electrodes": electrodes, "shunts": shunts,
               "dielectric_losses": dielectric_losses}  # fmt: skip
    row = _Row(cells, materials, count, options, what)
    n = row.first.n_face
    d = direction_of(direction, row.first.axis, what)
    motion = np.zeros((freqs.size, len(row.sequence) + 1, 3), dtype=complex)
    dissipated = np.zeros((freqs.size, len(row.sequence)))
    harvested = np.zeros_like(dissipated)
    voltages = np.zeros((*dissipated.shape, row.pairs), dtype=complex)
    base = np.tile(d, n // 3).astype(complex)
    for i, omega in enumerate(freqs):
        stop = np.zeros((n, n), dtype=complex) if end == "free" else None
        blocks = row.blocks(omega)
        beyond, gains = row.sweep(blocks, stop)
        sections = [base]
        for gain in gains:
            sections.append(gain @ sections[-1])
        motion[i] = [row.first.mean(q) for q in sections]
        voltages[i], harvested[i] = row.outputs(omega, blocks, sections)
        dissipated[i] = -np.diff(_powers(omega, sections, beyond)) - harvested[i]
    return RowTransmissibility(freqs, d, motion, dissipated, row.periods, harvested, voltages)


def row_scattering(
    cells,
    materials,
    frequencies,
    *,
    count: int = 1,
    incident="P",
    axis: int = 0,
    free=(),
    loss_factors=None,
    dtemp: float = 0.0,
    order: int | None = None,
    phases=None,
    integration: str = "full",
    electrodes=None,
    shunts=None,
    dielectric_losses=None,
) -> RowScattering:
    """The shares of the power of a wave reflected, transmitted and dissipated by a row of
    cells along ``axis``, at the angular ``frequencies``. The row lies between two uniform
    media, half-spaces or half-beams, that continue the sections of its two ends, of their
    phases without their losses: end the row by cells whose faces are those of the medium
    around it, in their natural state. ``incident``: the wave that comes from the first medium, by the direction of its
    motion (``"P"``: along the axis, ``"S"`` or a vector: across it, the bending of a beam) or
    by its number among those that propagate (from 0, by decreasing wavenumber). The other
    arguments are those of :func:`row_transmissibility`."""
    from morphogen.homogenization.harmonic import _frequencies

    what = "row_scattering"
    freqs = _frequencies(frequencies)
    options = {"axis": axis, "free": free, "loss_factors": loss_factors, "dtemp": dtemp,
               "integration": integration, "order": order, "phases": phases,
               "electrodes": electrodes, "shunts": shunts,
               "dielectric_losses": dielectric_losses}  # fmt: skip
    row = _Row(cells, materials, count, options, what)
    leads = [Lead(row.first, 0), Lead(row.last, 1)]
    order_last = row.orders[row.sequence[-1]]
    size = freqs.size
    motion = np.zeros((size, len(row.sequence) + 1, 3), dtype=complex)
    dissipated = np.zeros((size, len(row.sequence)))
    harvested = np.zeros_like(dissipated)
    voltages = np.zeros((*dissipated.shape, row.pairs), dtype=complex)
    reflected, transmitted, powers = np.zeros(size), np.zeros(size), np.zeros(size)
    wavenumber = np.zeros(size, dtype=complex)
    for i, omega in enumerate(freqs):
        near, far = (lead.waves(omega) for lead in leads)
        k, shape, traction, power = near.incident(incident)
        z_near = near.impedance(0)
        blocks = row.blocks(omega)
        beyond, gains = row.sweep(blocks, far.impedance(1)[np.ix_(order_last, order_last)])
        # the first section: the wave, those that it reflects, and the row
        q = sla.solve(z_near + beyond[0], z_near @ shape - traction, check_finite=False)
        sections = [q]
        for gain in gains:
            sections.append(gain @ sections[-1])
        back = q - shape
        through = _powers(omega, sections, beyond) / power
        reflected[i] = 0.5 * omega * float(np.imag(np.vdot(back, z_near @ back))) / power
        transmitted[i] = through[-1]
        voltages[i], taken = row.outputs(omega, blocks, sections)
        harvested[i], powers[i] = taken / power, power
        dissipated[i] = -np.diff(through) - harvested[i]
        motion[i] = [row.first.mean(q) for q in sections]
        wavenumber[i] = k
    return RowScattering(freqs, wavenumber.real, reflected, transmitted, dissipated, motion,
                         row.periods, harvested, voltages, powers)  # fmt: skip
