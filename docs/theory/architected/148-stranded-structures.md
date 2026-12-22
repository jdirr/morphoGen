# 148. Stranded structures: strands and ropes of helical wires (`models.strand`)

A strand is laid layer upon layer from its axis out (`strand`): the layer $k$ holds $n_k$
wires of radius $r_k$ whose centrelines are helices of radius $R_k$ and lay length $p_k$
about the axis, right-handed (Z lay) or left-handed (S lay), the wire $j$ at the angle
$\varphi_k + 2\pi j/n_k \pm 2\pi z/p_k$ at the height $z$; a first layer of one wire is the
straight core. The lay angle $\alpha_k$ between a wire and the axis has $\tan\alpha_k = 2\pi
R_k/p_k$ (or gives the lay length, `lay_angle`); across the axis the section of a wire is
about an ellipse of half axes $r_k$ and $r_k/\cos\alpha_k$ (Costello 1990).

**Radii.** Unless it is given, a layer lies on the layers below: the smallest $R_k$ at
which its wires enter neither the wires below nor each other. Two helices on coaxial
cylinders are nowhere closer than the difference of their radii,
$|x_a - x_b|^2 = R_a^2 + R_b^2 - 2R_aR_b\cos(\theta_a - \theta_b) + (z_a - z_b)^2 \ge (R_a -
R_b)^2$, and helices of different lay lengths or directions cross, where they are that
close: a wire of a crossing layer lies on the envelope of the layer below, $R_k = R_j + r_j +
r_k$. Helices of the same lay (equal lay: the parallel-lay strands of Seale, Warrington,
filler wires) share a screw symmetry and keep their distance, the least over the shift $u$
along the axis of
$$
d^2(u) = R_a^2 + R_b^2 - 2R_aR_b\cos(\delta + 2\pi u/p) + u^2
$$
($\delta$ the angle between them at a height; $|u| \le R_a + R_b$ beyond which $u^2$
alone exceeds $d^2(0)$): sampled and refined by Newton's method; a wire sinks into the
valley between two wires below, to the radius where it touches them, and the wires of a
layer touch side by side (a closed layer) where two neighbours, $2\pi/n_k$ apart, are $2
r_k$ apart ($r_k/\sin(\pi/n_k)$ when straight, farther when laid). The status of each layer
says which condition holds it; given radii report the depth by which the wires enter each
other (the mechanics separates them, §150).

**Period.** A layer is invariant under the screw motion of a translation $p_k/n_k$ and a
turn of $2\pi/n_k$, its cross-section under the translation alone: in a cell periodic
along the axis, of length $L$, the lay length of each group of layers of one lay becomes $g
L/m$ ($g$ the greatest common divisor of their numbers of wires, $m$ the nearest whole
number), within `tolerance` of the one asked for (the groups of equal lay stay equal), and
the wires that leave the cell at one face enter it at the other as other wires of their
layer. `cell_length` gives the shortest cell within a tolerance (for a 1+6+12 strand of lay
lengths 20 and 35: $7 \times 20/6 = 8 \times 35/12 = 23.33$, exact).

**Ropes.** In a rope (`wire_rope`) $n_s$ strands are laid about a core strand (or none),
the axis of each a helix of radius $R_s$ and lay length $P$ about the axis of the rope, and
each wire a helix about the axis of its strand in the Frenet frame $(T, N, B)$ of that
helix: $W = S + R(\cos\psi\,N + \sin\psi\,B)$, $\psi = \psi_0 + 2\pi\sigma/p$, $\sigma$ the
arc length of the axis of the strand (Lee 1991; Elata, Eshel & Jayatilaka 2004: the
nested helices). The strands lie on the core (their envelopes touching it) or close side
by side as the wires of a layer do, their envelopes for wires. Periodic along the axis,
after the period $P/n_s$ each strand is the next one: the lay lengths of its layers along
its own axis become whole fractions of the length of that axis in the cell, $n_k (L/\cos
\alpha_s)/m$.

**Wires and measures.** Each wire is a polyline along its centreline whose chords sag by
less than a thousandth of its radius, its tube the union of the capsules of its segments:
the signed distance to it is that to the polyline less the radius, exact within the sag,
the pieces of a wire that leaves the cell joining the next wire across the face. The phase
of a wire is that of its layer (the core 1, the next layers 2, 3...; `merge`: all 1), the
matrix 0; each segment a label, the axis 3 of its material along it and the axis 1 toward
the axis of the strand (anisotropic wires: the fibres of synthetic ropes). The volume of a
tube is $\pi r^2$ times its length, that of a helix $1/\cos\alpha$ times the length of the
axis: the area of the metal across the axis is $\sum_k n_k\pi r_k^2/\cos\alpha_k$, its share
of the circle of the envelope the fill factor, and the volume fraction of a cell that area
over the area of the cross-section of the cell.

Validated in `tests/test_strand.py`: straight wires packed hexagonally; the closure of a
layer, its neighbours at twice the radius of their wires; a crossing layer on the envelope
below; the outer wires of a Seale strand in the valleys, at the sum of the radii from the
wires below to $10^{-6}$; given radii and their overlaps; lay angles; periodic lay lengths
and the shortest cells; the distances to the wires of a 1+6+12 strand against the exact
distances to its helices (within the sag, $5\times 10^{-4}$ of the radius); the voxels
against the area of its metal (0.5 %); a rope.
