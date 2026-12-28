Slip resistances that depend on the size of the grains along each slip direction
(`crystal_plasticity: {hall_petch: {k, lengths, cells}}`, `HallPetch`; [theory
notes](../docs/theory.md) §353): Hall and Petch's law with the mean chord of an elongated grain
along the direction, or of the solidification cells of a printed alloy, in the finite
elements and the FFT solver; and the yield stress in tension of a textured polycrystal
between the bounds of Sachs and Taylor (`morphogen.homogenization.polycrystal_yield`).
