# 332. The tests of delamination against their closed forms and against the experiments (`laminates.delamination`, `validation.delamination`)

**The specimens.** Two arms of a ply each (or a layup whose middle delaminates), a
precrack from `x = 0`, elements of `size` along the way of the delamination and coarser
elsewhere: the *double cantilever beam* (mode I; ASTM D5528) opened by hinges on the faces
of its precrack, free to turn (fixing both faces of an arm in `x` clamps its end: three
times too stiff); the *end-notched flexure* (mode II; ASTM D7905) on supports `2L` apart,
pushed down at mid-span; the *mixed-mode bending* test (Reeder and Crews 1990; ASTM D6671)
whose lever of length `c` pulls the end of the upper arm by `c/L` and pushes the mid-span
by `(c + L)/L` per unit force `P` of the lever, dead loads followed past the peak under the
control of the dissipation.

**Closed forms.** The corrected beam theory of the double cantilever beam (Williams 1989):
`P = B √(G E₁₁ h³/12)/(a + χh)`, `δ = 2P (a + χh)³/(3 E₁₁ I)`, `χ = √(E₁₁/(11 G₁₃) (3 −
2 (Γ/(1 + Γ))²))`, `Γ = 1.18 √(E₁₁ E₂₂)/G₁₃`; the end-notched flexure (Russell and Street
1985): `G_II = 9 P² a²/(16 B² E₁₁ h³)`, the compliance `(2L³ + 3a³)/(8 E₁₁ B h³)`; the
mixed-mode bending test (Reeder and Crews 1990): `P_I = P (3c − L)/(4L)`, `P_II = P (c +
L)/L`, `G_I = 12 P_I² a²/(B² h³ E₁₁)`, `G_II = 9 P_II² a²/(16 B² h³ E₁₁)`, so the lever of a
ratio `G_II/G_T` is `c = L (1 + q)/(3 − q)`, `q = √(¾ (1 − ratio)/ratio)`; the toughness of
Benzeggagh and Kenane, `G_c = G_Ic + (G_IIc − G_Ic) (G_II/G_T)^η`.

**Against the closed forms.** The levers for 20, 50 and 80 % of mode II with `L = 51`:
109.9, 44.6, 28.6 mm (Camanho and Dávila's models: 109.4, 44.4, 28.4); `η` fitted to their
toughness by least squares on `G_c`, 2.284 (theirs 2.284; on the logarithms, 1.27). The
double cantilever beam of AS4/PEEK with elements of 1 mm (the strength of the interface
lowered after Turon et al. to keep three elements in its cohesive zone): its compliance
3.3 % stiffer than the corrected beam theory before the crack grows, its peak within 5 %,
the force at each crack length within 9 % as the elements break one after the other (3 %
on average), and the energy dissipated `G_Ic B Δa` within 5 %.

**Against the experiments** (`validation.delamination`; Camanho and Dávila 2002,
NASA/TM-2002-211737, their Tables 1 to 5): AS4/PEEK, 102 × 25.4 mm, arms of 1.56 mm, the
bilinear law of the paper (`K = 10⁶`, `T = 80`, `S = 100` MPa, `G_Ic = 0.969`, `G_IIc =
1.719` kJ/m², `η` fitted), elements of 0.5 mm, the largest load before the crack reaches
the mid-span:

| test | precrack (mm) | `G_c` (kJ/m²) | measured (N) | morphoGen (N) | error | Camanho & Dávila 2002 | 2003 (journal) |
|---|---|---|---|---|---|---|---|
| DCB (mode I) | 32.9 | 0.969 | 147.11 | 141.46 | −3.8 % | +4.2 % | +5.6 % |
| MMB 20 % (lever 109.4) | 33.7 | 1.103 | 108.09 | 91.45 | −15.4 % | −19.6 % | −7.6 % |
| MMB 50 % (44.4) | 34.1 | 1.131 | 275.35 | 257.91 | −6.3 % | −14.1 % | −0.3 % |
| MMB 80 % (28.4) | 31.4 | 1.376 | 518.66 | 468.93 | −9.6 % | −7.5 % | −3.2 % |
| ENF (mode II) | 39.3 | 1.719 | 733.96 | 727.56 | −0.9 % | −5.2 % | −5.0 % |

These are under the dissipation of Verhoosel et al. (2009) (§333); under the secant measure
the peaks were within 1 % of these (140.12, 92.05, 258.12, 468.91, 728.42 N), but the
bending tests had to switch early, the mixed-mode bending at 20 % refused 58 steps and
returned 19 times to the forces, and the end-notched flexure divided 115 steps (45 now).
The journal version of the paper (Camanho, Dávila and de Moura 2003) used a finer model,
150 interface elements along the specimens and 4 across, closer to the tests at 20 and
80 %; morphoGen's models have one element across. The double cantilever beam of T300/977-2
(150 × 20 mm, arms of 1.98 mm, precrack 55 mm, `G_Ic = 0.268`, `T = 45` MPa) peaks at
55.15 N, as the corrected beam theory (55.1 N); Morais et al. measured 62.52 N and Camanho
and Dávila's model gave 63.11 N, a toughness of about 0.35 kJ/m² by the beam theory. The
runs take 9 s to 3 min.

*Limits.* The paths of the bending tests still divide some steps (the counts are in
`result.path.info`) and may end where no step converges once the crack has passed under the
nose (`info["stopped"]`); the peaks are read before that. The delaminations run along the interfaces given
(no migration between plies, no cohesive segments in the plies: Remmers' chapter 5). The
tangent of the interfaces neglects the turning of their frame. Plies are elastic.
