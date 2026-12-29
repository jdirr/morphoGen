Steel sheets with a corrugated track hardened by laser against their tests (Wang 2022):
`validation.corrugated_sheets` holds the force curves of six samples and the strain maps of three,
read off the figures of the thesis, and computes both by finite elements. The laws of the thesis
give the maps to about 0.5 % of strain, up to a mean strain of 6 %; the measured forces are 1.15 to
1.22 times the computed ones, which the track alone cannot explain ([theory
notes](../docs/theory.md) §440; [laser treatment](../docs/laser.md);
`examples/corrugated_sheets.py`).
