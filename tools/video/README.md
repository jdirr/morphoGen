# The demonstration video

A video of 2 min 2 s that shows what morphoGen does on four studies, for
LinkedIn and other feeds: 1080 x 1350 pixels (4:5, the shape that takes the most room in a feed
on a phone), 30 frames per second, H.264, without sound (feeds play videos muted, so
every word is on the screen).

```bash
python tools/video/make_video.py                  # tools/video/out/morphogen.mp4 and cover.png
python tools/video/make_video.py --skip-capture   # compose again from the frames kept
python tools/video/make_video.py --cases cox      # capture one case again, then compose
python tools/video/compose.py tools/video/out/frames tools/video/out/terminal.json --slow 1.0
```

The video plays 1.35 times slower than the clock of the capture (`compose.py --slow`, the
pace chosen: every motion, caption and transition on the slower clock; 1.5 at first, then
10 % faster); the scrolls and the turning 3D views are captured at 45 frames per second of
that clock, so that they stay smooth when slowed.

It needs Node.js with Playwright and its Chromium (as `docs/tutorials/make_screenshots.py`),
ffmpeg, Pillow and NumPy; the fonts Inter and JetBrains Mono when they are installed
(DejaVu otherwise). The run takes about twenty minutes, most of it in the computations
of the four cases (the design of the particles, a fatigue cycle, a crystal plasticity
path). `tools/video/out/` is not
kept by git. The interface shows its version in its header: make the video from the
version that is released, as the cases use what that version has.

## How it is made

* `capture.js` drives the interface of a fresh `morphogen gui` (port 8765, the address
  the video shows) and takes a screenshot each time the page changes: typing, scrolling,
  a result, each step of a turning 3D view. It writes, for each shot, the key frames of
  a camera (where to look in the page, and how close) and of the pointer, the clicks and
  the captions.
* `make_video.py` starts a server for each case, runs its capture, runs the commands of
  the terminal for real (a template and the run of an RVE study) and keeps their outputs.
* `compose.py` draws every frame: the screenshots in a window, the camera eased between
  its key frames, a pointer with its clicks, the captions; the gallery, the title, the
  terminal and the closing card; ffmpeg encodes them. `--still T` writes one frame.

Nothing on the screen is mocked up: the page is that of the interface, the numbers its
results, the terminal shows what the commands printed. The waits of the computations are
cut from the video, and a badge tells how long each took ("computed in 39 s"); the drawing
of the 3D views, slow only in the software rendering of a headless browser, is cut
without one.

## The storyboard

| Time | Shot | On the screen |
|---|---|---|
| 0:00 | Gallery | 48 renders of the gallery; "N models of microstructures" (N, the rows of the tables of `docs/models.md`: 140 in 1.5.0), "Lattices, composites, polycrystals: four studies, start to finish." |
| 0:05 | Title | The logo, "morphoGen", "Virtual microstructures for the mechanics and physics of materials" |
| 0:08 | Case 1 · Additive manufacturing | "A lattice for laser powder bed fusion": a rhombic dodecahedron lattice typed in, generated, turned in 3D; "Printable by laser powder bed fusion?": the checks of the process (walls, pores, closed cavities, drainage, loose pieces, overhangs, struts), "Yes: every strut self-supporting, no trapped powder", read from its findings, and the sections of the part through its middle (the map of the voxels at fault, none here); "Where would fatigue cracks start?": Ti-6Al-4V from the library, a cycle along z by FFT, Crossland's criterion, its utilization in 3D |
| 0:37 | Case 2 · Conductive composites | "Fillers clustered in a polymer: a Cox model" (seed 27: 402 particles in aggregates, 0.09 to 0.10 in every direction), turned in 3D; "Optimized particle by particle: each moved, kept or removed whole": a topology optimization whose variables are the particles, kept or removed and moved whole (*the units move too*, hard cores of 0.9: their centres 0.9 of the sum of their radii apart at least), for the largest conductivity along x (1, -, -) on 48³ voxels, drawn live (a time-lapse of the run: 9 minutes for the render of 1.5.0, 22 on a slower machine); "Moved into chains along x: 74% as conductive as straight rods": the share of the bound of Wiener (straight rods of the same volume along x) that the particles kept reach, computed from the conductivities on the grid twice as fine (the necks between particles resolved better: 68% on the grid of the design) and the volume of the result, the capture stopping if they do not conduct 2.5 times more along x than across, then the particles kept, turned in 3D |
| 1:04 | Case 3 · Textile composites | "A 3D orthogonal weave: warp, weft and binders", turned in 3D; "A crack grows, deflected by the yarns": the crack propagation on remeshed sections |
| 1:20 | Case 4 · Polycrystals | "Read an orientation map (EBSD)": the map that comes with morphoGen, its grains and pole figures; "Rebuilt in 3D with the measured texture": a Voronoi polycrystal; "Pulled: crystal plasticity, grain by grain": its stress in 3D |
| 1:43 | And also | "Prefer scripts? The command line": `morphogen template`; "How large must your sample be?": `morphogen run` of an RVE study, the sizes for 1 % and 5 % lit |
| 1:53 | Closing | "Free and open source." "Try it on your materials, tell me what is missing." `pip install morphogen`, the installers, the documentation and the code |

The orientation map of case 4 is the demonstration map of morphoGen (`ebsd_map.ctf`, a
section of a polycrystal as an acquisition would give it), not a measured one: the
captions do not name a material. The captions are in `capture.js` (the cases; the verdict
of case 1 and the share of the bound of case 2 are read from their results) and
`compose.py` (`timeline()` for the gallery, `Title`, `Closing`); the commands of the
terminal in `make_video.py`.
