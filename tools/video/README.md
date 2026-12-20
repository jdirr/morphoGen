# The demonstration video

A video of about two minutes that shows what morphoGen does on four studies, for
LinkedIn and other feeds: 1080 x 1350 pixels (4:5, the shape that takes the most room in a feed
on a phone), 30 frames per second, H.264, without sound (feeds play videos muted, so
every word is on the screen).

```bash
python tools/video/make_video.py                  # tools/video/out/morphogen.mp4 and cover.png
python tools/video/make_video.py --skip-capture   # compose again from the frames kept
python tools/video/make_video.py --cases cox      # capture one case again, then compose
python tools/video/compose.py tools/video/out/frames tools/video/out/terminal.json --slow 1.0
```

The video plays 1.5 times slower than the clock of the capture (`compose.py --slow`, the
pace chosen: every motion, caption and transition on the slower clock); the scrolls and
the turning 3D views are captured at 45 frames per second of that clock, so that they
stay smooth when slowed.

It needs Node.js with Playwright and its Chromium (as `docs/tutorials/make_screenshots.py`),
ffmpeg, Pillow and NumPy; the fonts Inter and JetBrains Mono when they are installed
(DejaVu otherwise). The run takes about fifteen minutes, most of it in the computations
of the four cases (a fatigue cycle, a crystal plasticity path). `tools/video/out/` is not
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
| 0:00 | Gallery | 48 renders of the gallery; "139 models of microstructures", "Lattices, composites, polycrystals: four studies, start to finish." |
| 0:06 | Title | The logo, "morphoGen", "Virtual microstructures for the mechanics and physics of materials" |
| 0:09 | Case 1 · Additive manufacturing | "A lattice for laser powder bed fusion": a rhombic dodecahedron lattice typed in, generated, turned in 3D; "Printable? Walls and overhangs checked": its printability; "Where would fatigue cracks start?": Ti-6Al-4V from the library, a cycle along z by FFT, Crossland's criterion, its utilization in 3D |
| 0:39 | Case 2 · Conductive composites | "Fillers clustered in a polymer: a Cox model"; "Optimized for a conductivity 2.7 times higher along x": a topology optimization started from the clusters to a target conductivity tensor, drawn live |
| 1:01 | Case 3 · Textile composites | "A 3D orthogonal weave: warp, weft and binders", turned in 3D; "A crack grows, deflected by the yarns": the crack propagation on remeshed sections |
| 1:19 | Case 4 · Polycrystals | "Read an orientation map (EBSD)": the map that comes with morphoGen, its grains and pole figures; "Rebuilt in 3D with the measured texture": a Voronoi polycrystal; "Pulled: crystal plasticity, grain by grain": its stress in 3D |
| 1:44 | And also | "Prefer scripts? The command line": `morphogen template`; "How large must your sample be?": `morphogen run` of an RVE study, the sizes for 1 % and 5 % lit |
| 1:55 | Closing | "Free and open source." "Try it on your materials, tell me what is missing." `pip install morphogen`, the installers, the documentation and the code |

The orientation map of case 4 is the demonstration map of morphoGen (`ebsd_map.ctf`, a
section of a polycrystal as an acquisition would give it), not a measured one: the
captions do not name a material. The captions are in `capture.js` (the cases; the factor
of case 2 is read from its result) and `compose.py` (`timeline()` for the gallery, `Title`,
`Closing`); the commands of the terminal in `make_video.py`.
