# The demonstration video

A video of about 65 seconds that shows what morphoGen does, for LinkedIn and other
feeds: 1080 x 1350 pixels (4:5, the shape that takes the most room in a feed on a
phone), 30 frames per second, H.264, without sound (feeds play videos muted, so every
word is on the screen).

```bash
python tools/video/make_video.py                  # tools/video/out/morphogen.mp4 and cover.png
python tools/video/make_video.py --skip-capture   # compose again from the frames kept
```

It needs Node.js with Playwright and its Chromium (as `docs/tutorials/make_screenshots.py`),
ffmpeg, Pillow and NumPy; the fonts Inter and JetBrains Mono when they are installed
(DejaVu otherwise). The run takes about five minutes: the capture of the interface
three, the composition two. `tools/video/out/` is not kept by git.

## How it is made

* `capture.js` drives the interface of a fresh `morphogen gui` (port 8765, the address
  the video shows) and takes a screenshot each time the page changes: typing, scrolling,
  a result, each step of a turning 3D view. It writes, for each shot, the key frames of
  a camera (where to look in the page, and how close) and of the pointer, the clicks and
  the captions.
* `make_video.py` starts the server, runs the capture, runs the commands of the terminal
  for real (`pip install morphogen` in a new environment, then a template, a run and the
  scripts of a job array) and keeps their outputs.
* `compose.py` draws every frame: the screenshots in a window, the camera eased between
  its key frames, a pointer with its clicks, the captions; the gallery, the title, the
  terminal and the closing card; ffmpeg encodes them. `--still T` writes one frame.

Nothing on the screen is mocked up: the page is that of the interface, the numbers its
results, the terminal shows what the commands printed (the output of `pip install` cut
to its last line). The waits of the computations are cut from the video, and a badge
tells how long each took ("computed in 48 s").

## The storyboard

| Time | Shot | On the screen |
|---|---|---|
| 0:00 | Gallery | 48 renders of the gallery; "139 models of microstructures", "Generate them, simulate them, check they can be printed." |
| 0:04 | Title | The logo, "morphoGen", "Virtual microstructures for the mechanics and physics of materials", "Python package · command line · graphical interface" |
| 0:07 | 1 · CREATE | "Pick one of 139 models": the filter finds the gyroid (`tpms`); "Set its parameters": volume fraction 0.25; "Generate it": its sections |
| 0:15 | 2 · SEE | "Turn it in 3D": the void hidden, the gyroid turned |
| 0:21 | 3 · SIMULATE | "Compute its properties": sent to Linear homogenization, FFT on 96³ voxels; "See where the stress goes": the von Mises stress on the sheet, in 3D |
| 0:32 | 4 · PRINT | "Check it can be printed": a part of 20 mm filled with the gyroid, STEP files asked, its verdict; "Get its STL, 3MF and STEP files" |
| 0:40 | 5 · AND MORE | "Plasticity, fracture, lattices, waves...": the tabs of Simulate |
| 0:45 | 6 · AUTOMATE | "Prefer the command line?": `pip install morphogen`, `morphogen template`; "How large must your sample be?": `morphogen run` of an RVE study, the sizes for 1 % and 5 % lit; "Run it on a cluster in one line": `morphogen submit` |
| 0:59 | Closing | "Free and open source." "Try it on your materials, tell me what is missing." `pip install morphogen`, the installers, the documentation and the code |

The captions are in `capture.js` (the interface) and `compose.py` (`timeline()` for the
gallery, `Title`, `Closing`); the commands of the terminal in `make_video.py`.
