"""The demonstration video of morphoGen, made again from the code of this checkout.

    python tools/video/make_video.py                 # tools/video/out/morphogen.mp4
    python tools/video/make_video.py --skip-capture  # compose again from the frames kept

Starts ``morphogen gui`` on the port of its default (8765: the address the video shows),
drives four case studies in its page with tools/video/capture.js, each in a fresh session
(Node.js and Playwright, with its Chromium: a developer's tool, not a dependency of
morphoGen), runs the commands of the terminal segment for real (their outputs are those
printed here), then composes and encodes the video with tools/video/compose.py (Pillow,
NumPy and ffmpeg). About fifteen minutes: a lattice printed and judged in fatigue, a Cox
model optimized for a target conductivity, a crack through a 3D weave, an orientation map
and its polycrystal in crystal plasticity; the terminal runs an RVE study.

The text on the screen (captions, hook, closing card) is in compose.py and capture.js.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
PORT = 8765


def free(port: int, wait: float = 15.0) -> bool:
    """Whether the server can take the port, as it binds it (SO_REUSEADDR: a port left in
    TIME_WAIT by the server of the previous case is free), waiting a little for it."""
    end = time.monotonic() + wait
    while True:
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return True
            except OSError:
                if time.monotonic() > end:
                    return False
        time.sleep(0.5)


#: The cases of capture.js, each captured in a fresh session of the interface (its own
#: workspace), in the order of the video
CASES = ("am", "cox", "woven", "ebsd")


def capture(frames: Path, cases=CASES) -> None:
    node = shutil.which("node")
    if node is None:
        raise SystemExit("Node.js (with Playwright) drives the page: not found")
    if set(cases) == set(CASES) and frames.exists():
        shutil.rmtree(frames)
    frames.mkdir(parents=True, exist_ok=True)
    for case in cases:  # the frames of a case captured again
        for old in frames.glob(f"{case}_*.png"):
            old.unlink()
    env = dict(os.environ)
    if "NODE_PATH" not in env:  # a Playwright installed globally (npm install -g playwright)
        root = subprocess.run(["npm", "root", "-g"], capture_output=True, text=True).stdout.strip()
        if root:
            env["NODE_PATH"] = root
    for case in cases:
        port = PORT if free(PORT) else 0
        if port == 0:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            print(f"port {PORT} is taken: the video will show port {port}")
        url = f"http://127.0.0.1:{port}/"
        # a fresh session, so that the workspace holds only the items of the case
        command = [sys.executable, "-m", "morphogen", "gui", "--port", str(port), "--no-browser"]
        server = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(120):
                try:
                    urllib.request.urlopen(url + "api/info", timeout=2).read()
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                raise SystemExit("the interface did not start")
            run_case = [node, str(HERE / "capture.js"), url, str(frames), case]
            subprocess.run(run_case, check=True, env=env)
        finally:
            server.terminate()
            server.wait(timeout=20)


def run(command: list[str], cwd: Path) -> tuple[list[str], float]:
    t = time.perf_counter()
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    seconds = time.perf_counter() - t
    if done.returncode:
        raise SystemExit(f"{' '.join(command)} failed:\n{done.stdout}\n{done.stderr}")
    lines = (done.stdout + done.stderr).rstrip().splitlines()
    return lines, seconds


def terminal(path: Path) -> None:
    """The commands of the terminal segment, run for real, and their outputs."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        template, _ = run(
            ["morphogen", "template", "rve_voronoi_windows", "-o", "study.yaml"], folder
        )
        report, seconds = run(["morphogen", "run", "study.yaml"], folder)
    # the rows of the report that answer the question of the caption (1 and 5 %, one sample)
    answer = [
        line
        for line in report
        if line.startswith("| volume_fraction |") and "| 1 |" in line and "%" in line
    ]
    script = [
        {"caption": "Prefer scripts? The command line", "kicker": "AND ALSO"},
        {
            "cmd": "morphogen template rve_voronoi_windows -o study.yaml",
            "out": template,
            "after": 0.1,
            "cps": 48,
        },
        {"caption": "How large must your sample be?", "kicker": "AND ALSO"},
        {
            "cmd": "morphogen run study.yaml",
            "out": report,
            "seconds": round(seconds, 1),
            "lines_per_s": 60,
            "after": 2.2,
            "highlight": answer,
            "cps": 40,
        },
    ]
    path.write_text(json.dumps(script, indent=1), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, default=OUT / "morphogen.mp4")
    parser.add_argument("--skip-capture", action="store_true", help="compose from the frames kept")
    parser.add_argument(
        "--cases", nargs="+", choices=CASES, default=CASES, help="capture these cases only"
    )
    args = parser.parse_args(argv)
    frames, script = OUT / "frames", OUT / "terminal.json"
    if not args.skip_capture:
        capture(frames, args.cases)
        terminal(script)
    compose = [sys.executable, str(HERE / "compose.py"), str(frames), str(script)]
    subprocess.run([*compose, "-o", str(args.output)], check=True)
    # the cover of the post (the frame of the hook), for a custom thumbnail
    subprocess.run(
        [*compose, "-o", str(args.output.with_name("cover.png")), "--still", "3.0"], check=True
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
