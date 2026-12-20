"""The demonstration video of morphoGen, made again from the code of this checkout.

    python tools/video/make_video.py                 # tools/video/out/morphogen.mp4
    python tools/video/make_video.py --skip-capture  # compose again from the frames kept

Starts ``morphogen gui`` on the port of its default (8765: the address the video shows),
drives a small study in its page with tools/video/capture.js (Node.js and Playwright,
with its Chromium: a developer's tool, not a dependency of morphoGen), runs the commands
of the terminal segment for real (their outputs are those printed here), then composes
and encodes the video with tools/video/compose.py (Pillow, NumPy and ffmpeg). A few
minutes: the study generates a gyroid, computes its shear modulus by FFT and checks a
part for printing; the terminal runs an RVE study and writes the scripts of a job array.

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


def free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def capture(frames: Path) -> None:
    node = shutil.which("node")
    if node is None:
        raise SystemExit("Node.js (with Playwright) drives the page: not found")
    port = PORT if free(PORT) else 0
    if port == 0:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        print(f"port {PORT} is taken: the video will show port {port}")
    url = f"http://127.0.0.1:{port}/"
    # a fresh session, so that the workspace holds only the items of the video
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
        if frames.exists():
            shutil.rmtree(frames)
        frames.mkdir(parents=True)
        env = dict(os.environ)
        if "NODE_PATH" not in env:  # a Playwright installed globally (npm install -g playwright)
            root = subprocess.run(
                ["npm", "root", "-g"], capture_output=True, text=True
            ).stdout.strip()
            if root:
                env["NODE_PATH"] = root
        subprocess.run([node, str(HERE / "capture.js"), url, str(frames)], check=True, env=env)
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


def pip_line(folder: Path) -> list[str]:
    """What `pip install morphogen` ends with in a new environment: its last line, from a
    real installation in a temporary environment (the network needed), else the line pip
    would write for the versions installed here."""
    env_dir = folder / "env"
    try:
        subprocess.run(
            [sys.executable, "-m", "venv", str(env_dir)], check=True, capture_output=True
        )
        pip = env_dir / ("Scripts" if os.name == "nt" else "bin") / "pip"
        done = subprocess.run(
            [str(pip), "install", "--disable-pip-version-check", "morphogen"],
            capture_output=True,
            text=True,
            timeout=600,
        )
        last = [
            line for line in done.stdout.splitlines() if line.startswith("Successfully installed")
        ]
        if done.returncode == 0 and last:
            return last[-1:]
    except (OSError, subprocess.SubprocessError):
        pass
    from importlib.metadata import version

    names = ["llvmlite", "morphogen", "numba", "numpy", "pyyaml", "scipy"]
    print("pip install failed here: the line of the terminal is built from the versions installed")
    return ["Successfully installed " + " ".join(f"{n}-{version(n)}" for n in names)]


def terminal(path: Path) -> None:
    """The commands of the terminal segment, run for real, and their outputs."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        pip = pip_line(folder)
        template, _ = run(
            ["morphogen", "template", "rve_voronoi_windows", "-o", "study.yaml"], folder
        )
        report, seconds = run(["morphogen", "run", "study.yaml"], folder)
        submit, _ = run(
            ["morphogen", "submit", "study.yaml", "--scheduler", "slurm", "--tasks", "100"], folder
        )
    # the rows of the report that answer the question of the caption (1 and 5 %, one sample)
    answer = [
        line
        for line in report
        if line.startswith("| volume_fraction |") and "| 1 |" in line and "%" in line
    ]
    script = [
        {"caption": "Prefer the command line?", "kicker": "6 · AUTOMATE"},
        {"cmd": "pip install morphogen", "out": pip, "wait": 0.5, "after": 0.3},
        {
            "cmd": "morphogen template rve_voronoi_windows -o study.yaml",
            "out": template,
            "after": 0.2,
        },
        {"caption": "How large must your sample be?", "kicker": "6 · AUTOMATE"},
        {
            "cmd": "morphogen run study.yaml",
            "out": report,
            "seconds": round(seconds, 1),
            "lines_per_s": 45,
            "after": 2.3,
            "highlight": answer,
        },
        {"caption": "Run it on a cluster in one line", "kicker": "6 · AUTOMATE"},
        {
            "cmd": "morphogen submit study.yaml --scheduler slurm --tasks 100",
            "out": submit,
            "after": 1.3,
        },
    ]
    path.write_text(json.dumps(script, indent=1))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, default=OUT / "morphogen.mp4")
    parser.add_argument("--skip-capture", action="store_true", help="compose from the frames kept")
    args = parser.parse_args(argv)
    frames, script = OUT / "frames", OUT / "terminal.json"
    if not args.skip_capture:
        capture(frames)
        terminal(script)
    compose = [sys.executable, str(HERE / "compose.py"), str(frames), str(script)]
    subprocess.run([*compose, "-o", str(args.output)], check=True)
    # the cover of the post (the frame of the hook), for a custom thumbnail
    subprocess.run(
        [*compose, "-o", str(args.output.with_name("cover.png")), "--still", "2.6"], check=True
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
