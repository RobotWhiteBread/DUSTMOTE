# DUSTMOTE

**Photorealistic 3D capture from a phone.**

Walk around an object taking video, run structure-from-motion to recover
camera poses, then train a Gaussian splat scene that renders in real time in
a browser. The output is media in a format rarely shipped: a navigable
photoreal scene rather than a flat image or a clean mesh.

Named for what a splat scene actually is, millions of tiny oriented specks of
color floating in space.

## How it works

```
phone video ──ffmpeg──▶ frames ──blur filter──▶ sharp frames ──COLMAP──▶ camera poses
                                                                             │
     browser viewer ◀── scene.ply / scene.splat ◀──gsplat training──────────┘
```

1. **Frames.** ffmpeg extracts frames at a set rate. HDR phone video (HLG/PQ)
   is tone-mapped to SDR automatically.
2. **Blur filter.** Each frame's sharpness (variance of the Laplacian) is
   compared with its neighbours, and blurry frames are dropped. The filter never
   drops more than two frames in a row, so the orbit keeps its coverage.
3. **Poses.** COLMAP runs feature extraction, matching and mapping. The
   pipeline then fails loudly if the reconstruction split into pieces, if too
   few frames registered, if reprojection error is high, or if the camera only
   rotated instead of moving around the object.
4. **Training.** [gsplat](https://github.com/nerfstudio-project/gsplat) trains
   with MCMC densification. It checkpoints as it goes, so an interrupted run
   resumes.
5. **Viewing.** Exports go to a local gallery and a
   [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D) web viewer.

## Requirements

- Windows 10/11. The scripts are written for it; the Python should port, but
  only Windows is tested.
- An NVIDIA GPU. Developed on an RTX 4060 with 8 GB; a 500k-splat scene peaks
  around 1 GB of VRAM.
- Python 3.13
- [CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-downloads) and Visual
  Studio 2022 with the *Desktop development with C++* workload. gsplat compiles
  its CUDA kernels the first time it runs.
- [ffmpeg](https://www.gyan.dev/ffmpeg/builds/) on `PATH`. Use an *essentials*
  or *full* build, which include the filters needed for HDR tone-mapping.
- [COLMAP](https://github.com/colmap/colmap/releases) 4.x with CUDA (tested
  with 4.2.1), either on `PATH` or unzipped into `tools/colmap/`. Older 3.x
  releases use different command-line flag names and won't work.

## Setup

```powershell
python -m venv .venv
. .\scripts\env.ps1            # activates .venv, loads the MSVC compiler and CUDA
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts\check_hardware.py
```

`scripts/env.ps1` defaults to CUDA 12.8 and finds Visual Studio on its own. The
comments at the top of the file show how to point it at other versions.

## Usage

```powershell
. .\scripts\env.ps1                                  # once per terminal
python dustmote.py run data\raw\my_object.mp4 --fps 3
python dustmote.py serve                             # gallery at http://127.0.0.1:8080/outputs/index.html
```

`run` is safe to repeat. Stages that already finished are skipped, and
interrupted training resumes from its latest checkpoint. If you raise
`iterations` in the config, training continues from where it stopped.
`--fresh` starts over.

| Flag | Default | What it does |
|---|---|---|
| `--name` | video filename | Scene folder name under `outputs/` |
| `--fps` | 2 | Frames extracted per second of video |
| `--max-dim` | 1600 | Longest frame edge in pixels |
| `--blur-ratio` | 0.7 | Drop frames below this fraction of their neighbours' median sharpness |
| `--max-gap` | 2 | Never drop more consecutive frames than this (`-1` turns the limit off) |
| `--auto-percentile` | off | Use one global cutoff instead, dropping the blurriest X% of frames |
| `--matcher` | exhaustive | Use `sequential` for long videos with hundreds of frames |
| `--no-tonemap` | | Skip HDR tone-mapping |
| `--config` | `configs/default.yaml` | Training settings: iterations, splat cap, SH degree, learning rates |

Each stage can also run on its own: `python src\preprocess.py --help` and
`python src\train.py --help`.

### What you get

`outputs/<scene>/` contains:

- `scene.ply`: full spherical harmonics, about 120 MB at 500k splats
- `scene.splat`: base color only, about 15 MB, faster to load
- `preview.png` and `val_renders/`: held-out views rendered side by side with
  the real frames
- `manifest.json`: the config, git commit and every validation statistic for
  the run

## Capturing

Capture quality decides the result far more than training settings do.

- Use even lighting and a plain background, and orbit slowly with full
  coverage, including from above.
- Turn off video stabilization. It warps each frame differently, which breaks
  the fixed-camera model COLMAP solves for.
- Prefer SDR video. Phones such as recent Pixels record 10-bit HDR by default.
  DUSTMOTE tone-maps it, but turning HDR off in the camera's video settings
  gives more predictable color.
- Shiny, transparent and featureless surfaces reconstruct poorly. A textured
  surface under the object helps COLMAP lock on.

## Project layout

| Path | Purpose |
|---|---|
| `dustmote.py` | One-command pipeline, gallery and local server |
| `src/preprocess.py` | Frame extraction, blur filtering, COLMAP and validation |
| `src/train.py` | gsplat training, checkpoints, `.ply`/`.splat` export |
| `src/colmap_io.py` | Reader for COLMAP's binary model files |
| `viewer/viewer.html` | Browser viewer |
| `configs/default.yaml` | Training config |
| `REPOS.md` | Upstream projects and reading list |
| `BUILD_PROMPT.md` | The phase-by-phase prompts this project was built from |

## Milestones

1. ✅ One clean indoor capture of a single object, rendering at interactive
   frame rates in a browser tab.
2. A capture pipeline reliable enough that a 90-second phone video goes in and
   a shareable scene comes out.

**Stretch:** scan a finished piece of furniture, including the joinery, well
enough to inspect the detail from any angle.

## License

[MIT](LICENSE)
