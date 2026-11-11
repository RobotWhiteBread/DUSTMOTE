# DUSTMOTE: repositories and references

Verified 2026-11-11. This project needs an NVIDIA GPU with meaningful VRAM;
confirm your hardware before ordering any of this work.

## Camera poses (do this first)

| Repo | What it gives you |
|---|---|
| https://github.com/colmap/colmap | The standard structure-from-motion pipeline. Recovers camera positions from your frames |
| https://github.com/colmap/glomap | Global SfM from the COLMAP authors. Much faster on larger scenes |

## Training

| Repo | What it gives you |
|---|---|
| https://github.com/nerfstudio-project/gsplat | The library to build on. PyTorch front end, CUDA kernels, Apache 2.0, actively maintained, and faster and lighter than the original implementation |
| https://github.com/graphdeco-inria/gaussian-splatting | The original SIGGRAPH implementation. Read it to understand the method; check its license before any non-research use |
| https://github.com/nerfstudio-project/nerfstudio | Fuller framework if you want a managed pipeline rather than library calls |

## Viewing

| Repo | What it gives you |
|---|---|
| https://github.com/antimatter15/splat | Minimal WebGL splat viewer. Small enough to read in one sitting |
| https://github.com/mkkellogg/GaussianSplats3D | Three.js based viewer, more featureful |

gsplat also ships a `simple_viewer.py` example, which is the fastest way to
look at your first result.

## Reference

- gsplat docs: http://www.gsplat.studio/
- The paper: "3D Gaussian Splatting for Real-Time Rendering of Radiance
  Fields", Kerbl et al. 2023
- Search terms: "densification", "spherical harmonics degree", "SfM point
  cloud initialization", "MCMC densification"

## The thing that decides your results

Capture quality, not training settings. Even lighting, no motion blur, slow
orbit, high shutter speed, plain background, and full coverage including from
above. A bad capture cannot be rescued by a longer training run.
