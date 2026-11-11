# DUSTMOTE: build prompts

---

## Phase 0: check the hardware first

```
Before I start this project, tell me whether my hardware can train a Gaussian
splat scene. Check my GPU, its VRAM, CUDA availability, and PyTorch's view of
it, and report what you find.

Then tell me honestly: can I train a single-object scene locally, and roughly
how long per scene? If the answer is no, give me the cloud options and
costs instead, and do not pretend local training will work.
```

## Phase 1: poses from a phone video

```
Build me a capture preprocessing pipeline as a Python script.

Input: one video file from a phone. Output: a COLMAP-format reconstruction
ready for splat training.

Steps:
1. Extract frames with ffmpeg at a configurable rate, and discard blurry
   frames automatically using a variance-of-Laplacian sharpness measure with
   a threshold I can tune
2. Report how many frames survived and show me the sharpness distribution
3. Run COLMAP feature extraction, matching, and sparse reconstruction
4. Validate the result and tell me plainly if it failed: how many frames
   registered, how many were dropped, and the mean reprojection error

Fail loudly with a useful message rather than producing a broken
reconstruction quietly. A partial registration is the most common failure and
I want to know immediately.
```

## Phase 2: train and view

```
Using gsplat (https://github.com/nerfstudio-project/gsplat), train a splat
scene from the COLMAP reconstruction my pipeline produced.

Set up a training script with a config I can version: iterations, learning
rates, densification strategy, spherical harmonics degree. Default to
something sane for a single object on a plain background.

Log loss and PSNR, render validation views at intervals so I can watch it
converge, and export both the .ply and whatever the web viewer needs.

Then get it rendering in a browser with antimatter15/splat or
mkkellogg/GaussianSplats3D, and tell me which you chose and why.
```

## Phase 3: make it a pipeline

```
Turn the whole thing into one command: video file in, shareable web scene
out. Checkpointing so an interrupted run resumes, a manifest recording the
config and git hash of every scene I produce, and a simple index page listing
all my captures.
```

---

## Verification prompt

```
Review my capture pipeline for the failure modes that waste the most time in
photogrammetry: insufficient overlap between frames, degenerate camera motion
(pure rotation with no translation), scale ambiguity, reflective or
featureless surfaces, and rolling shutter. For each, tell me whether my code
would detect it or silently produce garbage.
```
