# DUSTMOTE

**Photorealistic 3D capture from a phone.**

Walk around an object taking video, run structure-from-motion to recover
camera poses, then train a Gaussian splat scene that renders in real time in
a browser. The output is media in a format rarely shipped: a navigable
photoreal scene rather than a flat image or a clean mesh.

Named for what a splat scene actually is, millions of tiny oriented specks of
color floating in space.

## Stack
COLMAP or `glomap` for poses, a Gaussian splatting trainer in PyTorch, a web
viewer for playback.

## Milestones
1. One clean indoor capture of a single object, rendering at interactive frame
   rates in a browser tab.
2. A capture pipeline reliable enough that a 90-second phone video goes in and
   a shareable scene comes out.

## Stretch
Scan a finished piece of furniture, including the joinery, well enough to
inspect the detail from any angle.

## Hardware note
Needs a real GPU for training. Confirm what is available before committing.

## Next step
Capture test footage of one object on a plain background, even lighting, slow
orbit, no motion blur. Capture quality decides everything downstream.
