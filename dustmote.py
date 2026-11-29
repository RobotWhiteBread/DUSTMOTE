"""DUSTMOTE Phase 3: One-command pipeline (video in -> shareable web scene out)."""

import argparse
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import subprocess
import sys
import webbrowser
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT / "outputs"


def git_info() -> dict:
    def _run(args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"
    commit = _run(["rev-parse", "HEAD"])
    short = _run(["rev-parse", "--short", "HEAD"])
    status = _run(["status", "--porcelain"])
    dirty = None if status == "unknown" else bool(status)  # None = git unavailable, not "has changes"
    return {"commit": commit, "short": short, "dirty": dirty}


def rebuild_gallery():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    scenes = []
    for manifest_path in sorted(OUTPUTS_DIR.glob("*/manifest.json")):
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            scenes.append(data)
        except Exception:
            continue
    scenes.sort(key=lambda s: s.get("updated_at", ""), reverse=True)

    cards = []
    for s in scenes:
        name = s["scene_name"]
        psnr = s.get("train", {}).get("val_psnr_db", "—")
        gs = s.get("train", {}).get("num_gaussians", 0)
        reg = s.get("preprocess", {}).get("colmap", {}).get("registered_frames", "?")
        tot = s.get("preprocess", {}).get("colmap", {}).get("input_frames", "?")
        err = s.get("preprocess", {}).get("colmap", {}).get("mean_reprojection_error_px", "?")
        sha = s.get("git", {}).get("short", "unknown")
        dirty = "*" if s.get("git", {}).get("dirty") else ""
        date = s.get("updated_at", "")[:16].replace("T", " ")
        thumb = f"{name}/preview.png"
        cards.append(f"""
        <div class="card">
          <a href="../viewer/viewer.html?scene={name}&fmt=ply">
            <img src="{thumb}" alt="{name}" onerror="this.style.display='none'" />
          </a>
          <div class="body">
            <h2>{name}</h2>
            <p class="meta">PSNR: <b>{psnr} dB</b> · {gs:,} splats · Reg: {reg}/{tot} ({err} px)</p>
            <p class="meta">git: <code>{sha}{dirty}</code> · {date} UTC</p>
            <div class="links">
              <a class="btn primary" href="../viewer/viewer.html?scene={name}&fmt=ply">Open 3D (.ply)</a>
              <a class="btn" href="../viewer/viewer.html?scene={name}&fmt=splat">Fast (.splat)</a>
              <a class="btn" href="{name}/manifest.json">Manifest</a>
            </div>
          </div>
        </div>""")

    body = "\n".join(cards) if cards else "<p class='empty'>No captures yet. Run: <code>python dustmote.py run data\\raw\\my_video.mp4</code></p>"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>DUSTMOTE Captures</title>
  <style>
    body {{ background: #0e1014; color: #e8ecf1; font-family: system-ui, sans-serif; margin: 0; padding: 32px; }}
    h1 {{ letter-spacing: 0.08em; margin-bottom: 6px; }}
    .sub {{ color: #9aa4b2; margin-bottom: 28px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 20px; }}
    .card {{ background: #161a22; border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; overflow: hidden; }}
    .card img {{ width: 100%; height: 200px; object-fit: cover; display: block; background: #0b0d11; }}
    .body {{ padding: 16px; }}
    .body h2 {{ font-size: 17px; margin: 0 0 8px 0; }}
    .meta {{ color: #9aa4b2; font-size: 12px; margin: 4px 0; }}
    .links {{ display: flex; gap: 8px; margin-top: 12px; flex-wrap: wrap; }}
    .btn {{ background: #232a36; color: #e8ecf1; text-decoration: none; padding: 6px 10px; border-radius: 6px; font-size: 12px; }}
    .btn.primary {{ background: #2563eb; }}
    .empty {{ color: #9aa4b2; }}
  </style>
</head>
<body>
  <h1>DUSTMOTE</h1>
  <div class="sub">{len(scenes)} captured scene(s)</div>
  <div class="grid">{body}</div>
</body>
</html>"""
    (OUTPUTS_DIR / "index.html").write_text(html, encoding="utf-8")
    print(f"[Gallery] Updated {OUTPUTS_DIR / 'index.html'} ({len(scenes)} scene(s))")


def cmd_run(args):
    from src.preprocess import preprocess_video
    from src.train import train_scene

    video = args.video.resolve()
    if not video.exists():
        raise FileNotFoundError(f"Video not found: {video}")
    scene_name = args.name or video.stem
    scene_dir = OUTPUTS_DIR / scene_name
    scene_dir.mkdir(parents=True, exist_ok=True)
    state_file = scene_dir / ".stage_state.json"

    state = json.loads(state_file.read_text(encoding="utf-8")) if (state_file.exists() and not args.fresh) else {}

    # Stage 1: Preprocess + COLMAP (skip if already completed)
    if state.get("preprocess_done") and (scene_dir / "preprocess_report.json").exists():
        print(f"[Resume] Skipping Phase 1 (already completed for '{scene_name}'). Use --fresh to redo.")
        preprocess_report = json.loads((scene_dir / "preprocess_report.json").read_text(encoding="utf-8"))
    else:
        preprocess_report = preprocess_video(
            video_path=video,
            out_dir=scene_dir,
            fps=args.fps,
            max_dim=args.max_dim,
            blur_ratio=args.blur_ratio,
            blur_window=args.blur_window,
            blur_threshold=args.blur_threshold,
            auto_percentile=args.auto_percentile,
            max_gap=args.max_gap,
            matcher=args.matcher,
            min_reg_ratio=args.min_reg_ratio,
            max_reproj_err=args.max_reproj_err,
            tonemap=not args.no_tonemap,
        )
        state["preprocess_done"] = True
        state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # Stage 2: Train gsplat (internally resumes from checkpoints/step_*.pt)
    colmap_dir = Path(preprocess_report["colmap"]["undistorted_dir"])
    summary_path = scene_dir / "train_summary.json"
    prev_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    wanted_iters = int(yaml.safe_load(args.config.read_text(encoding="utf-8"))["iterations"])
    if (state.get("train_done") and (scene_dir / "scene.ply").exists() and not args.fresh
            and prev_summary.get("iterations") == wanted_iters):
        print(f"[Resume] Skipping Phase 2 (already trained to {wanted_iters} steps for '{scene_name}').")
        train_summary = prev_summary
    else:
        if state.get("train_done") and not args.fresh:
            print(f"[Resume] Config asks for {wanted_iters} iterations (last run: {prev_summary.get('iterations')}); "
                  "continuing from the latest checkpoint.")
        train_summary = train_scene(
            colmap_dir=colmap_dir,
            out_dir=scene_dir,
            cfg_path=args.config,
            resume=not args.fresh,
        )
        state["train_done"] = True
        state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # Stage 3: Manifest + Gallery
    manifest = {
        "scene_name": scene_name,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "git": git_info(),
        "video": str(video),
        "config_path": str(args.config),
        "config": yaml.safe_load(args.config.read_text(encoding="utf-8")),
        "preprocess": preprocess_report,
        "train": {k: v for k, v in train_summary.items() if k != "history"},
        "artifacts": {
            "ply": "scene.ply",
            "splat": "scene.splat",
            "preview": "preview.png",
            "viewer_url": f"../viewer/viewer.html?scene={scene_name}&fmt=ply",
        },
    }
    (scene_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rebuild_gallery()
    print(f"\n[DONE] Scene '{scene_name}' ready. Run: python dustmote.py serve")


class CoiHandler(SimpleHTTPRequestHandler):
    """Adds COOP/COEP headers so GaussianSplats3D can use multi-threaded WASM workers."""
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()


def cmd_serve(args):
    rebuild_gallery()
    handler = partial(CoiHandler, directory=str(ROOT))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{args.port}/outputs/index.html"
    print(f"[Server] Serving DUSTMOTE at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")


def main():
    from src.preprocess import add_blur_args

    parser = argparse.ArgumentParser(prog="dustmote", description="DUSTMOTE: Phone video -> 3D Gaussian Splat web scene")
    sub = parser.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Run full capture-to-web pipeline (with checkpoint resume)")
    r.add_argument("video", type=Path, help="Input phone video")
    r.add_argument("--name", default=None, help="Scene name (defaults to video filename)")
    r.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    r.add_argument("--fps", type=float, default=2.0)
    r.add_argument("--max-dim", type=int, default=1600)
    add_blur_args(r)
    r.add_argument("--matcher", choices=["exhaustive", "sequential"], default="exhaustive")
    r.add_argument("--min-reg-ratio", type=float, default=0.85)
    r.add_argument("--max-reproj-err", type=float, default=1.5)
    r.add_argument("--fresh", action="store_true", help="Ignore prior stage & training checkpoints")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("serve", help="Serve outputs gallery & 3D web viewer locally")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--no-browser", action="store_true")
    s.set_defaults(func=cmd_serve)

    g = sub.add_parser("gallery", help="Rebuild outputs/index.html from existing manifests")
    g.set_defaults(func=lambda _: rebuild_gallery())

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()