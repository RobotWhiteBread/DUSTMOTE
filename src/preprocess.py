"""Phase 1: Video -> sharp frames -> COLMAP SfM -> loud validation."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

# Allow standalone execution from repo root or scripts
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.colmap_io import load_colmap_model


def find_colmap() -> str:
    for candidate in ("COLMAP.bat", "colmap.bat", "colmap"):
        found = shutil.which(candidate)
        if found:
            return found
    local_root = Path(__file__).resolve().parents[1] / "tools" / "colmap"
    if local_root.exists():
        matches = list(local_root.rglob("COLMAP.bat")) + list(local_root.rglob("colmap.exe"))
        if matches:
            return str(matches[0])
    raise RuntimeError(
        "COLMAP not found on PATH or in tools/colmap.\n"
        "Download the Windows CUDA build from https://github.com/colmap/colmap/releases and either "
        "put it on PATH or unzip it into tools/colmap/."
    )


def run_colmap(colmap_bin: str, args: list[str], stage_name: str):
    cmd = ["cmd", "/c", colmap_bin, *args] if colmap_bin.lower().endswith(".bat") else [colmap_bin, *args]
    print(f"\n[COLMAP] {stage_name}: {' '.join(args[:2])} ...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-40:])
        raise RuntimeError(f"COLMAP failed during '{stage_name}' (exit {res.returncode}):\n{tail}")


# Transfer functions that mean "this is HDR video" (HLG and PQ). Recent phones, Pixels included,
# record 10-bit HLG by default; extracting those frames without tone-mapping gives flat, color-cast
# images (BT.2020 colors read as BT.709), which hurts both feature matching and splat colors.
HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}

# Linearize -> convert BT.2020 primaries to BT.709 -> Hable tone-map -> back to SDR BT.709.
HDR_TONEMAP_VF = (
    "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
    "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
)


def probe_video_color(ffmpeg: str, video_path: Path) -> dict:
    """Return the first video stream's color tags (empty dict if ffprobe is unavailable)."""
    ffprobe = shutil.which("ffprobe") or str(Path(ffmpeg).with_name(Path(ffmpeg).name.replace("ffmpeg", "ffprobe")))
    try:
        out = subprocess.check_output([
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=pix_fmt,color_transfer,color_primaries,color_space",
            "-of", "json", str(video_path),
        ], text=True)
        streams = json.loads(out).get("streams", [])
        return streams[0] if streams else {}
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
        return {}


def ffmpeg_has_filters(ffmpeg: str, names: list[str]) -> bool:
    try:
        out = subprocess.check_output([ffmpeg, "-hide_banner", "-filters"], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return False
    available = {line.split()[1] for line in out.splitlines() if len(line.split()) > 2}
    return all(n in available for n in names)


def extract_frames(
    video_path: Path, raw_frames_dir: Path, fps: float, max_dim: int, tonemap: bool = True,
) -> tuple[list[Path], dict]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH.")
    if raw_frames_dir.exists():
        shutil.rmtree(raw_frames_dir)
    raw_frames_dir.mkdir(parents=True, exist_ok=True)

    color = probe_video_color(ffmpeg, video_path)
    is_hdr = color.get("color_transfer") in HDR_TRANSFERS
    color_info = {
        "pix_fmt": color.get("pix_fmt"),
        "color_transfer": color.get("color_transfer"),
        "color_primaries": color.get("color_primaries"),
        "hdr": is_hdr,
        "tonemapped": False,
    }

    vf_parts = [f"fps={fps}"]
    if max_dim and max_dim > 0:
        # Scale longest edge to max_dim, keep aspect ratio, ensure even dims
        vf_parts.append(
            f"scale='if(gte(iw,ih),min({max_dim},iw),-2)':'if(gte(iw,ih),-2,min({max_dim},ih))'"
        )
    if is_hdr:
        if not tonemap:
            print(f"[ffmpeg] WARNING: HDR video ({color_info['color_transfer']}) and tone-mapping is off; "
                  "frames will look flat with a color cast.")
        elif ffmpeg_has_filters(ffmpeg, ["zscale", "tonemap"]):
            vf_parts.append(HDR_TONEMAP_VF)
            color_info["tonemapped"] = True
            print(f"[ffmpeg] HDR video detected ({color_info['color_transfer']}, {color_info['color_primaries']}); "
                  "tone-mapping frames to SDR BT.709.")
        else:
            print("[ffmpeg] WARNING: HDR video detected but this ffmpeg build lacks the zscale/tonemap filters "
                  "(install a 'full' or 'essentials' build from gyan.dev). Frames will have a color cast. "
                  "Better still: turn off 10-bit HDR video in the camera app before capturing.")
    vf = ",".join(vf_parts)

    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-vf", vf,
        "-qscale:v", "2",
        str(raw_frames_dir / "frame_%05d.jpg"),
    ]
    print(f"[ffmpeg] Extracting frames at {fps} fps (max_dim={max_dim}) from {video_path.name}...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{res.stderr}")
    frames = sorted(raw_frames_dir.glob("frame_*.jpg"))
    if not frames:
        raise RuntimeError(f"ffmpeg extracted 0 frames from {video_path}. Check the video file.")
    return frames, color_info


def laplacian_sharpness(img_path: Path) -> float:
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"Failed to read extracted frame: {img_path}")
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def longest_drop_run(keep: np.ndarray) -> int:
    longest = current = 0
    for k in keep:
        current = 0 if k else current + 1
        longest = max(longest, current)
    return longest


def select_sharp_frames(
    scores: np.ndarray,
    blur_ratio: float = 0.7,
    blur_window: int = 4,
    blur_threshold: float = 0.0,
    auto_percentile: float | None = None,
    max_gap: int = 2,
) -> tuple[np.ndarray, list[int]]:
    """Decide which frames to keep. Returns (keep mask, indices rescued to close coverage gaps).

    Variance-of-Laplacian depends heavily on resolution and on how textured the subject is from each
    side, so one global threshold tends to wipe out whole stretches of an orbit. By default each
    frame is compared with the median of its neighbours (+/- blur_window frames) instead.
    """
    n = len(scores)
    if auto_percentile is not None:
        keep = scores >= np.percentile(scores, auto_percentile)
    else:
        local_median = np.array([
            np.median(scores[max(0, i - blur_window): min(n, i + blur_window + 1)]) for i in range(n)
        ])
        keep = scores >= blur_ratio * local_median
    if blur_threshold > 0:
        keep &= scores >= blur_threshold

    # Coverage guard: never drop more than max_gap consecutive frames.
    rescued: list[int] = []
    if max_gap >= 0:
        i = 0
        while i < n:
            if keep[i]:
                i += 1
                continue
            j = i
            while j < n and not keep[j]:
                j += 1
            if j - i > max_gap:
                for pos in _rescue_run(scores[i:j], max_gap):
                    keep[i + pos] = True
                    rescued.append(i + pos)
            i = j
    return keep, sorted(rescued)


def _rescue_run(run_scores: np.ndarray, max_gap: int) -> list[int]:
    """Pick the fewest frames from a run of dropped frames so that no gap exceeds max_gap,
    preferring the sharpest frames among the minimal choices. Small DP over positions -1..L,
    where -1 and L are the kept frames bounding the run."""
    L = len(run_scores)
    step = max_gap + 1
    # best[k] = (frames rescued, -sum of their sharpness) for a selection ending with a kept frame at k-1
    best = [(0, 0.0)] + [(10**9, 0.0)] * (L + 1)
    prev = [-1] * (L + 2)
    for k in range(1, L + 2):
        gain = (0, 0.0) if k == L + 1 else (1, -float(run_scores[k - 1]))
        for j in range(max(0, k - step), k):
            cand = (best[j][0] + gain[0], best[j][1] + gain[1])
            if cand < best[k]:
                best[k], prev[k] = cand, j
    picks, k = [], prev[L + 1]
    while k > 0:
        picks.append(k - 1)
        k = prev[k]
    return sorted(picks)


def print_sharpness_report(scores: np.ndarray, threshold: float | None, kept: int, total: int):
    pcts = np.percentile(scores, [0, 10, 25, 50, 75, 90, 100])
    print("\n--- Sharpness Distribution (Variance of Laplacian) ---")
    print(
        f"min={pcts[0]:.1f}  p10={pcts[1]:.1f}  p25={pcts[2]:.1f}  "
        f"median={pcts[3]:.1f}  p75={pcts[4]:.1f}  p90={pcts[5]:.1f}  max={pcts[6]:.1f}"
    )
    hist, edges = np.histogram(scores, bins=10)
    peak = max(int(hist.max()), 1)
    for count, lo, hi in zip(hist, edges[:-1], edges[1:]):
        bar = "#" * int(round(32 * count / peak))
        marker = " <-- threshold" if threshold is not None and lo <= threshold <= hi else ""
        print(f"  [{lo:7.1f} - {hi:7.1f}] | {bar:<32} ({count}){marker}")
    print(f"Kept {kept}/{total} frames ({100.0 * kept / total:.1f}%)")


def filter_blurry_frames(
    raw_frames: list[Path],
    kept_dir: Path,
    blur_ratio: float,
    blur_window: int,
    blur_threshold: float,
    auto_percentile: float | None,
    max_gap: int,
    min_frames: int,
) -> dict:
    scores = np.array([laplacian_sharpness(p) for p in raw_frames], dtype=np.float64)

    keep, rescued = select_sharp_frames(
        scores, blur_ratio=blur_ratio, blur_window=blur_window, blur_threshold=blur_threshold,
        auto_percentile=auto_percentile, max_gap=max_gap,
    )
    if auto_percentile is not None:
        global_threshold = float(np.percentile(scores, auto_percentile))
        mode = f"global p{auto_percentile:g} (threshold {global_threshold:.1f})"
    else:
        global_threshold = blur_threshold if blur_threshold > 0 else None
        mode = f"relative ({blur_ratio:g} x median of +/-{blur_window} neighbours)"
    print(f"[Blur filter] Mode: {mode}" + (f", absolute floor {blur_threshold:g}" if blur_threshold > 0 else ""))

    if kept_dir.exists():
        shutil.rmtree(kept_dir)
    kept_dir.mkdir(parents=True, exist_ok=True)
    for path, k in zip(raw_frames, keep):
        if k:
            shutil.copy2(path, kept_dir / path.name)

    kept_names = [p.name for p, k in zip(raw_frames, keep) if k]
    dropped_names = [p.name for p, k in zip(raw_frames, keep) if not k]
    rescued_names = [raw_frames[i].name for i in rescued]

    print_sharpness_report(scores, global_threshold, len(kept_names), len(raw_frames))
    print(f"Longest run of dropped frames: {longest_drop_run(keep)} (max allowed: {max_gap if max_gap >= 0 else 'off'})")
    if rescued_names:
        print(f"[Blur filter] WARNING: kept {len(rescued_names)} below-par frame(s) to avoid coverage gaps: "
              + ", ".join(rescued_names[:10]) + (" ..." if len(rescued_names) > 10 else ""))
        if len(rescued_names) > 0.1 * len(raw_frames):
            print("[Blur filter] WARNING: that is a lot of rescued frames. Parts of this capture are blurry; "
                  "a slower re-shoot will reconstruct better.")

    if len(kept_names) < min_frames:
        raise RuntimeError(
            f"BLUR FILTER FAILURE: Only {len(kept_names)}/{len(raw_frames)} frames survived "
            f"(minimum required: {min_frames}).\n"
            f"Either the capture is too short (raise --fps) or it has heavy motion blur "
            f"(re-shoot slower with a higher shutter speed). Median sharpness was {np.median(scores):.1f}."
        )

    return {
        "mode": "global_percentile" if auto_percentile is not None else "relative",
        "total_extracted": len(raw_frames),
        "kept_count": len(kept_names),
        "dropped_blur_count": len(dropped_names),
        "rescued_count": len(rescued_names),
        "longest_drop_run": longest_drop_run(keep),
        "threshold": round(global_threshold, 2) if global_threshold is not None else None,
        "sharpness_stats": {
            "min": round(float(scores.min()), 2),
            "p10": round(float(np.percentile(scores, 10)), 2),
            "median": round(float(np.median(scores)), 2),
            "p90": round(float(np.percentile(scores, 90)), 2),
            "max": round(float(scores.max()), 2),
        },
        "kept_frames": kept_names,
        "dropped_blur_frames": dropped_names,
        "rescued_frames": rescued_names,
    }


def run_sfm_and_validate(
    kept_dir: Path,
    work_dir: Path,
    matcher: str,
    camera_model: str,
    min_reg_ratio: float,
    max_reproj_err: float,
    use_gpu: bool,
) -> dict:
    colmap_bin = find_colmap()
    db_path = work_dir / "colmap.db"
    sparse_root = work_dir / "sparse_raw"
    dense_dir = work_dir / "colmap"  # undistorted PINHOLE output ready for gsplat

    for p in (db_path, sparse_root, dense_dir):
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    sparse_root.mkdir(parents=True, exist_ok=True)

    gpu_flag = "1" if use_gpu else "0"

    run_colmap(colmap_bin, [
        "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(kept_dir),
        "--ImageReader.single_camera", "1",
        "--ImageReader.camera_model", camera_model,
        "--FeatureExtraction.use_gpu", gpu_flag,
    ], "feature_extractor")

    if matcher == "exhaustive":
        run_colmap(colmap_bin, [
            "exhaustive_matcher",
            "--database_path", str(db_path),
            "--FeatureMatching.use_gpu", gpu_flag,
        ], "exhaustive_matcher")
    else:
        run_colmap(colmap_bin, [
            "sequential_matcher",
            "--database_path", str(db_path),
            "--SequentialMatching.overlap", "15",
            "--SequentialMatching.quadratic_overlap", "1",
            "--FeatureMatching.use_gpu", gpu_flag,
        ], "sequential_matcher")

    run_colmap(colmap_bin, [
        "mapper",
        "--database_path", str(db_path),
        "--image_path", str(kept_dir),
        "--output_path", str(sparse_root),
        "--Mapper.ba_refine_principal_point", "0",
    ], "mapper")

    # Inspect all reconstructed sub-models
    submodels = sorted([d for d in sparse_root.iterdir() if d.is_dir() and (d / "images.bin").exists()])
    if not submodels:
        raise RuntimeError(
            "COLMAP FAILED: Sparse mapper produced 0 reconstructions.\n"
            "Common causes: insufficient frame overlap, featureless/reflective object, "
            "pure camera rotation without walking around the object, or severe motion blur."
        )

    # Pick largest sub-model, but loudly flag if reconstruction fragmented into multiple models
    model_stats = []
    for sub in submodels:
        cams, imgs, xyz, rgb, errs, tl = load_colmap_model(sub)
        model_stats.append((sub, len(imgs), len(xyz), float(errs.mean()) if len(errs) else 999.0, imgs, xyz))
    model_stats.sort(key=lambda x: x[1], reverse=True)

    best_sub, reg_count, pt_count, mean_err, best_imgs, best_xyz = model_stats[0]
    input_frames = sorted([p.name for p in kept_dir.glob("*.jpg")])
    registered_names = {img.name for img in best_imgs.values()}
    dropped_names = [name for name in input_frames if name not in registered_names]
    reg_ratio = reg_count / max(len(input_frames), 1)
    # COLMAP sometimes leaves tiny extra models made only of frames the main model also registered.
    # Those are harmless. The orbit has really split only if frames ended up outside the main model.
    orphaned_names = sorted({img.name for s in model_stats[1:] for img in s[4].values()} - registered_names)

    # Check camera translation vs scene depth (detect pure-rotation degenerate capture)
    centers = np.stack([img.camera_center() for img in best_imgs.values()], axis=0)
    cam_spread = float(np.linalg.norm(centers.max(axis=0) - centers.min(axis=0)))
    scene_center = np.median(best_xyz, axis=0)
    median_dist = float(np.median(np.linalg.norm(centers - scene_center, axis=1)))
    baseline_ratio = cam_spread / max(median_dist, 1e-6)

    print("\n--- COLMAP Reconstruction Validation ---")
    extra_note = ""
    if len(submodels) > 1:
        extra_note = (f"; {len(orphaned_names)} frame(s) only in the others" if orphaned_names
                      else "; the others only repeat frames of the largest, ignored")
    print(f"Sub-models produced:     {len(submodels)} (largest: {best_sub.name}{extra_note})")
    print(f"Registered frames:       {reg_count}/{len(input_frames)} ({100.0 * reg_ratio:.1f}%)")
    print(f"Dropped frames:          {len(dropped_names)}")
    print(f"Sparse 3D points:        {pt_count}")
    print(f"Mean reprojection error: {mean_err:.3f} px")
    print(f"Camera baseline/depth:   {baseline_ratio:.2f} (orbit should be > 0.5)")
    if dropped_names:
        preview = ", ".join(dropped_names[:10]) + (" ..." if len(dropped_names) > 10 else "")
        print(f"Dropped frame sample:    {preview}")

    failures = []
    if orphaned_names:
        sizes = [f"{s[0].name}:{s[1]} imgs" for s in model_stats]
        failures.append(
            f"SPLIT RECONSTRUCTION: COLMAP fragmented into {len(submodels)} disconnected models ({', '.join(sizes)}); "
            f"{len(orphaned_names)} frame(s) are only in the smaller ones. "
            "Your orbit likely had a gap, sudden jump, or blurry section breaking loop closure."
        )
    if reg_ratio < min_reg_ratio:
        failures.append(
            f"PARTIAL REGISTRATION: Only {reg_count}/{len(input_frames)} ({100.0 * reg_ratio:.1f}%) frames registered "
            f"(minimum required: {100.0 * min_reg_ratio:.0f}%)."
        )
    if mean_err > max_reproj_err:
        failures.append(
            f"HIGH REPROJECTION ERROR: Mean error is {mean_err:.3f} px (limit: {max_reproj_err:.2f} px). "
            "Check for rolling shutter wobble, moving background, or bad calibration."
        )
    if pt_count < 500:
        failures.append(
            f"SPARSE POINT CLOUD TOO SMALL: Only {pt_count} 3D points recovered (minimum: 500). "
            "Surface may be too featureless or glossy."
        )
    if baseline_ratio < 0.25:
        failures.append(
            f"DEGENERATE CAMERA MOTION: Camera translation/depth ratio is {baseline_ratio:.2f} (< 0.25). "
            "Looks like pure rotation/panning instead of walking around the subject."
        )

    if failures:
        msg = "\n  - ".join(failures)
        raise RuntimeError(f"COLMAP VALIDATION FAILED:\n  - {msg}")

    # Undistort into clean PINHOLE model for gsplat
    run_colmap(colmap_bin, [
        "image_undistorter",
        "--image_path", str(kept_dir),
        "--input_path", str(best_sub),
        "--output_path", str(dense_dir),
        "--output_type", "COLMAP",
    ], "image_undistorter")

    # Normalize layout so gsplat finds colmap/sparse/0/*.bin consistently
    sparse_zero = dense_dir / "sparse" / "0"
    if not sparse_zero.exists() and (dense_dir / "sparse" / "cameras.bin").exists():
        sparse_zero.mkdir(parents=True, exist_ok=True)
        for f in ("cameras.bin", "images.bin", "points3D.bin"):
            src = dense_dir / "sparse" / f
            if src.exists():
                shutil.move(str(src), str(sparse_zero / f))

    return {
        "submodels": len(submodels),
        "frames_only_in_smaller_submodels": orphaned_names,
        "input_frames": len(input_frames),
        "registered_frames": reg_count,
        "dropped_frames": len(dropped_names),
        "dropped_frame_names": dropped_names,
        "registration_ratio": round(reg_ratio, 4),
        "sparse_points": pt_count,
        "mean_reprojection_error_px": round(mean_err, 4),
        "camera_baseline_ratio": round(baseline_ratio, 4),
        "undistorted_dir": str(dense_dir),
    }


def preprocess_video(
    video_path: Path,
    out_dir: Path,
    fps: float = 2.0,
    max_dim: int = 1600,
    blur_ratio: float = 0.7,
    blur_window: int = 4,
    blur_threshold: float = 0.0,
    auto_percentile: float | None = None,
    max_gap: int = 2,
    min_frames: int = 25,
    matcher: str = "exhaustive",
    camera_model: str = "OPENCV",
    min_reg_ratio: float = 0.85,
    max_reproj_err: float = 1.5,
    use_gpu: bool = True,
    tonemap: bool = True,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "frames_raw"
    kept_dir = out_dir / "frames_sharp"

    raw_frames, color_info = extract_frames(video_path, raw_dir, fps=fps, max_dim=max_dim, tonemap=tonemap)
    blur_report = filter_blurry_frames(
        raw_frames, kept_dir, blur_ratio=blur_ratio, blur_window=blur_window,
        blur_threshold=blur_threshold, auto_percentile=auto_percentile,
        max_gap=max_gap, min_frames=min_frames,
    )
    sfm_report = run_sfm_and_validate(
        kept_dir, out_dir, matcher=matcher, camera_model=camera_model,
        min_reg_ratio=min_reg_ratio, max_reproj_err=max_reproj_err, use_gpu=use_gpu,
    )

    report = {
        "video": str(video_path.resolve()),
        "params": {
            "fps": fps,
            "max_dim": max_dim,
            "blur_ratio": blur_ratio,
            "blur_window": blur_window,
            "blur_threshold": blur_threshold,
            "auto_percentile": auto_percentile,
            "max_gap": max_gap,
            "matcher": matcher,
            "camera_model": camera_model,
            "tonemap": tonemap,
        },
        "color": color_info,
        "blur": blur_report,
        "colmap": sfm_report,
    }
    report_path = out_dir / "preprocess_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Preprocessing passed. Ready for training: {sfm_report['undistorted_dir']}")
    return report


def add_blur_args(p: argparse.ArgumentParser):
    """Frame-selection flags, shared by this script and `dustmote.py run`."""
    p.add_argument("--blur-ratio", type=float, default=0.7,
                   help="Drop frames whose sharpness is below this fraction of their neighbours' median (default: 0.7)")
    p.add_argument("--blur-window", type=int, default=4,
                   help="Neighbours on each side used for that median (default: 4)")
    p.add_argument("--blur-threshold", type=float, default=0.0,
                   help="Optional absolute sharpness floor; 0 disables it. Scale depends on resolution and subject")
    p.add_argument("--auto-percentile", type=float, default=None,
                   help="Use one global cutoff instead: drop the bottom X%% of frames by sharpness")
    p.add_argument("--max-gap", type=int, default=2,
                   help="Never drop more than this many consecutive frames; -1 disables (default: 2)")
    p.add_argument("--no-tonemap", action="store_true",
                   help="Do not tone-map HDR (HLG/PQ) video to SDR during frame extraction")


def main():
    p = argparse.ArgumentParser(description="DUSTMOTE Phase 1: Video -> Sharp Frames -> Validated COLMAP")
    p.add_argument("video", type=Path, help="Input phone video (.mp4/.mov)")
    p.add_argument("--out-dir", type=Path, required=True, help="Scene working directory")
    p.add_argument("--fps", type=float, default=2.0, help="Frame extraction rate (default: 2.0)")
    p.add_argument("--max-dim", type=int, default=1600, help="Max image dimension px (default: 1600 for 8GB VRAM)")
    add_blur_args(p)
    p.add_argument("--min-frames", type=int, default=25, help="Minimum surviving frames required")
    p.add_argument("--matcher", choices=["exhaustive", "sequential"], default="exhaustive")
    p.add_argument("--camera-model", default="OPENCV")
    p.add_argument("--min-reg-ratio", type=float, default=0.85, help="Fail if registered ratio < this")
    p.add_argument("--max-reproj-err", type=float, default=1.5, help="Fail if mean reproj error (px) > this")
    p.add_argument("--cpu-colmap", action="store_true", help="Disable GPU for COLMAP SIFT")
    args = p.parse_args()

    preprocess_video(
        video_path=args.video,
        out_dir=args.out_dir,
        fps=args.fps,
        max_dim=args.max_dim,
        blur_ratio=args.blur_ratio,
        blur_window=args.blur_window,
        blur_threshold=args.blur_threshold,
        auto_percentile=args.auto_percentile,
        max_gap=args.max_gap,
        min_frames=args.min_frames,
        matcher=args.matcher,
        camera_model=args.camera_model,
        min_reg_ratio=args.min_reg_ratio,
        max_reproj_err=args.max_reproj_err,
        use_gpu=not args.cpu_colmap,
        tonemap=not args.no_tonemap,
    )


if __name__ == "__main__":
    main()