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
        "Run Block 1 or install COLMAP Windows CUDA from https://github.com/colmap/colmap/releases"
    )


def run_colmap(colmap_bin: str, args: list[str], stage_name: str):
    cmd = ["cmd", "/c", colmap_bin, *args] if colmap_bin.lower().endswith(".bat") else [colmap_bin, *args]
    print(f"\n[COLMAP] {stage_name}: {' '.join(args[:2])} ...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-40:])
        raise RuntimeError(f"COLMAP failed during '{stage_name}' (exit {res.returncode}):\n{tail}")


def extract_frames(video_path: Path, raw_frames_dir: Path, fps: float, max_dim: int) -> list[Path]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH.")
    if raw_frames_dir.exists():
        shutil.rmtree(raw_frames_dir)
    raw_frames_dir.mkdir(parents=True, exist_ok=True)

    vf_parts = [f"fps={fps}"]
    if max_dim and max_dim > 0:
        # Scale longest edge to max_dim, keep aspect ratio, ensure even dims
        vf_parts.append(
            f"scale='if(gte(iw,ih),min({max_dim},iw),-2)':'if(gte(iw,ih),-2,min({max_dim},ih))'"
        )
    vf = ",".join(vf_parts)

    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "warning",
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
    return frames


def laplacian_sharpness(img_path: Path) -> float:
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"Failed to read extracted frame: {img_path}")
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def print_sharpness_report(scores: np.ndarray, threshold: float, kept: int, total: int):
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
        marker = " <-- threshold" if lo <= threshold <= hi else ""
        print(f"  [{lo:7.1f} - {hi:7.1f}] | {bar:<32} ({count}){marker}")
    print(f"Kept {kept}/{total} frames ({100.0 * kept / total:.1f}%) above threshold={threshold:.1f}")


def filter_blurry_frames(
    raw_frames: list[Path],
    kept_dir: Path,
    blur_threshold: float,
    auto_percentile: float | None,
    min_frames: int,
) -> dict:
    scores_list = [(p, laplacian_sharpness(p)) for p in raw_frames]
    scores = np.array([s for _, s in scores_list], dtype=np.float64)

    effective_threshold = blur_threshold
    if auto_percentile is not None:
        effective_threshold = float(np.percentile(scores, auto_percentile))
        print(f"[Blur filter] Auto threshold at p{auto_percentile:.0f} = {effective_threshold:.1f}")

    if kept_dir.exists():
        shutil.rmtree(kept_dir)
    kept_dir.mkdir(parents=True, exist_ok=True)

    kept_files, dropped_files = [], []
    for path, score in scores_list:
        if score >= effective_threshold:
            shutil.copy2(path, kept_dir / path.name)
            kept_files.append({"frame": path.name, "sharpness": round(score, 2)})
        else:
            dropped_files.append({"frame": path.name, "sharpness": round(score, 2)})

    print_sharpness_report(scores, effective_threshold, len(kept_files), len(raw_frames))

    if len(kept_files) < min_frames:
        raise RuntimeError(
            f"BLUR FILTER FAILURE: Only {len(kept_files)}/{len(raw_frames)} frames survived "
            f"threshold={effective_threshold:.1f} (minimum required: {min_frames}).\n"
            f"Either your capture has heavy motion blur (re-shoot slower with higher shutter speed) "
            f"or lower --blur-threshold (median sharpness was {np.median(scores):.1f})."
        )

    return {
        "total_extracted": len(raw_frames),
        "kept_count": len(kept_files),
        "dropped_blur_count": len(dropped_files),
        "threshold": round(effective_threshold, 2),
        "sharpness_stats": {
            "min": round(float(scores.min()), 2),
            "p10": round(float(np.percentile(scores, 10)), 2),
            "median": round(float(np.median(scores)), 2),
            "p90": round(float(np.percentile(scores, 90)), 2),
            "max": round(float(scores.max()), 2),
        },
        "kept_frames": [f["frame"] for f in kept_files],
        "dropped_blur_frames": [f["frame"] for f in dropped_files],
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

    # Check camera translation vs scene depth (detect pure-rotation degenerate capture)
    centers = np.stack([img.camera_center() for img in best_imgs.values()], axis=0)
    cam_spread = float(np.linalg.norm(centers.max(axis=0) - centers.min(axis=0)))
    scene_center = np.median(best_xyz, axis=0)
    median_dist = float(np.median(np.linalg.norm(centers - scene_center, axis=1)))
    baseline_ratio = cam_spread / max(median_dist, 1e-6)

    print("\n--- COLMAP Reconstruction Validation ---")
    print(f"Sub-models produced:     {len(submodels)} (largest: {best_sub.name})")
    print(f"Registered frames:       {reg_count}/{len(input_frames)} ({100.0 * reg_ratio:.1f}%)")
    print(f"Dropped frames:          {len(dropped_names)}")
    print(f"Sparse 3D points:        {pt_count}")
    print(f"Mean reprojection error: {mean_err:.3f} px")
    print(f"Camera baseline/depth:   {baseline_ratio:.2f} (orbit should be > 0.5)")
    if dropped_names:
        preview = ", ".join(dropped_names[:10]) + (" ..." if len(dropped_names) > 10 else "")
        print(f"Dropped frame sample:    {preview}")

    failures = []
    if len(submodels) > 1:
        sizes = [f"{s[0].name}:{s[1]} imgs" for s in model_stats]
        failures.append(
            f"SPLIT RECONSTRUCTION: COLMAP fragmented into {len(submodels)} disconnected models ({', '.join(sizes)}). "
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
    blur_threshold: float = 80.0,
    auto_percentile: float | None = None,
    min_frames: int = 25,
    matcher: str = "exhaustive",
    camera_model: str = "OPENCV",
    min_reg_ratio: float = 0.85,
    max_reproj_err: float = 1.5,
    use_gpu: bool = True,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "frames_raw"
    kept_dir = out_dir / "frames_sharp"

    raw_frames = extract_frames(video_path, raw_dir, fps=fps, max_dim=max_dim)
    blur_report = filter_blurry_frames(
        raw_frames, kept_dir, blur_threshold=blur_threshold,
        auto_percentile=auto_percentile, min_frames=min_frames,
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
            "blur_threshold": blur_threshold,
            "auto_percentile": auto_percentile,
            "matcher": matcher,
            "camera_model": camera_model,
        },
        "blur": blur_report,
        "colmap": sfm_report,
    }
    report_path = out_dir / "preprocess_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Preprocessing passed. Ready for training: {sfm_report['undistorted_dir']}")
    return report


def main():
    p = argparse.ArgumentParser(description="DUSTMOTE Phase 1: Video -> Sharp Frames -> Validated COLMAP")
    p.add_argument("video", type=Path, help="Input phone video (.mp4/.mov)")
    p.add_argument("--out-dir", type=Path, required=True, help="Scene working directory")
    p.add_argument("--fps", type=float, default=2.0, help="Frame extraction rate (default: 2.0)")
    p.add_argument("--max-dim", type=int, default=1600, help="Max image dimension px (default: 1600 for 8GB VRAM)")
    p.add_argument("--blur-threshold", type=float, default=80.0, help="Min variance-of-Laplacian sharpness")
    p.add_argument("--auto-percentile", type=float, default=None, help="Optional: drop bottom X%% sharpest frames instead of fixed threshold")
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
        blur_threshold=args.blur_threshold,
        auto_percentile=args.auto_percentile,
        min_frames=args.min_frames,
        matcher=args.matcher,
        camera_model=args.camera_model,
        min_reg_ratio=args.min_reg_ratio,
        max_reproj_err=args.max_reproj_err,
        use_gpu=not args.cpu_colmap,
    )


if __name__ == "__main__":
    main()