"""Phase 2: gsplat trainer with checkpointing, validation renders, and .ply/.splat export."""

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.colmap_io import load_colmap_model

SH_C0 = 0.28209479177387814


def rgb_to_sh(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb - 0.5) / SH_C0


def create_ssim_window(window_size: int = 11, channel: int = 3, device="cuda") -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    window_2d = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
    return window_2d.expand(channel, 1, window_size, window_size).contiguous()


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """pred, target: [1, H, W, 3] in [0, 1]. Returns 1 - SSIM."""
    x = pred.permute(0, 3, 1, 2)
    y = target.permute(0, 3, 1, 2)
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=3)
    mu_y = F.conv2d(y, window, padding=pad, groups=3)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x2 = F.conv2d(x * x, window, padding=pad, groups=3) - mu_x2
    sigma_y2 = F.conv2d(y * y, window, padding=pad, groups=3) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=3) - mu_xy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2))
    return 1.0 - ssim_map.mean()


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred.clamp(0, 1), target.clamp(0, 1)).item()
    return float("inf") if mse < 1e-10 else float(-10.0 * math.log10(mse))


def load_dataset(colmap_dir: Path, val_every: int):
    sparse_dir = colmap_dir / "sparse" / "0"
    if not sparse_dir.exists():
        sparse_dir = colmap_dir / "sparse"
    images_dir = colmap_dir / "images"
    cameras, images, xyz, rgb, _, _ = load_colmap_model(sparse_dir)

    sorted_imgs = sorted(images.values(), key=lambda x: x.name)
    cam_centers = np.stack([im.camera_center() for im in sorted_imgs], axis=0)
    scene_center = cam_centers.mean(axis=0)
    scene_scale = float(np.max(np.linalg.norm(cam_centers - scene_center, axis=1)) * 1.1)
    scene_scale = max(scene_scale, 1.0)

    items = []
    for im in sorted_imgs:
        img_path = images_dir / im.name
        if not img_path.exists():
            continue
        cam = cameras[im.camera_id]
        pil_img = Image.open(img_path).convert("RGB")
        w, h = pil_img.size
        K = cam.K().copy()
        if w != cam.width or h != cam.height:
            K[0, :] *= w / cam.width
            K[1, :] *= h / cam.height
        arr = np.asarray(pil_img, dtype=np.float32) / 255.0
        items.append({
            "name": im.name,
            "image": torch.from_numpy(arr),
            "viewmat": torch.from_numpy(im.world_to_cam()),
            "K": torch.from_numpy(K),
            "width": w,
            "height": h,
        })

    if not items:
        raise RuntimeError(f"No matching images found in {images_dir}")

    train_items, val_items = [], []
    for idx, item in enumerate(items):
        if val_every > 0 and idx % val_every == 0:
            val_items.append(item)
        else:
            train_items.append(item)
    if not val_items:
        val_items = [train_items[0]]

    return train_items, val_items, xyz, rgb, scene_scale


def init_splats(xyz: np.ndarray, rgb: np.ndarray, sh_degree: int, device: str):
    N = xyz.shape[0]
    points = torch.from_numpy(xyz).float()
    colors = torch.from_numpy(rgb).float() / 255.0

    # Nearest-neighbor scale initialization
    tree = cKDTree(xyz)
    dists, _ = tree.query(xyz, k=min(4, N))
    mean_dist = np.mean(dists[:, 1:], axis=1) if dists.ndim > 1 and dists.shape[1] > 1 else np.full(N, 0.01)
    scales = torch.log(torch.from_numpy(np.clip(mean_dist, 1e-5, None)).float()).unsqueeze(-1).repeat(1, 3)

    quats = torch.zeros((N, 4), dtype=torch.float32)
    quats[:, 0] = 1.0
    opacities = torch.logit(torch.full((N,), 0.1, dtype=torch.float32))

    sh_dim = (sh_degree + 1) ** 2
    sh0 = rgb_to_sh(colors).unsqueeze(1)
    shN = torch.zeros((N, sh_dim - 1, 3), dtype=torch.float32)

    splats = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(points.to(device)),
        "scales": torch.nn.Parameter(scales.to(device)),
        "quats": torch.nn.Parameter(quats.to(device)),
        "opacities": torch.nn.Parameter(opacities.to(device)),
        "sh0": torch.nn.Parameter(sh0.to(device)),
        "shN": torch.nn.Parameter(shN.to(device)),
    })
    return splats


def build_optimizers(splats: torch.nn.ParameterDict, cfg: dict, scene_scale: float):
    lr = cfg["lr"]
    return {
        "means": torch.optim.Adam([splats["means"]], lr=lr["means_init"] * scene_scale, eps=1e-15),
        "scales": torch.optim.Adam([splats["scales"]], lr=lr["scales"], eps=1e-15),
        "quats": torch.optim.Adam([splats["quats"]], lr=lr["quats"], eps=1e-15),
        "opacities": torch.optim.Adam([splats["opacities"]], lr=lr["opacities"], eps=1e-15),
        "sh0": torch.optim.Adam([splats["sh0"]], lr=lr["sh0"], eps=1e-15),
        "shN": torch.optim.Adam([splats["shN"]], lr=lr["shN"], eps=1e-15),
    }


def export_ply(splats: torch.nn.ParameterDict, path: Path):
    means = splats["means"].detach().cpu().numpy()
    normals = np.zeros_like(means)
    f_dc = splats["sh0"].detach().cpu().numpy().reshape(-1, 3)
    shN = splats["shN"].detach().cpu().numpy()  # [N, K-1, 3]
    f_rest = shN.transpose(0, 2, 1).reshape(means.shape[0], -1)  # Inria channel-major order
    opacities = splats["opacities"].detach().cpu().numpy().reshape(-1, 1)
    scales = splats["scales"].detach().cpu().numpy()
    quats = F.normalize(splats["quats"].detach(), dim=-1).cpu().numpy()

    attr_names = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(f_rest.shape[1])]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    dtype_full = [(name, "f4") for name in attr_names]
    elements = np.empty(means.shape[0], dtype=dtype_full)
    attributes = np.concatenate([means, normals, f_dc, f_rest, opacities, scales, quats], axis=1)
    elements[:] = list(map(tuple, attributes))
    PlyData([PlyElement.describe(elements, "vertex")]).write(str(path))


def export_splat(splats: torch.nn.ParameterDict, path: Path):
    """Exports compact 32-byte/splat web format (antimatter15 / GaussianSplats3D)."""
    means = splats["means"].detach().cpu().numpy().astype(np.float32)
    scales = torch.exp(splats["scales"].detach()).cpu().numpy().astype(np.float32)
    quats = F.normalize(splats["quats"].detach(), dim=-1).cpu().numpy().astype(np.float32)
    opas = torch.sigmoid(splats["opacities"].detach()).cpu().numpy().astype(np.float32)
    sh0 = splats["sh0"].detach().cpu().numpy().reshape(-1, 3).astype(np.float32)

    # Sort by volume * opacity descending for progressive streaming
    order = np.argsort(-(np.prod(scales, axis=1) * opas))
    means, scales, quats, opas, sh0 = means[order], scales[order], quats[order], opas[order], sh0[order]

    rgb = np.clip((0.5 + SH_C0 * sh0) * 255.0, 0, 255).astype(np.uint8)
    alpha = np.clip(opas * 255.0, 0, 255).astype(np.uint8)[:, None]
    rgba = np.concatenate([rgb, alpha], axis=1)
    rot_u8 = np.clip(quats * 128.0 + 128.0, 0, 255).astype(np.uint8)

    # Interleave 32-byte records via structured array (fast)
    rec = np.empty(len(order), dtype=[
        ("pos", "<f4", (3,)),
        ("scale", "<f4", (3,)),
        ("rgba", "u1", (4,)),
        ("rot", "u1", (4,)),
    ])
    rec["pos"] = means
    rec["scale"] = scales
    rec["rgba"] = rgba
    rec["rot"] = rot_u8
    path.write_bytes(rec.tobytes())


def save_checkpoint(ckpt_path: Path, step: int, splats: torch.nn.ParameterDict, optimizers: dict, run_state: dict):
    """run_state carries what a resumed run needs to report honestly: elapsed time, metrics, last val PSNR."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".pt.tmp")
    torch.save({
        "step": step,
        "splats": {k: v.detach().cpu() for k, v in splats.items()},
        "optimizers": {k: opt.state_dict() for k, opt in optimizers.items()},
        "run_state": run_state,
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
            "numpy": np.random.get_state(),
        },
    }, tmp_path)
    tmp_path.replace(ckpt_path)  # never leave a half-written checkpoint behind if interrupted mid-save


def list_checkpoints(ckpt_dir: Path) -> list[Path]:
    return sorted(ckpt_dir.glob("step_*.pt")) if ckpt_dir.exists() else []


def prune_checkpoints(ckpt_dir: Path, keep: int):
    """Each checkpoint is ~350 MB at 500k splats; only the newest few are useful for resuming."""
    if keep <= 0:
        return
    for old in list_checkpoints(ckpt_dir)[:-keep]:
        old.unlink(missing_ok=True)


def train_scene(colmap_dir: Path, out_dir: Path, cfg_path: Path, resume: bool = True) -> dict:
    from gsplat import DefaultStrategy, MCMCStrategy, rasterization

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in PyTorch. Cannot train locally.")

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    torch.manual_seed(cfg.get("seed", 42))
    np.random.seed(cfg.get("seed", 42))
    device = "cuda"

    out_dir.mkdir(parents=True, exist_ok=True)
    val_dir = out_dir / "val_renders"
    val_dir.mkdir(exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"

    train_items, val_items, xyz, rgb, scene_scale = load_dataset(colmap_dir, cfg.get("val_every_n_frames", 8))
    print(f"[Train] Loaded {len(train_items)} train / {len(val_items)} val views | init pts={len(xyz)} | scale={scene_scale:.2f}")

    sh_degree = int(cfg.get("sh_degree", 3))
    splats = init_splats(xyz, rgb, sh_degree, device)
    optimizers = build_optimizers(splats, cfg, scene_scale)

    start_step = 0
    prior_elapsed = 0.0
    metrics_log = []
    last_val_psnr = None
    if not resume:
        # A fresh run must not leave older, higher-numbered checkpoints around for a later resume to pick up.
        for old in list_checkpoints(ckpt_dir):
            old.unlink()
    ckpts = list_checkpoints(ckpt_dir)
    if resume and ckpts:
        latest = ckpts[-1]
        print(f"[Train] Resuming from checkpoint: {latest.name}")
        data = torch.load(latest, map_location=device, weights_only=False)
        start_step = int(data["step"]) + 1
        for k, tensor in data["splats"].items():
            splats[k] = torch.nn.Parameter(tensor.to(device))
        optimizers = build_optimizers(splats, cfg, scene_scale)
        for k, state in data["optimizers"].items():
            optimizers[k].load_state_dict(state)
        run_state = data.get("run_state", {})  # absent in checkpoints written before this was added
        prior_elapsed = float(run_state.get("elapsed_seconds", 0.0))
        metrics_log = list(run_state.get("metrics_log", []))
        last_val_psnr = run_state.get("last_val_psnr")
        if "rng" in data:
            torch.set_rng_state(data["rng"]["torch"].cpu())
            torch.cuda.set_rng_state(data["rng"]["cuda"].cpu())
            np.random.set_state(data["rng"]["numpy"])
        if start_step > int(cfg["iterations"]):
            print(f"[Train] WARNING: checkpoint is at step {start_step}, past the configured "
                  f"{cfg['iterations']} iterations. Exporting it as-is; use --fresh to retrain shorter.")

    strat_name = cfg.get("strategy", "mcmc").lower()
    if strat_name == "mcmc":
        mc = cfg["mcmc"]
        strategy = MCMCStrategy(
            cap_max=int(mc["cap_max"]),
            noise_lr=float(mc["noise_lr"]),
            refine_start_iter=int(mc["refine_start_iter"]),
            refine_stop_iter=int(mc["refine_stop_iter"]),
            refine_every=int(mc["refine_every"]),
            min_opacity=float(mc["min_opacity"]),
        )
        strategy_state = strategy.initialize_state()
    else:
        dc = cfg["default_strategy"]
        strategy = DefaultStrategy(
            prune_opa=float(dc["prune_opa"]),
            grow_grad2d=float(dc["grow_grad2d"]),
            grow_scale3d=float(dc["grow_scale3d"]),
            prune_scale3d=float(dc["prune_scale3d"]),
            refine_start_iter=int(dc["refine_start_iter"]),
            refine_stop_iter=int(dc["refine_stop_iter"]),
            reset_every=int(dc["reset_every"]),
            refine_every=int(dc["refine_every"]),
        )
        strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    strategy.check_sanity(splats, optimizers)

    max_steps = int(cfg["iterations"])
    means_lr_init = cfg["lr"]["means_init"] * scene_scale
    means_lr_final = cfg["lr"]["means_final"] * scene_scale
    ssim_win = create_ssim_window(device=device)
    ssim_lambda = float(cfg.get("ssim_lambda", 0.2))
    keep_ckpts = int(cfg.get("keep_checkpoints", 2))
    sh_interval = int(cfg.get("sh_degree_interval", 1000))
    # "antialiased" = gsplat's Mip-Splatting-style compensation. The web viewer must be told to match it,
    # so the choice is recorded in train_summary.json / manifest.json and read back by viewer.html.
    antialiased = bool(cfg.get("antialiased", False))
    rasterize_mode = "antialiased" if antialiased else "classic"
    t0 = time.time() - prior_elapsed  # elapsed time is cumulative across resumes

    def run_state() -> dict:
        return {"elapsed_seconds": time.time() - t0, "metrics_log": metrics_log, "last_val_psnr": last_val_psnr}

    def render_view(item, active_sh: int, bg: torch.Tensor):
        viewmat = item["viewmat"].unsqueeze(0).to(device)
        K = item["K"].unsqueeze(0).to(device)
        colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
        renders, alphas, info = rasterization(
            means=splats["means"],
            quats=splats["quats"],
            scales=torch.exp(splats["scales"]),
            opacities=torch.sigmoid(splats["opacities"]),
            colors=colors,
            viewmats=viewmat,
            Ks=K,
            width=item["width"],
            height=item["height"],
            sh_degree=active_sh,
            backgrounds=bg,
            packed=False,
            rasterize_mode=rasterize_mode,
        )
        return renders, alphas, info

    def evaluate(step: int, active_sh: int) -> float:
        psnrs = []
        bg = torch.zeros((1, 3), device=device)
        with torch.no_grad():
            for i, item in enumerate(val_items):
                gt = item["image"].unsqueeze(0).to(device)
                pred, _, _ = render_view(item, active_sh, bg)
                psnrs.append(compute_psnr(pred, gt))
                if i < 2:
                    gt_np = (gt[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                    pr_np = (pred[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                    side = np.concatenate([gt_np, pr_np], axis=1)
                    Image.fromarray(side).save(val_dir / f"step_{step:06d}_val{i}.png")
                    if i == 0:
                        Image.fromarray(pr_np).save(out_dir / "preview.png")
        return float(np.mean(psnrs))

    final_eval_done = False
    for step in range(start_step, max_steps):
        # Exponential decay on means LR
        t = step / max(max_steps - 1, 1)
        cur_means_lr = math.exp(math.log(means_lr_init) * (1 - t) + math.log(means_lr_final) * t)
        for pg in optimizers["means"].param_groups:
            pg["lr"] = cur_means_lr

        active_sh = min(step // sh_interval, sh_degree)
        item = train_items[np.random.randint(len(train_items))]
        gt = item["image"].unsqueeze(0).to(device)
        bg = torch.rand((1, 3), device=device) if cfg.get("random_background", False) else torch.zeros((1, 3), device=device)

        renders, _, info = render_view(item, active_sh, bg)
        if strat_name != "mcmc":
            strategy.step_pre_backward(params=splats, optimizers=optimizers, state=strategy_state, step=step, info=info)

        l1 = F.l1_loss(renders, gt)
        ssim_l = ssim_loss(renders, gt, ssim_win)
        loss = (1.0 - ssim_lambda) * l1 + ssim_lambda * ssim_l

        if strat_name == "mcmc":
            loss = (
                loss
                + float(cfg["mcmc"]["opacity_reg"]) * torch.sigmoid(splats["opacities"]).mean()
                + float(cfg["mcmc"]["scale_reg"]) * torch.exp(splats["scales"]).mean()
            )

        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)

        if strat_name == "mcmc":
            strategy.step_post_backward(
                params=splats, optimizers=optimizers, state=strategy_state,
                step=step, info=info, lr=cur_means_lr,
            )
        else:
            strategy.step_post_backward(
                params=splats, optimizers=optimizers, state=strategy_state,
                step=step, info=info, packed=False,
            )

        if step % int(cfg["log_interval"]) == 0 or step == max_steps - 1:
            train_psnr = compute_psnr(renders.detach(), gt)
            vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            elapsed = time.time() - t0
            print(
                f"step {step:5d}/{max_steps} | loss={loss.item():.4f} | "
                f"train_psnr={train_psnr:.2f} dB | gs={len(splats['means']):,} | "
                f"vram={vram_mb:.0f} MB | {elapsed:.0f}s"
            )
            metrics_log.append({
                "step": step, "loss": round(loss.item(), 5),
                "train_psnr": round(train_psnr, 2), "num_gaussians": int(len(splats["means"])),
            })

        if (step > 0 and step % int(cfg["val_interval"]) == 0) or step == max_steps - 1:
            last_val_psnr = evaluate(step, active_sh)
            final_eval_done = step == max_steps - 1
            print(f"  >>> [VAL step {step}] PSNR = {last_val_psnr:.2f} dB (renders saved to {val_dir})")

        if step > 0 and step % int(cfg["checkpoint_interval"]) == 0:
            save_checkpoint(ckpt_dir / f"step_{step:06d}.pt", step, splats, optimizers, run_state())
            prune_checkpoints(ckpt_dir, keep_ckpts)

    final_step = max(max_steps, start_step) - 1
    if not final_eval_done:
        # e.g. resumed from a checkpoint that was already at the end: still report a real PSNR, not 0.
        last_val_psnr = evaluate(final_step, min(final_step // sh_interval, sh_degree))
        print(f"  >>> [VAL step {final_step}] PSNR = {last_val_psnr:.2f} dB")

    # Final checkpoint & exports
    if start_step < max_steps:
        save_checkpoint(ckpt_dir / f"step_{final_step + 1:06d}.pt", final_step, splats, optimizers, run_state())
        prune_checkpoints(ckpt_dir, keep_ckpts)
    ply_path = out_dir / "scene.ply"
    splat_path = out_dir / "scene.splat"
    print(f"\n[Export] Writing {ply_path.name} and {splat_path.name} ({len(splats['means']):,} Gaussians)...")
    export_ply(splats, ply_path)
    export_splat(splats, splat_path)

    summary = {
        "iterations": max_steps,
        "strategy": strat_name,
        "sh_degree": sh_degree,
        "antialiased": antialiased,
        "resumed_from_step": start_step if start_step > 0 else None,
        "num_gaussians": int(len(splats["means"])),
        "val_psnr_db": round(last_val_psnr, 2),
        "train_seconds": round(time.time() - t0, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "ply_mb": round(ply_path.stat().st_size / (1024 ** 2), 2),
        "splat_mb": round(splat_path.stat().st_size / (1024 ** 2), 2),
        "history": metrics_log,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] Training finished in {summary['train_seconds']}s | Val PSNR: {summary['val_psnr_db']} dB")
    return summary


def main():
    p = argparse.ArgumentParser(description="DUSTMOTE Phase 2: Train 3D Gaussian Splat with gsplat")
    p.add_argument("--colmap-dir", type=Path, required=True, help="Undistorted COLMAP folder (from Phase 1)")
    p.add_argument("--out-dir", type=Path, required=True, help="Output folder for scene artifacts")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints and train from scratch")
    args = p.parse_args()
    train_scene(args.colmap_dir, args.out_dir, args.config, resume=not args.no_resume)


if __name__ == "__main__":
    main()