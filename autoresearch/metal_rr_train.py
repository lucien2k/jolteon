#!/usr/bin/env python3
"""Agent-editable Colab autoresearch trainer for Jolteon MetalRR (`metal_rr_kpcn.bin`).

Modify THIS file during autoresearch iterations. Keep `metal_rr_eval.py` immutable!

Default mode (Track A — Drop-In MetalRR v6, 1,416 B exact):
  - Optimizes the exact `16 -> 24 -> 12` fp16 KPCN weights inside Jolteon's 7-pass pipeline
    with zero Metal shader changes required (`--rr-weights out/best_rr.bin` hot-swaps live!).
  - Supports fixed wall-clock budget (`--budget-sec 240`, classic 4–5 min Colab autoresearch)
    or fixed step count (`--steps 100` for quick local smoke tests).

Usage:
    python3 autoresearch/metal_rr_train.py \
        --data out/autoresearch_data \
        --init crates/jolteon-gpu/weights/metal_rr_kpcn.bin \
        --out out/best_metal_rr_kpcn.bin \
        --budget-sec 240
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn

from metal_rr_eval import (
    agx_tonemap_srgb,
    compute_sobel_l1,
    compute_ssim,
    evaluate_weights_dir,
    load_shard,
    pack_kpcn_v6_weights,
    run_metal_rr_v6,
    unpack_kpcn_v6_weights,
)


# ─────────────────────────────────────────────────────────────────────────────
# Hyperparameters (primary autoresearch surface!)
# ─────────────────────────────────────────────────────────────────────────────

CFG = {
    "crop_size": 128,
    "batch_crops": 4,
    "lr": 3e-3,
    "min_lr": 1e-4,
    "weight_decay": 1e-4,
    "grad_clip": 1.0,
    "w_l1": 0.50,
    "w_ssim": 0.30,
    "w_edge": 0.15,
    "w_charbonnier": 0.05,
    "w_hdr_log": 0.05,
    "quantize_fp16": True,
    "seed": 42,
}


def random_crop_batch(
    shards: List[Dict[str, torch.Tensor]],
    crop_size: int,
    batch_crops: int,
) -> Dict[str, torch.Tensor]:
    keys = [
        "beauty_alpha", "albedo_rough", "normal_depth", "meta_var", "meta_oid",
        "rr_diff", "rr_spec", "rr_diff_alb", "rr_spec_alb", "rr_emit", "gt_beauty",
    ]
    out: Dict[str, List[torch.Tensor]] = {k: [] for k in keys}
    for _ in range(batch_crops):
        s = random.choice(shards)
        h, w = s["beauty_alpha"].shape[1], s["beauty_alpha"].shape[2]
        cs = min(crop_size, h, w)
        y0 = random.randint(0, h - cs)
        x0 = random.randint(0, w - cs)
        flip_x = random.random() < 0.5
        flip_y = random.random() < 0.5
        for k in keys:
            t = s[k][:, y0:y0 + cs, x0:x0 + cs]
            if flip_x:
                t = torch.flip(t, dims=[2])
            if flip_y:
                t = torch.flip(t, dims=[1])
            out[k].append(t)
    return {k: torch.cat(v, dim=0) for k, v in out.items()}


def training_loss(pred_hdr: torch.Tensor, gt_hdr: torch.Tensor) -> torch.Tensor:
    pred_srgb = agx_tonemap_srgb(pred_hdr)
    gt_srgb = agx_tonemap_srgb(gt_hdr)
    diff = pred_srgb - gt_srgb
    l1 = diff.abs().mean()
    charb = torch.sqrt(diff * diff + 1e-6).mean()
    ssim_loss = 1.0 - compute_ssim(pred_srgb, gt_srgb)
    edge_loss = compute_sobel_l1(pred_srgb, gt_srgb)
    hdr_log = (torch.log1p(pred_hdr.clamp(min=0.0)) - torch.log1p(gt_hdr.clamp(min=0.0))).abs().mean()
    return (
        CFG["w_l1"] * l1
        + CFG["w_ssim"] * ssim_loss
        + CFG["w_edge"] * edge_loss
        + CFG["w_charbonnier"] * charb
        + CFG["w_hdr_log"] * hdr_log
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train / hillclimb Jolteon MetalRR v6 weights")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--init", type=Path, default=Path("crates/jolteon-gpu/weights/metal_rr_kpcn.bin"))
    ap.add_argument("--out", type=Path, default=Path("out/best_metal_rr_kpcn.bin"))
    ap.add_argument("--budget-sec", type=float, default=240.0, help="Fixed wall-clock training budget in seconds")
    ap.add_argument("--steps", type=int, default=0, help="Optional fixed step cap (overrides budget if > 0)")
    ap.add_argument("--eval-every", type=int, default=25)
    args = ap.parse_args()

    random.seed(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[MetalRR-Train] device={device} budget={args.budget_sec:.0f}s steps={args.steps}", flush=True)

    train_paths = sorted((args.data / "train").glob("*.npz"))
    if not train_paths:
        raise FileNotFoundError(f"No training shards in {args.data / 'train'}")
    train_shards = [load_shard(p, device) for p in train_paths]
    print(f"[MetalRR-Train] loaded {len(train_shards)} train shards", flush=True)

    if args.init.exists():
        init_w = unpack_kpcn_v6_weights(args.init.read_bytes(), device)
        print(f"[MetalRR-Train] warm-starting from {args.init}", flush=True)
    else:
        init_w = {
            "W1": torch.randn(24, 16, device=device) * 0.15,
            "B1": torch.zeros(24, device=device),
            "W2": torch.randn(12, 24, device=device) * 0.10,
            "B2": torch.zeros(12, device=device),
        }

    params = nn.ParameterDict({k: nn.Parameter(v.clone()) for k, v in init_w.items()})
    opt = torch.optim.AdamW(params.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out.with_suffix(".tmp.bin")
    tmp_path.write_bytes(pack_kpcn_v6_weights(params))
    base_metrics = evaluate_weights_dir(args.data, tmp_path, split="val", device=device)
    best_score = base_metrics["val_score"]
    args.out.write_bytes(tmp_path.read_bytes())
    print(
        f"[step=0] baseline VAL_SCORE={best_score:.6f} (noisy={base_metrics['noisy_val_score']:.6f}, "
        f"PSNR={base_metrics['psnr_db']:.2f}dB, SSIM={base_metrics['ssim']:.4f})",
        flush=True,
    )

    t0 = time.perf_counter()
    step = 0
    while True:
        elapsed = time.perf_counter() - t0
        if args.steps > 0:
            if step >= args.steps:
                break
            frac = step / max(args.steps, 1)
        else:
            if elapsed >= args.budget_sec:
                break
            frac = min(elapsed / max(args.budget_sec, 1e-3), 1.0)

        # Cosine LR schedule
        lr = CFG["min_lr"] + 0.5 * (CFG["lr"] - CFG["min_lr"]) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr

        batch = random_crop_batch(train_shards, CFG["crop_size"], CFG["batch_crops"])
        opt.zero_grad(set_to_none=True)
        pred = run_metal_rr_v6(batch, params, quantize_fp16=CFG["quantize_fp16"])
        loss = training_loss(pred, batch["gt_beauty"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.parameters(), CFG["grad_clip"])
        opt.step()
        step += 1

        if step % args.eval_every == 0 or (args.steps > 0 and step == args.steps):
            tmp_path.write_bytes(pack_kpcn_v6_weights(params))
            m = evaluate_weights_dir(args.data, tmp_path, split="val", device=device)
            improved = ""
            if m["val_score"] < best_score:
                best_score = m["val_score"]
                args.out.write_bytes(tmp_path.read_bytes())
                improved = " *NEW BEST*"
            print(
                f"[step={step:4d} t={time.perf_counter() - t0:5.1f}s lr={lr:.2e}] "
                f"train_loss={loss.item():.5f} VAL_SCORE={m['val_score']:.6f} "
                f"PSNR={m['psnr_db']:.2f}dB SSIM={m['ssim']:.4f}{improved}",
                flush=True,
            )

    # Final evaluation of saved best checkpoint
    tmp_path.unlink(missing_ok=True)
    final_m = evaluate_weights_dir(args.data, args.out, split="val", device=device)
    print("\n=== FINAL BEST CHECKPOINT ===")
    print(json.dumps(final_m, indent=2))
    print(
        f"RESULT baseline={base_metrics['val_score']:.6f} best={final_m['val_score']:.6f} "
        f"delta={final_m['val_score'] - base_metrics['val_score']:+.6f} "
        f"psnr={final_m['psnr_db']:.2f}dB ssim={final_m['ssim']:.4f} bytes={final_m['weight_bytes']}"
    )


if __name__ == "__main__":
    main()
