#!/usr/bin/env python3
"""Self-contained GPU autoresearch hillclimb runner for MetalRR v7 (`7,080 B` 5-bank KPCN).

Expects `/content/data/{train,val}/*.npz`, `/content/metal_rr_eval.py`,
`/content/metal_rr_v7_eval.py`, and `/content/metal_rr_kpcn.bin` (v6 1,416 B or v7 7,080 B).
Outputs:
  - `/content/best_metal_rr_v7.bin` (exact 7,080 B fp16 5-bank weights)
  - `/content/results_v7.tsv`
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import sys
import time
import zipfile

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/content")
from metal_rr_eval import (
    agx_tonemap_srgb,
    compute_metrics,
    compute_sobel_l1,
    compute_ssim,
    load_shard,
)
from metal_rr_v7_eval import (
    BANK_NAMES,
    METAL_RR_V7_BYTES,
    init_v7_from_v6_bytes,
    pack_kpcn_v7_weights,
    run_metal_rr_v7,
    unpack_kpcn_v7_weights,
)

WORK = pathlib.Path("/content")
DATA_ROOT = WORK / "data"
BEST_BIN = WORK / "best_metal_rr_v7.bin"
RESULTS_TSV = WORK / "results_v7.tsv"


def ensure_data() -> None:
    if (DATA_ROOT / "val").exists() and len(list((DATA_ROOT / "val").glob("*.npz"))) > 0:
        return
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    chunks = sorted(WORK.glob("data_chunk_*.zip"))
    if not chunks:
        raise FileNotFoundError("No /content/data or /content/data_chunk_*.zip found")
    print(f"[setup] Unzipping {len(chunks)} chunks into {DATA_ROOT}...", flush=True)
    for zp in chunks:
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(DATA_ROOT)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[gpu] PyTorch={torch.__version__} CUDA={torch.cuda.is_available()} "
        f"Device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
        flush=True,
    )
    ensure_data()
    train_paths = sorted((DATA_ROOT / "train").glob("*.npz"))
    val_paths = sorted((DATA_ROOT / "val").glob("*.npz"))
    print(f"[data] {len(train_paths)} train shards, {len(val_paths)} val shards", flush=True)

    t_load = time.perf_counter()
    train_shards = [load_shard(p, device) for p in train_paths]
    val_shards = [load_shard(p, device) for p in val_paths]
    print(
        f"[data] Preloaded {len(train_shards)} train + {len(val_shards)} val shards onto {device} "
        f"in {time.perf_counter() - t_load:.1f}s",
        flush=True,
    )

    @torch.no_grad()
    def eval_weights_gpu(weights_bytes: bytes) -> dict:
        w = unpack_kpcn_v7_weights(weights_bytes, device)
        agg = {k: [] for k in ("val_score", "agx_l1", "psnr_db", "ssim", "edge_l1", "p999")}
        for s in val_shards:
            pred = run_metal_rr_v7(s, w, quantize_fp16=True)
            m = compute_metrics(pred, s["gt_beauty"])
            for k in agg:
                agg[k].append(m[k])
        out = {k: float(np.mean(v)) for k, v in agg.items()}
        out["weight_bytes"] = len(weights_bytes)
        out["num_shards"] = len(val_shards)
        return out

    # Warm-start from Track A promoted v6 weights (exact parity at step 0!)
    base_raw = (WORK / "metal_rr_kpcn.bin").read_bytes()
    init_bytes = pack_kpcn_v7_weights(unpack_kpcn_v7_weights(base_raw, device))
    BEST_BIN.write_bytes(init_bytes)
    base_m = eval_weights_gpu(init_bytes)
    best_score = base_m["val_score"]
    best_m = dict(base_m)
    print(
        f"[v7_init] VAL_SCORE={best_score:.6f} PSNR={base_m['psnr_db']:.2f}dB "
        f"SSIM={base_m['ssim']:.4f} L1={base_m['agx_l1']:.5f} "
        f"Edge={base_m['edge_l1']:.5f} P999={base_m['p999']:.4f} bytes={len(init_bytes)}",
        flush=True,
    )

    RESULTS_TSV.write_text("exp_id\tval_score\tpsnr_db\tssim\tagx_l1\tedge_l1\tp999\tstatus\thypothesis\n")
    with RESULTS_TSV.open("a") as f:
        f.write(
            f"exp00_v7_init\t{base_m['val_score']:.6f}\t{base_m['psnr_db']:.2f}\t"
            f"{base_m['ssim']:.4f}\t{base_m['agx_l1']:.6f}\t{base_m['edge_l1']:.6f}\t"
            f"{base_m['p999']:.4f}\tkeep\tv7 exact warm-start from Track A\n"
        )

    KEYS = [
        "beauty_alpha", "albedo_rough", "normal_depth", "meta_var", "meta_oid",
        "rr_diff", "rr_spec", "rr_diff_alb", "rr_spec_alb", "rr_emit", "gt_beauty",
    ]

    def sample_crops(crop_size: int, batch_size: int, hard_mine: bool = False):
        out = {k: [] for k in KEYS}
        for _ in range(batch_size):
            s = random.choice(train_shards)
            h, w = s["beauty_alpha"].shape[1], s["beauty_alpha"].shape[2]
            cs = min(crop_size, h, w)
            n_try = 4 if hard_mine else 1
            best_xy, best_v = (0, 0), -1.0
            for _t in range(n_try):
                y0 = random.randint(0, h - cs)
                x0 = random.randint(0, w - cs)
                if n_try == 1:
                    best_xy = (y0, x0)
                    break
                # Variance + specular activity mining
                v = float(s["meta_var"][0, y0:y0 + cs, x0:x0 + cs].mean().item())
                sp = float(s["rr_spec"][0, y0:y0 + cs, x0:x0 + cs, :3].mean().item())
                score = v + 0.15 * sp
                if score > best_v:
                    best_v, best_xy = score, (y0, x0)
            y0, x0 = best_xy
            fx, fy = random.random() < 0.5, random.random() < 0.5
            for k in KEYS:
                t = s[k][:, y0:y0 + cs, x0:x0 + cs]
                if fx:
                    t = torch.flip(t, dims=[2])
                if fy:
                    t = torch.flip(t, dims=[1])
                out[k].append(t)
        return {k: torch.cat(v, dim=0) for k, v in out.items()}

    def run_experiment(exp_id: str, cfg: dict) -> None:
        nonlocal best_score, best_m
        budget_sec = float(cfg.get("budget", 90.0))
        random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])

        if cfg.get("init_hidden_std", 0.0) > 0.0:
            # Break symmetry in new banks' W1 while keeping W2=0 (exact step-0 parity!)
            init_w = init_v7_from_v6_bytes(base_raw, device, init_hidden_std=cfg["init_hidden_std"])
        else:
            init_w = unpack_kpcn_v7_weights(BEST_BIN.read_bytes(), device)
            if cfg.get("perturb", 0.0) > 0.0:
                for k in init_w:
                    init_w[k] = init_w[k] + torch.randn_like(init_w[k]) * cfg["perturb"]

        params = nn.ParameterDict({k: nn.Parameter(v.clone()) for k, v in init_w.items()})
        ema = {k: v.detach().clone() for k, v in params.items()}
        ema_decay = cfg.get("ema", 0.99)
        opt = torch.optim.AdamW(params.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 1e-4))

        local_best_score = best_score
        local_best = None
        t0 = time.perf_counter()
        step = 0
        while (time.perf_counter() - t0) < budget_sec:
            frac = min((time.perf_counter() - t0) / budget_sec, 1.0)
            lr = cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = lr

            batch = sample_crops(cfg["crop"], cfg["batch"], hard_mine=cfg.get("hard_mine", False))
            opt.zero_grad(set_to_none=True)
            pred = run_metal_rr_v7(batch, params, quantize_fp16=cfg.get("qat", True))
            ps = agx_tonemap_srgb(pred)
            gs = agx_tonemap_srgb(batch["gt_beauty"])
            diff = (ps - gs).abs()
            loss = (
                cfg["w_l1"] * diff.mean()
                + cfg["w_ssim"] * (1.0 - compute_ssim(ps, gs))
                + cfg["w_edge"] * compute_sobel_l1(ps, gs)
                + cfg.get("w_p99", 0.05) * torch.quantile(diff.reshape(-1), 0.995)
            )
            if not torch.isfinite(loss):
                print(f"  [{exp_id} step={step}] WARN non-finite loss, skipping step", flush=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for k in ema:
                    ema[k].mul_(ema_decay).add_(params[k], alpha=1.0 - ema_decay)
            step += 1

            if step % 25 == 0:
                raw_b = pack_kpcn_v7_weights(params)
                ema_b = pack_kpcn_v7_weights(ema)
                m_raw = eval_weights_gpu(raw_b)
                m_ema = eval_weights_gpu(ema_b)
                for tag, b, m in (("raw", raw_b, m_raw), ("ema", ema_b, m_ema)):
                    if m["val_score"] < local_best_score:
                        local_best_score = m["val_score"]
                        local_best = (b, m, tag)
                print(
                    f"  [{exp_id} step={step:4d} t={time.perf_counter()-t0:4.0f}s lr={lr:.1e}] "
                    f"loss={loss.item():.5f} raw={m_raw['val_score']:.5f} ema={m_ema['val_score']:.5f} "
                    f"best={local_best_score:.5f}",
                    flush=True,
                )

        # Final eval
        for tag, wdict in (("raw", params), ("ema", ema)):
            b = pack_kpcn_v7_weights(wdict)
            m = eval_weights_gpu(b)
            if m["val_score"] < local_best_score:
                local_best_score = m["val_score"]
                local_best = (b, m, tag)

        if local_best is not None:
            b, m, tag = local_best
            BEST_BIN.write_bytes(b)
            best_score, best_m = m["val_score"], m
            status = f"keep({tag})"
            print(
                f"[{exp_id}] NEW BEST ({step} steps, {tag}): VAL_SCORE={m['val_score']:.6f} "
                f"(delta={m['val_score'] - base_m['val_score']:+.6f}) "
                f"PSNR={m['psnr_db']:.2f}dB SSIM={m['ssim']:.4f} | {cfg['hyp']}",
                flush=True,
            )
        else:
            m = eval_weights_gpu(pack_kpcn_v7_weights(ema))
            status = "discard"
            print(
                f"[{exp_id}] discard ({step} steps): VAL_SCORE={m['val_score']:.6f} "
                f"(best={best_score:.6f}) | {cfg['hyp']}",
                flush=True,
            )

        with RESULTS_TSV.open("a") as f:
            f.write(
                f"{exp_id}\t{m['val_score']:.6f}\t{m['psnr_db']:.2f}\t{m['ssim']:.4f}\t"
                f"{m['agx_l1']:.6f}\t{m['edge_l1']:.6f}\t{m['p999']:.4f}\t{status}\t{cfg['hyp']}\n"
            )

    experiments = [
        ("exp01_v7_warm_all5",     dict(lr=5e-3, min_lr=3e-4, crop=128, batch=8, w_l1=0.50, w_ssim=0.30, w_edge=0.15, w_p99=0.05, hard_mine=False, ema=0.985, seed=42,  init_hidden_std=0.05, budget=100, hyp="warm-start all 5 banks (d1/d2/d4/s1/s2) + adaptive sigma/geoPow")),
        ("exp02_v7_hard_interior", dict(lr=3.5e-3, min_lr=2e-4, crop=160, batch=8, w_l1=0.50, w_ssim=0.30, w_edge=0.15, w_p99=0.08, hard_mine=True,  ema=0.990, seed=101, budget=100, hyp="variance+specular hard-patch mining + firefly focus")),
        ("exp03_v7_wide_224",      dict(lr=2.5e-3, min_lr=1e-4, crop=224, batch=4, w_l1=0.45, w_ssim=0.35, w_edge=0.15, w_p99=0.05, hard_mine=True,  ema=0.992, seed=202, budget=100, hyp="wide 224px crops for full step=1/2/4 receptive field")),
        ("exp04_v7_perturb_jump",  dict(lr=5e-3, min_lr=1e-4, crop=160, batch=8, w_l1=0.50, w_ssim=0.30, w_edge=0.15, w_p99=0.05, hard_mine=True,  ema=0.990, seed=303, perturb=0.025, budget=100, hyp="perturbed restart across all 5 banks + cosine anneal")),
        ("exp05_v7_ssim_edge_192", dict(lr=1.8e-3, min_lr=5e-5, crop=192, batch=6, w_l1=0.40, w_ssim=0.40, w_edge=0.20, w_p99=0.05, hard_mine=True,  ema=0.992, seed=404, budget=100, hyp="SSIM+Sobel edge sharpness refinement across all 5 banks")),
        ("exp06_v7_polish_256",    dict(lr=5e-4, min_lr=1e-5, crop=256, batch=4, w_l1=0.50, w_ssim=0.30, w_edge=0.15, w_p99=0.05, hard_mine=False, ema=0.995, seed=505, wd=1e-5, budget=110, hyp="low-LR 256px full-context polish")),
    ]

    for exp_id, cfg in experiments:
        run_experiment(exp_id, cfg)

    print("\n=== FINAL METALRR v7 HILLCLIMB RESULT ===", flush=True)
    print(json.dumps(best_m, indent=2), flush=True)
    print(
        f"SUMMARY v6_trackA={base_m['val_score']:.6f} v7_best={best_m['val_score']:.6f} "
        f"delta={best_m['val_score'] - base_m['val_score']:+.6f} "
        f"psnr={base_m['psnr_db']:.2f}->{best_m['psnr_db']:.2f}dB "
        f"ssim={base_m['ssim']:.4f}->{best_m['ssim']:.4f} bytes={BEST_BIN.stat().st_size}",
        flush=True,
    )


if __name__ == "__main__":
    main()
