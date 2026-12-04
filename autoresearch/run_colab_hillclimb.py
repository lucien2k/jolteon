#!/usr/bin/env python3
"""Self-contained GPU autoresearch hillclimb runner for `colab exec -s jolteon-ar -f ...`.

Expects `/content/autoresearch_data.zip`, `/content/metal_rr_eval.py`, and
`/content/metal_rr_kpcn.bin` uploaded to `/content/`.
Outputs:
  - `/content/best_metal_rr_kpcn.bin` (exact 1,416 B fp16 weights)
  - `/content/results.tsv`
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import shutil
import sys
import time
import zipfile

import torch
import torch.nn as nn

sys.path.insert(0, "/content")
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

WORK = pathlib.Path("/content")
DATA_ROOT = WORK / "data"
BEST_BIN = WORK / "best_metal_rr_kpcn.bin"
RESULTS_TSV = WORK / "results.tsv"
TMP_BIN = WORK / "cand_rr.bin"


def ensure_data() -> None:
    if (DATA_ROOT / "val").exists() and len(list((DATA_ROOT / "val").glob("*.npz"))) > 0:
        return
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    chunks = sorted(WORK.glob("data_chunk_*.zip"))
    if chunks:
        print(f"[setup] Unzipping {len(chunks)} chunks into {DATA_ROOT}...", flush=True)
        for zp in chunks:
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(DATA_ROOT)
        return
    zip_path = WORK / "autoresearch_data.zip"
    print(f"[setup] Unzipping {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)...", flush=True)
    raw = WORK / "data_raw"
    if raw.exists():
        shutil.rmtree(raw)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw)
    candidates = [raw, raw / "autoresearch_data", raw / "out" / "autoresearch_data"]
    found = next(c for c in candidates if (c / "val").exists())
    if DATA_ROOT.exists():
        shutil.rmtree(DATA_ROOT)
    shutil.move(str(found), str(DATA_ROOT))
    if raw.exists():
        shutil.rmtree(raw, ignore_errors=True)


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

    # 1. Bit-exact parity gate
    base_path = WORK / "metal_rr_kpcn.bin"
    base_m = evaluate_weights_dir(DATA_ROOT, base_path, split="val", device=device)
    parity = base_m.get("metal_parity_srgb_l1", 1.0)
    print(
        f"[parity] PyTorch <-> Metal 3 sRGB L1 = {parity:.6f} "
        f"({'PASS' if parity < 0.005 else 'FAIL'})",
        flush=True,
    )
    assert parity < 0.005, f"Parity failed: {parity}"

    best_score = base_m["val_score"]
    best_m = dict(base_m)
    BEST_BIN.write_bytes(base_path.read_bytes())
    print(
        f"[baseline] VAL_SCORE={best_score:.6f} (noisy={base_m['noisy_val_score']:.6f}) "
        f"PSNR={base_m['psnr_db']:.2f}dB SSIM={base_m['ssim']:.4f} "
        f"L1={base_m['agx_l1']:.5f} Edge={base_m['edge_l1']:.5f} P999={base_m['p999']:.4f}",
        flush=True,
    )

    RESULTS_TSV.write_text("exp_id\tval_score\tpsnr_db\tssim\tagx_l1\tedge_l1\tp999\tstatus\thypothesis\n")
    with RESULTS_TSV.open("a") as f:
        f.write(
            f"exp00_baseline\t{base_m['val_score']:.6f}\t{base_m['psnr_db']:.2f}\t"
            f"{base_m['ssim']:.4f}\t{base_m['agx_l1']:.6f}\t{base_m['edge_l1']:.6f}\t"
            f"{base_m['p999']:.4f}\tkeep\tbaseline v6 weights\n"
        )

    # Preload train shards onto GPU for maximum throughput!
    t_load = time.perf_counter()
    train_shards = [load_shard(p, device) for p in train_paths]
    print(f"[data] Preloaded {len(train_shards)} train shards onto {device} in {time.perf_counter() - t_load:.1f}s", flush=True)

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
                v = float(s["meta_var"][0, y0:y0 + cs, x0:x0 + cs].mean().item())
                if v > best_v:
                    best_v, best_xy = v, (y0, x0)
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

    def run_experiment(exp_id: str, cfg: dict, budget_sec: float = 90.0) -> None:
        nonlocal best_score, best_m
        random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])

        if cfg.get("fresh_init"):
            init_w = {
                "W1": torch.randn(24, 16, device=device) * cfg.get("init_std", 0.15),
                "B1": torch.zeros(24, device=device),
                "W2": torch.randn(12, 24, device=device) * cfg.get("init_std", 0.10),
                "B2": torch.zeros(12, device=device),
            }
        else:
            init_w = unpack_kpcn_v6_weights(BEST_BIN.read_bytes(), device)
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
            pred = run_metal_rr_v6(batch, params, quantize_fp16=cfg.get("qat", True))
            ps = agx_tonemap_srgb(pred)
            gs = agx_tonemap_srgb(batch["gt_beauty"])
            diff = (ps - gs).abs()
            loss = (
                cfg["w_l1"] * diff.mean()
                + cfg["w_ssim"] * (1.0 - compute_ssim(ps, gs))
                + cfg["w_edge"] * compute_sobel_l1(ps, gs)
                + cfg.get("w_p99", 0.05) * torch.quantile(diff.reshape(-1), 0.995)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for k in ema:
                    ema[k].mul_(ema_decay).add_(params[k], alpha=1.0 - ema_decay)
            step += 1

            if step % 25 == 0:
                for tag, wdict in (("raw", params), ("ema", ema)):
                    b = pack_kpcn_v6_weights(wdict)
                    TMP_BIN.write_bytes(b)
                    m = evaluate_weights_dir(DATA_ROOT, TMP_BIN, split="val", device=device)
                    if m["val_score"] < local_best_score:
                        local_best_score = m["val_score"]
                        local_best = (b, m, tag)

        # Final eval
        for tag, wdict in (("raw", params), ("ema", ema)):
            b = pack_kpcn_v6_weights(wdict)
            TMP_BIN.write_bytes(b)
            m = evaluate_weights_dir(DATA_ROOT, TMP_BIN, split="val", device=device)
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
            TMP_BIN.write_bytes(pack_kpcn_v6_weights(ema))
            m = evaluate_weights_dir(DATA_ROOT, TMP_BIN, split="val", device=device)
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
        ("exp01_warm_exact_loss",   dict(lr=6e-3, min_lr=2e-4, crop=128, batch=8, w_l1=0.50, w_ssim=0.30, w_edge=0.15, w_p99=0.05, hard_mine=False, ema=0.985, seed=42,  hyp="warm-start exact val_score loss + EMA")),
        ("exp02_hard_mine_var",     dict(lr=4e-3, min_lr=1e-4, crop=160, batch=8, w_l1=0.50, w_ssim=0.30, w_edge=0.15, w_p99=0.08, hard_mine=True,  ema=0.990, seed=101, hyp="variance hard-patch mining + p995 firefly focus")),
        ("exp03_fresh_escape",      dict(lr=1.2e-2, min_lr=3e-4, crop=128, batch=8, w_l1=0.50, w_ssim=0.30, w_edge=0.15, w_p99=0.05, hard_mine=True,  ema=0.985, seed=777, fresh_init=True, hyp="fresh random init to escape v6 local minimum")),
        ("exp04_ssim_edge_192",     dict(lr=2.5e-3, min_lr=5e-5, crop=192, batch=6, w_l1=0.40, w_ssim=0.40, w_edge=0.20, w_p99=0.05, hard_mine=True,  ema=0.992, seed=202, hyp="larger 192px receptive crops + SSIM/edge emphasis")),
        ("exp05_perturbed_restart", dict(lr=5e-3, min_lr=1e-4, crop=160, batch=8, w_l1=0.50, w_ssim=0.30, w_edge=0.15, w_p99=0.05, hard_mine=True,  ema=0.990, seed=303, perturb=0.04, hyp="perturbed restart from best + cosine anneal")),
        ("exp06_polish_256",        dict(lr=6e-4, min_lr=2e-5, crop=256, batch=4, w_l1=0.50, w_ssim=0.30, w_edge=0.15, w_p99=0.05, hard_mine=False, ema=0.995, seed=404, wd=1e-5, hyp="low-LR 256px full-context polish")),
    ]

    for exp_id, cfg in experiments:
        run_experiment(exp_id, cfg, budget_sec=90.0)

    print("\n=== FINAL HILLCLIMB RESULT ===", flush=True)
    print(json.dumps(best_m, indent=2), flush=True)
    print(
        f"SUMMARY baseline={base_m['val_score']:.6f} best={best_m['val_score']:.6f} "
        f"delta={best_m['val_score'] - base_m['val_score']:+.6f} "
        f"psnr={base_m['psnr_db']:.2f}->{best_m['psnr_db']:.2f}dB "
        f"ssim={base_m['ssim']:.4f}->{best_m['ssim']:.4f} bytes={BEST_BIN.stat().st_size}",
        flush=True,
    )


if __name__ == "__main__":
    main()
