#!/usr/bin/env python3
"""Immutable bit-exact PyTorch mirror & evaluation harness for Jolteon MetalRR v7.

MetalRR v7 (`7,080 B` = 5 x `1,416 B` fp16 KPCN banks):
  - Bank 0: Diffuse KPCN step=1 (fine 3x3 + learned sigmaLum, sigmaChr, geoPow)
  - Bank 1: Diffuse KPCN step=2 (medium 5x5 + learned sigmaLum, sigmaChr, geoPow)
  - Bank 2: Diffuse KPCN step=4 (wide 9x9 + learned sigmaLum, sigmaChr, geoPow)
  - Bank 3: Specular KPCN step=1 (fine glossy 3x3 + learned sigmaL, geoPow, sigmaC)
  - Bank 4: Specular KPCN step=2 (broad glossy 5x5 + learned sigmaL, geoPow, sigmaC)

Every bank is an identical `16 -> 24 -> 12` `half4` MLP (`KPCNWeights`, 1,416 B).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from metal_rr_eval import (
    METAL_RR_V6_BYTES,
    _fp16_ste,
    _gather_3x3,
    agx_tonemap_srgb,
    compute_metrics,
    compute_sobel_l1,
    compute_ssim,
    load_shard,
    luma,
    pack_kpcn_v6_weights,
    rgb_to_ycocg,
    rr_sharc_pre,
    safe_log_hdr,
    unpack_kpcn_v6_weights,
    ycocg_to_rgb,
)

METAL_RR_V7_BANKS = 5
METAL_RR_V7_BYTES = METAL_RR_V6_BYTES * METAL_RR_V7_BANKS  # 7,080 B
BANK_NAMES = ("d1", "d2", "d4", "s1", "s2")


def unpack_kpcn_v7_weights(raw_bytes: bytes, device: torch.device) -> Dict[str, torch.Tensor]:
    """Unpack 7,080 B v7 weights (or auto-expand legacy 1,416 B v6 weights) into a flat param dict."""
    if len(raw_bytes) == METAL_RR_V6_BYTES:
        return init_v7_from_v6_bytes(raw_bytes, device)
    if len(raw_bytes) != METAL_RR_V7_BYTES:
        raise ValueError(f"Expected {METAL_RR_V7_BYTES} B (v7) or {METAL_RR_V6_BYTES} B (v6), got {len(raw_bytes)} B")
    out: Dict[str, torch.Tensor] = {}
    for bi, name in enumerate(BANK_NAMES):
        chunk = raw_bytes[bi * METAL_RR_V6_BYTES : (bi + 1) * METAL_RR_V6_BYTES]
        sub = unpack_kpcn_v6_weights(chunk, device)
        for k, v in sub.items():
            out[f"{name}_{k}"] = v
    return out


def pack_kpcn_v7_weights(weights: Dict[str, torch.Tensor]) -> bytes:
    parts = []
    for name in BANK_NAMES:
        sub = {k: weights[f"{name}_{k}"] for k in ("W1", "B1", "W2", "B2")}
        parts.append(pack_kpcn_v6_weights(sub))
    blob = b"".join(parts)
    assert len(blob) == METAL_RR_V7_BYTES
    return blob


def init_v7_from_v6_bytes(v6_bytes: bytes, device: torch.device, init_hidden_std: float = 0.0) -> Dict[str, torch.Tensor]:
    """Construct exact v6-equivalent 5-bank v7 weights from a 1,416 B v6 bank.

    If `init_hidden_std > 0`, adds tiny symmetry-breaking noise to `W1` of banks d2/d4/s1/s2
    while keeping `W2 = 0`, so step-0 output is STILL bit-exact v6 while gradients flow into `W1`/`B1`!
    """
    b0 = unpack_kpcn_v6_weights(v6_bytes, device)
    b0["W2"] = b0["W2"].clone()
    b0["B2"] = b0["B2"].clone()
    b0["W2"][9:12].zero_()
    b0["B2"][9:12].zero_()

    gauss_logits = torch.tensor(
        [math.log(w) for w in (0.0625, 0.125, 0.0625, 0.125, 0.25, 0.125, 0.0625, 0.125, 0.0625)],
        dtype=torch.float32,
        device=device,
    )
    spec_logits = torch.tensor(
        [math.log(0.5), math.log(0.5), math.log(0.5), math.log(0.5), 0.0, math.log(0.5), math.log(0.5), math.log(0.5), math.log(0.5)],
        dtype=torch.float32,
        device=device,
    )

    out: Dict[str, torch.Tensor] = {}
    for k, v in b0.items():
        out[f"d1_{k}"] = v

    for name, logits in (("d2", gauss_logits), ("d4", gauss_logits), ("s1", spec_logits), ("s2", spec_logits)):
        w1 = torch.randn(24, 16, device=device) * init_hidden_std if init_hidden_std > 0.0 else torch.zeros(24, 16, device=device)
        b1 = torch.zeros(24, device=device)
        w2 = torch.zeros(12, 24, device=device)
        b2 = torch.zeros(12, device=device)
        b2[:9] = logits
        out[f"{name}_W1"] = w1
        out[f"{name}_B1"] = b1
        out[f"{name}_W2"] = w2
        out[f"{name}_B2"] = b2
    return out


def _eval_kpcn_mlp(
    x: torch.Tensor,  # [B, H, W, 16]
    weights: Dict[str, torch.Tensor],
    bank: str,
    quantize_fp16: bool,
) -> torch.Tensor:
    x_q = _fp16_ste(x, quantize_fp16)
    w1_q = _fp16_ste(weights[f"{bank}_W1"], quantize_fp16)
    b1_q = _fp16_ste(weights[f"{bank}_B1"], quantize_fp16)
    w2_q = _fp16_ste(weights[f"{bank}_W2"], quantize_fp16)
    b2_q = _fp16_ste(weights[f"{bank}_B2"], quantize_fp16)

    h = _fp16_ste(F.linear(x_q, w1_q, b1_q), quantize_fp16)
    h = _fp16_ste(h * torch.sigmoid(h.clamp(-12.0, 12.0)), quantize_fp16)
    return _fp16_ste(F.linear(h, w2_q, b2_q), quantize_fp16)


def rr_kpcn_diffuse_v7_pass(
    in_irrad: torch.Tensor,   # [B, H, W, 4]
    normal: torch.Tensor,     # [B, H, W, 3]
    depth: torch.Tensor,      # [B, H, W]
    rough: torch.Tensor,      # [B, H, W]
    var: torch.Tensor,        # [B, H, W]
    oid: torch.Tensor,        # [B, H, W] int64
    weights: Dict[str, torch.Tensor],
    step_size: int,
    quantize_fp16: bool = True,
) -> torch.Tensor:
    pass_idx = 0 if step_size <= 1 else (1 if step_size <= 2 else 2)
    bank = BANK_NAMES[pass_idx]

    c0 = in_irrad[..., :3]
    hist_n = in_irrad[..., 3:4]
    d0 = depth.clamp(max=1e6)
    n0 = F.normalize(normal + 1e-5, dim=-1)
    r0 = rough.clamp(0.0, 1.0)
    var0 = var.clamp(min=0.0025)

    c0_ycc = rgb_to_ycocg(c0)
    l0 = c0_ycc[..., 0]

    c_taps = _gather_3x3(c0, step_size)
    n_taps = F.normalize(_gather_3x3(normal, step_size) + 1e-5, dim=-1)
    d_taps = _gather_3x3(d0.unsqueeze(-1), step_size).squeeze(-1)
    oid_taps = _gather_3x3(oid.unsqueeze(-1).float(), step_size).squeeze(-1).long()

    ycc_taps = rgb_to_ycocg(c_taps)
    wd = torch.exp(-(d0.unsqueeze(-1) - d_taps).abs() / (0.06 * d0.unsqueeze(-1) * float(step_size)).clamp(min=0.015))
    wn = (n0.unsqueeze(-2) * n_taps).sum(dim=-1).clamp(min=0.0).pow(32.0)
    wid = torch.where(oid.unsqueeze(-1) == oid_taps, torch.ones_like(wd), torch.full_like(wd, 0.15))

    center_mask = torch.zeros(9, dtype=torch.bool, device=c0.device)
    center_mask[4] = True
    tap_geo = torch.where(center_mask, torch.ones_like(wd), (wd * wn * wid).clamp(min=1e-4))
    tap_dlum = torch.where(center_mask, torch.zeros_like(wd), (l0.unsqueeze(-1) - ycc_taps[..., 0]).abs())

    lv = safe_log_hdr(c_taps)
    m1_log = lv.mean(dim=3)
    sd_log = torch.sqrt((lv.square().mean(dim=3) - m1_log.square()).clamp(min=0.0) + 1e-12)
    l_curr = safe_log_hdr(c0)

    pass_feat = torch.full_like(r0, float(pass_idx) * 0.5)
    ones = torch.ones_like(r0)
    d0_feat = (d0 * 0.1).clamp(max=100.0)
    l0_feat = l0.clamp(max=24.0)
    hist_feat = (hist_n.squeeze(-1) / 24.0).clamp(max=16.0)

    x = torch.stack([
        l_curr[..., 0], l_curr[..., 1], l_curr[..., 2], torch.sqrt(var0),
        hist_feat, pass_feat, m1_log[..., 0], m1_log[..., 1],
        m1_log[..., 2], sd_log[..., 0], sd_log[..., 1], sd_log[..., 2],
        r0, ones, d0_feat, l0_feat,
    ], dim=-1)

    out_f = _eval_kpcn_mlp(x, weights, bank, quantize_fp16)

    sigma_lum = (1.85 * torch.sqrt(var0)).clamp(min=0.09) * torch.exp(out_f[..., 9].clamp(-2.0, 2.5))
    sigma_chr = sigma_lum * 2.3 * torch.exp(out_f[..., 10].clamp(-1.5, 2.0))
    geo_pow = torch.exp(out_f[..., 11].clamp(-1.5, 1.5))

    logits = out_f[..., :9]
    k_pred = torch.exp((logits - logits.max(dim=-1, keepdim=True).values).clamp(-10.0, 0.0))

    w_g = torch.where(center_mask, torch.ones_like(tap_geo), tap_geo.pow(geo_pow.unsqueeze(-1)))
    w_l = torch.where(center_mask, torch.ones_like(tap_dlum), torch.exp(-tap_dlum / sigma_lum.unsqueeze(-1)))
    w_c = torch.where(center_mask, torch.ones_like(tap_dlum), torch.exp(-tap_dlum / sigma_chr.unsqueeze(-1)))

    wl = k_pred * w_g * w_l
    wc = k_pred * w_g * w_c
    lum_out = (ycc_taps[..., 0] * wl).sum(dim=-1) / wl.sum(dim=-1).clamp(min=1e-5)
    chr_out = (ycc_taps[..., 1:3] * wc.unsqueeze(-1)).sum(dim=-2) / wc.sum(dim=-1, keepdim=True).clamp(min=1e-5)

    filtered = ycocg_to_rgb(torch.cat([lum_out.unsqueeze(-1), chr_out], dim=-1)).clamp(0.0, 24.0)
    out_rgb = torch.where((d0 >= 1e5).unsqueeze(-1), c0, filtered)
    return torch.cat([_fp16_ste(out_rgb, quantize_fp16), hist_n], dim=-1)


def rr_spec_kpcn_v7_pass(
    in_spec: torch.Tensor,    # [B, H, W, 4]
    normal: torch.Tensor,     # [B, H, W, 3]
    depth: torch.Tensor,      # [B, H, W]
    rough: torch.Tensor,      # [B, H, W]
    var: torch.Tensor,        # [B, H, W]
    weights: Dict[str, torch.Tensor],
    step_size: int,
    quantize_fp16: bool = True,
) -> torch.Tensor:
    pass_idx = 3 if step_size <= 1 else 4
    bank = BANK_NAMES[pass_idx]

    c0 = in_spec[..., :3]
    hit_dist = in_spec[..., 3]
    d0 = depth.clamp(max=1e6)
    r0 = rough.clamp(0.0, 1.0)
    n0 = F.normalize(normal + 1e-5, dim=-1)
    var0 = var.clamp(min=0.002)

    phys_foot = (r0 * r0 * (0.45 + 0.55 * hit_dist.clamp(max=4.0))).clamp(0.05, 1.0)
    base_sigma_l = (1.5 * torch.sqrt(var0) * (0.6 + 1.2 * phys_foot)).clamp(min=0.08)
    n_pow = 96.0 + (20.0 - 96.0) * r0
    l0 = luma(c0)

    s_taps = _gather_3x3(c0, step_size)
    n_taps = F.normalize(_gather_3x3(normal, step_size) + 1e-5, dim=-1)
    d_taps = _gather_3x3(d0.unsqueeze(-1), step_size).squeeze(-1)
    r_taps = _gather_3x3(r0.unsqueeze(-1), step_size).squeeze(-1)

    ycc_taps = rgb_to_ycocg(s_taps)
    wd = torch.exp(-(d0.unsqueeze(-1) - d_taps).abs() / (0.05 * d0.unsqueeze(-1) * float(step_size)).clamp(min=0.015))
    wn = (n0.unsqueeze(-2) * n_taps).sum(dim=-1).clamp(min=0.0).pow(n_pow.unsqueeze(-1))
    wr = torch.exp(-(r0.unsqueeze(-1) - r_taps).abs() / 0.12)

    center_mask = torch.zeros(9, dtype=torch.bool, device=c0.device)
    center_mask[4] = True
    tap_geo = torch.where(center_mask, torch.ones_like(wd), (wd * wn * wr).clamp(min=1e-4))
    tap_dlum = torch.where(center_mask, torch.zeros_like(wd), (l0.unsqueeze(-1) - luma(s_taps)).abs())

    lv = safe_log_hdr(s_taps)
    m1_log = lv.mean(dim=3)
    sd_log = torch.sqrt((lv.square().mean(dim=3) - m1_log.square()).clamp(min=0.0) + 1e-12)
    l_curr = safe_log_hdr(c0)

    step_feat = torch.full_like(r0, float(step_size) * 0.5)
    hit_feat = hit_dist.clamp(max=8.0) * 0.125
    d0_feat = (d0 * 0.1).clamp(max=100.0)
    l0_feat = l0.clamp(max=24.0)

    x = torch.stack([
        l_curr[..., 0], l_curr[..., 1], l_curr[..., 2], torch.sqrt(var0),
        hit_feat, phys_foot, m1_log[..., 0], m1_log[..., 1],
        m1_log[..., 2], sd_log[..., 0], sd_log[..., 1], sd_log[..., 2],
        r0, step_feat, d0_feat, l0_feat,
    ], dim=-1)

    out_f = _eval_kpcn_mlp(x, weights, bank, quantize_fp16)

    sigma_l = base_sigma_l * torch.exp(out_f[..., 9].clamp(-2.0, 2.5))
    geo_pow = torch.exp(out_f[..., 10].clamp(-1.5, 1.5))
    sigma_c = sigma_l * torch.exp(out_f[..., 11].clamp(-1.5, 2.5))

    logits = out_f[..., :9]
    k_pred = torch.exp((logits - logits.max(dim=-1, keepdim=True).values).clamp(-10.0, 0.0))

    w_g = torch.where(center_mask, torch.ones_like(tap_geo), tap_geo.pow(geo_pow.unsqueeze(-1)))
    w_l = torch.where(center_mask, torch.ones_like(tap_dlum), torch.exp(-tap_dlum / sigma_l.unsqueeze(-1)))
    w_c = torch.where(center_mask, torch.ones_like(tap_dlum), torch.exp(-tap_dlum / sigma_c.unsqueeze(-1)))

    wl = k_pred * w_g * w_l
    wc = k_pred * w_g * w_c
    lum_out = (ycc_taps[..., 0] * wl).sum(dim=-1) / wl.sum(dim=-1).clamp(min=1e-5)
    chr_out = (ycc_taps[..., 1:3] * wc.unsqueeze(-1)).sum(dim=-2) / wc.sum(dim=-1, keepdim=True).clamp(min=1e-5)

    filtered = ycocg_to_rgb(torch.cat([lum_out.unsqueeze(-1), chr_out], dim=-1)).clamp(0.0, 24.0)
    bypass = ((d0 >= 1e5) | (r0 < 0.08)).unsqueeze(-1)
    out_rgb = torch.where(bypass, c0, filtered)
    return torch.cat([_fp16_ste(out_rgb, quantize_fp16), in_spec[..., 3:4]], dim=-1)


def run_metal_rr_v7(
    batch: Dict[str, torch.Tensor],
    weights: Dict[str, torch.Tensor],
    quantize_fp16: bool = True,
) -> torch.Tensor:
    """Full 7-pass MetalRR v7 pipeline mirroring `jolteon-gpu/src/shaders.metal`."""
    normal = batch["normal_depth"][..., :3]
    depth = batch["normal_depth"][..., 3]
    rough = batch["albedo_rough"][..., 3]
    var = batch["meta_var"]
    oid = batch["meta_oid"]

    diff, spec = rr_sharc_pre(batch["rr_diff"], batch["rr_spec"], rough, quantize_fp16)
    diff = rr_kpcn_diffuse_v7_pass(diff, normal, depth, rough, var, oid, weights, 1, quantize_fp16)
    diff = rr_kpcn_diffuse_v7_pass(diff, normal, depth, rough, var, oid, weights, 2, quantize_fp16)
    diff = rr_kpcn_diffuse_v7_pass(diff, normal, depth, rough, var, oid, weights, 4, quantize_fp16)
    spec = rr_spec_kpcn_v7_pass(spec, normal, depth, rough, var, weights, 1, quantize_fp16)
    spec = rr_spec_kpcn_v7_pass(spec, normal, depth, rough, var, weights, 2, quantize_fp16)

    da = batch["rr_diff_alb"]
    sa = batch["rr_spec_alb"]
    em = batch["rr_emit"][..., :3]
    remod = (diff[..., :3] * da[..., :3] + spec[..., :3] * sa[..., :3] + em).clamp(min=0.0)
    bypass = ((da[..., 3] < 0.5) | (sa[..., 3] > 0.5)).unsqueeze(-1)
    return torch.where(bypass, batch["beauty_alpha"][..., :3], remod)


@torch.no_grad()
def evaluate_v7_weights_dir(
    data_dir: Path,
    weights_path: Path,
    split: str = "val",
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    raw = weights_path.read_bytes()
    weights = unpack_kpcn_v7_weights(raw, device)
    shard_paths = sorted((data_dir / split).glob("*.npz"))
    if not shard_paths:
        raise FileNotFoundError(f"No .npz shards in {data_dir / split}")

    agg: Dict[str, List[float]] = {k: [] for k in ("val_score", "agx_l1", "psnr_db", "ssim", "edge_l1", "p999")}
    noisy_scores: List[float] = []

    for p in shard_paths:
        batch = load_shard(p, device)
        pred = run_metal_rr_v7(batch, weights, quantize_fp16=True)
        m = compute_metrics(pred, batch["gt_beauty"])
        for k in agg:
            agg[k].append(m[k])
        noisy_m = compute_metrics(batch["beauty_alpha"][..., :3], batch["gt_beauty"])
        noisy_scores.append(noisy_m["val_score"])

    out = {k: float(np.mean(v)) for k, v in agg.items()}
    out["noisy_val_score"] = float(np.mean(noisy_scores))
    out["weight_bytes"] = len(raw)
    out["num_shards"] = len(shard_paths)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate MetalRR v7 weights on held-out shards.")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--split", default="val", choices=("train", "val"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    res = evaluate_v7_weights_dir(args.data, args.weights, split=args.split, device=torch.device(args.device))
    print(json.dumps(res, indent=2))
    print(
        f"VAL_SCORE={res['val_score']:.6f} PSNR={res['psnr_db']:.2f}dB "
        f"SSIM={res['ssim']:.4f} BYTES={res['weight_bytes']}"
    )


if __name__ == "__main__":
    main()
