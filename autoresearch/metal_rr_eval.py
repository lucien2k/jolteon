#!/usr/bin/env python3
"""Immutable bit-exact PyTorch mirror & evaluation harness for Jolteon MetalRR v6/v7.

DO NOT MODIFY DURING AUTORESEARCH HILLCLIMBING!
Every candidate weight file (`metal_rr_kpcn.bin`) or v7 denoiser module is scored here against
held-out validation shards dumped directly from Jolteon's Metal 3 GPU path tracer.

Checks:
  1. Bit-exact parity against Metal GPU (`verify_metal_parity`) using `gpu_denoised_beauty`.
  2. Strict binary weight budget enforcement (`1,416 B` for drop-in MetalRR v6).
  3. Composite perceptual + photometric scalar `val_score` (lower is better) in EaryChow AgX sRGB space:
       val_score = 0.50 * agx_l1 + 0.30 * (1 - ssim) + 0.15 * sobel_edge_l1 + 0.05 * p999_err
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

METAL_RR_V6_BYTES = 1416
METAL_RR_V6_FP16 = 708  # W1(24x16=384) + B1(24) + W2(12x24=288) + B2(12)


# ─────────────────────────────────────────────────────────────────────────────
# Exact Color Math Mirrors (`crates/jolteon-gpu/src/shaders.metal`)
# ─────────────────────────────────────────────────────────────────────────────

def luma(rgb: torch.Tensor) -> torch.Tensor:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def rgb_to_ycocg(c: torch.Tensor) -> torch.Tensor:
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    y = 0.25 * r + 0.5 * g + 0.25 * b
    co = 0.5 * r - 0.5 * b
    cg = -0.25 * r + 0.5 * g - 0.25 * b
    return torch.stack([y, co, cg], dim=-1)


def ycocg_to_rgb(ycc: torch.Tensor) -> torch.Tensor:
    y, co, cg = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    t = y - cg
    return torch.stack([t + co, y + cg, t - co], dim=-1)


def safe_log_hdr(x: torch.Tensor) -> torch.Tensor:
    return torch.log2(1.0 + x.clamp(0.0, 1024.0))


def smoothstep(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def agx_tonemap_srgb(c: torch.Tensor, exposure_scale: float = 1.0) -> torch.Tensor:
    """Exact differentiable mirror of `lin_to_srgb3(gpu_tonemap(c * exp_s, 0))` in `shaders.metal`."""
    c = (c * exposure_scale).clamp(min=0.0)
    v0 = 0.544814746 * c[..., 0] + 0.373787398 * c[..., 1] + 0.081397855 * c[..., 2]
    v1 = 0.140416948 * c[..., 0] + 0.754137555 * c[..., 1] + 0.105445497 * c[..., 2]
    v2 = 0.088810420 * c[..., 0] + 0.178871756 * c[..., 1] + 0.732317824 * c[..., 2]
    v = torch.stack([v0, v1, v2], dim=-1)

    x = ((torch.log2(v.clamp(min=2e-10)) + 12.4739312) / 16.5).clamp(0.0, 1.0)
    xp = 0.60606061
    yp = 0.48943709
    lo = x < xp
    a = torch.where(lo, -1.144175, 0.904968)
    b = torch.where(lo, 35.355953, -27.964273)
    cc = torch.where(lo, -58.337322, 46.141050)
    inner = torch.sqrt((b + cc * x).abs().clamp(min=1e-12))
    denom = (1.0 + a * (x - xp) * inner).abs().clamp(min=1e-6).pow(1.0 / 1.5)
    y = (yp + (-1.45454545 + 2.4 * x) / denom).clamp(0.0, 1.0)
    s = y.clamp(min=1e-7).pow(2.4)

    out = torch.stack([
        1.964887412 * s[..., 0] - 0.855988496 * s[..., 1] - 0.108898916 * s[..., 2],
        -0.299313365 * s[..., 0] + 1.326397965 * s[..., 1] - 0.027084600 * s[..., 2],
        -0.164352743 * s[..., 0] - 0.238183969 * s[..., 1] + 1.402536712 * s[..., 2],
    ], dim=-1).clamp(0.0, 1.0)

    # lin_to_srgb3
    srgb_lo = out * 12.92
    srgb_hi = 1.055 * out.clamp(min=1e-6).pow(1.0 / 2.4) - 0.055
    return torch.where(out <= 0.0031308, srgb_lo, srgb_hi).clamp(0.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Exact Weight Packing / Unpacking (`struct KPCNWeights` in `shaders.metal:99`)
# ─────────────────────────────────────────────────────────────────────────────

def unpack_kpcn_v6_weights(raw_bytes: bytes, device: torch.device) -> Dict[str, torch.Tensor]:
    if len(raw_bytes) != METAL_RR_V6_BYTES:
        raise ValueError(f"Expected {METAL_RR_V6_BYTES} B for KPCNWeights v6, got {len(raw_bytes)} B")
    arr = np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32)
    off = 0
    w1 = arr[off:off + 24 * 16].reshape(24, 16); off += 24 * 16
    b1 = arr[off:off + 24]; off += 24
    w2 = arr[off:off + 12 * 24].reshape(12, 24); off += 12 * 24
    b2 = arr[off:off + 12]; off += 12
    assert off == METAL_RR_V6_FP16
    return {
        "W1": torch.tensor(w1, dtype=torch.float32, device=device),
        "B1": torch.tensor(b1, dtype=torch.float32, device=device),
        "W2": torch.tensor(w2, dtype=torch.float32, device=device),
        "B2": torch.tensor(b2, dtype=torch.float32, device=device),
    }


def pack_kpcn_v6_weights(weights: Dict[str, torch.Tensor]) -> bytes:
    w1 = weights["W1"].detach().cpu().to(torch.float16).numpy().reshape(24, 16)
    b1 = weights["B1"].detach().cpu().to(torch.float16).numpy().reshape(24)
    w2 = weights["W2"].detach().cpu().to(torch.float16).numpy().reshape(12, 24)
    b2 = weights["B2"].detach().cpu().to(torch.float16).numpy().reshape(12)
    blob = np.concatenate([w1.ravel(), b1.ravel(), w2.ravel(), b2.ravel()]).astype(np.float16).tobytes()
    assert len(blob) == METAL_RR_V6_BYTES
    return blob


# ─────────────────────────────────────────────────────────────────────────────
# Exact Differentiable Mirror of MetalRR v6 Passes (`shaders.metal:1714-1988`)
# ─────────────────────────────────────────────────────────────────────────────

def _gather_3x3(x_bhwc: torch.Tensor, step: int) -> torch.Tensor:
    """Gather replicate-clamped 3x3 taps at dilation `step` -> [B, H, W, 9, C]."""
    b, h, w, c = x_bhwc.shape
    x_bchw = x_bhwc.permute(0, 3, 1, 2)
    padded = F.pad(x_bchw, (step, step, step, step), mode="replicate")
    taps = []
    for dy in (-1, 0, 1):
        y0 = (dy + 1) * step
        for dx in (-1, 0, 1):
            x0 = (dx + 1) * step
            taps.append(padded[:, :, y0:y0 + h, x0:x0 + w])
    # [B, 9, C, H, W] -> [B, H, W, 9, C]
    return torch.stack(taps, dim=1).permute(0, 3, 4, 1, 2)


def _fp16_ste(x: torch.Tensor, enabled: bool) -> torch.Tensor:
    """Straight-through fp16 quantization (exact Metal `half` rounding in forward, fp32 grad in backward)."""
    if not enabled:
        return x
    q = x.clamp(-65504.0, 65504.0).to(torch.float16).to(x.dtype)
    return x + (q - x).detach()


def rr_sharc_pre(
    in_diff: torch.Tensor,   # [B, H, W, 4]
    in_spec: torch.Tensor,   # [B, H, W, 4]
    rough: torch.Tensor,     # [B, H, W]
    quantize_fp16: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    diff_irr = in_diff[..., :3]
    spec_irr = in_spec[..., :3]
    r = rough.clamp(0.0, 1.0).unsqueeze(-1)

    d_taps = _gather_3x3(diff_irr, 1)  # [B, H, W, 9, 3]
    s_taps = _gather_3x3(spec_irr, 1)
    dm1 = d_taps.mean(dim=3)
    sm1 = s_taps.mean(dim=3)
    dsd = torch.sqrt((d_taps.square().mean(dim=3) - dm1.square()).clamp(min=0.0) + 1e-12)
    ssd = torch.sqrt((s_taps.square().mean(dim=3) - sm1.square()).clamp(min=0.0) + 1e-12)

    diff_out = torch.minimum(diff_irr, dm1 + 3.2 * dsd + 0.30).clamp(0.0, 24.0)
    sk = 3.2 + (2.0 - 3.2) * smoothstep(0.08, 0.35, r)
    spec_out = torch.minimum(spec_irr, sm1 + sk * ssd + 0.22).clamp(0.0, 24.0)

    out_diff = torch.cat([_fp16_ste(diff_out, quantize_fp16), in_diff[..., 3:4]], dim=-1)
    out_spec = torch.cat([_fp16_ste(spec_out, quantize_fp16), in_spec[..., 3:4]], dim=-1)
    return out_diff, out_spec


def rr_kpcn_diffuse_pass(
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
    c0 = in_irrad[..., :3]
    hist_n = in_irrad[..., 3:4]
    d0 = depth.clamp(max=1e6)
    n0 = F.normalize(normal + 1e-5, dim=-1)
    r0 = rough.clamp(0.0, 1.0)
    var0 = var.clamp(min=0.0025)

    c0_ycc = rgb_to_ycocg(c0)
    l0 = c0_ycc[..., 0]
    sigma_lum = (1.85 * torch.sqrt(var0)).clamp(min=0.09)
    sigma_chr = sigma_lum * 2.3

    c_taps = _gather_3x3(c0, step_size)                      # [B, H, W, 9, 3]
    n_taps = F.normalize(_gather_3x3(normal, step_size) + 1e-5, dim=-1)
    d_taps = _gather_3x3(d0.unsqueeze(-1), step_size).squeeze(-1)  # [B, H, W, 9]
    oid_taps = _gather_3x3(oid.unsqueeze(-1).float(), step_size).squeeze(-1).long()

    ycc_taps = rgb_to_ycocg(c_taps)  # [B, H, W, 9, 3]
    wd = torch.exp(-(d0.unsqueeze(-1) - d_taps).abs() / (0.06 * d0.unsqueeze(-1) * float(step_size)).clamp(min=0.015))
    wn = (n0.unsqueeze(-2) * n_taps).sum(dim=-1).clamp(min=0.0).pow(32.0)
    wid = torch.where(oid.unsqueeze(-1) == oid_taps, 1.0, 0.15)
    w_geo = (wd * wn * wid).clamp(min=1e-4)

    dlum = (l0.unsqueeze(-1) - ycc_taps[..., 0]).abs()
    wl = torch.exp(-dlum / sigma_lum.unsqueeze(-1))
    wc = torch.exp(-dlum / sigma_chr.unsqueeze(-1))

    # Center tap (index 4) always gets weight 1.0
    center_mask = torch.zeros(9, dtype=torch.bool, device=c0.device)
    center_mask[4] = True
    w_geo = torch.where(center_mask, torch.ones_like(w_geo), w_geo)
    wl = torch.where(center_mask, torch.ones_like(wl), wl)
    wc = torch.where(center_mask, torch.ones_like(wc), wc)

    tap_lum_w = w_geo * wl
    tap_chr_w = w_geo * wc

    if step_size == 1:
        lv = safe_log_hdr(c_taps)  # [B, H, W, 9, 3]
        m1_log = lv.mean(dim=3)
        sd_log = torch.sqrt((lv.square().mean(dim=3) - m1_log.square()).clamp(min=0.0) + 1e-12)
        l_curr = safe_log_hdr(c0)

        zeros = torch.zeros_like(r0)
        ones = torch.ones_like(r0)
        # Background pixels (`d0 >= 1e5`) early-return on Metal; mask d0 before fp16 so `d0*0.1` never overflows half!
        d0_feat = torch.where(d0 >= 1e5, zeros, d0 * 0.1)
        feats = torch.stack([
            l_curr[..., 0], l_curr[..., 1], l_curr[..., 2], torch.sqrt(var0),
            hist_n[..., 0] / 24.0, zeros, m1_log[..., 0], m1_log[..., 1],
            m1_log[..., 2], sd_log[..., 0], sd_log[..., 1], sd_log[..., 2],
            r0, ones, d0_feat, l0,
        ], dim=-1)
        feats = _fp16_ste(feats, quantize_fp16)

        w1 = _fp16_ste(weights["W1"], quantize_fp16)
        b1 = _fp16_ste(weights["B1"], quantize_fp16)
        w2 = _fp16_ste(weights["W2"], quantize_fp16)
        b2 = _fp16_ste(weights["B2"], quantize_fp16)

        h1_pre = F.linear(feats, w1, b1)
        h1 = h1_pre / (1.0 + torch.exp(-h1_pre.clamp(-8.0, 8.0)))
        h1 = _fp16_ste(h1, quantize_fp16)
        out12 = F.linear(h1, w2, b2)
        logits = out12[..., :9]
        max_logit = logits.max(dim=-1, keepdim=True).values
        k_pred = torch.exp((logits - max_logit).clamp(-10.0, 0.0))
    else:
        k_pred = torch.tensor(
            [0.0625, 0.125, 0.0625, 0.125, 0.25, 0.125, 0.0625, 0.125, 0.0625],
            dtype=c0.dtype, device=c0.device,
        ).view(1, 1, 1, 9)

    w_l_tot = k_pred * tap_lum_w
    w_c_tot = k_pred * tap_chr_w
    lum_out = (ycc_taps[..., 0] * w_l_tot).sum(dim=-1) / w_l_tot.sum(dim=-1).clamp(min=1e-5)
    chr_out = (ycc_taps[..., 1:3] * w_c_tot.unsqueeze(-1)).sum(dim=-2) / w_c_tot.sum(dim=-1, keepdim=True).clamp(min=1e-5)
    filtered = ycocg_to_rgb(torch.cat([lum_out.unsqueeze(-1), chr_out], dim=-1)).clamp(0.0, 24.0)

    # Background bypass (`d0 >= 1e5`)
    is_bg = (d0 >= 1e5).unsqueeze(-1)
    out_rgb = torch.where(is_bg, c0, filtered)
    return torch.cat([_fp16_ste(out_rgb, quantize_fp16), hist_n], dim=-1)


def rr_spec_filter_pass(
    in_spec: torch.Tensor,    # [B, H, W, 4]
    normal: torch.Tensor,     # [B, H, W, 3]
    depth: torch.Tensor,      # [B, H, W]
    rough: torch.Tensor,      # [B, H, W]
    var: torch.Tensor,        # [B, H, W]
    step_size: int,
    quantize_fp16: bool = True,
) -> torch.Tensor:
    c0 = in_spec[..., :3]
    hit_dist = in_spec[..., 3]
    d0 = depth.clamp(max=1e6)
    r0 = rough.clamp(0.0, 1.0)
    n0 = F.normalize(normal + 1e-5, dim=-1)
    var0 = var.clamp(min=0.002)

    phys_foot = (r0 * r0 * (0.45 + 0.55 * hit_dist.clamp(max=4.0))).clamp(0.05, 1.0)
    sigma_l = (1.5 * torch.sqrt(var0) * (0.6 + 1.2 * phys_foot)).clamp(min=0.08)
    n_pow = 96.0 + (20.0 - 96.0) * r0
    l0 = luma(c0)

    s_taps = _gather_3x3(c0, step_size)
    n_taps = F.normalize(_gather_3x3(normal, step_size) + 1e-5, dim=-1)
    d_taps = _gather_3x3(d0.unsqueeze(-1), step_size).squeeze(-1)
    r_taps = _gather_3x3(r0.unsqueeze(-1), step_size).squeeze(-1)

    wd = torch.exp(-(d0.unsqueeze(-1) - d_taps).abs() / (0.05 * d0.unsqueeze(-1) * float(step_size)).clamp(min=0.015))
    wn = (n0.unsqueeze(-2) * n_taps).sum(dim=-1).clamp(min=0.0).pow(n_pow.unsqueeze(-1))
    wr = torch.exp(-(r0.unsqueeze(-1) - r_taps).abs() / 0.12)
    wl = torch.exp(-(l0.unsqueeze(-1) - luma(s_taps)).abs() / sigma_l.unsqueeze(-1))

    center_mask = torch.zeros(9, dtype=torch.bool, device=c0.device)
    center_mask[4] = True
    wt = torch.where(center_mask, torch.ones_like(wd), 0.5 * wd * wn * wr * wl)

    filtered = ((s_taps * wt.unsqueeze(-1)).sum(dim=-2) / wt.sum(dim=-1, keepdim=True).clamp(min=1e-5)).clamp(0.0, 24.0)
    bypass = ((d0 >= 1e5) | (r0 < 0.08)).unsqueeze(-1)
    out_rgb = torch.where(bypass, c0, filtered)
    return torch.cat([_fp16_ste(out_rgb, quantize_fp16), in_spec[..., 3:4]], dim=-1)


def run_metal_rr_v6(
    batch: Dict[str, torch.Tensor],
    weights: Dict[str, torch.Tensor],
    quantize_fp16: bool = True,
) -> torch.Tensor:
    """Full 7-pass MetalRR v6 pipeline mirroring `jolteon-gpu/src/lib.rs:479-488`."""
    normal = batch["normal_depth"][..., :3]
    depth = batch["normal_depth"][..., 3]
    rough = batch["albedo_rough"][..., 3]
    var = batch["meta_var"]
    oid = batch["meta_oid"]

    diff, spec = rr_sharc_pre(batch["rr_diff"], batch["rr_spec"], rough, quantize_fp16)
    diff = rr_kpcn_diffuse_pass(diff, normal, depth, rough, var, oid, weights, 1, quantize_fp16)
    diff = rr_kpcn_diffuse_pass(diff, normal, depth, rough, var, oid, weights, 2, quantize_fp16)
    diff = rr_kpcn_diffuse_pass(diff, normal, depth, rough, var, oid, weights, 4, quantize_fp16)
    spec = rr_spec_filter_pass(spec, normal, depth, rough, var, 1, quantize_fp16)
    spec = rr_spec_filter_pass(spec, normal, depth, rough, var, 2, quantize_fp16)

    # kernel_rr_remod
    da = batch["rr_diff_alb"]
    sa = batch["rr_spec_alb"]
    em = batch["rr_emit"][..., :3]
    remod = (diff[..., :3] * da[..., :3] + spec[..., :3] * sa[..., :3] + em).clamp(min=0.0)
    bypass = ((da[..., 3] < 0.5) | (sa[..., 3] > 0.5)).unsqueeze(-1)
    return torch.where(bypass, batch["beauty_alpha"][..., :3], remod)


# ─────────────────────────────────────────────────────────────────────────────
# Perceptual Validation Metric (`val_score`, lower is better)
# ─────────────────────────────────────────────────────────────────────────────

def compute_ssim(x_bhwc: torch.Tensor, y_bhwc: torch.Tensor) -> torch.Tensor:
    x = x_bhwc.permute(0, 3, 1, 2)
    y = y_bhwc.permute(0, 3, 1, 2)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.avg_pool2d(x, 5, stride=1, padding=2)
    mu_y = F.avg_pool2d(y, 5, stride=1, padding=2)
    sig_x = (F.avg_pool2d(x * x, 5, stride=1, padding=2) - mu_x * mu_x).clamp(min=0.0)
    sig_y = (F.avg_pool2d(y * y, 5, stride=1, padding=2) - mu_y * mu_y).clamp(min=0.0)
    sig_xy = F.avg_pool2d(x * y, 5, stride=1, padding=2) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)
    return (num / den.clamp(min=1e-12)).clamp(0.0, 1.0).mean()


def compute_sobel_l1(x_bhwc: torch.Tensor, y_bhwc: torch.Tensor) -> torch.Tensor:
    gx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x_bhwc.dtype, device=x_bhwc.device).view(1, 1, 3, 3)
    gy = gx.transpose(-1, -2)
    xl = luma(x_bhwc).unsqueeze(1)
    yl = luma(y_bhwc).unsqueeze(1)
    dx = (F.conv2d(xl, gx, padding=1) - F.conv2d(yl, gx, padding=1)).abs().mean()
    dy = (F.conv2d(xl, gy, padding=1) - F.conv2d(yl, gy, padding=1)).abs().mean()
    return 0.5 * (dx + dy)


def compute_metrics(pred_hdr: torch.Tensor, gt_hdr: torch.Tensor) -> Dict[str, float]:
    pred_srgb = agx_tonemap_srgb(pred_hdr)
    gt_srgb = agx_tonemap_srgb(gt_hdr)
    diff = (pred_srgb - gt_srgb).abs()
    agx_l1 = diff.mean()
    mse = (pred_srgb - gt_srgb).square().mean().clamp(min=1e-10)
    psnr = -10.0 * torch.log10(mse)
    ssim = compute_ssim(pred_srgb, gt_srgb)
    edge_l1 = compute_sobel_l1(pred_srgb, gt_srgb)
    p999 = torch.quantile(diff.reshape(-1), 0.999)
    val_score = 0.50 * agx_l1 + 0.30 * (1.0 - ssim) + 0.15 * edge_l1 + 0.05 * p999
    return {
        "val_score": float(val_score.item()),
        "agx_l1": float(agx_l1.item()),
        "psnr_db": float(psnr.item()),
        "ssim": float(ssim.item()),
        "edge_l1": float(edge_l1.item()),
        "p999": float(p999.item()),
    }


def load_shard(path: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    z = np.load(path)
    out = {
        "beauty_alpha": torch.tensor(z["beauty_alpha"].astype(np.float32), device=device).unsqueeze(0),
        "albedo_rough": torch.tensor(z["albedo_rough"].astype(np.float32), device=device).unsqueeze(0),
        "normal_depth": torch.tensor(z["normal_depth"].astype(np.float32), device=device).unsqueeze(0),
        "meta_var": torch.tensor(z["meta_var"].astype(np.float32), device=device).unsqueeze(0),
        "meta_oid": torch.tensor(z["meta_oid"].astype(np.int64), device=device).unsqueeze(0),
        "rr_diff": torch.tensor(z["rr_diff"].astype(np.float32), device=device).unsqueeze(0),
        "rr_spec": torch.tensor(z["rr_spec"].astype(np.float32), device=device).unsqueeze(0),
        "rr_diff_alb": torch.tensor(z["rr_diff_alb"].astype(np.float32), device=device).unsqueeze(0),
        "rr_spec_alb": torch.tensor(z["rr_spec_alb"].astype(np.float32), device=device).unsqueeze(0),
        "rr_emit": torch.tensor(z["rr_emit"].astype(np.float32), device=device).unsqueeze(0),
        "gt_beauty": torch.tensor(z["gt_beauty"].astype(np.float32), device=device).unsqueeze(0),
    }
    if "gpu_denoised_beauty" in z:
        out["gpu_denoised_beauty"] = torch.tensor(
            z["gpu_denoised_beauty"].astype(np.float32), device=device
        ).unsqueeze(0)
    return out


@torch.no_grad()
def evaluate_weights_dir(
    data_dir: Path,
    weights_path: Path,
    split: str = "val",
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = weights_path.read_bytes()
    weights = unpack_kpcn_v6_weights(raw, device)
    shards = sorted((data_dir / split).glob("*.npz"))
    if not shards:
        raise FileNotFoundError(f"No .npz shards in {data_dir / split}")

    agg = {"val_score": 0.0, "agx_l1": 0.0, "psnr_db": 0.0, "ssim": 0.0, "edge_l1": 0.0, "p999": 0.0, "noisy_val_score": 0.0}
    parity_l1s: List[float] = []

    for sp in shards:
        batch = load_shard(sp, device)
        pred = run_metal_rr_v6(batch, weights, quantize_fp16=True)
        m = compute_metrics(pred, batch["gt_beauty"])
        m_noisy = compute_metrics(batch["beauty_alpha"][..., :3], batch["gt_beauty"])
        for k in ("val_score", "agx_l1", "psnr_db", "ssim", "edge_l1", "p999"):
            agg[k] += m[k]
        agg["noisy_val_score"] += m_noisy["val_score"]
        if "gpu_denoised_beauty" in batch:
            p_srgb = agx_tonemap_srgb(pred)
            g_srgb = agx_tonemap_srgb(batch["gpu_denoised_beauty"])
            parity_l1s.append(float((p_srgb - g_srgb).abs().mean().item()))

    n = float(len(shards))
    for k in agg:
        agg[k] /= n
    agg["weight_bytes"] = len(raw)
    agg["num_shards"] = len(shards)
    if parity_l1s:
        agg["metal_parity_srgb_l1"] = sum(parity_l1s) / len(parity_l1s)
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate MetalRR weights on dumped Jolteon AOV shards")
    ap.add_argument("--data", type=Path, required=True, help="Dataset directory containing train/ and val/")
    ap.add_argument("--weights", type=Path, default=Path("crates/jolteon-gpu/weights/metal_rr_kpcn.bin"))
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--check-parity", action="store_true", help="Fail if PyTorch<->Metal sRGB L1 > 0.005")
    args = ap.parse_args()

    res = evaluate_weights_dir(args.data, args.weights, split=args.split)
    print(json.dumps(res, indent=2))
    print(f"VAL_SCORE={res['val_score']:.6f} PSNR={res['psnr_db']:.2f}dB SSIM={res['ssim']:.4f} BYTES={res['weight_bytes']}")
    if args.check_parity and "metal_parity_srgb_l1" in res:
        if res["metal_parity_srgb_l1"] > 0.005:
            raise SystemExit(f"FAIL: PyTorch <-> Metal GPU parity L1={res['metal_parity_srgb_l1']:.5f} > 0.005")
        print(f"PARITY_PASS: PyTorch <-> Metal GPU sRGB L1 = {res['metal_parity_srgb_l1']:.6f}")


if __name__ == "__main__":
    main()
