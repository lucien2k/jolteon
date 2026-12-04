#!/usr/bin/env python3
"""Reproducible benchmark: MetalRR v6 (1,416 B) vs MetalRR v7 (7,080 B 5-bank multi-scale + specular KPCN).

Evaluates all 18 held-out 512x512 validation shards (2/4/8 spp against unbiased 8x32=256 spp GT)
and writes structured JSON to `bench/results/metalrr_v7_eval.json`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time
from typing import Dict, List

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "autoresearch"))

from metal_rr_eval import (
    agx_tonemap_srgb,
    compute_metrics,
    load_shard,
    run_metal_rr_v6,
    unpack_kpcn_v6_weights,
)
from metal_rr_v7_eval import run_metal_rr_v7, unpack_kpcn_v7_weights


def load_v6_baseline_bytes(v6_path: pathlib.Path | None) -> bytes:
    if v6_path is not None and v6_path.exists():
        return v6_path.read_bytes()
    # Fall back to git history (commit before MetalRR v7 promotion)
    for rev in ("8ec96ab", "355f1d6"):
        p = subprocess.run(
            ["git", "show", f"{rev}:crates/jolteon-gpu/weights/metal_rr_kpcn.bin"],
            cwd=ROOT,
            capture_output=True,
        )
        if p.returncode == 0 and len(p.stdout) == 1416:
            return p.stdout
    raise FileNotFoundError("Could not locate 1,416 B MetalRR v6 baseline weights (pass --v6-weights)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark MetalRR v6 vs MetalRR v7 on held-out val shards.")
    ap.add_argument("--data", type=pathlib.Path, default=ROOT / "out/autoresearch_data")
    ap.add_argument("--v6-weights", type=pathlib.Path, default=None)
    ap.add_argument("--v7-weights", type=pathlib.Path, default=ROOT / "crates/jolteon-gpu/weights/metal_rr_kpcn.bin")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "bench/results/metalrr_v7_eval.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dev = torch.device(args.device)
    v6_bytes = load_v6_baseline_bytes(args.v6_weights)
    v7_bytes = args.v7_weights.read_bytes()
    w6 = unpack_kpcn_v6_weights(v6_bytes, dev)
    w7 = unpack_kpcn_v7_weights(v7_bytes, dev)

    val_paths = sorted((args.data / "val").glob("*.npz"))
    if not val_paths:
        raise FileNotFoundError(f"No validation shards found in {args.data / 'val'}")

    t0 = time.perf_counter()
    rows: List[Dict] = []
    for p in val_paths:
        s = load_shard(p, dev)
        with torch.no_grad():
            gt = s["gt_beauty"]
            m_raw = compute_metrics(s["beauty_alpha"][..., :3], gt)
            p6 = run_metal_rr_v6(s, w6, True)
            p7 = run_metal_rr_v7(s, w7, True)
            m6 = compute_metrics(p6, gt)
            m7 = compute_metrics(p7, gt)
            bias6 = float((agx_tonemap_srgb(p6) - agx_tonemap_srgb(gt)).mean().item())
            bias7 = float((agx_tonemap_srgb(p7) - agx_tonemap_srgb(gt)).mean().item())
        parts = p.stem.rsplit("_", 1)
        scene, spp_tag = parts[0], parts[1]
        rows.append({
            "shard": p.stem,
            "scene": scene,
            "spp": int(spp_tag.replace("spp", "")),
            "raw": m_raw,
            "v6": {**m6, "srgb_bias": bias6},
            "v7": {**m7, "srgb_bias": bias7},
            "win": m7["val_score"] < m6["val_score"],
        })

    def agg(subset: List[Dict], key: str) -> Dict[str, float]:
        keys = ("val_score", "psnr_db", "ssim", "agx_l1", "edge_l1", "p999")
        return {k: float(np.mean([r[key][k] for r in subset])) for k in keys}

    by_spp = {}
    for spp in sorted({r["spp"] for r in rows}):
        sub = [r for r in rows if r["spp"] == spp]
        by_spp[str(spp)] = {
            "raw": agg(sub, "raw"),
            "v6": agg(sub, "v6"),
            "v7": agg(sub, "v7"),
            "wins": sum(1 for r in sub if r["win"]),
            "total": len(sub),
        }

    summary = {
        "v6_bytes": len(v6_bytes),
        "v7_bytes": len(v7_bytes),
        "num_shards": len(rows),
        "wins": sum(1 for r in rows if r["win"]),
        "overall": {
            "raw": agg(rows, "raw"),
            "v6": agg(rows, "v6"),
            "v7": agg(rows, "v7"),
        },
        "by_spp": by_spp,
        "shards": rows,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    ov6, ov7 = summary["overall"]["v6"], summary["overall"]["v7"]
    pct = (ov7["val_score"] - ov6["val_score"]) / ov6["val_score"] * 100.0
    print(
        f"MetalRR v6 ({len(v6_bytes)} B) -> v7 ({len(v7_bytes)} B) | "
        f"Wins: {summary['wins']}/{summary['num_shards']} | "
        f"VAL: {ov6['val_score']:.5f} -> {ov7['val_score']:.5f} ({pct:+.1f}%) | "
        f"PSNR: {ov6['psnr_db']:.2f} -> {ov7['psnr_db']:.2f} dB ({ov7['psnr_db']-ov6['psnr_db']:+.2f}) | "
        f"SSIM: {ov6['ssim']:.4f} -> {ov7['ssim']:.4f}"
    )
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
