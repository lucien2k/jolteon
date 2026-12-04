#!/usr/bin/env python3
"""Generate paired low-spp <-> reference-spp AOV training/validation shards for Google Colab autoresearch.

Runs locally on macOS (Apple Silicon Metal 3 GPU) using `jolteon --dump-aov`, then packs compact
compressed `.npz` shards (fp16 AOVs + fp32 depth/beauty/GT) ready to upload to Google Drive.

Usage:
    # Fast smoke dataset (~15s, 4 scenes, 256x256, 64 spp GT):
    python3 autoresearch/generate_dataset.py --preset smoke --out out/autoresearch_data

    # Full overnight Colab hillclimb dataset (~6-10 min, 24+ views, 512x512, 256 spp GT):
    python3 autoresearch/generate_dataset.py --preset full --out out/autoresearch_data
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = ROOT / "target" / "release" / "jolteon"


@dataclass
class ViewSpec:
    name: str
    split: str  # "train" or "val"
    mode: str   # "render" or "eval"
    target: str # asset path or .jolt script text
    extra_args: List[str]


def build_view_specs(preset: str, res: int) -> List[ViewSpec]:
    assets = ROOT / "bench" / "cc0_assets"
    sponza = assets / "Sponza.glb"
    toycar = assets / "ToyCar.glb"
    bottle = assets / "WaterBottle.glb"
    chair = assets / "SheenChair.glb"
    cam = assets / "AntiqueCamera.glb"
    lantern = assets / "Lantern.glb"

    def sponza_jolt(pos, target, fov=55, sun_el=72, sun_az=22, env="clear_day_sky", ev=0.0, spp=4, denoise="atrous"):
        return f"""
sponza = import("{sponza.resolve()}")
rig = env("{env}", ev=0.5, sun_el={sun_el}, sun_az={sun_az})
  + sun_light("sun", az={sun_az}, el={sun_el}, power=14.0, temp=5400, angle=1.5)
cam = camera(fov={fov}, pos=({pos[0]}, {pos[1]}, {pos[2]}), target=({target[0]}, {target[1]}, {target[2]}))
render(engine="pt", res=({res}, {res}), spp={spp}, denoise="{denoise}", ev={ev}, tone="agx", strict=false)
"""

    def studio_jolt(az=22, el=20, spp=4, denoise="atrous"):
        return f"""
stage = studio_cyclorama(size=22, color=(0.14, 0.15, 0.18), rough=0.82)

steel_torus = torus(0.55, 0.18, z0=0.02)
  | move(-0.75, 0.0, 0.0)
  | rot(28, 0, 15)
  | place(z=0.0)
  | mat("brushed_steel", base=(0.88, 0.72, 0.30), metallic=0.96, rough=0.22, aniso=0.5)

paint_orb = sphere(0.45, z0=0.0)
  | move(0.35, -0.15, 0.0)
  | mat("car_paint", base=(0.62, 0.06, 0.08), metallic=0.35, rough=0.28, coat=1.0, coat_rough=0.04)

glass_cyl = cyl(0.28, 0.85, z0=0.0)
  | move(1.15, 0.25, 0.0)
  | mat("glass", trans=1.0, ior=1.52, rough=0.03, trans_color=(0.90, 0.98, 0.96))

velvet_box = box(0.65, 0.65, 0.65, z0=0.0)
  | move(-0.15, -0.95, 0.0)
  | rot(0, 0, 25)
  | mat("velvet", base=(0.14, 0.24, 0.56), rough=0.82, fuzz=0.75, fuzz_color=(0.65, 0.75, 1.0))

rig = env("studio_3point", ev=0.0, rot=25)
  + area_light("key", size=(2.6, 1.6), ev=4.0, temp=5500) | aim(paint_orb, az=38, el=42, dist=5.0)
  + area_light("rim", size=(1.2, 3.0), ev=3.4, temp=7600) | aim(paint_orb, az=-138, el=26, dist=4.6)

cam = camera(fov=40) | frame(fill=0.70, az={az}, el={el})
render(engine="pt", res=({res}, {res}), spp={spp}, tone="agx", denoise="{denoise}", bloom=0.0, strict=false)
"""

    specs: List[ViewSpec] = []

    if preset == "smoke":
        specs.append(ViewSpec("studio_train_0", "train", "eval", studio_jolt(32, 22), []))
        if toycar.exists():
            specs.append(ViewSpec("toycar_train_0", "train", "render", str(toycar), ["--auto-frame", "--az", "35", "--el", "20", "--env", "studio_3point"]))
        if sponza.exists():
            specs.append(ViewSpec("sponza_train_0", "train", "eval", sponza_jolt((-9.2, 0.0, 2.2), (4.5, 0.0, 2.6)), []))
            specs.append(ViewSpec("sponza_val_0", "val", "eval", sponza_jolt((5.8, -1.0, 2.0), (-5.0, 0.4, 2.6), sun_el=68, sun_az=35), []))
        else:
            specs.append(ViewSpec("studio_val_0", "val", "eval", studio_jolt(145, 28), []))
        return specs

    # Full dataset: diverse indoor/outdoor/metallic/dielectric/alpha-cutout/cloth angles.
    # Strict train/val split: held-out angles & unseen assets in val to prevent overfitting!
    specs.extend([
        ViewSpec("studio_train_a", "train", "eval", studio_jolt(28, 20), []),
        ViewSpec("studio_train_b", "train", "eval", studio_jolt(118, 26), []),
        ViewSpec("studio_val_c", "val", "eval", studio_jolt(225, 18), []),
    ])

    if sponza.exists():
        # Hard interior indirect lighting (all cameras verified inside the central courtyard nave!)
        sponza_train = [
            ("sponza_int_t0", (-9.2, 0.0, 2.2), (4.5, 0.0, 2.6), 55, 72, 22, "clear_day_sky"),
            ("sponza_int_t1", (-6.0, -1.6, 1.8), (4.5, 1.2, 3.0), 58, 62, 65, "clear_day_sky"),
            ("sponza_int_t2", (5.2, 1.5, 5.0), (-5.0, -0.8, 2.2), 60, 48, 120, "golden_hour_sky"),
            ("sponza_int_t3", (-2.0, 1.8, 1.6), (3.5, -1.6, 2.8), 55, 65, 200, "arch_overcast"),
            ("sponza_int_t4", (6.0, 0.4, 4.8), (-6.0, 0.0, 3.8), 55, 38, 35, "golden_hour_sky"),
            ("sponza_int_t5", (-7.5, 1.6, 1.6), (1.0, -1.2, 4.8), 62, 70, 310, "clear_day_sky"),
        ]
        sponza_val = [
            ("sponza_int_v0", (5.8, -1.0, 2.0), (-5.0, 0.4, 2.6), 55, 68, 35, "clear_day_sky"),
            ("sponza_int_v1", (-4.5, -1.6, 4.8), (4.0, 1.4, 2.0), 58, 52, 95, "golden_hour_sky"),
        ]
        for name, pos, tgt, fov, sel, saz, env in sponza_train:
            specs.append(ViewSpec(name, "train", "eval", sponza_jolt(pos, tgt, fov, sel, saz, env), []))
        for name, pos, tgt, fov, sel, saz, env in sponza_val:
            specs.append(ViewSpec(name, "val", "eval", sponza_jolt(pos, tgt, fov, sel, saz, env), []))

    if toycar.exists():
        for idx, (az, el, env) in enumerate([(32, 22, "studio_soft"), (145, 18, "studio_3point"), (250, 28, "product_dark_rim")]):
            specs.append(ViewSpec(f"toycar_t{idx}", "train", "render", str(toycar), ["--auto-frame", "--az", str(az), "--el", str(el), "--env", env]))
        specs.append(ViewSpec("toycar_v0", "val", "render", str(toycar), ["--auto-frame", "--az", "310", "--el", "16", "--env", "clear_day_sky"]))

    if bottle.exists():
        specs.append(ViewSpec("bottle_t0", "train", "render", str(bottle), ["--auto-frame", "--az", "25", "--el", "18", "--env", "studio_3point"]))
        specs.append(ViewSpec("bottle_t1", "train", "render", str(bottle), ["--auto-frame", "--az", "195", "--el", "24", "--env", "product_dark_rim"]))

    if chair.exists():
        specs.append(ViewSpec("chair_t0", "train", "render", str(chair), ["--auto-frame", "--az", "40", "--el", "20", "--env", "studio_soft"]))
        specs.append(ViewSpec("chair_v0", "val", "render", str(chair), ["--auto-frame", "--az", "140", "--el", "26", "--env", "arch_overcast"]))

    if cam.exists():
        specs.append(ViewSpec("camera_t0", "train", "render", str(cam), ["--auto-frame", "--az", "38", "--el", "22", "--env", "studio_3point"]))
        specs.append(ViewSpec("camera_v0", "val", "render", str(cam), ["--auto-frame", "--az", "215", "--el", "18", "--env", "product_dark_rim"]))

    if lantern.exists():
        specs.append(ViewSpec("lantern_t0", "train", "render", str(lantern), ["--auto-frame", "--az", "30", "--el", "15", "--env", "golden_hour_sky"]))

    return specs


def load_raw_aov_dir(aov_dir: Path) -> dict:
    meta = json.loads((aov_dir / "meta.json").read_text())
    w, h = int(meta["width"]), int(meta["height"])
    n = w * h

    pixel_out = np.fromfile(aov_dir / "pixel_out.f32", dtype=np.float32).reshape(h, w, 16)
    rr_diff = np.fromfile(aov_dir / "rr_diff.f16", dtype=np.float16).reshape(h, w, 4)
    rr_spec = np.fromfile(aov_dir / "rr_spec.f16", dtype=np.float16).reshape(h, w, 4)
    rr_diff_alb = np.fromfile(aov_dir / "rr_diff_alb.f16", dtype=np.float16).reshape(h, w, 4)
    rr_spec_alb = np.fromfile(aov_dir / "rr_spec_alb.f16", dtype=np.float16).reshape(h, w, 4)
    rr_wpos = np.fromfile(aov_dir / "rr_wpos.f32", dtype=np.float32).reshape(h, w, 4)
    rr_emit = np.fromfile(aov_dir / "rr_emit.f16", dtype=np.float16).reshape(h, w, 4)

    out = {
        "meta": meta,
        "pixel_out": pixel_out,
        "rr_diff": rr_diff,
        "rr_spec": rr_spec,
        "rr_diff_alb": rr_diff_alb,
        "rr_spec_alb": rr_spec_alb,
        "rr_wpos": rr_wpos,
        "rr_emit": rr_emit,
    }
    gpu_den = aov_dir / "gpu_denoised_pixel_out.f32"
    if gpu_den.exists():
        out["gpu_denoised_beauty"] = (
            np.fromfile(gpu_den, dtype=np.float32).reshape(h, w, 16)[..., :3].copy()
        )
    return out


def run_jolteon_dump(
    bin_path: Path,
    spec: ViewSpec,
    res: int,
    spp: int,
    seed: int,
    denoise: str,
    dump_dir: Path,
) -> dict:
    dump_dir.mkdir(parents=True, exist_ok=True)
    if spec.mode == "eval":
        script = spec.target.replace("spp=4", f"spp={spp}").replace('denoise="atrous"', f'denoise="{denoise}"')
        # Inject seed into render(...)
        script = script.replace("strict=false)", f"seed={seed}, strict=false)")
        with tempfile.NamedTemporaryFile("w", suffix=".jolt", delete=False) as tf:
            tf.write(script)
            script_path = Path(tf.name)
        try:
            cmd = [
                str(bin_path), "eval", str(script_path),
                "--backend", "gpu", "--no-strict",
                "--dump-aov", str(dump_dir),
            ]
            p = subprocess.run(cmd, capture_output=True, text=True)
        finally:
            script_path.unlink(missing_ok=True)
    else:
        cmd = [
            str(bin_path), "render", spec.target,
            "--mode", "pt", "--backend", "gpu",
            "--res", f"{res}x{res}",
            "--spp", str(spp),
            "--seed", str(seed),
            "--denoise", denoise,
            "--no-strict",
            "--dump-aov", str(dump_dir),
            *spec.extra_args,
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)

    if p.returncode != 0 or not (dump_dir / "meta.json").exists():
        raise RuntimeError(
            f"jolteon dump failed (rc={p.returncode}) for {spec.name} spp={spp}:\n"
            f"STDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    return load_raw_aov_dir(dump_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Bake Jolteon Metal GPU AOV dataset for Colab autoresearch")
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN, help="Path to jolteon GPU-enabled binary")
    ap.add_argument("--preset", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--res", type=int, default=0, help="Resolution (default: 256 for smoke, 512 for full)")
    ap.add_argument("--low-spps", type=str, default="2,4", help="Comma-separated noisy spp levels (e.g. 1,2,4,8)")
    ap.add_argument("--gt-spp", type=int, default=0, help="Ground truth spp (default: 64 for smoke, 256 for full)")
    ap.add_argument("--gt-chunk-spp", type=int, default=32, help="Max spp per Metal dispatch to avoid macOS GPU watchdog timeout")
    ap.add_argument("--filter", type=str, default="", help="Only bake views whose name contains this substring")
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "autoresearch_data")
    args = ap.parse_args()

    if not args.bin.exists():
        print(f"ERR: binary not found at {args.bin}. Build with: cargo build --release --features gpu --bin jolteon", file=sys.stderr)
        sys.exit(1)

    res = args.res or (256 if args.preset == "smoke" else 512)
    gt_spp = args.gt_spp or (64 if args.preset == "smoke" else 256)
    low_spps = [int(x.strip()) for x in args.low_spps.split(",") if x.strip()]

    specs = build_view_specs(args.preset, res)
    if args.filter:
        specs = [s for s in specs if args.filter in s.name]
    (args.out / "train").mkdir(parents=True, exist_ok=True)
    (args.out / "val").mkdir(parents=True, exist_ok=True)

    manifest = {"preset": args.preset, "res": res, "gt_spp": gt_spp, "low_spps": low_spps, "samples": []}
    t_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="jolteon_aov_") as tmp:
        tmp_path = Path(tmp)
        for vi, spec in enumerate(specs):
            t0 = time.perf_counter()
            chunk_spp = max(1, min(gt_spp, args.gt_chunk_spp))
            n_chunks = max(1, (gt_spp + chunk_spp - 1) // chunk_spp)
            actual_gt_spp = chunk_spp * n_chunks
            print(f"[{vi + 1}/{len(specs)}] {spec.name} ({spec.split}) -> GT {actual_gt_spp} spp ({n_chunks}x{chunk_spp}) ...", flush=True)
            acc_beauty = None
            acc_diff = None
            acc_spec = None
            for ci in range(n_chunks):
                gt_chunk = run_jolteon_dump(
                    args.bin, spec, res, spp=chunk_spp, seed=9001 + vi * 17 + ci * 997, denoise="off",
                    dump_dir=tmp_path / f"{spec.name}_gt_{ci}",
                )
                b = gt_chunk["pixel_out"][..., :3].astype(np.float64)
                d = gt_chunk["rr_diff"][..., :3].astype(np.float64)
                sp = gt_chunk["rr_spec"][..., :3].astype(np.float64)
                if acc_beauty is None:
                    acc_beauty, acc_diff, acc_spec = b, d, sp
                else:
                    acc_beauty += b; acc_diff += d; acc_spec += sp
            gt_beauty = (acc_beauty / n_chunks).astype(np.float16)
            gt_diff_irrad = (acc_diff / n_chunks).astype(np.float16)
            gt_spec_irrad = (acc_spec / n_chunks).astype(np.float16)
            gt_mean = float(gt_beauty.astype(np.float32).mean())

            for si, spp in enumerate(low_spps):
                # Run with denoise="atrous" so we also capture GPU MetalRR baseline output for parity checks!
                noisy = run_jolteon_dump(
                    args.bin, spec, res, spp=spp, seed=101 + vi * 31 + si * 7, denoise="atrous",
                    dump_dir=tmp_path / f"{spec.name}_spp{spp}",
                )
                raw_mean = float(noisy["pixel_out"][..., :3].astype(np.float32).mean())
                ratio = raw_mean / max(gt_mean, 1e-8)
                if not (0.75 <= ratio <= 1.35):
                    raise RuntimeError(
                        f"GT integrity check FAILED for {spec.name} spp={spp}: "
                        f"raw_mean={raw_mean:.5f} vs gt_mean={gt_mean:.5f} (ratio={ratio:.3f})"
                    )
                sample_name = f"{spec.name}_spp{spp}.npz"
                out_file = args.out / spec.split / sample_name
                np.savez_compressed(
                    out_file,
                    # Exact pre-denoise buffers from kernel_pathtrace:
                    beauty_alpha=noisy["pixel_out"][..., 0:4].astype(np.float16),
                    albedo_rough=noisy["pixel_out"][..., 4:8].astype(np.float16),
                    normal_depth=noisy["pixel_out"][..., 8:12].astype(np.float32),
                    meta_var=noisy["pixel_out"][..., 12].astype(np.float32),
                    meta_oid=noisy["pixel_out"][..., 13].view(np.uint32),
                    meta_bypass=noisy["pixel_out"][..., 14].view(np.uint32),
                    rr_diff=noisy["rr_diff"],           # fp16 [H, W, 4]
                    rr_spec=noisy["rr_spec"],           # fp16 [H, W, 4]
                    rr_diff_alb=noisy["rr_diff_alb"],   # fp16 [H, W, 4]
                    rr_spec_alb=noisy["rr_spec_alb"],   # fp16 [H, W, 4]
                    rr_emit=noisy["rr_emit"],           # fp16 [H, W, 4]
                    # GPU MetalRR v6 denoised output (for bit-exact PyTorch<->Metal parity verification):
                    gpu_denoised_beauty=noisy["gpu_denoised_beauty"].astype(np.float16),
                    # High-spp ground truth targets:
                    gt_beauty=gt_beauty,
                    gt_diff_irrad=gt_diff_irrad,
                    gt_spec_irrad=gt_spec_irrad,
                    spp=np.int32(spp),
                    gt_spp=np.int32(gt_spp),
                )
                manifest["samples"].append({
                    "file": f"{spec.split}/{sample_name}",
                    "split": spec.split,
                    "scene": spec.name,
                    "spp": spp,
                    "res": res,
                    "bytes": out_file.stat().st_size,
                })
            print(f"    done in {time.perf_counter() - t0:.1f}s", flush=True)

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    total_mb = sum(s["bytes"] for s in manifest["samples"]) / (1024 * 1024)
    print(f"\nWrote {len(manifest['samples'])} shards ({total_mb:.1f} MB) to {args.out} in {time.perf_counter() - t_start:.1f}s")
    print("Next: zip & upload to Google Drive for Colab autoresearch:")
    print(f"  zip -r autoresearch_data.zip {args.out}")


if __name__ == "__main__":
    main()
