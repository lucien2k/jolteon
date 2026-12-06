#!/usr/bin/env python3
"""
Jolteon Stage 0 Automated Verification Gate (`bench/verify_gate.py`).

Single reproducible pass/fail harness covering:
  1. Zero-external-crate Cargo.lock check + Rust workspace & radiometry/oracle test suites
  2. Release binary & zero-import WASM footprint caps + Node.js WASM execution + Native<->WASM hash parity
  3. End-to-end `jolteon-mcp` stdio JSON-RPC contract + <800-token schema check
  4. 4K (3840x2160) peak RSS streaming budget (< 32 MB target)
  5. 8/8 real CC0 production assets: honest `--strict` (zero `--no-strict` overrides),
     2x determinism hash check, FPS/ms budgets, `/usr/bin/time -l` peak RSS ceilings,
     decode overhead, and perceptual SSIM / PSNR / L1 vs. cached Cycles references.
  6. Optional `--with-gpu` host Apple Metal tests + CPU<->Metal pixel parity (SSIM & L1).

Writes a full machine-readable JSON ledger to `out/verify_gate_report.json` and exits
non-zero if any enforced gate is RED (or 0 with `--ledger-only` to record baseline state).
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ImportError:
    np = None
    Image = None

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "bench" / "cc0_assets"
GOLDEN_DIR = ROOT / "bench" / "golden_refs"
EXISTING_CYCLES_DIR = ROOT / "out" / "cc0_bench"
OUT_DIR = ROOT / "out" / "verify_gate"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = ROOT / "out" / "verify_gate_report.json"

JOLTEON = ROOT / "target" / "release" / "jolteon"
JOLTEON_MCP = ROOT / "target" / "release" / "jolteon-mcp"
JOLTEON_WASM = ROOT / "target" / "wasm32-unknown-unknown" / "wasm-release" / "jolteon_wasm.wasm"

# (filename, tris, kind, cpu_rt_min_fps, max_rss_mb, cycles_ref_name)
CC0_ASSETS = [
    ("WaterBottle.glb", 4510, "object", 30.0, 120.0, "WaterBottle_blender_cycles32.png"),
    ("Lantern.glb", 5394, "object", 30.0, 120.0, "Lantern_blender_cycles32.png"),
    ("AntiqueCamera.glb", 20066, "object", 30.0, 180.0, "AntiqueCamera_blender_cycles32.png"),
    ("SheenChair.glb", 39936, "object", 30.0, 150.0, "SheenChair_blender_cycles32.png"),
    ("ToyCar.glb", 108936, "object", 30.0, 200.0, "ToyCar_blender_cycles32.png"),
    ("bmw27_cpu.blend", 228316, "blend", 15.0, 250.0, "bmw27_cpu_blender_cycles32.png"),
    ("Sponza.glb", 262267, "sponza", 15.0, 250.0, "Sponza_blender_cycles32.png"),
    ("cube_diorama.blend", 2209614, "blend", 8.0, 350.0, "cube_diorama_blender_cycles32.png"),
]

SPONZA_STRICT_JOLT = """
sponza = import("{glb}")
rig = env("clear_day_sky", ev=0.5, sun_el=72, sun_az=22)
  + sun_light("sun", az=22, el=72, power=14.0, temp=5400, angle=1.5)
cam = camera(fov=55.0, pos=(-9.2, 0.0, 2.2), target=(4.5, 0.0, 2.6))
render(engine="{engine}", res=({w}, {h}), csm=3, taa={taa}, rt_scale={scale}, sharpen=0.35, tone="agx", strict=true)
"""


def cargo_env():
    env = os.environ.copy()
    if "DEVELOPER_DIR" not in env and Path("/Library/Developer/CommandLineTools").exists():
        env["DEVELOPER_DIR"] = "/Library/Developer/CommandLineTools"
    return env


def run_timed(cmd, timeout=180, env=None):
    """Run command wrapped in `/usr/bin/time -l` to capture wall ms and peak RSS MB (macOS)."""
    t0 = time.perf_counter()
    wrapped = ["/usr/bin/time", "-l"] + [str(c) for c in cmd]
    proc = subprocess.run(
        wrapped,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        env=env,
        cwd=str(ROOT),
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    rss_mb = None
    m_rss = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
    if m_rss:
        rss_mb = int(m_rss.group(1)) / (1024.0 * 1024.0)
    return proc.returncode, proc.stdout, proc.stderr, wall_ms, rss_mb


def parse_summary(text):
    info = {"strict_pass": False, "internal_ms": None, "hash": None, "failures": []}
    m_head = re.search(r"^(OK|FAIL)\s+\[([0-9.]+)ms\s+[^\]]+\]\s+\d+x\d+\s+hash=([0-9a-f]+)\s+strict=(PASS|FAIL)", text, re.M)
    if m_head:
        info["internal_ms"] = float(m_head.group(2))
        info["hash"] = m_head.group(3)
        info["strict_pass"] = m_head.group(4) == "PASS"
    in_fail = False
    for line in text.splitlines():
        if line.strip() == "strict_failures:":
            in_fail = True
            continue
        if in_fail:
            if line.startswith("  - "):
                info["failures"].append(line[4:].strip())
            else:
                in_fail = False
    return info


def srgb_to_linear_np(arr):
    return np.where(arr <= 0.04045, arr / 12.92, np.power((arr + 0.055) / 1.055, 2.4))


def compute_image_metrics(path_a: Path, path_b: Path):
    """Compute SSIM, PSNR (dB), sRGB L1, and linear L1 between two PNGs."""
    if np is None or Image is None or not path_a.exists() or not path_b.exists():
        return None
    im_a = Image.open(path_a).convert("RGB")
    im_b = Image.open(path_b).convert("RGB")
    if im_a.size != im_b.size:
        im_b = im_b.resize(im_a.size, Image.Resampling.BILINEAR)
    a = np.asarray(im_a, dtype=np.float64) / 255.0
    b = np.asarray(im_b, dtype=np.float64) / 255.0
    mse = float(np.mean((a - b) ** 2))
    psnr = 99.0 if mse < 1e-12 else 10.0 * math.log10(1.0 / mse)
    srgb_l1 = float(np.mean(np.abs(a - b)))
    lin_l1 = float(np.mean(np.abs(srgb_to_linear_np(a) - srgb_to_linear_np(b))))

    # Luminance SSIM (8x8 non-overlapping block approximation, fast & dependency-free)
    ya = 0.2126 * a[:, :, 0] + 0.7152 * a[:, :, 1] + 0.0722 * a[:, :, 2]
    yb = 0.2126 * b[:, :, 0] + 0.7152 * b[:, :, 1] + 0.0722 * b[:, :, 2]
    h, w = ya.shape
    bh, bw = h // 8, w // 8
    ya_b = ya[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    yb_b = yb[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mu_a = np.mean(ya_b, axis=1)
    mu_b = np.mean(yb_b, axis=1)
    var_a = np.var(ya_b, axis=1)
    var_b = np.var(yb_b, axis=1)
    cov = np.mean((ya_b - mu_a[:, None]) * (yb_b - mu_b[:, None]), axis=1)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_vals = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return {
        "ssim": round(float(np.mean(ssim_vals)), 4),
        "psnr_db": round(psnr, 2),
        "srgb_l1": round(srgb_l1, 4),
        "linear_l1": round(lin_l1, 4),
    }


def check_zero_external_crates():
    lock = (ROOT / "Cargo.lock").read_text()
    pkgs = re.findall(r'name = "([^"]+)"', lock)
    external = [p for p in pkgs if not p.startswith("jolteon-")]
    return {
        "pass": len(external) == 0,
        "workspace_crates": pkgs,
        "external_crates": external,
    }


def check_rust_tests(with_gpu=False):
    env = cargo_env()
    res = {}
    for label, cmd in [
        ("workspace_tests", ["cargo", "test", "--workspace"]),
        ("radiometry_release", ["cargo", "test", "--release", "-p", "jolteon-cpu", "--test", "radiometry_and_oracle"]),
    ]:
        t0 = time.perf_counter()
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        res[label] = {
            "pass": p.returncode == 0,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "tail": (p.stdout + "\n" + p.stderr).strip().splitlines()[-8:],
        }
    if with_gpu:
        gpu_env = env.copy()
        gpu_env["JOLTEON_REQUIRE_GPU"] = "1"
        t0 = time.perf_counter()
        p = subprocess.run(
            ["cargo", "test", "-p", "jolteon-gpu", "--", "--nocapture"],
            cwd=str(ROOT), env=gpu_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        res["metal_gpu_parity"] = {
            "pass": p.returncode == 0,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "tail": (p.stdout + "\n" + p.stderr).strip().splitlines()[-8:],
        }
    res["pass"] = all(v["pass"] for v in res.values())
    return res


def check_binaries_and_wasm():
    out = {}
    caps = {
        "jolteon": (JOLTEON, 1024 * 1024),        # <= 1.0 MB
        "jolteon_mcp": (JOLTEON_MCP, 950 * 1024), # <= 950 KB
        "jolteon_wasm": (JOLTEON_WASM, 500 * 1024), # <= 500 KB
    }
    sizes_ok = True
    for name, (path, limit) in caps.items():
        if not path.exists():
            out[name] = {"exists": False, "pass": False}
            sizes_ok = False
        else:
            sz = path.stat().st_size
            ok = sz <= limit
            if not ok:
                sizes_ok = False
            out[name] = {
                "exists": True,
                "bytes": sz,
                "kb": round(sz / 1024.0, 1),
                "cap_kb": round(limit / 1024.0, 1),
                "pass": ok,
            }

    # End-to-end Node.js WASM verification (0 imports + full session + native hash parity)
    test_script = (
        'stage = studio_cyclorama("stage", size=18)\n'
        'orb = sphere("hero", r=0.55) | place(0, 0, 0.55) | mat("brushed_steel")\n'
        'rig = env("studio_soft") + area_light("key", pos=(2.5, -2.5, 3.0), target=(0,0,0.55), size=(2,1.5), power=240)\n'
        'cam = camera(fov=40) | frame("hero", fill=0.65, az=32, el=22)\n'
        'render(engine="fast", res=(128, 128), tone="agx", strict=true)\n'
    )
    node_code = r"""
const fs = require("fs");
const wasmBytes = fs.readFileSync(process.argv[1]);
const script = process.argv[2];
(async () => {
  const mod = await WebAssembly.compile(wasmBytes);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) {
    console.error("NONZERO_IMPORTS", JSON.stringify(imports));
    process.exit(2);
  }
  const inst = await WebAssembly.instantiate(mod, {});
  const e = inst.exports;
  const enc = new TextEncoder();
  const dec = new TextDecoder();
  function passStr(s) {
    const b = enc.encode(s);
    const p = e.jolteon_alloc(b.length);
    new Uint8Array(e.memory.buffer, p, b.length).set(b);
    return [p, b.length];
  }
  function readResultBytes() {
    const p = e.jolteon_result_ptr();
    const n = e.jolteon_result_len();
    return new Uint8Array(e.memory.buffer.slice(p, p + n));
  }
  const sid = e.jolteon_session_new();
  const [sp, sl] = passStr(script);
  e.jolteon_session_eval(sid, sp, sl, 1);
  const evalErr = e.jolteon_result_is_err();
  const evalOut = dec.decode(readResultBytes());
  e.jolteon_dealloc(sp, sl);

  e.jolteon_session_inspect(sid);
  const inspectOut = dec.decode(readResultBytes());

  const [fp, fl] = passStr("png");
  e.jolteon_session_export(sid, fp, fl);
  const pngErr = e.jolteon_result_is_err();
  const pngBytes = readResultBytes();
  e.jolteon_dealloc(fp, fl);
  e.jolteon_session_free(sid);

  const validPng = pngBytes.length > 64 && pngBytes[0] === 0x89 && pngBytes[1] === 0x50 && pngBytes[2] === 0x4E && pngBytes[3] === 0x47;
  console.log(JSON.stringify({
    imports_count: imports.length,
    eval_err: evalErr,
    eval_summary: evalOut,
    inspect_len: inspectOut.length,
    png_err: pngErr,
    png_bytes: pngBytes.length,
    valid_png: validPng,
  }));
})().catch(err => { console.error(err); process.exit(1); });
"""
    wasm_exec = {"pass": False}
    if JOLTEON_WASM.exists() and JOLTEON.exists():
        p = subprocess.run(["node", "-e", node_code, str(JOLTEON_WASM), test_script],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
        if p.returncode == 0:
            wdata = json.loads(p.stdout)
            w_info = parse_summary(wdata["eval_summary"])
            # Run identical script on native CLI and compare exact 64-bit hash!
            with tempfile.NamedTemporaryFile("w", suffix=".jolt", delete=False) as tf:
                tf.write(test_script)
                jolt_path = Path(tf.name)
            try:
                rc, n_out, n_err, _, _ = run_timed([JOLTEON, "eval", jolt_path, "--out", OUT_DIR / "native_wasm_parity.png"])
                n_info = parse_summary(n_out + "\n" + n_err)
            finally:
                jolt_path.unlink(missing_ok=True)
            hash_match = (w_info["hash"] is not None) and (w_info["hash"] == n_info["hash"])
            wasm_exec = {
                "imports_count": wdata["imports_count"],
                "eval_strict_pass": w_info["strict_pass"],
                "wasm_hash": w_info["hash"],
                "native_hash": n_info["hash"],
                "hash_match": hash_match,
                "png_bytes": wdata["png_bytes"],
                "valid_png": wdata["valid_png"],
                "pass": (
                    wdata["imports_count"] == 0
                    and wdata["eval_err"] == 0
                    and w_info["strict_pass"]
                    and wdata["valid_png"]
                    and hash_match
                ),
            }
        else:
            wasm_exec["error"] = (p.stderr or p.stdout).strip()[:400]
    out["wasm_runtime_and_parity"] = wasm_exec
    out["pass"] = sizes_ok and wasm_exec["pass"]
    return out


def check_mcp_contract():
    if not JOLTEON_MCP.exists():
        return {"pass": False, "error": "jolteon-mcp binary missing"}
    png_out = OUT_DIR / "mcp_test.png"
    exr_out = OUT_DIR / "mcp_test.exr"
    sheet_out = OUT_DIR / "mcp_test_4view.png"
    for p in (png_out, exr_out, sheet_out):
        p.unlink(missing_ok=True)

    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "eval", "arguments": {
            "strict": True,
            "code": (
                'stage = studio_cyclorama("stage", size=18)\n'
                'orb = sphere("hero", r=0.55) | place(0, 0, 0.55) | mat("brushed_steel")\n'
                'rig = env("studio_soft") + area_light("key", pos=(2.5,-2.5,3.0), target=(0,0,0.55), size=(2,1.5), power=240)\n'
                'cam = camera(fov=40) | frame("hero", fill=0.65, az=32, el=22)\n'
                'render(engine="fast", res=(96, 96), tone="agx", strict=true)\n'
            ),
        }}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "tx", "arguments": {"action": "checkpoint", "tag": "good"}}},
        # Forced --strict failure (ev=+9 blows out frame -> must return isError=true and rollback!)
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "eval", "arguments": {
            "strict": True,
            "code": 'render(engine="fast", res=(96, 96), ev=9.0, strict=true)\n',
        }}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "inspect", "arguments": {"probe_u": 0.5, "probe_v": 0.5}}},
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "export", "arguments": {"path": png_out.name}}},
        {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "export", "arguments": {"path": exr_out.name}}},
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "export", "arguments": {"path": sheet_out.name, "sheet": "4view"}}},
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "tx", "arguments": {"action": "rollback", "tag": "good"}}},
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "asset", "arguments": {"command": "help"}}},
    ]
    payload = "\n".join(json.dumps(r) for r in reqs) + "\n"
    p = subprocess.run([str(JOLTEON_MCP)], env={**os.environ, "JOLTEON_OUTPUT_ROOT": str(OUT_DIR)}, input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
    lines = [l for l in p.stdout.splitlines() if l.strip()]
    resps = {json.loads(l)["id"]: json.loads(l) for l in lines}

    tools_json = json.dumps(resps.get(2, {}).get("result", {}))
    # Conservative BPE token upper bound (o200k averages ~4.0 chars/token on JSON/English; 3.5 is stricter)
    est_tokens = int(math.ceil(len(tools_json) / 3.5))
    tool_names = [t["name"] for t in resps.get(2, {}).get("result", {}).get("tools", [])]

    eval_ok = not resps.get(3, {}).get("result", {}).get("isError", True)
    strict_fail_caught = resps.get(5, {}).get("result", {}).get("isError", False) is True
    probe_txt = resps.get(6, {}).get("result", {}).get("content", [{}])[0].get("text", "")
    probe_ok = "probe(0.500,0.500): hit=" in probe_txt
    exports_ok = png_out.exists() and png_out.stat().st_size > 100 and exr_out.exists() and exr_out.stat().st_size > 100 and sheet_out.exists() and sheet_out.stat().st_size > 100
    help_reply = resps.get(11, {}).get("result", {})
    asset_help = help_reply.get("content", [{}])[0].get("text", "")
    asset_ok = help_reply.get("isError") is False and "  icon " in asset_help and "  playback " in asset_help
    rollback_ok = not resps.get(10, {}).get("result", {}).get("isError", True)

    return {
        "tools": tool_names,
        "tools_json_chars": len(tools_json),
        "est_tokens_upper_bound": est_tokens,
        "under_800_tokens": est_tokens < 800,
        "eval_ok": eval_ok,
        "strict_fail_caught": strict_fail_caught,
        "probe_ok": probe_ok,
        "probe_line": next((l for l in probe_txt.splitlines() if "probe(" in l), ""),
        "exports_ok": exports_ok,
        "rollback_ok": rollback_ok,
        "asset_help_ok": asset_ok,
        "pass": (
            p.returncode == 0
            and tool_names == ["eval", "inspect", "tx", "export", "asset"]
            and asset_ok
            and est_tokens < 800
            and eval_ok
            and strict_fail_caught
            and probe_ok
            and exports_ok
            and rollback_ok
        ),
    }


def check_4k_rss():
    if not JOLTEON.exists():
        return {"pass": False, "error": "jolteon binary missing"}
    # Render a 4K studio_showcase frame in fast mode to test the <32 MB 4K streaming budget
    script = (ROOT / "examples" / "studio_showcase.jolt").read_text()
    script_4k = re.sub(r"res\s*=\s*\(\s*\d+\s*,\s*\d+\s*\)", "res=(3840, 2160)", script)
    with tempfile.NamedTemporaryFile("w", suffix=".jolt", delete=False) as tf:
        tf.write(script_4k)
        jolt_path = Path(tf.name)
    out_png = OUT_DIR / "studio_4k.png"
    try:
        rc, so, se, wall_ms, rss_mb = run_timed([JOLTEON, "eval", jolt_path, "--out", out_png], timeout=120)
        info = parse_summary(so + "\n" + se)
    finally:
        jolt_path.unlink(missing_ok=True)
    return {
        "rc": rc,
        "strict_pass": info["strict_pass"],
        "internal_ms": info["internal_ms"],
        "wall_ms": round(wall_ms, 1),
        "peak_rss_mb": round(rss_mb, 1) if rss_mb is not None else None,
        "budget_rss_mb": 32.0,
        "pass": rc == 0 and info["strict_pass"] and rss_mb is not None and rss_mb < 32.0,
    }


def check_cc0_assets(include_pt=False):
    if not JOLTEON.exists():
        return {"pass": False, "error": "jolteon binary missing"}
    results = []
    all_pass = True
    for fname, tris, kind, min_rt_fps, max_rss_mb, ref_name in CC0_ASSETS:
        fpath = ASSETS_DIR / fname
        if not fpath.exists():
            results.append({"asset": fname, "present": False, "pass": False})
            all_pass = False
            continue
        stem = fpath.stem
        row = {"asset": fname, "tris": tris, "kind": kind, "present": True}

        # 1. Real-Time 512x512 (strict=true ALWAYS — never suppressed!)
        rt_out = OUT_DIR / f"rt_{stem}.png"
        if kind == "sponza":
            jolt_txt = SPONZA_STRICT_JOLT.format(glb=fpath, engine="realtime", w=512, h=512, taa=1, scale=1.0)
            with tempfile.NamedTemporaryFile("w", suffix=".jolt", delete=False) as tf:
                tf.write(jolt_txt)
                jpath = Path(tf.name)
            try:
                rc1, so1, se1, wall1, rss1 = run_timed([JOLTEON, "eval", jpath, "--out", rt_out])
                rc2, so2, se2, _, _ = run_timed([JOLTEON, "eval", jpath, "--out", rt_out])
            finally:
                jpath.unlink(missing_ok=True)
        else:
            cmd = [JOLTEON, "render", fpath, "--mode", "realtime", "--res", "512x512", "--csm", "3", "--taa", "1", "--rt-scale", "1.0", "--out", rt_out]
            if kind == "blend":
                cmd.append("--eval-blender")
            rc1, so1, se1, wall1, rss1 = run_timed(cmd)
            rc2, so2, se2, _, _ = run_timed(cmd)

        i1 = parse_summary(so1 + "\n" + se1)
        i2 = parse_summary(so2 + "\n" + se2)
        rt_fps = round(1000.0 / i1["internal_ms"], 1) if i1["internal_ms"] and i1["internal_ms"] > 0 else 0.0
        decode_ms = round(max(0.0, wall1 - (i1["internal_ms"] or 0.0)), 1)
        det_ok = i1["hash"] is not None and i1["hash"] == i2["hash"]

        row["rt_512"] = {
            "rc": rc1,
            "strict_pass": i1["strict_pass"],
            "failures": i1["failures"],
            "internal_ms": i1["internal_ms"],
            "fps": rt_fps,
            "min_fps_budget": min_rt_fps,
            "wall_ms": round(wall1, 1),
            "decode_overhead_ms": decode_ms,
            "peak_rss_mb": round(rss1, 1) if rss1 else None,
            "max_rss_budget": max_rss_mb,
            "deterministic": det_ok,
            "hash": i1["hash"],
        }

        # 2. Optional PT 512x512 (32 spp) + perceptual diff vs cached Blender Cycles reference
        ref_path = GOLDEN_DIR / ref_name
        if not ref_path.exists():
            ref_path = EXISTING_CYCLES_DIR / ref_name
        if ref_path.exists():
            row["rt_vs_cycles_ref"] = compute_image_metrics(rt_out, ref_path)

        if include_pt:
            pt_out = OUT_DIR / f"pt_{stem}.png"
            if kind == "sponza":
                jolt_txt = SPONZA_STRICT_JOLT.format(glb=fpath, engine="pt", w=512, h=512, taa=1, scale=1.0).replace("csm=3, taa=1, rt_scale=1.0, sharpen=0.35,", "spp=32,")
                with tempfile.NamedTemporaryFile("w", suffix=".jolt", delete=False) as tf:
                    tf.write(jolt_txt)
                    jpath = Path(tf.name)
                try:
                    rc_p, so_p, se_p, wall_p, rss_p = run_timed([JOLTEON, "eval", jpath, "--out", pt_out], timeout=240)
                finally:
                    jpath.unlink(missing_ok=True)
            else:
                cmd_p = [JOLTEON, "render", fpath, "--mode", "pt", "--res", "512x512", "--spp", "32", "--out", pt_out]
                if kind == "blend":
                    cmd_p.append("--eval-blender")
                rc_p, so_p, se_p, wall_p, rss_p = run_timed(cmd_p, timeout=240)
            ip = parse_summary(so_p + "\n" + se_p)
            row["pt_512_32spp"] = {
                "rc": rc_p,
                "strict_pass": ip["strict_pass"],
                "failures": ip["failures"],
                "internal_ms": ip["internal_ms"],
                "wall_ms": round(wall_p, 1),
                "peak_rss_mb": round(rss_p, 1) if rss_p else None,
                "vs_cycles_ref": compute_image_metrics(pt_out, ref_path) if ref_path.exists() else None,
            }

        asset_pass = (
            i1["strict_pass"]
            and det_ok
            and rt_fps >= min_rt_fps
            and (rss1 is not None and rss1 <= max_rss_mb)
        )
        row["pass"] = asset_pass
        if not asset_pass:
            all_pass = False
        results.append(row)

    return {
        "strict_pass_count": sum(1 for r in results if r.get("rt_512", {}).get("strict_pass")),
        "deterministic_count": sum(1 for r in results if r.get("rt_512", {}).get("deterministic")),
        "budget_pass_count": sum(1 for r in results if r.get("pass")),
        "total": len(CC0_ASSETS),
        "pass": all_pass,
        "assets": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-gpu", action="store_true", help="Require Apple Metal GPU tests & parity")
    ap.add_argument("--include-pt", action="store_true", help="Also run 32-spp PT on all 8 CC0 assets")
    ap.add_argument("--skip-rust-tests", action="store_true", help="Skip cargo test (use when already run)")
    ap.add_argument("--ledger-only", action="store_true", help="Always exit 0 after writing JSON ledger")
    args = ap.parse_args()

    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gates": {}}

    print("[1/5] Checking zero-external-crate Cargo.lock...")
    report["gates"]["zero_external_crates"] = check_zero_external_crates()

    if not args.skip_rust_tests:
        print("[2/5] Running Rust workspace & Stage 0 radiometry/oracle tests...")
        report["gates"]["rust_tests"] = check_rust_tests(with_gpu=args.with_gpu)
    else:
        report["gates"]["rust_tests"] = {"pass": True, "skipped": True}

    print("[3/5] Checking binary/WASM footprints, 0-import WASM execution & native hash parity...")
    report["gates"]["binaries_and_wasm"] = check_binaries_and_wasm()

    print("[4/5] Running jolteon-mcp stdio JSON-RPC & <800-token contract gate...")
    report["gates"]["mcp_contract"] = check_mcp_contract()

    print("[5/5] Running 4K RSS gate & 8/8 CC0 real-asset strict/determinism/FPS/RSS/perceptual ledger...")
    report["gates"]["rss_4k_streaming"] = check_4k_rss()
    report["gates"]["cc0_8_assets"] = check_cc0_assets(include_pt=args.include_pt)

    overall = all(g.get("pass", False) for g in report["gates"].values())
    report["overall_pass"] = overall
    REPORT_PATH.write_text(json.dumps(report, indent=2))

    print("\n================ JOLTEON VERIFICATION GATE LEDGER ================")
    for name, g in report["gates"].items():
        status = "PASS" if g.get("pass") else "FAIL"
        print(f"  [{status}] {name}")
    g_4k = report["gates"]["rss_4k_streaming"]
    print(f"  -> 4K RSS: {g_4k.get('peak_rss_mb')} MB (budget < 32.0 MB)")
    g_cc0 = report["gates"]["cc0_8_assets"]
    print(f"  -> CC0 8-Asset Summary: strict={g_cc0['strict_pass_count']}/8, det={g_cc0['deterministic_count']}/8, full_budget={g_cc0['budget_pass_count']}/8")
    for a in g_cc0["assets"]:
        rt = a.get("rt_512", {})
        ref = a.get("rt_vs_cycles_ref") or {}
        st = "PASS" if rt.get("strict_pass") else "FAIL"
        print(
            f"     {a['asset']:20s} strict={st:4s} det={str(rt.get('deterministic')):5s} "
            f"rt={rt.get('internal_ms')}ms ({rt.get('fps')}fps / >={rt.get('min_fps_budget')}) "
            f"decode={rt.get('decode_overhead_ms')}ms rss={rt.get('peak_rss_mb')}MB (<={rt.get('max_rss_budget')}) "
            f"ssim={ref.get('ssim')} fail={rt.get('failures')}"
        )
    print(f"Report written to {REPORT_PATH}")
    print("==================================================================")

    if not args.ledger_only and not overall:
        sys.exit(1)


if __name__ == "__main__":
    main()
