# Jolteon (`jolteon`)

**An 864 KB native (418 KB WASM) pure-Rust, zero-dependency headless Real-Time + EEVEE-Lite + Cycles-Lite 3D renderer for AI agents — built to run solo or seamlessly composed with [`forma`](../forma) and [`hullyeah`](../hullyeah).**

Jolteon delivers deterministic, GPU-free real-time, studio hybrid, and path-traced rendering, OpenPBR v1.1.2 shading, zero-ML Welford À-Trous denoising, analytical Blender AgX & Khronos PBR Neutral tone mapping, 9-invariant `--strict` mathematical render oracles, a declarative pipe DSL (`Jolteon-Pipe`), a `<800`-token 4-tool MCP server (`jolteon-mcp`), and a zero-import WebAssembly bundle (`jolteon-wasm`).

---

## Measured Head-to-Head (`macOS arm64`)

Reproducible harness: [`bench/bench_vs_blender.py`](bench/bench_vs_blender.py) (comparing `examples/studio_showcase.jolt`, `examples/studio_showcase_pt.jolt`, & `examples/studio_showcase_realtime.jolt` against local `Blender 5.3.0`).

| Metric | **Blender 5.3.0 (`Blender.app`)** | **`jolteon` v0.1 (`--strict`)** | Delta |
|---|---:|---:|---:|
| **Binary / Install Footprint** | **~953 MB** (`Blender.app`) | **864 KB** CLI · **813 KB** MCP · **418 KB** WASM | **~1,103× smaller** |
| **External Rust Crate Deps** | C++ / Python / Embree / OIDN / Metal | **0** (`std` only, 0 WASM imports) | Pure Rust |
| **Real-Time Mode `512²` (3-CSM + GTAO/SpecAO + TAA + CAS)** | Crashed (`SIGSEGV`) headless | **23.4 ms/frame (`42.7 FPS`)** (up to `65.5 FPS` raw) | **30–60+ FPS zero-GPU!** |
| **Real-Time Mode `720p` (`--rt-scale 0.60` / `0.75` + CAS)** | Crashed (`SIGSEGV`) headless | **31.0 ms (`32.2 FPS`)** / **57.5 ms (`17.4 FPS`)** | Schuiten dynamic scale + CAS |
| **Real-Time Mode `1024²` (4-frame stationary Halton TAA + CAS)** | Crashed (`SIGSEGV`) headless | **448.6 ms** total (`112 ms/frame`), `strict=PASS` | Razor-sharp zero-GPU RT |
| **Fast / EEVEE-Lite `1024²` (PCSS + LTC + SSILVB + SSR)** | **Crashed (`SIGSEGV`, rc=-11)** after 3,718 ms / 225 MB | **267 ms** render, `strict=PASS` | **Zero-GPU headless!** |
| **Cycles CPU `512²` (32 spp Denoised)** | **4,313 ms** wall (`3,588 ms` internal) | **2,070 ms** wall (`2,039 ms` internal), `strict=PASS` | **2.08× faster** |
| **Cycles CPU Peak RSS** | **513.3 MB** | **32.2 MB** | **15.9× less RAM** |
| **White-Furnace Energy Conservation** | — | **`0.9839 .. 1.0001`** (EON + Turquin MS-GGX) | Strictly `[0.97..1.01]` |

---

## Workspace Architecture

```text
crates/
├── jolteon-ir/    # Zero-dep #[repr(C)] Scene IR (Z-up meters): math, OpenPBR v1.1.2 (192 B),
│                  # SvmOp ([u32; 4]), Camera, Light, Texture2D, Scene
├── jolteon-bvh/   # 16-bin SAH BVH2 + Karras-Aila pre-splits -> 128 B BVH4 + WiVe octant
│                  # permutations + Woop (2013) watertight Tri4SoA (NEON / SSE2 / wasm128)
├── jolteon-cpu/   # Tier 1 Core (0 external crates, 0 GPU, 0 ML weights):
│                  # - Real-Time Mode: 3-Cascade CSM (lambda=0.75, sin_theta normal+light bias,
│                  #   5-tap Vogel PCF, 15% cross-fade), SIMD V-Buffer, half-res GTAO + Jimenez
│                  #   multi-bounce AO + Lagarde Specular AO, Halton(2,3) TAA (depth-validated
│                  #   gather + Catmull-Rom sharpen + YCoCg clip + still running avg), dynamic
│                  #   rt_render_scale (0.5..1.0) + FXAA 3.11 + AMD FidelityFX CAS
│                  # - Fast / EEVEE-Lite: 64×64 tiled V-Buffer, Reverse-Z PCSS + Bend contact
│                  #   shadows, LTC area lights, MS-GGX + L2 SH/5-mip IBL, half-res SSILVB, SSR
│                  # - Cycles-Lite PT: 16×16 Morton megakernel, ZSobol+Owen, Local RIS + MIS,
│                  #   Cycles dual-buffer adaptive sampling, shadow catcher, thin-lens DoF
│                  # - Post-FX & Codecs: Firefly clamp + Welford À-Trous + part-ID guard,
│                  #   EaryChow AgX / Khronos PBR Neutral / ACESFitted, Dual Kawase bloom,
│                  #   pure-Rust PNG encoder/decoder, OpenEXR 2.0 + Cryptomatte v1.2.0
│                  # - Loaders: .glb (Forma & Hullyeah interop), .obj, .stl, .usda, native .blend SDNA
│                  # - Oracle: 9-invariant --strict verifier + ~95-token inspect() + ray probe
├── jolteon-dsl/   # Declarative Jolteon-Pipe DSL, GBNF grammar, O(1) CoW tx Session
├── jolteon-cli/   # `jolteon` CLI + <800-token 4-tool `jolteon-mcp` + `--eval-blender` bridge
└── jolteon-wasm/  # Zero-import wasm32-unknown-unknown (+simd128) C-ABI bridge (418 KB)
```

---

## Solo & Composed Usage (`forma` / `hullyeah` / `jolteon`)

### 1. Solo Declarative Studio, Real-Time & `.hdr` HDRI Renders (`Jolteon-Pipe`)
```bash
# Real-Time Mode (Snow/Schuiten 3-CSM + SIMD V-Buffer + GTAO/SpecAO + Halton TAA + CAS)
jolteon eval examples/studio_showcase_realtime.jolt --out out/rt_1024.png
jolteon render part.glb --mode realtime --res 1280x720 --csm 3 --rt-scale 0.75 --sharpen 0.35 --turntable-bench 30 --out out/rt.png

# Studio Hybrid (EEVEE-Lite) & Offline Path Tracing (Cycles-Lite)
jolteon eval examples/studio_showcase.jolt --out out/fast_1024.png
jolteon eval examples/studio_showcase_pt.jolt --out out/pt_512.png --exr out/pt_512.exr

# Zero-dep Radiance .hdr (RGBE) HDRI lighting + azimuth rotation & exposure
jolteon render asset.glb --env studio.hdr --env-rot 45 --env-ev 0.0 --mode pt --spp 32 --out out/hdri.png
```

### 2. Composed with `forma` & `hullyeah` (Files or Unix Pipes)
```bash
# Render a Forma CAD .glb directly (Z-up preserved, PBR materials intact)
jolteon render part.glb --mode pt --res 512x512 --spp 24 --tone agx --out render.png

# Stream directly from stdin into a 4-view contact sheet
cat part.glb | jolteon render - --format glb --mode fast --sheet 4view --out sheet.png

# Render a Hullyeah-conditioned .glb (auto-decodes embedded normal/AO/albedo PNGs & TANGENT,
# auto-hides UCX_* collision hulls and LOD1/LOD2; override with --include-hulls / --lod 1)
jolteon render conditioned.glb --mode pt --spp 32 --tone pbr_neutral --out beauty.png
```

### 3. `.blend` Files (Layer 1 Native SDNA + Layer 2 Cached `--eval-blender`)
```bash
# Static-clean .blend (zero Blender needed; --strict flags unapplied modifiers/GeoNodes honestly)
jolteon render asset.blend --out out.png

# Dynamic .blend with modifiers/GeoNodes (content-hashed .jolteon_cache/<hash>.glb once, then ms)
jolteon render dynamic.blend --eval-blender --mode fast --out out.png
```

### 4. Agent MCP Server (`jolteon-mcp`, 4 tools: `eval`, `inspect`, `tx`, `export`)
```json
{
  "mcpServers": {
    "jolteon": {
      "command": "/path/to/jolteon-mcp"
    }
  }
}
```

---

## Tier 2 Opt-In GPU Backend (`crates/jolteon-gpu`, Apple Metal 3 HW-BVH + `MetalSR` v6 + `MetalRR` v6)

Tier 1 (`jolteon`, `jolteon-mcp`, `jolteon-wasm`) stays **0 external crates** and links only `libSystem` (`912 KB` native / `446 KB` WASM).

For macOS / Apple Silicon workstations, opt in to **Tier 2 Native Apple Metal 3 Compute** (`--features gpu`) — **still 0 external Rust crates** (`1.0 MB` binary, linking only macOS `Metal.framework`, `Foundation.framework`, and `libobjc`):
- **Metal 3 Hardware BVH:** `MTLPrimitiveAccelerationStructure` + `metal::raytracing::intersector<triangle_data>` with `accept_any_intersection(true)` shadow/AO rays and multi-layer `alphaMode: MASK` foliage/cutout traversal (activates hardware RT cores on M3/M4 too).
- **Embedded `MetalSR` v6 (`552 B` weights):** Wronski 2×2 structure tensor + `12→16→4` `half4` MLP + Jimenez 5-tap Catmull-Rom + Hasinoff 2-band Wiener temporal merge + Livingstone Y/CoCg clamp + Temporal Edge Lock (`--rt-scale 0.5..0.67`).
- **Embedded `MetalRR` v6 (`1,416 B` KPCN + `65,536`-slot `SHaRC`):** Split diffuse/specular demodulation, 3-scale Livingstone Y/CoCg KPCN diffuse denoiser, Durand/Belcour specular bilateral filter, and GPU-native AgX + CAS.

```bash
# Build Tier 2 with Metal 3 HW-BVH + MetalSR v6 + MetalRR v6 (1.0 MB, 0 external crates)
cargo build --release --features gpu --bin jolteon

# Real-Time 1080p / 4K with MetalSR v6 neural upscaling
jolteon render Sponza.glb --mode realtime --res 1920x1080 --rt-scale 0.5 --backend gpu --turntable-bench 16

# Path Tracing with Metal 3 HW-BVH + MetalRR v6 Ray Reconstruction
jolteon eval examples/studio_showcase_pt.jolt --backend gpu --out studio_gpu.png
```

### Measured Benchmarks (Apple M1, Metal 3 HW-BVH + `MetalSR` v6 + `MetalRR` v6)

| Scene (Tris / Maps) | Mode & Resolution | Tier 2 Metal 3 GPU | Tier 1 CPU (NEON) |
|---|---|---:|---:|
| **ToyCar** (109K tris) | Real-Time `512×512` (1.0×) | **3.2 ms (`309 FPS`)** | 19.0 ms (`52.5 FPS`) |
| **ToyCar** (109K tris) | Real-Time `1080p` (`MetalSR 0.5×`) | **12.4 ms (`80.8 FPS`)** | — |
| **Sponza** (262K, 69 PBR) | Real-Time `512×512` (1.0×) | **3.7 ms (`273 FPS`)** | 29.4 ms (`34.0 FPS`) |
| **Sponza** (262K, 69 PBR) | Real-Time `1080p` (1.0× / `MetalSR 0.5×`) | **19.0 ms (`52.7 FPS`) / 13.4 ms (`74.4 FPS`)** | — |
| **Sponza** (262K, 69 PBR) | Real-Time `4K` (`MetalSR 0.5×`) | **55.6 ms (`18.0 FPS`)** | — |
| **Studio Showcase** | Path Trace `512×512` 32 spp (`MetalRR`) | **0.60 s** (`PASS`) | 1.92 s (`PASS`) |
| **ToyCar** (109K tris) | Path Trace `512×512` 8 / 32 spp (`MetalRR`) | **0.19 s / 0.30 s** (`PASS`) | 0.42 s (32 spp) |
| **Sponza Interior** (262K) | Path Trace `512×512` 32 spp (`MetalRR`) | **2.84 s** (`PASS`, **16.5× vs Blender Cycles CPU**) | 5.37 s |
| **Sponza Interior** (262K) | Path Trace `1024×1024` 8 / 32 spp (`MetalRR`) | **2.75 s / 10.32 s** (`PASS`) | — |

---

## Build & Test

```bash
# Test suite (all 7 workspace crates)
cargo test --workspace --release

# Tier 1 native release binaries (912 KB jolteon + 846 KB jolteon-mcp, zero GPU linkage)
cargo build --release --bin jolteon --bin jolteon-mcp

# Tier 2 opt-in Apple Metal GPU binary (993 KB jolteon, 0 external crates)
cargo build --release --features gpu --bin jolteon

# Zero-import WASM + simd128 bundle (446 KB)
RUSTFLAGS="-C target-feature=+simd128" cargo build --profile wasm-release --target wasm32-unknown-unknown -p jolteon-wasm
```
