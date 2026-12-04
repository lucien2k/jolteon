# 03 — Ultra-Lightweight Denoising, Color Management, Tone Mapping, AA & Post-FX

**Target Constraints:** `<2 MB` native / `<1 MB` WASM core, zero-GPU CPU-first (optional GPU turbo crate), clean stills from `8–32 spp` path tracing + fast raster/EEVEE mode, zero C++ deps, **0 KB ML weights in core**.

---

## 1. Zero-ML Analytic & Statistical Denoisers (0 KB Weights)

### 1.1 Recommended Core Denoiser: Still-Frame Variance-Guided Edge-Avoiding À-Trous (SVGF-Still)
* **Papers:**
  * Dammertz, Sewtz, Hanika & Lensch, *"Edge-Avoiding À-Trous Wavelet Transform for fast Global Illumination Filtering"*, HPG 2010 ([PDF](https://jo.dreggn.org/2010_atrous.pdf))
  * Schied et al., *"Spatiotemporal Variance-Guided Filtering (SVGF)"*, HPG 2017 ([PDF](https://cwyman.org/papers/hpg17_svgf.pdf))
  * Schied et al., *"Gradient Estimation for Real-Time Adaptive Temporal Filtering (A-SVGF)"*, HPG 2018
* **Key Insight for Headless Still Frames (`8–32 spp`):** Because we already have $N \ge 8$ independent samples per pixel, we compute **exact per-pixel sample variance via Welford's online algorithm** (1 extra `f32` running mean $M_1$ + 1 `f32` sum-of-squares $M_2$ per pixel in luminance, yielding $\text{Var}(l_p) = \frac{M_2}{N(N-1)}$). Zero temporal lag, zero motion vectors, zero history buffers!
* **Albedo Demodulation / Remodulation (Mandatory for Crisp Textures & Materials):**
  * Divide noisy radiance by first-hit surface albedo: $I_{\text{demod}}(p) = C_{\text{raw}}(p) / \max(A(p), 0.01)$.
  * Bypass direct emissives and sharp mirror/glass delta bounces (`roughness < 0.05` or `transmission > 0.5`), adding them back post-denoise.
* **Exact SVGF À-Trous Equations (5 iterations, step sizes $s_i = 2^i \in \{1,2,4,8,16\}$, effective $65\times 65$ footprint):**
  * 1D $B_3$-spline kernel $h = [\frac{1}{16}, \frac{1}{4}, \frac{3}{8}, \frac{1}{4}, \frac{1}{16}]$ (25 taps/pass, or 3×3 $h = [\frac{1}{4}, \frac{1}{2}, \frac{1}{4}]$ = 9 taps/pass for `2.7×` faster preview).
  * Combined edge-stopping weight $w(p, q) = w_z \cdot w_n \cdot w_l \cdot w_{\text{id}}$ ($\sigma_z = 1.0, \sigma_n = 128, \sigma_l = 4.0$):
    * **Plane-aware Depth:** $w_z(p, q) = \exp\!\left(-\frac{|z(p) - z(q)|}{\sigma_z |\nabla z(p) \cdot (p - q)| + \epsilon}\right)$
    * **World Normal:** $w_n(p, q) = \max(0, \mathbf{n}(p) \cdot \mathbf{n}(q))^{\sigma_n}$
    * **Variance-Guided Luminance (with $3\times 3$ Gaussian variance pre-filter $g_{3\times 3}$):** $w_l(p, q) = \exp\!\left(-\frac{|l_i(p) - l_i(q)|}{\sigma_l \sqrt{g_{3\times 3}(\text{Var}(l_i(p)))} + \epsilon}\right)$
    * **Mesh/Material ID guard (CAD/Forma bonus):** Multiply by $w_{\text{id}} = \mathbf{1}[\text{part\_id}(p) = \text{part\_id}(q)]$ for razor-sharp part silhouettes with zero color bleeding.
  * **Color & Variance Propagation:**
    $$\hat{c}_{i+1}(p) = \frac{\sum_{q\in\Omega} h(q) w(p,q) \hat{c}_i(q)}{\sum_{q\in\Omega} h(q) w(p,q)}, \qquad \text{Var}(\hat{c}_{i+1}(p)) = \frac{\sum_{q\in\Omega} h(q)^2 w(p,q)^2 \text{Var}(\hat{c}_i(q))}{\left(\sum_{q\in\Omega} h(q) w(p,q)\right)^2}$$
* **CPU/WASM Cost:** `512²` in **~2–5 ms** (native multi-core) and **~15–30 ms** (single-threaded WASM); `1080p` in **~15–35 ms** (native). Code footprint: **~150–250 LOC (~4 KB)**.

### 1.2 Firefly Suppression (Essential *Before* À-Trous)
1. **Indirect Sample Clamping (0 ms, 0 bytes):** Clamp secondary/indirect bounce radiance luminance (e.g. `10.0`), leaving direct light / primary visible emissives unclamped.
2. **Pre-Denoise $3\times 3$ Cross-Bilateral Outlier Clamp / Luminance Median** (Mara et al. 2017 [PDF](https://cs.dartmouth.edu/~wjarosz/publications/mara17towards.pdf); `vkdt` SVGF): Clamp pixel luminance above $k \cdot \text{median}_{3\times 3}$ (`k = 3–5`, normal/depth-aware), scaling RGB uniformly to preserve hue (`<1 ms` @ `512²`).
3. **High-Quality Upgrade (`16–32 spp`):** **Adaptive Median-of-Means** (Buisine, Delepoulle & Renaud, EGSR 2021 [DOI](https://doi.org/10.2312/sr.20211296), ~40 LOC) or **Reweighting Firefly Samples** (Zirr, Hanika & Dachsbacher, EGSR 2018 [PDF](https://cg.ivd.kit.edu/publications/2018/rwmc/reweighting-fireflies-preprint.pdf)).

### 1.3 Regression-Based Analytic Denoisers: BMFR, NFOR, and FLR (2024)
| Method | Paper / URL | Still-Frame Suitability (`8–32 spp`) | Pure-Rust Complexity & CPU Speed |
|---|---|---|---|
| **BMFR** | Koskela et al., *ACM TOG 2019* ([PDF](https://webpages.tuni.fi/foi/papers/Koskela-TOG-2019-BMFR.pdf)) | **Poor for single stills without 4× shifted grids:** Relies on temporal shifts to hide $32\times 32$ block seams. | Medium (~400 LOC QR). ~15–40 ms CPU (4× slower w/ seam fix). |
| **NFOR** | Bitterli et al., *CGF / EGSR 2016* | **Excellent quality**, but takes *minutes* on CPU. | High (~1,200+ LOC). Too slow for agent loops. |
| **FLR** *(Fast Local Regression)* | Salmi, Cséfalvay & Imber, *HPG 2024 / arXiv:2410.11625* ([HTML](https://arxiv.org/html/2410.11625v1)) | **Very strong for single still diffuse GI!** Downsamples `(Normal, Depth, 4-ray AO)` moment tensors by $8\times$, solves tiny $(Q+1)\times(Q+1)$ linear system per $8\times 8$ block, and bilinearly interpolates model weights (zero block seams!). | Low-Medium (~250 LOC + $7\times 7$ Cholesky). **~5–12 ms CPU @ `512²`**. Great optional diffuse-GI preset. |

---

## 2. Ultra-Tiny Neural Denoisers (<500 KB Quantized Weights) — 2024–2026 Reality Check

* **Intel OIDN `unet_small` Exact Dissection** (`RenderKit/oidn/training/model.py` [Source](https://raw.githubusercontent.com/RenderKit/oidn/master/training/model.py), `pmndrs/denoiser` [Docs](https://pmndrs.github.io/denoiser/docs/getting-started/models-and-weights) / [Perf](https://pmndrs.github.io/denoiser/docs/concepts/performance), `rokuz7/lvk-oidn-denoiser` [HF](https://huggingface.co/rokuz7/lvk-oidn-denoiser)):
  * 16 `3×3` conv layers, **320,035 parameters**: **~640 KB `fp16`** / **~320 KB `int8` QAT** (drops only `0.25 dB` PSNR on Bistro).
  * **Compute cost:** **62,136 MACs/px (~124,272 FLOPs/px)** = **32.6 GFLOPs @ `512²`**, **257.7 GFLOPs @ `1080p`** (**33×** À-Trous!).
  * **Measured CPU latency:** Native C++/ISPC OIDN on M-series Mac CPU takes **334 ms @ `512²`** (vs `24.5 ms` Metal / `35.4 ms` WebGPU); single-threaded WASM would take **1.5–4.0 s @ `512²`** while eating 32% of the `<1 MB` budget.
* **2025–2026 GPU Breakthrough:** **Sassie, Hanika et al. (PACMCGIT June 2026, [`10.1145/3820016`](https://dl.acm.org/doi/full/10.1145/3820016))** compiled OIDN `fast`/`balanced` U-Nets directly to fused Vulkan compute shaders (**3.3–7.6 ms @ 1080p on RTX 4080 Super**, beating TensorRT!).
* **Verdict:** Keep Tier 1 core **100% zero-ML analytic**; put an optional **fused WGSL U-Net runner** loading `.tza` weights (~320–640 KB on demand) in Tier 2 `jolteon-gpu`, plus an optional external `oidnDenoise` CLI hook.

### Footprint & Runtime Comparison Matrix

| Denoiser | Weight / Code Footprint | FLOPs / Pixel | Est. Runtime @ `512²` (CPU / WASM / GPU) | Best Role |
|---|---|---|---|---|
| **À-Trous EAW + Welford Var + Albedo Demod** *(5 pass, 5×5)* | **0 KB** / **~4 KB** | ~3,750 | **~2–5 ms** / **~15–30 ms** / `<0.3 ms` | **Core Default (Native + WASM)** |
| **À-Trous 3×3 Fast** *(4 pass, 3×3)* | **0 KB** / **~3 KB** | ~1,100 | **~0.8–2 ms** / **~6–12 ms** / `<0.15 ms` | **Fast Preview / Agent 1-Turn** |
| **FLR (Salmi 2024) w/ 8×8 Moments + AO** | **0 KB** / **~6 KB** | ~2,500 | **~5–12 ms** / **~30–50 ms** / `<0.5 ms` | **Optional Diffuse-GI Preset** |
| **OIDN `unet_small` (int8 QAT / fp16 `.tza`)** | **320–640 KB** / ~30 KB | ~124,272 | ~150–334 ms / ~1.5–4 s / **~1–5 ms** | **Tier 2 `wgpu` On-Demand Loader** |
| **Full Intel OIDN 2.3+ (C++ / all models)** | **~45–54 MB** | ~350K–1.2M | ~334–900 ms / N/A / ~5–25 ms | **External CLI Sidecar Only** |

---

## 3. SOTA Color Management, Tone Mapping & OpenEXR Export (2024–2026)

### 3.1 Analytical Zero-LUT Tone Mappers (`<1 KB` Code Total)

1. **Khronos PBR Neutral (2024 Spec) — Default for CAD / Product Viz:**
   * Source: `KhronosGroup/ToneMapping` ([GLSL](https://raw.githubusercontent.com/KhronosGroup/ToneMapping/main/PBR_Neutral/pbrNeutral.glsl), [Spec](https://github.com/KhronosGroup/ToneMapping/blob/main/PBR_Neutral/README.md))
   * Guarantees exact 1:1 base-color reproduction in `[0.08, 0.8]`, zero hue shift, $C^1$-continuous, analytically invertible.
   ```rust
   pub fn tonemap_pbr_neutral(mut c: [f32; 3]) -> [f32; 3] {
       const START: f32 = 0.8 - 0.04; // K_s = 0.76
       const DESAT: f32 = 0.15;       // K_d
       let x = c[0].min(c[1]).min(c[2]);
       let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
       c = [c[0] - offset, c[1] - offset, c[2] - offset];
       let peak = c[0].max(c[1]).max(c[2]);
       if peak < START { return c; }
       let d = 1.0 - START;
       let new_peak = 1.0 - d * d / (peak + d - START);
       let scale = new_peak / peak;
       let g = 1.0 - 1.0 / (DESAT * (peak - new_peak) + 1.0);
       [
           c[0] * scale * (1.0 - g) + new_peak * g,
           c[1] * scale * (1.0 - g) + new_peak * g,
           c[2] * scale * (1.0 - g) + new_peak * g,
       ]
   }
   ```

2. **EaryChow Blender-Exact Analytical AgX (2025, Zero-LUT) — Default for Photoreal / Blender Parity:**
   * Sources: Allen Pestaluky's 2025 LUT-free port of Blender's AgX ([`earychow-agx-simplified.glsl`](https://github.com/allenwp/AgX-GLSL-Shaders/blob/main/EaryChow-AgX/earychow-agx-simplified.glsl)); Benjamin Wrensch Minimal AgX ([`iolite-engine.com`](https://iolite-engine.com/blog_posts/minimal_agx_implementation)).
   * Row-major `M_IN` (`sRGB→Rec.2020→AgX Inset`) and `M_OUT` (`Outset + Rec.2020→sRGB`):
   ```rust
   const M_IN: [[f32; 3]; 3] = [
       [0.544814746, 0.373787398, 0.081397855],
       [0.140416948, 0.754137555, 0.105445497],
       [0.088810420, 0.178871756, 0.732317824],
   ];
   const M_OUT: [[f32; 3]; 3] = [
       [ 1.964887412, -0.855988496, -0.108898916],
       [-0.299313365,  1.326397965, -0.027084600],
       [-0.164352743, -0.238183969,  1.402536712],
   ];
   ```
   * Log2 encoding (`min_ev = -12.4739312`, `range = 16.5`): `x = max((log2(max(c, 2e-10)) - min_ev) / 16.5, 0.0)`.
   * Piecewise Jed Smith sigmoid (`x_pivot = 0.60606061`, `y_pivot = 0.48943709`, `d = -1.45454545`, `e = 2.4`, `inv_p = 1/1.5`, bottom `(a=-1.144175, b=35.355953, c=-58.337322)`, top `(a=0.904968, b=-27.964273, c=46.141050)`):
     $$y = y_{\text{pivot}} + \frac{d + e x}{|1 + a(x - x_{\text{pivot}})\sqrt{|b + c x|}|^{1/1.5}}$$
   * `pow(y, 2.4)` → `M_OUT * y` → linear sRGB `[0, 1]`. Matches Blender's `AgX_Base_sRGB.cube` with 0 KB LUTs! (Optional CDL looks: `Punchy` `power=1.35, sat=1.4`; `Golden` `slope=(1.0,0.9,0.5), power=0.8, sat=1.3`.)

3. **ACES Filmic vs. ACES 2.0 (2025 Verdict):**
   * **OCIO March 2025 Benchmark ([`ACES-2.0-optimization`](https://github.com/AcademySoftwareFoundation/OpenColorIO/wiki/ACES-2.0-optimization)):** ACES 2.0 (Hellwig CAM in `JMh`) is **3.6×–8.0× slower on CPU** (`2,972 ms` vs `511 ms` on M1 Pro).
   * Ship **Stephen Hill's `ACESFitted`** ([GitHub](https://github.com/TheRealMJP/BakingLab/blob/master/BakingLab/ACES.hlsl), ~25 FLOPs/px, 0 KB) as optional `"aces"`, and export linear OpenEXR for external OCIO / ACES 2.0 grading.

4. **Display Encoding:** Render/denoise/bloom/DoF in scene-referred linear Rec.709 (`f32`) → exact IEC 61966-2-1 sRGB OETF + **1-LSB triangular blue-noise dithering** before 8-bit PNG.

### 3.2 Zero-Dep Pure-Rust Scanline OpenEXR 2.0 Writer (~250 LOC, `<10 KB`)
- Writes single-part scanline OpenEXR 2.0 (`0x76, 0x2f, 0x31, 0x01`, version 2, NONE or ZIP16 reusing PNG deflate, ~15-LOC IEEE `f32 -> f16` bit-twiddle) with arbitrary AOVs (`RGBA`, `albedo`, `normal` in `f16`; `Z` in `f32`; Cryptomatte) — saves ~250–400 KB vs pulling the full `exr` crate into WASM.

---

## 4. Fast Post-FX & Anti-Aliasing

- **Physical Bloom (Firefly-Free):** **Dual Kawase Blur** (Marius Bjørge 2015 [Guide](https://blog.frost.kiwi/dual-kawase/), 5-tap down / 8-tap up, **~2.5× faster** than 13-tap on CPU) with **Brian Karis Average** ($w_k = 1 / (1 + \max(r,g,b))$) on Mip 0→1 to kill specular fireflies; no hard threshold, soft linear blend (`~0.04`). `<1.5 ms` @ `512²`, ~120 LOC (~2 KB).
- **Thin-Lens Bokeh DoF:** Exact CoC $c_{\text{sensor}} = \frac{f^2}{N} \frac{|s - s_f|}{s(s_f - f)}$. In PT mode: Shirley-Chiu concentric disk (scale down À-Trous normal/depth edge weights by $|\text{CoC}_{\text{px}}|$ at low spp, or pinhole-denoise + post-DoF at 8 spp). In fast mode: Jimenez (2014) 2-layer half-res gather bokeh (~200 LOC, ~3–6 ms @ `512²`).
- **Auto-Exposure (Opt-In `--exposure auto`):** 256-bin log₂ luminance histogram over `[-10 EV, +6 EV]`, trimming bottom 10% and top 5%, `exposure_scale = 2^ev / (9.6 * L_avg)` (`<0.2 ms` @ 1080p, 0 KB). Keep manual EV default for deterministic comparisons.
- **Anti-Aliasing:** Free `$R_2$` / `ZSobol` sub-pixel jittered supersampling (Karis-weighted HDR resolve on silhouettes) in PT & `2×`/`4×` fast mode; **FXAA 3.11** (0 KB LUTs, ~2.5 KB) for 1-spp fast fallback. **CUT SMAA** (`AreaTex` + `SearchTex` = **180.2 KB** LUT bloat!).
