# Jolteon Colab Autoresearch Program (`MetalRR` v6/v7 Hillclimb)

This follows the Karpathy `autoresearch` protocol adapted for Jolteon's embedded `half4` ray reconstruction denoiser (`crates/jolteon-gpu/weights/metal_rr_kpcn.bin`).

## Goal
Minimize **`VAL_SCORE`** (lower is better) on held-out low-spp (`2 spp` and `4 spp`) Jolteon path-tracing AOV shards against high-spp (`256+ spp`) ground truth—so Jolteon can hit `--strict=PASS` at **2–4 spp** instead of **32 spp** (**8×–16× faster path tracing**).

## Immutable vs. Editable Files
- **IMMUTABLE (never edit):**
  - `autoresearch/metal_rr_eval.py` — exact bit-exact PyTorch mirror of `crates/jolteon-gpu/src/shaders.metal` (`kernel_rr_sharc_pre`, `kernel_rr_kpcn_diffuse`, `kernel_rr_spec_filter`, `kernel_rr_remod`, `gpu_tonemap` AgX) + validation scorer.
  - `data/val/*.npz` — held-out validation scenes & angles.
- **EDITABLE (agent modifies between runs):**
  - `autoresearch/metal_rr_train.py` — optimizer, LR schedule, loss shaping, crop sampling, gradient clipping, fp16 QAT tricks, EMA weights, initialization, curriculum (`4 spp -> 2 spp -> 1 spp`).

## Hard Constraints
1. **Drop-In Track A (zero shader changes):** Output `metal_rr_kpcn.bin` MUST be **exactly `1,416` bytes** (`708` little-endian `fp16` values matching `struct KPCNWeights` in `shaders.metal:99-104`).
2. **Parity Check:** Before starting a run, `python3 autoresearch/metal_rr_eval.py --data <DATA> --check-parity` MUST pass (`metal_parity_srgb_l1 < 0.005`), confirming zero sim-to-real gap with Apple Metal 3.
3. **Time Budget:** Each experiment runs for a fixed `--budget-sec 240` (4 minutes on Colab T4/L4/A100).

## Autonomous Experiment Loop
Repeat indefinitely while Colab GPU is active:
1. Inspect `results.tsv` and the last few experiments.
2. Form **one** focused hypothesis and edit `autoresearch/metal_rr_train.py`.
3. Run:
   ```bash
   python3 autoresearch/metal_rr_train.py --data /content/data --out /content/best_rr.bin --budget-sec 240
   ```
4. Parse `best=<VAL_SCORE>` from the `RESULT` line.
5. Append row to `results.tsv` (`exp_id`, `val_score`, `psnr_db`, `ssim`, `status`, `hypothesis`).
6. **Keep** the edit + overwrite `/content/drive/MyDrive/jolteon_autoresearch/best_metal_rr_kpcn.bin` **only if `val_score` strictly improved**; otherwise `git checkout -- autoresearch/metal_rr_train.py` (revert!).

## High-Yield Ideas to Explore

### Phase 1 — Track A (Drop-In 1,416 B `MetalRR` v6 Weights)
- **EMA (Exponential Moving Average) of weights** (`decay=0.995`) before `fp16` packing — stabilizes tiny 708-param KPCNs.
- **Hard-patch mining:** Oversample high-variance / interior / silhouette crops (weighted by `meta_var` or noisy `agx_l1`) instead of uniform random crops.
- **Perceptual loss tuning:** Mix AgX-sRGB L1 + multi-scale SSIM + Sobel gradient + high-quantile (`top-k` 5%) firefly loss + direct diffuse-irradiance auxiliary loss (`gt_diff_irrad`).
- **Second-order / full-batch fine-tuning:** Start with AdamW on random crops, finish the last 30s with L-BFGS or low-LR cosine annealing on full-resolution tiles (708 parameters is tiny enough for L-BFGS!).
- **Multi-seed restarts + weight-space soup:** Train 4 seeds from perturbed initializations and evaluate whether the `fp16`-rounded best or interpolated checkpoint wins.

### Phase 2 — Track B (Upgrading to `MetalRR` v7 Multi-Scale + Specular KPCN, ≤ 8 KB)
Once Track A saturates on the single-scale `1,416 B` `stepSize==1` MLP:
- Unlock `stepSize == 2` and `stepSize == 4` learned `KPCNWeights` heads (currently hardcoded Gaussian `[0.0625, 0.125, ...]` at `shaders.metal:1893`!).
- Add a learned `12 -> 16 -> 10` specular KPCN head replacing the hand-tuned heuristics in `kernel_rr_spec_filter` (`shaders.metal:1906-1962`).
- Use the 3 unused outputs `outF[9..11]` of the existing `16 -> 24 -> 12` KPCN to dynamically modulate `(sigmaLum, sigmaChr, w_geo_scale)` per pixel — **still 1,416 bytes, zero weight growth!**

### Phase 3 — Track C (Denoiser-Matched FAST Blue-Noise Table)
- Co-optimize a `32x32x8` spatiotemporal blue-noise offset table through the differentiable `MetalRR` filter to push 1–2 spp Monte Carlo error strictly into frequencies the KPCN cancels.

## Validating Back on Apple Silicon Mac
Download `best_metal_rr_kpcn.bin` from Google Drive and test **without recompiling**:
```bash
./target/release/jolteon eval out/gpu_bench/sponza_int_512_8.jolt \
    --backend gpu --rr-weights best_metal_rr_kpcn.bin --out out/sponza_8spp_v7.png
```
If it improves both `VAL_SCORE` and `--strict` pass rate at `4–8 spp`, replace `crates/jolteon-gpu/weights/metal_rr_kpcn.bin` and rebuild.
