//! `jolteon-cpu` — Zero-dependency Tier 1 CPU/WASM Headless Renderer:
//! - Fast / EEVEE-Lite Mode (`fast_eevee`)
//! - Cycles-Lite Path Tracing Mode (`path_cycles`)
//! - Unified OpenPBR v1.1.2 BSDF (`bsdf`)
//! - Blender 5.0 Multiple Scattering Sky + Studio HDRIs + IBL Baker (`env`)
//! - Welford À-Trous Denoiser + Analytical AgX / PBR Neutral / ACESFitted + Dual Kawase Bloom (`postfx`)
//! - Pure-Rust PNG encoder/decoder + OpenEXR 2.0 writer + Contact Sheets (`encode`)
//! - `.glb` (Forma/Hullyeah interop), `.obj`, `.stl`, `.usda`, native `.blend` SDNA (`loaders`, `blend`)
//! - 9-Invariant `--strict` Render Oracle & ~95-Token `inspect()` (`oracle`)

pub mod blend;
pub mod bsdf;
pub mod encode;
pub mod env;
pub mod fast_eevee;
pub mod fixtures;
pub mod jpeg;
pub mod loaders;
pub mod oracle;
pub mod path_cycles;
pub mod postfx;
pub mod realtime;
pub mod sampler;

use jolteon_bvh::SceneBvh;
use jolteon_ir::{RenderConfig, RenderEngineKind, Scene};

/// Complete render output containing linear AOV buffers, tonemapped RGBA8 pixels, and `--strict` audit.
#[derive(Clone, Debug)]
pub struct RenderOutput {
    pub buffers: postfx::RenderBuffers,
    pub rgba8: Vec<u8>,
    pub audit: oracle::RenderAudit,
    pub summary: String,
}

/// Top-level render entry point (shared by CLI, MCP, DSL, and WASM).
pub fn render_scene(scene: &Scene, cfg: &RenderConfig) -> RenderOutput {
    let mut history = realtime::TemporalHistory::new();
    render_scene_with_history(scene, cfg, &mut history)
}

/// Render entry point preserving `TemporalHistory` across sequential real-time frames (TAA).
pub fn render_scene_with_history(
    scene: &Scene,
    cfg: &RenderConfig,
    history: &mut realtime::TemporalHistory,
) -> RenderOutput {
    let bvh = SceneBvh::build(scene, cfg.include_collision_hulls, cfg.lod_level);
    let baked_env = env::BakedEnv::build(&scene.env);
    render_scene_with_cache(scene, &bvh, &baked_env, cfg, history)
}

/// Render entry point reusing a pre-built `SceneBvh` and `BakedEnv` (0 ms BVH/IBL rebuild across iterative turns).
pub fn render_scene_with_cache(
    scene: &Scene,
    bvh: &SceneBvh,
    baked_env: &env::BakedEnv,
    cfg: &RenderConfig,
    history: &mut realtime::TemporalHistory,
) -> RenderOutput {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = std::time::Instant::now();

    let mut buffers = match cfg.engine {
        RenderEngineKind::Fast => fast_eevee::render_fast_eevee(scene, bvh, baked_env, cfg),
        RenderEngineKind::Realtime => {
            let scale = cfg.rt_render_scale.clamp(0.5, 1.0);
            let rw = ((((cfg.width as f32 * scale + 0.5) as u32) + 1) & !1).max(32);
            let rh = ((((cfg.height as f32 * scale + 0.5) as u32) + 1) & !1).max(32);
            let mut rt_cfg = *cfg;
            rt_cfg.width = rw;
            rt_cfg.height = rh;
            let frames = cfg.taa_frames.max(1);
            let use_taa = frames > 1 || history.is_valid_for(rw, rh);
            let mut buf = history
                .scratch_buf
                .take()
                .unwrap_or_else(|| postfx::RenderBuffers::new(rw, rh, scene.lights.len()));
            for _ in 0..frames {
                realtime::render_realtime_frame_into(
                    &mut buf, scene, bvh, baked_env, &rt_cfg, history, use_taa,
                );
            }
            buf
        }
        RenderEngineKind::Path => path_cycles::render_path_cycles(scene, bvh, baked_env, cfg),
    };

    if cfg.engine == RenderEngineKind::Path {
        postfx::denoise_atrous(&mut buffers, cfg.denoise);
    }
    if cfg.bloom_strength > 1e-4 && cfg.engine != RenderEngineKind::Realtime {
        postfx::apply_dual_kawase_bloom(&mut buffers.beauty, cfg.width as usize, cfg.height as usize, cfg.bloom_strength);
    }

    let mut rgba8 = postfx::resolve_to_rgba8(
        &buffers,
        cfg.tonemap,
        cfg.exposure_ev,
        cfg.auto_exposure,
        cfg.transparent_bg,
    );

    if cfg.engine == RenderEngineKind::Realtime {
        if cfg.fxaa_enabled && cfg.taa_frames <= 1 {
            realtime::apply_fxaa_rgba8(&mut rgba8, buffers.width, buffers.height);
        }
        if buffers.width != cfg.width || buffers.height != cfg.height {
            rgba8 = realtime::upscale_rgba8(&rgba8, buffers.width, buffers.height, cfg.width, cfg.height);
        }
        if cfg.rt_sharpen > 1e-3 {
            realtime::apply_cas_rgba8(&mut rgba8, cfg.width, cfg.height, cfg.rt_sharpen);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    #[cfg(target_arch = "wasm32")]
    let elapsed_ms = 0.0;

    // Audit uses buffers dimensions (matches rgba8 when scale=1.0; if scaled, build scaled audit cfg)
    let mut audit_cfg = *cfg;
    let audit_rgba = if buffers.width != cfg.width || buffers.height != cfg.height {
        audit_cfg.width = buffers.width;
        audit_cfg.height = buffers.height;
        postfx::resolve_to_rgba8(&buffers, cfg.tonemap, cfg.exposure_ev, cfg.auto_exposure, cfg.transparent_bg)
    } else {
        rgba8.clone()
    };
    let audit = oracle::audit_render(scene, bvh, &buffers, &audit_rgba, &audit_cfg, elapsed_ms);
    let summary = audit.format_summary(scene, cfg);

    RenderOutput { buffers, rgba8, audit, summary }
}

/// Fast interactive/turntable Real-Time step reusing an already-built `SceneBvh` and `BakedEnv` (0 ms rebuild).
pub fn render_realtime_step(
    scene: &Scene,
    bvh: &SceneBvh,
    baked_env: &env::BakedEnv,
    cfg: &RenderConfig,
    history: &mut realtime::TemporalHistory,
) -> Vec<u8> {
    let scale = cfg.rt_render_scale.clamp(0.5, 1.0);
    let rw = ((((cfg.width as f32 * scale + 0.5) as u32) + 1) & !1).max(32);
    let rh = ((((cfg.height as f32 * scale + 0.5) as u32) + 1) & !1).max(32);
    let mut rt_cfg = *cfg;
    rt_cfg.width = rw;
    rt_cfg.height = rh;
    let use_taa = cfg.taa_frames > 1 || history.frame_index > 0 || history.is_valid_for(rw, rh);
    let mut buf = history
        .scratch_buf
        .take()
        .unwrap_or_else(|| postfx::RenderBuffers::new(rw, rh, scene.lights.len()));
    realtime::render_realtime_frame_into(&mut buf, scene, bvh, baked_env, &rt_cfg, history, use_taa);
    let mut rgba8 = postfx::resolve_to_rgba8(
        &buf,
        cfg.tonemap,
        cfg.exposure_ev,
        cfg.auto_exposure,
        cfg.transparent_bg,
    );
    history.scratch_buf = Some(buf);
    if cfg.fxaa_enabled && !use_taa {
        realtime::apply_fxaa_rgba8(&mut rgba8, rw, rh);
    }
    if rw != cfg.width || rh != cfg.height {
        rgba8 = realtime::upscale_rgba8(&rgba8, rw, rh, cfg.width, cfg.height);
    }
    if cfg.rt_sharpen > 1e-3 {
        realtime::apply_cas_rgba8(&mut rgba8, cfg.width, cfg.height, cfg.rt_sharpen);
    }
    rgba8
}

/// Render a 1-call `turn6` (6-angle turntable) or `4view` studio contact sheet PNG reusing the built BVH & IBL!
pub fn render_contact_sheet(scene: &Scene, cfg: &RenderConfig, kind: &str) -> Result<Vec<u8>, String> {
    let bvh = SceneBvh::build(scene, cfg.include_collision_hulls, cfg.lod_level);
    let baked_env = env::BakedEnv::build(&scene.env);
    let bounds = scene.hero_bounds(cfg.include_collision_hulls, cfg.lod_level);
    let tile_w = (cfg.width / 2).clamp(128, 512);
    let tile_h = (cfg.height / 2).clamp(128, 512);
    let aspect = tile_w as f32 / tile_h as f32;

    let (cols, rows, angles): (u32, u32, Vec<(f32, f32)>) = match kind {
        "turn6" => (3, 2, vec![(0.0, 20.0), (60.0, 20.0), (120.0, 20.0), (180.0, 20.0), (240.0, 20.0), (300.0, 20.0)]),
        "4view" | _ => (2, 2, vec![(35.0, 24.0), (0.0, 8.0), (90.0, 8.0), (0.0, 82.0)]),
    };

    let mut tile_cfg = *cfg;
    tile_cfg.width = tile_w;
    tile_cfg.height = tile_h;
    tile_cfg.spp = tile_cfg.spp.min(16);

    let mut tiles = Vec::with_capacity(angles.len());
    for (az, el) in angles {
        let mut s = scene.clone();
        s.camera.frame_aabb(bounds, 0.72, az, el, aspect);
        let mut hist = realtime::TemporalHistory::new();
        let mut buf = match tile_cfg.engine {
            RenderEngineKind::Fast => fast_eevee::render_fast_eevee(&s, &bvh, &baked_env, &tile_cfg),
            RenderEngineKind::Realtime => {
                realtime::render_realtime_frame(&s, &bvh, &baked_env, &tile_cfg, &mut hist, false)
            }
            RenderEngineKind::Path => path_cycles::render_path_cycles(&s, &bvh, &baked_env, &tile_cfg),
        };
        if tile_cfg.engine == RenderEngineKind::Path {
            postfx::denoise_atrous(&mut buf, tile_cfg.denoise);
        }
        let mut rgba = postfx::resolve_to_rgba8(&buf, tile_cfg.tonemap, tile_cfg.exposure_ev, tile_cfg.auto_exposure, tile_cfg.transparent_bg);
        if tile_cfg.engine == RenderEngineKind::Realtime && tile_cfg.fxaa_enabled {
            realtime::apply_fxaa_rgba8(&mut rgba, tile_w, tile_h);
        }
        tiles.push(rgba);
    }

    Ok(encode::compose_contact_sheet(&tiles, tile_w, tile_h, cols, rows))
}
