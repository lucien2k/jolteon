//! `jolteon-gpu` — Tier 2 Opt-In Native Apple Metal Compute Backend (0 external Rust crates).
//!
//! Shares Apple Silicon Unified Memory (`MTLResourceStorageModeShared`) with `jolteon-bvh`'s
//! exact `#[repr(C)]` `Bvh4Node` (128 B) & `Tri4SoA` (160 B) memory layouts, flat RGBA8 texture
//! heaps (unlimited PBR maps), and `jolteon-cpu`'s post-FX (Welford À-Trous denoiser, AgX /
//! PBR Neutral / ACES, Dual Kawase bloom, CAS sharpening, EXR+Cryptomatte, 9-invariant `--strict`).

#[cfg(target_os = "macos")]
mod metal_ffi;
pub mod upload;

#[inline]
#[cfg(target_os = "macos")]
fn halton(mut idx: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let inv_b = 1.0f32 / base as f32;
    while idx > 0 {
        f *= inv_b;
        r += f * (idx % base) as f32;
        idx /= base;
    }
    r
}

#[cfg(target_os = "macos")]
mod imp {
    use super::halton;
    use crate::metal_ffi::{
        MetalAccelerationStructure, MetalArg, MetalBuffer, MetalCommandQueue, MetalComputePipeline,
        MetalDevice, MetalLibrary,
    };
    use crate::upload::{
        build_frame_params, pack_scene_for_gpu, GpuFrameParams, GpuNeuralParams, GpuPixelOut,
        GpuPostParams,
    };
    use jolteon_bvh::SceneBvh;
    use jolteon_cpu::env::BakedEnv;
    use jolteon_cpu::postfx::RenderBuffers;
    use jolteon_cpu::{oracle, postfx, realtime, RenderOutput};
    use jolteon_ir::{Camera, DenoiseMode, RenderConfig, RenderEngineKind, Scene, ToneMapper, Vec3};
    use std::time::Instant;

    const MSL_SOURCE: &str = include_str!("shaders.metal");
    const METAL_SR_WEIGHTS: &[u8] = include_bytes!("../weights/metal_sr_kpcn.bin");
    const METAL_RR_WEIGHTS: &[u8] = include_bytes!("../weights/metal_rr_kpcn.bin");
    const METAL_RR_BANK_BYTES: usize = 1416;
    const METAL_RR_V7_BYTES: usize = METAL_RR_BANK_BYTES * 5;
    const _: () = assert!(METAL_SR_WEIGHTS.len() == 552);
    const _: () = assert!(
        METAL_RR_WEIGHTS.len() == METAL_RR_BANK_BYTES || METAL_RR_WEIGHTS.len() == METAL_RR_V7_BYTES
    );
    const SHARC_SLOTS: usize = 65536;

    /// Promote a legacy 1,416 B v6 `KPCNWeights` bank into an exact-equivalent 7,080 B v7 5-bank table.
    fn expand_v6_rr_weights_to_v7(v6: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; METAL_RR_V7_BYTES];
        // Bank 0 (diffuse step=1): copy v6 bank and zero outputs 9..11 (W2 rows 9..12, B2[9..12])
        out[..METAL_RR_BANK_BYTES].copy_from_slice(v6);
        out[1248..1392].fill(0);
        out[1410..1416].fill(0);
        // Banks 1 & 2 (diffuse step=2, 4): exact v6 3x3 Gaussian logits in B2[0..9]
        const F16_LN_0625: u16 = 0xC18C;
        const F16_LN_125: u16 = 0xC029;
        const F16_LN_25: u16 = 0xBD8C;
        const GAUSS_B2: [u16; 9] = [
            F16_LN_0625, F16_LN_125, F16_LN_0625,
            F16_LN_125,  F16_LN_25,  F16_LN_125,
            F16_LN_0625, F16_LN_125, F16_LN_0625,
        ];
        for bank in [1usize, 2usize] {
            let base = bank * METAL_RR_BANK_BYTES + 1392;
            for (i, bits) in GAUSS_B2.iter().enumerate() {
                let le = bits.to_le_bytes();
                out[base + i * 2] = le[0];
                out[base + i * 2 + 1] = le[1];
            }
        }
        // Banks 3 & 4 (specular step=1, 2): exact v6 center=1.0, neighbors=0.5 logits in B2[0..9]
        const F16_LN_50: u16 = 0xB98C;
        const SPEC_B2: [u16; 9] = [
            F16_LN_50, F16_LN_50, F16_LN_50,
            F16_LN_50, 0x0000,    F16_LN_50,
            F16_LN_50, F16_LN_50, F16_LN_50,
        ];
        for bank in [3usize, 4usize] {
            let base = bank * METAL_RR_BANK_BYTES + 1392;
            for (i, bits) in SPEC_B2.iter().enumerate() {
                let le = bits.to_le_bytes();
                out[base + i * 2] = le[0];
                out[base + i * 2 + 1] = le[1];
            }
        }
        out
    }

    /// Initialized Apple Metal 3 compute device + HW-BVH, `MetalSR` v6 (552 B), and `MetalRR` v7 (7,080 B 5-bank KPCN + SHaRC) pipelines.
    pub struct GpuContext {
        device: MetalDevice,
        queue: MetalCommandQueue,
        _lib: MetalLibrary,
        pso_realtime: MetalComputePipeline,
        pso_pathtrace: MetalComputePipeline,
        pso_tonemap_cas: MetalComputePipeline,
        pso_sr_analysis: MetalComputePipeline,
        pso_sr_resolve: MetalComputePipeline,
        pso_copy_prev_nd: MetalComputePipeline,
        pso_tonemap_cas_sr: MetalComputePipeline,
        pso_rr_sharc_pre: MetalComputePipeline,
        pso_rr_kpcn_diffuse: MetalComputePipeline,
        pso_rr_spec_filter: MetalComputePipeline,
        pso_rr_remod: MetalComputePipeline,
        sr_weights: MetalBuffer,
        rr_weights: MetalBuffer,
        device_name: String,
    }

    impl GpuContext {
        pub fn new() -> Result<Self, String> {
            let sr_env = std::env::var("JOLTEON_SR_WEIGHTS")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|p| std::fs::read(&p).map_err(|e| format!("read JOLTEON_SR_WEIGHTS '{p}': {e}")))
                .transpose()?;
            let rr_env = std::env::var("JOLTEON_RR_WEIGHTS")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|p| std::fs::read(&p).map_err(|e| format!("read JOLTEON_RR_WEIGHTS '{p}': {e}")))
                .transpose()?;
            Self::new_with_weights(sr_env.as_deref(), rr_env.as_deref())
        }

        pub fn new_with_weights(
            sr_override: Option<&[u8]>,
            rr_override: Option<&[u8]>,
        ) -> Result<Self, String> {
            let sr_bytes = match sr_override {
                Some(b) => {
                    if b.len() != METAL_SR_WEIGHTS.len() {
                        return Err(format!(
                            "MetalSR weights must be {} bytes, got {} bytes",
                            METAL_SR_WEIGHTS.len(),
                            b.len()
                        ));
                    }
                    b
                }
                None => METAL_SR_WEIGHTS,
            };
            let rr_raw = rr_override.unwrap_or(METAL_RR_WEIGHTS);
            let rr_expanded: Vec<u8>;
            let rr_bytes: &[u8] = match rr_raw.len() {
                METAL_RR_V7_BYTES => rr_raw,
                METAL_RR_BANK_BYTES => {
                    rr_expanded = expand_v6_rr_weights_to_v7(rr_raw);
                    &rr_expanded
                }
                other => {
                    return Err(format!(
                        "MetalRR weights must be {} bytes (v7) or {} bytes (v6), got {} bytes",
                        METAL_RR_V7_BYTES, METAL_RR_BANK_BYTES, other
                    ));
                }
            };
            let device = MetalDevice::system_default()?;
            if !device.supports_raytracing() {
                return Err(format!("Metal device '{}' does not support Metal 3 hardware ray tracing", device.name()));
            }
            let device_name = device.name();
            let queue = device.new_command_queue()?;
            let lib = device.new_library_with_source(MSL_SOURCE)?;
            let pso_realtime = device.new_compute_pipeline(&lib, "kernel_realtime")?;
            let pso_pathtrace = device.new_compute_pipeline(&lib, "kernel_pathtrace")?;
            let pso_tonemap_cas = device.new_compute_pipeline(&lib, "kernel_tonemap_cas")?;
            let pso_sr_analysis = device.new_compute_pipeline(&lib, "kernel_sr_analysis")?;
            let pso_sr_resolve = device.new_compute_pipeline(&lib, "kernel_sr_resolve")?;
            let pso_copy_prev_nd = device.new_compute_pipeline(&lib, "kernel_copy_prev_nd")?;
            let pso_tonemap_cas_sr = device.new_compute_pipeline(&lib, "kernel_tonemap_cas_sr")?;
            let pso_rr_sharc_pre = device.new_compute_pipeline(&lib, "kernel_rr_sharc_pre")?;
            let pso_rr_kpcn_diffuse = device.new_compute_pipeline(&lib, "kernel_rr_kpcn_diffuse")?;
            let pso_rr_spec_filter = device.new_compute_pipeline(&lib, "kernel_rr_spec_filter")?;
            let pso_rr_remod = device.new_compute_pipeline(&lib, "kernel_rr_remod")?;
            let sr_weights = device.new_buffer_from_slice(sr_bytes)?;
            let rr_weights = device.new_buffer_from_slice(rr_bytes)?;
            Ok(Self {
                device,
                queue,
                _lib: lib,
                pso_realtime,
                pso_pathtrace,
                pso_tonemap_cas,
                pso_sr_analysis,
                pso_sr_resolve,
                pso_copy_prev_nd,
                pso_tonemap_cas_sr,
                pso_rr_sharc_pre,
                pso_rr_kpcn_diffuse,
                pso_rr_spec_filter,
                pso_rr_remod,
                sr_weights,
                rr_weights,
                device_name,
            })
        }

        pub fn device_name(&self) -> &str {
            &self.device_name
        }
    }

    /// Scene geometry (Metal 3 Hardware `MTLPrimitiveAccelerationStructure`), materials, flat RGBA8
    /// texture heap, lights, and IBL resident in Apple Silicon Unified Memory.
    /// Reused across turntable / interactive camera frames with 0 ms re-upload.
    pub struct GpuUploadedScene {
        pub accel: MetalAccelerationStructure,
        pub tri_shades: MetalBuffer,
        pub materials: MetalBuffer,
        pub tex_descs: MetalBuffer,
        pub tex_pixels: MetalBuffer,
        pub lights: MetalBuffer,
        pub env_header: MetalBuffer,
        pub env_pixels: MetalBuffer,
        pub env_row_cdf: MetalBuffer,
        pub env_cond_cdf: MetalBuffer,
        pub root_node: u32,
        pub num_lights: u32,
        pub has_transmissive: bool,
        pub has_alpha_mask: bool,
    }

    impl GpuUploadedScene {
        pub fn upload(
            ctx: &GpuContext,
            scene: &Scene,
            bvh: &SceneBvh,
            env: &BakedEnv,
        ) -> Result<Self, String> {
            let packed = pack_scene_for_gpu(scene, bvh, env);
            // Flatten world-space triangle vertices [p0, p1, p2] in exact `tri_idx` order for HW-BVH
            let mut verts_xyz: Vec<[f32; 3]> = Vec::with_capacity(bvh.tris.len() * 3);
            for tri in &bvh.tris {
                let (p0, p1, p2) = tri.positions(scene);
                verts_xyz.push([p0.x, p0.y, p0.z]);
                verts_xyz.push([p1.x, p1.y, p1.z]);
                verts_xyz.push([p2.x, p2.y, p2.z]);
            }
            let accel = ctx
                .device
                .build_triangle_acceleration_structure(&ctx.queue, &verts_xyz, bvh.tris.len())?;
            let tri_shades = ctx.device.new_buffer_from_slice(&packed.tri_shades)?;
            let materials = ctx.device.new_buffer_from_slice(&packed.materials)?;
            let tex_descs = ctx.device.new_buffer_from_slice(&packed.tex_descs)?;
            let tex_pixels = ctx.device.new_buffer_from_slice(&packed.tex_pixels)?;
            let lights = ctx.device.new_buffer_from_slice(&packed.lights)?;
            let env_header = ctx.device.new_buffer_from_slice(&[packed.env_header])?;
            let env_pixels = ctx.device.new_buffer_from_slice(&packed.env_pixels)?;
            let env_row_cdf = ctx.device.new_buffer_from_slice(&packed.env_row_cdf)?;
            let env_cond_cdf = ctx.device.new_buffer_from_slice(&packed.env_cond_cdf)?;
            Ok(Self {
                accel,
                tri_shades,
                materials,
                tex_descs,
                tex_pixels,
                lights,
                env_header,
                env_pixels,
                env_row_cdf,
                env_cond_cdf,
                root_node: bvh.root,
                num_lights: scene.lights.len() as u32,
                has_transmissive: packed.has_transmissive,
                has_alpha_mask: packed.has_alpha_mask,
            })
        }
    }

    /// Reusable per-resolution Unified Memory ping-pong buffers for zero-alloc GPU real-time + `MetalSR` v6 frames.
    pub struct GpuRealtimeSession {
        out_buf: MetalBuffer,
        history_buf: MetalBuffer,
        mv_buf: MetalBuffer,
        prev_nd_buf: MetalBuffer,
        sr_ctrl0: MetalBuffer,
        sr_ctrl1: MetalBuffer,
        sr_ycc_m1: MetalBuffer,
        sr_ycc_sig: MetalBuffer,
        sr_hist_a: MetalBuffer,
        sr_hist_b: MetalBuffer,
        fp_buf: MetalBuffer,
        np_buf: MetalBuffer,
        pp_buf: MetalBuffer,
        rgba8_buf: MetalBuffer,
        render_w: u32,
        render_h: u32,
        out_w: u32,
        out_h: u32,
        frame_idx: u32,
        ping_pong: bool,
        prev_cam: Option<Camera>,
    }

    impl GpuRealtimeSession {
        pub fn new(ctx: &GpuContext, render_w: u32, render_h: u32, _num_lights: usize) -> Result<Self, String> {
            Self::new_with_out(ctx, render_w, render_h, render_w, render_h)
        }

        fn new_with_out(ctx: &GpuContext, render_w: u32, render_h: u32, out_w: u32, out_h: u32) -> Result<Self, String> {
            let n = (render_w * render_h) as usize;
            let n_out = (out_w * out_h) as usize;
            let out_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<GpuPixelOut>())?;
            let history_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 4]>())?;
            let mv_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 2]>())?;
            let prev_nd_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 4]>())?;
            let sr_ctrl0 = ctx.device.new_buffer_empty(n * 8)?;    // half4
            let sr_ctrl1 = ctx.device.new_buffer_empty(n * 8)?;    // half4
            let sr_ycc_m1 = ctx.device.new_buffer_empty(n * 8)?;   // half4
            let sr_ycc_sig = ctx.device.new_buffer_empty(n * 8)?;  // half4
            let sr_hist_a = ctx.device.new_buffer_empty(n_out * 8)?; // half4
            let sr_hist_b = ctx.device.new_buffer_empty(n_out * 8)?; // half4
            let fp_buf = ctx.device.new_buffer_empty(std::mem::size_of::<GpuFrameParams>())?;
            let np_buf = ctx.device.new_buffer_empty(std::mem::size_of::<GpuNeuralParams>())?;
            let pp_buf = ctx.device.new_buffer_empty(std::mem::size_of::<GpuPostParams>())?;
            let rgba8_buf = ctx.device.new_buffer_empty(n_out * 4)?;
            Ok(Self {
                out_buf,
                history_buf,
                mv_buf,
                prev_nd_buf,
                sr_ctrl0,
                sr_ctrl1,
                sr_ycc_m1,
                sr_ycc_sig,
                sr_hist_a,
                sr_hist_b,
                fp_buf,
                np_buf,
                pp_buf,
                rgba8_buf,
                render_w,
                render_h,
                out_w,
                out_h,
                frame_idx: 0,
                ping_pong: false,
                prev_cam: None,
            })
        }

        fn ensure_size(&mut self, ctx: &GpuContext, rw: u32, rh: u32, ow: u32, oh: u32) -> Result<(), String> {
            if self.render_w == rw && self.render_h == rh && self.out_w == ow && self.out_h == oh {
                return Ok(());
            }
            *self = Self::new_with_out(ctx, rw, rh, ow, oh)?;
            Ok(())
        }
    }

    fn tonemap_to_u32(t: ToneMapper) -> f32 {
        match t {
            ToneMapper::Agx => 0.0,
            ToneMapper::AgxPunchy => 1.0,
            ToneMapper::AgxHighContrast => 2.0,
            ToneMapper::PbrNeutral => 3.0,
            ToneMapper::AcesFitted => 4.0,
            ToneMapper::Standard => 5.0,
        }
    }

    fn unpack_gpu_pixels(raw: &[GpuPixelOut], buf: &mut RenderBuffers, width: u32, height: u32, num_lights: usize) {
        let n = (width * height) as usize;
        if buf.width != width || buf.height != height || buf.beauty.len() != n {
            *buf = RenderBuffers::new(width, height, num_lights);
        }
        let mut sh_hits = 0u64;
        let mut sh_tests = 0u64;
        let mut vars = Vec::with_capacity(n / 4 + 1);
        let mut conv_cnt = 0usize;

        for (i, p) in raw.iter().take(n).enumerate() {
            buf.beauty[i] = Vec3::new(p.beauty_alpha[0], p.beauty_alpha[1], p.beauty_alpha[2]);
            buf.alpha[i] = p.beauty_alpha[3];
            buf.albedo[i] = Vec3::new(p.albedo_rough[0], p.albedo_rough[1], p.albedo_rough[2]);
            buf.roughness[i] = p.albedo_rough[3];
            buf.normal[i] = Vec3::new(p.normal_depth[0], p.normal_depth[1], p.normal_depth[2]);
            buf.depth[i] = if p.normal_depth[3] >= 1e20 { f32::INFINITY } else { p.normal_depth[3] };
            buf.variance[i] = p.meta[0];
            buf.obj_id[i] = p.meta[1].to_bits();
            buf.bypass_denoise[i] = p.meta[2].to_bits() != 0;

            if buf.depth[i].is_finite() {
                sh_tests += 1;
                if p.meta[3] > 0.25 {
                    sh_hits += 1;
                }
            }
            if i & 3 == 0 {
                let sd = p.meta[0].max(0.0).sqrt();
                vars.push(sd);
                if sd < 0.03 {
                    conv_cnt += 1;
                }
            }
        }
        buf.shadow_hits = sh_hits;
        buf.shadow_tests = sh_tests;
        if !vars.is_empty() {
            vars.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            buf.noise_p95 = vars[((vars.len() - 1) as f32 * 0.95) as usize];
            buf.converged_pct = 100.0 * conv_cnt as f32 / vars.len() as f32;
        }
    }

    fn cameras_match(a: &Camera, b: &Camera) -> bool {
        (a.pos - b.pos).len_sq() < 1e-8
            && (a.target - b.target).len_sq() < 1e-8
            && (a.fov_y_deg - b.fov_y_deg).abs() < 1e-4
    }

    /// Top-level GPU render entry point (Path Tracing, Fast, and Real-Time modes on Apple Metal).
    pub fn render_scene_gpu(
        ctx: &GpuContext,
        scene: &Scene,
        cfg: &RenderConfig,
    ) -> Result<RenderOutput, String> {
        if scene.materials.iter().any(|m| m.textures.channels != [0; 5]) {
            return Err("multiple texture coordinate sets require the CPU backend".into());
        }
        let t0 = Instant::now();
        let bvh = SceneBvh::build(scene, cfg.include_collision_hulls, cfg.lod_level);
        let baked_env = BakedEnv::build(&scene.env);
        let gpu_scene = GpuUploadedScene::upload(ctx, scene, &bvh, &baked_env)?;

        let mut gpu_rr_applied = false;
        let mut gpu_sr_applied = false;
        let mut buffers = match cfg.engine {
            RenderEngineKind::Path => {
                let n = (cfg.width * cfg.height) as usize;
                let w = cfg.width as usize;
                let h = cfg.height as usize;
                let out_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<GpuPixelOut>())?;
                let rr_diff_a = ctx.device.new_buffer_empty(n * 8)?;
                let rr_diff_b = ctx.device.new_buffer_empty(n * 8)?;
                let rr_spec_a = ctx.device.new_buffer_empty(n * 8)?;
                let rr_spec_b = ctx.device.new_buffer_empty(n * 8)?;
                let rr_diff_alb = ctx.device.new_buffer_empty(n * 8)?;
                let rr_spec_alb = ctx.device.new_buffer_empty(n * 8)?;
                let rr_wpos = ctx.device.new_buffer_empty(n * 16)?;
                let rr_emit = ctx.device.new_buffer_empty(n * 8)?;
                let mut sharc_buf = ctx.device.new_buffer_empty(SHARC_SLOTS * 8)?;
                sharc_buf.as_mut_slice::<u64>(SHARC_SLOTS).fill(0);

                let fp = build_frame_params(
                    &scene.camera,
                    cfg,
                    gpu_scene.root_node,
                    gpu_scene.num_lights,
                    gpu_scene.has_transmissive,
                    gpu_scene.has_alpha_mask,
                    0,
                    (0.0, 0.0),
                    None,
                    0.0,
                    true,
                );
                let fp_buf = ctx.device.new_buffer_from_slice(&[fp])?;
                let pt_args: [MetalArg<'_>; 18] = [
                    MetalArg::Accel(&gpu_scene.accel),
                    MetalArg::Buffer(&gpu_scene.tri_shades),
                    MetalArg::Buffer(&gpu_scene.materials),
                    MetalArg::Buffer(&gpu_scene.tex_descs),
                    MetalArg::Buffer(&gpu_scene.tex_pixels),
                    MetalArg::Buffer(&gpu_scene.lights),
                    MetalArg::Buffer(&gpu_scene.env_header),
                    MetalArg::Buffer(&gpu_scene.env_pixels),
                    MetalArg::Buffer(&gpu_scene.env_row_cdf),
                    MetalArg::Buffer(&gpu_scene.env_cond_cdf),
                    MetalArg::Buffer(&fp_buf),
                    MetalArg::Buffer(&out_buf),
                    MetalArg::Buffer(&rr_diff_a),
                    MetalArg::Buffer(&rr_spec_a),
                    MetalArg::Buffer(&rr_diff_alb),
                    MetalArg::Buffer(&rr_spec_alb),
                    MetalArg::Buffer(&rr_wpos),
                    MetalArg::Buffer(&rr_emit),
                ];

                let dump_aov_dir = std::env::var("JOLTEON_DUMP_AOV")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .map(std::path::PathBuf::from);

                let dump_raw_aovs = |dir: &std::path::Path| -> Result<(), String> {
                    std::fs::create_dir_all(dir)
                        .map_err(|e| format!("create dump dir '{}': {e}", dir.display()))?;
                    let write_buf = |name: &str, buf: &MetalBuffer, bytes: usize| -> Result<(), String> {
                        std::fs::write(dir.join(name), buf.as_slice::<u8>(bytes))
                            .map_err(|e| format!("write {name}: {e}"))
                    };
                    write_buf("pixel_out.f32", &out_buf, n * std::mem::size_of::<GpuPixelOut>())?;
                    write_buf("rr_diff.f16", &rr_diff_a, n * 8)?;
                    write_buf("rr_spec.f16", &rr_spec_a, n * 8)?;
                    write_buf("rr_diff_alb.f16", &rr_diff_alb, n * 8)?;
                    write_buf("rr_spec_alb.f16", &rr_spec_alb, n * 8)?;
                    write_buf("rr_wpos.f32", &rr_wpos, n * 16)?;
                    write_buf("rr_emit.f16", &rr_emit, n * 8)?;
                    let meta = format!(
                        "{{\"width\":{},\"height\":{},\"spp\":{},\"seed\":{},\"exposure_ev\":{},\"max_bounces\":{},\"denoise\":\"{:?}\"}}\n",
                        cfg.width, cfg.height, cfg.spp, cfg.seed, cfg.exposure_ev, cfg.max_bounces, cfg.denoise
                    );
                    std::fs::write(dir.join("meta.json"), meta)
                        .map_err(|e| format!("write meta.json: {e}"))?;
                    Ok(())
                };

                if cfg.denoise != DenoiseMode::Off {
                    // Run Path Trace + full 7-pass MetalRR v6 (SHaRC + 1,416 B KPCN 1->2->4 + Specular 1->2 + Remod)
                    let np1 = ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                        dims: [cfg.width, cfg.height, cfg.width, cfg.height],
                        jit_flags: [0.0, 0.0, 1.0, 1.0], // reset=1 for single-still-frame (avoids concurrent SHaRC race)
                    }])?;
                    let np2 = ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                        dims: [cfg.width, cfg.height, cfg.width, cfg.height],
                        jit_flags: [0.0, 0.0, 0.0, 2.0],
                    }])?;
                    let np4 = ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                        dims: [cfg.width, cfg.height, cfg.width, cfg.height],
                        jit_flags: [0.0, 0.0, 0.0, 4.0],
                    }])?;

                    let pre_args: [MetalArg<'_>; 8] = [
                        MetalArg::Buffer(&np1),
                        MetalArg::Buffer(&sharc_buf),
                        MetalArg::Buffer(&out_buf),
                        MetalArg::Buffer(&rr_diff_a),
                        MetalArg::Buffer(&rr_spec_a),
                        MetalArg::Buffer(&rr_wpos),
                        MetalArg::Buffer(&rr_diff_b),
                        MetalArg::Buffer(&rr_spec_b),
                    ];
                    let d1_args: [MetalArg<'_>; 5] = [
                        MetalArg::Buffer(&np1),
                        MetalArg::Buffer(&ctx.rr_weights),
                        MetalArg::Buffer(&out_buf),
                        MetalArg::Buffer(&rr_diff_b),
                        MetalArg::Buffer(&rr_diff_a),
                    ];
                    let d2_args: [MetalArg<'_>; 5] = [
                        MetalArg::Buffer(&np2),
                        MetalArg::Buffer(&ctx.rr_weights),
                        MetalArg::Buffer(&out_buf),
                        MetalArg::Buffer(&rr_diff_a),
                        MetalArg::Buffer(&rr_diff_b),
                    ];
                    let d4_args: [MetalArg<'_>; 5] = [
                        MetalArg::Buffer(&np4),
                        MetalArg::Buffer(&ctx.rr_weights),
                        MetalArg::Buffer(&out_buf),
                        MetalArg::Buffer(&rr_diff_b),
                        MetalArg::Buffer(&rr_diff_a),
                    ];
                    let s1_args: [MetalArg<'_>; 5] = [
                        MetalArg::Buffer(&np1),
                        MetalArg::Buffer(&ctx.rr_weights),
                        MetalArg::Buffer(&out_buf),
                        MetalArg::Buffer(&rr_spec_b),
                        MetalArg::Buffer(&rr_spec_a),
                    ];
                    let s2_args: [MetalArg<'_>; 5] = [
                        MetalArg::Buffer(&np2),
                        MetalArg::Buffer(&ctx.rr_weights),
                        MetalArg::Buffer(&out_buf),
                        MetalArg::Buffer(&rr_spec_a),
                        MetalArg::Buffer(&rr_spec_b),
                    ];
                    let rem_args: [MetalArg<'_>; 7] = [
                        MetalArg::Buffer(&np1),
                        MetalArg::Buffer(&rr_diff_a),
                        MetalArg::Buffer(&rr_spec_b),
                        MetalArg::Buffer(&rr_diff_alb),
                        MetalArg::Buffer(&rr_spec_alb),
                        MetalArg::Buffer(&rr_emit),
                        MetalArg::Buffer(&out_buf),
                    ];
                    let fast_rem_args: [MetalArg<'_>; 7] = [
                        MetalArg::Buffer(&np1),
                        MetalArg::Buffer(&rr_diff_a),
                        MetalArg::Buffer(&rr_spec_a),
                        MetalArg::Buffer(&rr_diff_alb),
                        MetalArg::Buffer(&rr_spec_alb),
                        MetalArg::Buffer(&rr_emit),
                        MetalArg::Buffer(&out_buf),
                    ];

                    if let Some(ref dir) = dump_aov_dir {
                        // Split dispatch only when dumping pre-denoise AOVs for Colab autoresearch training
                        ctx.queue.dispatch_2d_args_sync(&ctx.pso_pathtrace, &pt_args, w, h)?;
                        dump_raw_aovs(dir)?;
                        if cfg.denoise == DenoiseMode::Fast3x3 {
                            ctx.queue.dispatch_2d_chain_sync(&[
                                (&ctx.pso_rr_sharc_pre, &pre_args, w, h),
                                (&ctx.pso_rr_kpcn_diffuse, &d1_args, w, h),
                                (&ctx.pso_rr_spec_filter, &s1_args, w, h),
                                (&ctx.pso_rr_remod, &fast_rem_args, w, h),
                            ])?;
                        } else {
                            ctx.queue.dispatch_2d_chain_sync(&[
                                (&ctx.pso_rr_sharc_pre, &pre_args, w, h),
                                (&ctx.pso_rr_kpcn_diffuse, &d1_args, w, h),
                                (&ctx.pso_rr_kpcn_diffuse, &d2_args, w, h),
                                (&ctx.pso_rr_kpcn_diffuse, &d4_args, w, h),
                                (&ctx.pso_rr_spec_filter, &s1_args, w, h),
                                (&ctx.pso_rr_spec_filter, &s2_args, w, h),
                                (&ctx.pso_rr_remod, &rem_args, w, h),
                            ])?;
                        }
                        std::fs::write(
                            dir.join("gpu_denoised_pixel_out.f32"),
                            out_buf.as_slice::<u8>(n * std::mem::size_of::<GpuPixelOut>()),
                        )
                        .map_err(|e| format!("write gpu_denoised_pixel_out.f32: {e}"))?;
                    } else if cfg.denoise == DenoiseMode::Fast3x3 {
                        ctx.queue.dispatch_2d_chain_sync(&[
                            (&ctx.pso_pathtrace, &pt_args, w, h),
                            (&ctx.pso_rr_sharc_pre, &pre_args, w, h),
                            (&ctx.pso_rr_kpcn_diffuse, &d1_args, w, h),
                            (&ctx.pso_rr_spec_filter, &s1_args, w, h),
                            (&ctx.pso_rr_remod, &fast_rem_args, w, h),
                        ])?;
                    } else {
                        ctx.queue.dispatch_2d_chain_sync(&[
                            (&ctx.pso_pathtrace, &pt_args, w, h),
                            (&ctx.pso_rr_sharc_pre, &pre_args, w, h),
                            (&ctx.pso_rr_kpcn_diffuse, &d1_args, w, h),
                            (&ctx.pso_rr_kpcn_diffuse, &d2_args, w, h),
                            (&ctx.pso_rr_kpcn_diffuse, &d4_args, w, h),
                            (&ctx.pso_rr_spec_filter, &s1_args, w, h),
                            (&ctx.pso_rr_spec_filter, &s2_args, w, h),
                            (&ctx.pso_rr_remod, &rem_args, w, h),
                        ])?;
                    }
                    gpu_rr_applied = true;
                } else {
                    ctx.queue.dispatch_2d_args_sync(&ctx.pso_pathtrace, &pt_args, w, h)?;
                    if let Some(ref dir) = dump_aov_dir {
                        dump_raw_aovs(dir)?;
                    }
                }

                let mut rb = RenderBuffers::new(cfg.width, cfg.height, scene.lights.len());
                unpack_gpu_pixels(out_buf.as_slice::<GpuPixelOut>(n), &mut rb, cfg.width, cfg.height, scene.lights.len());
                rb
            }
            RenderEngineKind::Realtime | RenderEngineKind::Fast => {
                let scale = if cfg.engine == RenderEngineKind::Realtime {
                    cfg.rt_render_scale.clamp(0.5, 1.0)
                } else {
                    1.0
                };
                let rw = ((((cfg.width as f32 * scale + 0.5) as u32) + 1) & !1).max(32);
                let rh = ((((cfg.height as f32 * scale + 0.5) as u32) + 1) & !1).max(32);
                let mut rt_cfg = *cfg;
                rt_cfg.width = rw;
                rt_cfg.height = rh;

                let frames = if cfg.engine == RenderEngineKind::Fast {
                    cfg.taa_frames.max(4)
                } else {
                    cfg.taa_frames.max(1)
                };
                let n = (rw * rh) as usize;
                let out_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<GpuPixelOut>())?;
                let history_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 4]>())?;
                let mv_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 2]>())?;
                let mut fp_buf = ctx.device.new_buffer_empty(std::mem::size_of::<GpuFrameParams>())?;

                let use_metal_sr = cfg.engine == RenderEngineKind::Realtime && (rw != cfg.width || rh != cfg.height);
                if use_metal_sr {
                    let mut sess = GpuRealtimeSession::new_with_out(ctx, rw, rh, cfg.width, cfg.height)?;
                    for f in 0..frames {
                        let jit = if frames > 1 {
                            let phase = (f % 16) + 1;
                            (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5)
                        } else {
                            (0.0, 0.0)
                        };
                        let fp = build_frame_params(
                            &scene.camera, &rt_cfg, gpu_scene.root_node, gpu_scene.num_lights,
                            gpu_scene.has_transmissive, gpu_scene.has_alpha_mask, f, jit, Some(&scene.camera), 0.0, true,
                        );
                        sess.fp_buf.as_mut_slice::<GpuFrameParams>(1)[0] = fp;
                        sess.np_buf.as_mut_slice::<GpuNeuralParams>(1)[0] = GpuNeuralParams {
                            dims: [rw, rh, cfg.width, cfg.height],
                            jit_flags: [jit.0, jit.1, if f == 0 { 1.0 } else { 0.0 }, 0.0],
                        };
                        let (prev_h, curr_h) = if sess.ping_pong {
                            (&sess.sr_hist_b, &sess.sr_hist_a)
                        } else {
                            (&sess.sr_hist_a, &sess.sr_hist_b)
                        };
                        let rt_args: [MetalArg<'_>; 12] = [
                            MetalArg::Accel(&gpu_scene.accel),
                            MetalArg::Buffer(&gpu_scene.tri_shades),
                            MetalArg::Buffer(&gpu_scene.materials),
                            MetalArg::Buffer(&gpu_scene.tex_descs),
                            MetalArg::Buffer(&gpu_scene.tex_pixels),
                            MetalArg::Buffer(&gpu_scene.lights),
                            MetalArg::Buffer(&gpu_scene.env_header),
                            MetalArg::Buffer(&gpu_scene.env_pixels),
                            MetalArg::Buffer(&sess.fp_buf),
                            MetalArg::Buffer(&sess.out_buf),
                            MetalArg::Buffer(&sess.history_buf),
                            MetalArg::Buffer(&sess.mv_buf),
                        ];
                        let sr1_args: [MetalArg<'_>; 10] = [
                            MetalArg::Buffer(&sess.np_buf),
                            MetalArg::Buffer(&ctx.sr_weights),
                            MetalArg::Buffer(&sess.out_buf),
                            MetalArg::Buffer(&sess.mv_buf),
                            MetalArg::Buffer(prev_h),
                            MetalArg::Buffer(&sess.prev_nd_buf),
                            MetalArg::Buffer(&sess.sr_ctrl0),
                            MetalArg::Buffer(&sess.sr_ctrl1),
                            MetalArg::Buffer(&sess.sr_ycc_m1),
                            MetalArg::Buffer(&sess.sr_ycc_sig),
                        ];
                        let sr2_args: [MetalArg<'_>; 10] = [
                            MetalArg::Buffer(&sess.np_buf),
                            MetalArg::Buffer(&sess.out_buf),
                            MetalArg::Buffer(&sess.mv_buf),
                            MetalArg::Buffer(&sess.sr_ctrl0),
                            MetalArg::Buffer(&sess.sr_ctrl1),
                            MetalArg::Buffer(&sess.sr_ycc_m1),
                            MetalArg::Buffer(&sess.sr_ycc_sig),
                            MetalArg::Buffer(prev_h),
                            MetalArg::Buffer(&sess.prev_nd_buf),
                            MetalArg::Buffer(curr_h),
                        ];
                        let cp_args: [MetalArg<'_>; 3] = [
                            MetalArg::Buffer(&sess.np_buf),
                            MetalArg::Buffer(&sess.out_buf),
                            MetalArg::Buffer(&sess.prev_nd_buf),
                        ];
                        ctx.queue.dispatch_2d_chain_sync(&[
                            (&ctx.pso_realtime, &rt_args, rw as usize, rh as usize),
                            (&ctx.pso_sr_analysis, &sr1_args, rw as usize, rh as usize),
                            (&ctx.pso_sr_resolve, &sr2_args, cfg.width as usize, cfg.height as usize),
                            (&ctx.pso_copy_prev_nd, &cp_args, rw as usize, rh as usize),
                        ])?;
                        sess.ping_pong = !sess.ping_pong;
                    }
                    // Unpack low-res AOVs for audit, and overwrite beauty with MetalSR output!
                    let mut rb = RenderBuffers::new(rw, rh, scene.lights.len());
                    unpack_gpu_pixels(sess.out_buf.as_slice::<GpuPixelOut>(n), &mut rb, rw, rh, scene.lights.len());
                    // Also resolve full-res SR RGBA8 directly via GPU MetalSR tonemap!
                    let final_h = if sess.ping_pong { &sess.sr_hist_b } else { &sess.sr_hist_a };
                    sess.pp_buf.as_mut_slice::<GpuPostParams>(1)[0] = GpuPostParams {
                        dims: [rw, rh, cfg.width, cfg.height],
                        tone_opts: [
                            2.0f32.powf(cfg.exposure_ev),
                            cfg.rt_sharpen,
                            if cfg.transparent_bg { 1.0 } else { 0.0 },
                            tonemap_to_u32(cfg.tonemap),
                        ],
                    };
                    ctx.queue.dispatch_2d_args_sync(
                        &ctx.pso_tonemap_cas_sr,
                        &[
                            MetalArg::Buffer(final_h),
                            MetalArg::Buffer(&sess.pp_buf),
                            MetalArg::Buffer(&sess.rgba8_buf),
                        ],
                        cfg.width as usize,
                        cfg.height as usize,
                    )?;
                    let sr_rgba8 = sess.rgba8_buf.as_slice::<u8>((cfg.width * cfg.height * 4) as usize).to_vec();
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let mut audit_cfg = *cfg;
                    audit_cfg.width = rw;
                    audit_cfg.height = rh;
                    let audit_rgba = postfx::resolve_to_rgba8(&rb, cfg.tonemap, cfg.exposure_ev, cfg.auto_exposure, cfg.transparent_bg);
                    let audit = oracle::audit_render(scene, &bvh, &rb, &audit_rgba, &audit_cfg, elapsed_ms);
                    let mut summary = audit.format_summary(scene, cfg);
                    let metal_tag = format!(" metal({}+sr):", ctx.device_name());
                    summary = summary.replacen(" cpu:", &metal_tag, 1);
                    return Ok(RenderOutput { buffers: rb, rgba8: sr_rgba8, audit, summary });
                }

                for f in 0..frames {
                    let jit = if frames > 1 {
                        let phase = (f % 16) + 1;
                        (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5)
                    } else {
                        (0.0, 0.0)
                    };
                    let taa_alpha = if f == 0 { 0.0 } else { 1.0 / (f + 1) as f32 };
                    let fp = build_frame_params(
                        &scene.camera,
                        &rt_cfg,
                        gpu_scene.root_node,
                        gpu_scene.num_lights,
                        gpu_scene.has_transmissive,
                        gpu_scene.has_alpha_mask,
                        f,
                        jit,
                        Some(&scene.camera),
                        taa_alpha,
                        true,
                    );
                    fp_buf.as_mut_slice::<GpuFrameParams>(1)[0] = fp;
                    let args: [MetalArg<'_>; 12] = [
                        MetalArg::Accel(&gpu_scene.accel),
                        MetalArg::Buffer(&gpu_scene.tri_shades),
                        MetalArg::Buffer(&gpu_scene.materials),
                        MetalArg::Buffer(&gpu_scene.tex_descs),
                        MetalArg::Buffer(&gpu_scene.tex_pixels),
                        MetalArg::Buffer(&gpu_scene.lights),
                        MetalArg::Buffer(&gpu_scene.env_header),
                        MetalArg::Buffer(&gpu_scene.env_pixels),
                        MetalArg::Buffer(&fp_buf),
                        MetalArg::Buffer(&out_buf),
                        MetalArg::Buffer(&history_buf),
                        MetalArg::Buffer(&mv_buf),
                    ];
                    ctx.queue.dispatch_2d_args_sync(
                        &ctx.pso_realtime,
                        &args,
                        rw as usize,
                        rh as usize,
                    )?;
                }
                let mut rb = RenderBuffers::new(rw, rh, scene.lights.len());
                unpack_gpu_pixels(out_buf.as_slice::<GpuPixelOut>(n), &mut rb, rw, rh, scene.lights.len());
                let _ = &mut gpu_sr_applied;
                rb
            }
        };

        if cfg.engine == RenderEngineKind::Path && !gpu_rr_applied {
            postfx::denoise_atrous(&mut buffers, cfg.denoise);
        }
        if cfg.bloom_strength > 1e-4 && cfg.engine != RenderEngineKind::Realtime {
            postfx::apply_dual_kawase_bloom(
                &mut buffers.beauty,
                buffers.width as usize,
                buffers.height as usize,
                cfg.bloom_strength,
            );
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

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut audit_cfg = *cfg;
        let audit_rgba = if buffers.width != cfg.width || buffers.height != cfg.height {
            audit_cfg.width = buffers.width;
            audit_cfg.height = buffers.height;
            postfx::resolve_to_rgba8(&buffers, cfg.tonemap, cfg.exposure_ev, cfg.auto_exposure, cfg.transparent_bg)
        } else {
            rgba8.clone()
        };
        let audit = oracle::audit_render(scene, &bvh, &buffers, &audit_rgba, &audit_cfg, elapsed_ms);
        let mut summary = audit.format_summary(scene, cfg);
        let suffix = if gpu_rr_applied { "+rr" } else { "" };
        let metal_tag = format!(" metal({}{suffix}):", ctx.device_name());
        summary = summary.replacen(" cpu:", &metal_tag, 1);

        Ok(RenderOutput { buffers, rgba8, audit, summary })
    }

    /// Single zero-reupload Real-Time GPU frame step (100% GPU: Metal 3 HW-BVH + optional `MetalSR` v6 + AgX + CAS in 1 command buffer!).
    pub fn render_realtime_step_gpu(
        ctx: &GpuContext,
        gpu_scene: &GpuUploadedScene,
        scene: &Scene,
        cfg: &RenderConfig,
        session: &mut GpuRealtimeSession,
    ) -> Result<Vec<u8>, String> {
        if scene.materials.iter().any(|m| m.textures.channels != [0; 5]) {
            return Err("multiple texture coordinate sets require the CPU backend".into());
        }
        let scale = cfg.rt_render_scale.clamp(0.5, 1.0);
        let rw = ((((cfg.width as f32 * scale + 0.5) as u32) + 1) & !1).max(32);
        let rh = ((((cfg.height as f32 * scale + 0.5) as u32) + 1) & !1).max(32);
        let ow = cfg.width;
        let oh = cfg.height;
        session.ensure_size(ctx, rw, rh, ow, oh)?;

        let mut rt_cfg = *cfg;
        rt_cfg.width = rw;
        rt_cfg.height = rh;

        let use_metal_sr = rw != ow || rh != oh || cfg.taa_frames > 1;
        let is_still = session.prev_cam.as_ref().map(|pc| cameras_match(pc, &scene.camera)).unwrap_or(false);
        let jit = if use_metal_sr {
            let phase = (session.frame_idx % 16) + 1;
            (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5)
        } else {
            (0.0, 0.0)
        };
        let taa_alpha = if !use_metal_sr && is_still && session.frame_idx > 0 { 0.12 } else { 0.0 };
        let fp = build_frame_params(
            &scene.camera,
            &rt_cfg,
            gpu_scene.root_node,
            gpu_scene.num_lights,
            gpu_scene.has_transmissive,
            gpu_scene.has_alpha_mask,
            session.frame_idx,
            jit,
            session.prev_cam.as_ref(),
            taa_alpha,
            is_still,
        );
        session.fp_buf.as_mut_slice::<GpuFrameParams>(1)[0] = fp;

        let pp = GpuPostParams {
            dims: [rw, rh, ow, oh],
            tone_opts: [
                2.0f32.powf(cfg.exposure_ev),
                cfg.rt_sharpen,
                if cfg.transparent_bg { 1.0 } else { 0.0 },
                tonemap_to_u32(cfg.tonemap),
            ],
        };
        session.pp_buf.as_mut_slice::<GpuPostParams>(1)[0] = pp;

        let args1: [MetalArg<'_>; 12] = [
            MetalArg::Accel(&gpu_scene.accel),
            MetalArg::Buffer(&gpu_scene.tri_shades),
            MetalArg::Buffer(&gpu_scene.materials),
            MetalArg::Buffer(&gpu_scene.tex_descs),
            MetalArg::Buffer(&gpu_scene.tex_pixels),
            MetalArg::Buffer(&gpu_scene.lights),
            MetalArg::Buffer(&gpu_scene.env_header),
            MetalArg::Buffer(&gpu_scene.env_pixels),
            MetalArg::Buffer(&session.fp_buf),
            MetalArg::Buffer(&session.out_buf),
            MetalArg::Buffer(&session.history_buf),
            MetalArg::Buffer(&session.mv_buf),
        ];

        if use_metal_sr {
            session.np_buf.as_mut_slice::<GpuNeuralParams>(1)[0] = GpuNeuralParams {
                dims: [rw, rh, ow, oh],
                jit_flags: [jit.0, jit.1, if session.frame_idx == 0 { 1.0 } else { 0.0 }, 0.0],
            };
            let (prev_h, curr_h) = if session.ping_pong {
                (&session.sr_hist_b, &session.sr_hist_a)
            } else {
                (&session.sr_hist_a, &session.sr_hist_b)
            };
            let sr1: [MetalArg<'_>; 10] = [
                MetalArg::Buffer(&session.np_buf),
                MetalArg::Buffer(&ctx.sr_weights),
                MetalArg::Buffer(&session.out_buf),
                MetalArg::Buffer(&session.mv_buf),
                MetalArg::Buffer(prev_h),
                MetalArg::Buffer(&session.prev_nd_buf),
                MetalArg::Buffer(&session.sr_ctrl0),
                MetalArg::Buffer(&session.sr_ctrl1),
                MetalArg::Buffer(&session.sr_ycc_m1),
                MetalArg::Buffer(&session.sr_ycc_sig),
            ];
            let sr2: [MetalArg<'_>; 10] = [
                MetalArg::Buffer(&session.np_buf),
                MetalArg::Buffer(&session.out_buf),
                MetalArg::Buffer(&session.mv_buf),
                MetalArg::Buffer(&session.sr_ctrl0),
                MetalArg::Buffer(&session.sr_ctrl1),
                MetalArg::Buffer(&session.sr_ycc_m1),
                MetalArg::Buffer(&session.sr_ycc_sig),
                MetalArg::Buffer(prev_h),
                MetalArg::Buffer(&session.prev_nd_buf),
                MetalArg::Buffer(curr_h),
            ];
            let cp: [MetalArg<'_>; 3] = [
                MetalArg::Buffer(&session.np_buf),
                MetalArg::Buffer(&session.out_buf),
                MetalArg::Buffer(&session.prev_nd_buf),
            ];
            let tm: [MetalArg<'_>; 3] = [
                MetalArg::Buffer(curr_h),
                MetalArg::Buffer(&session.pp_buf),
                MetalArg::Buffer(&session.rgba8_buf),
            ];
            ctx.queue.dispatch_2d_chain_sync(&[
                (&ctx.pso_realtime, &args1, rw as usize, rh as usize),
                (&ctx.pso_sr_analysis, &sr1, rw as usize, rh as usize),
                (&ctx.pso_sr_resolve, &sr2, ow as usize, oh as usize),
                (&ctx.pso_copy_prev_nd, &cp, rw as usize, rh as usize),
                (&ctx.pso_tonemap_cas_sr, &tm, ow as usize, oh as usize),
            ])?;
            session.ping_pong = !session.ping_pong;
        } else {
            let args2: [MetalArg<'_>; 3] = [
                MetalArg::Buffer(&session.out_buf),
                MetalArg::Buffer(&session.pp_buf),
                MetalArg::Buffer(&session.rgba8_buf),
            ];
            ctx.queue.dispatch_2d_chain_sync(&[
                (&ctx.pso_realtime, &args1, rw as usize, rh as usize),
                (&ctx.pso_tonemap_cas, &args2, ow as usize, oh as usize),
            ])?;
        }

        let rgba8 = session.rgba8_buf.as_slice::<u8>((ow * oh * 4) as usize).to_vec();
        session.prev_cam = Some(scene.camera.clone());
        session.frame_idx = session.frame_idx.wrapping_add(1);
        Ok(rgba8)
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use jolteon_bvh::SceneBvh;
    use jolteon_cpu::env::BakedEnv;
    use jolteon_cpu::RenderOutput;
    use jolteon_ir::{RenderConfig, Scene};

    pub struct GpuContext;
    impl GpuContext {
        pub fn new() -> Result<Self, String> {
            Err("Metal GPU backend requires macOS (falling back to Tier 1 CPU)".into())
        }
        pub fn new_with_weights(_sr: Option<&[u8]>, _rr: Option<&[u8]>) -> Result<Self, String> {
            Err("Metal GPU backend requires macOS (falling back to Tier 1 CPU)".into())
        }
        pub fn device_name(&self) -> &str { "none" }
    }

    pub struct GpuUploadedScene;
    impl GpuUploadedScene {
        pub fn upload(_ctx: &GpuContext, _scene: &Scene, _bvh: &SceneBvh, _env: &BakedEnv) -> Result<Self, String> {
            Err("Metal GPU backend requires macOS".into())
        }
    }

    pub struct GpuRealtimeSession;
    impl GpuRealtimeSession {
        pub fn new(_ctx: &GpuContext, _w: u32, _h: u32, _nl: usize) -> Result<Self, String> {
            Err("Metal GPU backend requires macOS".into())
        }
    }

    pub fn render_scene_gpu(_ctx: &GpuContext, _scene: &Scene, _cfg: &RenderConfig) -> Result<RenderOutput, String> {
        Err("Metal GPU backend requires macOS".into())
    }

    pub fn render_realtime_step_gpu(
        _ctx: &GpuContext,
        _gpu_scene: &GpuUploadedScene,
        _scene: &Scene,
        _cfg: &RenderConfig,
        _session: &mut GpuRealtimeSession,
    ) -> Result<Vec<u8>, String> {
        Err("Metal GPU backend requires macOS".into())
    }
}

pub use imp::{
    render_realtime_step_gpu, render_scene_gpu, GpuContext, GpuRealtimeSession, GpuUploadedScene,
};

#[cfg(test)]
mod tests {
    use super::*;
    use jolteon_bvh::{Bvh4Node, SceneBvh, Tri4SoA};
    use jolteon_cpu::env::BakedEnv;
    use jolteon_cpu::fixtures::{make_sphere, make_studio_cyclorama};
    use jolteon_ir::{kelvin_to_rgb, Light, Material, OpenPbrParams, RenderConfig, RenderEngineKind, Scene, SceneObject, Vec3};

    fn make_test_scene() -> Scene {
        let mut scene = Scene::default();
        let mat_cyc = scene.materials.len() as u32;
        let mut p_cyc = OpenPbrParams::default();
        p_cyc.base_color = [0.22, 0.23, 0.25];
        p_cyc.specular_roughness = 0.85;
        scene.materials.push(Material::from_pbr("cyc", p_cyc));

        let mat_gold = scene.materials.len() as u32;
        let mut p_gold = OpenPbrParams::default();
        p_gold.base_color = [0.95, 0.72, 0.25];
        p_gold.base_metalness = 1.0;
        p_gold.specular_roughness = 0.22;
        scene.materials.push(Material::from_pbr("gold", p_gold));

        let m_cyc = scene.add_mesh(make_studio_cyclorama("cyc", 16.0));
        let mut cyc = SceneObject::new(1, "cyc", m_cyc);
        cyc.material_override = Some(mat_cyc);
        cyc.is_hero = false;
        scene.objects.push(cyc);

        let m_sph = scene.add_mesh(make_sphere("hero_sphere", 0.6, 24, 16));
        let mut sph = SceneObject::new(2, "hero_sphere", m_sph);
        sph.material_override = Some(mat_gold);
        scene.objects.push(sph);

        let b = scene.hero_bounds(false, 0);
        scene.camera.frame_aabb(b, 0.72, 32.0, 22.0, 1.0);
        scene.lights.push(Light::area_rect(
            "key", Vec3::new(2.5, -2.0, 3.0), Vec3::new(0.0, 0.0, 0.6), 1.8, 1.4, kelvin_to_rgb(5600.0), 120.0,
        ));
        scene
    }

    #[test]
    fn gpu_struct_layouts_match_metal() {
        assert_eq!(std::mem::size_of::<Bvh4Node>(), 128);
        assert_eq!(std::mem::size_of::<Tri4SoA>(), 160);
        assert_eq!(std::mem::size_of::<upload::GpuTriShade>(), 128);
        assert_eq!(std::mem::size_of::<upload::GpuMaterial>(), 144);
        assert_eq!(std::mem::size_of::<upload::GpuTexDesc>(), 16);
        assert_eq!(std::mem::size_of::<upload::GpuLight>(), 80);
        assert_eq!(std::mem::size_of::<upload::GpuEnvHeader>(), 192);
        assert_eq!(std::mem::size_of::<upload::GpuFrameParams>(), 192);
        assert_eq!(std::mem::size_of::<upload::GpuNeuralParams>(), 32);
        assert_eq!(std::mem::size_of::<upload::GpuPostParams>(), 32);
        assert_eq!(std::mem::size_of::<upload::GpuPixelOut>(), 64);
    }

    #[test]
    fn gpu_scene_packing_and_optional_metal_smoke() {
        let scene = make_test_scene();
        let bvh = SceneBvh::build(&scene, false, 0);
        let env = BakedEnv::build(&scene.env);
        let packed = upload::pack_scene_for_gpu(&scene, &bvh, &env);
        assert_eq!(packed.tri_shades.len(), bvh.tris.len());
        assert_eq!(packed.materials.len(), scene.materials.len());
        assert!(!packed.env_pixels.is_empty());

        // If JOLTEON_REQUIRE_GPU=1 is set (host GPU gate), Metal MUST be available (never silently skip!).
        let require_gpu = std::env::var("JOLTEON_REQUIRE_GPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(e) => {
                if require_gpu {
                    panic!("JOLTEON_REQUIRE_GPU=1 set, but Metal GpuContext::new() failed: {e}");
                }
                return;
            }
        };

        let mut cfg = RenderConfig::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.engine = RenderEngineKind::Realtime;
        let rt_out = render_scene_gpu(&ctx, &scene, &cfg).expect("Metal RT render");
        assert!(rt_out.audit.strict_pass, "Metal RT strict failed: {:?}", rt_out.audit.failures);

        cfg.engine = RenderEngineKind::Path;
        cfg.spp = 16;
        let pt_out = render_scene_gpu(&ctx, &scene, &cfg).expect("Metal PT render");
        assert!(pt_out.audit.strict_pass, "Metal PT strict failed: {:?}", pt_out.audit.failures);

        // CPU <-> Metal GPU pixel parity measurement (mean sRGB L1)
        let cpu_pt = jolteon_cpu::render_scene(&scene, &cfg);
        let mut l1_sum = 0.0f64;
        let px_n = (cfg.width * cfg.height) as usize;
        for i in 0..px_n {
            for c in 0..3 {
                let a = pt_out.rgba8[i * 4 + c] as f64 / 255.0;
                let b = cpu_pt.rgba8[i * 4 + c] as f64 / 255.0;
                l1_sum += (a - b).abs();
            }
        }
        let mean_l1 = l1_sum / (px_n * 3) as f64;
        eprintln!("CPU <-> Metal PT parity (128x128, 16spp): mean_L1={mean_l1:.4}");
        assert!(
            mean_l1 < 0.12,
            "CPU vs Metal PT diverged severely: mean_L1={mean_l1:.4}"
        );
    }
}
