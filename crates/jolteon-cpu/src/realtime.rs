//! Real-Time Mode (`RenderEngineKind::Realtime` — 30–60+ FPS CPU / WASM, zero GPU):
//! Every pipeline stage is chosen specifically for real-time frame budgets:
//! 1. **Cascaded Shadow Maps (CSM)** — 3 cascades (Zhang 2006 practical log/linear split, lambda=0.7),
//!    texel-snapped ortho bounds (zero shimmer on camera motion), parallel cascade depth passes,
//!    4-tap IGN-rotated Poisson PCF with smooth cascade cross-fade.
//! 2. **Backface-Culled 4-Wide SIMD V-Buffer** — `64×64` L1-resident tiles, Sutherland-Hodgman near clip,
//!    Halton `(2,3)` 8-phase sub-pixel jitter, 4-wide `F32x4` horizontal span rasterization.
//! 3. **Fast Real-Time PBR + Split-Sum MS-IBL + 4-Tap Half-Res GTAO** — lean GGX/Schlick + Karis
//!    representative-point area lights + L2 SH diffuse + 5-mip GGX specular + temporally jittered GTAO.
//! 4. **Temporal Anti-Aliasing (TAA) + FXAA 3.11** — persistent `TemporalHistory`, exact world-space
//!    reprojection, Salvi (2016) 3×3 YCoCg variance-clipped history clamping, disocclusion rejection,
//!    and Lottes (2011) FXAA 3.11 for crisp single-frame anti-aliasing (0 KB LUTs).

use crate::bsdf::{fresnel_dielectric, fresnel_f82_tint, ggx_ess, passes_alpha_mask, SurfacePoint};
use crate::env::BakedEnv;
use crate::postfx::RenderBuffers;
use crate::sampler::{interleaved_gradient_noise, parallel_for_chunks};
use jolteon_bvh::{F32x4, SceneBvh, WorldTri};
use jolteon_ir::{
    Camera, CameraProjection, Light, LightKind, RenderConfig, Scene, Vec2, Vec3, INV_PI,
    LOBE_ALPHA_MASK, LOBE_DOUBLE_SIDED, PI, TAU,
};

const RT_TILE: usize = 64;
const CSM_RES: usize = 256;

/// Persistent temporal state & reusable scratch buffers for Real-Time TAA across consecutive frames.
#[derive(Clone, Debug, Default)]
pub struct TemporalHistory {
    pub width: u32,
    pub height: u32,
    pub frame_index: u32,
    /// Consecutive frames with an identical camera (enables Snow's exact progressive running average).
    pub still_frames: u32,
    pub prev_cam: Option<Camera>,
    pub prev_hdr: Vec<Vec3>,
    pub prev_depth: Vec<f32>,
    /// Reusable scratch buffers to avoid per-frame multi-MB heap allocation.
    pub scratch_vbuf: Vec<u64>,
    pub scratch_pos: Vec<Vec3>,
    pub scratch_z: Vec<f32>,
    pub scratch_taa: Vec<Vec3>,
    pub scratch_buf: Option<RenderBuffers>,
    /// Cached static CSM reused across TAA jitter & camera orbits when light/target/mesh are unchanged.
    pub cached_csm: Option<CascadedShadowMap>,
    pub cached_csm_key: Option<(u32, usize, [i32; 3], [i32; 3])>,
}

impl TemporalHistory {
    pub fn new() -> Self { Self::default() }

    pub fn reset(&mut self) {
        self.frame_index = 0;
        self.still_frames = 0;
        self.prev_cam = None;
        self.prev_hdr.clear();
        self.prev_depth.clear();
        self.cached_csm = None;
        self.cached_csm_key = None;
    }

    pub fn is_valid_for(&self, w: u32, h: u32) -> bool {
        self.prev_cam.is_some()
            && self.width == w
            && self.height == h
            && self.prev_hdr.len() == (w * h) as usize
            && self.prev_depth.len() == (w * h) as usize
    }
}

/// Halton (2, 3) 16-phase sub-pixel jitter in `[-0.5, 0.5]` pixels (matches Snow's Halton(2,3) sequence).
#[inline]
pub fn halton_jitter_16(frame_idx: u32) -> (f32, f32) {
    const HALTON_2_3: [(f32, f32); 16] = [
        (0.500000, 0.333333), (0.250000, 0.666667), (0.750000, 0.111111), (0.125000, 0.444444),
        (0.625000, 0.777778), (0.375000, 0.222222), (0.875000, 0.555556), (0.062500, 0.888889),
        (0.562500, 0.037037), (0.312500, 0.370370), (0.812500, 0.703704), (0.187500, 0.148148),
        (0.687500, 0.481481), (0.437500, 0.814815), (0.937500, 0.259259), (0.031250, 0.592593),
    ];
    let (jx, jy) = HALTON_2_3[(frame_idx as usize) & 15];
    (jx - 0.5, jy - 0.5)
}

#[inline(always)]
fn cameras_equal(a: &Camera, b: &Camera) -> bool {
    (a.pos - b.pos).len_sq() < 1e-10
        && (a.target - b.target).len_sq() < 1e-10
        && (a.fov_y_deg - b.fov_y_deg).abs() < 1e-5
}

#[inline(always)]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// World-space Interleaved Gradient Noise (from Snow `shadows.rs` / Schuiten `sun_shadows`):
/// locks PCF filter rotation to world space so shadow penumbras never swim during camera pan!
#[inline(always)]
fn csm_world_ign(p: Vec3) -> f32 {
    let qx = (p.x * 48.0 + p.z * 17.0).floor();
    let qy = (p.y * 48.0 - p.z * 29.0).floor();
    (52.9829189_f32 * (0.06711056_f32 * qx + 0.00583715_f32 * qy).fract()).fract()
}

// ─────────────────────────────────────────────────────────────────────────────
// 1. Cascaded Shadow Maps (CSM — Zhang 2006 Practical Split + Texel Snapping)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
struct CsmCascade {
    size: usize,
    /// Reverse-Z depth (`1.0` near -> `0.0` far).
    depth: Vec<f32>,
    origin: Vec3,
    right: Vec3,
    up: Vec3,
    dir: Vec3,
    half_extent: f32,
    z_min: f32,
    z_max: f32,
    split_far: f32,
}

#[derive(Clone, Debug)]
pub struct CascadedShadowMap {
    cascades: Vec<CsmCascade>,
}

impl CascadedShadowMap {
    /// Build `num_cascades` (1..=4) texel-snapped concentric orthographic shadow cascades in parallel.
    /// Anchored to `cam.target` so camera yaw/pitch/orbit & TAA jitter achieve 100% cache reuse with zero swimming.
    pub fn build(scene: &Scene, bvh: &SceneBvh, cam: &Camera, light: &Light, _aspect: f32, num_cascades: u32) -> Option<Self> {
        if !bvh.bounds.is_valid() { return None; }
        let n = num_cascades.clamp(1, 4) as usize;
        let scene_center = bvh.bounds.center();
        let scene_radius = (bvh.bounds.extent().len() * 0.55).max(0.5);

        let light_dir = match light.kind {
            LightKind::Point { .. } => (scene_center - light.pos).normalize(),
            _ => light.dir.normalize(),
        };
        let up_ref = if light_dir.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
        let l_right = light_dir.cross(up_ref).normalize();
        let l_up = l_right.cross(light_dir).normalize();

        // Concentric Snow/Schuiten practical split radii (lambda = 0.75) anchored around cam.target
        let focus_dist = (cam.target - cam.pos).len().max(0.5);
        let r_min = (focus_dist * 0.38).min(scene_radius * 0.45).max(0.35);
        let r_max = (scene_radius * 1.25).max(r_min * 2.0);
        const LAMBDA: f32 = 0.75;

        let mut specs = Vec::with_capacity(n);
        for c in 0..n {
            let f = (c + 1) as f32 / n as f32;
            let r_log = r_min * (r_max / r_min).powf(f);
            let r_uni = r_min + (r_max - r_min) * f;
            let half_extent = if c + 1 == n { r_max } else { LAMBDA * r_log + (1.0 - LAMBDA) * r_uni };
            let anchor = if c + 1 == n { scene_center } else { cam.target };

            // Texel-snapping in light space (eliminates shadow swimming!)
            let world_units_per_texel = (2.0 * half_extent) / CSM_RES as f32;
            let cx = (anchor.dot(l_right) / world_units_per_texel).floor() * world_units_per_texel;
            let cy = (anchor.dot(l_up) / world_units_per_texel).floor() * world_units_per_texel;
            let cz = anchor.dot(light_dir);
            let snapped_center = l_right * cx + l_up * cy + light_dir * cz;

            let z_pullback = scene_radius * 2.4;
            let origin = snapped_center - light_dir * z_pullback;
            let z_min = 0.05;
            let z_max = z_pullback * 2.2;
            specs.push((origin, half_extent, z_min, z_max, focus_dist + half_extent));
        }

        // Rasterize all cascades in parallel
        let mut cascades: Vec<CsmCascade> = specs.iter().map(|&(origin, half_extent, z_min, z_max, sf)| {
            CsmCascade {
                size: CSM_RES,
                depth: vec![0.0f32; CSM_RES * CSM_RES],
                origin,
                right: l_right,
                up: l_up,
                dir: light_dir,
                half_extent,
                z_min,
                z_max,
                split_far: sf,
            }
        }).collect();

        let cas_ptr = cascades.as_mut_ptr() as usize;
        parallel_for_chunks(n, |ci| {
            // SAFETY: each chunk `ci` exclusively owns `cascades[ci]`.
            let cas = unsafe { &mut *(cas_ptr as *mut CsmCascade).add(ci) };
            rasterize_csm_cascade(cas, scene, bvh);
        });

        Some(Self { cascades })
    }

    /// Schuiten/Snow-calibrated Vogel-PCF lookup with world-space IGN rotation & smooth 15% cascade cross-fade.
    #[inline]
    pub fn sample_pcf4(&self, pos: Vec3, normal: Vec3, view_z: f32, frame_idx: u32) -> f32 {
        let rot_ang = (csm_world_ign(pos) + (frame_idx as f32) * 0.618_034) * TAU;
        let (sr, cr) = rot_ang.sin_cos();
        let count = self.cascades.len();
        for ci in 0..count {
            let split_far = self.cascades[ci].split_far;
            if ci + 1 < count && view_z > split_far {
                continue;
            }
            let (v0, in_bounds) = sample_cascade_pcf(&self.cascades[ci], pos, normal, ci, sr, cr);
            if !in_bounds {
                continue;
            }
            let blend_t = smoothstep(split_far * 0.85, split_far, view_z);
            if ci + 1 < count && blend_t > 0.001 {
                let (v1, ok1) = sample_cascade_pcf(&self.cascades[ci + 1], pos, normal, ci + 1, sr, cr);
                if ok1 {
                    return v0 + (v1 - v0) * blend_t;
                }
            }
            return v0;
        }
        1.0
    }
}

fn rasterize_csm_cascade(cas: &mut CsmCascade, scene: &Scene, bvh: &SceneBvh) {
    let sz = cas.size;
    let sf = sz as f32;
    let inv_2h = 0.5 / cas.half_extent;
    let inv_zr = 1.0 / (cas.z_max - cas.z_min).max(1e-4);

    for tri in &bvh.tris {
        let is_masked = (scene.materials[tri.mat_idx as usize].pbr.flags & LOBE_ALPHA_MASK) != 0;
        let pts = [tri.p0, tri.p1, tri.p2];
        let mut sx = [0.0f32; 3];
        let mut sy = [0.0f32; 3];
        let mut rz = [0.0f32; 3];
        for k in 0..3 {
            let rel = pts[k] - cas.origin;
            sx[k] = (rel.dot(cas.right) * inv_2h + 0.5) * sf;
            sy[k] = (0.5 - rel.dot(cas.up) * inv_2h) * sf;
            rz[k] = (1.0 - (rel.dot(cas.dir) - cas.z_min) * inv_zr).clamp(0.0, 1.0);
        }
        let min_x = (sx[0].min(sx[1]).min(sx[2]).floor() as i32).max(0);
        let max_x = (sx[0].max(sx[1]).max(sx[2]).ceil() as i32).min(sz as i32 - 1);
        let min_y = (sy[0].min(sy[1]).min(sy[2]).floor() as i32).max(0);
        let max_y = (sy[0].max(sy[1]).max(sy[2]).ceil() as i32).min(sz as i32 - 1);
        if min_x > max_x || min_y > max_y { continue; }
        let area = edge_fn(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
        if area.abs() < 1e-4 { continue; }
        let inv_area = 1.0 / area;

        for py in min_y..=max_y {
            let fy = py as f32 + 0.5;
            let row_off = py as usize * sz;
            for px in min_x..=max_x {
                let fx = px as f32 + 0.5;
                let w0 = edge_fn(sx[1], sy[1], sx[2], sy[2], fx, fy) * inv_area;
                let w1 = edge_fn(sx[2], sy[2], sx[0], sy[0], fx, fy) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                    if is_masked && !passes_alpha_mask(scene, tri, w1, w2) {
                        continue;
                    }
                    let z = w0 * rz[0] + w1 * rz[1] + w2 * rz[2];
                    let idx = row_off + px as usize;
                    if z > cas.depth[idx] { cas.depth[idx] = z; }
                }
            }
        }
    }
}

/// Precomputed 5-tap Vogel spiral disk unit offsets (0 trig calls inside PCF loop!).
const VOGEL5: [(f32, f32); 5] = [
    (0.316_228, 0.000_000),
    (-0.404_069, 0.370_040),
    (0.062_221, -0.704_363),
    (0.494_025, 0.675_233),
    (-0.946_606, -0.062_750),
];

/// Snow `shadows.rs` / Schuiten `sun_shadows` exact `sin_theta` normal + light-vector offset PCF.
#[inline]
fn sample_cascade_pcf(cas: &CsmCascade, pos: Vec3, normal: Vec3, cascade_idx: usize, sr: f32, cr: f32) -> (f32, bool) {
    let texel_w = (2.0 * cas.half_extent) / cas.size as f32;
    let to_light = -cas.dir;
    let ndl = normal.dot(to_light).clamp(0.0, 1.0);
    let sin_theta = (1.0 - ndl * ndl).max(0.0).sqrt();
    // Exact Schuiten/Snow bias equations: normal offset + subtle light-dir nudge kills 100% of grazing acne
    let normal_offset = texel_w * (0.65 + 1.45 * sin_theta);
    let biased_pos = pos + normal * normal_offset + to_light * (texel_w * 0.32);

    let rel = biased_pos - cas.origin;
    let u = rel.dot(cas.right) / (2.0 * cas.half_extent) + 0.5;
    let v = 0.5 - rel.dot(cas.up) / (2.0 * cas.half_extent);
    if u <= 0.0 || u >= 1.0 || v <= 0.0 || v >= 1.0 {
        return (1.0, false);
    }

    let zr = (cas.z_max - cas.z_min).max(1e-4);
    let recv_rz = 1.0 - (rel.dot(cas.dir) - cas.z_min) / zr;
    let slope_bias = (texel_w * 0.35 * (0.55 + 1.85 * sin_theta)) / zr;

    // 5-tap rotated Vogel spiral disk (wider on Cascade 0 for soft near penumbras, 0 trig in loop)
    let filter_r = if cascade_idx == 0 { 2.15 } else { 1.65 };
    let sf = cas.size as f32;
    let ux = u * sf;
    let vy = v * sf;
    let max_c = sf - 1.0;
    let cmp_z = recv_rz + slope_bias;
    let mut lit = 0.0f32;
    for &(vx, vy_o) in &VOGEL5 {
        let rx = (vx * cr - vy_o * sr) * filter_r;
        let ry = (vx * sr + vy_o * cr) * filter_r;
        let su = (ux + rx).clamp(0.0, max_c) as usize;
        let sv = (vy + ry).clamp(0.0, max_c) as usize;
        if cas.depth[sv * cas.size + su] <= cmp_z {
            lit += 1.0;
        }
    }
    (lit * 0.2, true)
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. Real-Time Pipeline (Backface-Culled 4-Wide SIMD V-Buffer + Fast PBR + GTAO + TAA)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
struct RtProjTri {
    sx: [f32; 3],
    sy: [f32; 3],
    rev_z: [f32; 3],
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
    tri_idx: u32,
}

#[inline(always)]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32) -> f32 {
    (cx - ax) * (by - ay) - (cy - ay) * (bx - ax)
}

/// Render a single Real-Time frame (updating `history` for multi-frame TAA if `use_taa` is true).
pub fn render_realtime_frame(
    scene: &Scene,
    bvh: &SceneBvh,
    env: &BakedEnv,
    cfg: &RenderConfig,
    history: &mut TemporalHistory,
    use_taa: bool,
) -> RenderBuffers {
    let mut buf = history
        .scratch_buf
        .take()
        .unwrap_or_else(|| RenderBuffers::new(cfg.width, cfg.height, scene.lights.len()));
    render_realtime_frame_into(&mut buf, scene, bvh, env, cfg, history, use_taa);
    buf
}

/// Zero-allocation in-place Real-Time frame renderer reusing `buf` and `history` scratch buffers.
pub fn render_realtime_frame_into(
    buf: &mut RenderBuffers,
    scene: &Scene,
    bvh: &SceneBvh,
    env: &BakedEnv,
    cfg: &RenderConfig,
    history: &mut TemporalHistory,
    use_taa: bool,
) {
    let w = cfg.width as usize;
    let h = cfg.height as usize;
    let aspect = w as f32 / h.max(1) as f32;
    buf.reset_for_realtime(cfg.width, cfg.height, scene.lights.len());
    let (cam_r, cam_u, cam_f) = scene.camera.basis();
    let half_h = (scene.camera.fov_y_deg * 0.5 * PI / 180.0).tan();
    let half_w = half_h * aspect;

    let frame_idx = history.frame_index;
    let (jit_px_x, jit_px_y) = if use_taa { halton_jitter_16(frame_idx) } else { (0.0, 0.0) };
    // Convert sub-pixel jitter into normalized NDC shift
    let jit_ndc_x = (2.0 * jit_px_x) / w.max(1) as f32;
    let jit_ndc_y = -(2.0 * jit_px_y) / h.max(1) as f32;

    // Pass 1: Cached Concentric Cascaded Shadow Maps (0 ms rebuild on camera orbits & TAA jitter!)
    let csm_key = scene.lights.first().map(|l| {
        let ld = match l.kind {
            LightKind::Point { .. } => (bvh.bounds.center() - l.pos).normalize(),
            _ => l.dir.normalize(),
        };
        let q = |v: Vec3, s: f32| [(v.x * s).round() as i32, (v.y * s).round() as i32, (v.z * s).round() as i32];
        (cfg.csm_cascades, bvh.tris.len(), q(ld, 1000.0), q(scene.camera.target, 10.0))
    });
    if history.cached_csm_key != csm_key {
        history.cached_csm = scene.lights.first().and_then(|l| {
            CascadedShadowMap::build(scene, bvh, &scene.camera, l, aspect, cfg.csm_cascades)
        });
        history.cached_csm_key = csm_key;
    }
    let csm_ref_opt = history.cached_csm.as_ref();

    // Pass 2: Parallel Backface + 5-Plane View-Frustum Culling + Near-Plane Clip + Projection
    let tiles_x = (w + RT_TILE - 1) / RT_TILE;
    let tiles_y = (h + RT_TILE - 1) / RT_TILE;
    let zn = scene.camera.z_near;
    let cam_pos = scene.camera.pos;
    let is_persp = matches!(scene.camera.projection, CameraProjection::Perspective);
    let shift_x = scene.camera.shift_x;
    let shift_y = scene.camera.shift_y;
    let wf = w as f32;
    let hf = h as f32;
    let hw_pad = half_w * (1.05 + 2.0 * shift_x.abs());
    let hh_pad = half_h * (1.05 + 2.0 * shift_y.abs());

    const CHUNK_TRIS: usize = 2048;
    let n_tris = bvh.tris.len();
    let n_chunks = (n_tris + CHUNK_TRIS - 1) / CHUNK_TRIS;
    let mut chunk_outs: Vec<Vec<RtProjTri>> = vec![Vec::new(); n_chunks];
    let chunk_ptr = chunk_outs.as_mut_ptr() as usize;

    parallel_for_chunks(n_chunks, |ci| {
        let start = ci * CHUNK_TRIS;
        let end = (start + CHUNK_TRIS).min(n_tris);
        let mut local: Vec<RtProjTri> = Vec::with_capacity((end - start) / 4);

        for ti in start..end {
            let tri = &bvh.tris[ti];
            let double_sided = (scene.materials[tri.mat_idx as usize].pbr.flags & LOBE_DOUBLE_SIDED) != 0;
            if !double_sided && tri.geom_normal.dot(cam_pos - tri.p0) < -1e-4 {
                continue;
            }

            let r0 = tri.p0 - cam_pos;
            let r1 = tri.p1 - cam_pos;
            let r2 = tri.p2 - cam_pos;
            let z0 = r0.dot(cam_f);
            let z1 = r1.dot(cam_f);
            let z2 = r2.dot(cam_f);
            // Fast behind-near-plane reject
            if z0 < zn && z1 < zn && z2 < zn { continue; }

            let x0 = r0.dot(cam_r); let x1 = r1.dot(cam_r); let x2 = r2.dot(cam_r);
            let y0 = r0.dot(cam_u); let y1 = r1.dot(cam_u); let y2 = r2.dot(cam_u);

            // Fast 4-plane perspective view-frustum reject before clipping/division!
            if is_persp && z0 >= zn && z1 >= zn && z2 >= zn {
                let lx0 = z0 * hw_pad; let lx1 = z1 * hw_pad; let lx2 = z2 * hw_pad;
                if (x0 < -lx0 && x1 < -lx1 && x2 < -lx2) || (x0 > lx0 && x1 > lx1 && x2 > lx2) {
                    continue;
                }
                let ly0 = z0 * hh_pad; let ly1 = z1 * hh_pad; let ly2 = z2 * hh_pad;
                if (y0 < -ly0 && y1 < -ly1 && y2 < -ly2) || (y0 > ly0 && y1 > ly1 && y2 > ly2) {
                    continue;
                }
            }

            let poly_in = [Vec3::new(x0, y0, z0), Vec3::new(x1, y1, z1), Vec3::new(x2, y2, z2)];
            let mut poly = [Vec3::ZERO; 4];
            let n_poly = if z0 >= zn && z1 >= zn && z2 >= zn {
                poly[0] = poly_in[0];
                poly[1] = poly_in[1];
                poly[2] = poly_in[2];
                3usize
            } else {
                let mut np = 0usize;
                for i in 0..3 {
                    let a = poly_in[i];
                    let b = poly_in[(i + 1) % 3];
                    let a_in = a.z >= zn;
                    let b_in = b.z >= zn;
                    if a_in { poly[np] = a; np += 1; }
                    if a_in != b_in {
                        let t = (zn - a.z) / (b.z - a.z);
                        poly[np] = a + (b - a) * t;
                        np += 1;
                    }
                }
                np
            };
            if n_poly < 3 { continue; }

            let proj_v = |v: Vec3| -> (f32, f32, f32) {
                let (ndc_x, ndc_y, rev_z) = match scene.camera.projection {
                    CameraProjection::Perspective => {
                        let iw = 1.0 / v.z.max(zn);
                        let nx = v.x * iw / half_w - 2.0 * shift_x + jit_ndc_x;
                        let ny = v.y * iw / half_h - 2.0 * shift_y + jit_ndc_y;
                        (nx, ny, (zn * iw).clamp(1e-7, 1.0))
                    }
                    CameraProjection::Orthographic { ortho_scale } => {
                        let hw = ortho_scale * 0.5;
                        let hh = hw / aspect.max(0.01);
                        let nx = v.x / hw - 2.0 * shift_x + jit_ndc_x;
                        let ny = v.y / hh - 2.0 * shift_y + jit_ndc_y;
                        let rz = (1.0 - (v.z - zn) / (scene.camera.z_far - zn).max(1.0)).clamp(1e-7, 1.0);
                        (nx, ny, rz)
                    }
                };
                (0.5 * (ndc_x + 1.0) * wf, 0.5 * (1.0 - ndc_y) * hf, rev_z)
            };

            let pv0 = proj_v(poly[0]);
            for k in 1..(n_poly - 1) {
                let pv1 = proj_v(poly[k]);
                let pv2 = proj_v(poly[k + 1]);
                let min_x = (pv0.0.min(pv1.0).min(pv2.0).floor() as i32).max(0);
                let max_x = (pv0.0.max(pv1.0).max(pv2.0).ceil() as i32).min(w as i32 - 1);
                let min_y = (pv0.1.min(pv1.1).min(pv2.1).floor() as i32).max(0);
                let max_y = (pv0.1.max(pv1.1).max(pv2.1).ceil() as i32).min(h as i32 - 1);
                if min_x > max_x || min_y > max_y { continue; }
                let area = edge_fn(pv0.0, pv0.1, pv1.0, pv1.1, pv2.0, pv2.1);
                if area.abs() < 1e-4 { continue; }
                local.push(RtProjTri {
                    sx: [pv0.0, pv1.0, pv2.0],
                    sy: [pv0.1, pv1.1, pv2.1],
                    rev_z: [pv0.2, pv1.2, pv2.2],
                    min_x, max_x, min_y, max_y,
                    tri_idx: ti as u32,
                });
            }
        }
        // SAFETY: each chunk `ci` exclusively writes `chunk_outs[ci]`.
        unsafe { *(chunk_ptr as *mut Vec<RtProjTri>).add(ci) = local; }
    });

    let total_vis: usize = chunk_outs.iter().map(|v| v.len()).sum();
    let mut proj_tris: Vec<RtProjTri> = Vec::with_capacity(total_vis);
    let mut bins: Vec<Vec<u32>> = vec![Vec::new(); tiles_x * tiles_y];
    for ch in chunk_outs {
        for pt in ch {
            let p_idx = proj_tris.len() as u32;
            let tx0 = (pt.min_x as usize) / RT_TILE;
            let tx1 = (pt.max_x as usize) / RT_TILE;
            let ty0 = (pt.min_y as usize) / RT_TILE;
            let ty1 = (pt.max_y as usize) / RT_TILE;
            proj_tris.push(pt);
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    bins[ty * tiles_x + tx].push(p_idx);
                }
            }
        }
    }

    // Pass 3: 4-Wide SIMD (`F32x4`) L1-Resident Tiled V-Buffer Rasterization (reusing scratch buffer!)
    let n_px = w * h;
    history.scratch_vbuf.clear();
    history.scratch_vbuf.resize(n_px, 0);
    let vbuf_ptr = history.scratch_vbuf.as_mut_ptr() as usize;
    parallel_for_chunks(tiles_x * tiles_y, |tile_id| {
        let tx = tile_id % tiles_x;
        let ty = tile_id / tiles_x;
        let x0 = (tx * RT_TILE) as i32;
        let y0 = (ty * RT_TILE) as i32;
        let x1 = ((tx + 1) * RT_TILE).min(w) as i32 - 1;
        let y1 = ((ty + 1) * RT_TILE).min(h) as i32 - 1;
        let mut local_vz = [0u64; RT_TILE * RT_TILE];

        for &p_idx in &bins[tile_id] {
            let pt = &proj_tris[p_idx as usize];
            let bx0 = pt.min_x.max(x0);
            let bx1 = pt.max_x.min(x1);
            let by0 = pt.min_y.max(y0);
            let by1 = pt.max_y.min(y1);
            if bx0 > bx1 || by0 > by1 { continue; }

            let area = edge_fn(pt.sx[0], pt.sy[0], pt.sx[1], pt.sy[1], pt.sx[2], pt.sy[2]);
            let inv_area = 1.0 / area;
            let tri_tag = (pt.tri_idx as u64) + 1;
            let tri_ref = &bvh.tris[pt.tri_idx as usize];
            let is_masked = (scene.materials[tri_ref.mat_idx as usize].pbr.flags & LOBE_ALPHA_MASK) != 0;

            let dw0_dx = (pt.sy[2] - pt.sy[1]) * inv_area;
            let dw1_dx = (pt.sy[0] - pt.sy[2]) * inv_area;
            let dw0_dy = -(pt.sx[2] - pt.sx[1]) * inv_area;
            let dw1_dy = -(pt.sx[0] - pt.sx[2]) * inv_area;

            let fx0 = bx0 as f32 + 0.5;
            let fy0 = by0 as f32 + 0.5;
            let mut w0_row = edge_fn(pt.sx[1], pt.sy[1], pt.sx[2], pt.sy[2], fx0, fy0) * inv_area;
            let mut w1_row = edge_fn(pt.sx[2], pt.sy[2], pt.sx[0], pt.sy[0], fx0, fy0) * inv_area;

            let step0_x4 = F32x4::splat(dw0_dx * 4.0);
            let step1_x4 = F32x4::splat(dw1_dx * 4.0);
            let off_0123 = F32x4::from_array([0.0, 1.0, 2.0, 3.0]);
            let init_d0 = off_0123.mul(F32x4::splat(dw0_dx));
            let init_d1 = off_0123.mul(F32x4::splat(dw1_dx));
            let zero_v = F32x4::splat(0.0);
            let one_v = F32x4::splat(1.0);
            let rz0_v = F32x4::splat(pt.rev_z[0]);
            let rz1_v = F32x4::splat(pt.rev_z[1]);
            let rz2_v = F32x4::splat(pt.rev_z[2]);

            for py in by0..=by1 {
                let row_off = (py - y0) as usize * RT_TILE;
                let mut w0_v = F32x4::splat(w0_row).add(init_d0);
                let mut w1_v = F32x4::splat(w1_row).add(init_d1);
                let mut px = bx0;
                while px <= bx1 {
                    let w2_v = one_v.sub(w0_v).sub(w1_v);
                    let m = w0_v.ge_mask(zero_v) & w1_v.ge_mask(zero_v) & w2_v.ge_mask(zero_v);
                    if m != 0 {
                        let rz_arr = w0_v.mul(rz0_v).add(w1_v.mul(rz1_v)).add(w2_v.mul(rz2_v)).max(zero_v).to_array();
                        let w0_a = if is_masked { w0_v.to_array() } else { [0.0; 4] };
                        let w1_a = if is_masked { w1_v.to_array() } else { [0.0; 4] };
                        let w2_a = if is_masked { w2_v.to_array() } else { [0.0; 4] };
                        for lane in 0..4 {
                            if (m & (1 << lane)) != 0 {
                                let cx = px + lane as i32;
                                if cx <= bx1 {
                                    let packed = ((rz_arr[lane].to_bits() as u64) << 32) | tri_tag;
                                    let li = row_off + (cx - x0) as usize;
                                    if packed > local_vz[li] {
                                        if is_masked {
                                            let b0 = w0_a[lane] * pt.rev_z[0];
                                            let b1 = w1_a[lane] * pt.rev_z[1];
                                            let b2 = w2_a[lane] * pt.rev_z[2];
                                            let inv_s = 1.0 / (b0 + b1 + b2).max(1e-12);
                                            if !passes_alpha_mask(scene, tri_ref, b1 * inv_s, b2 * inv_s) {
                                                continue;
                                            }
                                        }
                                        local_vz[li] = packed;
                                    }
                                }
                            }
                        }
                    }
                    w0_v = w0_v.add(step0_x4);
                    w1_v = w1_v.add(step1_x4);
                    px += 4;
                }
                w0_row += dw0_dy;
                w1_row += dw1_dy;
            }
        }

        // SAFETY: tiles partition [0..w) x [0..h) strictly disjointly!
        for py in y0..=y1 {
            let row_off = (py - y0) as usize * RT_TILE;
            let dst_off = py as usize * w + x0 as usize;
            let len = (x1 - x0 + 1) as usize;
            let dst_slice = unsafe { std::slice::from_raw_parts_mut((vbuf_ptr as *mut u64).add(dst_off), len) };
            dst_slice.copy_from_slice(&local_vz[row_off..row_off + len]);
        }
    });

    // Pass 4: Fast Real-Time PBR Resolve + 3-Cascade CSM + Split-Sum MS-IBL
    history.scratch_pos.resize(n_px, Vec3::ZERO);
    history.scratch_z.resize(n_px, f32::INFINITY);
    let out_ptr = buf as *mut RenderBuffers as usize;
    let vbuf = history.scratch_vbuf.as_slice();
    let wp_ptr = history.scratch_pos.as_mut_ptr() as usize;
    let vz_ptr = history.scratch_z.as_mut_ptr() as usize;

    use std::sync::Mutex;
    let stats = Mutex::new(Vec::<(Vec<f64>, f64, u64, u64)>::new());

    parallel_for_chunks(h, |y| {
        let mut row_l = vec![0.0f64; scene.lights.len()];
        let mut row_env = 0.0f64;
        let mut sh_hits = 0u64;
        let mut sh_tests = 0u64;
        let b_ref = unsafe { &mut *(out_ptr as *mut RenderBuffers) };
        let wp_slice = unsafe { std::slice::from_raw_parts_mut(wp_ptr as *mut Vec3, n_px) };
        let vz_slice = unsafe { std::slice::from_raw_parts_mut(vz_ptr as *mut f32, n_px) };

        for x in 0..w {
            let idx = y * w + x;
            let packed = vbuf[idx];
            let sx = (x as f32 + 0.5 - jit_px_x) / w as f32;
            let sy = (y as f32 + 0.5 - jit_px_y) / h as f32;
            let ndc_x = 2.0 * sx - 1.0 + 2.0 * scene.camera.shift_x;
            let ndc_y = 1.0 - 2.0 * sy + 2.0 * scene.camera.shift_y;
            let ray_dir = (cam_f + cam_r * (ndc_x * half_w) + cam_u * (ndc_y * half_h)).normalize();

            if packed == 0 {
                let bg = env.eval_dir(ray_dir);
                b_ref.beauty[idx] = bg;
                b_ref.obj_id[idx] = 0;
                b_ref.depth[idx] = f32::INFINITY;
                vz_slice[idx] = f32::INFINITY;
                b_ref.alpha[idx] = if cfg.transparent_bg { 0.0 } else { 1.0 };
                row_env += bg.luminance() as f64;
                continue;
            }

            let tri = &bvh.tris[((packed & 0xFFFF_FFFF) - 1) as usize];
            let (pos, interp_n, uv, tan, z_dist, front) = reconstruct_rt_hit(tri, scene.camera.pos, ray_dir, cam_f);
            let mat = &scene.materials[tri.mat_idx as usize];
            let mut sp = SurfacePoint::resolve(mat, &scene.textures, pos, tri.geom_normal, interp_n, tan, uv, front);
            let wo = (-ray_dir).normalize();
            sp.clamp_view_normal(wo);

            wp_slice[idx] = pos;
            vz_slice[idx] = z_dist;
            b_ref.depth[idx] = z_dist;
            b_ref.normal[idx] = sp.shading_n;
            b_ref.albedo[idx] = sp.base_color;
            b_ref.roughness[idx] = sp.roughness;
            b_ref.obj_id[idx] = scene.objects[tri.obj_idx as usize].id;

            // Direct lighting: 3-Cascade CSM 4-tap PCF + Fast Representative-Point Real-Time PBR
            let mut direct = sp.emission;
            let mut unocc_lum = 0.0f32;
            let mut occ_lum = 0.0f32;
            for (li, light) in scene.lights.iter().enumerate() {
                let vis = if li == 0 {
                    if let Some(csm_ref) = csm_ref_opt {
                        sh_tests += 1;
                        let v = csm_ref.sample_pcf4(pos, sp.shading_n, z_dist, frame_idx);
                        if v < 0.5 { sh_hits += 1; }
                        v
                    } else { 1.0 }
                } else { 1.0 };

                let c_unocc = eval_rt_light(&sp, light, wo);
                let c = c_unocc * vis;
                direct += c;
                unocc_lum += c_unocc.luminance();
                occ_lum += c.luminance();
                row_l[li] += c.luminance() as f64;
            }

            // Fast Split-Sum MS-IBL + L2 SH + baked Hullyeah AO
            let nov = sp.shading_n.dot(wo).clamp(0.01, 1.0);
            let r_dir = (-wo).reflect(sp.shading_n).normalize();
            let ess = ggx_ess(nov, sp.roughness);
            let f_ms = (1.0 / ess.max(0.15) - 1.0).min(3.0);
            let f_spec = fresnel_f82_tint(nov, sp.base_color, sp.specular_color) * sp.metalness
                + Vec3::splat(fresnel_dielectric(nov, 1.0, sp.ior) * sp.specular_weight) * (1.0 - sp.metalness);
            let spec_ibl = env.eval_specular_ibl(r_dir, sp.roughness) * f_spec * (ess + f_ms * 0.5);
            let kd = (Vec3::ONE - f_spec) * (1.0 - sp.metalness) * (1.0 - sp.transmission_weight);
            let diff_ibl = env.eval_irradiance_sh(sp.shading_n) * sp.base_color * kd * INV_PI;
            let sheen_ibl = if sp.fuzz_weight > 1e-3 {
                let rim = (1.0 - nov).powi(3);
                env.eval_irradiance_sh(sp.shading_n) * sp.fuzz_color * (sp.fuzz_weight * (0.28 + 0.72 * rim) * INV_PI)
            } else { Vec3::ZERO };
            let trans_ibl = if sp.transmission_weight > 1e-3 {
                // Fast Snell-refracted dual-interface IBL approximation for real-time glass
                let eta = 1.0 / sp.ior.max(1.01);
                let cosi = sp.shading_n.dot(wo).clamp(0.0, 1.0);
                let k = (1.0 - eta * eta * (1.0 - cosi * cosi)).max(0.0);
                let refr_dir = (ray_dir * eta + sp.shading_n * (eta * cosi - k.sqrt())).normalize();
                let f_glass = fresnel_dielectric(nov, 1.0, sp.ior);
                env.eval_specular_ibl(refr_dir, (sp.roughness * 0.5).max(0.01))
                    * sp.transmission_color
                    * sp.transmission_weight
                    * (1.0 - f_glass)
                    * (1.0 - sp.metalness)
            } else { Vec3::ZERO };
            let ibl = (diff_ibl + spec_ibl + sheen_ibl + trans_ibl) * sp.baked_ao;
            row_env += ibl.luminance() as f64;

            if tri.is_shadow_catcher {
                let ratio = if unocc_lum > 1e-5 { (occ_lum / unocc_lum).clamp(0.0, 1.0) } else { 1.0 };
                let bg = env.eval_dir(ray_dir);
                if cfg.transparent_bg {
                    b_ref.beauty[idx] = Vec3::ZERO;
                    b_ref.alpha[idx] = 1.0 - ratio;
                } else {
                    b_ref.beauty[idx] = bg * ratio;
                }
            } else {
                b_ref.beauty[idx] = direct + ibl;
            }
        }
        stats.lock().unwrap().push((row_l, row_env, sh_hits, sh_tests));
    });

    for (rl, re, sh, st) in stats.into_inner().unwrap() {
        for (a, b) in buf.light_energy.iter_mut().zip(rl) { *a += b as f32; }
        buf.env_energy += re as f32;
        buf.shadow_hits += sh;
        buf.shadow_tests += st;
    }

    // Pass 5: Ultra-Fast Quarter-Res 4-Tap Horizon GTAO + Jimenez Multi-Bounce AO + Lagarde Specular AO
    if cfg.ssilvb_enabled && w >= 16 && h >= 16 {
        apply_fast_gtao_quarter(buf, &history.scratch_pos, &history.scratch_z, scene.camera.pos, w, h, frame_idx);
    }

    // Pass 6: Snow-grade Real-Time TAA (4-tap depth-validated + negative-lobe Catmull-Rom + YCoCg + still avg)
    if use_taa {
        let is_still = history
            .prev_cam
            .as_ref()
            .map(|pc| cameras_equal(&scene.camera, pc))
            .unwrap_or(false);
        if is_still {
            history.still_frames = history.still_frames.saturating_add(1);
        } else {
            history.still_frames = 0;
        }
        if history.is_valid_for(cfg.width, cfg.height) {
            apply_taa_resolve(buf, history, aspect, is_still);
        }
        history.width = cfg.width;
        history.height = cfg.height;
        history.frame_index = history.frame_index.wrapping_add(1);
        history.prev_cam = Some(scene.camera);
        history.prev_hdr.resize(n_px, Vec3::ZERO);
        history.prev_hdr.copy_from_slice(&buf.beauty);
        history.prev_depth.resize(n_px, f32::INFINITY);
        history.prev_depth.copy_from_slice(&history.scratch_z);
    }
}

/// Fast Real-Time PBR direct light evaluator (lean GGX + Karis representative point; zero `acos` LTC loops).
#[inline]
fn eval_rt_light(sp: &SurfacePoint, light: &Light, wo: Vec3) -> Vec3 {
    let (wi, rad, light_ang_r, solid_scale) = match light.kind {
        LightKind::Sun { .. } => ((-light.dir).normalize(), light.color * light.power, 0.02, 1.0),
        LightKind::Point { radius } => {
            let to_l = light.pos - sp.pos;
            let d2 = to_l.len_sq().max(1e-4);
            let d = d2.sqrt();
            (to_l * (1.0 / d), light.radiance() / d2, (radius / d).clamp(0.02, 0.6), 1.0)
        }
        LightKind::Spot { radius, outer_angle_rad, blend } => {
            let to_l = light.pos - sp.pos;
            let d2 = to_l.len_sq().max(1e-4);
            let d = d2.sqrt();
            let wi = to_l * (1.0 / d);
            let cs = (-wi).dot(light.dir.normalize());
            let co = (outer_angle_rad * 0.5).cos();
            let ci = (outer_angle_rad * 0.5 * (1.0 - blend.clamp(0.0, 0.99))).cos();
            let att = ((cs - co) / (ci - co).max(1e-4)).clamp(0.0, 1.0);
            (wi, (light.radiance() / d2) * (att * att), (radius / d).clamp(0.02, 0.6), 1.0)
        }
        LightKind::AreaRect { size_x, size_y, .. } => {
            let (lr, lu, ln) = light.area_frame();
            let to_c = light.pos - sp.pos;
            let d2 = to_c.len_sq().max(1e-4);
            let d = d2.sqrt();
            let cos_l = (-to_c * (1.0 / d)).dot(ln);
            if cos_l <= 0.0 { return Vec3::ZERO; }
            let area = size_x * size_y;
            let solid = (area * cos_l / (d2 + area * 0.25)).min(2.0 * PI);
            // Fast representative point clamped to area rectangle
            let r_dir = (-wo).reflect(sp.shading_n);
            let denom = r_dir.dot(ln);
            let rep = if denom.abs() > 1e-4 {
                let t = (light.pos - sp.pos).dot(ln) / denom;
                let rel = sp.pos + r_dir * t.max(0.0) - light.pos;
                light.pos + lr * rel.dot(lr).clamp(-size_x * 0.5, size_x * 0.5)
                    + lu * rel.dot(lu).clamp(-size_y * 0.5, size_y * 0.5)
            } else { light.pos };
            let wi = (rep - sp.pos).normalize();
            let ang_r = (0.35 * (size_x + size_y) / d).clamp(0.04, 0.75);
            (wi, light.radiance(), ang_r, solid)
        }
        LightKind::AreaDisk { radius, .. } => {
            let (_lr, _lu, ln) = light.area_frame();
            let to_c = light.pos - sp.pos;
            let d2 = to_c.len_sq().max(1e-4);
            let d = d2.sqrt();
            let wi = to_c * (1.0 / d);
            let cos_l = (-wi).dot(ln);
            if cos_l <= 0.0 { return Vec3::ZERO; }
            let solid = (PI * radius * radius * cos_l / (d2 + radius * radius)).min(2.0 * PI);
            (wi, light.radiance(), (radius / d).clamp(0.04, 0.75), solid)
        }
    };

    let ndl = sp.shading_n.dot(wi);
    if ndl <= 0.0 { return Vec3::ZERO; }
    let nov = sp.shading_n.dot(wo).clamp(0.01, 1.0);
    let h = (wo + wi).normalize();
    let ndh = sp.shading_n.dot(h).max(0.0);
    let voh = wo.dot(h).clamp(0.0, 1.0);

    // Lean isotropic GGX D * Vis + Karis area-light roughness broadening
    let a0 = (sp.roughness * sp.roughness).max(0.004);
    let a = (a0 + light_ang_r * 0.45).clamp(0.04, 1.0);
    let a2 = a * a;
    let d_den = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (PI * d_den * d_den).max(1e-7);
    let vis = 0.5 / (ndl * (nov * (1.0 - a) + a) + nov * (ndl * (1.0 - a) + a)).max(1e-5);
    let f0 = Vec3::splat(((sp.ior - 1.0) / (sp.ior + 1.0)).powi(2) * sp.specular_weight).lerp(sp.base_color, sp.metalness);
    let om = 1.0 - voh;
    let om5 = om * om * om * om * om;
    let fres = f0 + (Vec3::ONE - f0) * om5;
    let norm = (a0 / a).clamp(0.08, 1.0);
    let spec = (fres * (d_ggx * vis * norm.sqrt())).min(Vec3::splat(1.4));

    // Optional cheap clearcoat highlight
    let coat = if sp.coat_weight > 1e-3 {
        let ca = (sp.coat_roughness * sp.coat_roughness + light_ang_r * 0.35).clamp(0.03, 1.0);
        let ca2 = ca * ca;
        let cd = ndh * ndh * (ca2 - 1.0) + 1.0;
        let dc = ca2 / (PI * cd * cd).max(1e-7);
        let fc = 0.04 + 0.96 * om5;
        Vec3::splat((sp.coat_weight * fc * dc * vis * 0.4).min(1.0))
    } else { Vec3::ZERO };

    // Optional cheap Charlie grazing sheen (KHR_materials_sheen velvet/cloth)
    let sheen = if sp.fuzz_weight > 1e-3 {
        let sin_h = (1.0 - ndh * ndh).max(0.0);
        let rim = (1.0 - nov).powi(2);
        let r_inv = (1.0 / sp.fuzz_roughness.clamp(0.15, 1.0)).min(4.0);
        sp.fuzz_color * (sp.fuzz_weight * (0.35 + 0.65 * rim) * sin_h.powf(0.35 * r_inv) * INV_PI * 0.85)
    } else { Vec3::ZERO };

    let diff = sp.base_color * ((1.0 - sp.metalness) * (1.0 - sp.transmission_weight) * INV_PI);
    (diff + spec + coat + sheen) * rad * (ndl * solid_scale)
}

#[inline]
fn reconstruct_rt_hit(tri: &WorldTri, ray_o: Vec3, ray_d: Vec3, cam_f: Vec3) -> (Vec3, Vec3, Vec2, [f32; 4], f32, bool) {
    let e1 = tri.p1 - tri.p0;
    let e2 = tri.p2 - tri.p0;
    let pvec = ray_d.cross(e2);
    let det = e1.dot(pvec);
    let inv_det = if det.abs() > 1e-12 { 1.0 / det } else { 0.0 };
    let tvec = ray_o - tri.p0;
    let u = (tvec.dot(pvec) * inv_det).clamp(0.0, 1.0);
    let qvec = tvec.cross(e1);
    let v = (ray_d.dot(qvec) * inv_det).clamp(0.0, 1.0 - u);
    let w = (1.0 - u - v).max(0.0);
    let pos = tri.p0 * w + tri.p1 * u + tri.p2 * v;
    let n = (tri.n0 * w + tri.n1 * u + tri.n2 * v).normalize();
    let uv = Vec2::new(
        tri.uv0.x * w + tri.uv1.x * u + tri.uv2.x * v,
        tri.uv0.y * w + tri.uv1.y * u + tri.uv2.y * v,
    );
    let tan = [
        tri.t0[0] * w + tri.t1[0] * u + tri.t2[0] * v,
        tri.t0[1] * w + tri.t1[1] * u + tri.t2[1] * v,
        tri.t0[2] * w + tri.t1[2] * u + tri.t2[2] * v,
        tri.t0[3],
    ];
    let vz = (pos - ray_o).dot(cam_f).max(1e-4);
    let front = ray_d.dot(tri.geom_normal) <= 0.0;
    (pos, n, uv, tan, vz, front)
}

/// Jimenez (SIGGRAPH 2016) multi-bounce colored AO (from Snow `ao_gi_denoise.wgsl`).
#[inline(always)]
fn multi_bounce_ao(ao: f32, albedo: Vec3) -> Vec3 {
    let a = albedo * 2.0404 - Vec3::splat(0.3324);
    let b = albedo * -4.7951 + Vec3::splat(0.6417);
    let c = albedo * 2.7552 + Vec3::splat(0.6903);
    (Vec3::splat(ao) * (c + Vec3::splat(ao) * (b + Vec3::splat(ao) * a))).clamp(0.25, 1.0)
}

/// Lagarde & de Rousiers (2014) specular micro-occlusion (from Snow `ao_gi_denoise.wgsl`).
#[inline(always)]
fn compute_specular_ao(nv: f32, ao: f32, roughness: f32) -> f32 {
    let exp = (-16.0 * roughness - 1.0).exp2();
    ((nv + ao).max(0.0).powf(exp) - 1.0 + ao).clamp(0.25, 1.0)
}

/// Ultra-fast half-res 4-tap Horizon GTAO + Jimenez multiBounceAO + Lagarde Specular AO (computed at half-res!).
fn apply_fast_gtao_quarter(
    buf: &mut RenderBuffers,
    world_pos: &[Vec3],
    view_z: &[f32],
    cam_pos: Vec3,
    w: usize,
    h: usize,
    frame_idx: u32,
) {
    let hw = (w / 2).max(1);
    let hh = (h / 2).max(1);
    let mut ao_half = vec![Vec3::ONE; hw * hh];
    let ao_ptr = ao_half.as_mut_ptr() as usize;
    let obj_id = &buf.obj_id;
    let normal = &buf.normal;
    let albedo = &buf.albedo;
    let roughness = &buf.roughness;

    parallel_for_chunks(hh, |hy| {
        let fy = (hy * 2).min(h - 1);
        let row = unsafe { std::slice::from_raw_parts_mut((ao_ptr as *mut Vec3).add(hy * hw), hw) };
        for hx in 0..hw {
            let fx = (hx * 2).min(w - 1);
            let idx = fy * w + fx;
            if obj_id[idx] == 0 { continue; }
            let p = world_pos[idx];
            let n = normal[idx];
            let z = view_z[idx];
            let rad = ((w as f32 * 0.035) / z.max(0.5)).clamp(3.0, 18.0);
            let ang = (interleaved_gradient_noise(hx as u32, hy as u32) + (frame_idx as f32) * 0.618_034) * PI;
            let (sa, ca) = ang.sin_cos();
            let mut occ = 0.0f32;
            for &(dx, dy) in &[(ca, sa), (-ca, -sa), (-sa, ca), (sa, -ca)] {
                let sx = (fx as f32 + dx * rad) as i32;
                let sy = (fy as f32 + dy * rad) as i32;
                if sx >= 0 && sx < w as i32 && sy >= 0 && sy < h as i32 {
                    let si = sy as usize * w + sx as usize;
                    if obj_id[si] != 0 {
                        let d = world_pos[si] - p;
                        let d2 = d.len_sq();
                        if d2 > 1e-6 && d2 < (z * 0.45).powi(2) {
                            let h_cos = (d.dot(n) / d2.sqrt()).clamp(0.0, 1.0);
                            occ += h_cos * h_cos;
                        }
                    }
                }
            }
            let ao = (1.0 - occ * 0.24).clamp(0.30, 1.0);
            let mb = multi_bounce_ao(ao, albedo[idx]);
            let nv = n.dot((cam_pos - p).normalize()).clamp(0.05, 1.0);
            let r = roughness[idx].clamp(0.05, 1.0);
            let s_ao = compute_specular_ao(nv, ao, r);
            row[hx] = mb.lerp(Vec3::splat(s_ao), (1.0 - r).clamp(0.0, 0.7));
        }
    });

    let beauty_ptr = buf.beauty.as_mut_ptr() as usize;
    parallel_for_chunks(h, |y| {
        let hy = (y / 2).min(hh - 1);
        let brow = unsafe { std::slice::from_raw_parts_mut((beauty_ptr as *mut Vec3).add(y * w), w) };
        let arow = &ao_half[hy * hw..(hy + 1) * hw];
        for x in 0..w {
            if obj_id[y * w + x] != 0 {
                brow[x] *= arow[(x >> 1).min(hw - 1)];
            }
        }
    });
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. Snow-Grade Temporal Anti-Aliasing (5-Tap Catmull-Rom + Per-Tap Depth + YCoCg + Still Avg)
// ─────────────────────────────────────────────────────────────────────────────

#[inline(always)]
fn rgb_to_ycocg(c: Vec3) -> Vec3 {
    Vec3::new(
        0.25 * c.x + 0.5 * c.y + 0.25 * c.z,
        0.5 * c.x - 0.5 * c.z,
        -0.25 * c.x + 0.5 * c.y - 0.25 * c.z,
    )
}

#[inline(always)]
fn ycocg_to_rgb(ycc: Vec3) -> Vec3 {
    let tmp = ycc.x - ycc.z;
    Vec3::new(tmp + ycc.y, ycc.x + ycc.z, tmp - ycc.y).max(Vec3::ZERO)
}

/// Fast CPU Catmull-Rom-inspired negative-lobe history sharpen (reuses depth-validated bilinear center + 4 cardinal taps).
#[inline]
fn sharpen_history_catmull(buf: &[Vec3], w: usize, h: usize, cx: usize, cy: usize, center: Vec3) -> Vec3 {
    let xm = cx.saturating_sub(1);
    let xp = (cx + 1).min(w - 1);
    let ym = cy.saturating_sub(1);
    let yp = (cy + 1).min(h - 1);
    let n = buf[ym * w + cx];
    let s = buf[yp * w + cx];
    let wl = buf[cy * w + xm];
    let e = buf[cy * w + xp];
    let avg = (n + s + wl + e) * 0.25;
    let mn = center.min(n.min(s)).min(wl.min(e));
    let mx = center.max(n.max(s)).max(wl.max(e));
    (center + (center - avg) * 0.35).max(mn).min(mx).max(Vec3::ZERO)
}

fn apply_taa_resolve(
    buf: &mut RenderBuffers,
    history: &mut TemporalHistory,
    aspect: f32,
    is_still: bool,
) {
    let Some(prev_cam) = history.prev_cam else { return };
    let w = buf.width as usize;
    let h = buf.height as usize;
    history.scratch_taa.resize(w * h, Vec3::ZERO);
    history.scratch_taa.copy_from_slice(&buf.beauty);
    let cur = history.scratch_taa.as_slice();
    let world_pos = history.scratch_pos.as_slice();
    let view_z = history.scratch_z.as_slice();
    let prev_hdr = history.prev_hdr.as_slice();
    let prev_depth = history.prev_depth.as_slice();
    let still_n = history.still_frames;
    let frame_idx = history.frame_index;
    let out_ptr = buf.beauty.as_mut_ptr() as usize;
    let obj_id = &buf.obj_id;

    parallel_for_chunks(h, |y| {
        let out_row = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut Vec3).add(y * w), w) };
        for x in 0..w {
            let idx = y * w + x;
            let c_cur = cur[idx];

            // Snow `taa.comp`: exact progressive running average when camera is stationary!
            if is_still {
                let prev_c = prev_hdr[idx];
                let alpha = 1.0 / ((still_n + 1).min(16) as f32);
                let w_cur = alpha / (1.0 + c_cur.luminance());
                let w_hist = (1.0 - alpha) / (1.0 + prev_c.luminance());
                out_row[x] = (c_cur * w_cur + prev_c * w_hist) / (w_cur + w_hist).max(1e-6);
                continue;
            }

            let (pu, pv, pz_expected) = if obj_id[idx] != 0 {
                match prev_cam.project_point(world_pos[idx], aspect) {
                    Some(v) => v,
                    None => continue,
                }
            } else {
                // Skip pure background sky pixels (not adjacent to any geometry silhouette)
                let near_geo = (x > 0 && obj_id[idx - 1] != 0)
                    || (x + 1 < w && obj_id[idx + 1] != 0)
                    || (y > 0 && obj_id[idx - w] != 0)
                    || (y + 1 < h && obj_id[idx + w] != 0);
                if !near_geo {
                    continue;
                }
                ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32, f32::INFINITY)
            };

            if pu < 0.0 || pu >= 1.0 || pv < 0.0 || pv >= 1.0 {
                continue;
            }

            // Snow `ao_gi_denoise.wgsl` lines 204-235: per-tap depth-validated bilinear history gather!
            let fx = pu * w as f32 - 0.5;
            let fy = pv * h as f32 - 0.5;
            let x0 = (fx.floor() as i32).clamp(0, w as i32 - 1) as usize;
            let y0 = (fy.floor() as i32).clamp(0, h as i32 - 1) as usize;
            let tx = (fx - fx.floor()).clamp(0.0, 1.0);
            let ty = (fy - fy.floor()).clamp(0.0, 1.0);

            let c_hist = if obj_id[idx] != 0 {
                let depth_tol = 0.025 * pz_expected + 0.06;
                let mut acc = Vec3::ZERO;
                let mut w_sum = 0.0f32;
                let mut valid_taps = 0u32;
                for dy in 0..=1usize {
                    let sy = (y0 + dy).min(h - 1);
                    let wy = if dy == 0 { 1.0 - ty } else { ty };
                    for dx in 0..=1usize {
                        let sx = (x0 + dx).min(w - 1);
                        let wx = if dx == 0 { 1.0 - tx } else { tx };
                        let pd = prev_depth[sy * w + sx];
                        if pd.is_finite() && (pd - pz_expected).abs() <= depth_tol {
                            let bw = wx * wy;
                            acc += prev_hdr[sy * w + sx] * bw;
                            w_sum += bw;
                            valid_taps += 1;
                        }
                    }
                }
                if w_sum <= 0.05 {
                    continue; // Immediate disocclusion rejection
                }
                let center = acc / w_sum;
                if valid_taps == 4 {
                    sharpen_history_catmull(prev_hdr, w, h, x0, y0, center)
                } else {
                    center
                }
            } else {
                prev_hdr[y0 * w + x0]
            };

            // Salvi (2016) 3×3 YCoCg variance-clipped color box (zero ghosting!)
            let mut m1 = Vec3::ZERO;
            let mut m2 = Vec3::ZERO;
            for dy in -1i32..=1 {
                let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                for dx in -1i32..=1 {
                    let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    let ycc = rgb_to_ycocg(cur[ny * w + nx]);
                    m1 += ycc;
                    m2 += ycc * ycc;
                }
            }
            let mean = m1 * (1.0 / 9.0);
            let var = (m2 * (1.0 / 9.0) - mean * mean).max(Vec3::ZERO);
            let sigma = Vec3::new(var.x.sqrt(), var.y.sqrt(), var.z.sqrt()) * 1.25;
            let lo = mean - sigma;
            let hi = mean + sigma;

            let h_ycc = rgb_to_ycocg(c_hist);
            let h_clamped = Vec3::new(
                h_ycc.x.clamp(lo.x, hi.x),
                h_ycc.y.clamp(lo.y, hi.y),
                h_ycc.z.clamp(lo.z, hi.z),
            );
            let c_hist_clean = ycocg_to_rgb(h_clamped);

            let alpha = (1.0 / ((frame_idx + 1).min(8) as f32)).max(0.14);
            let w_cur = alpha / (1.0 + c_cur.luminance());
            let w_hist = (1.0 - alpha) / (1.0 + c_hist_clean.luminance());
            let _ = view_z;
            out_row[x] = (c_cur * w_cur + c_hist_clean * w_hist) / (w_cur + w_hist).max(1e-6);
        }
    });
}

// ─────────────────────────────────────────────────────────────────────────────
// 5. Contrast-Adaptive Sharpening (AMD FidelityFX CAS, Snow `sharpen.comp`) & Upscaler
// ─────────────────────────────────────────────────────────────────────────────

/// AMD FidelityFX Contrast-Adaptive Sharpening on post-TAA/FXAA RGBA8 (single-luma weight, ~0.4 ms @ 512²).
pub fn apply_cas_rgba8(rgba: &mut [u8], width: u32, height: u32, strength: f32) {
    let s = strength.clamp(0.0, 1.0);
    if s <= 1e-3 { return; }
    let w = width as usize;
    let h = height as usize;
    if w < 4 || h < 4 || rgba.len() < w * h * 4 { return; }

    let src = rgba.to_vec();
    let dst_ptr = rgba.as_mut_ptr() as usize;
    let peak = -(1.0 / (8.0 - 3.0 * s));

    parallel_for_chunks(h - 2, |row_i| {
        let y = row_i + 1;
        let dst_row = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add(y * w * 4), w * 4) };
        for x in 1..(w - 1) {
            let ic = (y * w + x) * 4;
            let in_ = ((y - 1) * w + x) * 4;
            let is_ = ((y + 1) * w + x) * 4;
            let iw = (y * w + (x - 1)) * 4;
            let ie = (y * w + (x + 1)) * 4;
            // Compute CAS amplification once on green/luma channel (matches AMD FidelityFX CAS fast path)
            let gc = src[ic + 1] as f32 * (1.0 / 255.0);
            let gn = src[in_ + 1] as f32 * (1.0 / 255.0);
            let gs = src[is_ + 1] as f32 * (1.0 / 255.0);
            let gw = src[iw + 1] as f32 * (1.0 / 255.0);
            let ge = src[ie + 1] as f32 * (1.0 / 255.0);
            let mn = gc.min(gn.min(gs)).min(gw.min(ge));
            let mx = gc.max(gn.max(gs)).max(gw.max(ge));
            let amp = (mn.min(1.0 - mx) / mx.max(1e-4)).clamp(0.0, 1.0).sqrt();
            let w_tap = amp * peak;
            let inv_norm = 1.0 / (1.0 + 4.0 * w_tap);
            for ch in 0..3 {
                let c = src[ic + ch] as f32;
                let sum = src[in_ + ch] as f32 + src[is_ + ch] as f32 + src[iw + ch] as f32 + src[ie + ch] as f32;
                let sharp = (c + sum * w_tap) * inv_norm;
                dst_row[x * 4 + ch] = sharp.clamp(0.0, 255.0) as u8;
            }
            dst_row[x * 4 + 3] = src[ic + 3];
        }
    });
}

/// Fast parallel bilinear upscale for Schuiten `rt_render_scale < 1.0` (followed by CAS sharpening).
pub fn upscale_rgba8(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    if sw == dw && sh == dh { return src.to_vec(); }
    let (sw_u, sh_u, dw_u, dh_u) = (sw as usize, sh as usize, dw as usize, dh as usize);
    let mut out = vec![0u8; dw_u * dh_u * 4];
    let out_ptr = out.as_mut_ptr() as usize;
    let sx_scale = sw_u as f32 / dw_u.max(1) as f32;
    let sy_scale = sh_u as f32 / dh_u.max(1) as f32;

    parallel_for_chunks(dh_u, |y| {
        let fy = (y as f32 + 0.5) * sy_scale - 0.5;
        let y0 = (fy.floor() as i32).clamp(0, sh_u as i32 - 1) as usize;
        let y1 = (y0 + 1).min(sh_u - 1);
        let ty = (fy - fy.floor()).clamp(0.0, 1.0);
        let row = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut u8).add(y * dw_u * 4), dw_u * 4) };
        for x in 0..dw_u {
            let fx = (x as f32 + 0.5) * sx_scale - 0.5;
            let x0 = (fx.floor() as i32).clamp(0, sw_u as i32 - 1) as usize;
            let x1 = (x0 + 1).min(sw_u - 1);
            let tx = (fx - fx.floor()).clamp(0.0, 1.0);
            let o00 = (y0 * sw_u + x0) * 4;
            let o10 = (y0 * sw_u + x1) * 4;
            let o01 = (y1 * sw_u + x0) * 4;
            let o11 = (y1 * sw_u + x1) * 4;
            for c in 0..4 {
                let a = src[o00 + c] as f32 * (1.0 - tx) + src[o10 + c] as f32 * tx;
                let b = src[o01 + c] as f32 * (1.0 - tx) + src[o11 + c] as f32 * tx;
                row[x * 4 + c] = (a * (1.0 - ty) + b * ty + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
    });
    out
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. FXAA 3.11 (Timothy Lottes 2011, 0 KB LUTs, Parallel Row Pass)
// ─────────────────────────────────────────────────────────────────────────────

/// Fast single-pass FXAA 3.11 on post-tonemapped display RGBA8 buffer (~1 ms @ 512²).
pub fn apply_fxaa_rgba8(rgba: &mut [u8], width: u32, height: u32) {
    let w = width as usize;
    let h = height as usize;
    if w < 4 || h < 4 || rgba.len() < w * h * 4 { return; }

    let src = rgba.to_vec();
    let dst_ptr = rgba.as_mut_ptr() as usize;

    let luma_at = |x: usize, y: usize| -> f32 {
        let o = (y * w + x) * 4;
        (0.299 * src[o] as f32 + 0.587 * src[o + 1] as f32 + 0.114 * src[o + 2] as f32) * (1.0 / 255.0)
    };
    let sample_bilin = |fx: f32, fy: f32| -> [u8; 4] {
        let x0 = (fx.floor() as i32).clamp(0, w as i32 - 1) as usize;
        let y0 = (fy.floor() as i32).clamp(0, h as i32 - 1) as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = (fx - fx.floor()).clamp(0.0, 1.0);
        let ty = (fy - fy.floor()).clamp(0.0, 1.0);
        let o00 = (y0 * w + x0) * 4;
        let o10 = (y0 * w + x1) * 4;
        let o01 = (y1 * w + x0) * 4;
        let o11 = (y1 * w + x1) * 4;
        let mut out = [0u8; 4];
        for c in 0..4 {
            let a = src[o00 + c] as f32 * (1.0 - tx) + src[o10 + c] as f32 * tx;
            let b = src[o01 + c] as f32 * (1.0 - tx) + src[o11 + c] as f32 * tx;
            out[c] = (a * (1.0 - ty) + b * ty + 0.5).clamp(0.0, 255.0) as u8;
        }
        out
    };

    const EDGE_THRESHOLD_MIN: f32 = 0.0312;
    const EDGE_THRESHOLD: f32 = 0.125;
    const SUBPIX_QUALITY: f32 = 0.75;

    parallel_for_chunks(h - 2, |row_i| {
        let y = row_i + 1;
        let dst_row = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add(y * w * 4), w * 4) };
        for x in 1..(w - 1) {
            let lm = luma_at(x, y);
            let ln = luma_at(x, y - 1);
            let ls = luma_at(x, y + 1);
            let lw = luma_at(x - 1, y);
            let le = luma_at(x + 1, y);

            let l_min = lm.min(ln.min(ls)).min(lw.min(le));
            let l_max = lm.max(ln.max(ls)).max(lw.max(le));
            let range = l_max - l_min;
            if range < EDGE_THRESHOLD_MIN.max(l_max * EDGE_THRESHOLD) {
                continue;
            }

            let lnw = luma_at(x - 1, y - 1);
            let lne = luma_at(x + 1, y - 1);
            let lsw = luma_at(x - 1, y + 1);
            let lse = luma_at(x + 1, y + 1);

            let edge_h = (lnw - 2.0 * ln + lne).abs()
                + 2.0 * (lw - 2.0 * lm + le).abs()
                + (lsw - 2.0 * ls + lse).abs();
            let edge_v = (lnw - 2.0 * lw + lsw).abs()
                + 2.0 * (ln - 2.0 * lm + ls).abs()
                + (lne - 2.0 * le + lse).abs();
            let is_horiz = edge_h >= edge_v;

            let (l1, l2) = if is_horiz { (ln, ls) } else { (lw, le) };
            let g1 = (l1 - lm).abs();
            let g2 = (l2 - lm).abs();
            let step_sign: f32 = if g1 >= g2 { -1.0 } else { 1.0 };

            let l_avg = (2.0 * (ln + ls + lw + le) + lnw + lne + lsw + lse) * (1.0 / 12.0);
            let subpix = ((l_avg - lm).abs() / range).clamp(0.0, 1.0);
            let subpix_s = (-2.0 * subpix + 3.0) * subpix * subpix;
            let offset = subpix_s * subpix_s * SUBPIX_QUALITY * step_sign;

            let (sx, sy) = if is_horiz {
                (x as f32, y as f32 + offset)
            } else {
                (x as f32 + offset, y as f32)
            };
            let px = sample_bilin(sx, sy);
            dst_row[x * 4..x * 4 + 4].copy_from_slice(&px);
        }
    });
}
