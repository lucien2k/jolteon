//! Agent-Native 9-Invariant `--strict` Mathematical Render Oracle & ~95-Token `inspect()` Summary.
//! "If a question can be answered by a number, never spend a screenshot on it."

use crate::bsdf::white_furnace_check;
use crate::postfx::RenderBuffers;
use jolteon_bvh::SceneBvh;
use jolteon_ir::{fnv1a_64, linear_to_srgb, srgb_to_linear, Ray, RenderConfig, RenderEngineKind, Scene, Vec3};
use std::collections::HashMap;
use std::fmt::Write as FmtWrite;

#[derive(Clone, Debug)]
pub struct ObjectInspect {
    pub id: u32,
    pub name: String,
    pub is_hero: bool,
    pub uv_min: [f32; 2],
    pub uv_max: [f32; 2],
    pub fill_u: f32,
    pub fill_v: f32,
    pub visible_px: u32,
    pub projected_px: u32,
    pub vis_ratio: f32,
    pub border_px: u32,
    pub dom_hex: String,
    pub occluder: Option<String>,
}

#[derive(Clone, Debug)]
pub struct RenderAudit {
    pub strict_pass: bool,
    pub failures: Vec<String>,
    pub hash: u64,
    pub cam_clear_m: f32,
    pub cam_inside: bool,
    pub nan_count: u32,
    pub clip_border_px: u32,
    pub y_p05: f32,
    pub y_p50: f32,
    pub y_p95: f32,
    pub stdev: f32,
    pub black_pct: f32,
    pub blown_pct: f32,
    pub furnace_range: (f32, f32),
    pub noise_p95: f32,
    pub converged_pct: f32,
    pub objects: Vec<ObjectInspect>,
    pub light_shares: Vec<(String, f32)>,
    pub env_share: f32,
    pub shadow_cov_pct: f32,
    pub elapsed_ms: f64,
}

impl RenderAudit {
    /// Format compact ~95-token photometric & spatial `inspect()` summary.
    pub fn format_summary(&self, scene: &Scene, cfg: &RenderConfig) -> String {
        let mut s = String::with_capacity(512);
        let status = if self.strict_pass { "OK" } else { "FAIL" };
        let mode = match cfg.engine {
            RenderEngineKind::Fast => "cpu:fast".to_string(),
            RenderEngineKind::Realtime => {
                let fps = if self.elapsed_ms > 0.01 { 1000.0 / self.elapsed_ms } else { 0.0 };
                let aa = if cfg.taa_frames > 1 {
                    format!("taa={}", cfg.taa_frames)
                } else if cfg.fxaa_enabled {
                    "fxaa".to_string()
                } else {
                    "noaa".to_string()
                };
                format!("cpu:realtime {fps:.1}fps csm={} {aa}", cfg.csm_cascades)
            }
            RenderEngineKind::Path => format!("cpu:pt {}spp", cfg.spp),
        };
        let _ = writeln!(
            s,
            "{status} [{:.1}ms {mode}] {}x{} hash={:016x} strict={}",
            self.elapsed_ms,
            cfg.width,
            cfg.height,
            self.hash,
            if self.strict_pass { "PASS" } else { "FAIL" }
        );
        let c = &scene.camera;
        let _ = writeln!(
            s,
            "cam: pos=({:.2},{:.2},{:.2}) fov={:.0} clear={:.2}m clip={} nan={}",
            c.pos.x, c.pos.y, c.pos.z, c.fov_y_deg, self.cam_clear_m, self.clip_border_px, self.nan_count
        );
        let _ = writeln!(
            s,
            "photo: Y_p05={:.2} p50={:.2} p95={:.2} | black={:.1}% blown={:.1}% stdev={:.2} | noise_p95={:.3} ({:.1}% conv)",
            self.y_p05, self.y_p50, self.y_p95, self.black_pct, self.blown_pct, self.stdev,
            self.noise_p95, self.converged_pct
        );
        let _ = writeln!(s, "objs({}):", self.objects.len());
        for o in &self.objects {
            if o.visible_px == 0 {
                if let Some(ref occ) = o.occluder {
                    let _ = writeln!(s, "  {}: OCCLUDED (vis=0% behind={occ})", o.name);
                } else {
                    let _ = writeln!(s, "  {}: OFF_SCREEN (vis=0%)", o.name);
                }
            } else {
                let _ = writeln!(
                    s,
                    "  {}: uv=[{:.2}..{:.2},{:.2}..{:.2}] fill={:.0}x{:.0}% vis={:.0}% border={} dom={}",
                    o.name,
                    o.uv_min[0], o.uv_max[0], o.uv_min[1], o.uv_max[1],
                    o.fill_u * 100.0, o.fill_v * 100.0,
                    (o.vis_ratio * 100.0).min(100.0),
                    o.border_px,
                    o.dom_hex
                );
            }
        }
        let _ = write!(s, "lights({}):", self.light_shares.len() + 1);
        for (name, pct) in &self.light_shares {
            let _ = write!(s, " {name}={:.0}%", pct * 100.0);
        }
        let _ = writeln!(s, " env={:.0}% (shadow_cov={:.0}%)", self.env_share * 100.0, self.shadow_cov_pct);
        if !self.failures.is_empty() {
            let _ = writeln!(s, "strict_failures:");
            for f in &self.failures {
                let _ = writeln!(s, "  - {f}");
            }
        }
        for w in &scene.warnings {
            let _ = writeln!(s, "warn: {w}");
        }
        s
    }
}

/// Evaluate all 9 falsifiable mathematical invariants on the rendered frame.
pub fn audit_render(
    scene: &Scene,
    bvh: &SceneBvh,
    buf: &RenderBuffers,
    rgba8: &[u8],
    cfg: &RenderConfig,
    elapsed_ms: f64,
) -> RenderAudit {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let n = w * h;
    let aspect = w as f32 / h.max(1) as f32;
    let mut failures = Vec::new();

    // Preflight errors (e.g. `.blend` unapplied modifiers)
    for pe in &scene.preflight_errors {
        failures.push(pe.clone());
    }

    // 1. CAM_CLEAR: check camera distance to nearest surface + odd-even ray parity check
    let mut cam_clear_m = f32::INFINITY;
    let probe_dirs = [
        Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z,
        (scene.camera.target - scene.camera.pos).normalize(),
    ];
    for &d in &probe_dirs {
        if let Some(hit) = bvh.intersect_closest(&Ray::new(scene.camera.pos, d, 1e-5, 1e4)) {
            cam_clear_m = cam_clear_m.min(hit.t);
        }
    }
    // Simple parity check along +Z to detect camera embedded inside closed solid
    let mut parity_hits = 0u32;
    let mut z_origin = scene.camera.pos;
    for _ in 0..8 {
        if let Some(hit) = bvh.intersect_closest(&Ray::new(z_origin, Vec3::Z, 1e-4, 1e4)) {
            parity_hits += 1;
            z_origin = z_origin + Vec3::Z * (hit.t + 2e-4);
        } else { break; }
    }
    let cam_inside = (parity_hits & 1) == 1 && cam_clear_m < 0.5;
    if cam_inside || cam_clear_m < scene.camera.z_near * 1.05 {
        failures.push(format!("CAM_CLEAR: camera too close or inside mesh (clear={cam_clear_m:.3}m, inside={cam_inside})"));
    }

    // 5 & 6. VAR_OK & EXP_OK: NaN/Inf scan + sRGB luminance percentiles + stdev
    let mut nan_count = 0u32;
    let mut lums = Vec::with_capacity(n);
    let mut black_cnt = 0u32;
    let mut blown_cnt = 0u32;
    let mut sum_y = 0.0f64;
    let mut sum_y2 = 0.0f64;

    for i in 0..n {
        let c = buf.beauty[i];
        if !c.is_finite() {
            nan_count += 1;
        }
        let r = srgb_to_linear(rgba8[i * 4] as f32 / 255.0);
        let g = srgb_to_linear(rgba8[i * 4 + 1] as f32 / 255.0);
        let b = srgb_to_linear(rgba8[i * 4 + 2] as f32 / 255.0);
        // True Rec.709 linear display luminance, re-encoded to perceptual sRGB lightness for exposure thresholds.
        let y_lin = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let y = linear_to_srgb(y_lin);
        lums.push(y);
        if y < 0.02 { black_cnt += 1; }
        if y > 0.98 { blown_cnt += 1; }
        sum_y += y as f64;
        sum_y2 += (y * y) as f64;
    }
    lums.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |p: f32| if lums.is_empty() { 0.0 } else { lums[((lums.len() - 1) as f32 * p) as usize] };
    let y_p01 = pct(0.01);
    let y_p05 = pct(0.05);
    let y_p50 = pct(0.50);
    let y_p95 = pct(0.95);
    let y_p99 = pct(0.99);
    let mean_y = sum_y / n.max(1) as f64;
    let stdev = (sum_y2 / n.max(1) as f64 - mean_y * mean_y).max(0.0).sqrt() as f32;
    let black_pct = 100.0 * black_cnt as f32 / n.max(1) as f32;
    let blown_pct = 100.0 * blown_cnt as f32 / n.max(1) as f32;

    if nan_count > 0 {
        failures.push(format!("VAR_OK: {nan_count} NaN/Inf pixels detected"));
    }
    if stdev <= 0.01 || (y_p99 - y_p01) <= 0.05 {
        failures.push(format!("VAR_OK: flat/blank frame (stdev={stdev:.4}, dynamic_range={:.3})", y_p99 - y_p01));
    }
    if y_p50 < 0.04 || y_p50 > 0.85 || black_pct > 55.0 || blown_pct > 25.0 {
        failures.push(format!("EXP_OK: exposure out of range (Y_p50={y_p50:.2}, black={black_pct:.1}%, blown={blown_pct:.1}%)"));
    }

    // 2, 3, 4. FRAME_OK, CLIP=0, VIS_OK: Per-object screen coverage, border clip, dominant color & occluder
    let mut px_count: HashMap<u32, u32> = HashMap::new();
    let mut border_count: HashMap<u32, u32> = HashMap::new();
    let mut uv_minmax: HashMap<u32, [f32; 4]> = HashMap::new();
    let mut col_sum: HashMap<u32, [f64; 3]> = HashMap::new();

    for y in 0..h {
        let on_border_y = y == 0 || y + 1 == h;
        for x in 0..w {
            let idx = y * w + x;
            let oid = buf.obj_id[idx];
            if oid == 0 { continue; }
            *px_count.entry(oid).or_insert(0) += 1;
            if on_border_y || x == 0 || x + 1 == w {
                *border_count.entry(oid).or_insert(0) += 1;
            }
            let u = x as f32 / w.max(1) as f32;
            let v = y as f32 / h.max(1) as f32;
            let mm = uv_minmax.entry(oid).or_insert([1.0, 1.0, 0.0, 0.0]);
            mm[0] = mm[0].min(u); mm[1] = mm[1].min(v);
            mm[2] = mm[2].max(u); mm[3] = mm[3].max(v);
            let cs = col_sum.entry(oid).or_insert([0.0; 3]);
            cs[0] += rgba8[idx * 4] as f64;
            cs[1] += rgba8[idx * 4 + 1] as f64;
            cs[2] += rgba8[idx * 4 + 2] as f64;
        }
    }

    let mut objects_inspect = Vec::new();
    let mut total_hero_border = 0u32;
    let mut total_hero_vis_px = 0u32;
    let mut any_hero = false;
    let mut hero_uv_min = [1.0f32; 2];
    let mut hero_uv_max = [0.0f32; 2];

    // Detect enclosed interior camera: camera sits strictly inside the HERO AABB (e.g. Sponza atrium/room),
    // NOT merely inside a non-hero studio cyclorama backdrop!
    let hero_total_b = scene.hero_bounds(cfg.include_collision_hulls, cfg.lod_level);
    let cp = scene.camera.pos;
    let is_interior = hero_total_b.is_valid()
        && cp.x > hero_total_b.min.x
        && cp.x < hero_total_b.max.x
        && cp.y > hero_total_b.min.y
        && cp.y < hero_total_b.max.y
        && cp.z > hero_total_b.min.z
        && cp.z < hero_total_b.max.z;
    let hero_total_vol = if hero_total_b.is_valid() {
        let e = hero_total_b.extent();
        (e.x * e.y * e.z).max(1e-9)
    } else { 1.0 };
    let mut pending_occluded: Vec<(String, String, bool, f32)> = Vec::new();

    for (oi, obj) in scene.objects.iter().enumerate() {
        if !obj.visible || (obj.is_collision_hull && !cfg.include_collision_hulls) || obj.lod_level != cfg.lod_level {
            continue;
        }
        let b = scene.object_bounds(oi);
        let mut p_min = [1.0f32, 1.0];
        let mut p_max = [0.0f32, 0.0];
        let mut any_proj = false;
        if b.is_valid() {
            for ix in 0..2 {
                for iy in 0..2 {
                    for iz in 0..2 {
                        let p = Vec3::new(
                            if ix == 0 { b.min.x } else { b.max.x },
                            if iy == 0 { b.min.y } else { b.max.y },
                            if iz == 0 { b.min.z } else { b.max.z },
                        );
                        if let Some((u, v, _)) = scene.camera.project_point(p, aspect) {
                            p_min[0] = p_min[0].min(u.clamp(0.0, 1.0));
                            p_min[1] = p_min[1].min(v.clamp(0.0, 1.0));
                            p_max[0] = p_max[0].max(u.clamp(0.0, 1.0));
                            p_max[1] = p_max[1].max(v.clamp(0.0, 1.0));
                            any_proj = true;
                        }
                    }
                }
            }
        }
        let proj_px = if any_proj {
            ((p_max[0] - p_min[0]).max(0.0) * w as f32 * (p_max[1] - p_min[1]).max(0.0) * h as f32 * 0.55) as u32
        } else { 0 };
        let vis_px = px_count.get(&obj.id).copied().unwrap_or(0);
        let b_px = border_count.get(&obj.id).copied().unwrap_or(0);
        let mm = uv_minmax.get(&obj.id).copied().unwrap_or([p_min[0], p_min[1], p_max[0], p_max[1]]);
        let fill_u = (mm[2] - mm[0]).max(0.0);
        let fill_v = (mm[3] - mm[1]).max(0.0);
        let vis_ratio = if proj_px > 0 { (vis_px as f32 / proj_px as f32).min(1.0) } else if vis_px > 0 { 1.0 } else { 0.0 };

        let dom_hex = if vis_px > 0 {
            let cs = col_sum.get(&obj.id).copied().unwrap_or([0.0; 3]);
            let r = (cs[0] / vis_px as f64).clamp(0.0, 255.0) as u8;
            let g = (cs[1] / vis_px as f64).clamp(0.0, 255.0) as u8;
            let bl = (cs[2] / vis_px as f64).clamp(0.0, 255.0) as u8;
            format!("#{r:02x}{g:02x}{bl:02x}")
        } else {
            "#000000".into()
        };

        // If occluded, raycast toward object center to name the exact occluder!
        let mut occluder = None;
        let mut occluder_is_hero = false;
        if vis_px == 0 && b.is_valid() {
            let to_c = b.center() - scene.camera.pos;
            let dist = to_c.len();
            if dist > 1e-4 {
                if let Some(hit) = bvh.intersect_closest(&Ray::new(scene.camera.pos, to_c * (1.0 / dist), 1e-4, dist)) {
                    let hit_obj = &scene.objects[bvh.tris[hit.tri_idx as usize].obj_idx as usize];
                    if hit_obj.id != obj.id {
                        occluder = Some(hit_obj.name.clone());
                        occluder_is_hero = hit_obj.is_hero;
                    }
                }
            }
        }

        if obj.is_hero {
            any_hero = true;
            total_hero_border += b_px;
            total_hero_vis_px += vis_px;
            if vis_px > 0 {
                hero_uv_min[0] = hero_uv_min[0].min(mm[0]);
                hero_uv_min[1] = hero_uv_min[1].min(mm[1]);
                hero_uv_max[0] = hero_uv_max[0].max(mm[2]);
                hero_uv_max[1] = hero_uv_max[1].max(mm[3]);
            }
            if vis_px == 0 {
                let reason = occluder.as_deref().map(|o| format!("occluded behind '{o}'")).unwrap_or_else(|| "outside frustum".into());
                let vol_frac = if b.is_valid() {
                    let e = b.extent();
                    (e.x * e.y * e.z) / hero_total_vol
                } else { 1.0 };
                pending_occluded.push((obj.name.clone(), reason, occluder_is_hero, vol_frac));
            }
        }

        objects_inspect.push(ObjectInspect {
            id: obj.id,
            name: obj.name.clone(),
            is_hero: obj.is_hero,
            uv_min: [mm[0], mm[1]],
            uv_max: [mm[2], mm[3]],
            fill_u,
            fill_v,
            visible_px: vis_px,
            projected_px: proj_px,
            vis_ratio,
            border_px: b_px,
            dom_hex,
            occluder,
        });
    }

    if any_hero {
        let is_composed = is_interior || scene.camera_from_asset;
        if is_composed {
            if total_hero_vis_px == 0 {
                failures.push("VIS_OK: scene has 0 visible hero pixels".into());
            }
        } else {
            for (name, reason, occ_is_hero, vol_frac) in pending_occluded {
                // Allow tiny internal sub-parts (< 1.5% volume) occluded by another part of the same visible hero
                if !(total_hero_vis_px > 0 && occ_is_hero && vol_frac < 0.015) {
                    failures.push(format!("VIS_OK: hero '{name}' has 0 visible pixels ({reason})"));
                }
            }
        }
        let h_fill_u = (hero_uv_max[0] - hero_uv_min[0]).max(0.0);
        let h_fill_v = (hero_uv_max[1] - hero_uv_min[1]).max(0.0);
        let max_fill = h_fill_u.max(h_fill_v);
        if max_fill < 0.08 {
            failures.push(format!("FRAME_OK: hero too small in frame (fill={:.0}x{:.0}%)", h_fill_u * 100.0, h_fill_v * 100.0));
        }
        if !is_composed && total_hero_border > 0 {
            failures.push(format!("CLIP=0: hero clipped by frame edge ({total_hero_border} border px)"));
        }
    }

    // 7. FURNACE_OK: non-absorbing white-furnace directional albedo invariant
    let furnace_range = white_furnace_check();
    if furnace_range.0 < 0.97 || furnace_range.1 > 1.01 {
        failures.push(format!("FURNACE_OK: BSDF energy conservation violated ({:.3}..{:.3})", furnace_range.0, furnace_range.1));
    }

    // 8. NOISE_OK (for Path Tracing mode with adaptive threshold)
    if cfg.engine == RenderEngineKind::Path && cfg.spp >= 16 && cfg.adaptive_threshold > 0.0 && buf.noise_p95 > cfg.adaptive_threshold * 5.0 {
        failures.push(format!("NOISE_OK: unconverged frame (noise_p95={:.3} > {:.3})", buf.noise_p95, cfg.adaptive_threshold * 5.0));
    }

    // 9. HASH: deterministic 64-bit FNV-1a over linear quantized pixels
    let mut hash_bytes = Vec::with_capacity(n * 3);
    for c in &buf.beauty {
        let q = |v: f32| (linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0) as u8;
        hash_bytes.push(q(c.x));
        hash_bytes.push(q(c.y));
        hash_bytes.push(q(c.z));
    }
    let hash = fnv1a_64(&hash_bytes);

    // Light energy shares
    let total_e: f32 = buf.light_energy.iter().sum::<f32>() + buf.env_energy;
    let inv_e = if total_e > 1e-6 { 1.0 / total_e } else { 0.0 };
    let light_shares: Vec<(String, f32)> = scene.lights.iter().enumerate()
        .map(|(i, l)| (l.name.clone(), buf.light_energy.get(i).copied().unwrap_or(0.0) * inv_e))
        .collect();
    let env_share = buf.env_energy * inv_e;
    let shadow_cov_pct = if buf.shadow_tests > 0 {
        100.0 * buf.shadow_hits as f32 / buf.shadow_tests as f32
    } else { 0.0 };

    RenderAudit {
        strict_pass: failures.is_empty(),
        failures,
        hash,
        cam_clear_m: if cam_clear_m.is_finite() { cam_clear_m } else { 999.0 },
        cam_inside,
        nan_count,
        clip_border_px: total_hero_border,
        y_p05,
        y_p50,
        y_p95,
        stdev,
        black_pct,
        blown_pct,
        furnace_range,
        noise_p95: buf.noise_p95,
        converged_pct: buf.converged_pct,
        objects: objects_inspect,
        light_shares,
        env_share,
        shadow_cov_pct,
        elapsed_ms,
    }
}

/// Ray probe at normalized screen `(u, v)` (`[0,1]×[0,1]`, y=0 top) for agent `inspect(probe=(u,v))`.
pub fn probe_pixel(scene: &Scene, bvh: &SceneBvh, u: f32, v: f32, aspect: f32) -> String {
    let (r, up, f) = scene.camera.basis();
    let half_h = (scene.camera.fov_y_deg * 0.5 * std::f32::consts::PI / 180.0).tan();
    let half_w = half_h * aspect;
    let ndc_x = 2.0 * u.clamp(0.0, 1.0) - 1.0 + 2.0 * scene.camera.shift_x;
    let ndc_y = 1.0 - 2.0 * v.clamp(0.0, 1.0) + 2.0 * scene.camera.shift_y;
    let dir = (f + r * (ndc_x * half_w) + up * (ndc_y * half_h)).normalize();
    let ray = Ray::new(scene.camera.pos, dir, scene.camera.z_near, scene.camera.z_far);
    match bvh.intersect_closest(&ray) {
        Some(hit) => {
            let tri = &bvh.tris[hit.tri_idx as usize];
            let obj = &scene.objects[tri.obj_idx as usize];
            let mat = &scene.materials[tri.mat_idx as usize];
            let p = ray.at(hit.t);
            format!(
                "probe({u:.3},{v:.3}): hit='{}' mat='{}' dist={:.3}m pos=({:.3},{:.3},{:.3}) n=({:.2},{:.2},{:.2})",
                obj.name, mat.name, hit.t, p.x, p.y, p.z,
                tri.geom_normal.x, tri.geom_normal.y, tri.geom_normal.z
            )
        }
        None => format!("probe({u:.3},{v:.3}): miss (background/env)"),
    }
}
