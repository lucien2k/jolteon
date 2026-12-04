//! `#[repr(C)]` Unified-Memory GPU data structures matching `shaders.metal` byte-for-byte.

use jolteon_bvh::SceneBvh;
use jolteon_cpu::env::BakedEnv;
use jolteon_ir::{
    Camera, CameraProjection, LightKind, RenderConfig, Scene, LOBE_ALPHA_MASK, LOBE_TRANSMISSION, PI,
};

/// 160-byte per-triangle shading payload (matches `GpuTriShade` in `shaders.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuTriShade {
    pub n0: [f32; 4],      // xyz = n0, w = uv0.x
    pub n1: [f32; 4],      // xyz = n1, w = uv0.y
    pub n2: [f32; 4],      // xyz = n2, w = uv1.x
    pub geom_n: [f32; 4],  // xyz = geom_n, w = uv1.y
    pub t0: [f32; 4],      // xyzw = tangent0
    pub t1: [f32; 4],      // xyzw = tangent1
    pub t2: [f32; 4],      // xyzw = tangent2
    pub uv2_meta: [f32; 4], // xy = uv2, z = as_f32(mat_idx), w = as_f32(obj_id | (shadow_catcher << 31))
}
const _: () = assert!(std::mem::size_of::<GpuTriShade>() == 128);

/// 144-byte per-material GPU payload (matches `GpuMaterial` in `shaders.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuMaterial {
    pub base_color_metal: [f32; 4],   // rgb, metalness
    pub spec_rough_ior_w: [f32; 4],   // roughness, ior, spec_weight, coat_weight
    pub trans_col_w: [f32; 4],        // trans_rgb, trans_weight
    pub fuzz_col_w: [f32; 4],         // fuzz_rgb, fuzz_weight
    pub emit_coat_fuzz_r: [f32; 4],   // emit_rgb * lum, coat_rough
    pub uv_xform: [f32; 4],           // offset.xy, scale.xy
    pub tex_ids_a: [i32; 4],          // base, mr, normal, occ (-1 = none)
    pub tex_ids_b: [f32; 4],          // emissive_id_bits, normal_scale, occ_strength, flags_bits
    pub alpha_uv_rot: [f32; 4],       // opacity, alpha_cutoff, uv_rotation, 0.0
}
const _: () = assert!(std::mem::size_of::<GpuMaterial>() == 144);

/// 16-byte descriptor into the flat RGBA8 texture heap.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuTexDesc {
    pub offset: u32,
    pub width: u32,
    pub height: u32,
    pub is_srgb: u32,
}
const _: () = assert!(std::mem::size_of::<GpuTexDesc>() == 16);

/// 80-byte GPU light payload (matches `GpuLight` in `shaders.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuLight {
    pub pos_kind: [f32; 4],     // xyz = pos, w = kind (0=sun, 1=point, 2=spot, 3=area_rect, 4=area_disk)
    pub dir_power: [f32; 4],    // xyz = dir, w = power/radiance_scale
    pub up_sx: [f32; 4],        // xyz = up, w = size_x or radius
    pub color_sy: [f32; 4],     // rgb = color, w = size_y or outer_angle
    pub extra: [f32; 4],        // x = blend/angle_rad, y = radius, z = cdf_prob, w = area
}
const _: () = assert!(std::mem::size_of::<GpuLight>() == 80);

/// 192-byte GPU environment header (L2 SH9 + dimensions + rotation).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuEnvHeader {
    pub sh_l2: [[f32; 4]; 9], // 144 B
    pub dims: [u32; 4],       // width, height, total_weight_bits, rotation_rad_bits
    pub mip_info: [u32; 4],   // reserved
    pub _pad: [u32; 4],
}
const _: () = assert!(std::mem::size_of::<GpuEnvHeader>() == 192);

/// 192-byte per-frame uniform block (matches `GpuFrameParams` in `shaders.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuFrameParams {
    pub cam_pos_near: [f32; 4],
    pub cam_right_hw: [f32; 4],
    pub cam_up_hh: [f32; 4],
    pub cam_fwd_far: [f32; 4],
    pub shift_jit: [f32; 4],      // shift_x, shift_y, jit_px_x, jit_px_y
    pub dims_spp_bounces: [u32; 4], // width, height, spp, max_bounces
    pub flags_seed: [u32; 4],     // root_node, num_lights, seed, frame_idx
    pub opts: [u32; 4],           // has_transmissive, transparent_bg, use_ortho, ortho_scale_bits
    pub prev_pos_taa: [f32; 4],   // prev_cam_pos.xyz, taa_alpha (0 = disabled)
    pub prev_fwd_still: [f32; 4], // prev_cam_fwd.xyz, is_still (1.0 or 0.0)
    pub prev_right_hw: [f32; 4],  // prev_cam_right.xyz, prev_half_w
    pub prev_up_hh: [f32; 4],     // prev_cam_up.xyz, prev_half_h
}
const _: () = assert!(std::mem::size_of::<GpuFrameParams>() == 192);

/// 32-byte parameter block for `MetalSR` v6 & `MetalRR` v6 passes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuNeuralParams {
    pub dims: [u32; 4],      // in_w, in_h, out_w, out_h
    pub jit_flags: [f32; 4], // jit_x, jit_y, reset_history (0/1), step_or_spp
}
const _: () = assert!(std::mem::size_of::<GpuNeuralParams>() == 32);

/// 32-byte post-FX tonemap + CAS parameter block (matches `GpuPostParams` in `shaders.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuPostParams {
    pub dims: [u32; 4],       // src_w, src_h, dst_w, dst_h
    pub tone_opts: [f32; 4],  // exposure_scale, sharpen, transparent_bg (0/1), tonemap_mode
}
const _: () = assert!(std::mem::size_of::<GpuPostParams>() == 32);

/// 64-byte per-pixel output struct written by Metal compute shaders -> unpacked to `RenderBuffers`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuPixelOut {
    pub beauty_alpha: [f32; 4],  // rgb beauty, a alpha
    pub albedo_rough: [f32; 4],  // rgb albedo, w roughness
    pub normal_depth: [f32; 4],  // xyz normal, w depth
    pub meta: [f32; 4],          // x variance, y obj_id_bits, z bypass_bits, w shadow_hit_frac
}
const _: () = assert!(std::mem::size_of::<GpuPixelOut>() == 64);

pub struct PackedSceneArrays {
    pub tri_shades: Vec<GpuTriShade>,
    pub materials: Vec<GpuMaterial>,
    pub tex_descs: Vec<GpuTexDesc>,
    pub tex_pixels: Vec<u8>,
    pub lights: Vec<GpuLight>,
    pub env_header: GpuEnvHeader,
    pub env_pixels: Vec<[f32; 4]>,
    pub env_row_cdf: Vec<f32>,
    pub env_cond_cdf: Vec<f32>,
    pub has_transmissive: bool,
    pub has_alpha_mask: bool,
}

pub fn pack_scene_for_gpu(scene: &Scene, bvh: &SceneBvh, env: &BakedEnv) -> PackedSceneArrays {
    // 1. Triangle shading attributes (fetched on demand from compact 28 B WorldTri!)
    let mut tri_shades = Vec::with_capacity(bvh.tris.len());
    for tri in &bvh.tris {
        let ([n0, n1, n2], [uv0, uv1, uv2], [t0, t1, t2]) = tri.vertex_attrs(scene);
        let oid = scene.objects.get(tri.obj_idx as usize).map(|o| o.id).unwrap_or(1);
        let packed_oid = oid | if tri.is_shadow_catcher(scene) { 1u32 << 31 } else { 0 };
        let gn = tri.geom_normal();
        tri_shades.push(GpuTriShade {
            n0: [n0.x, n0.y, n0.z, uv0.x],
            n1: [n1.x, n1.y, n1.z, uv0.y],
            n2: [n2.x, n2.y, n2.z, uv1.x],
            geom_n: [gn.x, gn.y, gn.z, uv1.y],
            t0,
            t1,
            t2,
            uv2_meta: [uv2.x, uv2.y, f32::from_bits(tri.mat_idx), f32::from_bits(packed_oid)],
        });
    }

    // 2. Flat RGBA8 texture heap (supports unlimited textures — e.g. all 69 Sponza PBR maps!)
    let mut tex_descs = Vec::with_capacity(scene.textures.len());
    let mut tex_pixels: Vec<u8> = Vec::new();
    for tex in &scene.textures {
        let off = tex_pixels.len() as u32;
        tex_descs.push(GpuTexDesc {
            offset: off,
            width: tex.width,
            height: tex.height,
            is_srgb: if tex.is_srgb { 1 } else { 0 },
        });
        if !tex.rgba8.is_empty() {
            tex_pixels.extend_from_slice(&tex.rgba8);
        } else if !tex.rgba32f.is_empty() {
            for &v in tex.rgba32f.iter() {
                tex_pixels.push((v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            }
        } else {
            tex_pixels.resize(tex_pixels.len() + (tex.width * tex.height * 4) as usize, 255);
        }
    }
    if tex_pixels.is_empty() {
        tex_pixels.extend_from_slice(&[255, 255, 255, 255]);
    }
    if tex_descs.is_empty() {
        tex_descs.push(GpuTexDesc { offset: 0, width: 1, height: 1, is_srgb: 0 });
    }

    // 3. Materials
    let mut has_transmissive = false;
    let mut has_alpha_mask = false;
    let mut materials = Vec::with_capacity(scene.materials.len());
    for mat in &scene.materials {
        let p = &mat.pbr;
        if (p.flags & LOBE_TRANSMISSION) != 0 && p.transmission_weight > 0.3 {
            has_transmissive = true;
        }
        if (p.flags & LOBE_ALPHA_MASK) != 0 {
            has_alpha_mask = true;
        }
        let mt = &mat.textures;
        let tid = |o: Option<u32>| o.map(|v| v as i32).unwrap_or(-1);
        materials.push(GpuMaterial {
            base_color_metal: [p.base_color[0], p.base_color[1], p.base_color[2], p.base_metalness],
            spec_rough_ior_w: [p.specular_roughness.clamp(0.01, 1.0), p.specular_ior, p.specular_weight, p.coat_weight],
            trans_col_w: [p.transmission_color[0], p.transmission_color[1], p.transmission_color[2], p.transmission_weight],
            fuzz_col_w: [p.fuzz_color[0], p.fuzz_color[1], p.fuzz_color[2], p.fuzz_weight],
            emit_coat_fuzz_r: [
                p.emission_color[0] * p.emission_luminance,
                p.emission_color[1] * p.emission_luminance,
                p.emission_color[2] * p.emission_luminance,
                p.coat_roughness.clamp(0.01, 1.0),
            ],
            uv_xform: [mt.uv_transform.offset[0], mt.uv_transform.offset[1], mt.uv_transform.scale[0], mt.uv_transform.scale[1]],
            tex_ids_a: [tid(mt.base_color), tid(mt.metallic_roughness), tid(mt.normal), tid(mt.occlusion)],
            tex_ids_b: [
                f32::from_bits(tid(mt.emissive) as u32),
                mt.normal_scale,
                mt.occlusion_strength,
                f32::from_bits(p.flags),
            ],
            alpha_uv_rot: [p.opacity, p.alpha_cutoff, mt.uv_transform.rotation, 0.0],
        });
    }

    // 4. Lights
    let mut lights = Vec::with_capacity(scene.lights.len().max(1));
    let total_p: f32 = scene.lights.iter().map(|l| l.power.max(0.01)).sum::<f32>().max(1e-5);
    for l in &scene.lights {
        let prob = l.power.max(0.01) / total_p;
        let rad = l.radiance();
        match l.kind {
            LightKind::Sun { angular_diameter_rad } => lights.push(GpuLight {
                pos_kind: [0.0, 0.0, 0.0, 0.0],
                dir_power: [l.dir.x, l.dir.y, l.dir.z, l.power],
                up_sx: [l.up.x, l.up.y, l.up.z, angular_diameter_rad],
                color_sy: [l.color.x * l.power, l.color.y * l.power, l.color.z * l.power, 0.0],
                extra: [angular_diameter_rad, 0.0, prob, 1.0],
            }),
            LightKind::Point { radius } => lights.push(GpuLight {
                pos_kind: [l.pos.x, l.pos.y, l.pos.z, 1.0],
                dir_power: [0.0, 0.0, -1.0, l.power],
                up_sx: [0.0, 0.0, 1.0, radius],
                color_sy: [rad.x, rad.y, rad.z, 0.0],
                extra: [0.0, radius, prob, 1.0],
            }),
            LightKind::Spot { radius, outer_angle_rad, blend } => lights.push(GpuLight {
                pos_kind: [l.pos.x, l.pos.y, l.pos.z, 2.0],
                dir_power: [l.dir.x, l.dir.y, l.dir.z, l.power],
                up_sx: [l.up.x, l.up.y, l.up.z, radius],
                color_sy: [rad.x, rad.y, rad.z, outer_angle_rad],
                extra: [blend, radius, prob, 1.0],
            }),
            LightKind::AreaRect { size_x, size_y, .. } => {
                let (lr, lu, ln) = l.area_frame();
                lights.push(GpuLight {
                    pos_kind: [l.pos.x, l.pos.y, l.pos.z, 3.0],
                    dir_power: [ln.x, ln.y, ln.z, l.power],
                    up_sx: [lr.x, lr.y, lr.z, size_x],
                    color_sy: [rad.x, rad.y, rad.z, size_y],
                    extra: [lu.x, lu.y, lu.z, prob],
                });
            }
            LightKind::AreaDisk { radius, .. } => {
                let (lr, lu, ln) = l.area_frame();
                lights.push(GpuLight {
                    pos_kind: [l.pos.x, l.pos.y, l.pos.z, 4.0],
                    dir_power: [ln.x, ln.y, ln.z, l.power],
                    up_sx: [lr.x, lr.y, lr.z, radius],
                    color_sy: [rad.x, rad.y, rad.z, PI * radius * radius],
                    extra: [lu.x, lu.y, lu.z, prob],
                });
            }
        }
    }

    // 5. Environment
    let mut sh_l2 = [[0.0f32; 4]; 9];
    for i in 0..9 {
        sh_l2[i] = [env.sh_l2[i].x, env.sh_l2[i].y, env.sh_l2[i].z, 0.0];
    }
    let env_header = GpuEnvHeader {
        sh_l2,
        dims: [
            env.width as u32,
            env.height as u32,
            env.total_weight.to_bits(),
            env.rotation_rad.to_bits(),
        ],
        mip_info: [0; 4],
        _pad: [0; 4],
    };
    let env_pixels: Vec<[f32; 4]> = env.pixels.iter().map(|c| [c.x, c.y, c.z, 0.0]).collect();

    PackedSceneArrays {
        tri_shades,
        materials,
        tex_descs,
        tex_pixels,
        lights,
        env_header,
        env_pixels,
        env_row_cdf: env.row_cdf.clone(),
        env_cond_cdf: env.cond_cdf.clone(),
        has_transmissive,
        has_alpha_mask,
    }
}

pub fn build_frame_params(
    cam: &Camera,
    cfg: &RenderConfig,
    root_node: u32,
    num_lights: u32,
    has_transmissive: bool,
    has_alpha_mask: bool,
    frame_idx: u32,
    jit_px: (f32, f32),
    prev_cam: Option<&Camera>,
    taa_alpha: f32,
    is_still: bool,
) -> GpuFrameParams {
    let aspect = cfg.width as f32 / cfg.height.max(1) as f32;
    let (r, u, f) = cam.basis();
    let half_h = (cam.fov_y_deg * 0.5 * PI / 180.0).tan();
    let half_w = half_h * aspect;
    let (use_ortho, ortho_scale) = match cam.projection {
        CameraProjection::Perspective => (0u32, 1.0f32),
        CameraProjection::Orthographic { ortho_scale } => (1u32, ortho_scale),
    };
    let (p_pos, p_r, p_u, p_f, p_hw, p_hh) = if let Some(pc) = prev_cam {
        let (pr, pu, pf) = pc.basis();
        let phh = (pc.fov_y_deg * 0.5 * PI / 180.0).tan();
        let phw = phh * aspect;
        (pc.pos, pr, pu, pf, phw, phh)
    } else {
        (cam.pos, r, u, f, half_w, half_h)
    };
    GpuFrameParams {
        cam_pos_near: [cam.pos.x, cam.pos.y, cam.pos.z, cam.z_near],
        cam_right_hw: [r.x, r.y, r.z, half_w],
        cam_up_hh: [u.x, u.y, u.z, half_h],
        cam_fwd_far: [f.x, f.y, f.z, cam.z_far],
        shift_jit: [cam.shift_x, cam.shift_y, jit_px.0, jit_px.1],
        dims_spp_bounces: [cfg.width, cfg.height, cfg.spp.max(1), cfg.max_bounces],
        flags_seed: [root_node, num_lights, cfg.seed, frame_idx],
        opts: [
            (if has_transmissive { 1u32 } else { 0u32 }) | (if has_alpha_mask { 2u32 } else { 0u32 }),
            if cfg.transparent_bg { 1 } else { 0 },
            use_ortho,
            ortho_scale.to_bits(),
        ],
        prev_pos_taa: [p_pos.x, p_pos.y, p_pos.z, taa_alpha],
        prev_fwd_still: [p_f.x, p_f.y, p_f.z, if is_still { 1.0 } else { 0.0 }],
        prev_right_hw: [p_r.x, p_r.y, p_r.z, p_hw],
        prev_up_hh: [p_u.x, p_u.y, p_u.z, p_hh],
    }
}
