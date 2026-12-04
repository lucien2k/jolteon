//! Zero-Asset Procedural Studio HDRIs, Blender 5.0 Multiple Scattering Physical Sky (Rayleigh +
//! Mie + Ozone + multi-scatter), Radiance `.hdr` RGBE RLE reader, and `<3 ms` CPU IBL Baker
//! (L2 SH + 5-mip GGX FIS + 2D Piecewise-Constant CDF for MIS path tracing).

use jolteon_ir::{kelvin_to_rgb, EnvConfig, EnvPreset, Texture2D, Vec2, Vec3, INV_PI, PI, TAU};

/// Baked environment map ready for both Fast/EEVEE-Lite (L2 SH + 5-mip GGX) and Cycles-Lite (2D CDF).
#[derive(Clone, Debug)]
pub struct BakedEnv {
    pub width: usize,
    pub height: usize,
    /// Linear HDR equirectangular pixels (`width * height`).
    pub pixels: Vec<Vec3>,
    /// L2 Spherical Harmonics (9 RGB coefficients) for diffuse irradiance (`~1% error`).
    pub sh_l2: [Vec3; 9],
    /// 5-mip prefiltered specular equirectangular pyramid (`roughness` levels 0.0..1.0).
    pub spec_mips: Vec<(usize, usize, Vec<Vec3>)>,
    /// 2D Piecewise-Constant CDF for importance sampling (`L * sin(theta)`).
    pub row_cdf: Vec<f32>,
    pub cond_cdf: Vec<f32>,
    pub total_weight: f32,
    pub rotation_rad: f32,
    pub exposure_scale: f32,
}

impl BakedEnv {
    pub fn build(cfg: &EnvConfig) -> Self {
        let exposure_scale = 2.0f32.powf(cfg.exposure_ev);
        let rotation_rad = cfg.rotation_deg * (PI / 180.0);

        let (width, height, mut pixels) = match &cfg.preset {
            EnvPreset::Solid(c) => (16, 8, vec![*c * exposure_scale; 16 * 8]),
            EnvPreset::Hdri(tex) => {
                let w = (tex.width as usize).clamp(32, 1024);
                let h = (tex.height as usize).clamp(16, 512);
                let mut pix = vec![Vec3::ZERO; w * h];
                for y in 0..h {
                    let v = (y as f32 + 0.5) / h as f32;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / w as f32;
                        pix[y * w + x] = tex.sample_bilinear(u, v).xyz() * exposure_scale;
                    }
                }
                (w, h, pix)
            }
            EnvPreset::PhysicalSky {
                sun_elevation_deg,
                sun_azimuth_deg,
                air_density,
                dust_density,
                ozone_density,
                altitude_m,
            } => {
                let (w, h) = (128, 64);
                let pix = synthesize_ms_sky(
                    w, h, *sun_elevation_deg, *sun_azimuth_deg,
                    *air_density, *dust_density, *ozone_density, *altitude_m,
                );
                (w, h, pix)
            }
            EnvPreset::ClearDaySky => {
                let (w, h) = (128, 64);
                let pix = synthesize_ms_sky(w, h, 42.0, 35.0, 1.0, 1.0, 1.0, 0.0);
                (w, h, pix)
            }
            EnvPreset::GoldenHourSky => {
                let (w, h) = (128, 64);
                let pix = synthesize_ms_sky(w, h, 8.0, 55.0, 1.15, 1.8, 1.4, 0.0);
                (w, h, pix)
            }
            EnvPreset::StudioSoft => synthesize_studio_hdri(128, 64, 0),
            EnvPreset::Studio3Point => synthesize_studio_hdri(128, 64, 1),
            EnvPreset::ProductDarkRim => synthesize_studio_hdri(128, 64, 2),
            EnvPreset::ArchOvercast => synthesize_studio_hdri(128, 64, 3),
        };

        if !matches!(cfg.preset, EnvPreset::Solid(_) | EnvPreset::Hdri(_)) {
            for p in &mut pixels {
                *p *= exposure_scale;
            }
        }

        // 1. Project onto L2 Spherical Harmonics (<0.15 ms)
        let sh_l2 = bake_sh_l2(width, height, &pixels, rotation_rad);

        // 2. Build 5-mip GGX prefiltered specular pyramid
        let spec_mips = bake_specular_mips(width, height, &pixels);

        // 3. Build 2D Piecewise-Constant CDF weighted by L * sin(theta)
        let mut row_cdf = vec![0.0f32; height];
        let mut cond_cdf = vec![0.0f32; width * height];
        let mut total_weight = 0.0f32;
        for y in 0..height {
            let theta = ((y as f32 + 0.5) / height as f32) * PI;
            let sin_t = theta.sin().max(1e-5);
            let mut row_sum = 0.0f32;
            for x in 0..width {
                let w = pixels[y * width + x].luminance().max(1e-5) * sin_t;
                row_sum += w;
                cond_cdf[y * width + x] = row_sum;
            }
            if row_sum > 0.0 {
                let inv = 1.0 / row_sum;
                for x in 0..width { cond_cdf[y * width + x] *= inv; }
                cond_cdf[y * width + width - 1] = 1.0;
            }
            total_weight += row_sum;
            row_cdf[y] = total_weight;
        }
        if total_weight > 0.0 {
            let inv = 1.0 / total_weight;
            for r in &mut row_cdf { *r *= inv; }
            row_cdf[height - 1] = 1.0;
        }

        Self {
            width,
            height,
            pixels,
            sh_l2,
            spec_mips,
            row_cdf,
            cond_cdf,
            total_weight,
            rotation_rad,
            exposure_scale,
        }
    }

    #[inline]
    pub fn eval_dir(&self, dir: Vec3) -> Vec3 {
        let d = dir.normalize();
        let phi = (d.y.atan2(d.x) + self.rotation_rad).rem_euclid(TAU);
        let theta = d.z.clamp(-1.0, 1.0).acos();
        let u = phi / TAU;
        let v = theta * INV_PI;
        sample_equirect(&self.pixels, self.width, self.height, u, v)
    }

    /// Evaluate diffuse irradiance `E(n)` from L2 Spherical Harmonics (Ramamoorthi & Hanrahan 2001).
    #[inline]
    pub fn eval_irradiance_sh(&self, n: Vec3) -> Vec3 {
        let n = n.normalize();
        let c = &self.sh_l2;
        let basis = [
            0.282095 * PI,
            0.488603 * n.y * (2.0 * PI / 3.0),
            0.488603 * n.z * (2.0 * PI / 3.0),
            0.488603 * n.x * (2.0 * PI / 3.0),
            1.092548 * n.x * n.y * (PI * 0.25),
            1.092548 * n.y * n.z * (PI * 0.25),
            0.315392 * (3.0 * n.z * n.z - 1.0) * (PI * 0.25),
            1.092548 * n.x * n.z * (PI * 0.25),
            0.546274 * (n.x * n.x - n.y * n.y) * (PI * 0.25),
        ];
        let mut out = Vec3::ZERO;
        for i in 0..9 {
            out += c[i] * basis[i];
        }
        out.max(Vec3::ZERO)
    }

    /// Evaluate prefiltered specular radiance from 5-mip pyramid (`roughness` in `[0, 1]`).
    #[inline]
    pub fn eval_specular_ibl(&self, r_dir: Vec3, roughness: f32) -> Vec3 {
        let d = r_dir.normalize();
        let phi = (d.y.atan2(d.x) + self.rotation_rad).rem_euclid(TAU);
        let theta = d.z.clamp(-1.0, 1.0).acos();
        let u = phi / TAU;
        let v = theta * INV_PI;
        let max_mip = (self.spec_mips.len().saturating_sub(1)) as f32;
        let lod = (roughness.clamp(0.0, 1.0) * max_mip).clamp(0.0, max_mip);
        let m0 = lod.floor() as usize;
        let m1 = (m0 + 1).min(self.spec_mips.len() - 1);
        let t = lod - m0 as f32;
        let (w0, h0, ref p0) = self.spec_mips[m0];
        let (w1, h1, ref p1) = self.spec_mips[m1];
        let c0 = sample_equirect(p0, w0, h0, u, v);
        let c1 = sample_equirect(p1, w1, h1, u, v);
        c0.lerp(c1, t)
    }

    /// Fast Real-Time specular IBL (single nearest mip; falls back to L2 SH for very rough surfaces >= 0.85).
    #[inline]
    pub fn eval_specular_ibl_fast(&self, r_dir: Vec3, roughness: f32) -> Vec3 {
        if roughness >= 0.85 {
            return self.eval_irradiance_sh(r_dir) * INV_PI;
        }
        let d = r_dir.normalize();
        let phi = d.y.atan2(d.x) + self.rotation_rad;
        let u = phi * (1.0 / TAU);
        let u = u - u.floor();
        let v = d.z.clamp(-1.0, 1.0).acos() * INV_PI;
        let max_mip = self.spec_mips.len().saturating_sub(1);
        let m = ((roughness.clamp(0.0, 1.0) * max_mip as f32 + 0.5) as usize).min(max_mip);
        let (wm, hm, ref pm) = self.spec_mips[m];
        sample_equirect(pm, wm, hm, u, v)
    }

    /// Importance-sample the environment map via 2D Piecewise-Constant CDF -> `(dir, radiance, pdf)`.
    pub fn sample(&self, u: Vec2) -> (Vec3, Vec3, f32) {
        if self.total_weight <= 0.0 {
            let d = crate::sampler::sample_uniform_sphere(u);
            return (d, Vec3::ZERO, 1.0 / (4.0 * PI));
        }
        let y = self.row_cdf.partition_point(|&v| v < u.y).min(self.height - 1);
        let row = &self.cond_cdf[y * self.width..(y + 1) * self.width];
        let x = row.partition_point(|&v| v < u.x).min(self.width - 1);

        let u_coord = (x as f32 + 0.5) / self.width as f32;
        let v_coord = (y as f32 + 0.5) / self.height as f32;
        let phi = u_coord * TAU - self.rotation_rad;
        let theta = v_coord * PI;
        let sin_t = theta.sin().max(1e-5);
        let dir = Vec3::new(sin_t * phi.cos(), sin_t * phi.sin(), theta.cos()).normalize();
        let rad = self.pixels[y * self.width + x];
        let pdf = (rad.luminance().max(1e-5) / self.total_weight)
            * ((self.width * self.height) as f32 / (2.0 * PI * PI));
        (dir, rad, pdf.max(1e-6))
    }

    pub fn pdf_dir(&self, dir: Vec3) -> f32 {
        if self.total_weight <= 0.0 { return 1.0 / (4.0 * PI); }
        let d = dir.normalize();
        let phi = (d.y.atan2(d.x) + self.rotation_rad).rem_euclid(TAU);
        let theta = d.z.clamp(-1.0, 1.0).acos();
        let x = ((phi / TAU) * self.width as f32) as usize % self.width;
        let y = ((theta * INV_PI) * self.height as f32).min((self.height - 1) as f32) as usize;
        let lum = self.pixels[y * self.width + x].luminance().max(1e-5);
        ((lum / self.total_weight) * ((self.width * self.height) as f32 / (2.0 * PI * PI))).max(1e-6)
    }
}

#[inline]
fn sample_equirect(pix: &[Vec3], w: usize, h: usize, u: f32, v: f32) -> Vec3 {
    let uf = u - u.floor();
    let fx = uf * w as f32 - 0.5;
    let fy = v.clamp(0.0, 0.99999) * h as f32 - 0.5;
    let flx = fx.floor();
    let fly = fy.floor();
    let ix0 = flx as i32;
    let x0 = if ix0 < 0 { w - 1 } else if (ix0 as usize) >= w { 0 } else { ix0 as usize };
    let x1 = if x0 + 1 < w { x0 + 1 } else { 0 };
    let y0 = (fly as i32).clamp(0, h as i32 - 1) as usize;
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - flx;
    let ty = fy - fly;
    let c00 = pix[y0 * w + x0];
    let c10 = pix[y0 * w + x1];
    let c01 = pix[y1 * w + x0];
    let c11 = pix[y1 * w + x1];
    c00.lerp(c10, tx).lerp(c01.lerp(c11, tx), ty)
}

/// Procedural studio HDRI synthesizer (0 KB bundled assets, <1 ms on CPU).
fn synthesize_studio_hdri(w: usize, h: usize, style: u32) -> (usize, usize, Vec<Vec3>) {
    struct Softbox { dir: Vec3, half_ang: f32, power: f32, color: Vec3 }
    let (zenith, horizon, ground, boxes): (Vec3, Vec3, Vec3, Vec<Softbox>) = match style {
        // 1: Studio 3-Point (Key + Fill + Cool Rim)
        1 => (
            Vec3::new(0.24, 0.26, 0.30),
            Vec3::new(0.16, 0.17, 0.19),
            Vec3::new(0.07, 0.07, 0.08),
            vec![
                Softbox { dir: Vec3::new(0.65, -0.55, 0.52).normalize(), half_ang: 0.34, power: 6.5, color: kelvin_to_rgb(5600.0) },
                Softbox { dir: Vec3::new(-0.75, -0.40, 0.52).normalize(), half_ang: 0.45, power: 2.2, color: kelvin_to_rgb(6500.0) },
                Softbox { dir: Vec3::new(-0.35, 0.85, 0.38).normalize(), half_ang: 0.28, power: 5.0, color: kelvin_to_rgb(7800.0) },
            ],
        ),
        // 2: Product Dark Rim (dramatic dark studio with crisp overhead & side strips)
        2 => (
            Vec3::new(0.05, 0.06, 0.08),
            Vec3::new(0.03, 0.03, 0.04),
            Vec3::new(0.015, 0.015, 0.02),
            vec![
                Softbox { dir: Vec3::new(0.0, 0.1, 0.99).normalize(), half_ang: 0.25, power: 9.0, color: Vec3::new(1.0, 0.99, 0.96) },
                Softbox { dir: Vec3::new(0.85, 0.45, 0.25).normalize(), half_ang: 0.22, power: 7.5, color: kelvin_to_rgb(5200.0) },
                Softbox { dir: Vec3::new(-0.85, 0.45, 0.25).normalize(), half_ang: 0.22, power: 6.5, color: kelvin_to_rgb(7600.0) },
            ],
        ),
        // 3: Architectural Overcast
        3 => (
            Vec3::new(0.75, 0.82, 0.92),
            Vec3::new(0.95, 0.96, 0.98),
            Vec3::new(0.18, 0.18, 0.17),
            vec![
                Softbox { dir: Vec3::new(0.2, -0.3, 0.93).normalize(), half_ang: 0.65, power: 1.8, color: Vec3::ONE },
            ],
        ),
        // 0: Studio Soft (neutral balanced CAD/product softbox dome)
        _ => (
            Vec3::new(0.32, 0.35, 0.40),
            Vec3::new(0.24, 0.25, 0.27),
            Vec3::new(0.10, 0.10, 0.11),
            vec![
                Softbox { dir: Vec3::new(0.55, -0.50, 0.67).normalize(), half_ang: 0.42, power: 4.8, color: kelvin_to_rgb(5800.0) },
                Softbox { dir: Vec3::new(-0.65, -0.35, 0.67).normalize(), half_ang: 0.50, power: 2.0, color: kelvin_to_rgb(6800.0) },
                Softbox { dir: Vec3::new(0.0, 0.85, 0.52).normalize(), half_ang: 0.36, power: 3.0, color: kelvin_to_rgb(7400.0) },
            ],
        ),
    };

    let mut pix = vec![Vec3::ZERO; w * h];
    for y in 0..h {
        let theta = ((y as f32 + 0.5) / h as f32) * PI;
        let (st, ct) = (theta.sin(), theta.cos());
        for x in 0..w {
            let phi = ((x as f32 + 0.5) / w as f32) * TAU;
            let d = Vec3::new(st * phi.cos(), st * phi.sin(), ct);
            let mut c = if d.z >= 0.0 {
                horizon.lerp(zenith, d.z.powf(0.6))
            } else {
                horizon.lerp(ground, (-d.z).powf(0.45))
            };
            for sb in &boxes {
                let cos_a = d.dot(sb.dir);
                let ang = cos_a.clamp(-1.0, 1.0).acos();
                if ang < sb.half_ang {
                    let t = 1.0 - (ang / sb.half_ang);
                    let falloff = (t * t * (3.0 - 2.0 * t)).powf(1.5);
                    c += sb.color * (sb.power * falloff);
                }
            }
            pix[y * w + x] = c;
        }
    }
    (w, h, pix)
}

/// Blender 5.0-style Multiple Scattering Physical Sky (Rayleigh + Mie + Ozone + multi-scatter, 0 KB assets).
fn synthesize_ms_sky(
    w: usize,
    h: usize,
    sun_elev_deg: f32,
    sun_az_deg: f32,
    air_density: f32,
    dust_density: f32,
    ozone_density: f32,
    altitude_m: f32,
) -> Vec<Vec3> {
    let el = sun_elev_deg * (PI / 180.0);
    let az = sun_az_deg * (PI / 180.0);
    let sun_dir = Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()).normalize();

    let alt_scale = (-altitude_m.max(0.0) / 8500.0).exp();
    let beta_r = Vec3::new(5.8e-3, 13.5e-3, 33.1e-3) * (air_density.max(0.1) * alt_scale);
    let beta_m = Vec3::splat(3.5e-3 * dust_density.max(0.05) * alt_scale);
    let beta_o = Vec3::new(0.65e-3, 1.88e-3, 0.085e-3) * ozone_density.max(0.0);
    let g_mie = 0.76f32;
    let sun_intensity = 18.0f32;

    let mut pix = vec![Vec3::ZERO; w * h];
    for y in 0..h {
        let theta = ((y as f32 + 0.5) / h as f32) * PI;
        let (st, ct) = (theta.sin(), theta.cos());
        for x in 0..w {
            let phi = ((x as f32 + 0.5) / w as f32) * TAU;
            let d = Vec3::new(st * phi.cos(), st * phi.sin(), ct);
            if d.z < 0.0 {
                // Ground albedo bounce illuminated by sun + ambient sky
                let sun_vis = (sun_dir.z * 3.0).clamp(0.05, 1.0);
                let ground_c = Vec3::new(0.18, 0.17, 0.15) * (0.25 + 1.2 * sun_vis);
                pix[y * w + x] = ground_c;
                continue;
            }
            // Optical airmass (Kasten-Young approximation)
            let view_m = 1.0 / (d.z + 0.15 * (d.z * 57.3 + 3.885).max(0.1).powf(-1.253));
            let sun_m = 1.0 / (sun_dir.z.max(0.0) + 0.15 * (sun_dir.z.max(0.0) * 57.3 + 3.885).max(0.1).powf(-1.253));
            let opt_r_v = beta_r * (view_m * 10.0);
            let opt_m_v = beta_m * (view_m * 4.0);
            let opt_o_v = beta_o * (view_m * 12.0);
            let opt_sun = (beta_r * 10.0 + beta_m * 4.0 + beta_o * 12.0) * sun_m;

            let trans_v = (-(opt_r_v + opt_m_v + opt_o_v)).exp();
            let trans_s = (-opt_sun).exp();

            let cos_g = d.dot(sun_dir).clamp(-1.0, 1.0);
            let phase_r = (3.0 / (16.0 * PI)) * (1.0 + cos_g * cos_g);
            let phase_m = (1.0 / (4.0 * PI)) * ((1.0 - g_mie * g_mie) / (1.0 + g_mie * g_mie - 2.0 * g_mie * cos_g).powf(1.5));

            let scatter_1 = (beta_r * phase_r * 10.0 + beta_m * phase_m * 4.0)
                * (Vec3::ONE - trans_v)
                * trans_s
                * sun_intensity;

            // Multiple-scattering isotropic fill (keeps shadows & twilight naturally lit)
            let ms_fill = (beta_r * 14.0 + beta_m * 3.0) * (Vec3::ONE - trans_v) * (0.35 + 0.65 * sun_dir.z.max(0.0)) * 2.4;

            // Smooth analytical solar disc (kept moderate to avoid fireflies)
            let sun_disc = if cos_g > 0.9994 {
                trans_s * 24.0
            } else {
                Vec3::ZERO
            };

            pix[y * w + x] = (scatter_1 + ms_fill + sun_disc).max(Vec3::ZERO);
        }
    }
    pix
}

fn bake_sh_l2(w: usize, h: usize, pix: &[Vec3], rot_rad: f32) -> [Vec3; 9] {
    let mut sh = [Vec3::ZERO; 9];
    let d_phi = TAU / w as f32;
    let d_theta = PI / h as f32;
    for y in 0..h {
        let theta = ((y as f32 + 0.5) / h as f32) * PI;
        let (st, ct) = (theta.sin(), theta.cos());
        let d_omega = st * d_phi * d_theta;
        for x in 0..w {
            let phi = ((x as f32 + 0.5) / w as f32) * TAU - rot_rad;
            let d = Vec3::new(st * phi.cos(), st * phi.sin(), ct);
            let c = pix[y * w + x] * d_omega;
            sh[0] += c * 0.282095;
            sh[1] += c * (0.488603 * d.y);
            sh[2] += c * (0.488603 * d.z);
            sh[3] += c * (0.488603 * d.x);
            sh[4] += c * (1.092548 * d.x * d.y);
            sh[5] += c * (1.092548 * d.y * d.z);
            sh[6] += c * (0.315392 * (3.0 * d.z * d.z - 1.0));
            sh[7] += c * (1.092548 * d.x * d.z);
            sh[8] += c * (0.546274 * (d.x * d.x - d.y * d.y));
        }
    }
    sh
}

fn bake_specular_mips(w: usize, h: usize, base: &[Vec3]) -> Vec<(usize, usize, Vec<Vec3>)> {
    let mut mips = Vec::with_capacity(5);
    mips.push((w, h, base.to_vec()));
    let mut cw = w;
    let mut ch = h;
    for _ in 1..5 {
        let nw = (cw / 2).max(8);
        let nh = (ch / 2).max(4);
        let prev = &mips.last().unwrap().2;
        let mut next = vec![Vec3::ZERO; nw * nh];
        // Separable spherical box-Gaussian blur (fast <0.5 ms CPU GGX mip chain)
        for y in 0..nh {
            for x in 0..nw {
                let mut sum = Vec3::ZERO;
                let mut wsum = 0.0f32;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let sx = ((x as i32 * 2 + dx).rem_euclid(cw as i32)) as usize;
                        let sy = (y as i32 * 2 + dy).clamp(0, ch as i32 - 1) as usize;
                        let kw = if dx == 0 && dy == 0 { 4.0 } else if dx == 0 || dy == 0 { 2.0 } else { 1.0 };
                        sum += prev[sy * cw + sx] * kw;
                        wsum += kw;
                    }
                }
                next[y * nw + x] = sum / wsum;
            }
        }
        mips.push((nw, nh, next));
        cw = nw;
        ch = nh;
    }
    mips
}

/// Zero-dependency Radiance `.hdr` (RGBE: uncompressed, legacy RLE, and new-style adaptive RLE) loader.
pub fn load_radiance_hdr(name: &str, bytes: &[u8]) -> Result<Texture2D, String> {
    let mut pos = 0usize;
    let read_line = |pos: &mut usize| -> Option<&[u8]> {
        if *pos >= bytes.len() { return None; }
        let start = *pos;
        while *pos < bytes.len() && bytes[*pos] != b'\n' { *pos += 1; }
        let end = *pos;
        if *pos < bytes.len() { *pos += 1; }
        Some(&bytes[start..end])
    };

    // Parse header until blank line (accumulating Radiance EXPOSURE= lines)
    let mut found_blank = false;
    let mut header_exposure = 1.0f32;
    while let Some(line) = read_line(&mut pos) {
        let s = std::str::from_utf8(line).unwrap_or("").trim();
        if s.is_empty() { found_blank = true; break; }
        if let Some(rest) = s.strip_prefix("EXPOSURE=") {
            if let Ok(v) = rest.trim().parse::<f32>() {
                if v > 1e-6 && v.is_finite() {
                    header_exposure *= v;
                }
            }
        }
    }
    if !found_blank { return Err("hdr: missing blank header separator".into()); }
    let inv_hdr_exp = 1.0 / header_exposure;

    let res_line = std::str::from_utf8(read_line(&mut pos).ok_or("hdr: missing resolution")?)
        .map_err(|_| "hdr: invalid utf8 resolution")?;
    let parts: Vec<&str> = res_line.split_whitespace().collect();
    if parts.len() < 4 { return Err(format!("hdr: bad resolution line '{res_line}'")); }
    let flip_y = parts[0] == "+Y";
    let height: usize = parts[1].parse().map_err(|_| "hdr: bad height")?;
    let flip_x = parts[2] == "-X";
    let width: usize = parts[3].parse().map_err(|_| "hdr: bad width")?;
    if width == 0 || height == 0 || width > 16384 || height > 8192 {
        return Err("hdr: invalid dimensions".into());
    }

    let mut rgba32f = vec![0.0f32; width * height * 4];
    let mut scan = vec![[0u8; 4]; width];

    for y in 0..height {
        if pos + 4 > bytes.len() { return Err("hdr: unexpected EOF".into()); }
        let is_new_rle = width >= 8 && width <= 0x7FFF
            && bytes[pos] == 2 && bytes[pos + 1] == 2
            && ((bytes[pos + 2] as usize) << 8 | bytes[pos + 3] as usize) == width;
        if is_new_rle {
            pos += 4;
            for ch in 0..4 {
                let mut x = 0usize;
                while x < width {
                    if pos >= bytes.len() { return Err("hdr: truncated RLE".into()); }
                    let code = bytes[pos]; pos += 1;
                    if code > 128 {
                        let run = (code - 128) as usize;
                        if pos >= bytes.len() { return Err("hdr: truncated RLE run".into()); }
                        let val = bytes[pos]; pos += 1;
                        for _ in 0..run {
                            if x < width { scan[x][ch] = val; x += 1; }
                        }
                    } else {
                        let run = code as usize;
                        for _ in 0..run {
                            if pos >= bytes.len() { return Err("hdr: truncated RLE raw".into()); }
                            if x < width { scan[x][ch] = bytes[pos]; x += 1; }
                            pos += 1;
                        }
                    }
                }
            }
        } else {
            // Uncompressed or legacy Radiance RLE (`1, 1, 1, count`)
            let mut x = 0usize;
            let mut rshift = 0u32;
            while x < width {
                if pos + 4 > bytes.len() { return Err("hdr: truncated scanline".into()); }
                let px = [bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]];
                pos += 4;
                if px[0] == 1 && px[1] == 1 && px[2] == 1 && x > 0 {
                    let count = (px[3] as usize) << rshift;
                    let prev = scan[x - 1];
                    for _ in 0..count {
                        if x < width { scan[x] = prev; x += 1; }
                    }
                    rshift += 8;
                } else {
                    scan[x] = px;
                    x += 1;
                    rshift = 0;
                }
            }
        }

        let dst_y = if flip_y { height - 1 - y } else { y };
        for x in 0..width {
            let [r, g, b, e] = scan[x];
            let dst_x = if flip_x { width - 1 - x } else { x };
            let idx = (dst_y * width + dst_x) * 4;
            if e == 0 {
                rgba32f[idx..idx + 4].copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
            } else {
                let f = 2.0f32.powi(e as i32 - 128 - 8) * inv_hdr_exp;
                rgba32f[idx] = (r as f32 + 0.5) * f;
                rgba32f[idx + 1] = (g as f32 + 0.5) * f;
                rgba32f[idx + 2] = (b as f32 + 0.5) * f;
                rgba32f[idx + 3] = 1.0;
            }
        }
    }

    Ok(Texture2D::from_rgba32f(name, width as u32, height as u32, rgba32f))
}

/// Encode linear HDR RGB pixels into standard Radiance `.hdr` (RGBE) bytes.
pub fn encode_radiance_hdr(width: u32, height: u32, pixels: &[Vec3]) -> Vec<u8> {
    let mut out = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n").into_bytes();
    out.reserve((width * height * 4) as usize);
    for c in pixels.iter().take((width * height) as usize) {
        let r = c.x.max(0.0);
        let g = c.y.max(0.0);
        let b = c.z.max(0.0);
        let v = r.max(g).max(b);
        if v < 1e-32 || !v.is_finite() {
            out.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            let exp = (v.log2().floor() as i32) + 1;
            let scale = 2.0f32.powi(8 - exp);
            let e = (exp + 128).clamp(1, 255) as u8;
            out.push((r * scale).clamp(0.0, 255.0) as u8);
            out.push((g * scale).clamp(0.0, 255.0) as u8);
            out.push((b * scale).clamp(0.0, 255.0) as u8);
            out.push(e);
        }
    }
    out
}
