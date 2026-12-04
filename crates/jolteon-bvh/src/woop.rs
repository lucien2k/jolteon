//! Woop, Benthin & Wald (2013) Watertight Ray-Triangle Intersection on 4-wide `Tri4SoA`.

use crate::F32x4;
use jolteon_ir::{Ray, Vec3};

pub const INVALID_PRIM: u32 = u32::MAX;

/// Precomputed per-ray shear & axis-permutation constants (computed once per ray, ~15 cycles).
#[derive(Clone, Copy, Debug)]
pub struct WoopRay {
    pub origin: Vec3,
    pub dir: Vec3,
    pub inv_dir: Vec3,
    pub t_min: f32,
    pub octant: usize,
    pub kx: usize,
    pub ky: usize,
    pub kz: usize,
    pub sx: f32,
    pub sy: f32,
    pub sz: f32,
}

impl WoopRay {
    #[inline(always)]
    pub fn from_ray(r: &Ray) -> Self {
        let d = r.dir;
        let ax = d.x.abs();
        let ay = d.y.abs();
        let az = d.z.abs();
        let kz = if ax >= ay && ax >= az { 0 } else if ay >= az { 1 } else { 2 };
        let mut kx = (kz + 1) % 3;
        let mut ky = (kx + 1) % 3;
        if d.axis(kz) < 0.0 {
            core::mem::swap(&mut kx, &mut ky);
        }
        let sz = 1.0 / d.axis(kz);
        let sx = d.axis(kx) * sz;
        let sy = d.axis(ky) * sz;
        let safe_inv = |v: f32| if v.abs() > 1e-20 { 1.0 / v } else { 1e20_f32.copysign(v) };
        let inv_dir = Vec3::new(safe_inv(d.x), safe_inv(d.y), safe_inv(d.z));
        let octant = ((d.x < 0.0) as usize) << 2
            | ((d.y < 0.0) as usize) << 1
            | ((d.z < 0.0) as usize);
        Self {
            origin: r.origin,
            dir: d,
            inv_dir,
            t_min: r.t_min,
            octant,
            kx,
            ky,
            kz,
            sx,
            sy,
            sz,
        }
    }
}

/// SoA 4-Triangle Leaf (160 B aligned) for branchless 4-wide Woop (2013) watertight intersection.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub struct Tri4SoA {
    pub v0x: [f32; 4], pub v0y: [f32; 4], pub v0z: [f32; 4],
    pub v1x: [f32; 4], pub v1y: [f32; 4], pub v1z: [f32; 4],
    pub v2x: [f32; 4], pub v2y: [f32; 4], pub v2z: [f32; 4],
    pub prim_id: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<Tri4SoA>() == 160);

#[derive(Clone, Copy, Debug)]
pub struct TriHit {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    pub prim_id: u32,
}

impl Tri4SoA {
    pub fn empty() -> Self {
        Self {
            v0x: [0.0; 4], v0y: [0.0; 4], v0z: [0.0; 4],
            v1x: [0.0; 4], v1y: [0.0; 4], v1z: [0.0; 4],
            v2x: [0.0; 4], v2y: [0.0; 4], v2z: [0.0; 4],
            prim_id: [INVALID_PRIM; 4],
        }
    }

    pub fn set_lane(&mut self, lane: usize, p0: Vec3, p1: Vec3, p2: Vec3, prim_id: u32) {
        self.v0x[lane] = p0.x; self.v0y[lane] = p0.y; self.v0z[lane] = p0.z;
        self.v1x[lane] = p1.x; self.v1y[lane] = p1.y; self.v1z[lane] = p1.z;
        self.v2x[lane] = p2.x; self.v2y[lane] = p2.y; self.v2z[lane] = p2.z;
        self.prim_id[lane] = prim_id;
    }

    #[inline(always)]
    fn axis_vec(&self, v_idx: usize, axis: usize) -> F32x4 {
        let arr = match (v_idx, axis) {
            (0, 0) => self.v0x, (0, 1) => self.v0y, (0, _) => self.v0z,
            (1, 0) => self.v1x, (1, 1) => self.v1y, (1, _) => self.v1z,
            (_, 0) => self.v2x, (_, 1) => self.v2y, (_, _) => self.v2z,
        };
        F32x4::from_array(arr)
    }

    /// Watertight 4-wide intersection updating `t_max` on closest hit (pbrt-r4 #29: uses actual ray `t_max`).
    #[inline(always)]
    pub fn intersect(&self, r: &WoopRay, t_max: &mut f32, out_hit: &mut Option<TriHit>) -> bool {
        let ox = F32x4::splat(r.origin.axis(r.kx));
        let oy = F32x4::splat(r.origin.axis(r.ky));
        let oz = F32x4::splat(r.origin.axis(r.kz));
        let sx = F32x4::splat(r.sx);
        let sy = F32x4::splat(r.sy);

        let a_x = self.axis_vec(0, r.kx).sub(ox);
        let a_y = self.axis_vec(0, r.ky).sub(oy);
        let a_z = self.axis_vec(0, r.kz).sub(oz);
        let b_x = self.axis_vec(1, r.kx).sub(ox);
        let b_y = self.axis_vec(1, r.ky).sub(oy);
        let b_z = self.axis_vec(1, r.kz).sub(oz);
        let c_x = self.axis_vec(2, r.kx).sub(ox);
        let c_y = self.axis_vec(2, r.ky).sub(oy);
        let c_z = self.axis_vec(2, r.kz).sub(oz);

        let ax = a_x.sub(sx.mul(a_z));
        let ay = a_y.sub(sy.mul(a_z));
        let bx = b_x.sub(sx.mul(b_z));
        let by = b_y.sub(sy.mul(b_z));
        let cx = c_x.sub(sx.mul(c_z));
        let cy = c_y.sub(sy.mul(c_z));

        // Scaled barycentric edge functions (4-wide SIMD)
        let u_v = cx.mul(by).sub(cy.mul(bx));
        let v_v = ax.mul(cy).sub(ay.mul(cx));
        let w_v = bx.mul(ay).sub(by.mul(ax));

        // 4-wide SIMD early-out: skip scalar unpack entirely when all 4 triangles miss (~90% of leaf visits!)
        let zero = F32x4::splat(0.0);
        let pos_mask = u_v.ge_mask(zero) & v_v.ge_mask(zero) & w_v.ge_mask(zero);
        let neg_mask = u_v.le_mask(zero) & v_v.le_mask(zero) & w_v.le_mask(zero);
        let cand_mask = pos_mask | neg_mask;
        if cand_mask == 0 {
            return false;
        }

        let u = u_v.to_array();
        let v = v_v.to_array();
        let w = w_v.to_array();
        let az_a = a_z.to_array();
        let bz_a = b_z.to_array();
        let cz_a = c_z.to_array();
        let sz_s = r.sz;

        let mut hit_any = false;
        let mut m = cand_mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            let pid = self.prim_id[i];
            if pid == INVALID_PRIM { continue; }
            let mut ui = u[i];
            let mut vi = v[i];
            let mut wi = w[i];
            // Exact f64 watertight fallback when edge function hits 0.0
            if ui == 0.0 || vi == 0.0 || wi == 0.0 {
                let ax_a = ax.to_array(); let ay_a = ay.to_array();
                let bx_a = bx.to_array(); let by_a = by.to_array();
                let cx_a = cx.to_array(); let cy_a = cy.to_array();
                ui = (cx_a[i] as f64 * by_a[i] as f64 - cy_a[i] as f64 * bx_a[i] as f64) as f32;
                vi = (ax_a[i] as f64 * cy_a[i] as f64 - ay_a[i] as f64 * cx_a[i] as f64) as f32;
                wi = (bx_a[i] as f64 * ay_a[i] as f64 - by_a[i] as f64 * ax_a[i] as f64) as f32;
                if (ui < 0.0 || vi < 0.0 || wi < 0.0) && (ui > 0.0 || vi > 0.0 || wi > 0.0) {
                    continue;
                }
            }
            let det = ui + vi + wi;
            if det == 0.0 { continue; }
            let t_scaled = (ui * az_a[i] + vi * bz_a[i] + wi * cz_a[i]) * sz_s;
            if det < 0.0 {
                if t_scaled >= r.t_min * det || t_scaled < (*t_max) * det { continue; }
            } else {
                if t_scaled <= r.t_min * det || t_scaled > (*t_max) * det { continue; }
            }
            let inv_det = 1.0 / det;
            let t = t_scaled * inv_det;
            if t > r.t_min && t < *t_max {
                *t_max = t;
                *out_hit = Some(TriHit {
                    t,
                    u: vi * inv_det,
                    v: wi * inv_det,
                    prim_id: pid,
                });
                hit_any = true;
            }
        }
        hit_any
    }

    /// Fast 4-wide SIMD early-exit occlusion test for shadow rays (0 divisions, exits on first hitting lane).
    #[inline(always)]
    pub fn occluded(&self, r: &WoopRay, t_max: f32) -> bool {
        let ox = F32x4::splat(r.origin.axis(r.kx));
        let oy = F32x4::splat(r.origin.axis(r.ky));
        let oz = F32x4::splat(r.origin.axis(r.kz));
        let sx = F32x4::splat(r.sx);
        let sy = F32x4::splat(r.sy);

        let a_z = self.axis_vec(0, r.kz).sub(oz);
        let b_z = self.axis_vec(1, r.kz).sub(oz);
        let c_z = self.axis_vec(2, r.kz).sub(oz);
        let ax = self.axis_vec(0, r.kx).sub(ox).sub(sx.mul(a_z));
        let ay = self.axis_vec(0, r.ky).sub(oy).sub(sy.mul(a_z));
        let bx = self.axis_vec(1, r.kx).sub(ox).sub(sx.mul(b_z));
        let by = self.axis_vec(1, r.ky).sub(oy).sub(sy.mul(b_z));
        let cx = self.axis_vec(2, r.kx).sub(ox).sub(sx.mul(c_z));
        let cy = self.axis_vec(2, r.ky).sub(oy).sub(sy.mul(c_z));

        let u_v = cx.mul(by).sub(cy.mul(bx));
        let v_v = ax.mul(cy).sub(ay.mul(cx));
        let w_v = bx.mul(ay).sub(by.mul(ax));

        let zero = F32x4::splat(0.0);
        let cand_mask = (u_v.ge_mask(zero) & v_v.ge_mask(zero) & w_v.ge_mask(zero))
            | (u_v.le_mask(zero) & v_v.le_mask(zero) & w_v.le_mask(zero));
        if cand_mask == 0 {
            return false;
        }

        let u = u_v.to_array();
        let v = v_v.to_array();
        let w = w_v.to_array();
        let az_a = a_z.to_array();
        let bz_a = b_z.to_array();
        let cz_a = c_z.to_array();
        let sz_s = r.sz;

        let mut m = cand_mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if self.prim_id[i] == INVALID_PRIM { continue; }
            let ui = u[i];
            let vi = v[i];
            let wi = w[i];
            let det = ui + vi + wi;
            if det == 0.0 { continue; }
            let t_scaled = (ui * az_a[i] + vi * bz_a[i] + wi * cz_a[i]) * sz_s;
            if det < 0.0 {
                if t_scaled < r.t_min * det && t_scaled > t_max * det { return true; }
            } else {
                if t_scaled > r.t_min * det && t_scaled < t_max * det { return true; }
            }
        }
        false
    }
}
