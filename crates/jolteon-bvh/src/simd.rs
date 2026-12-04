//! Portable 4-wide SIMD (`F32x4`) with explicit `aarch64` NEON, `x86_64` SSE2, `wasm32` simd128,
//! and scalar fallback — zero external dependencies.

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod imp {
    use core::arch::aarch64::*;

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct F32x4(pub float32x4_t);

    impl F32x4 {
        #[inline(always)] pub fn splat(v: f32) -> Self { unsafe { Self(vdupq_n_f32(v)) } }
        #[inline(always)] pub fn from_array(a: [f32; 4]) -> Self { unsafe { Self(vld1q_f32(a.as_ptr())) } }
        #[inline(always)] pub fn to_array(self) -> [f32; 4] {
            let mut a = [0.0f32; 4];
            unsafe { vst1q_f32(a.as_mut_ptr(), self.0); }
            a
        }
        #[inline(always)] pub fn add(self, o: Self) -> Self { unsafe { Self(vaddq_f32(self.0, o.0)) } }
        #[inline(always)] pub fn sub(self, o: Self) -> Self { unsafe { Self(vsubq_f32(self.0, o.0)) } }
        #[inline(always)] pub fn mul(self, o: Self) -> Self { unsafe { Self(vmulq_f32(self.0, o.0)) } }
        #[inline(always)] pub fn fma(self, b: Self, c: Self) -> Self { unsafe { Self(vfmaq_f32(c.0, self.0, b.0)) } }
        #[inline(always)] pub fn min(self, o: Self) -> Self { unsafe { Self(vminq_f32(self.0, o.0)) } }
        #[inline(always)] pub fn max(self, o: Self) -> Self { unsafe { Self(vmaxq_f32(self.0, o.0)) } }
        #[inline(always)] pub fn neg(self) -> Self { unsafe { Self(vnegq_f32(self.0)) } }
        #[inline(always)] pub fn abs(self) -> Self { unsafe { Self(vabsq_f32(self.0)) } }
        #[inline(always)] pub fn le_mask(self, o: Self) -> u32 {
            unsafe {
                const WEIGHTS: [u32; 4] = [1, 2, 4, 8];
                let cmp = vcleq_f32(self.0, o.0);
                vaddvq_u32(vandq_u32(cmp, vld1q_u32(WEIGHTS.as_ptr())))
            }
        }
        #[inline(always)] pub fn ge_mask(self, o: Self) -> u32 { o.le_mask(self) }
        #[inline(always)] pub fn lt_mask(self, o: Self) -> u32 {
            unsafe {
                const WEIGHTS: [u32; 4] = [1, 2, 4, 8];
                let cmp = vcltq_f32(self.0, o.0);
                vaddvq_u32(vandq_u32(cmp, vld1q_u32(WEIGHTS.as_ptr())))
            }
        }
        #[inline(always)] pub fn gt_mask(self, o: Self) -> u32 { o.lt_mask(self) }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod imp {
    use core::arch::x86_64::*;

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct F32x4(pub __m128);

    impl F32x4 {
        #[inline(always)] pub fn splat(v: f32) -> Self { unsafe { Self(_mm_set1_ps(v)) } }
        #[inline(always)] pub fn from_array(a: [f32; 4]) -> Self { unsafe { Self(_mm_loadu_ps(a.as_ptr())) } }
        #[inline(always)] pub fn to_array(self) -> [f32; 4] {
            let mut a = [0.0f32; 4];
            unsafe { _mm_storeu_ps(a.as_mut_ptr(), self.0); }
            a
        }
        #[inline(always)] pub fn add(self, o: Self) -> Self { unsafe { Self(_mm_add_ps(self.0, o.0)) } }
        #[inline(always)] pub fn sub(self, o: Self) -> Self { unsafe { Self(_mm_sub_ps(self.0, o.0)) } }
        #[inline(always)] pub fn mul(self, o: Self) -> Self { unsafe { Self(_mm_mul_ps(self.0, o.0)) } }
        #[inline(always)] pub fn fma(self, b: Self, c: Self) -> Self { self.mul(b).add(c) }
        #[inline(always)] pub fn min(self, o: Self) -> Self { unsafe { Self(_mm_min_ps(self.0, o.0)) } }
        #[inline(always)] pub fn max(self, o: Self) -> Self { unsafe { Self(_mm_max_ps(self.0, o.0)) } }
        #[inline(always)] pub fn neg(self) -> Self { Self::splat(0.0).sub(self) }
        #[inline(always)] pub fn abs(self) -> Self {
            unsafe { Self(_mm_andnot_ps(_mm_set1_ps(-0.0), self.0)) }
        }
        #[inline(always)] pub fn le_mask(self, o: Self) -> u32 { unsafe { _mm_movemask_ps(_mm_cmple_ps(self.0, o.0)) as u32 } }
        #[inline(always)] pub fn ge_mask(self, o: Self) -> u32 { unsafe { _mm_movemask_ps(_mm_cmpge_ps(self.0, o.0)) as u32 } }
        #[inline(always)] pub fn lt_mask(self, o: Self) -> u32 { unsafe { _mm_movemask_ps(_mm_cmplt_ps(self.0, o.0)) as u32 } }
        #[inline(always)] pub fn gt_mask(self, o: Self) -> u32 { unsafe { _mm_movemask_ps(_mm_cmpgt_ps(self.0, o.0)) as u32 } }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use core::arch::wasm32::*;

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct F32x4(pub v128);

    impl F32x4 {
        #[inline(always)] pub fn splat(v: f32) -> Self { Self(f32x4_splat(v)) }
        #[inline(always)] pub fn from_array(a: [f32; 4]) -> Self {
            Self(f32x4(a[0], a[1], a[2], a[3]))
        }
        #[inline(always)] pub fn to_array(self) -> [f32; 4] {
            [
                f32x4_extract_lane::<0>(self.0),
                f32x4_extract_lane::<1>(self.0),
                f32x4_extract_lane::<2>(self.0),
                f32x4_extract_lane::<3>(self.0),
            ]
        }
        #[inline(always)] pub fn add(self, o: Self) -> Self { Self(f32x4_add(self.0, o.0)) }
        #[inline(always)] pub fn sub(self, o: Self) -> Self { Self(f32x4_sub(self.0, o.0)) }
        #[inline(always)] pub fn mul(self, o: Self) -> Self { Self(f32x4_mul(self.0, o.0)) }
        #[inline(always)] pub fn fma(self, b: Self, c: Self) -> Self { Self(f32x4_add(f32x4_mul(self.0, b.0), c.0)) }
        #[inline(always)] pub fn min(self, o: Self) -> Self { Self(f32x4_pmin(self.0, o.0)) }
        #[inline(always)] pub fn max(self, o: Self) -> Self { Self(f32x4_pmax(self.0, o.0)) }
        #[inline(always)] pub fn neg(self) -> Self { Self(f32x4_neg(self.0)) }
        #[inline(always)] pub fn abs(self) -> Self { Self(f32x4_abs(self.0)) }
        #[inline(always)] pub fn le_mask(self, o: Self) -> u32 { i32x4_bitmask(f32x4_le(self.0, o.0)) as u32 }
        #[inline(always)] pub fn ge_mask(self, o: Self) -> u32 { i32x4_bitmask(f32x4_ge(self.0, o.0)) as u32 }
        #[inline(always)] pub fn lt_mask(self, o: Self) -> u32 { i32x4_bitmask(f32x4_lt(self.0, o.0)) as u32 }
        #[inline(always)] pub fn gt_mask(self, o: Self) -> u32 { i32x4_bitmask(f32x4_gt(self.0, o.0)) as u32 }
    }
}

#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "wasm32", target_feature = "simd128"),
)))]
mod imp {
    #[derive(Clone, Copy)]
    #[repr(C, align(16))]
    pub struct F32x4(pub [f32; 4]);

    impl F32x4 {
        #[inline(always)] pub fn splat(v: f32) -> Self { Self([v, v, v, v]) }
        #[inline(always)] pub fn from_array(a: [f32; 4]) -> Self { Self(a) }
        #[inline(always)] pub fn to_array(self) -> [f32; 4] { self.0 }
        #[inline(always)] pub fn add(self, o: Self) -> Self { Self([self.0[0]+o.0[0], self.0[1]+o.0[1], self.0[2]+o.0[2], self.0[3]+o.0[3]]) }
        #[inline(always)] pub fn sub(self, o: Self) -> Self { Self([self.0[0]-o.0[0], self.0[1]-o.0[1], self.0[2]-o.0[2], self.0[3]-o.0[3]]) }
        #[inline(always)] pub fn mul(self, o: Self) -> Self { Self([self.0[0]*o.0[0], self.0[1]*o.0[1], self.0[2]*o.0[2], self.0[3]*o.0[3]]) }
        #[inline(always)] pub fn fma(self, b: Self, c: Self) -> Self { Self([self.0[0]*b.0[0]+c.0[0], self.0[1]*b.0[1]+c.0[1], self.0[2]*b.0[2]+c.0[2], self.0[3]*b.0[3]+c.0[3]]) }
        #[inline(always)] pub fn min(self, o: Self) -> Self { Self([self.0[0].min(o.0[0]), self.0[1].min(o.0[1]), self.0[2].min(o.0[2]), self.0[3].min(o.0[3])]) }
        #[inline(always)] pub fn max(self, o: Self) -> Self { Self([self.0[0].max(o.0[0]), self.0[1].max(o.0[1]), self.0[2].max(o.0[2]), self.0[3].max(o.0[3])]) }
        #[inline(always)] pub fn neg(self) -> Self { Self([-self.0[0], -self.0[1], -self.0[2], -self.0[3]]) }
        #[inline(always)] pub fn abs(self) -> Self { Self([self.0[0].abs(), self.0[1].abs(), self.0[2].abs(), self.0[3].abs()]) }
        #[inline(always)] pub fn le_mask(self, o: Self) -> u32 {
            (self.0[0] <= o.0[0]) as u32
                | (((self.0[1] <= o.0[1]) as u32) << 1)
                | (((self.0[2] <= o.0[2]) as u32) << 2)
                | (((self.0[3] <= o.0[3]) as u32) << 3)
        }
        #[inline(always)] pub fn ge_mask(self, o: Self) -> u32 { o.le_mask(self) }
        #[inline(always)] pub fn lt_mask(self, o: Self) -> u32 {
            (self.0[0] < o.0[0]) as u32
                | (((self.0[1] < o.0[1]) as u32) << 1)
                | (((self.0[2] < o.0[2]) as u32) << 2)
                | (((self.0[3] < o.0[3]) as u32) << 3)
        }
        #[inline(always)] pub fn gt_mask(self, o: Self) -> u32 { o.lt_mask(self) }
    }
}

pub use imp::F32x4;
