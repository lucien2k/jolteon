use crate::{srgb_to_linear, Vec4};
use std::sync::{Arc, OnceLock};

#[inline(always)]
fn srgb_u8_to_linear(v: u8) -> f32 {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    let tbl = LUT.get_or_init(|| {
        let mut a = [0.0f32; 256];
        for i in 0..256 {
            a[i] = srgb_to_linear(i as f32 * (1.0 / 255.0));
        }
        a
    });
    tbl[v as usize]
}

/// 2D Texture stored in linear f32 RGBA or compact sRGB/linear u8 RGBA (O(1) CoW via `Arc`).
#[derive(Clone, Debug)]
pub struct Texture2D {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub is_srgb: bool,
    /// Interleaved RGBA8 (`width * height * 4`), shared via `Arc` for O(1) scene snapshots & dedup.
    pub rgba8: Arc<Vec<u8>>,
    /// Optional HDR linear f32 RGBA (`width * height * 4`). When non-empty, overrides `rgba8`.
    pub rgba32f: Arc<Vec<f32>>,
}

impl Texture2D {
    pub fn from_rgba8(name: impl Into<String>, width: u32, height: u32, rgba8: Vec<u8>, is_srgb: bool) -> Self {
        Self {
            name: name.into(),
            width,
            height,
            is_srgb,
            rgba8: Arc::new(rgba8),
            rgba32f: Arc::new(Vec::new()),
        }
    }

    pub fn from_shared_rgba8(
        name: impl Into<String>,
        width: u32,
        height: u32,
        rgba8: Arc<Vec<u8>>,
        is_srgb: bool,
    ) -> Self {
        Self {
            name: name.into(),
            width,
            height,
            is_srgb,
            rgba8,
            rgba32f: Arc::new(Vec::new()),
        }
    }

    pub fn from_rgba32f(name: impl Into<String>, width: u32, height: u32, rgba32f: Vec<f32>) -> Self {
        Self {
            name: name.into(),
            width,
            height,
            is_srgb: false,
            rgba8: Arc::new(Vec::new()),
            rgba32f: Arc::new(rgba32f),
        }
    }

    #[inline(always)]
    fn fetch(&self, x: u32, y: u32) -> Vec4 {
        let idx = ((y * self.width + x) * 4) as usize;
        if !self.rgba32f.is_empty() {
            Vec4::new(
                self.rgba32f[idx],
                self.rgba32f[idx + 1],
                self.rgba32f[idx + 2],
                self.rgba32f[idx + 3],
            )
        } else {
            let a = self.rgba8[idx + 3] as f32 * (1.0 / 255.0);
            if self.is_srgb {
                Vec4::new(
                    srgb_u8_to_linear(self.rgba8[idx]),
                    srgb_u8_to_linear(self.rgba8[idx + 1]),
                    srgb_u8_to_linear(self.rgba8[idx + 2]),
                    a,
                )
            } else {
                const INV255: f32 = 1.0 / 255.0;
                Vec4::new(
                    self.rgba8[idx] as f32 * INV255,
                    self.rgba8[idx + 1] as f32 * INV255,
                    self.rgba8[idx + 2] as f32 * INV255,
                    a,
                )
            }
        }
    }

    /// Bilinear repeat sample in `[0, 1] × [0, 1]`.
    #[inline]
    pub fn sample_bilinear(&self, u: f32, v: f32) -> Vec4 {
        if self.width == 0 || self.height == 0 {
            return Vec4::new(1.0, 1.0, 1.0, 1.0);
        }
        let u = u.rem_euclid(1.0);
        let v = v.rem_euclid(1.0);
        let fx = u * self.width as f32 - 0.5;
        let fy = v * self.height as f32 - 0.5;
        let x0 = (fx.floor() as i32).rem_euclid(self.width as i32) as u32;
        let y0 = (fy.floor() as i32).rem_euclid(self.height as i32) as u32;
        let x1 = (x0 + 1) % self.width;
        let y1 = (y0 + 1) % self.height;
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();

        let c00 = self.fetch(x0, y0);
        let c10 = self.fetch(x1, y0);
        let c01 = self.fetch(x0, y1);
        let c11 = self.fetch(x1, y1);

        let lerp4 = |a: Vec4, b: Vec4, t: f32| Vec4::new(
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.z + (b.z - a.z) * t,
            a.w + (b.w - a.w) * t,
        );
        lerp4(lerp4(c00, c10, tx), lerp4(c01, c11, tx), ty)
    }
}
