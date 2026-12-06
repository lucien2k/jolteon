mod rgb;
use crate::{bake, model::*};
use glam::{Vec2, Vec3, Vec4};
use jolteon_cpu::{encode::encode_png_rgba, loaders::decode_image_rgba};
use jolteon_ir::{linear_to_srgb, srgb_to_linear};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};

pub struct Image {
    pub w: usize,
    pub h: usize,
    pub bytes: Vec<u8>,
}
impl Image {
    pub fn decode(b: &[u8]) -> Result<Self> {
        let (w, h, bytes) = decode_image_rgba(b)?;
        Ok(Self {
            w: w as usize,
            h: h as usize,
            bytes,
        })
    }
    pub fn empty(w: usize, h: usize) -> Result<Self> {
        if !(1..=8192).contains(&w) || !(1..=8192).contains(&h) {
            return Err("image dimensions must lie in 1..8192".into());
        }
        Ok(Self {
            w,
            h,
            bytes: vec![0; 4 * w * h],
        })
    }
    pub fn png(&self) -> Vec<u8> {
        encode_png_rgba(self.w as u32, self.h as u32, &self.bytes)
    }
    fn get(&self, x: usize, y: usize) -> Vec4 {
        let i = (y * self.w + x) * 4;
        Vec4::from_array(std::array::from_fn(|k| self.bytes[i + k] as f32 / 255.))
    }
    pub fn set(&mut self, i: usize, v: Vec4) {
        self.bytes[i * 4..i * 4 + 4]
            .copy_from_slice(&v.to_array().map(|v| (v.clamp(0., 1.) * 255.).round() as u8));
    }
    pub fn sample(&self, uv: Vec2, color: bool) -> Vec4 {
        let p = uv * Vec2::new(self.w as f32, self.h as f32) - Vec2::splat(0.5);
        let lo = p.floor();
        let t = p - lo;
        let pixel = |x: i32, y: i32| {
            let v = self.get(
                x.rem_euclid(self.w as i32) as usize,
                y.rem_euclid(self.h as i32) as usize,
            );
            if color {
                v.truncate().map(srgb_to_linear).extend(v.w)
            } else {
                v
            }
        };
        let (x, y) = (lo.x as i32, lo.y as i32);
        pixel(x, y)
            .lerp(pixel(x + 1, y), t.x)
            .lerp(pixel(x, y + 1).lerp(pixel(x + 1, y + 1), t.x), t.y)
    }
    pub fn dilate(&mut self, mut covered: Vec<bool>, pixels: usize) -> Result<()> {
        if pixels > self.w.max(self.h) || covered.len() != self.w * self.h {
            return Err("invalid dilation distance or mask dimensions".into());
        }
        if pixels == 0 {
            return Ok(());
        }
        let mut queue = VecDeque::new();
        let neighbors = |i: usize| {
            [
                (i % self.w > 0).then(|| i - 1),
                (i % self.w + 1 < self.w).then(|| i + 1),
                (i >= self.w).then(|| i - self.w),
                (i + self.w < self.w * self.h).then(|| i + self.w),
            ]
        };
        for (i, &v) in covered.iter().enumerate() {
            if v && neighbors(i).into_iter().flatten().any(|j| !covered[j]) {
                queue.push_back((i, 0));
            }
        }
        while let Some((i, d)) = queue.pop_front() {
            if d == pixels {
                continue;
            }
            for j in neighbors(i).into_iter().flatten() {
                if !covered[j] {
                    self.bytes.copy_within(4 * i..4 * i + 4, 4 * j);
                    covered[j] = true;
                    queue.push_back((j, d + 1));
                }
            }
        }
        Ok(())
    }
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Channel {
    Source { path: String, channel: usize },
    Constant(u8),
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Space {
    Color,
    Linear,
    Normal,
}
#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum Operation {
    Pack {
        channels: Vec<Channel>,
    },
    Resize {
        source: String,
        width: usize,
        height: usize,
        space: Space,
    },
    Dilate {
        source: String,
        pixels: usize,
        uv_mask: Option<Mask>,
    },
    NormalFromHeight {
        source: String,
        channel: usize,
        strength: f32,
    },
    TileCheck {
        source: String,
    },
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mask {
    asset: String,
    mesh: String,
    channel: usize,
}
pub fn command(
    root: &jolteon_io::Dir,
    op: &str,
    mut spec: Value,
) -> Result<(Value, Option<Vec<u8>>)> {
    let object = spec
        .as_object_mut()
        .ok_or("texture spec must be an object")?;
    if object.insert("operation".into(), json!(op)).is_some() {
        return Err("operation comes from command".into());
    }
    let op: Operation = serde_json::from_value(spec).map_err(|e| e.to_string())?;
    let load = |p: &str| Image::decode(&crate::read(root, p)?);
    let image = match op {
        Operation::Pack { channels } => {
            if !(3..=4).contains(&channels.len()) {
                return Err("pack needs three or four output channels".into());
            }
            let mut sources = BTreeMap::new();
            for c in &channels {
                if let Channel::Source { path, channel } = c {
                    if *channel > 3 {
                        return Err("channel index exceeds 3".into());
                    }
                    if !sources.contains_key(path) {
                        sources.insert(path, load(path)?);
                    }
                }
            }
            let first = sources
                .values()
                .next()
                .ok_or("pack requires a source image")?;
            let mut out = Image::empty(first.w, first.h)?;
            if sources.values().any(|im| im.w != out.w || im.h != out.h) {
                return Err("channel dimensions differ".into());
            }
            for (i, px) in out.bytes.chunks_exact_mut(4).enumerate() {
                px[3] = 255;
                for (k, c) in channels.iter().enumerate() {
                    px[k] = match c {
                        Channel::Constant(n) => *n,
                        Channel::Source { path, channel } => sources[path].bytes[4 * i + channel],
                    };
                }
            }
            if channels.len() == 3 {
                return Ok((
                    json!({"width":out.w,"height":out.h,"channels":3}),
                    Some(rgb::encode(&out)?),
                ));
            }
            out
        }
        Operation::Resize {
            source,
            width,
            height,
            space,
        } => resize(&load(&source)?, width, height, space)?,
        Operation::Dilate {
            source,
            pixels,
            uv_mask,
        } => {
            let mut im = load(&source)?;
            let mask = if let Some(mask) = uv_mask {
                let a = crate::audit_source(root, &mask.asset, true)?;
                let m = crate::mesh(&a, &mask.mesh)?;
                let mut occupied = vec![false; im.w * im.h];
                for f in m.faces.values() {
                    let uv = f.uv.get(mask.channel).ok_or("missing mask channel")?;
                    for t in f.triangles(&m.positions)? {
                        bake::raster_rect(t.map(|i| uv[i]), im.w, im.h, |i, _| occupied[i] = true);
                    }
                }
                occupied
            } else {
                im.bytes.chunks_exact(4).map(|p| p[3] > 0).collect()
            };
            im.dilate(mask, pixels)?;
            im
        }
        Operation::NormalFromHeight {
            source,
            channel,
            strength,
        } => {
            if channel > 3 || !strength.is_finite() {
                return Err("invalid height channel or strength".into());
            }
            let im = load(&source)?;
            let mut out = Image::empty(im.w, im.h)?;
            for y in 0..im.h {
                for x in 0..im.w {
                    let dx = im.get((x + 1) % im.w, y)[channel]
                        - im.get((x + im.w - 1) % im.w, y)[channel];
                    let dy = im.get(x, (y + 1) % im.h)[channel]
                        - im.get(x, (y + im.h - 1) % im.h)[channel];
                    let n = Vec3::new(-dx * strength * 0.5, -dy * strength * 0.5, 1.).normalize()
                        * 0.5
                        + 0.5;
                    out.set(y * im.w + x, n.extend(1.));
                }
            }
            out
        }
        Operation::TileCheck { source } => {
            let im = load(&source)?;
            let stats = |pairs: Vec<(Vec4, Vec4)>| {
                let mut maximum = Vec4::ZERO;
                let mut sum = Vec4::ZERO;
                for (a, b) in &pairs {
                    let delta = (*a - *b).abs();
                    maximum = maximum.max(delta);
                    sum += delta;
                }
                json!({"max":maximum,"mean":sum/pairs.len() as f32})
            };
            return Ok((
                json!({"horizontal":stats((0..im.h).map(|y|(im.get(0,y),im.get(im.w-1,y))).collect()),"vertical":stats((0..im.w).map(|x|(im.get(x,0),im.get(x,im.h-1))).collect())}),
                None,
            ));
        }
    };
    Ok((json!({"width":image.w,"height":image.h}), Some(image.png())))
}

fn weights(i: usize, src: usize, dst: usize) -> Vec<(usize, f32)> {
    let scale = src as f32 / dst as f32;
    let lo = i as f32 * scale;
    if src <= dst {
        let p = lo + (scale - 1.) * 0.5;
        let a = p.floor();
        let t = p - a;
        return [(a, 1. - t), (a + 1., t)]
            .map(|(x, v)| (x.clamp(0., (src - 1) as f32) as usize, v))
            .to_vec();
    }
    let hi = (i + 1) as f32 * scale;
    (lo.floor() as usize..(hi.ceil() as usize).min(src))
        .map(|x| (x, (hi.min((x + 1) as f32) - lo.max(x as f32)) / scale))
        .collect()
}
fn resize(im: &Image, w: usize, h: usize, space: Space) -> Result<Image> {
    let mut out = Image::empty(w, h)?;
    let xs = (0..w).map(|i| weights(i, im.w, w)).collect::<Vec<_>>();
    for y in 0..h {
        let ys = weights(y, im.h, h);
        for (x, wx) in xs.iter().enumerate() {
            let mut sum = Vec4::ZERO;
            for &(sy, wy) in &ys {
                for &(sx, w) in wx {
                    let p = im.get(sx, sy);
                    let rgb = match space {
                        Space::Color => p.truncate().map(srgb_to_linear) * p.w,
                        Space::Normal => p.truncate() * 2. - 1.,
                        Space::Linear => p.truncate(),
                    };
                    sum += rgb.extend(p.w) * (w * wy);
                }
            }
            let rgb = match space {
                Space::Color => (sum.truncate() / sum.w.max(1e-10)).map(linear_to_srgb),
                Space::Normal => sum.truncate().try_normalize().unwrap_or(Vec3::Z) * 0.5 + 0.5,
                Space::Linear => sum.truncate(),
            };
            out.set(y * w + x, rgb.extend(sum.w));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shrinking_colour_filters_premultiplied_linear_light() {
        let mut im = Image::empty(2, 1).unwrap();
        im.bytes.copy_from_slice(&[255, 0, 0, 0, 0, 255, 0, 255]);
        assert_eq!(
            resize(&im, 1, 1, Space::Color).unwrap().bytes,
            [0, 255, 0, 128]
        );
        assert_eq!(
            resize(&im, 1, 1, Space::Linear).unwrap().bytes,
            [128, 128, 0, 128]
        );
        im.bytes
            .copy_from_slice(&[0, 0, 0, 255, 255, 255, 255, 255]);
        assert_eq!(
            resize(&im, 1, 1, Space::Color).unwrap().bytes,
            [188, 188, 188, 255]
        );
    }

    #[test]
    fn shrinking_normals_renormalizes_the_average_direction() {
        let mut im = Image::empty(2, 1).unwrap();
        im.bytes
            .copy_from_slice(&[255, 128, 128, 255, 128, 255, 128, 255]);
        assert_eq!(
            resize(&im, 1, 1, Space::Normal).unwrap().bytes,
            [218, 218, 128, 255]
        );
    }
}
