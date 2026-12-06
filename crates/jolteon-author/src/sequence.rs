//! Review consecutive clips on a fixed stage with continuous actor travel.
use crate::{
    animation,
    model::*,
    playback::{self, FrameRenderer, Preview},
};
use jolteon_io::ResourceDir;
use jolteon_ir::{Aabb, Vec3};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::Write;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    fps: u16,
    size: u32,
    view: String,
    clips: Vec<String>,
    pub stage: Option<String>,
    follow_joint: Option<String>,
}

fn render_axes(v: glam::Vec3) -> Vec3 {
    Vec3::new(v.x, -v.z, v.y)
}
fn translated(box_: Aabb, offset: Vec3) -> Aabb {
    Aabb::new(box_.min + offset, box_.max + offset)
}

pub fn render(
    asset: &Asset,
    mesh: &str,
    options: &Options,
    dir: &ResourceDir,
    stage: Option<&[u8]>,
    file: impl Write,
    warnings: &mut Vec<Value>,
) -> Result<Value> {
    let preview = Preview::new(options.fps, &options.view, options.size)?;
    if options.clips.is_empty() {
        return Err("a sequence requires at least one clip".into());
    }
    let follow = options
        .follow_joint
        .as_deref()
        .map(|n| animation::joint_index(asset, n))
        .transpose()?;
    let mut spans = Vec::new();
    let mut total = 0.0_f64;
    let mut offset = glam::Vec3::ZERO;
    for name in &options.clips {
        let duration = animation::duration(
            asset
                .clips
                .get(name)
                .ok_or_else(|| format!("unknown clip '{name}'"))?,
        );
        spans.push((total, duration, name, offset));
        total += f64::from(duration);
        if let Some(value) = asset
            .clip_extras
            .get(name)
            .and_then(|v| v.get("actorTravelMeters"))
        {
            let travel: glam::Vec3 = serde_json::from_value(value.clone())
                .map_err(|e| format!("{name} actorTravelMeters: {e}"))?;
            if !travel.is_finite() {
                return Err(format!("nonfinite travel on {name}"));
            }
            offset += travel;
        }
    }
    let count = if total == 0. {
        1
    } else {
        playback::frame_count(total as f32, options.fps)? + 1
    };
    let mut samples = Vec::with_capacity(count as usize);
    let mut bounds = Aabb::EMPTY;
    for i in 0..count {
        let seconds = if i + 1 == count {
            total
        } else {
            f64::from(i) / f64::from(options.fps)
        };
        let clip_index = spans
            .partition_point(|span| span.0 <= seconds)
            .saturating_sub(1);
        let (start, duration, name, offset) = spans[clip_index];
        let t = ((seconds - start) as f32).clamp(0., duration);
        let mut frame = Aabb::EMPTY;
        playback::grow_bounds(asset, mesh, name, t, false, &mut frame)?;
        let focus = if let Some(j) = follow {
            let pose = animation::sample_bones(asset, name, t, false)?;
            render_axes(offset + world_matrices(&pose)[j].w_axis.truncate() - asset.pivot)
        } else {
            Vec3::ZERO
        };
        bounds.grow_aabb(translated(frame, render_axes(offset) - focus));
        samples.push((name, t, offset, focus));
    }
    let mut enc = png::Encoder::new(file, options.size, options.size);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_animated(count, 1).map_err(|e| e.to_string())?;
    enc.set_frame_delay(1, options.fps)
        .map_err(|e| e.to_string())?;
    let mut writer = enc.write_header().map_err(|e| e.to_string())?;
    for (i, (name, t, offset, focus)) in samples.into_iter().enumerate() {
        let renderer = FrameRenderer {
            asset,
            mesh,
            preview,
            bounds: translated(bounds, focus),
            dir,
        };
        let pixels = renderer.staged_frame(name, t, false, offset, stage, warnings)?;
        if i + 2 == count as usize {
            let last = total - i as f64 / f64::from(options.fps);
            if last > 0. && last < f64::from(1) / f64::from(options.fps) {
                let ticks = (last * 65535.).round().max(1.) as u16;
                writer
                    .set_frame_delay(ticks, 65535)
                    .map_err(|e| e.to_string())?;
            }
        } else {
            writer
                .set_frame_delay(1, options.fps)
                .map_err(|e| e.to_string())?;
        }
        writer
            .write_image_data(&pixels)
            .map_err(|e| e.to_string())?;
    }
    writer.finish().map_err(|e| e.to_string())?;
    Ok(
        json!({"clips":options.clips,"frames":count,"duration_seconds":total,"fps":options.fps,
              "travel_m":offset,"follow_joint":options.follow_joint}),
    )
}
