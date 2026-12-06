//! Sample the deformed skin in model-space metres, including the exact clip endpoint.
use crate::{animation, mesh, model::*, playback::frame_count, skin_matrices, skinned_position};
use glam::Vec3;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    fps: u16,
    #[serde(default)]
    vertices: Vec<usize>,
    #[serde(default)]
    regions: BTreeMap<String, Vec<usize>>,
}

pub fn sample(asset: &Asset, name: &str, clip: &str, request: Request) -> Result<Value> {
    let mesh = mesh(asset, name)?;
    let duration = animation::duration(asset.clips.get(clip).ok_or("unknown clip")?);
    let intervals = frame_count(duration, request.fps)?;
    let count = if duration == 0. { 1 } else { intervals + 1 };
    if u64::from(count) * (request.regions.len() as u64 + 1) > 1_000_000 {
        return Err("batch exceeds one million surface bounds".into());
    }
    if request.vertices.iter().any(|&v| v >= mesh.positions.len())
        || u64::from(count) * request.vertices.len() as u64 > 1_000_000
    {
        return Err("invalid or oversized surface vertex sample".into());
    }
    for (region, vertices) in &request.regions {
        if region.is_empty()
            || vertices.is_empty()
            || vertices.iter().any(|&i| i >= mesh.positions.len())
        {
            return Err(format!("invalid vertex selection for region '{region}'"));
        }
    }
    let mut faces = Vec::new();
    for face in mesh.faces.values() {
        for tri in face.triangles(&mesh.positions)? {
            faces.push(tri.map(|i| face.vertices[i]));
        }
    }
    let mut frames = Vec::with_capacity(count as usize);
    let mut positions = vec![Vec3::ZERO; mesh.positions.len()];
    for tick in 0..count {
        let time = (tick as f32 / f32::from(request.fps)).min(duration);
        let matrices = skin_matrices(asset, mesh, clip, time, false)?;
        for ((dest, &p), w) in positions.iter_mut().zip(&mesh.positions).zip(&mesh.weights) {
            *dest = skinned_position(p, w, &matrices);
            if !dest.is_finite() {
                return Err(format!("nonfinite deformed vertex at {time}s"));
            }
        }
        let signed_volume_m3: f64 = faces
            .iter()
            .map(|tri| {
                let [a, b, c] = tri.map(|i| positions[i].as_dvec3());
                a.dot((b - a).cross(c - a)) / 6.
            })
            .sum();
        let regions: BTreeMap<_, _> = request
            .regions
            .iter()
            .map(|(name, ids)| (name, bounds(ids.iter().map(|&i| positions[i]))))
            .collect();
        let mut row = json!({"seconds":time,"bounds":bounds(positions.iter().copied()),
            "signed_volume_m3":signed_volume_m3,"regions":regions});
        if !request.vertices.is_empty() {
            row["positions"] = json!(request
                .vertices
                .iter()
                .map(|&v| positions[v])
                .collect::<Vec<_>>());
        }
        if !asset.sockets.is_empty() {
            let joints = world_matrices(&animation::sample_bones(asset, clip, time, false)?);
            row["sockets"] = json!(crate::attributes::socket_matrices(
                asset,
                &joints,
                glam::Mat4::IDENTITY
            )?);
        }
        frames.push(row);
    }
    Ok(
        json!({"mesh":name,"clip":clip,"fps":request.fps,"duration_seconds":duration,"frames":frames}),
    )
}

fn bounds(points: impl Iterator<Item = Vec3>) -> Value {
    let (min, max) = points.fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(min, max), p| (min.min(p), max.max(p)),
    );
    json!({"min":min,"max":max})
}
