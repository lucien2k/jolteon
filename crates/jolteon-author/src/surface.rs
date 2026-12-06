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

pub(crate) fn morphed_positions(mesh: &Mesh, weights: &BTreeMap<String, f32>) -> Vec<Vec3> {
    let mut positions = mesh.positions.clone();
    for (name, &w) in weights {
        if w != 0. {
            for (&index, &delta) in &mesh.morphs[name].positions {
                positions[index] += delta * w;
            }
        }
    }
    positions
}

pub(crate) fn positions_at(
    asset: &Asset,
    mesh: &Mesh,
    clip: &str,
    time: f32,
    wrap: bool,
    weights: &BTreeMap<String, f32>,
) -> Result<Vec<Vec3>> {
    let mut positions = morphed_positions(mesh, weights);
    let matrices = skin_matrices(asset, mesh, clip, time, wrap)?;
    for (p, influences) in positions.iter_mut().zip(&mesh.weights) {
        *p = skinned_position(*p, influences, &matrices);
    }
    if positions.iter().any(|p| !p.is_finite()) {
        return Err(format!("nonfinite deformed vertex at {time}s"));
    }
    Ok(positions)
}

pub fn sample(asset: &Asset, name: &str, clip: &str, request: Request) -> Result<Value> {
    let mesh = mesh(asset, name)?;
    let duration = animation::clip_duration(asset, clip)?;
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
    for tick in 0..count {
        let time = (tick as f32 / f32::from(request.fps)).min(duration);
        let weights = animation::sample_weights(asset, name, clip, time, false)?;
        let positions = positions_at(asset, mesh, clip, time, false, &weights)?;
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
        if !weights.is_empty() {
            row["morph_weights"] = json!(weights);
        }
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
