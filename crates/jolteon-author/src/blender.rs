// SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
// SPDX-FileCopyrightText: 2023 Blender Authors
// SPDX-License-Identifier: GPL-2.0-or-later
//! Rust adaptations of Blender 4.5.0 mesh and atlas operations.
//! The reference revision and the supported data layers are recorded in docs/asset-authoring.md.
use crate::model::*;
use glam::{Vec2, Vec3};
use std::collections::BTreeMap;

/// BM_face_calc_normal, including BMesh's triangle and quad specializations.
pub fn face_normal(vertices: &[usize], positions: &[Vec3]) -> Vec3 {
    let p = |i: usize| positions[vertices[i]];
    let n = match vertices.len() {
        3 => (p(0) - p(1)).cross(p(1) - p(2)),
        4 => (p(0) - p(2)).cross(p(1) - p(3)),
        _ => {
            let mut n = Vec3::ZERO;
            let mut prev = p(vertices.len() - 1);
            for &index in vertices {
                let curr = positions[index];
                let d = prev - curr;
                let sum = prev + curr;
                n += Vec3::new(d.y * sum.z, d.z * sum.x, d.x * sum.y);
                prev = curr;
            }
            n
        }
    };
    n.normalize_or_zero()
}

/// BKE_defvert_normalize, after validating the editable weight map.
pub fn normalize(weights: &mut BTreeMap<usize, f32>) -> Result<()> {
    if weights.values().any(|v| !v.is_finite() || *v < 0.) {
        return Err("invalid skin influence".into());
    }
    weights.retain(|_, v| *v > 0.);
    let sum = weights.values().sum::<f32>();
    if sum <= 0. || !sum.is_finite() {
        return Err("invalid skin weight sum".into());
    }
    if weights.len() == 1 {
        *weights.values_mut().next().unwrap() = 1.;
    } else {
        for v in weights.values_mut() {
            *v = (*v / sum).clamp(0., 1.)
        }
    }
    Ok(())
}

/// BM_edge_split with per-loop attribute interpolation on every incident polygon.
pub fn split_edge(mesh: &mut Mesh, [a, b]: [usize; 2], factor: f32) -> Result<()> {
    if !(0. < factor && factor < 1.) {
        return Err("split factor must be strictly between zero and one".into());
    }
    let key = edge(a, b);
    let sides = mesh.edges().remove(&key).ok_or("unknown edge")?;
    let new = mesh.positions.len();
    mesh.positions
        .push(mesh.positions[a].lerp(mesh.positions[b], factor));
    if !mesh.weights.is_empty() {
        let mut w = BTreeMap::new();
        for (i, f) in [(a, 1. - factor), (b, factor)] {
            for (&bone, &weight) in &mesh.weights[i] {
                *w.entry(bone).or_default() += weight * f
            }
        }
        let mut strongest: Vec<_> = w.into_iter().collect();
        strongest.sort_by(|a: &(usize, f32), b| b.1.total_cmp(&a.1));
        strongest.truncate(4);
        let mut w = strongest.into_iter().collect();
        normalize(&mut w)?;
        mesh.weights.push(w);
    }
    for morph in mesh.morphs.values_mut() {
        let delta = morph.positions.get(&a).copied().unwrap_or_default().lerp(morph.positions.get(&b).copied().unwrap_or_default(), factor);
        if delta != Vec3::ZERO { morph.positions.insert(new, delta); }
    }
    for (id, i) in sides {
        let f = mesh.faces.get_mut(&id).unwrap();
        let j = (i + 1) % f.vertices.len();
        let t = if f.vertices[i] == a {
            factor
        } else {
            1. - factor
        };
        for morph in mesh.morphs.values_mut() {
            if let Some(ns) = morph.normals.get_mut(&id) {
                ns.insert(i + 1, ns[i].lerp(ns[j], t));
            }
        }
        for colors in &mut f.colors {
            colors.insert(i + 1, colors[i].lerp(colors[j], t));
        }
        for channel in &mut f.uv {
            channel.insert(i + 1, channel[i].lerp(channel[j], t))
        }
        if !f.normals.is_empty() {
            let normal = f.normals[i]
                .lerp(f.normals[j], t)
                .try_normalize()
                .unwrap_or(f.normals[i]);
            f.normals.insert(i + 1, normal)
        }
        f.vertices.insert(i + 1, new);
    }
    if mesh.seams.remove(&key) {
        mesh.seams.insert(edge(a, new));
        mesh.seams.insert(edge(new, b));
    }
    Ok(())
}

/// bmo_extrude_discrete_faces_exec. Keep the stable face ID on the new cap.
pub fn extrude(mesh: &mut Mesh, id: &str, offset: Vec3) -> Result<()> {
    let original = mesh.faces.get(id).ok_or("unknown face")?.clone();
    let mut cap = original.clone();
    for v in &mut cap.vertices {
        let old = *v;
        *v = mesh.positions.len();
        mesh.positions.push(mesh.positions[old] + offset);
        for morph in mesh.morphs.values_mut() {
            if let Some(delta) = morph.positions.get(&old).copied() { morph.positions.insert(*v, delta); }
        }
        if !mesh.weights.is_empty() {
            mesh.weights.push(mesh.weights[old].clone())
        }
    }
    for i in 0..original.vertices.len() {
        let j = (i + 1) % original.vertices.len();
        let side = format!("{id}.side.{}.{}", cap.vertices[0], i);
        if mesh.faces.contains_key(&side) {
            return Err(format!("face ID collision: {side}"));
        }
        if mesh
            .seams
            .contains(&edge(original.vertices[i], original.vertices[j]))
        {
            mesh.seams.insert(edge(cap.vertices[i], cap.vertices[j]));
        }
        mesh.faces.insert(
            side,
            Face {
                vertices: vec![
                    original.vertices[j],
                    cap.vertices[j],
                    cap.vertices[i],
                    original.vertices[i],
                ],
                material: original.material,
                colors: original.colors.iter().map(|c| vec![c[j], c[j], c[i], c[i]]).collect(),
                uv: original
                    .uv
                    .iter()
                    .map(|uv| vec![uv[j], uv[j], uv[i], uv[i]])
                    .collect(),
                normals: vec![],
            },
        );
    }
    mesh.faces.insert(id.into(), cap);
    Ok(())
}

/// pack_islands_alpaca_turbo with a square target and an empty exclusion rectangle.
/// Returns the lower left of each box in the caller's original order.
pub fn alpaca(boxes: &[Vec2]) -> (Vec2, Vec<Vec2>) {
    let mut order: Vec<_> = (0..boxes.len()).collect();
    let area = |i: usize| boxes[i].x * boxes[i].y;
    order.sort_by(|&a, &b| area(b).total_cmp(&area(a)));
    let mut origins = vec![Vec2::ZERO; boxes.len()];
    let (mut extent, mut cursor) = (Vec2::ZERO, Vec2::ZERO);
    let mut vertical = false;
    for i in order {
        let size = boxes[i];
        let restart = if vertical {
            cursor.y + size.y > extent.y
        } else {
            cursor.x + size.x > extent.x
        };
        if restart {
            vertical = extent.x < extent.y;
            cursor = if vertical {
                Vec2::new(extent.x, 0.)
            } else {
                Vec2::new(0., extent.y)
            };
        }
        origins[i] = cursor;
        extent = extent.max(cursor + size);
        if vertical {
            cursor.y += size.y
        } else {
            cursor.x += size.x
        }
    }
    (extent, origins)
}
