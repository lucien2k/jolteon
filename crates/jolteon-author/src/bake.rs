use crate::model::*;
use glam::{Vec2, Vec3};
use jolteon_bvh::SceneBvh;
use jolteon_cpu::encode::encode_png_rgba;
use jolteon_ir as ir;
use std::collections::VecDeque;

fn raster(uv: [Vec2; 3], res: usize, mut visit: impl FnMut(usize, Vec3)) {
    let [a, b, c] = uv.map(|p| p * res as f32);
    let det = (b - a).perp_dot(c - a);
    if det.abs() < 1e-10 {
        return;
    }
    let lo = a
        .min(b)
        .min(c)
        .floor()
        .clamp(Vec2::ZERO, Vec2::splat(res as f32));
    let hi = a
        .max(b)
        .max(c)
        .ceil()
        .clamp(Vec2::ZERO, Vec2::splat(res as f32));
    for y in lo.y as usize..hi.y as usize {
        for x in lo.x as usize..hi.x as usize {
            let d = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - a;
            let u = d.perp_dot(c - a) / det;
            let v = (b - a).perp_dot(d) / det;
            let w = 1. - u - v;
            if w >= -1e-6 && u >= -1e-6 && v >= -1e-6 {
                visit(y * res + x, Vec3::new(w, u, v))
            }
        }
    }
}
pub fn layout(mesh: &Mesh, ch: usize, res: usize) -> Result<Vec<u8>> {
    dimensions(ch, mesh, res)?;
    let mut px = vec![24; res * res * 4];
    for p in px.as_chunks_mut::<4>().0 {
        p[3] = 255
    }
    for (idx, f) in mesh.faces.values().enumerate() {
        let color = [75 + (idx % 125) as u8, 160, 210, 255];
        for t in f.triangles(&mesh.positions)? {
            raster(t.map(|i| f.uv[ch][i]), res, |i, w| {
                px[4 * i..4 * i + 4].copy_from_slice(if w.min_element() < 0.025 {
                    &[250, 250, 250, 255]
                } else {
                    &color
                })
            })
        }
    }
    Ok(encode_png_rgba(res as u32, res as u32, &px))
}
fn dimensions(ch: usize, m: &Mesh, res: usize) -> Result<()> {
    if ch >= m.channels() || !(1..=4096).contains(&res) {
        Err("invalid channel or resolution (1..4096)".into())
    } else {
        Ok(())
    }
}
fn vec(v: Vec3) -> ir::Vec3 {
    ir::Vec3::from_array(v.to_array())
}
pub fn bake(
    low: &Mesh,
    high: &Mesh,
    ch: usize,
    res: usize,
    margin: usize,
    distance: f32,
    mode: &str,
) -> Result<(Vec<u8>, usize)> {
    dimensions(ch, low, res)?;
    if !distance.is_finite() || distance <= 0. || margin > res || !matches!(mode, "normal" | "ao") {
        return Err("invalid bake settings".into());
    }
    let mut scene = ir::Scene::default();
    let mut geometry = ir::Mesh::default();
    for f in high.faces.values() {
        let normal = f.normal(&high.positions);
        for t in f.triangles(&high.positions)? {
            let idx = geometry.positions.len() as u32;
            geometry.indices.push([idx, idx + 1, idx + 2]);
            for c in t {
                geometry.positions.push(vec(high.positions[f.vertices[c]]));
                geometry
                    .normals
                    .push(vec(f.normals.get(c).copied().unwrap_or(normal)))
            }
        }
    }
    geometry.recompute_bounds();
    geometry.ensure_uvs();
    let mid = scene.add_mesh(geometry);
    scene.add_object(ir::SceneObject::new(0, "detail", mid));
    let bvh = SceneBvh::build(&scene, false, 0);
    let mut px = vec![0u8; res * res * 4];
    let mut missed = 0;
    let slots: std::collections::BTreeSet<_> = low.faces.values().map(|f| f.material).collect();
    for slot in slots {
        let surface = crate::tangent::Surface::new(low, slot, Some(ch))?;
        for (index, &(f, t)) in surface.triangles.iter().enumerate() {
            let normal = f.normal(&low.positions);
            let frame = surface.tangents[index];
            let p = t.map(|i| low.positions[f.vertices[i]]);
            let uv = t.map(|i| f.uv[ch][i]);
            let ns = t.map(|i| f.normals.get(i).copied().unwrap_or(normal));
            raster(uv, res, |i, w| {
                let pos = p[0] * w.x + p[1] * w.y + p[2] * w.z;
                let n = (ns[0] * w.x + ns[1] * w.y + ns[2] * w.z).normalize_or_zero();
                let ray = ir::Ray::new(vec(pos + n * distance), vec(-n), 0., distance * 2.);
                let Some(hit) = bvh.intersect_closest(&ray) else {
                    missed += 1;
                    return;
                };
                let high_n = Vec3::from(
                    bvh.tris[hit.tri_idx as usize]
                        .interp_normal_uv(&scene, hit.u, hit.v)
                        .0
                        .to_array(),
                )
                .normalize_or_zero();
                let rgb = if mode == "normal" {
                    let tangent = frame[0] * w.x + frame[1] * w.y + frame[2] * w.z;
                    let t =
                        (tangent.truncate() - n * n.dot(tangent.truncate())).normalize_or_zero();
                    let b = n.cross(t) * tangent.w.signum();
                    Vec3::new(t.dot(high_n), b.dot(high_n), n.dot(high_n)) * 0.5 + 0.5
                } else {
                    let origin = Vec3::from(ray.at(hit.t).to_array()) + high_n * (distance * 0.001);
                    let t = high_n.any_orthonormal_vector();
                    let b = high_n.cross(t);
                    let mut visible = 0;
                    for k in 0..32 {
                        let r = ((k as f32 + 0.5) / 32.).sqrt();
                        let (s, c) = (2.3999631 * k as f32).sin_cos();
                        let d = t * (r * c) + b * (r * s) + high_n * (1. - r * r).sqrt();
                        if !bvh.intersect_occluded(&ir::Ray::new(vec(origin), vec(d), 0., distance))
                        {
                            visible += 1
                        }
                    }
                    Vec3::splat(visible as f32 / 32.)
                };
                let c = (rgb.clamp(Vec3::ZERO, Vec3::ONE) * 255.).round().as_uvec3();
                px[4 * i..4 * i + 4].copy_from_slice(&[c.x as u8, c.y as u8, c.z as u8, 255]);
            });
        }
    }
    if px.as_chunks::<4>().0.iter().all(|p| p[3] == 0) {
        return Err("no projected texels hit the detail mesh".into());
    }
    let mut queue: VecDeque<_> = px
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .filter(|(_, p)| p[3] != 0)
        .map(|(i, _)| (i, 0))
        .collect();
    while let Some((i, d)) = queue.pop_front() {
        if d == margin {
            continue;
        }
        let x = i % res;
        let y = i / res;
        for j in [
            (x > 0).then(|| i - 1),
            (x + 1 < res).then(|| i + 1),
            (y > 0).then(|| i - res),
            (y + 1 < res).then(|| i + res),
        ]
        .into_iter()
        .flatten()
        {
            if px[j * 4 + 3] == 0 {
                px.copy_within(i * 4..i * 4 + 4, j * 4);
                queue.push_back((j, d + 1));
            }
        }
    }
    Ok((encode_png_rgba(res as u32, res as u32, &px), missed))
}
