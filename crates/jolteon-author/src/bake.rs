use crate::model::*;
use crate::{
    material_sample::{encode, Textures},
    texture::Image,
};
use glam::{Vec2, Vec3, Vec4};
use jolteon_bvh::SceneBvh;
use jolteon_cpu::encode::encode_png_rgba;
use jolteon_ir as ir;

fn raster(uv: [Vec2; 3], res: usize, mut visit: impl FnMut(usize, Vec3)) {
    raster_rect(uv, res, res, &mut visit)
}

pub(crate) fn raster_rect(uv: [Vec2; 3], w: usize, h: usize, mut visit: impl FnMut(usize, Vec3)) {
    let size = Vec2::new(w as f32, h as f32);
    let [a, b, c] = uv.map(|p| p * size);
    let det = (b - a).perp_dot(c - a);
    if det.abs() < 1e-10 {
        return;
    }
    let lo = a.min(b).min(c).floor().clamp(Vec2::ZERO, size);
    let hi = a.max(b).max(c).ceil().clamp(Vec2::ZERO, size);
    for y in lo.y as usize..hi.y as usize {
        for x in lo.x as usize..hi.x as usize {
            let d = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - a;
            let u = d.perp_dot(c - a) / det;
            let v = (b - a).perp_dot(d) / det;
            let bary_a = 1. - u - v;
            if bary_a >= -1e-6 && u >= -1e-6 && v >= -1e-6 {
                visit(y * w + x, Vec3::new(bary_a, u, v))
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
/// Choose the closest co-oriented detail surface inside the cage. Thin shells may cross it several times.
fn cage_hit(
    bvh: &SceneBvh,
    ray: ir::Ray,
    surface: Vec3,
    distance: f32,
) -> Option<jolteon_bvh::SceneHit> {
    let mut search = ray;
    let mut best = None;
    for _ in 0..32 {
        let Some(hit) = bvh.intersect_closest(&search) else {
            break;
        };
        let normal = Vec3::from(bvh.tris[hit.tri_idx as usize].geom_normal().to_array());
        if normal.dot(surface) > 0.
            && best.is_none_or(|b: jolteon_bvh::SceneHit| {
                (distance - hit.t).abs() < (distance - b.t).abs()
            })
        {
            best = Some(hit);
        }
        search.t_min = hit.t.next_up().max(hit.t + distance * 1e-5);
        if search.t_min > ray.t_max {
            break;
        }
    }
    best
}

pub fn bake(
    low: &Mesh,
    high: &Mesh,
    detail: &Asset,
    dir: &jolteon_io::ResourceDir,
    samples: usize,
    ch: usize,
    res: usize,
    margin: usize,
    distance: f32,
    mode: &str,
) -> Result<(Vec<u8>, usize, usize)> {
    dimensions(ch, low, res)?;
    if !distance.is_finite()
        || distance <= 0.
        || margin > res
        || !(1..=4).contains(&samples)
        || !matches!(
            mode,
            "normal"
                | "ao"
                | "color"
                | "metallic_roughness"
                | "emissive"
                | "curvature"
                | "thickness"
                | "height"
                | "position"
                | "bent_normal"
                | "id"
        )
    {
        return Err("invalid bake settings".into());
    }
    let textures = Textures::load(detail, high, dir, &[mode])?;
    let (lo, hi) =
        crate::lint::bounds(high.positions.iter().copied()).ok_or("empty detail mesh")?;
    let mut source_faces = Vec::new();
    let mut scene = ir::Scene::default();
    let mut geometry = ir::Mesh::default();
    let high_slots: std::collections::BTreeSet<_> =
        high.faces.values().map(|f| f.material).collect();
    for slot in high_slots {
        let normal_channel = if mode == "normal" {
            detail.materials[slot]
                .textures
                .get("normal")
                .map(|b| b.channel)
        } else {
            None
        };
        let surface = crate::tangent::Surface::new(high, slot, normal_channel)?;
        for (i, &(f, t)) in surface.triangles.iter().enumerate() {
            let normal = f.normal(&high.positions);
            source_faces.push((f, t, surface.tangents.get(i).copied()));
            let idx = geometry.positions.len() as u32;
            geometry.indices.push([idx, idx + 1, idx + 2]);
            for c in t {
                geometry.positions.push(vec(high.positions[f.vertices[c]]));
                geometry
                    .normals
                    .push(vec(f.normals.get(c).copied().unwrap_or(normal)));
            }
        }
    }
    geometry.recompute_bounds();
    geometry.ensure_uvs();
    let mid = scene.add_mesh(geometry);
    scene.add_object(ir::SceneObject::new(0, "detail", mid));
    let bvh = SceneBvh::build(&scene, false, 0);
    let mut output = Image::empty(res, res)?;
    let mut covered = vec![false; res * res];
    let mut sums = if samples > 1 {
        vec![Vec4::ZERO; res * res]
    } else {
        Vec::new()
    };
    let mut counts = if samples > 1 {
        vec![0u16; res * res]
    } else {
        Vec::new()
    };
    let mut missed = 0;
    let mut hits = 0;
    let slots: std::collections::BTreeSet<_> = low.faces.values().map(|f| f.material).collect();
    for slot in slots {
        let surface = crate::tangent::Surface::new(low, slot, Some(ch))?;
        for (index, &(f, t)) in surface.triangles.iter().enumerate() {
            let normal = f.normal(&low.positions);
            let frame = surface.tangents[index];
            let p = t.map(|i| low.positions[f.vertices[i]]);
            let uv = t.map(|i| f.uv[ch][i]);
            let ns = t.map(|i| f.normals.get(i).copied().unwrap_or(normal));
            let grid = res * samples;
            raster(uv, grid, |subpixel, w| {
                let i = (subpixel / grid / samples) * res + (subpixel % grid / samples);
                let pos = p[0] * w.x + p[1] * w.y + p[2] * w.z;
                let n = (ns[0] * w.x + ns[1] * w.y + ns[2] * w.z).normalize_or_zero();
                let ray = ir::Ray::new(vec(pos + n * distance), vec(-n), 0., distance * 2.);
                let Some(hit) = cage_hit(&bvh, ray, normal, distance) else {
                    missed += 1;
                    return;
                };
                hits += 1;
                let mut high_n = Vec3::from(
                    bvh.tris[hit.tri_idx as usize]
                        .interp_normal_uv(&scene, hit.u, hit.v)
                        .0
                        .to_array(),
                )
                .normalize_or_zero();
                let ht = &bvh.tris[hit.tri_idx as usize];
                let (hf, tri, detail_frame) = source_faces[ht.local_tri_idx as usize];
                let hit_p = Vec3::from(ray.at(hit.t).to_array());
                let hit_bary = Vec3::new(1. - hit.u - hit.v, hit.u, hit.v);
                if let Some(frame) = detail_frame {
                    let v = textures
                        .sample(&detail.materials[hf.material], "normal", hf, tri, hit_bary)
                        .truncate()
                        * 2.
                        - 1.;
                    let tangent =
                        frame[0] * hit_bary.x + frame[1] * hit_bary.y + frame[2] * hit_bary.z;
                    let x = (tangent.truncate() - high_n * tangent.truncate().dot(high_n))
                        .normalize_or_zero();
                    let y = high_n.cross(x) * tangent.w.signum();
                    high_n = (x * v.x + y * v.y + high_n * v.z).normalize_or_zero();
                }
                let mut alpha = 1.;
                let rgb = if matches!(mode, "color" | "metallic_roughness" | "emissive") {
                    let v =
                        textures.sample(&detail.materials[hf.material], mode, hf, tri, hit_bary);
                    alpha = v.w;
                    v.truncate()
                } else if mode == "id" {
                    let k = (hf.material as u32)
                        .wrapping_add(1)
                        .wrapping_mul(0x9e3779b1);
                    Vec3::new(
                        (k & 255) as f32,
                        ((k >> 8) & 255) as f32,
                        ((k >> 16) & 255) as f32,
                    ) / 255.
                } else if mode == "height" {
                    Vec3::splat(0.5 + (distance - hit.t) / (2. * distance))
                } else if mode == "position" {
                    (hit_p - lo) / (hi - lo).max(Vec3::splat(1e-10))
                } else if mode == "thickness" {
                    let epsilon = (distance * 1e-4).max(1e-7);
                    let ray =
                        ir::Ray::new(vec(hit_p - high_n * epsilon), vec(-high_n), 0., distance);
                    Vec3::splat(
                        bvh.intersect_closest(&ray)
                            .map_or(1., |h| (h.t + epsilon) / distance),
                    )
                } else if mode == "curvature" {
                    let vs = tri.map(|c| high.positions[hf.vertices[c]]);
                    let ns = tri.map(|c| {
                        hf.normals
                            .get(c)
                            .copied()
                            .unwrap_or_else(|| hf.normal(&high.positions))
                    });
                    let curve = (0..3)
                        .map(|j| {
                            let k = (j + 1) % 3;
                            let d = vs[k] - vs[j];
                            (ns[k] - ns[j]).dot(d) / d.length_squared().max(1e-16)
                        })
                        .sum::<f32>()
                        / 3.;
                    Vec3::splat(0.5 + 0.5 * curve * distance)
                } else if mode == "normal" {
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
                    let mut bent = Vec3::ZERO;
                    for k in 0..32 {
                        let r = ((k as f32 + 0.5) / 32.).sqrt();
                        let (s, c) = (2.3999631 * k as f32).sin_cos();
                        let d = t * (r * c) + b * (r * s) + high_n * (1. - r * r).sqrt();
                        if !bvh.intersect_occluded(&ir::Ray::new(vec(origin), vec(d), 0., distance))
                        {
                            bent += d;
                            visible += 1
                        }
                    }
                    if mode == "bent_normal" {
                        bent.try_normalize().unwrap_or(high_n) * 0.5 + 0.5
                    } else {
                        Vec3::splat(visible as f32 / 32.)
                    }
                };
                let v = rgb.extend(alpha);
                covered[i] = true;
                if samples == 1 {
                    output.set(i, encode(v, mode));
                } else {
                    sums[i] += v;
                    counts[i] += 1;
                }
            });
        }
    }
    if !covered.iter().any(|&v| v) {
        return Err("no projected texels hit the detail mesh".into());
    }
    for (i, (v, n)) in sums.into_iter().zip(counts).enumerate() {
        if n != 0 {
            let mut mean = v / n as f32;
            if matches!(mode, "normal" | "bent_normal") {
                mean = ((mean.truncate() * 2. - 1.).normalize_or_zero() * 0.5 + 0.5).extend(1.);
            }
            output.set(i, encode(mean, mode));
        }
    }
    output.dilate(covered, margin)?;
    Ok((output.png(), missed, hits))
}
