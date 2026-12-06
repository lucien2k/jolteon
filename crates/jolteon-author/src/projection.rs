use crate::{attributes::Field, model::*};
use glam::Vec3;
use std::collections::BTreeMap;

struct Node {
    min: Vec3,
    max: Vec3,
    triangles: Vec<[usize; 3]>,
    children: Option<Box<[Node; 2]>>,
}
impl Node {
    fn build(mut triangles: Vec<[usize; 3]>, p: &[Vec3]) -> Self {
        let (mut min, mut max) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for &i in triangles.iter().flatten() {
            min = min.min(p[i]);
            max = max.max(p[i]);
        }
        let children = if triangles.len() > 12 {
            let axis = (max - min).max_position();
            let mid = triangles.len() / 2;
            let centre = |t: &[usize; 3]| t.iter().map(|&i| p[i][axis]).sum::<f32>();
            triangles
                .select_nth_unstable_by(mid, |a, b| centre(a).total_cmp(&centre(b)).then(a.cmp(b)));
            let right = triangles.split_off(mid);
            Some(Box::new([
                Self::build(std::mem::take(&mut triangles), p),
                Self::build(right, p),
            ]))
        } else {
            None
        };
        Self {
            min,
            max,
            triangles,
            children,
        }
    }
    fn bound(&self, q: Vec3) -> f32 {
        q.distance_squared(q.clamp(self.min, self.max))
    }
    fn nearest(&self, q: Vec3, p: &[Vec3], best: &mut (f32, [usize; 3], Vec3)) {
        if self.bound(q) > best.0 {
            return;
        }
        if let Some(c) = &self.children {
            let first = usize::from(c[1].bound(q) < c[0].bound(q));
            c[first].nearest(q, p, best);
            c[1 - first].nearest(q, p, best);
        }
        for &t in &self.triangles {
            let [a, b, c] = t.map(|i| p[i]);
            let ab = b - a;
            let ac = c - a;
            let n = ab.cross(ac);
            let v = (q - a).cross(ac).dot(n) / n.length_squared();
            let w = ab.cross(q - a).dot(n) / n.length_squared();
            let mut weights = Vec3::new(1. - v - w, v, w);
            if weights.min_element() < 0. {
                let mut dist = f32::INFINITY;
                for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                    let edge = p[t[b]] - p[t[a]];
                    let u = ((q - p[t[a]]).dot(edge) / edge.length_squared()).clamp(0., 1.);
                    let d = q.distance_squared(p[t[a]] + edge * u);
                    if d < dist {
                        dist = d;
                        weights = Vec3::ZERO;
                        weights[a] = 1. - u;
                        weights[b] = u;
                    }
                }
            }
            let d = q.distance_squared(a * weights.x + b * weights.y + c * weights.z);
            if d < best.0 || (d == best.0 && t < best.1) {
                *best = (d, t, weights);
            }
        }
    }
}
pub fn transfer(
    source: &Mesh,
    dest: &Mesh,
    deltas: &BTreeMap<usize, Vec3>,
    joints: &[usize],
    clearance: f32,
) -> Result<BTreeMap<usize, Vec3>> {
    let mut tris = Vec::new();
    for f in source.faces.values() {
        for t in f.triangles(&source.positions)? {
            let t = t.map(|c| f.vertices[c]);
            if joints.is_empty()
                || t.iter().all(|&i| {
                    source
                        .weights
                        .get(i)
                        .and_then(|w| w.iter().max_by(|a, b| a.1.total_cmp(b.1)))
                        .is_some_and(|(j, _)| joints.contains(j))
                })
            {
                tris.push(t);
            }
        }
    }
    if tris.is_empty() {
        return Err("no source surface for allowed joints".into());
    }
    if !clearance.is_finite() || clearance < 0. {
        return Err("morph transfer clearance must be nonnegative metres".into());
    }
    let mut offset_normals = vec![Vec3::ZERO; dest.positions.len()];
    if clearance > 0. {
        for f in dest.faces.values() {
            for corners in f.triangles(&dest.positions)? {
                let ids = corners.map(|j| f.vertices[j]);
                let [a, b, c] = ids.map(|v| dest.positions[v]);
                let n = (b - a).cross(c - a);
                for i in ids {
                    offset_normals[i] += n;
                }
            }
        }
    }
    let tree = Node::build(tris, &source.positions);
    let mut out = BTreeMap::new();
    for (i, &p) in dest.positions.iter().enumerate() {
        let mut best = (f32::INFINITY, [0; 3], Vec3::ZERO);
        tree.nearest(p, &source.positions, &mut best);
        let tri = best.1.map(|v| source.positions[v]);
        let dst = best
            .1
            .map(|v| source.positions[v] + deltas.get(&v).copied().unwrap_or_default());
        let surface = |t: [Vec3; 3]| t[0] * best.2.x + t[1] * best.2.y + t[2] * best.2.z;
        let frame = |t: [Vec3; 3]| {
            let a = t[1] - t[0];
            let b = t[2] - t[0];
            let n = a.cross(b);
            glam::Mat3::from_cols(a, b, n.normalize_or_zero() * n.length().sqrt())
        };
        let rest = frame(tri);
        let deformed = frame(dst);
        // Carry the wearable's offset with the local tangent plane and preserve relative thickness.
        let offset = p - surface(tri);
        let transported =
            if rest.determinant().abs() > 1e-16 && deformed.determinant().abs() > 1e-16 {
                deformed * rest.inverse() * offset
            } else {
                offset
            };
        let delta =
            surface(dst) + transported - p + offset_normals[i].normalize_or_zero() * clearance;
        if delta != Vec3::ZERO {
            out.insert(i, delta);
        }
    }
    Ok(out)
}

pub fn field(asset: &Asset, i: usize, field: Field) -> Result<Vec<f32>> {
    let m = &asset.meshes[i];
    let values: Vec<f32> = match field {
        Field::Height { axis } => {
            let a = axis.try_normalize().ok_or("height needs a nonzero axis")?;
            m.positions.iter().map(|p| a.dot(*p)).collect()
        }
        Field::Distance { point } => m.positions.iter().map(|p| p.distance(point)).collect(),
        Field::Joint { name } => {
            let p = asset.bind_matrices()[crate::animation::joint_index(asset, &name)?]
                .w_axis
                .truncate();
            m.positions.iter().map(|v| v.distance(p)).collect()
        }
        Field::Curvature | Field::Ao { .. } => {
            let mut normals = vec![Vec3::ZERO; m.positions.len()];
            for f in m.faces.values() {
                let n = f.normal(&m.positions);
                for &v in &f.vertices {
                    normals[v] += n;
                }
            }
            for n in &mut normals {
                *n = n.normalize_or_zero();
            }
            if let Field::Ao { distance, rays } = field {
                if !distance.is_finite() || distance <= 0. || !(1..=1024).contains(&rays) {
                    return Err("AO needs positive distance and 1..1024 rays".into());
                }
                use jolteon_ir as ir;
                let convert = |p: Vec3| ir::Vec3::new(p.x, p.y, p.z);
                let mut scene = ir::Scene::default();
                let mut geo = ir::Mesh::default();
                geo.positions = m.positions.iter().copied().map(convert).collect();
                geo.normals = normals.iter().copied().map(convert).collect();
                for f in m.faces.values() {
                    for t in f.triangles(&m.positions)? {
                        geo.indices.push(t.map(|j| f.vertices[j] as u32));
                    }
                }
                geo.ensure_uvs();
                geo.recompute_bounds();
                let mid = scene.add_mesh(geo);
                scene.add_object(ir::SceneObject::new(0, "surface", mid));
                let tree = jolteon_bvh::SceneBvh::build(&scene, false, 0);
                return Ok(m
                    .positions
                    .iter()
                    .zip(normals)
                    .map(|(&p, n)| {
                        if n == Vec3::ZERO {
                            return 1.;
                        }
                        let u = n.any_orthonormal_vector();
                        let v = n.cross(u);
                        let mut visible = 0;
                        for ray in 0..rays {
                            let z = ((ray as f32 + 0.5) / rays as f32).sqrt();
                            let r = (1. - z * z).sqrt();
                            let (s, c) = (ray as f32 * 2.3999631).sin_cos();
                            let ray = ir::Ray::new(
                                convert(p + n * 1e-5),
                                convert(n * z + (u * c + v * s) * r),
                                0.,
                                distance,
                            );
                            if tree.intersect_closest(&ray).is_none() {
                                visible += 1;
                            }
                        }
                        visible as f32 / rays as f32
                    })
                    .collect());
            }
            let mut sums = vec![0.; m.positions.len()];
            let mut counts = vec![0u32; m.positions.len()];
            for [a, b] in m.edges().keys().copied() {
                let bend = (1. - normals[a].dot(normals[b])).clamp(0., 2.) * 0.5;
                for i in [a, b] {
                    sums[i] += bend;
                    counts[i] += 1;
                }
            }
            return Ok(sums
                .into_iter()
                .zip(counts)
                .map(|(sum, count)| sum / count.max(1) as f32)
                .collect());
        }
    };
    let min = values.iter().copied().fold(f32::INFINITY, f32::min);
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    Ok(values
        .into_iter()
        .map(|v| {
            if max > min {
                (v - min) / (max - min)
            } else {
                0.
            }
        })
        .collect())
}

pub fn color_checker(mesh: &Mesh, channel: usize) -> Result<Vec<u8>> {
    const SIZE: usize = 512;
    let forward = Vec3::new(1., 0.65, 1.).normalize();
    let right = Vec3::Y.cross(forward).normalize();
    let up = forward.cross(right);
    let projected: Vec<_> = mesh
        .positions
        .iter()
        .map(|p| Vec3::new(right.dot(*p), up.dot(*p), forward.dot(*p)))
        .collect();
    let min = projected
        .iter()
        .copied()
        .fold(Vec3::splat(f32::INFINITY), Vec3::min);
    let max = projected
        .iter()
        .copied()
        .fold(Vec3::splat(f32::NEG_INFINITY), Vec3::max);
    let scale = (SIZE as f32 - 24.) / (max - min).truncate().max_element().max(1e-9);
    let points: Vec<_> = projected
        .iter()
        .map(|p| {
            ((*p - (min + max) * 0.5) * Vec3::new(scale, -scale, 1.))
                + Vec3::new(SIZE as f32 / 2., SIZE as f32 / 2., 0.)
        })
        .collect();
    let mut image = vec![0u8; SIZE * SIZE * 4];
    let mut depth = vec![f32::NEG_INFINITY; SIZE * SIZE];
    for f in mesh.faces.values() {
        let colors = f.colors.get(channel).ok_or("unknown color channel")?;
        for tri in f.triangles(&mesh.positions)? {
            let [a, b, c] = tri.map(|i| points[f.vertices[i]]);
            let ab = (b - a).truncate();
            let ac = (c - a).truncate();
            let den = ab.perp_dot(ac);
            if den.abs() < 1e-8 {
                continue;
            }
            let lo = a
                .min(b)
                .min(c)
                .floor()
                .clamp(Vec3::ZERO, Vec3::splat(SIZE as f32 - 1.));
            let hi = a
                .max(b)
                .max(c)
                .ceil()
                .clamp(Vec3::ZERO, Vec3::splat(SIZE as f32 - 1.));
            for y in lo.y as usize..=hi.y as usize {
                for x in lo.x as usize..=hi.x as usize {
                    let p = glam::Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - a.truncate();
                    let v = p.perp_dot(ac) / den;
                    let w = ab.perp_dot(p) / den;
                    let u = 1. - v - w;
                    let k = y * SIZE + x;
                    let z = u * a.z + v * b.z + w * c.z;
                    if u.min(v).min(w) < 0. || z <= depth[k] {
                        continue;
                    }
                    depth[k] = z;
                    let col = colors[tri[0]] * u + colors[tri[1]] * v + colors[tri[2]] * w;
                    image[4 * k..4 * k + 4].copy_from_slice(
                        &col.to_array()
                            .map(|c| (c.clamp(0., 1.) * 255.).round() as u8),
                    );
                }
            }
        }
    }
    Ok(jolteon_cpu::encode::encode_png_rgba(
        SIZE as u32,
        SIZE as u32,
        &image,
    ))
}
