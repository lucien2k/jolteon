//! Transport Blender's per-corner custom normals when a flat-shaded weighted
//! normal modifier is followed by Shade Smooth by Angle. Custom normals are
//! relative to the incident edge fan; changing that fan changes their basis.
use super::*;
use std::f32::consts::TAU;

struct Space {
    n: Vec3,
    u: Vec3,
    v: Vec3,
    alpha: f32,
    beta: f32,
}
fn angle(a: Vec3, b: Vec3) -> f32 {
    a.dot(b).clamp(-1., 1.).acos()
}
fn azimuth(u: Vec3, v: Vec3, w: Vec3) -> f32 {
    w.dot(v).atan2(w.dot(u)).rem_euclid(TAU)
}
impl Space {
    fn new(n: Vec3, edges: &[Vec3]) -> Self {
        let first = edges[0];
        let last = *edges.last().unwrap();
        let u = (first - n * first.dot(n)).normalize_or_zero();
        let v = n.cross(u);
        let mut beta = azimuth(u, v, last);
        if beta < 1e-4 {
            beta = TAU;
        }
        let dirs = if edges.len() > 2 && first == last {
            &edges[..edges.len() - 1]
        } else {
            edges
        };
        let alpha = dirs.iter().map(|&e| angle(e, n)).sum::<f32>() / dirs.len() as f32;
        Self {
            n,
            u,
            v,
            alpha,
            beta,
        }
    }
    fn encode(&self, normal: Vec3) -> [i32; 2] {
        fn factor(a: f32, b: f32) -> i32 {
            let t = if a > b { -(TAU - a) / (TAU - b) } else { a / b };
            (t * 32767. + 0.5).floor() as i32
        }
        if self.n.distance_squared(normal) < 1e-8 {
            return [0, 0];
        }
        let alpha = angle(self.n, normal);
        let beta = azimuth(self.u, self.v, normal);
        [factor(alpha, self.alpha), factor(beta, self.beta)]
    }
    fn decode(&self, data: [i32; 2]) -> Vec3 {
        fn radians(q: i32, reference: f32) -> f32 {
            q as f32 / 32767. * if q < 0 { TAU - reference } else { reference }
        }
        if data[0] == 0 {
            return self.n;
        }
        let a = radians(data[0], self.alpha);
        let b = radians(data[1], self.beta);
        self.n * a.cos() + (self.u * b.cos() + self.v * b.sin()) * a.sin()
    }
}
struct Corner {
    id: String,
    index: usize,
    prev: usize,
    next: usize,
    n: Vec3,
    area: f32,
}
pub(super) fn smooth_after_weighting(
    m: &mut Mesh,
    s: &Selection,
    degrees: f32,
    favor: bool,
    order: &[String],
) -> Result<()> {
    let cut = cos_angle(degrees)?;
    let mut incident: BTreeMap<usize, Vec<Corner>> = BTreeMap::new();
    for (id, f) in &m.faces {
        let n = f.normal(&m.positions);
        let mut area = 0.;
        for t in f.triangles(&m.positions)? {
            let [a, b, c] = t.map(|i| m.positions[f.vertices[i]]);
            area += (b - a).cross(c - a).length() / 2.;
        }
        let len = f.vertices.len();
        for (index, &v) in f.vertices.iter().enumerate() {
            incident.entry(v).or_default().push(Corner {
                id: id.clone(),
                index,
                prev: f.vertices[(index + len - 1) % len],
                next: f.vertices[(index + 1) % len],
                n,
                area,
            });
        }
    }
    let mut mixed: BTreeMap<String, Vec3> = BTreeMap::new();
    let ranks: BTreeMap<_, _> = order.iter().enumerate().map(|(i, id)| (id, i)).collect();
    for cs in incident.values_mut() {
        cs.sort_by_key(|c| ranks.get(&c.id).copied().unwrap_or(usize::MAX));
    }
    for preliminary in [true, false] {
        if preliminary && order.is_empty() {
            continue;
        }
        let shaded = mixed.clone();
        for (&v, cs) in &incident {
            let p = m.positions[v];
            let dir = |i: usize| (m.positions[i] - p).normalize_or_zero();
            let target = cs
                .iter()
                .map(|c| c.n * (if favor { c.area * c.area } else { c.area }))
                .sum::<Vec3>()
                .normalize_or_zero();
            let encoded: Vec<_> = cs
                .iter()
                .map(|c| Space::new(c.n, &[dir(c.next), dir(c.prev)]).encode(target))
                .collect();
            let neighbor = |i: usize, at_next: bool| -> Option<usize> {
                let c = &cs[i];
                let edge = if at_next { c.next } else { c.prev };
                let mut found = cs.iter().enumerate().filter(|(j, o)| {
                    *j != i
                        && if at_next {
                            o.prev == edge
                        } else {
                            o.next == edge
                        }
                });
                let (j, o) = found.next()?;
                if found.next().is_none()
                    && (preliminary
                        || if order.is_empty() {
                            o.n.dot(c.n) >= cut
                        } else {
                            shaded[&o.id]
                                .normalize_or_zero()
                                .dot(shaded[&c.id].normalize_or_zero())
                                >= cut
                        })
                {
                    Some(j)
                } else {
                    None
                }
            };
            let mut pending: BTreeSet<_> = (0..cs.len()).collect();
            while let Some(&seed) = pending.first() {
                let mut start = seed;
                while let Some(j) = neighbor(start, true) {
                    if j == seed {
                        start = seed;
                        break;
                    }
                    start = j;
                }
                let mut fan = vec![start];
                pending.remove(&start);
                let mut j = start;
                while let Some(k) = neighbor(j, false) {
                    if !pending.remove(&k) {
                        break;
                    }
                    fan.push(k);
                    j = k;
                }
                let mut n = Vec3::ZERO;
                let mut data = [0; 2];
                let mut dirs = vec![];
                for &i in &fan {
                    let c = &cs[i];
                    let d = dir(c.next);
                    dirs.push(d);
                    n += c.n * angle(d, dir(c.prev));
                    data[0] += encoded[i][0];
                    data[1] += encoded[i][1];
                }
                dirs.push(dir(cs[*fan.last().unwrap()].prev));
                let n = n.normalize_or_zero();
                let space = Space::new(n, &dirs);
                let n = space
                    .decode(data.map(|k| k / fan.len() as i32))
                    .normalize_or_zero();
                for i in fan {
                    let c = &cs[i];
                    if preliminary {
                        *mixed.entry(c.id.clone()).or_default() += n;
                        continue;
                    }
                    if s.faces.contains(&c.id) {
                        let f = m.faces.get_mut(&c.id).unwrap();
                        if f.normals.is_empty() {
                            f.normals = vec![c.n; f.vertices.len()];
                        }
                        f.normals[c.index] = n;
                    }
                }
            }
        }
    }
    Ok(())
}
