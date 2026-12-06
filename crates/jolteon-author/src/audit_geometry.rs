use crate::model::*;
use glam::Vec3;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone)]
struct Triangle {
    p: [Vec3; 3],
    vertices: [usize; 3],
    face: String,
}
impl Triangle {
    fn center(&self) -> Vec3 {
        (self.p[0] + self.p[1] + self.p[2]) / 3.
    }
    fn distance(&self, p: Vec3) -> f32 {
        let [a, b, c] = self.p;
        let n = (b - a).cross(c - a).normalize_or_zero();
        let depth = n.dot(p - a);
        let projected = p - n * depth;
        let edges = [(a, b), (b, c), (c, a)];
        if n != Vec3::ZERO
            && edges
                .iter()
                .all(|(a, b)| (*b - *a).cross(projected - *a).dot(n) >= 0.)
        {
            return depth.abs();
        }
        edges
            .iter()
            .map(|(a, b)| {
                let v = *b - *a;
                let t = if v.length_squared() > 0. {
                    ((p - *a).dot(v) / v.length_squared()).clamp(0., 1.)
                } else {
                    0.
                };
                p.distance(*a + v * t)
            })
            .fold(f32::INFINITY, f32::min)
    }
    fn crossed_by(&self, a: Vec3, b: Vec3) -> bool {
        let [p, q, s] = self.p;
        let v = b - a;
        let e = q - p;
        let f = s - p;
        let h = v.cross(f);
        let det = e.dot(h);
        if det.abs() < 1e-10 {
            return false;
        }
        let d = a - p;
        let u = d.dot(h) / det;
        let k = d.cross(e);
        let w = v.dot(k) / det;
        let t = f.dot(k) / det;
        u >= 0. && w >= 0. && u + w <= 1. && t > 1e-6 && t < 1. - 1e-6
    }
}
fn triangles(m: &Mesh) -> Result<Vec<Triangle>> {
    let mut tris = Vec::new();
    for (id, f) in &m.faces {
        if f.vertices.len() < 3 || f.vertices.iter().any(|&v| v >= m.positions.len()) {
            return Err(format!("invalid {} / {id}", m.name));
        }
        for t in f.triangles(&m.positions)? {
            let v = t.map(|c| f.vertices[c]);
            tris.push(Triangle {
                p: v.map(|v| m.positions[v]),
                vertices: v,
                face: id.clone(),
            });
        }
    }
    Ok(tris)
}

struct Node {
    lo: Vec3,
    hi: Vec3,
    range: std::ops::Range<usize>,
    children: Option<(Box<Node>, Box<Node>)>,
}
impl Node {
    fn new(ts: &mut [Triangle], start: usize) -> Self {
        let (lo, hi) = crate::lint::bounds(ts.iter().flat_map(|t| t.p)).unwrap();
        let children = if ts.len() > 8 {
            let axis = (hi - lo).max_position();
            let mid = ts.len() / 2;
            ts.select_nth_unstable_by(mid, |a, b| a.center()[axis].total_cmp(&b.center()[axis]));
            let (a, b) = ts.split_at_mut(mid);
            Some((
                Box::new(Self::new(a, start)),
                Box::new(Self::new(b, start + mid)),
            ))
        } else {
            None
        };
        Self {
            lo,
            hi,
            range: start..start + ts.len(),
            children,
        }
    }
    fn lower_bound(&self, p: Vec3) -> f32 {
        p.distance(p.clamp(self.lo, self.hi))
    }
    fn nearest(&self, ts: &[Triangle], p: Vec3, best: &mut f32) {
        if self.lower_bound(p) >= *best {
            return;
        }
        if let Some((a, b)) = &self.children {
            let (first, second) = if a.lower_bound(p) < b.lower_bound(p) {
                (a, b)
            } else {
                (b, a)
            };
            first.nearest(ts, p, best);
            second.nearest(ts, p, best);
        } else {
            for t in &ts[self.range.clone()] {
                *best = best.min(t.distance(p));
            }
        }
    }
    fn intersection<'a>(&self, ts: &'a [Triangle], t: &Triangle) -> Option<&'a Triangle> {
        let (lo, hi) = crate::lint::bounds(t.p.into_iter())?;
        if lo.cmpgt(self.hi).any() || hi.cmplt(self.lo).any() {
            return None;
        }
        if let Some((a, b)) = &self.children {
            return a.intersection(ts, t).or_else(|| b.intersection(ts, t));
        }
        ts[self.range.clone()].iter().find(|other| {
            if t.face == other.face || t.vertices.iter().any(|v| other.vertices.contains(v)) {
                return false;
            }
            [(t, *other), (*other, t)]
                .iter()
                .any(|(a, b)| (0..3).any(|i| b.crossed_by(a.p[i], a.p[(i + 1) % 3])))
        })
    }
}

pub fn surface_distance(a: &Mesh, b: &Mesh) -> Result<f32> {
    fn directed(a: &Mesh, b: &Mesh) -> Result<f32> {
        let mut target = triangles(b)?;
        if target.is_empty() {
            return Err("no triangles to compare".into());
        }
        let tree = Node::new(&mut target, 0);
        let samples = triangles(a)?;
        let mut max = f32::default();
        for t in samples.iter().step_by(samples.len().div_ceil(2048).max(1)) {
            for p in t.p.into_iter().chain([t.center()]) {
                let mut best = f32::INFINITY;
                tree.nearest(&target, p, &mut best);
                max = max.max(best);
            }
        }
        Ok(max)
    }
    Ok(directed(a, b)?.max(directed(b, a)?))
}

pub fn measure(m: &Mesh, name: &str, put: &mut impl FnMut(&str, f64)) -> Result<()> {
    let mut tris = triangles(m)?;
    if tris.is_empty() {
        return Err("mesh has no triangles".into());
    }
    if name == "self_intersection" {
        let tree = Node::new(&mut tris, 0);
        for t in tris.iter().step_by(tris.len().div_ceil(4096).max(1)) {
            if let Some(o) = tree.intersection(&tris, t) {
                put(&format!("{}/{} / {}", m.name, t.face, o.face), 1.)
            }
        }
        put(&m.name, 0.);
        return Ok(());
    }
    let edges = m.edges();
    let mut by_face = BTreeMap::<&str, Vec<&str>>::new();
    let mut open = BTreeSet::new();
    for inc in edges.values() {
        if inc.len() == 2 {
            let (a, b) = (inc[0].0.as_str(), inc[1].0.as_str());
            by_face.entry(a).or_default().push(b);
            by_face.entry(b).or_default().push(a);
        } else {
            open.extend(inc.iter().map(|(id, _)| id.as_str()));
        }
    }
    let mut volume = BTreeMap::<&str, f64>::new();
    for t in &tris {
        let [a, b, c] = t.p.map(|v| v.as_dvec3());
        *volume.entry(t.face.as_str()).or_default() += a.dot(b.cross(c)) / 6.;
    }
    let mut seen = BTreeSet::new();
    for id in m.faces.keys() {
        if !seen.insert(id.as_str()) {
            continue;
        }
        let mut stack = vec![id.as_str()];
        let mut closed = true;
        let mut signed = 0.;
        while let Some(f) = stack.pop() {
            closed &= !open.contains(f);
            signed += volume.get(f).copied().unwrap_or(0.);
            for &next in by_face.get(f).into_iter().flatten() {
                if seen.insert(next) {
                    stack.push(next)
                }
            }
        }
        if closed {
            put(
                &format!("{}/{id}", m.name),
                if signed < 0. { 1. } else { 0. },
            );
        }
    }
    Ok(())
}

pub fn coverage(a: &Asset, m: &Mesh, put: &mut impl FnMut(&str, f64)) -> Result<()> {
    let hulls:Vec<_>=a.meshes.iter().filter(|h|jolteon_cpu::loaders::is_collision_hull_name(&h.name)).collect();
    for (i,distance) in crate::geometry::outside_distances(m,&hulls)?.into_iter().enumerate(){
        put(&format!("{}/{i}", m.name), distance.into());
    }
    Ok(())
}
