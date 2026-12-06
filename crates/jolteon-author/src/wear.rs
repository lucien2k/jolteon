//! Wearables that replace body regions: place a textured piece on a rigged body, list the body regions a slot
//! replaces, and check that hidden regions stay covered.
//!
//! `fit-wear` keeps the piece's own triangles, UVs, normals, materials and images and changes only a per-copy
//! placement (an affine transform, mirrored copies included), then skins it from the body. `wear-regions` lists
//! the body vertices each slot replaces, by the joint that dominates each vertex. `coverage` casts rays from
//! behind each hidden body vertex outward and reports the hidden area no worn piece covers: see-through holes.
use crate::model::*;
use glam::{DMat3, DVec3, Mat4, Vec2, Vec3};
use jolteon_bvh::SceneBvh;
use jolteon_ir as ir;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitSpec {
    /// Joints the piece may follow; weights come only from body vertices these joints dominate.
    pub joints: Vec<String>,
    /// One entry per copy of the piece (two for mirrored pairs such as boots, gloves and sleeves).
    pub copies: Vec<Placement>,
    #[serde(default = "neighbours")]
    pub neighbours: usize,
    /// Limbs to swing before placing, so the body stands the way the piece was modelled. The piece is placed and
    /// bound on that stance and carried back to rest by its own weights: trousers follow splayed legs without
    /// being stretched across them, and a boot's shaft follows a leaning shin. List a parent before its child.
    #[serde(default)]
    pub stance: Vec<Stance>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stance {
    /// Joint to swing sideways (about the body's front axis), with everything below it.
    pub joint: String,
    /// Joints whose body vertices give the limb's centre line.
    pub region: Vec<String>,
    /// The copy of the piece this limb wears.
    #[serde(default)]
    pub copy: usize,
    /// Two height bands of the placed copy, as fractions of its height; their middles give both centre lines.
    #[serde(default = "bands")]
    pub bands: [[f32; 2]; 2],
    /// Joints below `joint` that keep their rest orientation: a foot stays flat while its shin straightens.
    #[serde(default)]
    pub level: Vec<String>,
    /// Also line the limb up with the copy front to back: swing it until the gap between their middles is the
    /// same at every height, then slide the copy by that gap. A bounding-box fit leaves trousers with knee
    /// plates ahead of the legs, and a pelvis carried forward of the ankles leaves them behind the thighs.
    #[serde(default)]
    pub centre: bool,
}
fn bands() -> [[f32; 2]; 2] {
    [[0.08, 0.22], [0.40, 0.55]]
}
fn neighbours() -> usize {
    16
}
/// Most a limb swings front to back to meet its copy.
const MAX_PITCH: f32 = 0.21;

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub enum Placement {
    /// Robust affine fit to an earlier fit of the same piece that shares its UVs (`side`: left, right or all).
    /// With `size`, a placed piece whose extents' geometric mean exceeds `size` times that of the `region`
    /// joints' vertices is scaled down to it about their centre: a cap on helmet size against the head.
    Guide {
        mesh: String,
        side: String,
        #[serde(default)]
        size: Option<f32>,
        #[serde(default)]
        region: Vec<String>,
    },
    /// Sole on the floor, toe along the foot, uniform scale to `fit` times the foot's length (source toe on +Z).
    Foot { side: String, fit: f32 },
    /// Along a limb: the source's top (+Y) at `start`, its bottom at `end`, length scaled to the limb times `fit`
    /// and girth to `girth` times the 90th-percentile radius of the body vertices the `region` joints dominate.
    /// Source front (+Z) faces the body's front; `mirror` flips the copy for the right side. With `cover`, the top
    /// starts where the region does when that is above `start`: a heavy deltoid reaches past the socket.
    Limb {
        start: String,
        end: String,
        region: Vec<String>,
        fit: f32,
        girth: f32,
        mirror: bool,
        #[serde(default)]
        cover: bool,
    },
    /// Across two joints (a yoke or belt): uniform scale so the source's X extent is `fit` times the body's width
    /// across the `region` joints' vertices within `band` metres of either joint, its bounding-box centre at
    /// the joints' midpoint raised by `lift` metres, front (+Z) to the body's front.
    /// With `left_end`/`right_end` (elbows), only vertices within the first `band` fraction of each upper arm count.
    Span {
        left: String,
        right: String,
        region: Vec<String>,
        band: f32,
        fit: f32,
        lift: f32,
        #[serde(default)]
        left_end: Option<String>,
        #[serde(default)]
        right_end: Option<String>,
        /// With `top`, the piece's top sits `rise` metres above the highest body vertex those joints dominate
        /// (a yoke's collar at the base of the neck) instead of centring on the joints.
        #[serde(default)]
        top: Vec<String>,
        #[serde(default)]
        rise: f32,
    },
    /// Into the body's box (trousers, coats): source bottom at the mean of `bottom` joints plus `bottom_offset`,
    /// top at the mean of `top` joints plus `top_offset`; width and depth `fit` times the extents of the `region`
    /// joints' vertices between those heights, centred on them. No rotation: the body faces +Z.
    Box { region: Vec<String>, top: Vec<String>, top_offset: f32, bottom: Vec<String>, bottom_offset: f32, fit: f32 },
    /// Explicit column-major 4x4 placement; a negative determinant mirrors the copy.
    Matrix { matrix: [f32; 16] },
}

/// Grid for nearest-neighbour queries on body vertices.
struct Grid {
    cell: f32,
    map: HashMap<(i32, i32, i32), Vec<usize>>,
    points: Vec<Vec3>,
}
impl Grid {
    fn new(points: Vec<Vec3>, cell: f32) -> Self {
        let mut map: HashMap<_, Vec<usize>> = HashMap::new();
        for (i, p) in points.iter().enumerate() {
            map.entry(Self::key(*p, cell)).or_default().push(i);
        }
        Self { cell, map, points }
    }
    fn key(p: Vec3, cell: f32) -> (i32, i32, i32) {
        ((p.x / cell).floor() as i32, (p.y / cell).floor() as i32, (p.z / cell).floor() as i32)
    }
    /// The k nearest points as (index, distance), nearest first.
    fn nearest(&self, p: Vec3, k: usize) -> Vec<(usize, f32)> {
        let (cx, cy, cz) = Self::key(p, self.cell);
        let mut found: Vec<(usize, f32)> = vec![];
        for ring in 0i32..64 {
            for x in -ring..=ring {
                for y in -ring..=ring {
                    for z in -ring..=ring {
                        if x.abs().max(y.abs()).max(z.abs()) != ring {
                            continue;
                        }
                        if let Some(ids) = self.map.get(&(cx + x, cy + y, cz + z)) {
                            found.extend(ids.iter().map(|&i| (i, self.points[i].distance(p))));
                        }
                    }
                }
            }
            if found.len() >= k {
                found.sort_by(|a, b| a.1.total_cmp(&b.1));
                // Every point within `ring` cells is in; anything nearer than that radius is final.
                if found[k - 1].1 <= ring as f32 * self.cell {
                    found.truncate(k);
                    return found;
                }
            }
        }
        found.sort_by(|a, b| a.1.total_cmp(&b.1));
        found.truncate(k);
        found
    }
}

fn dominant(w: &BTreeMap<usize, f32>) -> Option<usize> {
    w.iter().max_by(|a, b| a.1.total_cmp(b.1)).map(|(&j, _)| j)
}

fn bone_ids(asset: &Asset, names: &[String]) -> Vec<usize> {
    names
        .iter()
        .filter_map(|n| asset.bones.iter().position(|b| &b.name == n))
        .collect()
}

fn rest_joint(asset: &Asset, name: &str) -> Result<Vec3> {
    let i = asset.bones.iter().position(|b| b.name == name).ok_or_else(|| format!("unknown joint '{name}'"))?;
    Ok(asset.bind_matrices()[i].w_axis.truncate())
}

/// First corner UV (channel 0) of every vertex.
fn vertex_uvs(mesh: &Mesh) -> Vec<Option<Vec2>> {
    let mut uv = vec![None; mesh.positions.len()];
    for f in mesh.faces.values() {
        for (c, &v) in f.vertices.iter().enumerate() {
            if uv[v].is_none() {
                uv[v] = f.uv.first().and_then(|ch| ch.get(c)).copied();
            }
        }
    }
    uv
}

fn uv_key(uv: Vec2) -> (i64, i64) {
    ((uv.x as f64 * 2e5).round() as i64, (uv.y as f64 * 2e5).round() as i64)
}

/// Robust least-squares affine `dst ~ lin * src + t` (iteratively reweighted).
fn affine(src: &[DVec3], dst: &[DVec3]) -> Result<(DMat3, DVec3)> {
    if src.len() < 8 {
        return Err("too few corresponding vertices for a placement".into());
    }
    let mut w = vec![1.0f64; src.len()];
    let mut result = (DMat3::IDENTITY, DVec3::ZERO);
    for _ in 0..5 {
        let total: f64 = w.iter().sum();
        let ms = src.iter().zip(&w).fold(DVec3::ZERO, |a, (p, w)| a + *p * *w) / total;
        let md = dst.iter().zip(&w).fold(DVec3::ZERO, |a, (p, w)| a + *p * *w) / total;
        let (mut ss, mut sd) = (DMat3::ZERO, DMat3::ZERO);
        for ((s, d), w) in src.iter().zip(dst).zip(&w) {
            let (s, d) = (*s - ms, *d - md);
            ss += DMat3::from_cols(s * s.x, s * s.y, s * s.z) * *w;
            sd += DMat3::from_cols(d * s.x, d * s.y, d * s.z) * *w;
        }
        if ss.determinant().abs() < 1e-18 {
            return Err("degenerate placement".into());
        }
        let lin = sd * ss.inverse();
        let t = md - lin * ms;
        let mut r: Vec<f64> = src.iter().zip(dst).map(|(s, d)| (lin * *s + t - *d).length()).collect();
        let scale = {
            let mut sorted = r.clone();
            sorted.sort_by(f64::total_cmp);
            (sorted[sorted.len() / 2] * 2.0).max(1e-4)
        };
        for (w, r) in w.iter_mut().zip(r.iter_mut()) {
            *w = 1.0 / (1.0 + (*r / scale).powi(2));
        }
        result = (lin, t);
    }
    Ok(result)
}

fn guide_placement(piece: &Mesh, guide: &Mesh, side: &str) -> Result<(DMat3, DVec3)> {
    let keep = |p: Vec3| match side {
        "left" => p.x > 0.0,
        "right" => p.x < 0.0,
        _ => true,
    };
    let mut table: HashMap<(i64, i64), Vec3> = HashMap::new();
    for (v, uv) in vertex_uvs(guide).into_iter().enumerate() {
        if let Some(uv) = uv {
            if keep(guide.positions[v]) {
                table.entry(uv_key(uv)).or_insert(guide.positions[v]);
            }
        }
    }
    let (mut src, mut dst) = (vec![], vec![]);
    for (v, uv) in vertex_uvs(piece).into_iter().enumerate() {
        if let Some(g) = uv.and_then(|uv| table.get(&uv_key(uv))) {
            src.push(piece.positions[v].as_dvec3());
            dst.push(g.as_dvec3());
        }
    }
    if src.len() * 2 < piece.positions.len() {
        return Err(format!("guide shares too few UVs with the piece ({} of {})", src.len(), piece.positions.len()));
    }
    affine(&src, &dst)
}

/// Shrink a placement about the centre of the `region` vertices until the piece's mean extent is at most `size`
/// times theirs.
fn sized(piece: &Mesh, body: &Asset, mesh: &Mesh, region: &[String], size: f32, lin: DMat3, t: DVec3) -> Result<(DMat3, DVec3)> {
    let ids = bone_ids(body, region);
    let (lo, hi) = mesh
        .positions
        .iter()
        .zip(&mesh.weights)
        .filter(|(_, w)| dominant(w).is_some_and(|d| ids.contains(&d)))
        .fold((Vec3::MAX, Vec3::MIN), |a, (p, _)| (a.0.min(*p), a.1.max(*p)));
    let (plo, phi) = piece.positions.iter().map(|p| lin * p.as_dvec3() + t).fold((DVec3::MAX, DVec3::MIN), |a, p| (a.0.min(p), a.1.max(p)));
    let mean = |e: DVec3| (e.x * e.y * e.z).cbrt();
    let (have, want) = (mean(phi - plo), size as f64 * mean((hi - lo).as_dvec3()));
    if !(have > 0.0 && want > 0.0) {
        return Err("cannot size the piece: no region vertices".into());
    }
    let (f, c) = ((want / have).min(1.0), ((lo + hi) / 2.0).as_dvec3());
    Ok((lin * f, t * f + c * (1.0 - f)))
}

/// The body with each stance joint swung sideways by its angle, and the skin matrices that pose it.
fn swung(body: &Asset, body_mesh: &str, stance: &[Stance], angles: &[f32], pitch: &[f32]) -> Result<(Asset, Vec<Mat4>)> {
    let rest = body.bind_matrices();
    let mut out = body.clone();
    for ((s, &angle), &pitch) in stance.iter().zip(angles).zip(pitch) {
        let turn = Mat4::from_rotation_x(pitch) * Mat4::from_rotation_z(angle);
        for (name, turn) in std::iter::once((&s.joint, turn)).chain(s.level.iter().map(|n| (n, turn.inverse()))) {
            let i = body.bones.iter().position(|b| &b.name == name).ok_or_else(|| format!("unknown joint '{name}'"))?;
            let now = out.bind_matrices();
            let pivot = now[i].w_axis.truncate();
            let world = Mat4::from_translation(pivot) * turn * Mat4::from_translation(-pivot) * now[i];
            let local = out.bones[i].parent.map_or(world, |p| now[p].inverse() * world);
            let (scale, rotation, translation) = local.to_scale_rotation_translation();
            (out.bones[i].scale, out.bones[i].rotation, out.bones[i].translation) = (scale, rotation, translation);
        }
    }
    let pose = out.bind_matrices();
    let m = out.meshes.iter_mut().find(|m| m.name == body_mesh).ok_or("unknown body mesh")?;
    let skin: Vec<Mat4> = if m.inverse_binds.is_empty() {
        pose.iter().zip(&rest).map(|(p, r)| *p * r.inverse()).collect()
    } else {
        pose.iter().zip(&m.inverse_binds).map(|(p, i)| *p * *i).collect()
    };
    for (p, w) in m.positions.iter_mut().zip(&m.weights) {
        *p = crate::skinned_position(*p, w, &skin);
    }
    Ok((out, skin))
}

/// Middle of the points along `axis` within a height band given as fractions of `y0..y1`.
fn middle(pts: &[Vec3], y0: f32, y1: f32, band: [f32; 2], axis: usize) -> Option<f32> {
    let (a, b) = (y0 + band[0] * (y1 - y0), y0 + band[1] * (y1 - y0));
    let v: Vec<f32> = pts.iter().filter(|p| p.y >= a && p.y <= b).map(|p| p[axis]).collect();
    (v.len() >= 8).then(|| (percentile(v.clone(), 0.05) + percentile(v, 0.95)) / 2.0)
}

/// Front-to-back gap from a copy's middle to its limb's at nine heights of the copy, as (height, gap), and the
/// least-squares slope and mean of those gaps. Two bands are not enough front to back: a knee plate or a calf
/// in either one reads as a lean.
fn gaps(limb: &[Vec3], half: &[Vec3], y0: f32, y1: f32) -> Option<(f32, f32)> {
    let rows: Vec<(f32, f32)> = (1..=9)
        .filter_map(|i| {
            let f = i as f32 / 10.0;
            let band = [f - 0.04, f + 0.04];
            middle(limb, y0, y1, band, 2).zip(middle(half, y0, y1, band, 2)).map(|(l, h)| (y0 + f * (y1 - y0), l - h))
        })
        .collect();
    if rows.is_empty() {
        return None;
    }
    let n = rows.len() as f32;
    let (my, mg) = (rows.iter().map(|r| r.0).sum::<f32>() / n, rows.iter().map(|r| r.1).sum::<f32>() / n);
    let var: f32 = rows.iter().map(|r| (r.0 - my).powi(2)).sum();
    let slope = if rows.len() >= 3 && var > 0.0 { rows.iter().map(|r| (r.0 - my) * (r.1 - mg)).sum::<f32>() / var } else { 0.0 };
    Some((slope, mg))
}

/// Sideways lean of a limb from straight down: the line through the middle of the points in two height bands.
fn lean(pts: &[Vec3], y0: f32, y1: f32, bands: [[f32; 2]; 2]) -> Option<f32> {
    let dy = (bands[1][0] + bands[1][1] - bands[0][0] - bands[0][1]) / 2.0 * (y1 - y0);
    Some((middle(pts, y0, y1, bands[0], 0)? - middle(pts, y0, y1, bands[1], 0)?).atan2(dy))
}

fn foot_placement(piece: &Mesh, body: &Asset, mesh: &Mesh, side: &str, fit: f32) -> Result<(DMat3, DVec3)> {
    let foot = rest_joint(body, &format!("{side}Foot"))?;
    let toe = rest_joint(body, &format!("{side}ToeBase"))?;
    let mut fw = toe - foot;
    fw.y = 0.0;
    let fw = fw.normalize();
    let lat = Vec3::Y.cross(fw);
    let ids = bone_ids(body, &[format!("{side}Foot"), format!("{side}ToeBase")]);
    let pts: Vec<Vec3> = mesh
        .positions
        .iter()
        .zip(&mesh.weights)
        .filter(|(_, w)| dominant(w).is_some_and(|d| ids.contains(&d)))
        .map(|(p, _)| *p)
        .collect();
    if pts.is_empty() {
        return Err(format!("no {side} foot vertices on the body"));
    }
    let floor = mesh.positions.iter().map(|p| p.y).fold(f32::MAX, f32::min);
    let along: Vec<f32> = pts.iter().map(|p| (*p - foot).dot(fw)).collect();
    let (lo, hi) = along.iter().fold((f32::MAX, f32::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
    let across = pts.iter().map(|p| (*p - foot).dot(lat)).sum::<f32>() / pts.len() as f32;
    let (zmin, zmax, ymin) = piece.positions.iter().fold((f32::MAX, f32::MIN, f32::MAX), |a, p| {
        (a.0.min(p.z), a.1.max(p.z), a.2.min(p.y))
    });
    let s = fit * (hi - lo) / (zmax - zmin);
    let th = fw.x.atan2(fw.z);
    let rot = DMat3::from_rotation_y(th as f64);
    let mirror = if side == "Right" { DMat3::from_diagonal(DVec3::new(-1.0, 1.0, 1.0)) } else { DMat3::IDENTITY };
    let lin = rot * mirror * (s as f64);
    let src = DVec3::new(0.0, ymin as f64, ((zmax + zmin) / 2.0) as f64);
    let mut target = foot + fw * ((hi + lo) / 2.0) + lat * across;
    target.y = floor - 0.003;
    Ok((lin, target.as_dvec3() - lin * src))
}

fn percentile(mut v: Vec<f32>, q: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    v[((v.len() - 1) as f32 * q) as usize]
}

#[allow(clippy::too_many_arguments)]
fn limb_placement(
    piece: &Mesh,
    body: &Asset,
    mesh: &Mesh,
    start: &str,
    end: &str,
    region: &[String],
    fit: f32,
    girth: f32,
    mirror: bool,
    cover: bool,
) -> Result<(DMat3, DVec3)> {
    let a = rest_joint(body, start)?;
    let b = rest_joint(body, end)?;
    let axis = (b - a).normalize();
    let ids = bone_ids(body, region);
    let (body_r, along): (Vec<f32>, Vec<f32>) = mesh
        .positions
        .iter()
        .zip(&mesh.weights)
        .filter(|(_, w)| dominant(w).is_some_and(|d| ids.contains(&d)))
        .map(|(p, _)| {
            let d = *p - a;
            ((d - axis * d.dot(axis)).length(), d.dot(axis))
        })
        .unzip();
    let above = if cover { (-percentile(along, 0.02)).max(0.0) } else { 0.0 };
    let (lo, hi) = piece.positions.iter().fold((Vec3::MAX, Vec3::MIN), |acc, p| (acc.0.min(*p), acc.1.max(*p)));
    let centre = Vec3::new((lo.x + hi.x) / 2.0, 0.0, (lo.z + hi.z) / 2.0);
    let src_r: Vec<f32> = piece.positions.iter().map(|p| Vec3::new(p.x - centre.x, 0.0, p.z - centre.z).length()).collect();
    let (body_r, src_r) = (percentile(body_r, 0.9), percentile(src_r, 0.9));
    if body_r <= 0.0 || src_r <= 0.0 {
        return Err(format!("cannot measure the limb {start}-{end}"));
    }
    let length = fit * (a.distance(b) + above) / (hi.y - lo.y);
    let radial = girth * body_r / src_r;
    // Body frame: down the limb, the body's front made perpendicular to it, and the side completing the frame.
    let front = (Vec3::Z - axis * Vec3::Z.dot(axis)).try_normalize().unwrap_or(Vec3::X);
    let side = front.cross(axis); // right-handed with (-axis, front)
    // Source frame: -Y down the piece, +Z front, +X side; scale radially and along the axis, then mirror.
    let to_body = DMat3::from_cols(side.as_dvec3(), (-axis).as_dvec3(), front.as_dvec3());
    let scale = DMat3::from_diagonal(DVec3::new(radial as f64, length as f64, radial as f64));
    let flip = if mirror { DMat3::from_diagonal(DVec3::new(-1.0, 1.0, 1.0)) } else { DMat3::IDENTITY };
    let lin = to_body * flip * scale;
    let top = Vec3::new(centre.x, hi.y, centre.z).as_dvec3();
    Ok((lin, (a - axis * above).as_dvec3() - lin * top))
}

#[allow(clippy::too_many_arguments)]
fn span_placement(
    piece: &Mesh,
    body: &Asset,
    mesh: &Mesh,
    left: &str,
    right: &str,
    region: &[String],
    band: f32,
    fit: f32,
    lift: f32,
    left_end: Option<&str>,
    right_end: Option<&str>,
    top: &[String],
    rise: f32,
) -> Result<(DMat3, DVec3)> {
    let (l, r) = (rest_joint(body, left)?, rest_joint(body, right)?);
    let across = (l - r).normalize();
    let ids = bone_ids(body, region);
    let ends = match (left_end, right_end) {
        (Some(a), Some(b)) => Some((rest_joint(body, a)?, rest_joint(body, b)?)),
        _ => None,
    };
    // Near a socket: within `band` metres, or within the first `band` of the upper arm when the elbows are given.
    let near = |p: Vec3| -> bool {
        match ends {
            Some((le, re)) => [(l, le), (r, re)].iter().any(|&(s, e)| {
                let axis = e - s;
                let t = (p - s).dot(axis) / axis.length_squared();
                t <= band && p.distance(s) < axis.length() * 0.8
            }),
            None => p.distance(l) < band || p.distance(r) < band,
        }
    };
    let widths: Vec<f32> = mesh
        .positions
        .iter()
        .zip(&mesh.weights)
        .filter(|(p, w)| near(**p) && dominant(w).is_some_and(|d| ids.contains(&d)))
        .map(|(p, _)| (*p - (l + r) / 2.0).dot(across))
        .collect();
    let width = if widths.len() < 8 {
        l.distance(r)
    } else {
        percentile(widths.clone(), 0.995) - percentile(widths, 0.005)
    };
    let (lo, hi) = piece.positions.iter().fold((Vec3::MAX, Vec3::MIN), |acc, p| (acc.0.min(*p), acc.1.max(*p)));
    let s = fit * width / (hi.x - lo.x);
    let th = across.z.atan2(across.x) as f64;
    let lin = DMat3::from_rotation_y(-th) * (s as f64);
    let centre = ((lo + hi) / 2.0).as_dvec3();
    let mut target = ((l + r) / 2.0 + Vec3::Y * lift).as_dvec3();
    if !top.is_empty() {
        let ids = bone_ids(body, top);
        let ys: Vec<f32> = mesh
            .positions
            .iter()
            .zip(&mesh.weights)
            .filter(|(_, w)| dominant(w).is_some_and(|d| ids.contains(&d)))
            .map(|(p, _)| p.y)
            .collect();
        if ys.is_empty() {
            return Err("no body vertices follow the span's top joints".into());
        }
        target.y = (percentile(ys, 0.995) + rise - s * (hi.y - lo.y) / 2.0) as f64;
    }
    Ok((lin, target - lin * centre))
}

#[allow(clippy::too_many_arguments)]
fn box_placement(
    piece: &Mesh,
    body: &Asset,
    mesh: &Mesh,
    region: &[String],
    top: &[String],
    top_offset: f32,
    bottom: &[String],
    bottom_offset: f32,
    fit: f32,
) -> Result<(DMat3, DVec3)> {
    let mean = |names: &[String]| -> Result<Vec3> {
        let mut acc = Vec3::ZERO;
        for n in names {
            acc += rest_joint(body, n)?;
        }
        Ok(acc / names.len().max(1) as f32)
    };
    let (y1, y0) = (mean(top)?.y + top_offset, mean(bottom)?.y + bottom_offset);
    let ids = bone_ids(body, region);
    let pts: Vec<Vec3> = mesh
        .positions
        .iter()
        .zip(&mesh.weights)
        .filter(|(p, w)| p.y >= y0 && p.y <= y1 && dominant(w).is_some_and(|d| ids.contains(&d)))
        .map(|(p, _)| *p)
        .collect();
    if pts.len() < 16 {
        return Err("too few body vertices to measure the box".into());
    }
    let xs: Vec<f32> = pts.iter().map(|p| p.x).collect();
    let zs: Vec<f32> = pts.iter().map(|p| p.z).collect();
    let (x0, x1) = (percentile(xs.clone(), 0.005), percentile(xs, 0.995));
    let (z0, z1) = (percentile(zs.clone(), 0.005), percentile(zs, 0.995));
    let (lo, hi) = piece.positions.iter().fold((Vec3::MAX, Vec3::MIN), |acc, p| (acc.0.min(*p), acc.1.max(*p)));
    let scale = DVec3::new(
        (fit * (x1 - x0) / (hi.x - lo.x)) as f64,
        ((y1 - y0) / (hi.y - lo.y)) as f64,
        (fit * (z1 - z0) / (hi.z - lo.z)) as f64,
    );
    let lin = DMat3::from_diagonal(scale);
    let src = DVec3::new(((lo.x + hi.x) / 2.0) as f64, lo.y as f64, ((lo.z + hi.z) / 2.0) as f64);
    let target = DVec3::new(((x0 + x1) / 2.0) as f64, y0 as f64, ((z0 + z1) / 2.0) as f64);
    Ok((lin, target - lin * src))
}

/// Place, mirror and skin a piece on a body. Returns the worn asset on the body's bones.
fn place(copy: &Placement, src: &Mesh, body: &Asset, bm: &Mesh, guides: &BTreeMap<String, Asset>) -> Result<(DMat3, DVec3)> {
    Ok(match copy {
        Placement::Guide { mesh, side, size, region } => {
            let g = guides.get(mesh).ok_or("missing guide")?;
            let gm = g.meshes.iter().max_by_key(|m| m.positions.len()).ok_or("empty guide")?;
            let (lin, t) = guide_placement(src, gm, side)?;
            match size {
                Some(size) => sized(src, body, bm, region, *size, lin, t)?,
                None => (lin, t),
            }
        }
        Placement::Foot { side, fit } => foot_placement(src, body, bm, side, *fit)?,
        Placement::Box { region, top, top_offset, bottom, bottom_offset, fit } => {
            box_placement(src, body, bm, region, top, *top_offset, bottom, *bottom_offset, *fit)?
        }
        Placement::Span { left, right, region, band, fit, lift, left_end, right_end, top, rise } => span_placement(
            src,
            body,
            bm,
            left,
            right,
            region,
            *band,
            *fit,
            *lift,
            left_end.as_deref(),
            right_end.as_deref(),
            top,
            *rise,
        )?,
        Placement::Limb { start, end, region, fit, girth, mirror, cover } => {
            limb_placement(src, body, bm, start, end, region, *fit, *girth, *mirror, *cover)?
        }
        Placement::Matrix { matrix } => {
            let m = Mat4::from_cols_array(matrix).as_dmat4();
            (DMat3::from_mat4(m), m.w_axis.truncate())
        }
    })
}

pub fn fit(body: &Asset, body_mesh: &str, piece: &Asset, guides: &BTreeMap<String, Asset>, spec: &FitSpec) -> Result<(Asset, Value)> {
    let bm = body.meshes.iter().find(|m| m.name == body_mesh).ok_or("unknown body mesh")?;
    if bm.weights.len() != bm.positions.len() {
        return Err("body mesh is not skinned".into());
    }
    let allowed = bone_ids(body, &spec.joints);
    if allowed.is_empty() {
        return Err("none of the joints exist on the body".into());
    }
    let rest_binds = bm.inverse_binds.clone();
    let rest_bones = body.bones.clone();
    let mut swing = vec![0.0f32; spec.stance.len()];
    let mut pitch = vec![0.0f32; spec.stance.len()];
    let mut slide = vec![0.0f64; spec.copies.len()];
    let mut stood = None;
    if !spec.stance.is_empty() {
        let src = piece.meshes.iter().max_by_key(|m| m.positions.len()).ok_or("empty piece")?;
        let centre = spec.stance.iter().map(|s| rest_joint(body, &s.joint).map(|p| p.x)).sum::<Result<f32>>()? / swing.len() as f32;
        for _ in 0..4 {
            let (posed, _) = swung(body, body_mesh, &spec.stance, &swing, &pitch)?;
            let pm = posed.meshes.iter().find(|m| m.name == body_mesh).ok_or("unknown body mesh")?;
            for ((s, angle), pitch) in spec.stance.iter().zip(swing.iter_mut()).zip(pitch.iter_mut()) {
                let copy = spec.copies.get(s.copy).ok_or("stance names a missing copy")?;
                let (lin, t) = place(copy, src, &posed, pm, guides)?;
                let placed: Vec<Vec3> = src.positions.iter().map(|p| (lin * p.as_dvec3() + t).as_vec3()).collect();
                let (y0, y1) = placed.iter().fold((f32::MAX, f32::MIN), |a, p| (a.0.min(p.y), a.1.max(p.y)));
                let side = (rest_joint(body, &s.joint)?.x - centre).signum();
                let ids = bone_ids(body, &s.region);
                let limb: Vec<Vec3> = pm
                    .positions
                    .iter()
                    .zip(&pm.weights)
                    .filter(|(_, w)| dominant(w).is_some_and(|d| ids.contains(&d)))
                    .map(|(p, _)| *p)
                    .collect();
                let half: Vec<Vec3> = placed.iter().filter(|p| (p.x - centre) * side > 0.0).copied().collect();
                let (want, have) = lean(&half, y0, y1, s.bands)
                    .zip(lean(&limb, y0, y1, s.bands))
                    .ok_or_else(|| format!("cannot measure the stance of '{}'", s.joint))?;
                *angle += want - have;
                if s.centre {
                    if let Some((slope, _)) = gaps(&limb, &half, y0, y1) {
                        *pitch = (*pitch - slope.atan()).clamp(-MAX_PITCH, MAX_PITCH);
                    }
                }
            }
        }
        let posed = swung(body, body_mesh, &spec.stance, &swing, &pitch)?;
        let pm = posed.0.meshes.iter().find(|m| m.name == body_mesh).ok_or("unknown body mesh")?;
        let mut means = vec![vec![]; spec.copies.len()];
        for s in spec.stance.iter().filter(|s| s.centre) {
            let (lin, t) = place(&spec.copies[s.copy], src, &posed.0, pm, guides)?;
            let placed: Vec<Vec3> = src.positions.iter().map(|p| (lin * p.as_dvec3() + t).as_vec3()).collect();
            let (y0, y1) = placed.iter().fold((f32::MAX, f32::MIN), |a, p| (a.0.min(p.y), a.1.max(p.y)));
            let side = (rest_joint(body, &s.joint)?.x - centre).signum();
            let ids = bone_ids(body, &s.region);
            let limb: Vec<Vec3> =
                pm.positions.iter().zip(&pm.weights).filter(|(_, w)| dominant(w).is_some_and(|d| ids.contains(&d))).map(|(p, _)| *p).collect();
            let half: Vec<Vec3> = placed.iter().filter(|p| (p.x - centre) * side > 0.0).copied().collect();
            if let Some((_, mean)) = gaps(&limb, &half, y0, y1) {
                means[s.copy].push(mean as f64);
            }
        }
        for (shift, gap) in slide.iter_mut().zip(&means) {
            if !gap.is_empty() {
                *shift = gap.iter().sum::<f64>() / gap.len() as f64;
            }
        }
        stood = Some(posed);
    }
    let (body, bm) = match &stood {
        Some((posed, _)) => (posed, posed.meshes.iter().find(|m| m.name == body_mesh).ok_or("unknown body mesh")?),
        None => (body, bm),
    };
    let pool: Vec<usize> = (0..bm.positions.len())
        .filter(|&v| dominant(&bm.weights[v]).is_some_and(|d| allowed.contains(&d)))
        .collect();
    let grid = Grid::new(pool.iter().map(|&v| bm.positions[v]).collect(), 0.02);
    let mut out = Mesh {
        name: piece.name.clone(),
        positions: vec![],
        faces: BTreeMap::new(),
        seams: Default::default(),
        weights: vec![],
        inverse_binds: rest_binds,
        ..Mesh::default()
    };
    let mut report = vec![];
    for (c, copy) in spec.copies.iter().enumerate() {
        for src in &piece.meshes {
            let (lin, mut t) = place(copy, src, body, bm, guides)?;
            t.z += slide[c];
            let mirrored = lin.determinant() < 0.0;
            let normal = lin.inverse().transpose();
            let base = out.positions.len();
            out.positions.extend(src.positions.iter().map(|p| (lin * p.as_dvec3() + t).as_vec3()));
            for (id, f) in &src.faces {
                let mut f = f.clone();
                f.vertices.iter_mut().for_each(|v| *v += base);
                f.normals.iter_mut().for_each(|n| *n = (normal * n.as_dvec3()).normalize_or_zero().as_vec3());
                if mirrored {
                    f.vertices.reverse();
                    f.normals.reverse();
                    f.uv.iter_mut().for_each(|ch| ch.reverse());
                    f.colors.iter_mut().for_each(|ch| ch.reverse());
                }
                out.faces.insert(format!("c{c}_{}_{id}", src.name), f);
            }
            out.seams.extend(src.seams.iter().map(|e| edge(e[0] + base, e[1] + base)));
            let (s, _) = (lin.determinant().abs().cbrt(), ());
            report.push(json!({"copy":c,"mesh":src.name,"mirrored":mirrored,"scale":s,
                "translation":[t.x,t.y,t.z]}));
        }
    }
    for p in &out.positions {
        let near = grid.nearest(*p, spec.neighbours.max(1));
        let mut acc: BTreeMap<usize, f32> = BTreeMap::new();
        let total: f32 = near.iter().map(|(_, d)| 1.0 / d.max(0.001).powi(3)).sum();
        for (i, d) in &near {
            let w = 1.0 / d.max(0.001).powi(3) / total;
            for (&j, &bw) in &bm.weights[pool[*i]] {
                if allowed.contains(&j) {
                    *acc.entry(j).or_default() += w * bw;
                }
            }
        }
        let mut top: Vec<_> = acc.into_iter().filter(|(_, w)| *w > 1e-4).collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        top.truncate(4);
        let sum: f32 = top.iter().map(|(_, w)| w).sum();
        let row: BTreeMap<usize, f32> = if sum > 0.0 {
            top.into_iter().map(|(j, w)| (j, w / sum)).collect()
        } else {
            BTreeMap::from([(allowed[0], 1.0)])
        };
        out.weights.push(row);
    }
    if let Some((_, skin)) = &stood {
        // Back to rest: undo each vertex's own blended stance transform, the inverse of what the engine applies.
        let back: Vec<Mat4> = out
            .weights
            .iter()
            .map(|w| w.iter().fold(Mat4::ZERO, |m, (&j, &v)| m + skin[j] * v).inverse())
            .collect();
        for (p, m) in out.positions.iter_mut().zip(&back) {
            *p = m.transform_point3(*p);
        }
        for f in out.faces.values_mut() {
            for (n, &v) in f.normals.iter_mut().zip(&f.vertices) {
                *n = back[v].inverse().transpose().transform_vector3(*n).normalize_or_zero();
            }
        }
    }
    let asset = Asset {
        sockets: Default::default(),
        version: 2,
        name: piece.name.clone(),
        pivot: Vec3::ZERO,
        materials: piece.materials.clone(),
        images: piece.images.clone(),
        meshes: vec![out],
        bones: rest_bones,
        clips: Default::default(),
        morph_tracks: Default::default(),
        clip_extras: Default::default(),
        looping: Default::default(),
    };
    asset.validate()?;
    let stance: Vec<f32> = swing.iter().map(|a| a.to_degrees()).collect();
    let pitch: Vec<f32> = pitch.iter().map(|a| a.to_degrees()).collect();
    Ok((asset, json!({"copies":report,"pool_vertices":pool.len(),"stance_degrees":stance,"pitch_degrees":pitch})))
}

/// Body vertices each slot replaces: {slot: [vertex]} for slots given as {slot: [joint]}.
pub fn regions(body: &Asset, body_mesh: &str, spec: &BTreeMap<String, Vec<String>>) -> Result<Value> {
    let bm = body.meshes.iter().find(|m| m.name == body_mesh).ok_or("unknown body mesh")?;
    if bm.weights.len() != bm.positions.len() {
        return Err("body mesh is not skinned".into());
    }
    let mut out = serde_json::Map::new();
    for (slot, joints) in spec {
        let ids = bone_ids(body, joints);
        let verts: Vec<usize> = (0..bm.positions.len())
            .filter(|&v| dominant(&bm.weights[v]).is_some_and(|d| ids.contains(&d)))
            .collect();
        out.insert(slot.clone(), json!(verts));
    }
    Ok(Value::Object(out))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoverageSpec {
    /// Body vertices hidden by the worn slots ({slot: [vertex]}, as `wear-regions` writes).
    pub hidden: BTreeMap<String, Vec<usize>>,
    /// Worn pieces (.jasset on the body's bones).
    pub pieces: Vec<String>,
    /// Poses to test: an empty clip is the rest pose.
    #[serde(default)]
    pub poses: Vec<(String, f32)>,
    #[serde(default = "behind")]
    pub behind: f32,
    /// Where the body is thicker than twice `behind`, cast from its middle instead, at most this far in: trousers
    /// narrower than a heavy thigh still stand in for it, while a finger keeps the shallow start.
    #[serde(default)]
    pub deep: f32,
    #[serde(default = "reach")]
    pub reach: f32,
    #[serde(default = "tilt")]
    pub tilt_degrees: f32,
    /// Slots whose piece is a closed shape standing in for the region (gloves, boots): the body there never
    /// shows, so its uncovered area is reported but its vertices are not listed to keep.
    #[serde(default)]
    pub solid: Vec<String>,
    /// Also list hidden vertices within this many metres (at rest) of one that faces an opening: an opening is
    /// looked into at an angle, past body whose own normal still meets the piece.
    #[serde(default)]
    pub rim: f32,
}
fn behind() -> f32 {
    0.06
}
fn reach() -> f32 {
    0.30
}
fn tilt() -> f32 {
    20.0
}

fn posed_positions(
    body: &Asset,
    owner: &Asset,
    mesh: &Mesh,
    clip: &str,
    time: f32,
) -> Result<Vec<Vec3>> {
    let weights = if !clip.is_empty() && owner.clips.contains_key(clip) {
        crate::animation::sample_weights(owner, &mesh.name, clip, time, true)?
    } else {
        mesh.morph_defaults.clone()
    };
    let mut positions = crate::surface::morphed_positions(mesh, &weights);
    if !clip.is_empty() {
        let matrices = crate::skin_matrices(body, mesh, clip, time, true)?;
        for (p, influences) in positions.iter_mut().zip(&mesh.weights) {
            if influences.keys().any(|&joint| joint >= matrices.len()) {
                return Err(format!(
                    "piece '{}' references a joint outside the body rig",
                    mesh.name
                ));
            }
            *p = crate::skinned_position(*p, influences, &matrices);
        }
    }
    Ok(positions)
}

fn vec(v: Vec3) -> ir::Vec3 {
    ir::Vec3::from_array(v.to_array())
}

/// Hidden body area no piece covers, per pose and slot, plus every hidden vertex that faces an opening in any pose.
pub fn coverage(body: &Asset, body_mesh: &str, pieces: &[Asset], spec: &CoverageSpec) -> Result<Value> {
    let bm = body.meshes.iter().find(|m| m.name == body_mesh).ok_or("unknown body mesh")?;
    let mut tris = vec![];
    for f in bm.faces.values() {
        for t in f.triangles(&bm.positions)? {
            tris.push(t.map(|i| f.vertices[i]));
        }
    }
    let poses = if spec.poses.is_empty() { vec![(String::new(), 0.0)] } else { spec.poses.clone() };
    let tilt = spec.tilt_degrees.to_radians();
    let mut results = vec![];
    let mut exposed = std::collections::BTreeSet::new();
    for (clip, time) in &poses {
        let body_pos = posed_positions(body, body, bm, clip, *time)?;
        let mut normal = vec![Vec3::ZERO; body_pos.len()];
        let mut area = vec![0f32; body_pos.len()];
        for t in &tris {
            let n = (body_pos[t[1]] - body_pos[t[0]]).cross(body_pos[t[2]] - body_pos[t[0]]);
            for &v in t {
                normal[v] += n;
                area[v] += n.length() / 6.0;
            }
        }
        let inside = (spec.deep > spec.behind).then(|| {
            let mut scene = ir::Scene::default();
            let mut geometry = ir::Mesh::default();
            for t in &tris {
                let idx = geometry.positions.len() as u32;
                geometry.indices.push([idx, idx + 1, idx + 2]);
                for &v in t {
                    geometry.positions.push(vec(body_pos[v]));
                    geometry.normals.push(ir::Vec3::Y);
                }
            }
            geometry.recompute_bounds();
            geometry.ensure_uvs();
            let mid = scene.add_mesh(geometry);
            scene.add_object(ir::SceneObject::new(0, "body", mid));
            SceneBvh::build(&scene, false, 0)
        });
        let mut scene = ir::Scene::default();
        let mut geometry = ir::Mesh::default();
        for piece in pieces {
            for m in &piece.meshes {
                let pos = posed_positions(body, piece, m, clip, *time)?;
                for f in m.faces.values() {
                    for t in f.triangles(&pos)? {
                        let idx = geometry.positions.len() as u32;
                        geometry.indices.push([idx, idx + 1, idx + 2]);
                        for c in t {
                            geometry.positions.push(vec(pos[f.vertices[c]]));
                            geometry.normals.push(ir::Vec3::Y);
                        }
                    }
                }
            }
        }
        geometry.recompute_bounds();
        geometry.ensure_uvs();
        let mid = scene.add_mesh(geometry);
        scene.add_object(ir::SceneObject::new(0, "worn", mid));
        let bvh = SceneBvh::build(&scene, false, 0);
        let mut per_slot = serde_json::Map::new();
        let (mut hidden_total, mut open_total, mut normal_open_total) = (0f32, 0f32, 0f32);
        for (slot, verts) in &spec.hidden {
            let (mut open, mut normal_open, mut hidden) = (0f32, 0f32, 0f32);
            for &v in verts {
                let Some(&p) = body_pos.get(v) else { continue };
                let n = normal[v].normalize_or_zero();
                if n == Vec3::ZERO {
                    continue;
                }
                hidden += area[v];
                let t = n.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
                let b = n.cross(t);
                let mut dirs = vec![n];
                for d in [t, -t, b, -b] {
                    dirs.push((n * tilt.cos() + d * tilt.sin()).normalize());
                }
                // Start depth: `behind`, or half the body's thickness here when that is more, up to `deep`.
                let start = inside.as_ref().map_or(spec.behind, |body| {
                    let through = ir::Ray::new(vec(p - n * 0.002), vec(-n), 0.0, 2.0 * spec.deep);
                    let half = body.intersect_closest(&through).map_or(spec.deep, |hit| (hit.t + 0.002) / 2.0);
                    half.clamp(spec.behind, spec.deep)
                });
                let miss: Vec<bool> = dirs
                    .iter()
                    .map(|d| {
                        let ray = ir::Ray::new(vec(p - *d * start), vec(*d), 0.0, start + spec.reach);
                        !bvh.intersect_occluded(&ray)
                    })
                    .collect();
                if miss[0] {
                    normal_open += area[v];
                    if !spec.solid.contains(slot) {
                        exposed.insert(v);
                    }
                }
                if miss.iter().any(|m| *m) {
                    open += area[v];
                }
            }
            hidden_total += hidden;
            open_total += open;
            normal_open_total += normal_open;
            per_slot.insert(slot.clone(), json!({"hidden_cm2":hidden*1e4,"open_cm2":open*1e4,"open_facing_cm2":normal_open*1e4}));
        }
        results.push(json!({"clip":clip,"time":time,"hidden_cm2":hidden_total*1e4,"open_cm2":open_total*1e4,
            "open_facing_cm2":normal_open_total*1e4,"slots":per_slot}));
    }
    if spec.rim > 0.0 && !exposed.is_empty() {
        let hidden: Vec<usize> = spec
            .hidden
            .iter()
            .filter(|(slot, _)| !spec.solid.contains(slot))
            .flat_map(|(_, verts)| verts.iter().copied())
            .filter(|&v| v < bm.positions.len())
            .collect();
        let grid = Grid::new(hidden.iter().map(|&v| bm.positions[v]).collect(), spec.rim);
        for v in exposed.clone() {
            let p = bm.positions[v];
            let (cx, cy, cz) = Grid::key(p, grid.cell);
            for (x, y, z) in (-1..=1).flat_map(|x| (-1..=1).flat_map(move |y| (-1..=1).map(move |z| (x, y, z)))) {
                for &i in grid.map.get(&(cx + x, cy + y, cz + z)).into_iter().flatten() {
                    if grid.points[i].distance(p) <= spec.rim {
                        exposed.insert(hidden[i]);
                    }
                }
            }
        }
    }
    // Hidden vertices that face an opening in any tested pose, and its rim: keep these visible rather than show a
    // hole.
    Ok(json!({"poses":results,"exposed_vertices":exposed}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_recovers_a_placement_despite_outliers() {
        let lin = DMat3::from_rotation_y(0.4) * DMat3::from_diagonal(DVec3::new(1.3, 0.8, 1.1));
        let t = DVec3::new(0.2, 1.4, -0.1);
        let src: Vec<DVec3> = (0..200)
            .map(|i| DVec3::new((i % 7) as f64 * 0.03, (i % 11) as f64 * 0.02, (i % 5) as f64 * 0.05))
            .collect();
        let mut dst: Vec<DVec3> = src.iter().map(|p| lin * *p + t).collect();
        for d in dst.iter_mut().step_by(17) {
            *d += DVec3::new(0.0, 0.3, 0.0); // shards like the old per-vertex fits
        }
        let (fit, shift) = affine(&src, &dst).unwrap();
        assert!((fit - lin).to_cols_array().iter().all(|v| v.abs() < 0.02));
        assert!((shift - t).length() < 0.01);
    }

    #[test]
    fn grid_matches_brute_force_neighbours() {
        let pts: Vec<Vec3> = (0..500).map(|i| Vec3::new((i * 37 % 101) as f32, (i * 53 % 89) as f32, (i % 13) as f32) * 0.01).collect();
        let grid = Grid::new(pts.clone(), 0.02);
        let q = Vec3::new(0.31, 0.47, 0.05);
        let mut brute: Vec<(usize, f32)> = pts.iter().enumerate().map(|(i, p)| (i, p.distance(q))).collect();
        brute.sort_by(|a, b| a.1.total_cmp(&b.1));
        let found = grid.nearest(q, 8);
        assert_eq!(found.iter().map(|f| f.0).collect::<Vec<_>>(), brute[..8].iter().map(|f| f.0).collect::<Vec<_>>());
    }

    fn quad(name: &str, y: f32, size: f32, normal_up: bool) -> Mesh {
        let positions = vec![
            Vec3::new(-size, y, -size),
            Vec3::new(size, y, -size),
            Vec3::new(size, y, size),
            Vec3::new(-size, y, size),
        ];
        let vertices = if normal_up { vec![0, 3, 2, 1] } else { vec![0, 1, 2, 3] };
        let face = Face { vertices, material: 0, uv: vec![vec![Vec2::ZERO; 4]], normals: vec![], ..Face::default() };
        Mesh {
            name: name.into(),
            positions,
            faces: BTreeMap::from([("f".to_string(), face)]),
            seams: Default::default(),
            weights: vec![BTreeMap::from([(0, 1.0)]); 4],
            inverse_binds: vec![Mat4::IDENTITY],
            ..Mesh::default()
        }
    }

    fn asset(meshes: Vec<Mesh>) -> Asset {
        Asset {
            sockets: Default::default(),
            version: 2,
            name: "t".into(),
            pivot: Vec3::ZERO,
            materials: vec![serde_json::from_str(r#"{"name":"m"}"#).unwrap()],
            images: Default::default(),
            meshes,
            bones: vec![Bone { name: "Root".into(), parent: None, translation: Vec3::ZERO, rotation: glam::Quat::IDENTITY, scale: Vec3::ONE }],
            clips: Default::default(),
            morph_tracks: Default::default(),
            clip_extras: Default::default(),
            looping: Default::default(),
        }
    }

    #[test]
    fn coverage_counts_hidden_skin_with_nothing_over_it() {
        let body = asset(vec![quad("body", 0.0, 0.1, true)]);
        let spec = |pieces: Vec<String>| CoverageSpec {
            hidden: BTreeMap::from([("chest".to_string(), vec![0, 1, 2, 3])]),
            pieces,
            poses: vec![],
            behind: 0.06,
            deep: 0.0,
            reach: 0.3,
            tilt_degrees: 0.0,
            solid: vec![],
            rim: 0.0,
        };
        let shell = asset(vec![quad("shell", 0.05, 0.3, true)]);
        let covered = coverage(&body, "body", &[shell], &spec(vec!["shell".into()])).unwrap();
        assert_eq!(covered["poses"][0]["open_facing_cm2"].as_f64().unwrap(), 0.0);
        let open = coverage(&body, "body", &[], &spec(vec![])).unwrap();
        assert!(open["poses"][0]["open_facing_cm2"].as_f64().unwrap() > 0.0);
        assert_eq!(open["exposed_vertices"].as_array().unwrap().len(), 4);
        // A closed replacement reports the same open area but keeps no body vertex.
        let closed = coverage(&body, "body", &[], &CoverageSpec { solid: vec!["chest".into()], ..spec(vec![]) }).unwrap();
        assert_eq!(closed["poses"][0]["open_facing_cm2"], open["poses"][0]["open_facing_cm2"]);
        assert!(closed["exposed_vertices"].as_array().unwrap().is_empty());
        // A shell over one side leaves the far two vertices facing the opening; the rim takes in the near two.
        let mut half = quad("shell", 0.05, 0.12, true);
        half.positions.iter_mut().for_each(|p| p.x -= 0.07);
        let half = asset(vec![half]);
        let part = coverage(&body, "body", std::slice::from_ref(&half), &spec(vec!["shell".into()])).unwrap();
        assert_eq!(part["exposed_vertices"].as_array().unwrap().len(), 2);
        let rimmed = coverage(&body, "body", &[half], &CoverageSpec { rim: 0.21, ..spec(vec!["shell".into()]) }).unwrap();
        assert_eq!(rimmed["exposed_vertices"].as_array().unwrap().len(), 4);
        // A shell 0.1 m inside a slab 0.4 m thick stands in for it once rays start from the slab's middle; under
        // a slab 0.04 m thick the same shell is past the far side and the skin stays open.
        let slab = |thick: f32| {
            let mut top = quad("body", 0.0, 0.1, true);
            let under = quad("body", -thick, 0.3, false);
            top.positions.extend(&under.positions);
            top.weights.extend(under.weights.clone());
            let mut face = under.faces["f"].clone();
            face.vertices.iter_mut().for_each(|v| *v += 4);
            top.faces.insert("g".into(), face);
            asset(vec![top])
        };
        let sunk = asset(vec![quad("shell", -0.1, 0.3, true)]);
        let open = |thick: f32, deep: f32| {
            let spec = CoverageSpec { deep, ..spec(vec!["shell".into()]) };
            coverage(&slab(thick), "body", std::slice::from_ref(&sunk), &spec).unwrap()["poses"][0]["open_facing_cm2"].as_f64().unwrap()
        };
        assert!(open(0.4, 0.0) > 0.0);
        assert_eq!(open(0.4, 0.15), 0.0);
        assert!(open(0.04, 0.15) > 0.0);
    }

    /// A leg as a ring-stacked tube hanging from `top`, leaning sideways by `lean` radians, all on joint `bone`.
    fn leg(name: &str, top: Vec3, lean: f32, bone: usize, bones: usize) -> Mesh {
        let mut positions = vec![];
        for level in 0..=40 {
            for k in 0..16 {
                let a = k as f32 * std::f32::consts::TAU / 16.0;
                let p = Vec3::new(0.05 * a.cos(), -0.025 * level as f32, 0.05 * a.sin());
                positions.push(top + glam::Quat::from_rotation_z(lean) * p);
            }
        }
        let faces = (0..40usize)
            .flat_map(|l| (0..16usize).map(move |k| (l, k)))
            .map(|(l, k)| {
                let (a, b) = (l * 16 + k, l * 16 + (k + 1) % 16);
                let face = Face { vertices: vec![a, b, b + 16, a + 16], material: 0, uv: vec![vec![Vec2::ZERO; 4]], normals: vec![], ..Face::default() };
                (format!("f{a}"), face)
            })
            .collect();
        let weights = vec![BTreeMap::from([(bone, 1.0)]); positions.len()];
        Mesh { name: name.into(), positions, faces, seams: Default::default(), weights, inverse_binds: vec![Mat4::IDENTITY; bones], ..Mesh::default() }
    }

    #[test]
    fn stance_lets_straight_trousers_follow_splayed_legs() {
        let bone = |name: &str, parent, t: Vec3| Bone { name: name.into(), parent, translation: t, rotation: glam::Quat::IDENTITY, scale: Vec3::ONE };
        let lean = 10f32.to_radians();
        let foot = glam::Quat::from_rotation_z(lean) * Vec3::new(0.0, -1.0, 0.0);
        let mut left = leg("body", Vec3::new(0.1, 1.0, 0.0), lean, 1, 5);
        let right = leg("body", Vec3::new(-0.1, 1.0, 0.0), -lean, 2, 5);
        let base = left.positions.len();
        left.positions.extend(&right.positions);
        left.weights.extend(right.weights.clone());
        left.faces.extend(right.faces.into_iter().map(|(id, mut f)| {
            f.vertices.iter_mut().for_each(|v| *v += base);
            (format!("r{id}"), f)
        }));
        let mut body = asset(vec![left]);
        body.bones = vec![
            bone("Hips", None, Vec3::new(0.0, 1.0, 0.0)),
            bone("LeftUpLeg", Some(0), Vec3::new(0.1, 0.0, 0.0)),
            bone("RightUpLeg", Some(0), Vec3::new(-0.1, 0.0, 0.0)),
            bone("LeftFoot", Some(1), foot),
            bone("RightFoot", Some(2), Vec3::new(-foot.x, foot.y, 0.0)),
        ];
        body.meshes[0].inverse_binds = body.bind_matrices().iter().map(|m| m.inverse()).collect();
        let mut trousers = leg("trousers", Vec3::new(0.1, 1.0, 0.0), 0.0, 0, 1);
        let other = leg("trousers", Vec3::new(-0.1, 1.0, 0.0), 0.0, 0, 1);
        let base = trousers.positions.len();
        trousers.positions.extend(&other.positions);
        trousers.faces.extend(other.faces.into_iter().map(|(id, mut f)| {
            f.vertices.iter_mut().for_each(|v| *v += base);
            (format!("r{id}"), f)
        }));
        trousers.weights.clear();
        trousers.inverse_binds.clear();
        let piece = asset(vec![trousers]);
        let spec = |stance: &str| -> FitSpec {
            serde_json::from_str(&format!(
                r#"{{"joints":["Hips","LeftUpLeg","RightUpLeg"],"copies":[{{"box":{{"region":["LeftUpLeg","RightUpLeg"],
                "top":["Hips"],"top_offset":0.0,"bottom":["LeftFoot","RightFoot"],"bottom_offset":0.0,"fit":1.0}}}}],"stance":{stance}}}"#
            ))
            .unwrap()
        };
        let ankle = |a: &Asset| {
            let low: Vec<f32> = a.meshes[0].positions.iter().filter(|p| p.x > 0.0 && p.y < 0.2).map(|p| p.x).collect();
            low.iter().sum::<f32>() / low.len() as f32
        };
        let want = 0.1 + foot.x * 0.92; // the splayed leg's centre near the ankle
        let (stretched, _) = fit(&body, "body", &piece, &BTreeMap::new(), &spec("[]")).unwrap();
        let both = r#"[{"joint":"LeftUpLeg","region":["LeftUpLeg"]},{"joint":"RightUpLeg","region":["RightUpLeg"]}]"#;
        let (fitted, report) = fit(&body, "body", &piece, &BTreeMap::new(), &spec(both)).unwrap();
        assert!((report["stance_degrees"][0].as_f64().unwrap() + 10.0).abs() < 2.0);
        assert!((report["stance_degrees"][1].as_f64().unwrap() - 10.0).abs() < 2.0);
        assert!((ankle(&fitted) - want).abs() < 0.02, "{} vs {want}", ankle(&fitted));
        // Without the stance the box stretches the pair sideways instead: each leg comes out wider than the body's.
        let width = |a: &Asset| {
            let xs: Vec<f32> = a.meshes[0].positions.iter().filter(|p| p.x > 0.0 && (p.y - 0.5).abs() < 0.02).map(|p| p.x).collect();
            xs.iter().fold(f32::MIN, |m, x| m.max(*x)) - xs.iter().fold(f32::MAX, |m, x| m.min(*x))
        };
        assert!(width(&stretched) > 1.5 * width(&fitted));
        // A knee plate drags the bounding box forward, so the box fit sets the legs back; `centre` restores them.
        let mut plated = piece.clone();
        plated.meshes[0].positions.extend([Vec3::new(0.1, 0.3, 0.25), Vec3::new(-0.1, 0.3, 0.25)]);
        let depth = |a: &Asset| {
            let z: Vec<f32> = a.meshes[0].positions.iter().filter(|p| p.z < 0.1).map(|p| p.z).collect();
            z.iter().sum::<f32>() / z.len() as f32
        };
        let (set_back, _) = fit(&body, "body", &plated, &BTreeMap::new(), &spec(both)).unwrap();
        assert!(depth(&set_back) < -0.03, "{}", depth(&set_back));
        let centred = both.replace(r#""region":["LeftUpLeg"]"#, r#""region":["LeftUpLeg"],"centre":true"#);
        let (slid, _) = fit(&body, "body", &plated, &BTreeMap::new(), &spec(&centred)).unwrap();
        assert!(depth(&slid).abs() < 0.01, "{}", depth(&slid));
        assert!((width(&fitted) - 0.1).abs() < 0.02, "{}", width(&fitted));
    }

    #[test]
    fn sized_scales_a_placement_to_the_region() {
        let mut head = quad("body", 1.0, 0.1, true);
        head.positions.extend([Vec3::new(0.0, 0.9, 0.0), Vec3::new(0.0, 1.1, 0.0)]);
        head.weights.extend(vec![BTreeMap::from([(0, 1.0)]); 2]);
        let body = asset(vec![head]);
        let mut helmet = quad("helmet", 0.0, 0.3, true);
        helmet.positions.extend([Vec3::new(0.0, -0.3, 0.0), Vec3::new(0.0, 0.3, 0.0)]);
        let (lin, t) = sized(&helmet, &body, &body.meshes[0], &["Root".to_string()], 1.5, DMat3::IDENTITY, DVec3::new(0.0, 1.2, 0.0)).unwrap();
        assert!((lin.x_axis.x - 0.5).abs() < 1e-6); // 0.6 m piece on a 0.2 m head at 1.5x
        // Scaled about the head's centre, so the helmet's 0.2 m offset above it halves.
        assert!((t - DVec3::new(0.0, 1.1, 0.0)).length() < 1e-6);
        // A piece already under the cap is left alone.
        let (lin, _) = sized(&helmet, &body, &body.meshes[0], &["Root".to_string()], 4.0, DMat3::IDENTITY, DVec3::ZERO).unwrap();
        assert_eq!(lin, DMat3::IDENTITY);
    }

    #[test]
    fn span_hangs_a_yoke_from_the_shoulder_line() {
        // Shoulders 0.4 m apart at 1.4 m with a trapezius ridge up to 1.5 m; a yoke 0.3 m tall with long straps.
        let mut torso = quad("body", 1.4, 0.2, true);
        torso.positions.extend([Vec3::new(0.0, 1.5, 0.0), Vec3::new(0.05, 1.5, 0.0)]);
        torso.weights.extend(vec![BTreeMap::from([(0, 1.0)]); 2]);
        let mut body = asset(vec![torso]);
        let bone = |name: &str, x: f32| Bone { name: name.into(), parent: Some(0), translation: Vec3::new(x, 1.4, 0.0), rotation: glam::Quat::IDENTITY, scale: Vec3::ONE };
        body.bones.extend([bone("L", 0.2), bone("R", -0.2)]);
        body.meshes[0].inverse_binds = body.bind_matrices().iter().map(|m| m.inverse()).collect();
        let mut yoke = quad("yoke", 0.0, 0.2, true);
        yoke.positions.push(Vec3::new(0.0, -0.3, 0.0));
        let all = ["Root".to_string()];
        let place = |top: &[String]| span_placement(&yoke, &body, &body.meshes[0], "L", "R", &all, 1.0, 1.0, 0.0, None, None, top, 0.02).unwrap();
        let top_of = |(lin, t): (DMat3, DVec3)| (lin * DVec3::ZERO + t).y; // the yoke's top is its y = 0 plane
        // Centred on the sockets, the yoke's top rides half its height above them; hung, it sits on the ridge.
        assert!((top_of(place(&[])) - 1.55).abs() < 1e-4);
        assert!((top_of(place(&all)) - 1.52).abs() < 1e-4);
    }

    #[test]
    fn centre_lets_straight_trousers_follow_legs_that_lean_forward() {
        // Legs 6 degrees off vertical front to back (hips ahead of the ankles) under trousers modelled straight.
        let bone = |name: &str, parent, t: Vec3| Bone { name: name.into(), parent, translation: t, rotation: glam::Quat::IDENTITY, scale: Vec3::ONE };
        let tilt = glam::Quat::from_rotation_x(6f32.to_radians());
        let pair = |name: &str, tilt: glam::Quat, bones: [usize; 2], count: usize| {
            let mut both = leg(name, Vec3::ZERO, 0.0, bones[0], count);
            let other = leg(name, Vec3::ZERO, 0.0, bones[1], count);
            let base = both.positions.len();
            both.positions.iter_mut().for_each(|p| *p = tilt * *p + Vec3::new(0.1, 1.0, 0.0));
            both.positions.extend(other.positions.iter().map(|p| tilt * *p + Vec3::new(-0.1, 1.0, 0.0)));
            both.weights.extend(other.weights.clone());
            both.faces.extend(other.faces.into_iter().map(|(id, mut f)| {
                f.vertices.iter_mut().for_each(|v| *v += base);
                (format!("r{id}"), f)
            }));
            both
        };
        let foot = tilt * Vec3::new(0.0, -1.0, 0.0);
        let mut body = asset(vec![pair("body", tilt, [1, 2], 5)]);
        body.bones = vec![
            bone("Hips", None, Vec3::new(0.0, 1.0, 0.0)),
            bone("LeftUpLeg", Some(0), Vec3::new(0.1, 0.0, 0.0)),
            bone("RightUpLeg", Some(0), Vec3::new(-0.1, 0.0, 0.0)),
            bone("LeftFoot", Some(1), foot),
            bone("RightFoot", Some(2), foot),
        ];
        body.meshes[0].inverse_binds = body.bind_matrices().iter().map(|m| m.inverse()).collect();
        let mut trousers = pair("trousers", glam::Quat::IDENTITY, [0, 0], 1);
        trousers.weights.clear();
        trousers.inverse_binds.clear();
        let piece = asset(vec![trousers]);
        let spec = |centre: bool| -> FitSpec {
            serde_json::from_str(&format!(
                r#"{{"joints":["Hips","LeftUpLeg","RightUpLeg"],"copies":[{{"box":{{"region":["LeftUpLeg","RightUpLeg"],
                "top":["Hips"],"top_offset":0.0,"bottom":["LeftFoot","RightFoot"],"bottom_offset":0.0,"fit":1.0}}}}],
                "stance":[{{"joint":"LeftUpLeg","region":["LeftUpLeg"],"centre":{centre}}},
                {{"joint":"RightUpLeg","region":["RightUpLeg"],"centre":{centre}}}]}}"#
            ))
            .unwrap()
        };
        // Worst front-to-back distance between the trousers' and the legs' centre lines, top to bottom.
        let off = |a: &Asset| {
            (1..10)
                .map(|i| {
                    let y = i as f32 / 10.0;
                    let z: Vec<f32> = a.meshes[0].positions.iter().filter(|p| (p.y - y).abs() < 0.03).map(|p| p.z).collect();
                    (z.iter().sum::<f32>() / z.len() as f32 - (tilt * Vec3::new(0.0, y - 1.0, 0.0)).z).abs()
                })
                .fold(0f32, f32::max)
        };
        let (boxed, _) = fit(&body, "body", &piece, &BTreeMap::new(), &spec(false)).unwrap();
        let (leant, report) = fit(&body, "body", &piece, &BTreeMap::new(), &spec(true)).unwrap();
        assert!(off(&boxed) > 0.03, "{}", off(&boxed));
        assert!(off(&leant) < 0.01, "{}", off(&leant));
        assert!((report["pitch_degrees"][0].as_f64().unwrap().abs() - 6.0).abs() < 1.0, "{}", report["pitch_degrees"]);
    }

    #[test]
    fn limb_cover_starts_a_sleeve_at_the_top_of_the_arm() {
        // An arm hanging from a socket at 1.0 m whose muscle reaches 0.1 m above it; a sleeve 1 m long.
        let arm = leg("body", Vec3::new(0.0, 1.1, 0.0), 0.0, 0, 3);
        let mut body = asset(vec![arm]);
        let bone = |name: &str, y: f32| Bone { name: name.into(), parent: Some(0), translation: Vec3::new(0.0, y, 0.0), rotation: glam::Quat::IDENTITY, scale: Vec3::ONE };
        body.bones.extend([bone("Arm", 1.0), bone("Hand", 0.5)]);
        body.meshes[0].inverse_binds = body.bind_matrices().iter().map(|m| m.inverse()).collect();
        let sleeve = leg("sleeve", Vec3::new(0.0, 1.0, 0.0), 0.0, 0, 1);
        let all = ["Root".to_string()];
        let ends = |cover: bool| {
            let (lin, t) = limb_placement(&sleeve, &body, &body.meshes[0], "Arm", "Hand", &all, 1.0, 1.0, false, cover).unwrap();
            ((lin * DVec3::new(0.0, 1.0, 0.0) + t).y, (lin * DVec3::ZERO + t).y)
        };
        let (top, bottom) = ends(false);
        assert!((top - 1.0).abs() < 1e-4 && (bottom - 0.5).abs() < 1e-4);
        let (top, bottom) = ends(true);
        assert!((top - 1.1).abs() < 0.03 && (bottom - 0.5).abs() < 1e-4, "{top} {bottom}");
    }
}
