//! Tiered convex generation, computed in centimetres at the requested placement scale.
use super::{kernel, Mesh, Result, Vec3};
use parry3d::{
    math::{Pose, Vector},
    query::PointQuery,
    shape::{ConvexPolyhedron, TriMesh, TriMeshFlags},
    transformation::vhacd::{VHACDParameters, VHACD},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Copy, Clone, PartialEq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CollisionTier {
    Natural,
    #[default]
    Exterior,
    Interior,
    Platform,
    Clutter,
}
#[derive(Deserialize)]
pub struct TierRule {
    #[serde(rename = "match")]
    pattern: String,
    tier: CollisionTier,
}
#[derive(Deserialize)]
pub struct Rules {
    #[serde(default)]
    tiers: Vec<TierRule>,
    #[serde(default)]
    default_tier: CollisionTier,
    #[serde(default = "clutter")]
    clutter_max_cm: f64,
    #[serde(default)]
    skip: Vec<String>,
    #[serde(default)]
    skip_actors: Vec<String>,
}
fn clutter() -> f64 {
    60.
}
#[derive(Default, Deserialize)]
pub struct Settings {
    pub tier: Option<CollisionTier>,
    pub max_hulls: Option<usize>,
    pub concavity: Option<f64>,
    pub placement_scale: Option<f64>,
    pub clutter_max_cm: Option<f64>,
    pub rules: Option<Rules>,
    pub actor: Option<String>,
}
fn contains(s: &str, list: &[String]) -> bool {
    let lower = s.to_lowercase();
    list.iter().any(|w| lower.contains(&w.to_lowercase()))
}

/// Largest point count the export schema accepts per piece.
const MAX_HULL_POINTS: usize = 256;
/// Placed thickness given to a flat piece, split across its plane.
const PATCH_THICKNESS_CM: f64 = 4.0;
/// Most pieces the export schema accepts per shape.
const MAX_PIECES: usize = 256;
/// Most surface samples used to measure one mesh.
const MAX_SAMPLES: usize = 6_000;

/// How finely a tier is decomposed: tolerance and target voxel edge at the placed scale, and the piece budget
/// of each successively finer attempt.
struct TierPlan {
    tolerance_cm: f64,
    voxel_cm: f64,
    max_hulls: &'static [u32],
}

fn tier_plan(tier: CollisionTier) -> Option<TierPlan> {
    let plan = |tolerance_cm, voxel_cm, max_hulls| {
        Some(TierPlan {
            tolerance_cm,
            voxel_cm,
            max_hulls,
        })
    };
    match tier {
        CollisionTier::Natural => plan(30.0, 60.0, &[16, 48, 128]),
        CollisionTier::Exterior => plan(10.0, 30.0, &[32, 96, 256]),
        CollisionTier::Interior | CollisionTier::Platform => plan(5.0, 15.0, &[64, 128, 256]),
        CollisionTier::Clutter => None,
    }
}

/// Voxel resolution and normalised concavity for attempt `step` (0 = coarsest) of a mesh this big when placed.
fn attempt_params(plan: &TierPlan, placed_extent_cm: f64, step: usize) -> VHACDParameters {
    let finer = [1.5, 1.0, 0.7][step];
    let resolution = (placed_extent_cm / (plan.voxel_cm * finer)).clamp(32.0, 256.0) as u32;
    // V-HACD normalises the mesh, so concavity is a fraction of its size.
    let concavity = (plan.tolerance_cm / placed_extent_cm.max(1.0) * [1.0, 0.5, 0.25][step]) as f32;
    VHACDParameters {
        resolution,
        concavity: concavity.clamp(0.0005, 0.05),
        max_convex_hulls: plan.max_hulls[step],
        ..VHACDParameters::default()
    }
}

/// Covers mesh surface that no piece reaches: triangles with a vertex more than `tolerance` outside every piece
/// are grouped by `cell` (local cm) and each group becomes a piece of its own surface points.
fn patch_uncovered(
    mut hulls: Vec<ConvexPolyhedron>,
    vertices: &[Vector],
    indices: &[[u32; 3]],
    tolerance: f32,
    cell: f32,
    thickness: f32,
    hull_cap: usize,
    vertex_cap: usize,
) -> Vec<ConvexPolyhedron> {
    if hulls.len() >= hull_cap {
        return hulls;
    }
    let identity = Pose::IDENTITY;
    let outside = |point: &Vector, hulls: &[ConvexPolyhedron]| {
        hulls
            .iter()
            .all(|hull| hull.distance_to_point(&identity, *point, true) > tolerance)
    };
    let uncovered = indices
        .iter()
        .map(|triangle| triangle.map(|i| vertices[i as usize]))
        .filter(|corners| corners.iter().any(|corner| outside(corner, &hulls)))
        .collect::<Vec<_>>();
    // Coarser cells until the patches fit the remaining piece budget.
    let mut cell = cell.max(1.0);
    let cells = loop {
        let mut cells = BTreeMap::<[i64; 3], Vec<Vector>>::new();
        for corners in &uncovered {
            let centre = (corners[0] + corners[1] + corners[2]) / 3.0;
            let key = [centre.x, centre.y, centre.z].map(|c| (c / cell).floor() as i64);
            cells.entry(key).or_default().extend(corners);
        }
        if hulls.len() + cells.len() <= hull_cap {
            break cells;
        }
        // Once cell size exceeds the whole coordinate range, octants cannot
        // coalesce by further doubling. Combine residual patches within the caller's cap.
        if cell
            > vertices
                .iter()
                .map(|v| v.abs().max_element())
                .fold(0., f32::max)
                * 2.0
        {
            let mut remaining = cells.into_values();
            let mut compact = BTreeMap::new();
            for j in 0..hull_cap - hulls.len() {
                if let Some(points) = remaining.next() {
                    compact.insert([j as i64, 0, 0], points);
                }
            }
            if let Some(mut last) = compact.last_entry() {
                for patch in remaining {
                    last.get_mut().extend(patch);
                }
            }
            break compact;
        }
        cell *= 2.0;
    };
    for points in cells.into_values() {
        if hulls.len() >= hull_cap {
            break;
        }
        if let Some(hull) = ConvexPolyhedron::from_convex_hull(&thin_points(
            thickened(points, thickness),
            vertex_cap,
        )) {
            hulls.push(hull);
        }
    }
    hulls
}

/// A piece lying in one plane (a wall, floor or roof face) has no volume; give it `thickness` (local cm)
/// across that plane.
fn thickened(points: Vec<Vector>, thickness: f32) -> Vec<Vector> {
    let Some(&origin) = points.first() else {
        return points;
    };
    let far = points
        .iter()
        .copied()
        .max_by(|a, b| {
            a.distance_squared(origin)
                .total_cmp(&b.distance_squared(origin))
        })
        .unwrap_or(origin);
    let normal = points
        .iter()
        .map(|p| (far - origin).cross(*p - origin))
        .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
        .unwrap_or(Vector::ZERO)
        .normalize_or_zero();
    // The hull builder's tolerance grows with a piece's size: a 58 m tower face needs more than a few
    // centimetres to stay a solid.
    let thickness = thickness.max(origin.distance(far) * 0.003);
    let spread = points
        .iter()
        .map(|p| p.dot(normal))
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), d| {
            (lo.min(d), hi.max(d))
        });
    if normal == Vector::ZERO || spread.1 - spread.0 >= thickness {
        return points;
    }
    let offset = normal * (thickness / 2.0);
    points
        .iter()
        .flat_map(|p| [*p + offset, *p - offset])
        .collect()
}

/// Edges used by exactly one triangle once coincident vertices are merged (to 0.1 cm): zero for a closed mesh.
fn boundary_edges(vertices: &[Vector], indices: &[[u32; 3]]) -> usize {
    let mut ids = BTreeMap::<[i64; 3], u32>::new();
    let welded = vertices
        .iter()
        .map(|v| {
            let key = [v.x, v.y, v.z].map(|c| (c * 10.0).round() as i64);
            let next = ids.len() as u32;
            *ids.entry(key).or_insert(next)
        })
        .collect::<Vec<_>>();
    let mut edges = BTreeMap::<(u32, u32), u32>::new();
    for triangle in indices {
        let t = triangle.map(|i| welded[i as usize]);
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            continue;
        }
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
    }
    edges.values().filter(|count| **count == 1).count()
}

/// Keeps at most `limit` points, spreading them over the piece (farthest-point order).
fn thin_points(points: Vec<Vector>, limit: usize) -> Vec<Vector> {
    if points.len() <= limit {
        return points;
    }
    let mut kept = vec![points[0]];
    let mut nearest = points
        .iter()
        .map(|p| p.distance_squared(points[0]))
        .collect::<Vec<_>>();
    while kept.len() < limit {
        let (index, _) = nearest
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("non-empty");
        let chosen = points[index];
        kept.push(chosen);
        for (distance, point) in nearest.iter_mut().zip(&points) {
            *distance = distance.min(point.distance_squared(chosen));
        }
    }
    kept
}

fn box_hull(vertices: &[Vector]) -> Vec<Vector> {
    let min = vertices
        .iter()
        .fold(Vector::splat(f32::INFINITY), |a, v| a.min(*v));
    let max = vertices
        .iter()
        .fold(Vector::splat(f32::NEG_INFINITY), |a, v| a.max(*v));
    let mut corners = Vec::new();
    for x in [min.x, max.x] {
        for y in [min.y, max.y] {
            for z in [min.z, max.z] {
                corners.push(Vector::new(x, y, z));
            }
        }
    }
    corners
}

/// (outward, outward p95, uncovered) in mesh-local centimetres. With a closed, consistently wound mesh
/// (`solid`), hull points inside the mesh's volume count as zero: decomposition cuts introduce such points
/// deep inside large buildings, and they bulge nothing.
fn measure(
    mesh: &TriMesh,
    solid: bool,
    samples: &[Vector],
    hulls: &[ConvexPolyhedron],
) -> (f64, f64, f64) {
    let identity = Pose::IDENTITY;
    let mut distances = hulls
        .iter()
        .flat_map(|hull| hull.points().iter())
        .map(|point| {
            let projection = mesh.project_point(&identity, *point, solid);
            if projection.is_inside {
                0.0
            } else {
                projection.point.distance(*point)
            }
        })
        .collect::<Vec<_>>();
    distances.sort_by(f32::total_cmp);
    let outward = distances.last().copied().unwrap_or(0.0);
    let p95 = distances
        .get(distances.len() * 95 / 100)
        .copied()
        .unwrap_or(0.0);
    let uncovered = samples
        .iter()
        .map(|point| {
            hulls
                .iter()
                .map(|hull| hull.distance_to_point(&identity, *point, true))
                .fold(f32::INFINITY, f32::min)
        })
        .fold(0.0_f32, f32::max);
    (f64::from(outward), f64::from(p95), f64::from(uncovered))
}

fn export_hull(h: &ConvexPolyhedron) -> Result<Mesh> {
    // Keep the convex polyhedron's planar facets. A triangle fan
    // can introduce coincident, opposite triangles on adjacent facets.
    let positions: Vec<Vec3> = h
        .points()
        .iter()
        .map(|p| Vec3::new(p.x, p.z, -p.y) / 100.)
        .collect();
    let faces = h
        .faces()
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let begin = f.first_vertex_or_edge as usize;
            let vertices = h.vertices_adj_to_face()
                [begin..begin + f.num_vertices_or_edges as usize]
                .iter()
                .map(|v| *v as usize)
                .collect();
            (
                format!("f{i}"),
                super::Face {
                    vertices,
                    ..Default::default()
                },
            )
        })
        .collect();
    let mesh = Mesh {
        positions,
        faces,
        ..Default::default()
    };
    if mesh
        .faces
        .iter()
        .all(|(id, f)| mesh.validate_face(id, f, 1, 0, 0).is_ok())
    {
        return Ok(mesh);
    }
    // Changing coordinate units rounds near-coincident points. Rebuild exceptional
    // facets in a normalized frame to avoid collinear triangles in the exported mesh.
    // All exported positions still come from the original production hull.
    let (lo, hi) = mesh.positions.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(*p), hi.max(*p)),
    );
    let span = hi - lo;
    if span.min_element() <= 0. {
        return Err("convex piece collapsed after unit conversion".into());
    }
    let normalized: Vec<_> = mesh
        .positions
        .iter()
        .map(|&p| Vector::from_array(((p - lo) / span).to_array()))
        .collect();
    let (vertices, faces) = parry3d::transformation::try_convex_hull(&normalized)
        .map_err(|e| format!("convex facet reconstruction failed: {e:?}"))?;
    let points = vertices
        .iter()
        .map(|v| {
            normalized
                .iter()
                .position(|p| p == v)
                .map(|i| mesh.positions[i])
                .ok_or_else(|| "unmapped convex hull vertex".to_owned())
        })
        .collect::<Result<Vec<_>>>()?;
    let triangles: Vec<_> = faces.into_iter().map(|t| t.map(|i| i as usize)).collect();
    let clean = kernel::raw(String::new(), points, &triangles);
    for (id, f) in &clean.faces {
        clean.validate_face(id, f, 1, 0, 0)?;
    }
    Ok(clean)
}

pub fn generate(
    src: &kernel::Surface,
    name: &str,
    settings: &Settings,
    vertex_cap: usize,
) -> Result<(Vec<Mesh>, Value)> {
    let max_scale = settings.placement_scale.unwrap_or(1.);
    let hull_cap = settings.max_hulls.unwrap_or(MAX_PIECES);
    if !(1..=MAX_PIECES).contains(&hull_cap)
        || !(4..=MAX_HULL_POINTS).contains(&vertex_cap)
        || !max_scale.is_finite()
        || max_scale <= 0.
        || settings.concavity.is_some_and(|v| !(0.0..=1.).contains(&v))
    {
        return Err("invalid collision budget, concavity, or placement scale".into());
    }
    let mut tier = CollisionTier::Exterior;
    let mut clutter_cm = clutter();
    if let Some(rules) = &settings.rules {
        if contains(name, &rules.skip)
            || settings
                .actor
                .as_deref()
                .is_some_and(|a| contains(a, &rules.skip_actors))
        {
            return Ok((
                vec![],
                json!({"skipped":true,"reason":"excluded by collision rules"}),
            ));
        }
        let lower = name.to_lowercase();
        tier = rules
            .tiers
            .iter()
            .find(|t| lower.contains(&t.pattern.to_lowercase()))
            .map_or(rules.default_tier, |t| t.tier);
        clutter_cm = rules.clutter_max_cm;
    }
    tier = settings.tier.unwrap_or(tier);
    clutter_cm = settings.clutter_max_cm.unwrap_or(clutter_cm);
    if !clutter_cm.is_finite() || clutter_cm < 0. {
        return Err("invalid clutter size".into());
    }
    let vertices: Vec<_> = src
        .mesh
        .verts
        .iter()
        .map(|p| {
            Vector::new(
                (p.x * 100.) as f32,
                (-p.z * 100.) as f32,
                (p.y * 100.) as f32,
            )
        })
        .collect();
    let indices: Vec<_> = src.mesh.tris.iter().map(|t| t.map(|i| i as u32)).collect();
    let extent = {
        let corners = box_hull(&vertices);
        f64::from((corners[7] - corners[0]).max_element()) * max_scale
    };
    let (tier, note) = if tier != CollisionTier::Clutter && extent < clutter_cm {
        (
            CollisionTier::Clutter,
            format!("placed size {extent:.0} cm is clutter"),
        )
    } else {
        (tier, String::new())
    };
    let closed = boundary_edges(&vertices, &indices) == 0;
    let finish = |hulls: &[ConvexPolyhedron],
                  (outward, p95, uncovered): (f64, f64, f64),
                  tolerance: f64,
                  attempts: usize,
                  note: String| {
        let placed_cm = |distance: f64| (distance * max_scale * 10.).round() / 10.;
        let report = json!({
            "tier": tier,
            "triangles": indices.len(),
            "hulls": hulls.len(),
            "outward_cm": placed_cm(outward),
            "outward_p95_cm": placed_cm(p95),
            "uncovered_cm": placed_cm(uncovered),
            "tolerance_cm": tolerance.is_finite().then_some(tolerance),
            "within_tolerance": outward * max_scale <= tolerance && uncovered * max_scale <= tolerance,
            "closed": closed,
            "attempts": attempts,
            "note": note,
        });
        let meshes = hulls
            .iter()
            .map(|h| export_hull(h))
            .collect::<Result<Vec<_>>>()?;
        Ok((meshes, report))
    };
    let fallback = || {
        ConvexPolyhedron::from_convex_hull(&box_hull(&vertices))
            .into_iter()
            .collect::<Vec<_>>()
    };
    // Closed meshes answer inside/outside; open ones fall back to surface distance.
    let oriented = closed
        .then(|| {
            TriMesh::with_flags(
                vertices.clone(),
                indices.clone(),
                TriMeshFlags::ORIENTED
                    | TriMeshFlags::MERGE_DUPLICATE_VERTICES
                    | TriMeshFlags::DELETE_DEGENERATE_TRIANGLES,
            )
            .ok()
        })
        .flatten();
    let solid = oriented.is_some();
    let mesh = oriented.or_else(|| TriMesh::new(vertices.clone(), indices.clone()).ok());
    let plan = tier_plan(tier);
    let tolerance = plan
        .as_ref()
        .map_or(f64::INFINITY, |plan| plan.tolerance_cm);
    let (Some(mesh), Some(plan)) = (mesh, plan) else {
        let hulls = fallback();
        return finish(
            &hulls,
            (0., 0., 0.),
            tolerance,
            0,
            if note.is_empty() {
                "one box".into()
            } else {
                note
            },
        );
    };
    let stride = (vertices.len() / MAX_SAMPLES).max(1);
    let samples = vertices.iter().step_by(stride).copied().collect::<Vec<_>>();
    let mut best: Option<(Vec<ConvexPolyhedron>, (f64, f64, f64))> = None;
    let mut attempts = 0;
    for step in 0..plan.max_hulls.len() {
        attempts += 1;
        let mut params = attempt_params(&plan, extent, step);
        params.max_convex_hulls = params.max_convex_hulls.min(hull_cap as u32);
        if let Some(c) = settings.concavity {
            params.concavity = c as f32;
        }
        let decomposition = VHACD::decompose(&params, &vertices, &indices, true);
        // V-HACD's exact pieces carry points from its cutting planes, which can lie metres off the surface of
        // a large placed mesh. Rebuild each piece from its points within half the tolerance of the surface.
        let near_cm = (tolerance / max_scale / 2.0) as f32;
        let thickness = (PATCH_THICKNESS_CM / max_scale) as f32;
        let identity = Pose::IDENTITY;
        let hulls = decomposition
            .compute_exact_convex_hulls(&vertices, &indices)
            .into_iter()
            .filter_map(|(points, _)| {
                let on_surface = points
                    .into_iter()
                    .filter(|point| mesh.distance_to_point(&identity, *point, false) <= near_cm)
                    .collect::<Vec<_>>();
                ConvexPolyhedron::from_convex_hull(&thin_points(
                    thickened(on_surface, thickness),
                    vertex_cap,
                ))
            })
            .collect::<Vec<_>>();
        if hulls.is_empty() {
            continue;
        }
        let mut hulls = hulls;
        while hulls.len() > hull_cap {
            // V-HACD may split beyond its requested budget. Merge the closest centroids.
            let centers: Vec<_> = hulls
                .iter()
                .map(|h| h.points().iter().sum::<Vector>() / h.points().len() as f32)
                .collect();
            let (i, j) = (0..centers.len())
                .flat_map(|i| (i + 1..centers.len()).map(move |j| (i, j)))
                .min_by(|&(a, b), &(c, d)| {
                    centers[a]
                        .distance_squared(centers[b])
                        .total_cmp(&centers[c].distance_squared(centers[d]))
                })
                .unwrap();
            let other = hulls.swap_remove(j);
            let mut points = hulls[i].points().to_vec();
            points.extend_from_slice(other.points());
            hulls[i] = ConvexPolyhedron::from_convex_hull(&thin_points(points, vertex_cap))
                .ok_or("cannot merge convex pieces")?;
        }
        let hulls = patch_uncovered(
            hulls,
            &vertices,
            &indices,
            (tolerance / max_scale) as f32,
            (plan.voxel_cm * 2.0 / max_scale) as f32,
            thickness,
            hull_cap,
            vertex_cap,
        );
        let measured = measure(&mesh, solid, &samples, &hulls);
        let worst = measured.0.max(measured.2);
        if best.as_ref().is_none_or(|(_, (o, _, u))| worst < o.max(*u)) {
            best = Some((hulls, measured));
        }
        if worst * max_scale <= tolerance {
            break;
        }
    }
    match best {
        Some((hulls, measured)) => finish(&hulls, measured, tolerance, attempts, note),
        None => finish(
            &fallback(),
            (0., 0., 0.),
            tolerance,
            attempts,
            "decomposition produced no pieces; one box".into(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn thin_facets_survive_centimetre_conversion() {
        let pieces: Vec<Vec<[f32; 3]>> = serde_json::from_str(include_str!(
            "../../../jolteon-cli/tests/cases/near-coplanar-hulls.json"
        ))
        .unwrap();
        for points in pieces {
            let coords: Vec<_> = points.into_iter().map(Vector::from_array).collect();
            let shape = ConvexPolyhedron::from_convex_hull(&coords).unwrap();
            let mesh = export_hull(&shape).unwrap();
            for (name, face) in &mesh.faces {
                mesh.validate_face(name, face, 1, 0, 0).unwrap();
            }
            assert!(mesh.edges().values().all(|faces| faces.len() == 2));
        }
    }
}
