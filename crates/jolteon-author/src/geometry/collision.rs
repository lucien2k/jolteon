use super::*;
use hullyeah_core::math::pca_axes;
use kernel::{vec3, Surface};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fit {
    pub name: Option<String>,
    #[serde(default)]
    pub select: Selector,
    pub max_vertices: Option<usize>,
}
fn default_cap() -> usize {
    16
}
#[derive(Deserialize)]
pub struct BoxFit {
    #[serde(flatten)]
    pub fit: Fit,
    #[serde(default)]
    pub oriented: bool,
}
#[derive(Deserialize)]
pub struct Decompose {
    #[serde(flatten)]
    pub fit: Fit,
    #[serde(flatten)]
    pub settings: production::Settings,
}
pub enum Kind {
    Box(bool),
    Hull,
    Decompose(production::Settings),
    Sphere,
    Capsule,
}

fn ball(points: &[Vec3]) -> (Vec3, f32) {
    let farthest = |p: Vec3| {
        points
            .iter()
            .copied()
            .max_by(|a, b| a.distance_squared(p).total_cmp(&b.distance_squared(p)))
            .unwrap()
    };
    let a = farthest(points[0]);
    let b = farthest(a);
    let mut center = (a + b) / 2.;
    let mut radius = a.distance(b) / 2.;
    for &p in points {
        let d = p.distance(center);
        if d > radius {
            let next = (d + radius) / 2.;
            center += (p - center) * (1. - next / d);
            radius = next;
        }
    }
    (center, radius)
}
fn round_mesh(center: Vec3, axis: Vec3, radius: f32, half: f32) -> Result<Mesh> {
    let mut profile = Vec::new();
    let rings = 8;
    for j in 0..=rings {
        let a =
            -std::f32::consts::FRAC_PI_2 + std::f32::consts::FRAC_PI_2 * j as f32 / rings as f32;
        profile.push(Vec2::new(
            if j == 0 { 0. } else { radius * a.cos() },
            radius * a.sin() - half,
        ));
    }
    for j in usize::from(half == 0.)..=rings {
        let a = std::f32::consts::FRAC_PI_2 * j as f32 / rings as f32;
        profile.push(Vec2::new(
            if j == rings { 0. } else { radius * a.cos() },
            radius * a.sin() + half,
        ));
    }
    generate::revolution(&profile, false, axis, center, 360., 32)
}
fn fit_capsule(points: &[Vec3], axis: Vec3) -> Result<Mesh> {
    let center = points.iter().sum::<Vec3>() / points.len() as f32;
    let radial: Vec<_> = points
        .iter()
        .map(|p| *p - center - axis * (*p - center).dot(axis))
        .collect();
    let (off, r) = ball(&radial);
    let origin = center + off;
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &p in points {
        let offset = p - origin;
        let z = offset.dot(axis);
        let d = (offset - axis * z).length_squared();
        let reach = (r * r - d).max(0.).sqrt();
        lo = lo.min(z + reach);
        hi = hi.max(z - reach);
    }
    round_mesh(
        origin + axis * (lo + hi) * 0.5,
        axis,
        r,
        ((hi - lo) * 0.5).max(0.),
    )
}
struct HullSurface {
    surface: Surface,
    planes: Vec<(Vec3, Vec3)>,
}
impl HullSurface {
    fn new(h: &Mesh) -> Result<Self> {
        let surface = Surface::new(h)?;
        let center = h.positions.iter().sum::<Vec3>() / h.positions.len() as f32;
        let planes: Vec<_> = h
            .faces
            .values()
            .map(|f| {
                let a = h.positions[f.vertices[0]];
                let mut n = f.normal(&h.positions);
                if n.dot(a - center) < 0. {
                    n = -n;
                }
                (n, a)
            })
            .collect();
        Ok(Self { surface, planes })
    }
    fn gap(&self, p: Vec3) -> Result<f32> {
        if self.planes.iter().all(|(n, a)| n.dot(p - *a) <= 1e-6) {
            Ok(0.)
        } else {
            Ok(self.surface.closest(p)?.0.distance(p))
        }
    }
}
pub(crate) fn outside_distances(mesh: &Mesh, hulls: &[&Mesh]) -> Result<Vec<f32>> {
    let surfaces = hulls
        .iter()
        .map(|h| HullSurface::new(h))
        .collect::<Result<Vec<_>>>()?;
    mesh.positions
        .iter()
        .map(|&p| {
            surfaces
                .iter()
                .try_fold(f32::INFINITY, |best, s| Ok(best.min(s.gap(p)?)))
        })
        .collect()
}
struct Sample {
    p: Vec3,
    distances: Vec<f32>,
}
impl Sample {
    fn at(p: Vec3, hulls: &[HullSurface]) -> Result<Self> {
        Ok(Self {
            p,
            distances: hulls.iter().map(|h| h.gap(p)).collect::<Result<_>>()?,
        })
    }
    fn gap(&self) -> f32 {
        self.distances.iter().copied().fold(f32::INFINITY, f32::min)
    }
}
// Distance to *one* convex hull is convex. Its maximum over a triangle is
// attained at a corner. Taking the minimum of those maxima bounds the distance
// to their union, even across empty space between disjoint hulls.
fn bound_triangle(
    corners: [&Sample; 3],
    hulls: &[HullSurface],
    depth: u8,
    lower: &mut f32,
) -> Result<f32> {
    let [a, b, c] = corners;
    *lower = lower.max(a.gap()).max(b.gap()).max(c.gap());
    let upper = (0..hulls.len())
        .map(|i| a.distances[i].max(b.distances[i]).max(c.distances[i]))
        .fold(f32::INFINITY, f32::min);
    if upper <= *lower + 0.0001 || depth == 0 {
        return Ok(upper);
    }
    let ab = Sample::at((a.p + b.p) * 0.5, hulls)?;
    let bc = Sample::at((b.p + c.p) * 0.5, hulls)?;
    let ca = Sample::at((c.p + a.p) * 0.5, hulls)?;
    let mut bound: f32 = 0.;
    for sub in [[a, &ab, &ca], [b, &bc, &ab], [c, &ca, &bc], [&ab, &bc, &ca]] {
        bound = bound.max(bound_triangle(sub, hulls, depth - 1, lower)?);
    }
    Ok(bound)
}
pub(super) fn create(
    asset: &mut Asset,
    index: usize,
    named: &BTreeMap<String, Selector>,
    params: Fit,
    kind: Kind,
) -> Result<Value> {
    let selected = params.select.resolve(&asset.meshes[index], named)?;
    let src = submesh(&asset.meshes[index], &selected.faces)?;
    let original = Surface::new(&src)?;
    let p = &src.positions;
    let axes = pca_axes(&original.mesh.verts).map(vec3);
    let max_vertices = params.max_vertices.unwrap_or_else(|| {
        if matches!(kind, Kind::Decompose(_)) {
            256
        } else {
            default_cap()
        }
    });
    if !(4..=256).contains(&max_vertices) {
        return Err("convex hull vertex cap must be 4..256".into());
    }
    let mut production_report = Value::Null;
    let (prefix, mut hulls) = match kind {
        Kind::Hull => ("UCX", vec![decomposition::convex(p, max_vertices)?]),
        Kind::Decompose(settings) => {
            let (hulls, report) =
                production::generate(&original, &src.name, &settings, max_vertices)?;
            if report["skipped"] == true {
                return Ok(json!({"hulls":[],"hull_count":0,"production":report}));
            }
            production_report = report;
            ("UCX", hulls)
        }
        Kind::Box(oriented) => {
            let mut local = src.clone();
            let mut basis = if oriented {
                Mat3::from_cols(axes[0], axes[1], axes[2])
            } else {
                Mat3::IDENTITY
            };
            if basis.determinant() < 0. {
                basis.z_axis = -basis.z_axis;
            }
            for p in &mut local.positions {
                *p = basis.transpose() * *p;
            }
            let mut out = crate::edit::collision_box(&local, String::new())?;
            for p in &mut out.positions {
                *p = basis * *p;
            }
            ("UBX", vec![out])
        }
        Kind::Sphere => {
            let (center, r) = ball(p);
            ("USP", vec![round_mesh(center, Vec3::Y, r, 0.)?])
        }
        Kind::Capsule => ("UCP", vec![fit_capsule(p, axes[0])?]),
    };
    if hulls.is_empty() {
        return Err("collision fit yielded no solids".into());
    }
    let base = src.name.strip_suffix("_LOD0").unwrap_or(&src.name);
    let mut suffix = 0;
    let mut names = Vec::new();
    let mut volumes = Vec::new();
    let mut surfaces = Vec::new();
    let counts: Vec<_> = hulls.iter().map(|h| h.positions.len()).collect();
    for (i, h) in hulls.iter_mut().enumerate() {
        let name = if let Some(name) = &params.name {
            if i == 0 {
                name.clone()
            } else {
                let root = name.strip_suffix("_00").unwrap_or(name);
                format!("{root}_{i:02}")
            }
        } else {
            loop {
                let n = format!("{prefix}_{base}_{suffix:02}");
                suffix += 1;
                if !asset.meshes.iter().any(|m| m.name == n) {
                    break n;
                }
            }
        };
        if asset.meshes.iter().any(|m| m.name == name) || names.contains(&name) {
            return Err(format!("collision name already exists: {name}"));
        }
        h.name = name.clone();
        names.push(name);
        let hull = HullSurface::new(h)?;
        volumes.push(hull.surface.mesh.signed_volume().abs());
        surfaces.push(hull);
    }
    let vertices = p
        .iter()
        .map(|p| Sample::at(*p, &surfaces))
        .collect::<Result<Vec<_>>>()?;
    let max_vertex = vertices.iter().map(Sample::gap).fold(0., f32::max);
    let mut lower = max_vertex;
    let mut upper = max_vertex;
    for tri in &original.mesh.tris {
        upper = upper.max(bound_triangle(
            tri.map(|v| &vertices[v]),
            &surfaces,
            3,
            &mut lower,
        )?);
    }
    let volume = original.mesh.signed_volume().abs();
    let total: f64 = volumes.iter().sum();
    let mut report = json!({
        "hulls": names,
        "hull_count": hulls.len(),
        "vertex_counts": counts,
        "volumes_m3": volumes,
        "hull_volume_m3": total,
        "mesh_volume_m3": volume,
        "volume_ratio": (volume > 0.).then(|| total / volume),
        "max_vertex_gap_m": max_vertex,
        "max_surface_gap_lower_m": lower,
        "max_surface_gap_upper_m": upper,
    });
    if !production_report.is_null() {
        report["production"] = production_report;
    }
    asset.meshes.extend(hulls);
    Ok(report)
}
