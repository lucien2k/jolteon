use super::*;
use std::f32::consts::{PI, TAU};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Build {
    #[serde(default)]
    pub prefix: String,
    #[serde(default)]
    pub replace: bool,
    #[serde(default)]
    pub material: usize,
    #[serde(default = "unit")]
    pub pixels_per_meter: f32,
    #[serde(default = "unit")]
    pub resolution: f32,
    #[serde(default = "identity")]
    pub matrix: Mat4,
}
impl Default for Build {
    fn default() -> Self {
        Self {
            prefix: String::new(),
            replace: false,
            material: 0,
            pixels_per_meter: 1.,
            resolution: 1.,
            matrix: Mat4::IDENTITY,
        }
    }
}
impl Build {
    fn finish(&self, m: &mut Mesh, mut part: Mesh, kind: &str) -> Result<()> {
        if !(self.resolution > 0. && self.pixels_per_meter > 0.) {
            return Err("texel density and resolution must be positive".into());
        }
        for f in part.faces.values_mut() {
            f.material = self.material;
            for uv in f.uv.iter_mut().flatten() {
                *uv *= self.pixels_per_meter / self.resolution;
            }
        }
        let all = Selector::All.resolve(&part, &BTreeMap::new())?;
        transform(&mut part, &all, self.matrix)?;
        if self.replace {
            *m = Mesh {
                name: m.name.clone(),
                ..Default::default()
            };
        }
        append(
            m,
            &part,
            &format!(
                "{}_",
                if self.prefix.is_empty() {
                    kind
                } else {
                    &self.prefix
                }
            ),
        )
    }
}
pub(super) fn face(m: &mut Mesh, id: String, vs: Vec<usize>, uv: Option<Vec<Vec2>>) {
    let mut f = Face {
        vertices: vs,
        ..Default::default()
    };
    let coords = uv.unwrap_or_else(|| {
        let n = f.normal(&m.positions);
        let u = n.any_orthonormal_vector();
        let v = n.cross(u);
        f.vertices
            .iter()
            .map(|&i| Vec2::new(u.dot(m.positions[i]), v.dot(m.positions[i])))
            .collect()
    });
    f.uv.push(coords);
    m.faces.insert(id, f);
}
#[derive(Deserialize)]
#[serde(untagged)]
pub enum Point {
    Plain(Vec3),
    Fillet { point: Vec3, radius: f32 },
}
#[derive(Deserialize)]
#[serde(untagged)]
pub enum Path {
    Polyline(Vec<Point>),
    Bezier { bezier: Vec<[Vec3; 4]> },
}
fn checked_unit(v: Vec3) -> Result<Vec3> {
    v.try_normalize()
        .ok_or("coincident or antiparallel path points".into())
}
impl Path {
    fn samples(&self, steps: usize) -> Result<Vec<Vec3>> {
        if !(1..=4096).contains(&steps) {
            return Err("path steps must be 1..4096".into());
        }
        let mut out = Vec::new();
        match self {
            Self::Bezier { bezier } => {
                for (p, seg) in bezier.iter().enumerate() {
                    let [a, b, c, d] = *seg;
                    if p > 0 && out.last() != Some(&a) {
                        return Err("disconnected Bezier segments".into());
                    }
                    for i in (usize::from(p != 0))..=steps {
                        let t = i as f32 / steps as f32;
                        out.push(
                            a.lerp(b, t)
                                .lerp(b.lerp(c, t), t)
                                .lerp(b.lerp(c, t).lerp(c.lerp(d, t), t), t),
                        );
                    }
                }
            }
            Self::Polyline(points) => {
                if points.len() < 2 {
                    return Err("path needs two points".into());
                }
                let raw: Vec<_> = points
                    .iter()
                    .map(|p| match p {
                        Point::Plain(p) => (*p, 0.),
                        Point::Fillet { point, radius } => (*point, *radius),
                    })
                    .collect();
                let mut previous = 0.;
                for (i, &(p, r)) in raw.iter().enumerate() {
                    if r < 0. || !p.is_finite() {
                        return Err("invalid path point".into());
                    }
                    if i == 0 || i + 1 == raw.len() || r == 0. {
                        if i > 0 && previous >= p.distance(raw[i - 1].0) {
                            return Err("overlapping fillets".into());
                        }
                        out.push(p);
                        previous = 0.;
                        continue;
                    }
                    let incoming = checked_unit(p - raw[i - 1].0)?;
                    let outgoing = checked_unit(raw[i + 1].0 - p)?;
                    let angle = incoming.angle_between(outgoing);
                    if angle < 1e-5 {
                        out.push(p);
                        previous = 0.;
                        continue;
                    }
                    let cut = r * (angle * 0.5).tan();
                    if cut + previous >= p.distance(raw[i - 1].0) || cut >= p.distance(raw[i + 1].0)
                    {
                        return Err("corner fillet exceeds available segment".into());
                    }
                    let axis = checked_unit(incoming.cross(outgoing))?;
                    let start = p - incoming * cut;
                    let center = start + axis.cross(incoming) * r;
                    for j in 0..=steps {
                        out.push(
                            center
                                + Quat::from_axis_angle(axis, angle * j as f32 / steps as f32)
                                    * (start - center),
                        );
                    }
                    previous = cut;
                }
            }
        }
        if out.len() < 2
            || out.iter().any(|p| !p.is_finite())
            || out.windows(2).any(|w| w[0].distance_squared(w[1]) < 1e-16)
        {
            return Err("degenerate path".into());
        }
        Ok(out)
    }
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Profile {
    Circle {
        radius: f32,
        #[serde(default = "sides")]
        sides: usize,
    },
    Rectangle {
        width: f32,
        height: f32,
    },
    L {
        width: f32,
        height: f32,
        thickness: f32,
    },
    I {
        width: f32,
        height: f32,
        thickness: f32,
    },
    Polygon {
        points: Vec<Vec2>,
        #[serde(default = "yes")]
        closed: bool,
    },
}
impl Profile {
    fn points(&self) -> Result<(Vec<Vec2>, bool)> {
        let pts = match self {
            Self::Circle { radius, sides } => {
                if *radius <= 0. || !(3..=8192).contains(sides) {
                    return Err("invalid circular profile".into());
                }
                (0..*sides)
                    .map(|i| Vec2::from_angle(TAU * i as f32 / *sides as f32) * *radius)
                    .collect()
            }
            Self::Rectangle { width, height } => {
                let (x, y) = (*width / 2., *height / 2.);
                vec![
                    Vec2::new(-x, -y),
                    Vec2::new(x, -y),
                    Vec2::new(x, y),
                    Vec2::new(-x, y),
                ]
            }
            Self::L {
                width,
                height,
                thickness,
            } => {
                let (w, h, t) = (*width, *height, *thickness);
                if t <= 0. || t >= w.min(h) {
                    return Err("invalid L thickness".into());
                }
                [[0., 0.], [w, 0.], [w, t], [t, t], [t, h], [0., h]]
                    .map(Vec2::from_array)
                    .into()
            }
            Self::I {
                width,
                height,
                thickness,
            } => {
                let (x, y, t) = (*width / 2., *height / 2., *thickness);
                if t <= 0. || t >= x.min(y) {
                    return Err("invalid I thickness".into());
                }
                let a = t / 2.;
                [
                    [-x, -y],
                    [x, -y],
                    [x, t - y],
                    [a, t - y],
                    [a, y - t],
                    [x, y - t],
                    [x, y],
                    [-x, y],
                    [-x, y - t],
                    [-a, y - t],
                    [-a, t - y],
                    [-x, t - y],
                ]
                .map(Vec2::from_array)
                .into()
            }
            Self::Polygon { points, closed } => {
                if points.len() < if *closed { 3 } else { 2 } {
                    return Err("profile has too few points".into());
                }
                return Ok((points.clone(), *closed));
            }
        };
        Ok((pts, true))
    }
}
pub(super) fn frames(points: &[Vec3]) -> Result<Vec<(Quat, f32)>> {
    let dirs = points
        .windows(2)
        .map(|p| checked_unit(p[1] - p[0]))
        .collect::<Result<Vec<_>>>()?;
    let mut prev = dirs[0];
    let mut normal = prev.any_orthonormal_vector();
    let mut arc = 0.;
    let mut out = Vec::new();
    for i in 0..points.len() {
        let tangent = if i == 0 {
            prev
        } else if i == points.len() - 1 {
            dirs[i - 1]
        } else {
            checked_unit(dirs[i - 1] + dirs[i])?
        };
        normal = Quat::from_rotation_arc(prev, tangent) * normal;
        normal = checked_unit(normal - tangent * tangent.dot(normal))?;
        if i > 0 {
            arc += points[i].distance(points[i - 1]);
        }
        out.push((
            Quat::from_mat3(&Mat3::from_cols(normal, tangent.cross(normal), tangent)),
            arc,
        ));
        prev = tangent;
    }
    Ok(out)
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sweep {
    path: Path,
    profile: Profile,
    #[serde(default = "eight")]
    steps: usize,
    #[serde(default)]
    twist: f32,
    #[serde(default = "scale_range")]
    scale: [f32; 2],
    #[serde(default = "yes")]
    caps: bool,
    #[serde(default)]
    build: Build,
}
fn eight() -> usize {
    8
}
fn scale_range() -> [f32; 2] {
    [1., 1.]
}
fn swept(
    points: &[Vec3],
    profile: &Profile,
    twist: f32,
    scale: [f32; 2],
    caps: bool,
) -> Result<Mesh> {
    let (mut profile, closed) = profile.points()?;
    if scale.iter().any(|v| *v <= 0.) {
        return Err("nonpositive sweep scale".into());
    }
    if closed
        && profile
            .iter()
            .zip(profile.iter().cycle().skip(1))
            .map(|(a, b)| a.perp_dot(*b))
            .sum::<f32>()
            < 0.
    {
        profile.reverse();
    }
    let frames = frames(points)?;
    let total = frames.last().unwrap().1;
    let n = profile.len();
    let mut m = Mesh::default();
    let mut along = vec![0.; n];
    for (i, (&(q, d), p)) in frames.iter().zip(points).enumerate() {
        let t = d / total;
        let q = q * Quat::from_rotation_z(twist.to_radians() * t);
        let radius = scale[0] + (scale[1] - scale[0]) * t;
        for &v in &profile {
            m.positions.push(*p + q * v.extend(0.) * radius);
        }
        if i == 0 {
            continue;
        }
        let a = (i - 1) * n;
        let b = i * n;
        let next: Vec<_> = (0..n)
            .map(|j| along[j] + m.positions[a + j].distance(m.positions[b + j]))
            .collect();
        let mut u = 0.;
        for j in 0..(if closed { n } else { n - 1 }) {
            let k = (j + 1) % n;
            let w = profile[j].distance(profile[k]);
            face(
                &mut m,
                format!("s{}_f{j}", i - 1),
                vec![a + j, a + k, b + k, b + j],
                Some(vec![
                    Vec2::new(u, along[j]),
                    Vec2::new(u + w, along[k]),
                    Vec2::new(u + w, next[k]),
                    Vec2::new(u, next[j]),
                ]),
            );
            u += w;
        }
        m.seams.insert(edge(a, b));
        along = next;
    }
    if closed && caps {
        let last = (points.len() - 1) * n;
        face(&mut m, "start".into(), (0..n).rev().collect(), None);
        face(&mut m, "end".into(), (last..last + n).collect(), None);
    }
    Ok(m)
}
impl Sweep {
    pub fn apply(self, m: &mut Mesh) -> Result<()> {
        self.build.finish(
            m,
            swept(
                &self.path.samples(self.steps)?,
                &self.profile,
                self.twist,
                self.scale,
                self.caps,
            )?,
            "sweep",
        )
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pipe {
    path: Path,
    radius: f32,
    #[serde(default = "sides")]
    sides: usize,
    #[serde(default = "eight")]
    steps: usize,
    #[serde(default = "yes")]
    caps: bool,
    #[serde(default)]
    build: Build,
}
impl Pipe {
    pub fn apply(self, m: &mut Mesh) -> Result<()> {
        self.build.finish(
            m,
            swept(
                &self.path.samples(self.steps)?,
                &Profile::Circle {
                    radius: self.radius,
                    sides: self.sides,
                },
                0.,
                scale_range(),
                self.caps,
            )?,
            "pipe",
        )
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cable {
    start: Vec3,
    end: Vec3,
    length: f32,
    radius: f32,
    #[serde(default = "sides")]
    segments: usize,
    #[serde(default = "eight")]
    sides: usize,
    #[serde(default = "up")]
    up: Vec3,
    #[serde(default)]
    build: Build,
}
impl Cable {
    pub fn apply(self, m: &mut Mesh) -> Result<()> {
        let up = checked_unit(self.up)?;
        let delta = self.end - self.start;
        let rise = delta.dot(up) as f64;
        let horizontal = delta - up * rise as f32;
        let span = horizontal.length() as f64;
        let length = self.length as f64;
        if length + 1e-7 < delta.length() as f64 || !(2..=8192).contains(&self.segments) {
            return Err("cable length or segment count invalid".into());
        }
        let mut points = vec![self.start, self.end];
        if length > delta.length() as f64 + 1e-6 {
            if span < 1e-8 {
                return Err("a vertical slack cable needs a horizontal span".into());
            }
            let goal = (length * length - rise * rise).sqrt() / span;
            let (mut lo, mut hi) = (0., 1.0_f64);
            while hi.sinh() / hi < goal {
                hi *= 2.;
            }
            for _ in 0..60 {
                let x = (lo + hi) / 2.;
                if x.sinh() / x < goal {
                    lo = x
                } else {
                    hi = x;
                }
            }
            let a = span / (lo + hi);
            let shift = span / 2. - a * (rise / length).atanh();
            points = (0..=self.segments)
                .map(|i| {
                    let t = i as f64 / self.segments as f64;
                    let y = a * (((t * span - shift) / a).cosh() - (shift / a).cosh());
                    self.start + horizontal * t as f32 + up * y as f32
                })
                .collect();
        }
        self.build.finish(
            m,
            swept(
                &points,
                &Profile::Circle {
                    radius: self.radius,
                    sides: self.sides,
                },
                0.,
                scale_range(),
                true,
            )?,
            "cable",
        )
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lathe {
    profile: Vec<Vec2>,
    #[serde(default)]
    closed: bool,
    #[serde(default = "up")]
    axis: Vec3,
    #[serde(default)]
    origin: Vec3,
    #[serde(default = "full")]
    degrees: f32,
    #[serde(default = "sides")]
    segments: usize,
    #[serde(default)]
    build: Build,
}
pub(super) fn revolution(
    profile: &[Vec2],
    closed: bool,
    axis: Vec3,
    origin: Vec3,
    degrees: f32,
    segments: usize,
) -> Result<Mesh> {
    if profile.len() < 2
        || !(3..=8192).contains(&segments)
        || degrees <= 0.
        || degrees > 360.
        || profile.iter().any(|p| p.x < 0.)
    {
        return Err("invalid lathe profile, segments or angle".into());
    }
    let axis = checked_unit(axis)?;
    let radial = if axis.dot(Vec3::X).abs() < 0.9 {
        checked_unit(Vec3::X - axis * axis.x)?
    } else {
        axis.any_orthonormal_vector()
    };
    let whole = degrees == 360.;
    let rings = segments + usize::from(!whole);
    let mut m = Mesh::default();
    let mut grid = Vec::new();
    for i in 0..rings {
        let q = Quat::from_axis_angle(axis, degrees.to_radians() * i as f32 / segments as f32);
        let mut row = Vec::new();
        for (j, p) in profile.iter().enumerate() {
            if i > 0 && p.x == 0. {
                let first: &Vec<usize> = &grid[0];
                row.push(first[j]);
            } else {
                row.push(m.positions.len());
                m.positions.push(origin + axis * p.y + q * radial * p.x);
            }
        }
        grid.push(row);
    }
    let chord = 2. * (0.5 * degrees.to_radians() / segments as f32).sin();
    let mut profile_arc = vec![0.];
    for pair in profile.windows(2) {
        profile_arc.push(profile_arc.last().unwrap() + pair[1].distance(pair[0]));
    }
    for i in 0..segments {
        let next = (i + 1) % rings;
        for j in 0..if closed {
            profile.len()
        } else {
            profile.len() - 1
        } {
            let k = (j + 1) % profile.len();
            let v0 = profile_arc[j];
            let v1 = v0 + profile[k].distance(profile[j]);
            let mut vs = Vec::new();
            let mut uv = Vec::new();
            for (row, col, along, v) in [
                (i, j, i, v0),
                (next, j, i + 1, v0),
                (next, k, i + 1, v1),
                (i, k, i, v1),
            ] {
                let idx = grid[row][col];
                if vs.last() != Some(&idx) && vs.first() != Some(&idx) {
                    vs.push(idx);
                    uv.push(Vec2::new(profile[col].x * chord * along as f32, v));
                }
            }
            if vs.len() >= 3 {
                face(&mut m, format!("s{i}_f{j}"), vs, Some(uv));
            }
        }
        if closed {
            m.seams.insert(edge(grid[i][0], grid[next][0]));
        }
    }
    if !whole && closed {
        face(
            &mut m,
            "start".into(),
            grid[0].iter().copied().rev().collect(),
            None,
        );
        face(&mut m, "end".into(), grid[rings - 1].clone(), None);
    }
    for p in grid[0].windows(2) {
        m.seams.insert(edge(p[0], p[1]));
    }
    if closed {
        m.seams.insert(edge(grid[0][0], *grid[0].last().unwrap()));
    }
    let ids = m.faces.keys().cloned().collect();
    recalculate(&mut m, &ids)?;
    Ok(m)
}
impl Lathe {
    pub fn apply(self, m: &mut Mesh) -> Result<()> {
        self.build.finish(
            m,
            revolution(
                &self.profile,
                self.closed,
                self.axis,
                self.origin,
                self.degrees,
                self.segments,
            )?,
            "lathe",
        )
    }
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shape {
    Box,
    Plane,
    Cylinder,
    Cone,
    Sphere,
    Torus,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Primitive {
    shape: Shape,
    #[serde(default = "one_vec")]
    size: Vec3,
    #[serde(default = "unit")]
    radius: f32,
    #[serde(default)]
    top_radius: f32,
    #[serde(default = "unit")]
    height: f32,
    #[serde(default = "quarter")]
    minor_radius: f32,
    #[serde(default = "sides")]
    sides: usize,
    #[serde(default = "eight")]
    rings: usize,
    #[serde(default)]
    build: Build,
}
fn quarter() -> f32 {
    0.25
}
impl Primitive {
    pub fn apply(self, m: &mut Mesh) -> Result<()> {
        let mut part = Mesh::default();
        let r = self.radius;
        let h = self.height / 2.;
        let n = self.rings;
        if self.size.min_element() <= 0. || r <= 0. || h <= 0. || !(2..=8192).contains(&n) {
            return Err("invalid primitive dimensions".into());
        }
        match self.shape {
            Shape::Plane | Shape::Box => {
                let is_box = matches!(self.shape, Shape::Box);
                let a = self.size / 2.;
                let y = if is_box { -a.y } else { 0. };
                part.positions = vec![
                    Vec3::new(-a.x, y, -a.z),
                    Vec3::new(a.x, y, -a.z),
                    Vec3::new(a.x, y, a.z),
                    Vec3::new(-a.x, y, a.z),
                ];
                if is_box {
                    part.positions.extend(
                        part.positions
                            .clone()
                            .into_iter()
                            .map(|p| p + Vec3::Y * 2. * a.y),
                    );
                    for (id, vs) in [
                        ("bottom", vec![0, 1, 2, 3]),
                        ("top", vec![7, 6, 5, 4]),
                        ("front", vec![3, 2, 6, 7]),
                        ("back", vec![1, 0, 4, 5]),
                        ("left", vec![0, 3, 7, 4]),
                        ("right", vec![2, 1, 5, 6]),
                    ] {
                        face(&mut part, id.into(), vs, None);
                    }
                } else {
                    face(&mut part, "plane".into(), vec![3, 2, 1, 0], None);
                }
            }
            Shape::Cylinder | Shape::Cone => {
                let top = if matches!(self.shape, Shape::Cylinder) {
                    r
                } else {
                    self.top_radius
                };
                let mut p = vec![Vec2::new(r, -h), Vec2::new(top, h)];
                part = revolution(&p, false, up(), Vec3::ZERO, 360., self.sides)?;
                for (end, label) in [(0, "bottom"), (1, "top")] {
                    if p[end].x > 0. {
                        let ids: Vec<_> = part
                            .positions
                            .iter()
                            .enumerate()
                            .filter(|(_, v)| v.y == p[end].y)
                            .map(|(i, _)| i)
                            .collect();
                        face(&mut part, label.into(), ids, None);
                    }
                }
                p.clear();
                let ids = part.faces.keys().cloned().collect();
                recalculate(&mut part, &ids)?;
            }
            Shape::Sphere => {
                let mut p: Vec<Vec2> = (0..=n)
                    .map(|i| {
                        let a = PI * i as f32 / n as f32;
                        Vec2::new(r * a.sin().max(0.), -r * a.cos())
                    })
                    .collect();
                p[0].x = 0.;
                p[n].x = 0.;
                part = revolution(&p, false, up(), Vec3::ZERO, 360., self.sides)?;
            }
            Shape::Torus => {
                if n < 3 || self.minor_radius <= 0. || self.minor_radius >= r {
                    return Err("invalid torus dimensions".into());
                }
                let p: Vec<_> = (0..n)
                    .map(|i| {
                        Vec2::new(r, 0.)
                            + Vec2::from_angle(TAU * i as f32 / n as f32) * self.minor_radius
                    })
                    .collect();
                part = revolution(&p, true, up(), Vec3::ZERO, 360., self.sides)?;
            }
        }
        self.build.finish(m, part, "primitive")
    }
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Placement {
    Line {
        offset: Vec3,
    },
    Radial {
        axis: Vec3,
        origin: Vec3,
        degrees: f32,
    },
    Path {
        path: Path,
        #[serde(default = "eight")]
        steps: usize,
    },
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Array {
    #[serde(default)]
    select: Selector,
    source: Option<String>,
    count: usize,
    placement: Placement,
    #[serde(default)]
    weld_distance: f32,
    #[serde(default)]
    prefix: String,
}
impl Array {
    pub fn apply(
        self,
        asset: &mut Asset,
        index: usize,
        named: &BTreeMap<String, Selector>,
    ) -> Result<()> {
        if !(1..=100000).contains(&self.count) || self.weld_distance < 0. {
            return Err("invalid array count or weld distance".into());
        }
        let src = match &self.source {
            Some(name) => asset
                .meshes
                .iter()
                .find(|m| &m.name == name)
                .ok_or("unknown array source")?,
            None => &asset.meshes[index],
        };
        let source = submesh(src, &self.select.resolve(src, named)?.faces)?;
        let external = src.name != asset.meshes[index].name;
        let mut path_frames = Vec::new();
        if let Placement::Path { path, steps } = &self.placement {
            let points = path.samples(*steps)?;
            let frames = frames(&points)?;
            for i in 0..self.count {
                let d = frames.last().unwrap().1 * i as f32 / (self.count - 1).max(1) as f32;
                let b = frames
                    .partition_point(|x| x.1 < d)
                    .max(1)
                    .min(frames.len() - 1);
                let a = b - 1;
                let t = (d - frames[a].1) / (frames[b].1 - frames[a].1);
                path_frames.push(Mat4::from_rotation_translation(
                    frames[a].0.slerp(frames[b].0, t),
                    points[a].lerp(points[b], t),
                ));
            }
        }
        let m = &mut asset.meshes[index];
        let first = m.positions.len();
        if !external && !path_frames.is_empty() {
            transform(m, &self.select.resolve(m, named)?, path_frames[0])?;
        }
        for i in usize::from(!external)..self.count {
            let matrix = match self.placement {
                Placement::Line { offset } => Mat4::from_translation(offset * i as f32),
                Placement::Radial {
                    axis,
                    origin,
                    degrees,
                } => {
                    Mat4::from_translation(origin)
                        * Mat4::from_quat(Quat::from_axis_angle(
                            checked_unit(axis)?,
                            degrees.to_radians() * i as f32 / self.count as f32,
                        ))
                        * Mat4::from_translation(-origin)
                }
                Placement::Path { .. } => path_frames[i],
            };
            let mut copy = source.clone();
            let all = Selector::All.resolve(&copy, named)?;
            transform(&mut copy, &all, matrix)?;
            append(m, &copy, &format!("{}array{i}_", self.prefix))?;
        }
        if self.weld_distance > 0. {
            let mut selected = if external {
                BTreeSet::new()
            } else {
                self.select.resolve(m, named)?.vertices
            };
            selected.extend(first..m.positions.len());
            weld(m, &selected, self.weld_distance)?;
        }
        Ok(())
    }
}
