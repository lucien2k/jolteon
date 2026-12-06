//! Joint channels keep independent glTF timelines and derivatives in units per second.
use crate::model::{Asset, Bone, Key, MorphWeightTrack, Result};
use glam::{Quat, Vec4};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub fn joint_index(a: &Asset, name: &str) -> Result<usize> {
    a.bones
        .iter()
        .position(|b| b.name == name)
        .ok_or_else(|| format!("unknown joint '{name}'"))
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum Joint {
    Index(usize),
    Name(String),
}
impl Joint {
    pub fn resolve(self, a: &Asset) -> Result<usize> {
        match self {
            Self::Index(i) => Ok(i),
            Self::Name(name) => joint_index(a, &name),
        }
    }
}
#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Axis {
    X,
    Y,
    Z,
    W,
}
impl Axis {
    pub fn index(self) -> usize {
        self as usize
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentKey {
    pub time: f32,
    pub value: f32,
    pub incoming: Option<f32>,
    pub outgoing: Option<f32>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Property {
    Translation,
    Rotation,
    Scale,
}

impl Property {
    pub fn width(self) -> usize {
        if self == Self::Rotation {
            4
        } else {
            3
        }
    }
    pub fn components(self, v: Vec4) -> Vec<f32> {
        v.to_array()[..self.width()].to_vec()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Interpolation {
    Step,
    #[default]
    Linear,
    #[serde(rename = "CUBICSPLINE")]
    Cubic,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Point {
    pub time: f32,
    pub value: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub incoming: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outgoing: Vec<f32>,
}
impl Point {
    pub fn new(time: f32, value: Vec<f32>) -> Self {
        Self {
            time,
            value,
            incoming: vec![],
            outgoing: vec![],
        }
    }
}
pub(crate) fn rotation_distance(a: Quat, b: Quat) -> f32 {
    let delta = (a.inverse() * b).normalize();
    2. * delta.xyz().length().atan2(delta.w.abs())
}

pub fn vector(values: &[f32]) -> Vec4 {
    let mut v = [0.; 4];
    for (to, from) in v.iter_mut().zip(values) {
        *to = *from;
    }
    Vec4::from_array(v)
}
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Curve {
    #[serde(default)]
    pub interpolation: Interpolation,
    pub keys: Vec<Point>,
}

impl Curve {
    pub fn validate(&self, path: Property) -> Result<()> {
        if self.keys.is_empty() || self.keys.windows(2).any(|p| p[0].time >= p[1].time) {
            return Err("channel needs strictly increasing key times".into());
        }
        if self.interpolation == Interpolation::Cubic && self.keys.len() < 2 {
            return Err("cubic channel needs at least two keys".into());
        }
        for k in &self.keys {
            let valid = |v: &[f32]| v.len() == path.width() && v.iter().all(|x| x.is_finite());
            if !k.time.is_finite()
                || k.time < 0.
                || !valid(&k.value)
                || (path == Property::Rotation
                    && !Quat::from_vec4(vector(&k.value)).is_normalized())
            {
                return Err(format!("invalid {path:?} key at {}", k.time));
            }
            for tangent in [&k.incoming, &k.outgoing] {
                if self.interpolation == Interpolation::Cubic && !valid(tangent)
                    || self.interpolation != Interpolation::Cubic && !tangent.is_empty()
                {
                    return Err(format!("invalid {path:?} tangent at {}", k.time));
                }
            }
        }
        Ok(())
    }

    pub fn patch_component(
        &mut self,
        path: Property,
        axis: Axis,
        patch: Vec<ComponentKey>,
    ) -> Result<Vec<serde_json::Value>> {
        let axis = axis.index();
        if axis >= path.width() || patch.is_empty() {
            return Err("invalid axis or empty key patch".into());
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut changes = Vec::new();
        for point in patch {
            if !point.time.is_finite() {
                return Err("patch time must be finite".into());
            }
            let index = self
                .keys
                .binary_search_by(|k| k.time.partial_cmp(&point.time).expect("finite key times"))
                .map_err(|_| format!("no key at {}", point.time))?;
            if !seen.insert(index) {
                return Err(format!("duplicate patch time {}", point.time));
            }
            let key = &mut self.keys[index];
            let scalar = |k: &Point| {
                (
                    k.value[axis],
                    k.incoming.get(axis).copied(),
                    k.outgoing.get(axis).copied(),
                )
            };
            let before = scalar(key);
            key.value[axis] = point.value;
            for (tangent, update) in [
                (&mut key.incoming, point.incoming),
                (&mut key.outgoing, point.outgoing),
            ] {
                if let Some(x) = update {
                    *tangent
                        .get_mut(axis)
                        .ok_or("tangent edits require a cubic curve")? = x;
                }
            }
            let after = scalar(key);
            if before != after {
                changes.push(serde_json::json!({"time":key.time,"before":{"value":before.0,"incoming":before.1,"outgoing":before.2},"after":{"value":after.0,"incoming":after.1,"outgoing":after.2}}));
            }
        }
        self.validate(path)?;
        Ok(changes)
    }

    // Return the value and its time derivative. Clamped intervals have zero velocity.
    pub fn sample(&self, path: Property, time: f32) -> Result<(Vec4, Vec4)> {
        let end = self.keys.partition_point(|k| k.time <= time);
        let a = &self.keys[end.saturating_sub(1)];
        let av = vector(&a.value);
        if end == 0 || end == self.keys.len() || self.interpolation == Interpolation::Step {
            return Ok((av, Vec4::ZERO));
        }
        let b = &self.keys[end];
        let bv = vector(&b.value);
        let dt = b.time - a.time;
        let u = (time - a.time) / dt;
        if self.interpolation == Interpolation::Linear {
            let value = if path == Property::Rotation {
                Vec4::from_array(Quat::from_vec4(av).slerp(Quat::from_vec4(bv), u).to_array())
            } else {
                av.lerp(bv, u)
            };
            return Ok((value, (bv - av) / dt));
        }
        let m = vector(&a.outgoing);
        let n = vector(&b.incoming);
        let u2 = u * u;
        let u3 = u2 * u;
        let v = av * (2. * u3 - 3. * u2 + 1.)
            + bv * (-2. * u3 + 3. * u2)
            + m * (dt * (u3 - 2. * u2 + u))
            + n * (dt * (u3 - u2));
        let d = (av - bv) * ((6. * u2 - 6. * u) / dt)
            + m * (3. * u2 - 4. * u + 1.)
            + n * (3. * u2 - 2. * u);
        if path != Property::Rotation {
            return Ok((v, d));
        }
        let len = v.length();
        if len < 1e-10 || !len.is_finite() {
            return Err(format!("undefined cubic rotation at {time}"));
        }
        let q = v / len;
        Ok((q, (d - q * q.dot(d)) / len))
    }
    pub fn put(&mut self, p: Point) {
        match self.keys.binary_search_by(|k| k.time.total_cmp(&p.time)) {
            Ok(i) => self.keys[i] = p,
            Err(i) => self.keys.insert(i, p),
        }
    }
    fn boundary(&self, path: Property, time: f32) -> Result<Point> {
        if let Ok(i) = self.keys.binary_search_by(|k| k.time.total_cmp(&time)) {
            return Ok(self.keys[i].clone());
        }
        let (v, d) = self.sample(path, time)?;
        let mut p = Point::new(time, path.components(v));
        if self.interpolation == Interpolation::Cubic {
            p.incoming = path.components(d);
            p.outgoing = p.incoming.clone();
        }
        Ok(p)
    }
    // Cutting a quaternion cubic normalizes its new endpoint and changes the
    // polynomial. Subdivide just the cut span until the orientations agree.
    pub(super) fn refine_rotation_cut(
        &self,
        left: &Point,
        right: &Point,
        depth: u8,
        out: &mut Vec<Point>,
    ) -> Result<()> {
        let segment = Curve {
            interpolation: Interpolation::Cubic,
            keys: vec![left.clone(), right.clone()],
        };
        for u in [0.25, 0.5, 0.75] {
            let time = left.time + (right.time - left.time) * u;
            let original = self.sample(Property::Rotation, time)?.0;
            if segment
                .sample(Property::Rotation, time)
                .is_ok_and(|(q, _)| q.distance(original) <= 1e-5)
            {
                continue;
            }
            if depth == 16 {
                return Err("cubic rotation trim exceeds sampling precision".into());
            }
            let mid = self.boundary(
                Property::Rotation,
                left.time + (right.time - left.time) * 0.5,
            )?;
            self.refine_rotation_cut(left, &mid, depth + 1, out)?;
            return self.refine_rotation_cut(&mid, right, depth + 1, out);
        }
        out.push(right.clone());
        Ok(())
    }
    fn trim(&mut self, path: Property, start: f32, end: f32) -> Result<()> {
        let first = self.boundary(path, start)?;
        let last = self.boundary(path, end)?;
        // Constant extrapolation has zero derivative at the join.
        let first_time = self.keys[0].time;
        let last_time = self.keys.last().unwrap().time;
        let mut keys = vec![first];
        keys.extend(
            self.keys
                .iter()
                .filter(|k| k.time > start && k.time < end)
                .cloned(),
        );
        keys.push(last);
        if self.interpolation == Interpolation::Cubic && path == Property::Rotation {
            let mut refined = vec![keys[0].clone()];
            let existing = |time| {
                self.keys
                    .binary_search_by(|k| k.time.total_cmp(&time))
                    .is_ok()
            };
            for pair in keys.windows(2) {
                if pair[0].time >= first_time
                    && pair[1].time <= last_time
                    && !(existing(pair[0].time) && existing(pair[1].time))
                {
                    self.refine_rotation_cut(&pair[0], &pair[1], 0, &mut refined)?;
                } else {
                    refined.push(pair[1].clone())
                }
            }
            keys = refined;
        }
        for k in &mut keys {
            if self.interpolation == Interpolation::Cubic {
                if k.time == first_time && start < first_time {
                    k.incoming.fill(0.)
                }
                if k.time == last_time && end > last_time {
                    k.outgoing.fill(0.)
                }
            }
            k.time -= start;
        }
        self.keys = keys;
        Ok(())
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(try_from = "SavedTrack")]
pub struct Track {
    pub bone: usize,
    pub curves: BTreeMap<Property, Curve>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedTrack {
    bone: usize,
    keys: Option<Vec<Key>>,
    curves: Option<BTreeMap<Property, Curve>>,
}
impl TryFrom<SavedTrack> for Track {
    type Error = String;
    fn try_from(t: SavedTrack) -> Result<Self> {
        let mut track = Track {
            bone: t.bone,
            curves: BTreeMap::new(),
        };
        match (t.keys, t.curves) {
            (None, Some(curves)) => track.curves = curves,
            (Some(keys), None) => {
                if keys.windows(2).any(|k| k[0].time >= k[1].time) {
                    return Err("invalid legacy timeline".into());
                }
                for k in keys {
                    track.set_key(k)?
                }
            }
            _ => return Err("expected keys or curves on a joint track".into()),
        }
        Ok(track)
    }
}
impl Track {
    pub fn set_key(&mut self, key: Key) -> Result<()> {
        for (path, value) in [
            (
                Property::Translation,
                Some(key.translation.to_array().to_vec()),
            ),
            (Property::Rotation, Some(key.rotation.to_array().to_vec())),
            (Property::Scale, key.scale.map(|v| v.to_array().to_vec())),
        ] {
            let Some(value) = value else { continue };
            let c = self.curves.entry(path).or_default();
            let mut p = if c.interpolation == Interpolation::Cubic {
                c.boundary(path, key.time)?
            } else {
                Point::new(key.time, vec![])
            };
            p.value = value;
            c.put(p);
        }
        Ok(())
    }
    pub fn apply(&self, b: &mut Bone, time: f32) -> Result<()> {
        for (&path, curve) in &self.curves {
            let v = curve.sample(path, time)?.0;
            match path {
                Property::Translation => b.translation = v.truncate(),
                Property::Rotation => b.rotation = Quat::from_vec4(v),
                Property::Scale => b.scale = v.truncate(),
            }
        }
        Ok(())
    }
}
pub fn duration(tracks: &[Track]) -> f32 {
    tracks
        .iter()
        .flat_map(|t| t.curves.values())
        .filter_map(|c| c.keys.last())
        .map(|k| k.time)
        .fold(0., f32::max)
}
pub fn clip_duration(asset: &Asset, clip: &str) -> Result<f32> {
    let bones = asset
        .clips
        .get(clip)
        .ok_or_else(|| format!("unknown clip '{clip}'"))?;
    let end = asset
        .morph_tracks
        .get(clip)
        .into_iter()
        .flat_map(|tracks| tracks.values())
        .filter_map(|track| track.keys.last())
        .map(|p| p.time)
        .fold(duration(bones), f32::max);
    Ok(end)
}

fn clip_time(asset: &Asset, clip: &str, time: f32, wrap: bool) -> Result<f32> {
    if !time.is_finite() {
        return Err("nonfinite clip time".into());
    }
    let end = clip_duration(asset, clip)?;
    Ok(if wrap && end > 0. && asset.looping.contains(clip) {
        time.rem_euclid(end)
    } else {
        time
    })
}

impl MorphWeightTrack {
    // glTF morph channels have variable width, including more than four targets.
    pub(crate) fn point_at(&self, time: f32) -> Point {
        let end = self.keys.partition_point(|k| k.time <= time);
        let a = &self.keys[end.saturating_sub(1)];
        if a.time == time {
            return a.clone();
        }
        let mut key = Point::new(time, a.value.clone());
        if self.interpolation == Interpolation::Cubic {
            key.incoming = vec![0.; a.value.len()];
            key.outgoing = vec![0.; a.value.len()];
        }
        if end == 0 || end == self.keys.len() || self.interpolation == Interpolation::Step {
            return key;
        }
        let b = &self.keys[end];
        let dt = b.time - a.time;
        let u = (time - a.time) / dt;
        for (i, value) in key.value.iter_mut().enumerate() {
            let (left, right) = (a.value[i], b.value[i]);
            if self.interpolation == Interpolation::Linear {
                *value = left * (1. - u) + right * u;
            } else {
                let (m, n) = (a.outgoing[i], b.incoming[i]);
                let u2 = u * u;
                let u3 = u2 * u;
                *value = left * (2. * u3 - 3. * u2 + 1.)
                    + right * (-2. * u3 + 3. * u2)
                    + m * (dt * (u3 - 2. * u2 + u))
                    + n * (dt * (u3 - u2));
                let derivative = (left - right) * ((6. * u2 - 6. * u) / dt)
                    + m * (3. * u2 - 4. * u + 1.)
                    + n * (3. * u2 - 2. * u);
                key.incoming[i] = derivative;
                key.outgoing[i] = derivative;
            }
        }
        key
    }

    fn trim(&mut self, start: f32, end: f32) {
        let first_time = self.keys[0].time;
        let last_time = self.keys.last().unwrap().time;
        let mut keys = vec![self.point_at(start)];
        keys.extend(
            self.keys
                .iter()
                .filter(|k| start < k.time && k.time < end)
                .cloned(),
        );
        keys.push(self.point_at(end));
        for key in &mut keys {
            if key.time == first_time && start < first_time {
                key.incoming.fill(0.);
            }
            if key.time == last_time && end > last_time {
                key.outgoing.fill(0.);
            }
            key.time -= start;
        }
        self.keys = keys;
    }
}

pub fn sample_weights(
    asset: &Asset,
    name: &str,
    clip: &str,
    time: f32,
    wrap: bool,
) -> Result<BTreeMap<String, f32>> {
    let time = clip_time(asset, clip, time, wrap)?;
    let mesh = crate::mesh(asset, name)?;
    let mut weights = mesh
        .morphs
        .keys()
        .map(|n| {
            (
                n.clone(),
                mesh.morph_defaults.get(n).copied().unwrap_or_default(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    if let Some(track) = asset
        .morph_tracks
        .get(clip)
        .and_then(|tracks| tracks.get(name))
    {
        weights.extend(
            track
                .targets
                .iter()
                .cloned()
                .zip(track.point_at(time).value),
        );
    }
    Ok(weights)
}

pub fn sample_bones(a: &Asset, clip: &str, time: f32, wrap: bool) -> Result<Vec<Bone>> {
    let time = clip_time(a, clip, time, wrap)?;
    let tracks = &a.clips[clip];
    let mut bones = a.bones.clone();
    for track in tracks {
        track.apply(&mut bones[track.bone], time)?
    }
    Ok(bones)
}
pub fn track_mut(a: &mut Asset, clip: String, bone: usize) -> Result<&mut Track> {
    if bone >= a.bones.len() {
        return Err("unknown joint".into());
    }
    let tracks = a.clips.entry(clip).or_default();
    let i = tracks
        .iter()
        .position(|t| t.bone == bone)
        .unwrap_or(tracks.len());
    if i == tracks.len() {
        tracks.push(Track {
            bone,
            curves: BTreeMap::new(),
        })
    }
    Ok(&mut tracks[i])
}
pub fn edit_time(
    a: &mut Asset,
    clip: &str,
    bone: usize,
    path: Option<Property>,
    time: f32,
    to: Option<f32>,
) -> Result<()> {
    if !time.is_finite() || time < 0. || to.is_some_and(|v| !v.is_finite() || v < 0.) {
        return Err("invalid key time".into());
    }
    let tracks = a.clips.get_mut(clip).ok_or("unknown clip")?;
    let t = tracks
        .iter_mut()
        .find(|t| t.bone == bone)
        .ok_or("unknown joint track")?;
    let mut changed = false;
    for (&p, c) in &mut t.curves {
        if path.is_some_and(|target| target != p) {
            continue;
        }
        if let Some(i) = c.keys.iter().position(|k| k.time == time) {
            if to.is_some_and(|v| v != time && c.keys.iter().any(|k| k.time == v)) {
                return Err("destination already has a key".into());
            }
            let mut k = c.keys.remove(i);
            if let Some(v) = to {
                k.time = v;
                c.put(k)
            }
            if c.interpolation == Interpolation::Cubic && c.keys.len() == 1 {
                c.interpolation = Interpolation::Linear;
                c.keys[0].incoming.clear();
                c.keys[0].outgoing.clear();
            }
            changed = true;
        }
    }
    if !changed {
        return Err(format!("no matching key at {time}"));
    }
    t.curves.retain(|_, c| !c.keys.is_empty());
    tracks.retain(|t| !t.curves.is_empty());
    if tracks.is_empty() && !a.morph_tracks.contains_key(clip) {
        a.clips.remove(clip);
        a.clip_extras.remove(clip);
        a.looping.remove(clip);
    }
    Ok(())
}
pub fn trim(a: &mut Asset, clip: &str, start: f32, end: f32) -> Result<()> {
    if !start.is_finite()
        || !end.is_finite()
        || start < 0.
        || start >= end
        || end > clip_duration(a, clip)?
    {
        return Err("trim interval outside clip".into());
    }
    let tracks = a.clips.get_mut(clip).ok_or("unknown clip")?;
    for t in tracks {
        for (&p, c) in &mut t.curves {
            c.trim(p, start, end)?
        }
    }
    if let Some(weights) = a.morph_tracks.get_mut(clip) {
        for track in weights.values_mut() {
            track.trim(start, end);
        }
    }
    a.looping.remove(clip);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morph_curves_preserve_wide_channels_cubic_tangents_and_trim() {
        let mut track = MorphWeightTrack {
            targets: (0..6).map(|i| format!("t{i}")).collect(),
            interpolation: Interpolation::Cubic,
            keys: vec![
                Point {
                    time: 1.,
                    value: vec![0.; 6],
                    incoming: vec![8.; 6],
                    outgoing: vec![0.; 6],
                },
                Point {
                    time: 3.,
                    value: vec![1.; 6],
                    incoming: vec![0.; 6],
                    outgoing: vec![6.; 6],
                },
            ],
        };
        let middle = track.point_at(2.);
        assert_eq!(middle.value, vec![0.5; 6]);
        assert_eq!(middle.incoming, vec![0.75; 6]);
        assert_eq!(middle.outgoing, middle.incoming);
        let mut clipped = track.clone();
        clipped.trim(1.25, 2.75);
        for i in 0..=12 {
            let t = i as f32 / 8.;
            let expected = track.point_at(t + 1.25);
            let actual = clipped.point_at(t);
            assert!((actual.value[5] - expected.value[5]).abs() < 1.0e-5);
            assert!((actual.outgoing[5] - expected.outgoing[5]).abs() < 1.0e-5);
        }
        let mut extended = track.clone();
        extended.trim(0., 4.);
        assert_eq!(extended.point_at(0.5).value, vec![0.; 6]);
        assert_eq!(extended.point_at(3.5).value, vec![1.; 6]);
        track.interpolation = Interpolation::Step;
        assert_eq!(track.point_at(2.5).value, vec![0.; 6]);
        assert_eq!(track.point_at(3.).value, vec![1.; 6]);
        track.interpolation = Interpolation::Linear;
        track.keys[0].value[5] = -2.;
        assert_eq!(track.point_at(2.).value[5], -0.5);
    }

    #[test]
    fn mixed_clip_uses_shared_clock_and_preserves_face_after_last_joint_key() {
        let mut a:Asset=serde_json::from_value(serde_json::json!({
            "name":"Mask","version":3,"materials":[{"name":"White"}],
            "meshes":[{"name":"Face","positions":[[0,0,0],[1,0,0],[0,1,0]],
                "faces":{"f":{"vertices":[0,1,2],"uv":[],"material":0}},
                "weights":[{"0":1},{"0":1},{"0":1}],"morphs":{"Smile":{"positions":{"2":[1,0,0]}}}}],
            "bones":[{"name":"Root","translation":[0,0,0],"rotation":[0,0,0,1],"scale":[1,1,1]}],
            "clips":{"wave":[{"bone":0,"curves":{"scale":{"keys":[{"time":0.5,"value":[2,1,1]}]}}}]},
            "looping":["wave"],"clip_extras":{"wave":{"label":"test"}},
            "morph_tracks":{"wave":{"Face":{"targets":["Smile"],"keys":[{"time":0,"value":[0]},{"time":2,"value":[1]}]}}}
        })).unwrap();
        a.validate().unwrap();
        assert_eq!(clip_duration(&a, "wave").unwrap(), 2.);
        for t in [1., 3.] {
            let pose = crate::posed(&a, "Face", "wave", t, true).unwrap();
            assert_eq!(pose.meshes[0].positions[2], glam::Vec3::new(1., 1., 0.));
        }
        edit_time(&mut a, "wave", 0, None, 0.5, None).unwrap();
        assert!(a.clips["wave"].is_empty());
        assert!(a.looping.contains("wave"));
        assert!(a.clip_extras.contains_key("wave"));
        a.validate().unwrap();
        trim(&mut a, "wave", 0.5, 1.5).unwrap();
        assert_eq!(clip_duration(&a, "wave").unwrap(), 1.);
        assert_eq!(
            sample_weights(&a, "Face", "wave", 0., false).unwrap()["Smile"],
            0.25
        );
        assert_eq!(
            sample_weights(&a, "Face", "wave", 1., false).unwrap()["Smile"],
            0.75
        );
    }

    #[test]
    fn cubic_rotation_trim_preserves_orientation_between_keys() {
        let point = |time, value: [f32; 4], incoming: [f32; 4], outgoing: [f32; 4]| Point {
            time,
            value: value.to_vec(),
            incoming: incoming.to_vec(),
            outgoing: outgoing.to_vec(),
        };
        let c = Curve {
            interpolation: Interpolation::Cubic,
            keys: vec![
                point(0., [0., 0., 0., 1.], [0.; 4], [2., -1., 1., 0.]),
                point(2., [0., 0., 1., 0.], [-1., 0., 0., 1.], [0.; 4]),
            ],
        };
        let mut cut = c.clone();
        cut.trim(Property::Rotation, 0.125, 1.8).unwrap();
        for i in 0..=100 {
            let t = 1.675 * i as f32 / 100.;
            let q = cut.sample(Property::Rotation, t).unwrap().0;
            assert!((q.length() - 1.).abs() < 1e-5);
            assert!(q.distance(c.sample(Property::Rotation, t + 0.125).unwrap().0) < 3e-5);
        }
    }

    #[test]
    fn cubic_scale_uses_derivatives_in_seconds_and_clamps_short_channels() {
        let p = |time, value, tangent| Point {
            time,
            value: vec![value; 3],
            incoming: vec![tangent; 3],
            outgoing: vec![tangent; 3],
        };
        let c = Curve {
            interpolation: Interpolation::Cubic,
            keys: vec![p(1., 1., 2.), p(3., 5., 0.)],
        };
        assert_eq!(c.sample(Property::Scale, 2.).unwrap().0.x, 3.5);
        for (start, end) in [(0., 2.5), (1.5, 4.), (0., 4.), (1.25, 2.75)] {
            let mut cut = c.clone();
            cut.trim(Property::Scale, start, end).unwrap();
            for i in 0..=40 {
                let t = (end - start) * i as f32 / 40.;
                assert!(
                    (c.sample(Property::Scale, t + start).unwrap().0.x
                        - cut.sample(Property::Scale, t).unwrap().0.x)
                        .abs()
                        < 2e-5
                );
            }
        }
    }
}
