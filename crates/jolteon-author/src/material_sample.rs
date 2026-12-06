use crate::{glb, model::*, texture::Image};
use glam::{Vec2, Vec3, Vec4};
use jolteon_io::ResourceDir;
use std::collections::{BTreeMap, BTreeSet};

pub struct Textures(BTreeMap<String, Image>);
impl Textures {
    pub fn load(a: &Asset, m: &Mesh, dir: &ResourceDir, roles: &[&str]) -> Result<Self> {
        let mut images = BTreeMap::new();
        for slot in m
            .faces
            .values()
            .map(|f| f.material)
            .collect::<BTreeSet<_>>()
        {
            for (role, b) in &a.materials[slot].textures {
                if !roles.contains(&role.as_str()) {
                    continue;
                }
                if b.channel >= m.channels() {
                    return Err(format!("{} uses missing UV channel {}", b.path, b.channel));
                }
                if !images.contains_key(&b.path) {
                    images.insert(
                        b.path.clone(),
                        Image::decode(
                            &glb::texture(a, dir, &b.path)
                                .map_err(|e| format!("{}: {e}", b.path))?,
                        )?,
                    );
                }
            }
        }
        Ok(Self(images))
    }
    /// Return linear colour or linear data, applying glTF material factors.
    pub fn sample(&self, m: &Material, role: &str, f: &Face, t: [usize; 3], w: Vec3) -> Vec4 {
        let color = matches!(role, "color" | "emissive");
        let sample = if let Some(b) = m.textures.get(role) {
            let uv: Vec2 = t
                .into_iter()
                .zip(w.to_array())
                .map(|(i, w)| f.uv[b.channel][i] * w)
                .sum();
            self.0[&b.path].sample(uv, color)
        } else if role == "normal" {
            Vec4::new(0.5, 0.5, 1., 1.)
        } else {
            Vec4::ONE
        };
        match role {
            "color" => sample * Vec4::from_array(m.color),
            "emissive" => (sample.truncate() * Vec3::from_array(m.emissive)).extend(1.),
            "metallic_roughness" => {
                Vec4::new(sample.x, sample.y * m.roughness, sample.z * m.metallic, 1.)
            }
            _ => sample,
        }
    }
}
pub fn encode(v: Vec4, role: &str) -> Vec4 {
    if matches!(role, "color" | "emissive") {
        v.truncate().map(jolteon_ir::linear_to_srgb).extend(v.w)
    } else {
        v
    }
}
