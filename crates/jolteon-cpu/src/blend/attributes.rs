//! Read per-mesh attribute storage and material node inputs from their SDNA layouts.
use super::{BBlock, SdnaCatalog};
use jolteon_ir::{Mat4, Material, Mesh, Scene, Texture2D, Vec2, Vec3};
use std::collections::{HashMap, HashSet};

pub(super) struct FileData<'a> {
    dna: &'a SdnaCatalog,
    blocks: &'a [BBlock<'a>],
    by_id: HashMap<u64, &'a BBlock<'a>>,
    owner: HashMap<usize, usize>,
    local: HashMap<(usize, u64), &'a BBlock<'a>>,
    kinds: HashMap<&'a str, u32>,
    ptr_size: usize,
}

fn string(bytes: &[u8]) -> &str {
    std::str::from_utf8(bytes.split(|&b| b == 0).next().unwrap_or_default()).unwrap_or("")
}
fn word(bytes: &[u8], i: usize) -> Option<i32> {
    Some(i32::from_le_bytes(bytes.get(i..i + 4)?.try_into().ok()?))
}
fn float(bytes: &[u8], i: usize) -> Option<f32> {
    word(bytes, i).map(|v| f32::from_bits(v as u32))
}

impl<'a> FileData<'a> {
    pub fn new(dna: &'a SdnaCatalog, blocks: &'a [BBlock<'a>], ptr_size: usize) -> Self {
        // Blender may reuse DATA pseudo-addresses when serializing successive ID blocks.
        // Resolve a local pointer in its owning block before checking file-wide IDs.
        let mut owner = HashMap::new();
        let mut local = HashMap::new();
        let mut group = 0;
        for (i, b) in blocks.iter().enumerate() {
            if &b.code != b"DATA" {
                group = i;
            }
            owner.insert(b.data.as_ptr() as usize, group);
            if b.old_ptr != 0 {
                local.insert((group, b.old_ptr), b);
            }
        }
        Self {
            dna,
            blocks,
            ptr_size,
            owner,
            local,
            by_id: blocks
                .iter()
                .filter(|b| b.old_ptr != 0)
                .map(|b| (b.old_ptr, b))
                .collect(),
            kinds: dna
                .structs
                .iter()
                .enumerate()
                .map(|(i, s)| (s.name.as_str(), i as u32))
                .collect(),
        }
    }
    fn field(&self, n: u32, data: &'a [u8], key: &str) -> Option<&'a [u8]> {
        let (o, len) = self.dna.field_offset(n, key)?;
        data.get(o..o.checked_add(len)?)
    }
    fn value(&self, b: &BBlock<'a>, key: &str) -> &'a [u8] {
        self.field(b.sdna_nr, b.data, key).unwrap_or_default()
    }
    fn addr(&self, bytes: &[u8]) -> Option<u64> {
        if self.ptr_size == 8 {
            Some(u64::from_le_bytes(bytes.get(..8)?.try_into().ok()?))
        } else {
            Some(u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?) as u64)
        }
    }
    fn link(&self, from: &BBlock<'a>, bytes: &[u8]) -> Option<&'a BBlock<'a>> {
        let id = self.addr(bytes)?;
        let group = self.owner.get(&(from.data.as_ptr() as usize))?;
        self.local
            .get(&(*group, id))
            .or_else(|| self.by_id.get(&id))
            .copied()
    }
    fn follow(&self, b: &BBlock<'a>, key: &str) -> Option<&'a BBlock<'a>> {
        self.link(b, self.value(b, key))
    }
    fn list(&self, root: &BBlock<'a>, key: &str) -> Vec<&'a BBlock<'a>> {
        let mut current = self.follow(root, key);
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        while let Some(b) = current {
            if !seen.insert(b.old_ptr) {
                break;
            }
            out.push(b);
            current = self.follow(b, "next");
        }
        out
    }
    fn name(&self, b: &BBlock<'a>) -> &'a str {
        self.kinds
            .get("ID")
            .and_then(|n| self.field(*n, b.data, "name"))
            .and_then(|slice| slice.get(2..))
            .map(string)
            .unwrap_or("")
    }
    fn image(
        &self,
        b: &BBlock<'a>,
        scene: &mut Scene,
        external: &mut impl FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> Result<u32, String> {
        let packed = self
            .follow(b, "packedfiles")
            .and_then(|p| self.follow(p, "packedfile"))
            .or_else(|| self.follow(b, "packedfile"));
        let file = string(self.value(b, "name"));
        let bytes;
        let data = if let Some(p) = packed {
            let contents = self.follow(p, "data").ok_or("missing packed image data")?;
            let size = word(self.value(p, "size"), 0)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or("invalid packed image size")?;
            contents.data.get(..size).ok_or("truncated packed image")?
        } else {
            bytes = external(file.strip_prefix("//").unwrap_or(file))?;
            &bytes
        };
        let (w, h, pixels) = crate::loaders::decode_image_rgba(data)?;
        Ok(scene.add_texture(Texture2D::from_rgba8(self.name(b), w, h, pixels, true)))
    }
    fn socket_image(
        &self,
        socket: &BBlock<'a>,
        depth: u8,
    ) -> Option<(&'a BBlock<'a>, Option<usize>, bool)> {
        if depth > 8 {
            return None;
        }
        let link = self.follow(socket, "link")?;
        let node = self.follow(link, "fromnode")?;
        let kind = string(self.value(node, "idname"));
        let output = self
            .follow(link, "fromsock")
            .map(|s| string(self.value(s, "identifier")))
            .unwrap_or("");
        if kind == "ShaderNodeTexImage" {
            return Some((
                self.follow(node, "id")?,
                (output == "Alpha").then_some(3),
                true,
            ));
        }
        let component = match output {
            "Red" | "R" => Some(0),
            "Green" | "G" => Some(1),
            "Blue" | "B" => Some(2),
            _ => None,
        };
        let (image, channel, exact) = self
            .list(node, "inputs")
            .into_iter()
            .find_map(|i| self.socket_image(i, depth + 1))?;
        Some((
            image,
            component.or(channel),
            exact
                && matches!(
                    kind,
                    "ShaderNodeSeparateRGB" | "ShaderNodeSeparateColor" | "ShaderNodeNormalMap"
                ),
        ))
    }
    pub fn materials(
        &self,
        scene: &mut Scene,
        external: &mut impl FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> Result<HashMap<u64, u32>, String> {
        let mut slots = HashMap::new();
        let mut textures = HashMap::new();
        for mat in self.blocks.iter().filter(|b| &b.code == b"MA\0\0") {
            let mut m = Material::default();
            m.name = self.name(mat).to_string();
            m.pbr.base_color = ["r", "g", "b"].map(|k| float(self.value(mat, k), 0).unwrap_or(0.8));
            m.pbr.specular_roughness = float(self.value(mat, "roughness"), 0).unwrap_or(0.5);
            m.pbr.base_metalness = float(self.value(mat, "metallic"), 0).unwrap_or(0.);
            let nodes = self
                .follow(mat, "nodetree")
                .map(|tree| self.list(tree, "nodes"))
                .unwrap_or_default();
            if let Some(bsdf) = nodes
                .iter()
                .find(|n| string(self.value(n, "idname")) == "ShaderNodeBsdfPrincipled")
            {
                let mut scalar_maps = [None; 2];
                for socket in self.list(bsdf, "inputs") {
                    let role = string(self.value(socket, "identifier"));
                    let val = self
                        .follow(socket, "default_value")
                        .map(|v| self.value(v, "value"))
                        .unwrap_or_default();
                    let scalar = float(val, 0).unwrap_or(0.);
                    let color = [0, 4, 8].map(|i| float(val, i).unwrap_or(0.));
                    match role {
                        "Base Color" => m.pbr.base_color = color,
                        "Roughness" => m.pbr.specular_roughness = scalar,
                        "Metallic" => m.pbr.base_metalness = scalar,
                        "Emission Color" | "Emission" => m.pbr.emission_color = color,
                        "Emission Strength" => m.pbr.emission_luminance = scalar,
                        "Alpha" => m.pbr.opacity = scalar,
                        "Normal" => {}
                        _ => continue,
                    }
                    if let Some((im, channel, exact)) = self.socket_image(socket, 0) {
                        if !exact {
                            scene.warnings.push(format!(
                                "material {}: approximated upstream node graph for {role}",
                                m.name
                            ));
                        }
                        let idx = *textures.entry(im.old_ptr).or_insert_with(|| {
                            match self.image(im, scene, external) {
                                Ok(i) => Some(i),
                                Err(e) => {
                                    scene
                                        .warnings
                                        .push(format!("image {}: {}", self.name(im), e));
                                    None
                                }
                            }
                        });
                        match role {
                            "Base Color" => {
                                m.textures.base_color = idx;
                                if idx.is_some() {
                                    m.pbr.base_color = [1.; 3];
                                }
                            }
                            "Emission" | "Emission Color" => {
                                m.textures.emissive = idx;
                                if idx.is_some() {
                                    m.pbr.emission_color = [1.; 3];
                                }
                            }
                            "Normal" => m.textures.normal = idx,
                            "Metallic" | "Roughness" => {
                                scalar_maps[usize::from(role == "Metallic")] =
                                    idx.map(|idx| (idx, channel));
                            }
                            _ => {}
                        }
                    } else if self.follow(socket, "link").is_some() {
                        scene.warnings.push(format!(
                            "material {}: approximated procedural {role} with its socket default",
                            m.name
                        ));
                    }
                }
                if scalar_maps.iter().any(Option::is_some) {
                    m.textures.metallic_roughness =
                        Some(pack_scalars(scene, &m.name, scalar_maps)?);
                    if scalar_maps[0].is_some() {
                        m.pbr.specular_roughness = 1.;
                    }
                    if scalar_maps[1].is_some() {
                        m.pbr.base_metalness = 1.;
                    }
                }
            } else if !nodes.is_empty() {
                scene.warnings.push(format!(
                    "material {} has no Principled surface; used viewport properties",
                    m.name
                ));
            }
            m.pbr.recompute_flags();
            let idx = scene.materials.len() as u32;
            scene.materials.push(m);
            slots.insert(mat.old_ptr, idx);
        }
        Ok(slots)
    }
    fn vector(&self, b: &BBlock<'a>, key: &str, default: Vec3) -> Vec3 {
        let data = self.value(b, key);
        if data.len() < 12 {
            return default;
        }
        Vec3::new(
            float(data, 0).unwrap(),
            float(data, 4).unwrap(),
            float(data, 8).unwrap(),
        )
    }
    fn matrix(&self, b: &BBlock<'a>, key: &str) -> Option<Mat4> {
        let values = self.value(b, key);
        if values.len() != 64 {
            return None;
        }
        let cols = std::array::from_fn(|c| {
            std::array::from_fn(|r| float(values, 4 * (c * 4 + r)).unwrap())
        });
        (cols[3][3].abs() > 0.5).then_some(Mat4 { cols })
    }
    fn rotation(&self, b: &BBlock<'a>, mode: i16, delta: bool) -> Mat4 {
        if mode == 0 {
            let q = self.value(b, if delta { "dquat" } else { "quat" });
            return Mat4::from_quat([4, 8, 12, 0].map(|i| float(q, i).unwrap_or(0.)));
        }
        if mode < 0 {
            let axis = self
                .vector(b, if delta { "drotAxis" } else { "rotAxis" }, Vec3::Y)
                .normalize();
            let angle = float(
                self.value(b, if delta { "drotAngle" } else { "rotAngle" }),
                0,
            )
            .unwrap_or(0.);
            let (s, c) = (angle * 0.5).sin_cos();
            return Mat4::from_quat([axis.x * s, axis.y * s, axis.z * s, c]);
        }
        let r = self.vector(b, if delta { "drot" } else { "rot" }, Vec3::ZERO);
        let axes = [
            Mat4::from_rotation_x(r.x),
            Mat4::from_rotation_y(r.y),
            Mat4::from_rotation_z(r.z),
        ];
        let order = match mode {
            2 => [0, 2, 1],
            3 => [1, 0, 2],
            4 => [1, 2, 0],
            5 => [2, 0, 1],
            6 => [2, 1, 0],
            _ => [0, 1, 2],
        };
        axes[order[2]] * axes[order[1]] * axes[order[0]]
    }
    pub fn world(
        &self,
        b: &BBlock<'a>,
        depth: usize,
        warnings: &mut Vec<String>,
    ) -> Result<Mat4, String> {
        if depth > 256 {
            return Err("cycle or excessive depth in Blender object hierarchy".into());
        }
        let mode = i16::from_le_bytes(
            self.value(b, "rotmode")
                .get(..2)
                .and_then(|a| a.try_into().ok())
                .unwrap_or([1, 0]),
        );
        let loc = self.vector(b, "loc", Vec3::ZERO) + self.vector(b, "dloc", Vec3::ZERO);
        let scale =
            self.vector(b, "size", Vec3::splat(1.)) * self.vector(b, "dscale", Vec3::splat(1.));
        let local = Mat4::from_translation(loc)
            * self.rotation(b, mode, true)
            * self.rotation(b, mode, false)
            * Mat4::from_scale(scale);
        if self.follow(b, "constraints").is_some() {
            warnings.push(format!(
                "object {}: preview uses stored transform without constraint evaluation",
                self.name(b)
            ));
        }
        let Some(parent) = self.follow(b, "parent") else {
            return Ok(local);
        };
        let mut parent_world = self.world(parent, depth + 1, warnings)?;
        let partype = i16::from_le_bytes(
            self.value(b, "partype")
                .get(..2)
                .and_then(|a| a.try_into().ok())
                .unwrap_or([0; 2]),
        ) & 15;
        if partype == 7 {
            let name = string(self.value(b, "parsubstr"));
            let channel = self.follow(parent, "pose").and_then(|pose| {
                self.list(pose, "chanbase")
                    .into_iter()
                    .find(|b| string(self.value(b, "name")) == name)
            });
            if let Some((channel, mut bone_matrix)) =
                channel.and_then(|c| self.matrix(c, "pose_mat").map(|m| (c, m)))
            {
                let head = self.vector(channel, "pose_head", Vec3::ZERO);
                let tail = self.vector(channel, "pose_tail", head);
                let offset = tail - head;
                bone_matrix.cols[3][0] += offset.x;
                bone_matrix.cols[3][1] += offset.y;
                bone_matrix.cols[3][2] += offset.z;
                parent_world = parent_world * bone_matrix;
            } else {
                warnings.push(format!(
                    "object {}: saved bone-parent pose unavailable",
                    self.name(b)
                ));
            }
        } else if partype != 0 && partype != 4 {
            warnings.push(format!(
                "object {}: approximated non-object parent type {partype}",
                self.name(b)
            ));
        }
        Ok(parent_world * self.matrix(b, "parentinv").unwrap_or(Mat4::IDENTITY) * local)
    }
    pub fn mesh(
        &self,
        b: &BBlock<'a>,
        name: &str,
        slots: &HashMap<u64, u32>,
    ) -> Result<Option<Mesh>, String> {
        let Some(storage) = self.kinds.get("AttributeStorage") else {
            return Ok(None);
        };
        let st = self.value(b, "attribute_storage");
        let Some(attrs) = self
            .field(*storage, st, "dna_attributes")
            .and_then(|s| self.link(b, s))
        else {
            return Ok(None);
        };
        if attrs.nr == 0 {
            return Ok(None);
        }
        let mut layers = HashMap::new();
        let mut uv = None;
        for field in attrs
            .data
            .chunks_exact((attrs.data.len() / attrs.nr as usize).max(1))
        {
            let Some(label) = self
                .field(attrs.sdna_nr, field, "name")
                .and_then(|n| self.link(attrs, n))
            else {
                continue;
            };
            let label = string(label.data);
            let Some(array) = self
                .field(attrs.sdna_nr, field, "data")
                .and_then(|p| self.link(attrs, p))
            else {
                continue;
            };
            let Some(data) = self.follow(array, "data") else {
                continue;
            };
            let single = self.dna.structs[array.sdna_nr as usize].name == "AttributeSingle"
                || self.value(array, "is_single").first() == Some(&1);
            let ty = self
                .field(attrs.sdna_nr, field, "data_type")
                .and_then(|s| s.first());
            let domain = self
                .field(attrs.sdna_nr, field, "domain")
                .and_then(|s| s.first());
            if ty == Some(&6) && domain == Some(&3) && uv.is_none() {
                uv = Some((data.data, single));
            }
            layers.insert(label, (data.data, single));
        }
        let Some(&(pos, _)) = layers.get("position") else {
            return Ok(None);
        };
        let Some(&(corners, _)) = layers.get(".corner_vert") else {
            return Ok(None);
        };
        let Some(offsets) = self
            .follow(b, "poly_offset_indices")
            .or_else(|| self.follow(b, "face_offset_indices"))
        else {
            return Ok(None);
        };
        let nfaces = word(self.value(b, "totpoly"), 0).unwrap_or(0).max(0) as usize;
        let mut mesh = Mesh {
            name: name.into(),
            ..Mesh::default()
        };
        let count = word(self.value(b, "totloop"), 0).unwrap_or(0).max(0) as usize;
        for i in 0..count {
            let v = word(corners, i * 4)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or("bad Blender corner index")?;
            let p = pos
                .get(v * 12..v * 12 + 12)
                .ok_or("bad Blender position index")?;
            mesh.positions.push(Vec3::new(
                float(p, 0).unwrap(),
                float(p, 4).unwrap(),
                float(p, 8).unwrap(),
            ));
            if let Some((uvs, single)) = uv {
                let off = if single { 0 } else { i * 8 };
                mesh.uvs.push(Vec2::new(
                    float(uvs, off).unwrap_or(0.),
                    float(uvs, off + 4).unwrap_or(0.),
                ));
            }
        }
        let mats = self.follow(b, "mat").map(|v| v.data).unwrap_or_default();
        for i in 0..nfaces {
            let first = word(offsets.data, i * 4).ok_or("missing Blender face offset")?;
            let end = word(offsets.data, (i + 1) * 4).unwrap_or(count as i32);
            if first < 0 || end < first || end as usize > count {
                return Err("invalid Blender face loop range".into());
            }
            let index = layers
                .get("material_index")
                .and_then(|(v, s)| word(v, if *s { 0 } else { i * 4 }))
                .unwrap_or(0)
                .max(0) as usize;
            let material = mats
                .get(index * self.ptr_size..)
                .and_then(|p| self.addr(p))
                .and_then(|k| slots.get(&k))
                .copied()
                .unwrap_or(0);
            for c in first + 1..end - 1 {
                mesh.indices.push([first as u32, c as u32, c as u32 + 1]);
                mesh.tri_materials.push(material);
            }
        }
        Ok((!mesh.indices.is_empty()).then_some(mesh))
    }
}

fn pack_scalars(
    scene: &mut Scene,
    name: &str,
    maps: [Option<(u32, Option<usize>)>; 2],
) -> Result<u32, String> {
    let dims = maps
        .iter()
        .flatten()
        .map(|(i, _)| &scene.textures[*i as usize])
        .fold((1, 1), |(w, h), t| (w.max(t.width), h.max(t.height)));
    if u64::from(dims.0) * u64::from(dims.1) > 64 * 1024 * 1024 {
        return Err("material texture exceeds 64 million pixels".into());
    }
    let mut pixels = vec![255; dims.0 as usize * dims.1 as usize * 4];
    for (component, map) in maps.iter().enumerate() {
        let Some((idx, channel)) = map else { continue };
        let t = &scene.textures[*idx as usize];
        for y in 0..dims.1 {
            for x in 0..dims.0 {
                let sx = u64::from(x) * u64::from(t.width) / u64::from(dims.0);
                let sy = u64::from(y) * u64::from(t.height) / u64::from(dims.1);
                let p = &t.rgba8[(sy * t.width as u64 + sx) as usize * 4..];
                let value = channel.map_or_else(
                    || {
                        (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32).round()
                            as u8
                    },
                    |i| p[i],
                );
                pixels[((y * dims.0 + x) * 4) as usize + component + 1] = value;
            }
        }
    }
    Ok(scene.add_texture(Texture2D::from_rgba8(
        format!("{name}_metallic_roughness"),
        dims.0,
        dims.1,
        pixels,
        false,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reused_data_addresses_are_resolved_per_id_block() {
        let pointer = 420u64.to_le_bytes();
        let block = |code, old_ptr, data| BBlock {
            code,
            sdna_nr: 0,
            old_ptr,
            nr: 1,
            data,
        };
        let blocks = [
            block(*b"ME\0\0", 1, b"mesh 1"),
            block(*b"DATA", 420, b"positions 1"),
            block(*b"ME\0\0", 2, b"mesh 2"),
            block(*b"DATA", 420, b"positions 2"),
        ];
        let dna = SdnaCatalog {
            structs: Vec::new(),
        };
        let file = FileData::new(&dna, &blocks, 8);
        assert_eq!(
            file.link(&blocks[0], &pointer).unwrap().data,
            b"positions 1"
        );
        assert_eq!(
            file.link(&blocks[2], &pointer).unwrap().data,
            b"positions 2"
        );
    }
}
