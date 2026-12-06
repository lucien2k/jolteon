use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use std::collections::BTreeSet;
use std::path::Path;

fn fields(line: &str) -> (&str, &str) {
    let content = line.split('#').next().unwrap_or("").trim();
    content
        .split_once(char::is_whitespace)
        .map_or((content, ""), |(k, v)| (k, v.trim()))
}

pub(super) fn read(
    asset: &mut Asset,
    obj: &[u8],
    dir: &ResourceDir,
    warnings: &mut Vec<Value>,
) -> Result<()> {
    let mut loaded = BTreeSet::new();
    let mut defined = BTreeSet::new();
    for line in std::str::from_utf8(obj).map_err(|e| e.to_string())?.lines() {
        let ("mtllib", library) = fields(line) else {
            continue;
        };
        // A single existing path may contain spaces. The OBJ grammar also allows several libraries.
        let libraries: Vec<_> = if dir.size(library).is_ok() {
            vec![library]
        } else {
            library.split_whitespace().collect()
        };
        for file in libraries {
            if !loaded.insert(file) {
                continue;
            }
            let bytes = match dir.read(file) {
                Ok(bytes) => bytes,
                Err(e) => {
                    warnings.push(json!({"code":"unreadable_obj_material_library","library":file,"detail":e.to_string()}));
                    continue;
                }
            };
            let text = std::str::from_utf8(&bytes).map_err(|e| format!("MTL {file}: {e}"))?;
            let mut slot = None;
            let mut opacity = BTreeMap::new();
            let mut approximations = BTreeSet::new();
            for line in text.lines() {
                let (key, value) = fields(line);
                if key == "newmtl" {
                    slot = asset.materials.iter().position(|m| m.name == value);
                    if let Some(i) = slot {
                        defined.insert(i);
                    }
                    continue;
                }
                let Some(i) = slot else { continue };
                let mat = &mut asset.materials[i];
                let number = || {
                    value
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite())
                        .ok_or_else(|| format!("invalid MTL {key} on {}", mat.name))
                };
                match key {
                    "Kd" | "Ke" => {
                        let xyz: Vec<f32> = value
                            .split_whitespace()
                            .map(str::parse)
                            .collect::<std::result::Result<_, _>>()
                            .map_err(|_| format!("invalid MTL {key}"))?;
                        let rgb: [f32; 3] = xyz
                            .try_into()
                            .map_err(|_| format!("MTL {key} requires RGB"))?;
                        if key == "Kd" {
                            mat.color[..3].copy_from_slice(&rgb);
                        } else {
                            mat.emissive = rgb;
                        }
                    }
                    "d" => mat.color[3] = number()?.clamp(0., 1.),
                    "Tr" => mat.color[3] = (1. - number()?).clamp(0., 1.),
                    "Pm" => mat.metallic = number()?.clamp(0., 1.),
                    "Pr" => mat.roughness = number()?.clamp(0., 1.),
                    "Ns" => {
                        mat.roughness = (2. / (number()?.max(0.) + 2.)).sqrt();
                        approximations.insert((i, key));
                    }
                    "Ka" | "Ks" | "illum" => {
                        approximations.insert((i, key));
                    }
                    "map_Kd" | "map_Ke" | "norm" | "map_d" if !value.starts_with('-') => {
                        let path = Path::new(file)
                            .parent()
                            .unwrap_or(Path::new(""))
                            .join(value);
                        let path = path.to_string_lossy().into_owned();
                        if key == "map_d" {
                            opacity.insert(i, path);
                            continue;
                        }
                        let role = match key {
                            "map_Kd" => "color",
                            "map_Ke" => "emissive",
                            _ => "normal",
                        };
                        if !asset.images.contains_key(&path) {
                            match dir.read(&path) {
                                Ok(bytes)=>{asset.images.insert(path.clone(),STANDARD.encode(bytes));}
                                Err(e)=>warnings.push(json!({"code":"unreadable_texture","slot":mat.name,"texture":path,"detail":e.to_string()})),
                            }
                        }
                        mat.textures
                            .insert(role.into(), Binding { path, channel: 0 });
                    }
                    "" => {}
                    _ => {
                        approximations.insert((i, key));
                    }
                }
            }
            for (i, path) in opacity {
                let mat = &mut asset.materials[i];
                if mat.textures.get("color").is_some_and(|b| b.path == path) {
                    mat.masked = true;
                } else {
                    warnings.push(json!({"code":"unsupported_obj_opacity_map","slot":mat.name,"texture":path}));
                }
            }
            for (i, key) in approximations {
                warnings.push(json!({"code":"approximated_obj_material_property","slot":asset.materials[i].name,"property":key}));
            }
        }
    }
    for (i, m) in asset.materials.iter().enumerate() {
        if !defined.contains(&i) && m.name != "Default" {
            warnings.push(json!({"code":"undefined_obj_material","slot":m.name}));
        }
        if !m.masked && m.color[3] < 1.0 {
            warnings.push(json!({"code":"approximated_obj_fractional_opacity","slot":m.name,"opacity":m.color[3]}));
        }
    }
    Ok(())
}
