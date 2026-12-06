//! Render a material-lit inventory icon from the item's visible base geometry.
use crate::{folder, glb, model::Result, review::studio_lights, source};
use jolteon_cpu::{encode::encode_png_rgba, loaders};
use jolteon_io::Dir;
use jolteon_ir::{Aabb, Camera, CameraProjection, RenderConfig, Scene, Vec3};
use serde_json::Value;
use std::path::Path;

pub(super) struct Options<'a> {
    pub view: &'a str,
    pub size: u32,
    pub azimuth: f32,
    pub elevation: f32,
    pub roll: f32,
}

impl<'a> Options<'a> {
    pub fn parse(args: &[&'a str]) -> Result<Self> {
        let (mut azimuth, mut elevation, mut roll) = (None, None, None);
        let mut positional = Vec::new();
        let mut args = args.iter().copied();
        while let Some(arg) = args.next() {
            let angle = match arg {
                "--az" => &mut azimuth,
                "--el" => &mut elevation,
                "--roll" => &mut roll,
                _ if arg.starts_with("--") => return Err(format!("unknown icon option '{arg}'")),
                _ => {
                    positional.push(arg);
                    continue;
                }
            };
            if angle.is_some() {
                return Err(format!("duplicate icon option '{arg}'"));
            }
            let degrees = args
                .next()
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("{arg} requires a finite angle in degrees"))?;
            *angle = Some(degrees);
        }

        let (view, size) = match positional.as_slice() {
            [] => ("three-quarter", 256),
            [size] => ("three-quarter", crate::number(size)?),
            [view, size] => (*view, crate::number(size)?),
            _ => return Err("expected an optional icon view and size".into()),
        };
        if !(16..=2048).contains(&size) {
            return Err("icon size must be between 16 and 2048 pixels".into());
        }
        let (preset_az, preset_el) = match view {
            "three-quarter" => (35., 16.),
            "front" => (0., 0.),
            "side" => (90., 0.),
            "back" => (180., 0.),
            "top" => (0., 90.),
            _ => return Err(format!("unknown icon view '{view}'")),
        };
        let elevation = elevation.unwrap_or(preset_el);
        if !(-90.0..=90.0).contains(&elevation) {
            return Err("--el must be between -90 and 90 degrees".into());
        }
        Ok(Self {
            view,
            size,
            azimuth: azimuth.unwrap_or(preset_az) % 360.,
            elevation,
            roll: roll.unwrap_or(0.) % 360.,
        })
    }
}

pub(super) fn render(
    input: &Dir,
    src: &str,
    options: &Options<'_>,
    weights: &crate::attributes::Weights,
    warnings: &mut Vec<Value>,
) -> Result<Vec<u8>> {
    let size = options.size;
    let path = Path::new(src);
    let mut scene = Scene::default();
    match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "glb" | "gltf" => {
            let bytes=crate::read(input,src)?;
            let data=gltf::Gltf::from_slice_without_validation(&bytes).map_err(|e|e.to_string())?;
            let needs_evaluation=!weights.is_empty()
                || data.meshes().flat_map(|m|m.primitives()).any(|p|p.attributes().any(|(s,_)|matches!(s,gltf::mesh::Semantic::Weights(n) if n>0)))
                || data.accessors().any(|a|a.sparse().is_some())
                || data.nodes().any(|n|n.weights().or_else(||n.mesh().and_then(|m|m.weights())).is_some_and(|w|w.iter().any(|&v|v!=0.)))
                || data.extensions_used().any(|e|matches!(e,"KHR_texture_transform"|"KHR_materials_emissive_strength"));
            if !needs_evaluation {
                loaders::load_in_dir(&mut scene,input,path,"item")?;
            } else {
                let dir=folder(input,src)?;
                let model=crate::import::import(&bytes,&dir,"item",warnings)?;
                let bytes=glb::export(&crate::attributes::evaluated(model,weights)?,&dir,warnings)?;
                loaders::load_glb(&mut scene,&bytes,"item")?;
            }
        }
        _ => {
            let bytes = glb::export(&crate::attributes::evaluated(source(input, src)?,weights)?, &folder(input, src)?, warnings)?;
            loaders::load_glb(&mut scene, &bytes, "item")?;
        }
    }
    warnings.extend(scene.warnings.drain(..).map(Value::String));
    scene.camera = Camera::default();
    frame_item(&mut scene, options)?;
    scene.lights.clear();
    studio_lights(&mut scene);
    let cfg = RenderConfig {
        width: size * 2,
        height: size * 2,
        transparent_bg: true,
        bloom_strength: 0.,
        ..Default::default()
    };
    let rendered = jolteon_cpu::render_scene(&scene, &cfg);
    let pixels = resolve_icon(&rendered.rgba8, size as usize);
    if !pixels.chunks_exact(4).any(|p| p[3] != 0) {
        return Err("item has no visible pixels in the selected view".into());
    }
    Ok(encode_png_rgba(size, size, &pixels))
}

fn frame_item(scene: &mut Scene, options: &Options<'_>) -> Result<()> {
    let bounds = scene.hero_bounds(false, 0);
    scene
        .camera
        .frame_aabb(bounds, 0.9, options.azimuth, options.elevation, 1.);
    let (mut right, mut up, forward) = scene.camera.basis();
    // Keep the chosen heading at the poles, where world-up cannot define the horizon.
    if forward.z.abs() > 0.999 {
        let (sin, cos) = options.azimuth.to_radians().sin_cos();
        right = Vec3::new(cos, sin, 0.);
        up = right.cross(forward).normalize();
        scene.camera.up = up;
    }
    if options.roll != 0. {
        let (sin, cos) = options.roll.to_radians().sin_cos();
        scene.camera.up = up * cos - right * sin;
    }
    let (right, up, forward) = scene.camera.basis();
    let mut projected = Aabb::EMPTY;
    for object in scene
        .objects
        .iter()
        .filter(|o| o.visible && !o.is_collision_hull && o.lod_level == 0)
    {
        let mesh = &scene.meshes[object.mesh_idx];
        for &index in mesh.indices.iter().flatten() {
            let p = object
                .transform
                .transform_point(mesh.positions[index as usize])
                - scene.camera.target;
            projected.grow_point(Vec3::new(p.dot(right), p.dot(up), p.dot(forward)));
        }
    }
    let extent = projected.extent();
    let span = extent.x.max(extent.y);
    if !projected.is_valid() || !span.is_finite() || span <= 0. {
        return Err("item has no visible base geometry in the selected view".into());
    }
    let center = projected.center();
    let offset = right * center.x + up * center.y;
    scene.camera.pos += offset;
    scene.camera.target += offset;
    let distance = scene.camera.focus_distance;
    scene.camera.z_near = distance * 0.01;
    scene.camera.z_far = distance + projected.max.z + 1.;
    scene.camera.projection = CameraProjection::Orthographic {
        ortho_scale: span / 0.875,
    };
    Ok(())
}

// Average four coverage samples in premultiplied form, then store straight-alpha PNG pixels.
fn resolve_icon(rendered: &[u8], size: usize) -> Vec<u8> {
    let stride = size * 2 * 4;
    let mut pixels = Vec::with_capacity(size * size * 4);
    for rows in rendered.chunks_exact(stride * 2) {
        let (top, bottom) = rows.split_at(stride);
        for (a, b) in top.chunks_exact(8).zip(bottom.chunks_exact(8)) {
            let mut rgb = [0u32; 3];
            let mut alpha = 0;
            for p in a.chunks_exact(4).chain(b.chunks_exact(4)) {
                let weight = u32::from(p[3]);
                for c in 0..3 {
                    rgb[c] += u32::from(p[c]) * weight;
                }
                alpha += weight;
            }
            pixels.extend(rgb.map(|sum| ((sum + alpha / 2) / alpha.max(1)) as u8));
            pixels.push(((alpha + 2) / 4) as u8);
        }
    }
    pixels
}
