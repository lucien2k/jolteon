use crate::{glb, model::*};
use jolteon_io::ResourceDir;
use jolteon_ir::{Light, RenderConfig, Scene, Vec3};
use serde_json::Value;

pub(super) fn studio_lights(scene: &mut Scene) {
    scene.lights.push(Light::sun(
        "Key",
        Vec3::new(-0.4, -0.6, 1.),
        Vec3::ONE,
        4.,
        5.,
    ));
    scene.lights.push(Light::sun(
        "Fill",
        Vec3::new(0.6, 0.5, 0.4),
        Vec3::ONE,
        1.5,
        10.,
    ));
}

pub fn sheet(
    a: &Asset,
    dir: &ResourceDir,
    lod: u8,
    hulls: bool,
    warnings: &mut Vec<Value>,
) -> Result<Vec<u8>> {
    let bytes = glb::export(a, dir, warnings)?;
    let mut scene = Scene::default();
    jolteon_cpu::loaders::load_glb(&mut scene, &bytes, "asset")?;
    if !scene
        .objects
        .iter()
        .any(|o| !o.is_collision_hull && o.lod_level == lod)
    {
        return Err(format!("missing LOD {lod}"));
    }
    studio_lights(&mut scene);
    // Every LOD and hull overlay uses the base mesh's framing and fixed exposure.
    let bounds = scene.hero_bounds(false, 0);
    let size = 384;
    let cfg = RenderConfig {
        width: size,
        height: size,
        lod_level: lod,
        include_collision_hulls: false,
        auto_exposure: false,
        ..Default::default()
    };
    let mut views = vec![];
    for (az, el) in [(35., 24.), (0., 8.), (90., 8.), (0., 82.)] {
        scene.camera.frame_aabb(bounds, 0.90, az, el, 1.);
        let mut pixels = jolteon_cpu::render_scene(&scene, &cfg).rgba8;
        if hulls {
            for mesh in a
                .meshes
                .iter()
                .filter(|m| jolteon_cpu::loaders::is_collision_hull_name(&m.name))
            {
                let screen = |v: usize| {
                    let p = mesh.positions[v] - a.pivot;
                    scene
                        .camera
                        .project_point(Vec3::new(p.x, -p.z, p.y), 1.)
                        .map(|(u, v, _)| glam::Vec2::new(u, v) * size as f32)
                };
                for [i, j] in mesh.edges().keys().copied() {
                    let (Some(a), Some(b)) = (screen(i), screen(j)) else {
                        continue;
                    };
                    let count = (b - a)
                        .abs()
                        .max_element()
                        .ceil()
                        .clamp(1., size as f32 * 2.) as usize;
                    for k in 0..=count {
                        let p = a.lerp(b, k as f32 / count as f32).round();
                        if p.min_element() >= 0. && p.max_element() < size as f32 {
                            let i = 4 * (p.y as usize * size as usize + p.x as usize);
                            pixels[i..i + 4].copy_from_slice(&[255, 185, 55, 255]);
                        }
                    }
                }
            }
        }
        views.push(pixels);
    }
    Ok(jolteon_cpu::encode::compose_contact_sheet(
        &views, size, size, 2, 2,
    ))
}
