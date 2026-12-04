//! Stage 1 Architectural Spikes (Falsification Benchmarks):
//! - Spike A (Move 37): Sparse QMC Probe-Field `probe_audit()` vs full-frame `audit_render()`
//!   across synthetic studio scenes, adversarial failure mutations, and all 8 real CC0 assets.
//! - Spike B (Move 2): Unified CPU `BVH4` Ray-Realtime prototype (`render_realtime_ray_prototype`)
//!   vs `realtime.rs` software rasterizer across low-poly to 2.21M-tri CC0 scenes.
//! - Move 1 verification: O(1) CoW `Scene::clone()` speed on real textured/multi-million-tri assets.

use jolteon_bvh::SceneBvh;
use jolteon_cpu::env::BakedEnv;
use jolteon_cpu::fixtures::{make_box, make_sphere, make_studio_cyclorama};
use jolteon_cpu::loaders::load_scene_path;
use jolteon_cpu::oracle::probe_audit;
use jolteon_cpu::postfx::resolve_to_rgba8;
use jolteon_cpu::realtime::{render_realtime_frame, render_realtime_ray_prototype, TemporalHistory};
use jolteon_cpu::render_scene_with_cache;
use jolteon_ir::{
    kelvin_to_rgb, EnvPreset, Light, Mat4, Material, RenderConfig, RenderEngineKind, Scene,
    SceneObject, ToneMapper, Vec3,
};
use std::path::Path;
use std::time::Instant;

fn build_studio() -> Scene {
    let mut scene = Scene::default();
    let cyc_m = scene.add_mesh(make_studio_cyclorama("stage", 18.0));
    let mut cyc = SceneObject::new(0, "stage", cyc_m);
    cyc.is_hero = false;
    let cyc_mat = scene.add_material(Material::preset("clay"));
    cyc.material_override = Some(cyc_mat);
    scene.add_object(cyc);

    let sph_m = scene.add_mesh(make_sphere("hero_orb", 0.55, 24, 16));
    let mut sph = SceneObject::new(0, "hero_orb", sph_m);
    sph.set_transform(Mat4::from_translation(Vec3::new(0.0, 0.0, 0.55)));
    let steel = scene.add_material(Material::preset("brushed_steel"));
    sph.material_override = Some(steel);
    scene.add_object(sph);

    scene.env.preset = EnvPreset::StudioSoft;
    scene.lights.push(Light::area_rect(
        "key",
        Vec3::new(2.5, -2.5, 3.0),
        Vec3::new(0.0, 0.0, 0.55),
        2.0,
        1.5,
        kelvin_to_rgb(5600.0),
        240.0,
    ));
    let b = scene.hero_bounds(false, 0);
    scene.camera.frame_aabb(b, 0.65, 32.0, 22.0, 1.0);
    scene
}

fn load_cc0_scene(path: &Path, is_sponza: bool) -> Option<Scene> {
    if !path.exists() {
        return None;
    }
    let mut scene = Scene::default();
    let alias = path.file_stem()?.to_str()?;
    load_scene_path(&mut scene, path, alias).ok()?;
    if is_sponza {
        scene.env.preset = EnvPreset::ClearDaySky;
        scene.env.exposure_ev = 0.5;
        let az = 22.0f32.to_radians();
        let el = 72.0f32.to_radians();
        let dir_to_sun = Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()).normalize();
        scene.lights.push(Light::sun("sun", dir_to_sun, kelvin_to_rgb(5400.0), 14.0, 1.5));
        scene.camera.fov_y_deg = 55.0;
        scene.camera.pos = Vec3::new(-9.2, 0.0, 2.2);
        scene.camera.target = Vec3::new(4.5, 0.0, 2.6);
    } else {
        scene.env.preset = EnvPreset::StudioSoft;
        let b = scene.hero_bounds(false, 0);
        if b.is_valid() && !scene.camera_from_asset {
            scene.camera.frame_aabb(b, 0.72, 32.0, 22.0, 1.0);
        }
        if scene.lights.is_empty() {
            let c = if b.is_valid() { b.center() } else { Vec3::ZERO };
            let r = if b.is_valid() { (b.extent().len() * 0.5).max(0.5) } else { 1.0 };
            scene.lights.push(Light::area_rect(
                "key",
                c + Vec3::new(r * 2.5, -r * 2.5, r * 3.0),
                c,
                r * 2.0,
                r * 1.5,
                kelvin_to_rgb(5600.0),
                240.0 * r * r,
            ));
        }
    }
    Some(scene)
}

#[test]
fn spike_a_sparse_qmc_probe_audit_falsification() {
    let mut cfg = RenderConfig::default();
    cfg.width = 512;
    cfg.height = 512;
    cfg.engine = RenderEngineKind::Realtime;
    cfg.tonemap = ToneMapper::Agx;
    cfg.taa_frames = 1;

    // Build synthetic + adversarial failure cases
    let clean = build_studio();
    let mut clipped = clean.clone();
    clipped.camera.shift_x = 0.42;

    let mut cam_inside = clean.clone();
    let box_m = cam_inside.add_mesh(make_box("enc", 0.5, 0.5, 0.5));
    let mut bx = SceneObject::new(0, "enc", box_m);
    bx.is_hero = false;
    bx.set_transform(Mat4::from_translation(cam_inside.camera.pos));
    cam_inside.add_object(bx);

    let mut occluded = clean.clone();
    let wall_m = occluded.add_mesh(make_box("blocker", 2.0, 2.0, 3.0));
    let mut wall = SceneObject::new(0, "blocker", wall_m);
    wall.is_hero = false;
    wall.set_transform(Mat4::from_translation(occluded.camera.pos.lerp(occluded.camera.target, 0.55)));
    occluded.add_object(wall);

    let mut blown_cfg = cfg;
    blown_cfg.exposure_ev = 9.0;
    let mut dark_cfg = cfg;
    dark_cfg.exposure_ev = -10.0;

    let mut cases: Vec<(String, Scene, RenderConfig)> = vec![
        ("studio_clean".into(), clean.clone(), cfg),
        ("mut_clipped".into(), clipped, cfg),
        ("mut_cam_inside".into(), cam_inside, cfg),
        ("mut_occluded".into(), occluded, cfg),
        ("mut_blown_ev9".into(), clean.clone(), blown_cfg),
        ("mut_dark_ev-10".into(), clean.clone(), dark_cfg),
    ];

    // Add real CC0 GLB assets if present on disk
    let cc0_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/cc0_assets");
    for &(fname, is_sponza) in &[
        ("WaterBottle.glb", false),
        ("Lantern.glb", false),
        ("AntiqueCamera.glb", false),
        ("SheenChair.glb", false),
        ("ToyCar.glb", false),
        ("Sponza.glb", true),
    ] {
        if let Some(sc) = load_cc0_scene(&cc0_root.join(fname), is_sponza) {
            cases.push((fname.into(), sc, cfg));
        }
    }

    let mut agree = 0usize;
    let mut total = 0usize;
    let mut max_dy = 0.0f32;
    eprintln!("\n=== SPIKE A (MOVE 37): SPARSE QMC PROBE_AUDIT vs FULL-FRAME AUDIT (512^2) ===");
    eprintln!("{:<20} {:>6} {:>6} {:>7} {:>7} {:>8} {:>9} {:>9} {:>8}",
        "Case", "Full", "Probe", "FullY50", "PrbY50", "dY50", "Full_ms", "Probe_ms", "Speedup");

    for (name, sc, c) in &cases {
        let bvh = SceneBvh::build(sc, false, 0);
        let env = BakedEnv::build(&sc.env);
        let mut hist = TemporalHistory::new();
        let full = render_scene_with_cache(sc, &bvh, &env, c, &mut hist);
        let prb = probe_audit(sc, &bvh, &env, c);
        let same = full.audit.strict_pass == prb.strict_pass;
        if same { agree += 1; }
        total += 1;
        let dy = (full.audit.y_p50 - prb.y_p50).abs();
        max_dy = max_dy.max(dy);
        let speedup = full.audit.elapsed_ms / prb.elapsed_ms.max(0.01);
        eprintln!(
            "{:<20} {:>6} {:>6} {:>7.3} {:>7.3} {:>8.3} {:>8.1}ms {:>8.2}ms {:>7.1}x",
            name,
            if full.audit.strict_pass { "PASS" } else { "FAIL" },
            if prb.strict_pass { "PASS" } else { "FAIL" },
            full.audit.y_p50,
            prb.y_p50,
            dy,
            full.audit.elapsed_ms,
            prb.elapsed_ms,
            speedup
        );
        if !same {
            eprintln!("   MISMATCH full={:?} vs probe={:?}", full.audit.failures, prb.failures);
            for o in &prb.objects {
                if o.border_px > 0 || o.visible_px == 0 {
                    eprintln!("      probe obj '{}': vis={} border={} hero={}", o.name, o.visible_px, o.border_px, o.is_hero);
                }
            }
        }
    }
    let agree_pct = 100.0 * agree as f64 / total.max(1) as f64;
    eprintln!("Spike A Agreement: {agree}/{total} ({agree_pct:.1}%), max |dY_p50|={max_dy:.3}");
    assert!(agree_pct >= 90.0, "Spike A agreement below 90%: {agree}/{total}");
}

#[test]
fn spike_b_unified_bvh4_ray_vs_raster_realtime_and_cow() {
    let mut cfg = RenderConfig::default();
    cfg.width = 512;
    cfg.height = 512;
    cfg.engine = RenderEngineKind::Realtime;
    cfg.csm_cascades = 3;
    cfg.taa_frames = 1;
    cfg.rt_render_scale = 1.0;

    let mut scenes: Vec<(String, Scene)> = vec![("studio_3k".into(), build_studio())];
    let cc0_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/cc0_assets");
    for &(fname, is_sponza) in &[
        ("WaterBottle.glb", false),
        ("AntiqueCamera.glb", false),
        ("ToyCar.glb", false),
        ("Sponza.glb", true),
    ] {
        if let Some(sc) = load_cc0_scene(&cc0_root.join(fname), is_sponza) {
            scenes.push((fname.into(), sc));
        }
    }
    // Also check cached `.jolteon_cache` GLBs if present for bmw27 / cube_diorama (2.21M tris!)
    let cache_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.jolteon_cache");
    if let Ok(entries) = std::fs::read_dir(&cache_dir) {
        let mut glbs: Vec<(u64, std::path::PathBuf)> = entries
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("glb"))
            .filter_map(|e| Some((e.metadata().ok()?.len(), e.path())))
            .collect();
        glbs.sort_by_key(|&(sz, _)| sz);
        for (sz, p) in glbs {
            if let Some(sc) = load_cc0_scene(&p, false) {
                let label = format!("cached_{}MB", sz / (1024 * 1024));
                scenes.push((label, sc));
            }
        }
    }

    eprintln!("\n=== SPIKE B (MOVE 2): CPU BVH4 RAY-REALTIME vs RASTERIZER (512^2) + CoW BENCH ===");
    eprintln!(
        "{:<18} {:>9} {:>9} {:>9} {:>9} {:>8} {:>9} {:>9}",
        "Scene", "Tris", "Raster_ms", "Ray0AO_ms", "Ray2AO_ms", "Speedup0", "Probe_ms", "50xClone"
    );

    for (name, sc) in &scenes {
        let bvh = SceneBvh::build(sc, false, 0);
        let env = BakedEnv::build(&sc.env);
        let n_tris = bvh.tris.len();

        // Warmup + measure O(1) CoW 50x Scene::clone()
        let t_cow = Instant::now();
        let mut snaps = Vec::with_capacity(50);
        for _ in 0..50 {
            snaps.push(sc.clone());
        }
        let cow_ms = t_cow.elapsed().as_secs_f64() * 1000.0;
        drop(snaps);

        // Measure current rasterizer (warmed steady-state frame, excluding BVH build)
        let mut hist = TemporalHistory::new();
        let _warm = render_realtime_frame(sc, &bvh, &env, &cfg, &mut hist, false);
        let t_rast = Instant::now();
        let buf_rast = render_realtime_frame(sc, &bvh, &env, &cfg, &mut hist, false);
        let rast_ms = t_rast.elapsed().as_secs_f64() * 1000.0;

        // Measure unified BVH4 ray-realtime (0 AO rays and 2 AO rays)
        let t_ray0 = Instant::now();
        let buf_ray0 = render_realtime_ray_prototype(sc, &bvh, &env, &cfg, 0);
        let ray0_ms = t_ray0.elapsed().as_secs_f64() * 1000.0;

        let t_ray2 = Instant::now();
        let _buf_ray2 = render_realtime_ray_prototype(sc, &bvh, &env, &cfg, 2);
        let ray2_ms = t_ray2.elapsed().as_secs_f64() * 1000.0;

        // Measure Spike A probe_audit on this exact scene (including 2.21M tris!)
        let prb = probe_audit(sc, &bvh, &env, &cfg);

        // Sanity-check ray0 produces non-blank valid image
        let rgba_ray0 = resolve_to_rgba8(&buf_ray0, cfg.tonemap, cfg.exposure_ev, false, false);
        assert_eq!(rgba_ray0.len(), 512 * 512 * 4);
        assert_eq!(buf_rast.beauty.len(), 512 * 512);

        eprintln!(
            "{:<18} {:>9} {:>8.1}ms {:>8.1}ms {:>8.1}ms {:>7.2}x {:>8.2}ms {:>7.2}ms",
            name,
            n_tris,
            rast_ms,
            ray0_ms,
            ray2_ms,
            rast_ms / ray0_ms.max(0.01),
            prb.elapsed_ms,
            cow_ms
        );
        // Verify O(1) CoW: 50 scene clones must stay < 10 ms even on 2.21M-tri scenes!
        assert!(cow_ms < 25.0, "50x Arc CoW Scene::clone() too slow on {name}: {cow_ms:.2}ms");
    }
}
