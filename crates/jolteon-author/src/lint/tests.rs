use super::*;

fn base() -> Asset {
    serde_json::from_value(json!({
        "version":2,"name":"Prop","materials":[{"name":"Paint"}],
        "meshes":[{"name":"Prop","positions":[[0,0,0],[1,0,0],[0,1,0],[0,0,1]],"faces":{
            "a":{"vertices":[0,2,1],"uv":[[[0,0],[0,1],[1,0]]],"material":0},
            "b":{"vertices":[0,1,3],"uv":[[[0,0],[1,0],[0,1]]],"material":0},
            "c":{"vertices":[1,2,3],"uv":[[[0,0],[1,0],[0,1]]],"material":0},
            "d":{"vertices":[0,3,2],"uv":[[[0,0],[1,0],[0,1]]],"material":0}
        }}]
    }))
    .unwrap()
}
fn check(rule: &str, options: Value, good: &Asset, bad: &Asset) {
    let root = jolteon_io::open_root(std::path::Path::new(".")).unwrap();
    let dir = crate::folder(&root, "model.glb").unwrap();
    let mut opts = options.as_object().unwrap().clone();
    opts.insert("severity".into(), json!("error"));
    for (expected, a) in [(true, good), (false, bad)] {
        let profile = serde_json::from_value(json!({"version":1,"rules":{rule:opts}})).unwrap();
        let result =
            lint(a, &dir, profile, |_| Ok(good.clone())).unwrap_or_else(|e| panic!("{rule}: {e}"));
        assert_eq!(result["passed"], expected, "{rule}: {result}");
        if !expected {
            assert!(!result["rules"][0]["offending_elements"]
                .as_array()
                .unwrap()
                .is_empty());
        }
    }
}
fn skinned() -> Asset {
    let mut a = base();
    for (i, name) in ["root", "arm"].iter().enumerate() {
        a.bones.push(
            serde_json::from_value(
                json!({"name":name,"parent":i.checked_sub(1),"translation":[0,i,0]}),
            )
            .unwrap(),
        );
    }
    a.meshes[0].weights = vec![[(0, 1.)].into(); 4];
    a.clips.insert("idle".into(),serde_json::from_value(json!([{"bone":0,"curves":{"translation":{"keys":[{"time":0,"value":[0,0,0]},{"time":1,"value":[0,0,0]}]},"rotation":{"keys":[{"time":0,"value":[0,0,0,1]},{"time":1,"value":[0,0,0,1]}]}}}])).unwrap());
    a.looping.insert("idle".into());
    a
}
#[test]
fn budgets_and_conventions() {
    let a = base();
    let mut b = a.clone();
    let mut extra = b.meshes[0].clone();
    extra.name = "Other".into();
    b.meshes.push(extra);
    check("triangles", json!({"max":4}), &a, &b);
    check("draw_vertices", json!({"max":12}), &a, &b);
    b = a.clone();
    b.meshes[0].positions[1].x = 3.;
    check("size", json!({"max":2}), &a, &b);
    b = a.clone();
    b.pivot = Vec3::splat(8.);
    check("pivot_offset", json!({"max":1}), &a, &b);
    b = a.clone();
    b.materials.push(b.materials[0].clone());
    b.materials[1].name = "Unused".into();
    check("materials", json!({"max":1}), &a, &b);
    check("unused_materials", json!({"max":0}), &a, &b);
    let mut good = a.clone();
    let mut next = good.meshes[0].clone();
    next.name = "Prop_LOD1".into();
    next.faces.retain(|k, _| k == "a");
    good.meshes.push(next);
    let mut bad = good.clone();
    bad.meshes[1].faces = a.meshes[0].faces.clone();
    check("lod_ratio", json!({"max":0.5}), &good, &bad);
    bad.meshes[1].name = "Prop_LODone".into();
    check("lod_naming", json!({"max":0}), &good, &bad);
    let mut good = a.clone();
    let mut hull = a.meshes[0].clone();
    hull.name = "UCX_Prop_00".into();
    good.meshes.push(hull);
    let mut bad = good.clone();
    bad.meshes[1].name = "UCX_Missing_00".into();
    check("collision_naming", json!({"max":0}), &good, &bad);
    check("hull_count", json!({"min":1}), &good, &a);
    bad = good.clone();
    bad.meshes[0].positions[1].x = 2.;
    check("hull_coverage", json!({"max":0.01}), &good, &bad);
    bad.meshes[1].positions.push(Vec3::X);
    check("hull_vertices", json!({"max":4}), &good, &bad);
    bad.meshes[1].positions[1].x = 2.;
    check("hull_volume", json!({"max":0.2}), &good, &bad);
}
#[test]
fn geometry_and_uvs() {
    let a = base();
    let mut bad = a.clone();
    bad.meshes[0].positions[1] = Vec3::ZERO;
    check("degenerate_faces", json!({"max":0}), &a, &bad);
    bad = a.clone();
    bad.meshes[0].faces.remove("a");
    check("open_edges", json!({"max":0}), &a, &bad);
    bad = a.clone();
    let dup = bad.meshes[0].faces["a"].clone();
    bad.meshes[0].faces.insert("dup".into(), dup);
    check("nonmanifold_edges", json!({"max":0}), &a, &bad);
    bad = a.clone();
    bad.meshes[0].faces.get_mut("a").unwrap().vertices.reverse();
    check("winding", json!({"max":0}), &a, &bad);
    bad = a.clone();
    for f in bad.meshes[0].faces.values_mut() {
        f.vertices.reverse();
    }
    check("inside_out", json!({"max":0}), &a, &bad);
    bad = a.clone();
    bad.meshes[0].positions.push(Vec3::ONE);
    check("loose_vertices", json!({"max":0}), &a, &bad);
    bad = a.clone();
    let m = &mut bad.meshes[0];
    m.positions.extend([
        Vec3::new(0.2, 0.2, -1.),
        Vec3::new(0.2, 0.2, 0.4),
        Vec3::new(0.3, 0.4, 0.4),
    ]);
    let mut piercing = m.faces["a"].clone();
    piercing.vertices = vec![4, 5, 6];
    m.faces.insert("piercing".into(), piercing);
    check("self_intersection", json!({"max":0}), &a, &bad);
    bad = a.clone();
    for f in bad.meshes[0].faces.values_mut() {
        f.uv.clear();
    }
    check("missing_uv", json!({"max":0}), &a, &bad);
    bad = a.clone();
    bad.meshes[0].faces.get_mut("a").unwrap().uv[0][0].x = 2.;
    check("uv_range", json!({"min":0,"max":1}), &a, &bad);
    bad = a.clone();
    for m in &mut bad.meshes {
        for p in &mut m.positions {
            *p *= 10.;
        }
    }
    check(
        "texel_density",
        json!({"resolution":256,"min":100}),
        &a,
        &bad,
    );
    let mut one = a.clone();
    one.meshes[0].faces.retain(|k, _| k == "a");
    check("uv_overlap", json!({"max":0}), &one, &a);
    let mut two = one.clone();
    let m = &mut two.meshes[0];
    m.positions
        .extend([Vec3::Z, Vec3::Z + Vec3::X, Vec3::Z + Vec3::Y]);
    let f = m.faces.get_mut("a").unwrap();
    for uv in &mut f.uv[0] {
        *uv *= 0.4;
    }
    let mut next = f.clone();
    next.vertices = vec![3, 4, 5];
    for uv in &mut next.uv[0] {
        uv.x += 0.42;
    }
    m.faces.insert("second".into(), next);
    check(
        "uv_padding",
        json!({"max":0,"resolution":100,"padding":4}),
        &one,
        &two,
    );
}
#[test]
fn materials_and_attributes() {
    use base64::{engine::general_purpose::STANDARD, Engine};
    let a = base();
    let mut b = a.clone();
    b.materials[0].roughness = 2.;
    check("material_factors", json!({"min":0,"max":1}), &a, &b);
    check("structure", json!({"max":0}), &a, &b);
    let mut good = a.clone();
    good.materials[0].textures.insert(
        "color".into(),
        Binding {
            path: "embedded.png".into(),
            channel: 0,
        },
    );
    good.images.insert(
        "embedded.png".into(),
        STANDARD.encode(jolteon_cpu::encode::encode_png_rgba(1, 1, &[255; 4])),
    );
    check("textures", json!({"max":0}), &a, &good);
    b = good.clone();
    b.images.clear();
    check("missing_texture", json!({"max":0}), &good, &b);
    b = good.clone();
    b.images.insert(
        "embedded.png".into(),
        STANDARD.encode(jolteon_cpu::encode::encode_png_rgba(2, 1, &[255; 8])),
    );
    check("texture_dimension", json!({"max":1}), &good, &b);
    b.materials[0].textures.get_mut("color").unwrap().channel = 1;
    check("texture_uv", json!({"max":0}), &good, &b);
    good.sockets
        .insert("grip".into(), serde_json::from_value(json!({})).unwrap());
    check(
        "missing_sockets",
        json!({"max":0,"names":["grip"]}),
        &good,
        &a,
    );
    good.meshes[0]
        .morphs
        .insert("Build".into(), Default::default());
    check(
        "missing_morphs",
        json!({"max":0,"names":["Build"]}),
        &good,
        &a,
    );
}
#[test]
fn skeleton_and_clips() {
    use crate::animation::Property;
    let a = skinned();
    let mut b = a.clone();
    b.bones.pop();
    check("joints", json!({"min":2}), &a, &b);
    b = a.clone();
    b.meshes[0].weights[0] = [(0, 0.5), (1, 0.5)].into();
    check("influences", json!({"max":1}), &a, &b);
    b.meshes[0].weights[0].clear();
    check("unweighted", json!({"max":0}), &a, &b);
    b = a.clone();
    b.bones[1].scale.x = 2.;
    check("rest_scale_nonuniformity", json!({"max":0.001}), &a, &b);
    b.bones[1].parent = None;
    check(
        "rig_hierarchy",
        json!({"max":0,"template":"template"}),
        &a,
        &b,
    );
    let mut good = a.clone();
    good.clip_extras
        .insert("idle".into(), json!({"actorTravelMeters":[0,0,0]}));
    b = good.clone();
    let tr = &mut b.clips.get_mut("idle").unwrap()[0];
    let t = tr.curves.get_mut(&Property::Translation).unwrap();
    t.keys[1].time = 2.;
    t.keys[1].value[0] = 1.;
    tr.curves.get_mut(&Property::Rotation).unwrap().keys[1].value = vec![0., 1., 0., 0.];
    check("duration", json!({"max":1}), &good, &b);
    check("loop_position_seam", json!({"max":0.01}), &good, &b);
    check("loop_angle_seam", json!({"max":1}), &good, &b);
    check("root_travel_error", json!({"max":0.01}), &good, &b);
    b.clips.get_mut("idle").unwrap()[0].bone = 8;
    check("unknown_joint_tracks", json!({"max":0}), &good, &b);
}
