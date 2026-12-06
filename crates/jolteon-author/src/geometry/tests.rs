use super::*;

fn foliage() -> Asset {
    serde_json::from_str(include_str!("../../../../examples/authoring/canopy.jasset")).unwrap()
}
fn edit(a: &mut Asset, op: Value) -> Value {
    let op = serde_json::from_value(op).unwrap();
    let name = a.meshes[0].name.clone();
    let changes = crate::edit::apply(a, &name, vec![op]).unwrap();
    a.validate().unwrap();
    changes.last().cloned().unwrap_or(Value::Null)
}
fn built(shape: &str) -> Asset {
    let mut a = foliage();
    edit(
        &mut a,
        json!({"op":"primitive","shape":shape,"sides":16,"rings":8,"build":{"replace":true}}),
    );
    a
}
fn refs() -> Value {
    serde_json::from_str(include_str!(
        "../../../jolteon-cli/tests/blender-4.5-mesh-reference.json"
    ))
    .unwrap()
}
fn compare(a: &Asset, name: &str) {
    let b = &refs()[name];
    let m = &a.meshes[0];
    assert_eq!(
        m.positions.len(),
        b["vertices"].as_u64().unwrap() as usize,
        "{name} vertices"
    );
    assert_eq!(
        m.faces.len(),
        b["faces"].as_u64().unwrap() as usize,
        "{name} faces"
    );
    assert_eq!(m.tri_count(), b["triangles"].as_u64().unwrap() as usize);
    let (lo, hi) = m.positions.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(*p), hi.max(*p)),
    );
    let mut actual = (hi - lo).to_array();
    actual.sort_by(f32::total_cmp);
    let mut expected: Vec<_> = b["dimensions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect();
    expected.sort_by(f32::total_cmp);
    assert!(
        actual
            .iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() < 0.0001),
        "{name} bounds"
    );
    let volume = kernel::Surface::new(m).unwrap().mesh.signed_volume();
    assert!(
        (volume - b["volume"].as_f64().unwrap()).abs() < 1e-4,
        "{name} volume {volume}"
    );
}
#[test]
fn blender_primitives_and_mesh_edits() {
    for shape in ["box", "cone", "cylinder", "sphere", "torus", "plane"] {
        compare(&built(shape), shape);
    }
    for op in [
        json!({"op":"triangulate"}),
        json!({"op":"flip"}),
        json!({"op":"bevel","width":0.1}),
        json!({"op":"transform","matrix":Mat4::from_scale(Vec3::new(2.,3.,4.))}),
    ] {
        let mut a = built("box");
        edit(&mut a, op.clone());
        compare(&a, op["op"].as_str().unwrap());
    }
    let mut a = built("box");
    edit(&mut a, json!({"op":"flip"}));
    edit(&mut a, json!({"op":"recalculate_normals"}));
    compare(&a, "recalculate_normals");
    edit(&mut a, json!({"op":"weighted_normals"}));
    let coord = refs()["weighted_corner"][0].as_f64().unwrap() as f32;
    assert!(a.meshes[0]
        .faces
        .values()
        .flat_map(|f| &f.normals)
        .all(|n| (n.abs() - Vec3::splat(coord)).length() < 1e-5));
    let mut a = built("box");
    let m = &mut a.meshes[0];
    let i = m.positions.len();
    m.positions.push(m.positions[0]);
    m.faces
        .values_mut()
        .find_map(|f| f.vertices.iter_mut().find(|v| **v == 0))
        .map(|v| *v = i)
        .unwrap();
    edit(&mut a, json!({"op":"weld","distance":0.0001}));
    compare(&a, "weld");
    let mut a = built("box");
    edit(
        &mut a,
        json!({"op":"transform","matrix":Mat4::from_translation(Vec3::X)}),
    );
    edit(
        &mut a,
        json!({"op":"mirror","normal":[1,0,0],"flip_uv":true}),
    );
    compare(&a, "mirror");
    edit(&mut a, json!({"op":"separate","by":"island"}));
    assert_eq!(a.meshes.len(), 2);
    let other = a.meshes[1].name.clone();
    edit(&mut a, json!({"op":"join","meshes":[other]}));
    compare(&a, "join");
}
#[test]
fn foliage_selection_preserves_split_corners() {
    let mut a = foliage();
    let m = &a.meshes[0];
    let mut named = BTreeMap::new();
    named.insert("leaves".into(), Selector::Material(1));
    let resolve = |v| {
        serde_json::from_value::<Selector>(v)
            .unwrap()
            .resolve(m, &named)
            .unwrap()
    };
    assert_eq!(
        resolve(json!({"intersection":[{"named":"leaves"},{"island":"trunk"},{"prefix":"br"}]}))
            .faces,
        BTreeSet::from(["branch".into()])
    );
    assert_eq!(resolve(json!("boundary")).edges.len(), 6);
    assert_eq!(
        resolve(json!({"difference":["all",{"faces":["branch"]}]})).faces,
        BTreeSet::from(["trunk".into()])
    );
    assert_eq!(
        resolve(json!({"union":[{"material":0},{"material":1}]}))
            .vertices
            .len(),
        6
    );
    let keep = a.meshes[0].faces["trunk"].uv.clone();
    edit(&mut a, json!({"op":"triangulate","select":{"prefix":"br"}}));
    assert_eq!(a.meshes[0].faces["trunk"].uv, keep);
}
fn closed(m: &Mesh) {
    assert!(m.edges().values().all(|uses| uses.len() == 2));
}
#[test]
fn bounded_reshape_and_collision() {
    let mut a = built("box");
    edit(
        &mut a,
        json!({"op":"bisect","normal":[1,0,0],"keep":"positive","cap":true}),
    );
    closed(&a.meshes[0]);
    assert!(
        (kernel::Surface::new(&a.meshes[0])
            .unwrap()
            .mesh
            .signed_volume()
            - 0.5)
            .abs()
            < 1e-6
    );
    let cap = a.meshes[0]
        .faces
        .keys()
        .find(|n| n.contains("cap"))
        .unwrap()
        .clone();
    a.meshes[0].faces.remove(&cap);
    edit(&mut a, json!({"op":"fill_holes","max_edges":4}));
    closed(&a.meshes[0]);
    let mut a = built("plane");
    let positions = a.meshes[0].positions.clone();
    edit(&mut a, json!({"op":"smooth","iterations":2}));
    assert_eq!(a.meshes[0].positions, positions);
    edit(&mut a, json!({"op":"solidify","thickness":0.1}));
    closed(&a.meshes[0]);
    for op in ["collision_box", "collision_hull"] {
        let r = edit(&mut a, json!({"op":op}));
        assert_eq!(r["hull_count"], 1);
        assert!(r["max_surface_gap_upper_m"].as_f64().unwrap() < 1e-5);
    }
    for op in ["collision_sphere", "collision_capsule"] {
        let r = edit(&mut a, json!({"op":op}));
        assert_eq!(r["hull_count"], 1);
    }
    let mut a = built("box");
    edit(
        &mut a,
        json!({"op":"bevel","width":0.05,"segments":3,"select":{"faces":["primitive_top"]}}),
    );
    closed(&a.meshes[0]);
}
#[test]
fn native_boolean_and_projection() {
    for (mode, want) in [
        ("union", 1.25),
        ("difference", 0.25),
        ("intersection", 0.75),
    ] {
        let mut a = built("box");
        let mut b = a.meshes[0].clone();
        b.name = "offset".into();
        for p in &mut b.positions {
            p.x += 0.25;
        }
        a.meshes.push(b);
        edit(
            &mut a,
            json!({"op":"boolean","target":"offset","mode":mode}),
        );
        closed(&a.meshes[0]);
        assert!(
            (kernel::Surface::new(&a.meshes[0])
                .unwrap()
                .mesh
                .signed_volume()
                - want)
                .abs()
                < 1e-5
        );
    }
    let mut a = built("plane");
    let mut b = a.meshes[0].clone();
    b.name = "target".into();
    for p in &mut b.positions {
        p.y += 1.;
    }
    a.meshes.push(b);
    edit(&mut a, json!({"op":"shrinkwrap","target":"target"}));
    assert!(a.meshes[0]
        .positions
        .iter()
        .all(|p| (p.y - 1.).abs() < 1e-6));
}
#[test]
fn cable_length_and_curve_frames() {
    let mut a = built("box");
    edit(
        &mut a,
        json!({"op":"cable","start":[0,1,0],"end":[3,1,0],"length":4.0,"radius":0.05,"segments":80,"sides":8,"build":{"replace":true}}),
    );
    closed(&a.meshes[0]);
    let centers: Vec<Vec3> = a.meshes[0]
        .positions
        .chunks_exact(8)
        .map(|r| r.iter().sum::<Vec3>() / 8.)
        .collect();
    assert!((centers.windows(2).map(|w| w[0].distance(w[1])).sum::<f32>() - 4.).abs() < 0.001);
    assert!(centers[40].y < centers[0].y);
    assert!(centers[0].distance(Vec3::Y) < 1e-5);
    let curve: Vec<Vec3> = (0..=120)
        .map(|i| {
            let t = i as f32 / 15.;
            Vec3::new(t.cos(), 0.4 * t, t.sin())
        })
        .collect();
    let frames = generate::frames(&curve).unwrap();
    for span in frames.windows(2) {
        let (a, b) = (span[0].0, span[1].0);
        let t0 = a * Vec3::Z;
        let t1 = b * Vec3::Z;
        let axis = t0.cross(t1).normalize();
        let transported = Quat::from_axis_angle(axis, t0.angle_between(t1)) * (a * Vec3::X);
        assert!(transported.distance(b * Vec3::X) < 2e-5);
    }
}

#[test]
fn transfer_attributes_uses_every_triangle_of_source_face() {
    let a = built("plane");
    let mut src = a.meshes[0].clone();
    let f = src.faces.values_mut().next().unwrap();
    f.colors = vec![vec![Vec4::X, Vec4::Y, Vec4::Z, Vec4::W]];
    let mut out = src.clone();
    out.faces.values_mut().next().unwrap().colors.clear();
    kernel::transfer(&src, &kernel::Surface::new(&src).unwrap(), &mut out).unwrap();
    assert_eq!(
        src.faces.values().next().unwrap().colors,
        out.faces.values().next().unwrap().colors
    );
    assert_eq!(
        src.faces.values().next().unwrap().uv,
        out.faces.values().next().unwrap().uv
    );
}
#[test]
fn negative_shell_and_bezier_sweep_keep_consistent_orientation() {
    let mut a = built("plane");
    edit(&mut a, json!({"op":"solidify","thickness":-0.1}));
    closed(&a.meshes[0]);
    assert!(
        kernel::Surface::new(&a.meshes[0])
            .unwrap()
            .mesh
            .signed_volume()
            > 0.
    );
    edit(
        &mut a,
        json!({"op":"sweep","path":{"bezier":[[[0,0,0],[0,1,0],[1,1,0],[1,2,0]]]},"profile":{"rectangle":{"width":0.2,"height":0.1}},"steps":12,"build":{"replace":true}}),
    );
    closed(&a.meshes[0]);
    assert!(!a.meshes[0].seams.is_empty());
}

#[test]
fn annular_bisect_caps_the_wall_and_preserves_bore() {
    let mut a = built("torus");
    let original = kernel::Surface::new(&a.meshes[0])
        .unwrap()
        .mesh
        .signed_volume();
    edit(
        &mut a,
        json!({"op":"bisect","normal":[0,1,0],"keep":"positive","cap":true}),
    );
    closed(&a.meshes[0]);
    let after = kernel::Surface::new(&a.meshes[0])
        .unwrap()
        .mesh
        .signed_volume();
    assert!((after - original / 2.).abs() < 1e-5);
    let mut area = 0.;
    for (name, f) in &a.meshes[0].faces {
        if name.starts_with("cut_cap") {
            let [a, b, c] = [0, 1, 2].map(|i| a.meshes[0].positions[f.vertices[i]]);
            area += 0.5 * (b - a).cross(c - a).length();
        }
    }
    assert!(
        (area - std::f32::consts::PI).abs() < 0.1,
        "annular area {area}"
    );
}

#[test]
fn production_rules_exclude_classify_and_apply_placement_scale() {
    let mut a = built("box");
    let skipped = edit(
        &mut a,
        json!({"op":"collision_decompose","rules":{"skip":["anop"]}}),
    );
    assert_eq!(skipped["production"]["skipped"], true);
    assert_eq!(a.meshes.len(), 1);
    let skipped = edit(
        &mut a,
        json!({"op":"collision_decompose","actor":"Marker_A","rules":{"skip_actors":["marker"]}}),
    );
    assert_eq!(skipped["hull_count"], 0);
    let r = edit(
        &mut a,
        json!({"op":"collision_decompose","placement_scale":0.25,"rules":{"tiers":[{"match":"canopy","tier":"interior"}],"clutter_max_cm":30}}),
    );
    assert_eq!(r["production"]["tier"], "clutter");
    assert_eq!(r["production"]["attempts"], 0);
    let r = edit(
        &mut a,
        json!({"op":"collision_decompose","rules":{"tiers":[{"match":"canopy","tier":"platform"}],"clutter_max_cm":0}}),
    );
    assert_eq!(r["production"]["tier"], "platform");
    assert_eq!(r["production"]["tolerance_cm"], 5.);
    assert_eq!(r["production"]["within_tolerance"], true);
}

#[test]
fn pipe_hull_report_and_lint_agree_on_skinny_convex_facets() {
    let mut a = built("box");
    let name = a.meshes[0].name.clone();
    let ops = serde_json::from_str(include_str!("../../../../examples/pipe-run.json")).unwrap();
    let report = crate::edit::apply(&mut a, &name, ops).unwrap();
    let expected = report.last().unwrap()["max_vertex_gap_m"].as_f64().unwrap();
    let mut measured = 0.0_f64;
    crate::audit_geometry::coverage(&a, &a.meshes[0], &mut |_, d| measured = measured.max(d))
        .unwrap();
    assert!((expected - measured).abs() < 1e-6 && measured <= 0.02);
    for hull in &a.meshes[1..] {
        closed(hull);
    }
}
