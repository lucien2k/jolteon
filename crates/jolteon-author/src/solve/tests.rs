use super::*;

#[test]
fn time_warp_preserves_cubic_rotation_on_either_side_of_a_rate_change() {
    let mut asset: Asset = serde_json::from_value(json!({
        "version":2,"name":"Rod","materials":[{"name":"Clay"}],"meshes":[],
        "bones":[{"name":"root","parent":null,"translation":[0,0,0],"rotation":[0,0,0,1],"scale":[1,1,1]}],
        "clips":{"turn":[{"bone":0,"curves":{"rotation":{"interpolation":"CUBICSPLINE","keys":[
            {"time":0,"value":[0,0,0,1],"incoming":[0,0,0,0],"outgoing":[0.4,-1.1,2.1,0]},
            {"time":1,"value":[0,0,1,0],"incoming":[1.2,0.5,0,-1.9],"outgoing":[0,0,0,0]}
        ]}}}]}
    })).unwrap();
    let path = Property::Rotation;
    let original = asset.clips["turn"][0].curves[&path].clone();
    warp(&mut asset, "turn", &[[0., 0.], [0.4, 0.8], [1., 1.1]]).unwrap();
    let warped = &asset.clips["turn"][0].curves[&path];
    for i in 0..=100 {
        let time = i as f32 / 100.;
        let mapped = if time <= 0.4 {
            2. * time
        } else {
            0.8 + 0.5 * (time - 0.4)
        };
        let a = Quat::from_vec4(original.sample(path, time).unwrap().0);
        let b = Quat::from_vec4(warped.sample(path, mapped).unwrap().0);
        assert!(
            animation::rotation_distance(a, b).to_degrees() < 0.005,
            "at {time}"
        );
    }
}

#[test]
fn angular_error_resolves_tenths_of_a_degree_and_equivalent_quaternions() {
    let a = Quat::from_rotation_y(0.7);
    let b = a * Quat::from_rotation_x(0.1037_f32.to_radians());
    let delta = animation::rotation_distance(a, -b).to_degrees();
    assert!((delta - 0.1037).abs() < 0.00002);
}
