use super::*;
use hullyeah_core::hull;
use kernel::{hvec, raw};

pub fn convex(points: &[Vec3], cap: usize) -> Result<Mesh> {
    use parry3d::{math::Vector, transformation::try_convex_hull};
    let points64: Vec<_> = points.iter().copied().map(hvec).collect();
    let points32: Vec<_> = points
        .iter()
        .map(|p| Vector::from_array(p.to_array()))
        .collect();
    if let Ok((vertices, faces)) = try_convex_hull(&points32) {
        if (4..=cap).contains(&vertices.len()) {
            let positions = vertices
                .into_iter()
                .map(|p| Vec3::from_array(p.to_array()))
                .collect();
            let triangles: Vec<_> = faces.into_iter().map(|f| f.map(|v| v as usize)).collect();
            return Ok(raw(String::new(), positions, &triangles));
        }
    }
    let h = hull::compute_convex_hull(&points64, cap, "convex")
        .ok_or("points do not span a solid hull")?;
    Ok(raw(
        String::new(),
        h.verts.into_iter().map(kernel::vec3).collect(),
        &h.tris,
    ))
}
