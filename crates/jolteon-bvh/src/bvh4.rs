//! 16-bin Centroid SAH BVH2 + Karras-Aila pre-splits -> uncompressed 128-byte `BVH4` + WiVe
//! octant traversal permutations (`Fuetterling et al. 2017`).

use crate::{F32x4, Tri4SoA, TriHit, WoopRay};
use jolteon_ir::{Aabb, Mat4, Ray, Scene, Vec2, Vec3};

const NUM_BINS: usize = 16;
const LEAF_BIT: u32 = 1 << 31;
const EMPTY_CHILD: u32 = u32::MAX;
/// Conservative slab tmax inflation `1 + 3 * gamma(3)` for watertight AABB traversal (Woop 2013).
const SLAB_PAD: f32 = 1.000_000_6;

/// World-space flattened triangle payload for zero-overhead shading & intersection.
#[derive(Clone, Copy, Debug)]
pub struct WorldTri {
    pub p0: Vec3, pub p1: Vec3, pub p2: Vec3,
    pub n0: Vec3, pub n1: Vec3, pub n2: Vec3,
    pub uv0: Vec2, pub uv1: Vec2, pub uv2: Vec2,
    pub t0: [f32; 4], pub t1: [f32; 4], pub t2: [f32; 4],
    pub geom_normal: Vec3,
    pub obj_idx: u32,
    pub mat_idx: u32,
    pub is_shadow_catcher: bool,
}

/// Cache-line aligned 128-byte `BVH4` node with 8-byte WiVe octant permutation table.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct Bvh4Node {
    pub min_x: [f32; 4], pub max_x: [f32; 4],
    pub min_y: [f32; 4], pub max_y: [f32; 4],
    pub min_z: [f32; 4], pub max_z: [f32; 4], // 96 B
    /// Bit 31 set => leaf: `offset = (child & 0x7FFF_FFFF) >> 8`, `count = child & 0xFF` (Tri4 blocks).
    /// `u32::MAX` => empty slot.
    pub child: [u32; 4],                     // 16 B
    /// WiVe 8 octants: each byte packs 4 child indices (2 bits each, LSB = nearest).
    pub octant_perm: [u8; 8],                // 8 B
    pub _pad: [u8; 8],                       // 8 B -> 128 B exact
}

const _: () = assert!(std::mem::size_of::<Bvh4Node>() == 128);

impl Default for Bvh4Node {
    fn default() -> Self {
        Self {
            min_x: [f32::INFINITY; 4], max_x: [f32::NEG_INFINITY; 4],
            min_y: [f32::INFINITY; 4], max_y: [f32::NEG_INFINITY; 4],
            min_z: [f32::INFINITY; 4], max_z: [f32::NEG_INFINITY; 4],
            child: [EMPTY_CHILD; 4],
            octant_perm: [0b11_10_01_00; 8],
            _pad: [0; 8],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SceneHit {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    pub tri_idx: u32,
}

/// Complete scene acceleration structure (`BVH4` + `Tri4SoA` + world-space triangle data).
#[derive(Clone, Debug)]
pub struct SceneBvh {
    pub nodes: Vec<Bvh4Node>,
    pub tri4s: Vec<Tri4SoA>,
    pub tris: Vec<WorldTri>,
    pub root: u32,
    pub bounds: Aabb,
    pub pre_split_added: usize,
}

#[derive(Clone, Copy)]
struct PrimRef {
    bounds: Aabb,
    centroid: Vec3,
    prim_id: u32,
}

struct Bvh2Node {
    bounds: Aabb,
    left: u32,
    right: u32,
    prim_offset: u32,
    prim_count: u32,
}

impl Bvh2Node {
    #[inline(always)]
    fn is_leaf(&self) -> bool { self.prim_count > 0 }
}

impl SceneBvh {
    /// Build `BVH4` + `Tri4SoA` from all visible scene objects (respecting collision-hull and LOD filters).
    pub fn build(scene: &Scene, include_hulls: bool, lod_level: u8) -> Self {
        let mut tris = Vec::new();
        for (obj_idx, obj) in scene.objects.iter().enumerate() {
            if !obj.visible { continue; }
            if obj.is_collision_hull && !include_hulls { continue; }
            if obj.lod_level != lod_level { continue; }
            let Some(mesh) = scene.meshes.get(obj.mesh_idx) else { continue };
            let m = obj.transform;
            let inv_m = obj.inv_transform;
            for (ti, &[i0, i1, i2]) in mesh.indices.iter().enumerate() {
                let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
                if i0 >= mesh.positions.len() || i1 >= mesh.positions.len() || i2 >= mesh.positions.len() {
                    continue;
                }
                let p0 = m.transform_point(mesh.positions[i0]);
                let p1 = m.transform_point(mesh.positions[i1]);
                let p2 = m.transform_point(mesh.positions[i2]);
                let cross = (p1 - p0).cross(p2 - p0);
                let area2 = cross.len();
                if area2 < 1e-12 { continue; }
                let geom_normal = cross * (1.0 / area2);

                let n0 = mesh.normals.get(i0).map(|&n| Mat4::transform_normal_with_inv(inv_m, n)).unwrap_or(geom_normal);
                let n1 = mesh.normals.get(i1).map(|&n| Mat4::transform_normal_with_inv(inv_m, n)).unwrap_or(geom_normal);
                let n2 = mesh.normals.get(i2).map(|&n| Mat4::transform_normal_with_inv(inv_m, n)).unwrap_or(geom_normal);
                let uv0 = mesh.uvs.get(i0).copied().unwrap_or(Vec2::ZERO);
                let uv1 = mesh.uvs.get(i1).copied().unwrap_or(Vec2::ZERO);
                let uv2 = mesh.uvs.get(i2).copied().unwrap_or(Vec2::ZERO);
                let tx = |t: [f32; 4]| {
                    let v = m.transform_vector(Vec3::new(t[0], t[1], t[2])).normalize();
                    [v.x, v.y, v.z, t[3]]
                };
                let t0 = mesh.tangents.get(i0).copied().map(tx).unwrap_or([1.0, 0.0, 0.0, 1.0]);
                let t1 = mesh.tangents.get(i1).copied().map(tx).unwrap_or([1.0, 0.0, 0.0, 1.0]);
                let t2 = mesh.tangents.get(i2).copied().map(tx).unwrap_or([1.0, 0.0, 0.0, 1.0]);

                let mat_idx = obj.material_override
                    .or_else(|| mesh.tri_materials.get(ti).copied())
                    .unwrap_or(0)
                    .min(scene.materials.len().saturating_sub(1) as u32);

                tris.push(WorldTri {
                    p0, p1, p2, n0, n1, n2, uv0, uv1, uv2, t0, t1, t2,
                    geom_normal,
                    obj_idx: obj_idx as u32,
                    mat_idx,
                    is_shadow_catcher: obj.is_shadow_catcher,
                });
            }
        }

        if tris.is_empty() {
            return Self {
                nodes: Vec::new(),
                tri4s: Vec::new(),
                tris,
                root: EMPTY_CHILD,
                bounds: Aabb::EMPTY,
                pre_split_added: 0,
            };
        }

        // Build initial references + Karras & Aila (2013) selective pre-splitting (cap +25% refs)
        let mut refs: Vec<PrimRef> = Vec::with_capacity(tris.len() + tris.len() / 4);
        let mut scene_bounds = Aabb::EMPTY;
        for (i, t) in tris.iter().enumerate() {
            let mut b = Aabb::EMPTY;
            b.grow_point(t.p0); b.grow_point(t.p1); b.grow_point(t.p2);
            scene_bounds.grow_aabb(b);
            refs.push(PrimRef { bounds: b, centroid: b.center(), prim_id: i as u32 });
        }

        let pre_split_added = karras_aila_presplit(&tris, &mut refs, scene_bounds);

        // Build 16-bin SAH BVH2
        let mut bvh2_nodes = Vec::with_capacity(refs.len() * 2);
        let mut leaf_prims: Vec<u32> = Vec::with_capacity(refs.len());
        let root2 = build_bvh2(&mut refs, &mut bvh2_nodes, &mut leaf_prims);
        // Free PrimRef scratch buffer immediately before allocating BVH4 + Tri4SoA!
        drop(refs);

        // Collapse BVH2 -> uncompressed 128 B BVH4 + WiVe octant permutations + Tri4SoA leaves
        let mut nodes = Vec::with_capacity(bvh2_nodes.len() / 2 + 1);
        let mut tri4s = Vec::with_capacity(leaf_prims.len() / 4 + 4);
        let root = collapse_to_bvh4(root2, &bvh2_nodes, &leaf_prims, &tris, &mut nodes, &mut tri4s);
        drop(bvh2_nodes);
        drop(leaf_prims);

        Self {
            nodes,
            tri4s,
            tris,
            root,
            bounds: scene_bounds,
            pre_split_added,
        }
    }

    #[inline]
    pub fn intersect_closest(&self, ray: &Ray) -> Option<SceneHit> {
        if self.root == EMPTY_CHILD { return None; }
        let wr = WoopRay::from_ray(ray);
        let mut t_max = ray.t_max;
        let mut best: Option<TriHit> = None;

        if (self.root & LEAF_BIT) != 0 {
            self.intersect_leaf(self.root, &wr, &mut t_max, &mut best);
            return best.map(|h| SceneHit { t: h.t, u: h.u, v: h.v, tri_idx: h.prim_id });
        }

        let idx = F32x4::splat(wr.inv_dir.x);
        let idy = F32x4::splat(wr.inv_dir.y);
        let idz = F32x4::splat(wr.inv_dir.z);
        let nox = F32x4::splat(-wr.origin.x * wr.inv_dir.x);
        let noy = F32x4::splat(-wr.origin.y * wr.inv_dir.y);
        let noz = F32x4::splat(-wr.origin.z * wr.inv_dir.z);
        let tmin_v = F32x4::splat(wr.t_min);
        let pad_v = F32x4::splat(SLAB_PAD);

        let mut stack = [(0u32, 0.0f32); 64];
        let mut sp = 1usize;
        stack[0] = (self.root, wr.t_min);

        while sp > 0 {
            sp -= 1;
            let (node_ref, node_t) = stack[sp];
            if node_t > t_max { continue; }

            if (node_ref & LEAF_BIT) != 0 {
                self.intersect_leaf(node_ref, &wr, &mut t_max, &mut best);
                continue;
            }

            let node = &self.nodes[node_ref as usize];
            let tmax_v = F32x4::splat(t_max);

            let tx1 = F32x4::from_array(node.min_x).fma(idx, nox);
            let tx2 = F32x4::from_array(node.max_x).fma(idx, nox);
            let ty1 = F32x4::from_array(node.min_y).fma(idy, noy);
            let ty2 = F32x4::from_array(node.max_y).fma(idy, noy);
            let tz1 = F32x4::from_array(node.min_z).fma(idz, noz);
            let tz2 = F32x4::from_array(node.max_z).fma(idz, noz);

            let tenter = tx1.min(tx2).max(ty1.min(ty2)).max(tz1.min(tz2)).max(tmin_v);
            let texit = tx1.max(tx2).min(ty1.max(ty2)).min(tz1.max(tz2)).mul(pad_v).min(tmax_v);
            let mask = tenter.le_mask(texit);
            if mask == 0 { continue; }

            let tenter_arr = tenter.to_array();
            // Push farthest-to-nearest according to WiVe octant permutation so nearest pops first!
            let perm = node.octant_perm[wr.octant];
            for k in (0..4).rev() {
                let slot = ((perm >> (k * 2)) & 3) as usize;
                if (mask & (1 << slot)) != 0 {
                    let ch = node.child[slot];
                    if ch != EMPTY_CHILD && sp < 64 {
                        stack[sp] = (ch, tenter_arr[slot]);
                        sp += 1;
                    }
                }
            }
        }

        best.map(|h| SceneHit { t: h.t, u: h.u, v: h.v, tri_idx: h.prim_id })
    }

    /// Fast early-exit shadow / occlusion query (FMA slabs + nearest-first octant traversal).
    #[inline]
    pub fn intersect_occluded(&self, ray: &Ray) -> bool {
        if self.root == EMPTY_CHILD { return false; }
        let wr = WoopRay::from_ray(ray);
        let t_max = ray.t_max;

        if (self.root & LEAF_BIT) != 0 {
            return self.occluded_leaf(self.root, &wr, t_max);
        }

        let idx = F32x4::splat(wr.inv_dir.x);
        let idy = F32x4::splat(wr.inv_dir.y);
        let idz = F32x4::splat(wr.inv_dir.z);
        let nox = F32x4::splat(-wr.origin.x * wr.inv_dir.x);
        let noy = F32x4::splat(-wr.origin.y * wr.inv_dir.y);
        let noz = F32x4::splat(-wr.origin.z * wr.inv_dir.z);
        let tmin_v = F32x4::splat(wr.t_min);
        let tmax_v = F32x4::splat(t_max);
        let pad_v = F32x4::splat(SLAB_PAD);

        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = self.root;

        while sp > 0 {
            sp -= 1;
            let node_ref = stack[sp];
            if (node_ref & LEAF_BIT) != 0 {
                if self.occluded_leaf(node_ref, &wr, t_max) { return true; }
                continue;
            }
            let node = &self.nodes[node_ref as usize];
            let tx1 = F32x4::from_array(node.min_x).fma(idx, nox);
            let tx2 = F32x4::from_array(node.max_x).fma(idx, nox);
            let ty1 = F32x4::from_array(node.min_y).fma(idy, noy);
            let ty2 = F32x4::from_array(node.max_y).fma(idy, noy);
            let tz1 = F32x4::from_array(node.min_z).fma(idz, noz);
            let tz2 = F32x4::from_array(node.max_z).fma(idz, noz);
            let tenter = tx1.min(tx2).max(ty1.min(ty2)).max(tz1.min(tz2)).max(tmin_v);
            let texit = tx1.max(tx2).min(ty1.max(ty2)).min(tz1.max(tz2)).mul(pad_v).min(tmax_v);
            let mask = tenter.le_mask(texit);
            if mask == 0 { continue; }
            let perm = node.octant_perm[wr.octant];
            for k in (0..4).rev() {
                let slot = ((perm >> (k * 2)) & 3) as usize;
                if (mask & (1 << slot)) != 0 {
                    let ch = node.child[slot];
                    if ch != EMPTY_CHILD {
                        if (ch & LEAF_BIT) != 0 {
                            if self.occluded_leaf(ch, &wr, t_max) { return true; }
                        } else if sp < 64 {
                            stack[sp] = ch;
                            sp += 1;
                        }
                    }
                }
            }
        }
        false
    }

    #[inline(always)]
    fn intersect_leaf(&self, leaf_ref: u32, wr: &WoopRay, t_max: &mut f32, best: &mut Option<TriHit>) {
        let payload = leaf_ref & !LEAF_BIT;
        let offset = (payload >> 8) as usize;
        let count = (payload & 0xFF) as usize;
        for i in 0..count {
            self.tri4s[offset + i].intersect(wr, t_max, best);
        }
    }

    #[inline(always)]
    fn occluded_leaf(&self, leaf_ref: u32, wr: &WoopRay, t_max: f32) -> bool {
        let payload = leaf_ref & !LEAF_BIT;
        let offset = (payload >> 8) as usize;
        let count = (payload & 0xFF) as usize;
        for i in 0..count {
            if self.tri4s[offset + i].occluded(wr, t_max) {
                return true;
            }
        }
        false
    }
}

/// Karras & Aila (2013) selective triangle pre-splitting (split oversized diagonal triangles
/// whose AABB area vastly exceeds triangle area, capped at +25% total refs).
fn karras_aila_presplit(tris: &[WorldTri], refs: &mut Vec<PrimRef>, scene_bounds: Aabb) -> usize {
    let max_extra = tris.len() / 4;
    if max_extra == 0 { return 0; }
    let scene_extent = scene_bounds.extent().max_elem().max(1e-4);
    let mut added = 0usize;
    let initial_len = refs.len();
    for i in 0..initial_len {
        if added >= max_extra { break; }
        let r = refs[i];
        let ext = r.bounds.extent();
        let max_axis = if ext.x >= ext.y && ext.x >= ext.z { 0 } else if ext.y >= ext.z { 1 } else { 2 };
        let max_len = ext.axis(max_axis);
        if max_len < scene_extent * 0.12 { continue; }
        let t = &tris[r.prim_id as usize];
        let tri_area = 0.5 * (t.p1 - t.p0).cross(t.p2 - t.p0).len();
        let box_area = r.bounds.surface_area();
        // Only split if triangle is a long diagonal occupying <25% of its AABB surface area
        if box_area > tri_area * 6.0 {
            let mid = 0.5 * (r.bounds.min.axis(max_axis) + r.bounds.max.axis(max_axis));
            let mut left = r.bounds;
            let mut right = r.bounds;
            match max_axis {
                0 => { left.max.x = mid; right.min.x = mid; }
                1 => { left.max.y = mid; right.min.y = mid; }
                _ => { left.max.z = mid; right.min.z = mid; }
            }
            refs[i] = PrimRef { bounds: left, centroid: left.center(), prim_id: r.prim_id };
            refs.push(PrimRef { bounds: right, centroid: right.center(), prim_id: r.prim_id });
            added += 1;
        }
    }
    added
}

fn build_bvh2(refs: &mut [PrimRef], nodes: &mut Vec<Bvh2Node>, leaf_prims: &mut Vec<u32>) -> u32 {
    let mut bounds = Aabb::EMPTY;
    let mut cbounds = Aabb::EMPTY;
    for r in refs.iter() {
        bounds.grow_aabb(r.bounds);
        cbounds.grow_point(r.centroid);
    }

    let node_idx = nodes.len() as u32;
    if refs.len() <= 4 {
        let offset = leaf_prims.len() as u32;
        for r in refs.iter() { leaf_prims.push(r.prim_id); }
        nodes.push(Bvh2Node { bounds, left: 0, right: 0, prim_offset: offset, prim_count: refs.len() as u32 });
        return node_idx;
    }

    // 16-bin SAH sweep across all 3 axes
    let parent_area = bounds.half_area().max(1e-12);
    let mut best_cost = refs.len() as f32; // leaf cost = N
    let mut best_axis = 0usize;
    let mut best_split = 0usize;

    for axis in 0..3 {
        let cmin = cbounds.min.axis(axis);
        let cmax = cbounds.max.axis(axis);
        let span = cmax - cmin;
        if span < 1e-7 { continue; }
        let scale = NUM_BINS as f32 / span;

        let mut bin_bounds = [Aabb::EMPTY; NUM_BINS];
        let mut bin_counts = [0u32; NUM_BINS];
        for r in refs.iter() {
            let b = (((r.centroid.axis(axis) - cmin) * scale) as usize).min(NUM_BINS - 1);
            bin_bounds[b].grow_aabb(r.bounds);
            bin_counts[b] += 1;
        }

        let mut left_area = [0.0f32; NUM_BINS - 1];
        let mut left_count = [0u32; NUM_BINS - 1];
        let mut acc_b = Aabb::EMPTY;
        let mut acc_c = 0u32;
        for i in 0..(NUM_BINS - 1) {
            acc_b.grow_aabb(bin_bounds[i]);
            acc_c += bin_counts[i];
            left_area[i] = acc_b.half_area();
            left_count[i] = acc_c;
        }

        let mut acc_rb = Aabb::EMPTY;
        let mut acc_rc = 0u32;
        for i in (1..NUM_BINS).rev() {
            acc_rb.grow_aabb(bin_bounds[i]);
            acc_rc += bin_counts[i];
            let lc = left_count[i - 1];
            if lc == 0 || acc_rc == 0 { continue; }
            let cost = 0.5 + (lc as f32 * left_area[i - 1] + acc_rc as f32 * acc_rb.half_area()) / parent_area;
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_split = i;
            }
        }
    }

    let mid = if best_split > 0 {
        let cmin = cbounds.min.axis(best_axis);
        let span = (cbounds.max.axis(best_axis) - cmin).max(1e-7);
        let scale = NUM_BINS as f32 / span;
        let mut i = 0usize;
        let mut j = refs.len();
        while i < j {
            let b = (((refs[i].centroid.axis(best_axis) - cmin) * scale) as usize).min(NUM_BINS - 1);
            if b < best_split {
                i += 1;
            } else {
                j -= 1;
                refs.swap(i, j);
            }
        }
        i
    } else {
        0
    };

    let mid = if mid == 0 || mid == refs.len() {
        if refs.len() <= 8 {
            let offset = leaf_prims.len() as u32;
            for r in refs.iter() { leaf_prims.push(r.prim_id); }
            nodes.push(Bvh2Node { bounds, left: 0, right: 0, prim_offset: offset, prim_count: refs.len() as u32 });
            return node_idx;
        }
        refs.len() / 2
    } else {
        mid
    };

    nodes.push(Bvh2Node { bounds, left: 0, right: 0, prim_offset: 0, prim_count: 0 });
    let (left_slice, right_slice) = refs.split_at_mut(mid);
    let l = build_bvh2(left_slice, nodes, leaf_prims);
    let r = build_bvh2(right_slice, nodes, leaf_prims);
    nodes[node_idx as usize].left = l;
    nodes[node_idx as usize].right = r;
    node_idx
}

fn pack_leaf(prims: &[u32], tris: &[WorldTri], tri4s: &mut Vec<Tri4SoA>) -> u32 {
    // Deduplicate prim IDs within a single leaf (can happen from pre-splitting)
    let mut unique: Vec<u32> = prims.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let offset = tri4s.len() as u32;
    let mut count = 0u32;
    for chunk in unique.chunks(4) {
        let mut t4 = Tri4SoA::empty();
        for (lane, &pid) in chunk.iter().enumerate() {
            let t = &tris[pid as usize];
            t4.set_lane(lane, t.p0, t.p1, t.p2, pid);
        }
        tri4s.push(t4);
        count += 1;
        if count == 255 { break; }
    }
    LEAF_BIT | (offset << 8) | (count & 0xFF)
}

fn collapse_to_bvh4(
    idx2: u32,
    bvh2: &[Bvh2Node],
    leaf_prims: &[u32],
    tris: &[WorldTri],
    nodes: &mut Vec<Bvh4Node>,
    tri4s: &mut Vec<Tri4SoA>,
) -> u32 {
    let n = &bvh2[idx2 as usize];
    if n.is_leaf() {
        let off = n.prim_offset as usize;
        return pack_leaf(&leaf_prims[off..off + n.prim_count as usize], tris, tri4s);
    }

    // Greedily expand largest-area internal child up to 4 children
    let mut children = vec![n.left, n.right];
    while children.len() < 4 {
        let mut expand_pos = None;
        let mut best_area = -1.0f32;
        for (pos, &ci) in children.iter().enumerate() {
            let cn = &bvh2[ci as usize];
            if !cn.is_leaf() {
                let a = cn.bounds.half_area();
                if a > best_area {
                    best_area = a;
                    expand_pos = Some(pos);
                }
            }
        }
        let Some(pos) = expand_pos else { break };
        let ci = children.remove(pos);
        let cn = &bvh2[ci as usize];
        children.push(cn.left);
        children.push(cn.right);
    }

    let out_idx = nodes.len() as u32;
    nodes.push(Bvh4Node::default());

    let mut centers = [Vec3::ZERO; 4];
    let n_ch = children.len();
    for (slot, &ci) in children.iter().enumerate() {
        let cb = bvh2[ci as usize].bounds;
        centers[slot] = cb.center();
        let child_ref = collapse_to_bvh4(ci, bvh2, leaf_prims, tris, nodes, tri4s);
        let out = &mut nodes[out_idx as usize];
        out.min_x[slot] = cb.min.x; out.max_x[slot] = cb.max.x;
        out.min_y[slot] = cb.min.y; out.max_y[slot] = cb.max.y;
        out.min_z[slot] = cb.min.z; out.max_z[slot] = cb.max.z;
        out.child[slot] = child_ref;
    }

    // Compute WiVe 8-octant front-to-back ordering table
    let mut octant_perm = [0u8; 8];
    for oct in 0..8usize {
        let dir = Vec3::new(
            if (oct & 4) != 0 { -1.0 } else { 1.0 },
            if (oct & 2) != 0 { -1.0 } else { 1.0 },
            if (oct & 1) != 0 { -1.0 } else { 1.0 },
        );
        let mut order = [0usize, 1, 2, 3];
        order[..n_ch].sort_by(|&a, &b| {
            let da = centers[a].dot(dir);
            let db = centers[b].dot(dir);
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });
        let packed = (order[0] as u8)
            | ((order[1] as u8) << 2)
            | ((order[2] as u8) << 4)
            | ((order[3] as u8) << 6);
        octant_perm[oct] = packed;
    }
    nodes[out_idx as usize].octant_perm = octant_perm;
    out_idx
}
