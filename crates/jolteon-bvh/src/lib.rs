//! `jolteon-bvh` — 16-bin SAH BVH2 + Karras-Aila pre-splits -> uncompressed 128 B `BVH4` + WiVe
//! octant permutations + Woop (2013) watertight `Tri4SoA` + 4-wide SIMD (`NEON` / `SSE2` / `wasm128`).

pub mod bvh4;
pub mod simd;
pub mod woop;

pub use bvh4::*;
pub use simd::*;
pub use woop::*;
