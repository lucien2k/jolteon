//! Rig edits keep each mesh's imported bind space when a joint changes.
use crate::model::{Asset, Bone, Result};
use glam::{Mat4, Quat, Vec3};

fn local_transform(bone: &Bone) -> Result<Mat4> {
    if !bone.translation.is_finite()
        || !bone.rotation.is_normalized()
        || !bone.scale.is_finite()
        || bone.scale.abs().min_element() == 0.
    {
        return Err(format!("invalid bind pose for {}", bone.name));
    }
    Ok(Mat4::from_scale_rotation_translation(
        bone.scale,
        bone.rotation,
        bone.translation,
    ))
}

pub fn append(asset: &mut Asset, bone: Bone) -> Result<()> {
    if bone.parent.is_some_and(|p| p >= asset.bones.len()) {
        return Err(format!("invalid parent for {}", bone.name));
    }
    let local_inverse = local_transform(&bone)?.inverse();
    for mesh in &mut asset.meshes {
        if !mesh.inverse_binds.is_empty() {
            let inverse = match bone.parent {
                Some(p) => local_inverse * mesh.inverse_binds[p],
                None => local_inverse,
            };
            mesh.inverse_binds.push(inverse);
        }
    }
    asset.bones.push(bone);
    Ok(())
}

pub fn set_rest(
    asset: &mut Asset,
    index: usize,
    translation: Option<Vec3>,
    rotation: Option<Quat>,
    scale: Option<Vec3>,
) -> Result<()> {
    if translation.is_none() && rotation.is_none() && scale.is_none() {
        return Err("set_rest needs a translation, rotation or scale".into());
    }
    let old = asset.bind_matrices();
    let b = asset.bones.get_mut(index).ok_or("unknown bone")?;
    b.translation = translation.unwrap_or(b.translation);
    b.rotation = rotation.unwrap_or(b.rotation);
    b.scale = scale.unwrap_or(b.scale);
    local_transform(b)?;
    let new = asset.bind_matrices();
    for (j, (before, after)) in old.into_iter().zip(new).enumerate() {
        if before == after {
            continue;
        }
        let correction = after.inverse() * before;
        for mesh in &mut asset.meshes {
            if let Some(inverse_bind) = mesh.inverse_binds.get_mut(j) {
                // Keep rest_world * inverse_bind unchanged on this mesh.
                *inverse_bind = correction * *inverse_bind;
            }
        }
    }
    Ok(())
}

pub fn set_inverse_bind(asset: &mut Asset, mesh: usize, joint: usize, matrix: Mat4) -> Result<()> {
    if joint >= asset.bones.len() {
        return Err("unknown joint".into());
    }
    if asset.meshes[mesh].weights.is_empty() {
        return Err("cannot set inverse bind on an unbound mesh".into());
    }
    if !matrix.is_finite()
        || matrix.row(3) != glam::Vec4::W
        || matrix.determinant() == 0.
        || !matrix.inverse().is_finite()
    {
        return Err("inverse bind must be a finite, invertible affine matrix".into());
    }
    if asset.meshes[mesh].inverse_binds.is_empty() {
        asset.meshes[mesh].inverse_binds = asset
            .bind_matrices()
            .into_iter()
            .map(|m| m.inverse())
            .collect();
    }
    asset.meshes[mesh].inverse_binds[joint] = matrix;
    Ok(())
}
