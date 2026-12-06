// SPDX-FileCopyrightText: 2013 Campbell Barton
// SPDX-FileCopyrightText: 2014 Bastien Montagne
// SPDX-License-Identifier: GPL-2.0-or-later
//! Static mesh layer layout adapted from Blender 4.5's fbx_data_mesh_elements.
//! FBX carries the LOD group and collision. GLB carries the complete PBR bindings.
use crate::model::{Asset, Mesh};
use fbxcel::{low::FbxVersion, write_v7400_binary, writer::v7400::binary::Writer};
use glam::Vec3;
use std::collections::BTreeMap;
use std::io::Cursor;

type Sink = Writer<Cursor<Vec<u8>>>;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn object(w: &mut Sink, kind: &str, id: i64, name: &str, class: &str) -> Result<()> {
    let mut attributes = w.new_node(kind)?;
    attributes.append_i64(id)?;
    attributes.append_string_direct(&format!("{name}\0\x01{kind}"))?;
    attributes.append_string_direct(class)?;
    Ok(())
}
fn axes(p: Vec3) -> [f64; 3] {
    [p.x as f64, -(p.z as f64), p.y as f64]
}

fn geometry(mut w: &mut Sink, m: &Mesh, pivot: Vec3, id: i64) -> Result<()> {
    object(w, "Geometry", id, &m.name, "Mesh")?;
    let (mut vertices, mut indices, mut normals, mut slots) = (vec![], vec![], vec![], vec![]);
    let mut coords = vec![Vec::new(); m.channels()];
    let color_count=m.faces.values().next().map_or(0,|f|f.colors.len());
    let mut colors=vec![Vec::new();color_count];
    let mut mapped = BTreeMap::new();
    for f in m.faces.values() {
        let normal = f.normal(&m.positions);
        for t in f.triangles(&m.positions)? {
            for (corner, i) in t.into_iter().enumerate() {
                let v = f.vertices[i];
                let index = *mapped.entry(v).or_insert_with(|| {
                    let index = vertices.len() / 3;
                    vertices.extend(axes((m.positions[v] - pivot) * 100.));
                    index
                });
                let index = i32::try_from(index)?;
                indices.push(if corner == 2 { !index } else { index });
                normals.extend(axes(f.normals.get(i).copied().unwrap_or(normal)));
                for (dst,ch) in colors.iter_mut().zip(&f.colors){dst.extend(ch[i].to_array().map(f64::from));}
                for (uv, ch) in coords.iter_mut().zip(&f.uv) {
                    uv.extend([ch[i].x as f64, 1. - ch[i].y as f64]);
                }
            }
            slots.push(i32::try_from(f.material)?);
        }
    }
    write_v7400_binary!(writer=w,tree={
        GeometryVersion:[124i32]{}
        Vertices:[vertices]{} PolygonVertexIndex:[indices]{}
        LayerElementNormal:[0i32]{Version:[101i32]{} Name:[""]{} MappingInformationType:["ByPolygonVertex"]{} ReferenceInformationType:["Direct"]{} Normals:[normals]{}}
        LayerElementMaterial:[0i32]{Version:[101i32]{} Name:[""]{} MappingInformationType:["ByPolygon"]{} ReferenceInformationType:["IndexToDirect"]{} Materials:[slots]{}}
    },)?;
    for (i, uv) in coords.into_iter().enumerate() {
        let index = i32::try_from(i)?;
        let count = i32::try_from(uv.len() / 2)?;
        write_v7400_binary!(writer=w,tree={
            LayerElementUV:[index]{Version:[101i32]{} Name:[format!("UV{i}")]{} MappingInformationType:["ByPolygonVertex"]{} ReferenceInformationType:["IndexToDirect"]{} UV:[uv]{} UVIndex:[(0..count).collect::<Vec<_>>()]{}}
        },)?;
    }
    for (i,color) in colors.into_iter().enumerate(){
        let index=i32::try_from(i)?;
        write_v7400_binary!(writer=w,tree={LayerElementColor:[index]{Version:[101i32]{} Name:[format!("Color{i}")]{} MappingInformationType:["ByPolygonVertex"]{} ReferenceInformationType:["Direct"]{} Colors:[color]{}}},)?;
    }
    for i in 0..m.channels().max(color_count).max(1) {
        w.new_node("Layer")?.append_i32(i32::try_from(i)?)?;
        write_v7400_binary!(writer=w,tree={Version:[100i32]{}},)?;
        if i == 0 {
            write_v7400_binary!(writer=w,tree={LayerElement:{Type:["LayerElementNormal"]{} TypedIndex:[0i32]{}} LayerElement:{Type:["LayerElementMaterial"]{} TypedIndex:[0i32]{}}},)?;
        }
        if i < color_count{
            write_v7400_binary!(writer=w,tree={LayerElement:{Type:["LayerElementColor"]{} TypedIndex:[i32::try_from(i).unwrap()]{}}},)?;
        }
        if i < m.channels() {
            write_v7400_binary!(writer=w,tree={LayerElement:{Type:["LayerElementUV"]{} TypedIndex:[i32::try_from(i).unwrap()]{}}},)?;
        }
        w.close_node()?;
    }
    w.close_node()?;
    Ok(())
}

pub fn export(asset: &Asset, base: &str) -> Result<Vec<u8>> {
    if asset.meshes.iter().any(|m| !m.weights.is_empty()) || !asset.bones.is_empty() {
        return Err("use GLB for skeletal assets".into());
    }
    let base_mesh = asset
        .meshes
        .iter()
        .find(|m| m.name == base)
        .ok_or("unknown base mesh")?;
    let mut levels = BTreeMap::from([(0usize, base_mesh)]);
    let mut hulls = vec![];
    for m in &asset.meshes {
        if m.name == base {
            continue;
        }
        if let Some(i) = m
            .name
            .strip_prefix(&format!("{base}_LOD"))
            .and_then(|s| s.parse::<usize>().ok())
        {
            if levels.insert(i, m).is_some() {
                return Err("duplicate LOD".into());
            }
        } else if jolteon_cpu::loaders::is_collision_hull_name(&m.name)
            && m.name[4..]
                .strip_prefix(base)
                .is_some_and(|s| s.is_empty() || s.starts_with('_'))
        {
            hulls.push(m)
        } else {
            return Err(format!("mesh '{}' is outside the LOD group for '{base}'", m.name).into());
        }
    }
    if levels.keys().copied().ne(0..levels.len()) {
        return Err("LOD numbers must be contiguous from zero".into());
    }
    let count = levels.len();
    // Interchange skips all non-mesh descendants of an FBX LOD group.
    // A single socket-bearing level can keep its native mesh parent.
    let grouped = count > 1 || asset.sockets.is_empty();
    let meshes: Vec<_> = levels.into_values().chain(hulls).collect();
    let mut w = Writer::new(Cursor::new(Vec::new()), FbxVersion::V7_4)?;
    // FBX SDK verifies the file ID and footer against the creation time.
    // Use the reproducible timestamp and matching identifiers from Blender's encoder.
    let file_id = vec![0x28u8,0xb3,0x2a,0xeb,0xb6,0x24,0xcc,0xc2,0xbf,0xc8,0xb0,0x2a,0xa9,0x2b,0xfc,0xf1];
    write_v7400_binary!(writer=w,tree={
        FBXHeaderExtension:{FBXHeaderVersion:[1003i32]{} FBXVersion:[7400i32]{} EncryptionType:[0i32]{}
            CreationTimeStamp:{Version:[1000i32]{} Year:[1970i32]{} Month:[1i32]{} Day:[1i32]{} Hour:[10i32]{} Minute:[0i32]{} Second:[0i32]{} Millisecond:[0i32]{}}
            Creator:["Jolteon"]{} SceneInfo:["GlobalInfo\0\x01SceneInfo","UserData"]{Type:["UserData"]{} Version:[100i32]{} MetaData:{Version:[100i32]{} Title:[""]{} Subject:[""]{} Author:[""]{} Keywords:[""]{} Revision:[""]{} Comment:[""]{}} Properties70:{}}
        }
        FileId:[file_id]{} CreationTime:["1970-01-01 10:00:00:000"]{} Creator:["Jolteon"]{}
        GlobalSettings:{Version:[1000i32]{} Properties70:{
            P:["UpAxis","int","Integer","",2i32]{} P:["UpAxisSign","int","Integer","",1i32]{}
            P:["FrontAxis","int","Integer","",1i32]{} P:["FrontAxisSign","int","Integer","",-1i32]{}
            P:["CoordAxis","int","Integer","",0i32]{} P:["CoordAxisSign","int","Integer","",1i32]{}
            P:["UnitScaleFactor","double","Number","",1.0f64]{}
        }}
        Documents:{Count:[1i32]{} Document:[1i64,"Scene","Scene"]{RootNode:[0i64]{}}}
        References:{} Definitions:{Version:[100i32]{} Count:[(meshes.len()*2+asset.materials.len()+1+2*usize::from(grouped)+2*asset.sockets.len())as i32]{}
            ObjectType:["GlobalSettings"]{Count:[1i32]{}}
            ObjectType:["Geometry"]{Count:[meshes.len()as i32]{}}
            ObjectType:["Model"]{Count:[(meshes.len()+usize::from(grouped)+asset.sockets.len())as i32]{}}
            ObjectType:["NodeAttribute"]{Count:[(usize::from(grouped)+asset.sockets.len())as i32]{}}
            ObjectType:["Material"]{Count:[asset.materials.len()as i32]{}}
        }
    },)?;
    w.new_node("Objects")?;
    if grouped {
        object(&mut w, "Model", 2, base, "LodGroup")?;
        write_v7400_binary!(writer=w,tree={Version:[232i32]{} Properties70:{}},)?;
        w.close_node()?;
        object(
            &mut w,
            "NodeAttribute",
            3,
            base,
            "LodGroup",
        )?;
        write_v7400_binary!(writer=w,tree={TypeFlags:["LODGroup"]{} Properties70:{}},)?;
        w.close_node()?;
    }
    let material_id = |i: usize| 4 + i as i64;
    for (i, mat) in asset.materials.iter().enumerate() {
        object(&mut w, "Material", material_id(i), &mat.name, "")?;
        write_v7400_binary!(writer=w,tree={Version:[102i32]{} ShadingModel:["phong"]{} Properties70:{P:["DiffuseColor","Color","","A",mat.color[0] as f64,mat.color[1] as f64,mat.color[2] as f64]{}}},)?;
        w.close_node()?;
    }
    let model_id = |i: usize| material_id(asset.materials.len()) + 2 * i as i64;
    for (i, m) in meshes.iter().enumerate() {
        let id = model_id(i);
        geometry(&mut w, m, asset.pivot, id + 1)?;
        // Interchange matches named collision to the LOD group display label.
        let model_name = if grouped && i == 0 { format!("{base}_LOD0") } else { m.name.clone() };
        object(&mut w, "Model", id, &model_name, "Mesh")?;
        write_v7400_binary!(writer=w,tree={Version:[232i32]{} Properties70:{} Culling:["CullingOff"]{}},)?;
        w.close_node()?;
    }
    for (i,(name,socket)) in asset.sockets.iter().enumerate(){
        let id=model_id(meshes.len()+i);
        let label=format!("SOCKET_{name}");
        object(&mut w,"NodeAttribute",id+1,&label,"Null")?;
        write_v7400_binary!(writer=w,tree={TypeFlags:["Null"]{} Properties70:{}},)?;
        w.close_node()?;
        object(&mut w,"Model",id,&label,"Null")?;
        let t=axes((socket.translation-asset.pivot)*100.);
        let basis=glam::Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        let r=basis*socket.rotation*basis.conjugate();
        let (z,y,x)=r.to_euler(glam::EulerRot::ZYX);
        let scale=socket.scale;
        write_v7400_binary!(writer=w,tree={Version:[232i32]{} Properties70:{
            P:["Lcl Translation","Lcl Translation","","A",t[0],t[1],t[2]]{}
            P:["Lcl Rotation","Lcl Rotation","","A",x.to_degrees() as f64,y.to_degrees() as f64,z.to_degrees() as f64]{}
            P:["Lcl Scaling","Lcl Scaling","","A",scale.x as f64,scale.z as f64,scale.y as f64]{}
        }},)?;
        w.close_node()?;
    }
    w.close_node()?;
    w.new_node("Connections")?;
    let socket_parent = if grouped { 0 } else { model_id(0) };
    for i in 0..asset.sockets.len(){
        write_v7400_binary!(writer=w,tree={C:["OO",model_id(meshes.len()+i),socket_parent]{} C:["OO",model_id(meshes.len()+i)+1,model_id(meshes.len()+i)]{}},)?;
    }
    if grouped {
        write_v7400_binary!(writer=w,tree={C:["OO",2i64,0i64]{} C:["OO",3i64,2i64]{}},)?;
    }
    for i in 0..meshes.len() {
        let id = model_id(i);
        let parent = if grouped && i < count { 2i64 } else { 0i64 };
        write_v7400_binary!(writer=w,tree={C:["OO",id,parent]{} C:["OO",id+1,id]{}},)?;
        for j in 0..asset.materials.len() {
            write_v7400_binary!(writer=w,tree={C:["OO",material_id(j),id]{}},)?;
        }
    }
    w.close_node()?;
    Ok(w.finalize(&fbxcel::writer::v7400::binary::FbxFooter{unknown1:Some(&[0xfa,0xbc,0xab,0x09,0xd0,0xc8,0xd4,0x66,0xb1,0x76,0xfb,0x83,0x1c,0xf7,0x26,0x7e]),..Default::default()})?.into_inner())
}
