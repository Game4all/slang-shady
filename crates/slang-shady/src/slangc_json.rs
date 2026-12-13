//! This module implements DTOs to parse the reflection metadata JSON that `slangc` produces.

use std::num::NonZeroU32;

use serde::Deserialize;

use crate::{
    error::UnsupportedType,
    types::{
        Attribute, AttributeArg, Binding, BindingKind, EntryPoint, ImmediateUsageInfo, SampleType,
        ShaderReflection, ShaderStage, StorageAccess, TextureDimension, VertexFormat, VertexInput,
    },
};

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub(crate) struct SlangReflection {
    parameters: Vec<VarLayout>,
    entry_points: Vec<EntryPointJson>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct VarLayout {
    name: String,
    binding: Option<JsonBinding>,
    bindings: Vec<JsonBinding>,
    #[serde(rename = "type")]
    ty: TypeLayout,
    semantic_name: Option<String>,
    user_attribs: Vec<AttributeJson>,
}

/// [`Attribute`] as the json spells it.
#[derive(Debug, Deserialize)]
struct AttributeJson {
    name: String,
    #[serde(default)]
    arguments: Vec<AttributeArgJson>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AttributeArgJson {
    Int(i64),
    Float(f64),
    String(String),
}

impl From<&AttributeJson> for Attribute {
    fn from(json: &AttributeJson) -> Self {
        Attribute {
            name: json.name.clone(),
            arguments: json
                .arguments
                .iter()
                .map(|arg| match arg {
                    AttributeArgJson::Int(v) => AttributeArg::Int(*v),
                    AttributeArgJson::Float(v) => AttributeArg::Float(*v),
                    AttributeArgJson::String(v) => AttributeArg::String(v.clone()),
                })
                .collect(),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct TypeLayout {
    kind: String,
    base_shape: Option<String>,
    access: Option<String>,
    /// Texture array. `kind == "array"` is an array of any resource.
    array: bool,
    multisample: bool,
    combined: bool,
    element_count: Option<u32>,
    scalar_type: Option<String>,
    element_type: Option<Box<TypeLayout>>,
    result_type: Option<Box<TypeLayout>>,
    fields: Vec<VarLayout>,
    element_var_layout: Option<Box<VarLayout>>,
    container_var_layout: Option<Box<VarLayout>>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct JsonBinding {
    kind: String,
    index: u32,
    space: u32,
    offset: u32,
    size: u32,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct EntryPointJson {
    name: String,
    stage: String,
    parameters: Vec<VarLayout>,
    thread_group_size: Option<[u32; 3]>,
}

pub(crate) fn parse(json: &str) -> Result<SlangReflection, serde_json::Error> {
    serde_json::from_str(json)
}

impl SlangReflection {
    pub(crate) fn flatten(&self) -> Result<ShaderReflection, UnsupportedType> {
        let mut out = ShaderReflection::default();
        let mut immediate_size = 0;

        for param in &self.parameters {
            let Some(binding) = &param.binding else {
                continue;
            };
            match binding.kind.as_str() {
                "descriptorTableSlot" => {
                    visit_var(&mut out, &param.name, param, binding.space, 0)?;
                }
                "subElementRegisterSpace" if param.ty.kind == "parameterBlock" => {
                    visit_block(&mut out, param, binding.index)?;
                }
                "pushConstantBuffer" => {
                    let size = push_constant_size(&param.ty);
                    immediate_size = immediate_size.max(size.next_multiple_of(4));
                }
                "uniform" => out.has_global_uniforms = true,
                other => {
                    return Err(build_unsupported(
                        &param.name,
                        format!("unhandled binding kind `{other}`"),
                    ));
                }
            }
        }

        for entry in &self.entry_points {
            let stage = match entry.stage.as_str() {
                "vertex" => Some(ShaderStage::Vertex),
                "fragment" | "pixel" => Some(ShaderStage::Fragment),
                "compute" => Some(ShaderStage::Compute),
                _ => None,
            };
            if stage.is_some() {
                let size = uniform_params_size(&entry.parameters);
                immediate_size = immediate_size.max(size.next_multiple_of(4));
            }

            let mut vertex_inputs = Vec::new();
            if stage == Some(ShaderStage::Vertex) {
                for param in &entry.parameters {
                    collect_vertex_inputs(param, 0, &mut vertex_inputs)?;
                }
                vertex_inputs.sort_by_key(|input| input.location);
            }
            out.entry_points.insert(
                entry.name.clone(),
                EntryPoint {
                    stage,
                    workgroup_size: entry.thread_group_size.unwrap_or([1, 1, 1]),
                    vertex_inputs,
                    used_bindings: None,
                },
            );
        }

        // the json lists the globals for every entry point, used or not: only the SPIR-V has stages
        out.immediates = (immediate_size > 0).then(|| ImmediateUsageInfo {
            size: immediate_size,
            stages: Default::default(),
        });
        Ok(out)
    }
}

fn build_unsupported(name: &str, detail: impl Into<String>) -> UnsupportedType {
    UnsupportedType {
        name: name.to_owned(),
        detail: detail.into(),
    }
}

fn push_constant_size(ty: &TypeLayout) -> u32 {
    let element = ty.element_var_layout.as_deref();
    if let Some(binding) = element.and_then(|e| e.binding.as_ref()) {
        return binding.size;
    }
    // fall back to the extent of the fields
    let fields = element.map_or(&[][..], |e| &e.ty.fields);
    fields
        .iter()
        .filter_map(|f| f.binding.as_ref())
        .map(|b| b.offset + b.size)
        .max()
        .unwrap_or(0)
}

/// Bytes taken by an entry point's `uniform` parameters, which slangc puts in push constants.
fn uniform_params_size(params: &[VarLayout]) -> u32 {
    params
        .iter()
        // a struct mixing data and resources lists several bindings
        .flat_map(|p| p.binding.iter().chain(&p.bindings))
        .filter(|b| b.kind == "uniform")
        .map(|b| b.offset + b.size)
        .max()
        .unwrap_or(0)
}

/// `set` holds the var's bindings. `offset` is added to nested binding indices.
fn visit_var(
    out: &mut ShaderReflection,
    path: &str,
    var: &VarLayout,
    set: u32,
    offset: u32,
) -> Result<(), UnsupportedType> {
    let binding = var.binding.as_ref();
    let kind = binding.map_or("", |b| b.kind.as_str());

    match kind {
        // ordinary data, in a buffer with its own binding
        "uniform" => Ok(()),
        "descriptorTableSlot" => {
            let slot = offset + binding.map_or(0, |b| b.index);
            if var.ty.kind == "struct" {
                for field in &var.ty.fields {
                    let field_path = format!("{path}.{}", field.name);
                    visit_var(out, &field_path, field, set, slot)?;
                }
                return Ok(());
            }
            emit(out, path, set, slot, &var.ty, &var.user_attribs)
        }
        other => Err(build_unsupported(
            path,
            format!("unhandled binding kind `{other}` inside a struct"),
        )),
    }
}

/// A `ParameterBlock` is its own set, with an implicit uniform buffer first if it has plain data.
fn visit_block(
    out: &mut ShaderReflection,
    param: &VarLayout,
    set: u32,
) -> Result<(), UnsupportedType> {
    let path = &param.name;
    let container = param.ty.container_var_layout.as_deref();
    let element = param
        .ty
        .element_var_layout
        .as_deref()
        .ok_or_else(|| build_unsupported(path, "parameter block without an element layout"))?;

    let slot_of = |bindings: &[JsonBinding]| {
        bindings
            .iter()
            .find(|b| b.kind == "descriptorTableSlot")
            .map(|b| b.index)
    };

    if let Some(index) = container.and_then(|c| slot_of(&c.bindings)) {
        let ubo = TypeLayout {
            kind: "constantBuffer".into(),
            ..Default::default()
        };
        emit(out, path, set, index, &ubo, &param.user_attribs)?;
    }

    let start = slot_of(&element.bindings).unwrap_or(0);
    for field in &element.ty.fields {
        let field_path = format!("{path}.{}", field.name);
        if field.ty.kind == "parameterBlock" {
            return Err(build_unsupported(&field_path, "nested parameter blocks"));
        }
        visit_var(out, &field_path, field, set, start)?;
    }
    Ok(())
}

fn emit(
    out: &mut ShaderReflection,
    path: &str,
    set: u32,
    binding: u32,
    ty: &TypeLayout,
    attributes: &[AttributeJson],
) -> Result<(), UnsupportedType> {
    let (ty, count) = if ty.kind == "array" {
        let count = match ty.element_count {
            Some(0) | None => {
                return Err(build_unsupported(path, "unbounded resource arrays"));
            }
            Some(count) => count,
        };
        let element = ty
            .element_type
            .as_deref()
            .ok_or_else(|| build_unsupported(path, "array without an element type"))?;
        if element.kind == "array" {
            return Err(build_unsupported(path, "arrays of arrays"));
        }
        (element, NonZeroU32::new(count))
    } else {
        (ty, None)
    };

    out.bindings.push(Binding {
        name: path.to_owned(),
        set,
        binding,
        count,
        kind: binding_kind(path, ty)?,
        attributes: attributes.iter().map(Attribute::from).collect(),
    });
    Ok(())
}

fn binding_kind(path: &str, ty: &TypeLayout) -> Result<BindingKind, UnsupportedType> {
    match ty.kind.as_str() {
        "constantBuffer" => Ok(BindingKind::UniformBuffer),
        "samplerState" => Ok(BindingKind::Sampler { comparison: false }),
        "resource" if ty.combined => combined_kind(path, ty),
        "resource" => {
            let shape = ty.base_shape.as_deref().unwrap_or("");
            match shape {
                "structuredBuffer" | "byteAddressBuffer" => {
                    let read_only = matches!(ty.access.as_deref(), None | Some("read"));
                    Ok(BindingKind::StorageBuffer { read_only })
                }
                "texture1D" | "texture2D" | "texture3D" | "textureCube" => {
                    texture_kind(path, shape, ty)
                }
                other => Err(build_unsupported(path, format!("resource shape `{other}`"))),
            }
        }
        other => Err(build_unsupported(path, format!("type kind `{other}`"))),
    }
}

fn combined_kind(path: &str, ty: &TypeLayout) -> Result<BindingKind, UnsupportedType> {
    let shape = ty.base_shape.as_deref().unwrap_or("");
    match texture_kind(path, shape, ty)? {
        BindingKind::Texture {
            dimension,
            sample_type,
            multisampled,
        } => Ok(BindingKind::CombinedImageSampler {
            dimension,
            sample_type,
            multisampled,
        }),
        _ => Err(build_unsupported(path, "combined storage textures")),
    }
}

fn texture_kind(path: &str, shape: &str, ty: &TypeLayout) -> Result<BindingKind, UnsupportedType> {
    use TextureDimension as Dim;

    let dimension = match (shape, ty.array) {
        ("texture1D", false) => Dim::D1,
        ("texture2D", false) => Dim::D2,
        ("texture2D", true) => Dim::D2Array,
        ("texture3D", false) => Dim::D3,
        ("textureCube", false) => Dim::Cube,
        ("textureCube", true) => Dim::CubeArray,
        (shape, array) => {
            let array = if array { " array" } else { "" };
            return Err(build_unsupported(path, format!("{shape}{array} textures")));
        }
    };

    // any access qualifier means a read-write texture, plain textures don't have one
    if ty.access.is_some() {
        return Ok(BindingKind::StorageTexture {
            dimension,
            format: None,
            access: StorageAccess::ReadWrite,
        });
    }

    let sample_type = match scalar_type(ty.result_type.as_deref()) {
        Some("int32") => SampleType::Sint,
        Some("uint32") => SampleType::Uint,
        // multisampled float textures can't be filtered
        _ => SampleType::Float {
            filterable: !ty.multisample,
        },
    };
    Ok(BindingKind::Texture {
        dimension,
        sample_type,
        multisampled: ty.multisample,
    })
}

/// The scalar type name of a scalar or vector.
fn scalar_type(ty: Option<&TypeLayout>) -> Option<&str> {
    let ty = ty?;
    match ty.kind.as_str() {
        "scalar" => ty.scalar_type.as_deref(),
        "vector" => scalar_type(ty.element_type.as_deref()),
        _ => None,
    }
}

/// Struct field locations are relative to the struct, so `base` accumulates them.
fn collect_vertex_inputs(
    var: &VarLayout,
    base: u32,
    out: &mut Vec<VertexInput>,
) -> Result<(), UnsupportedType> {
    let Some(binding) = var.binding.as_ref().filter(|b| b.kind == "varyingInput") else {
        return Ok(());
    };
    if var
        .semantic_name
        .as_deref()
        .is_some_and(|s| s.get(..3).is_some_and(|p| p.eq_ignore_ascii_case("SV_")))
    {
        return Ok(());
    }

    let location = base + binding.index;
    if var.ty.kind == "struct" {
        for field in &var.ty.fields {
            collect_vertex_inputs(field, location, out)?;
        }
        return Ok(());
    }

    out.push(VertexInput {
        name: var.name.clone(),
        location,
        format: vertex_format(&var.name, &var.ty)?,
    });
    Ok(())
}

fn vertex_format(name: &str, ty: &TypeLayout) -> Result<VertexFormat, UnsupportedType> {
    use VertexFormat as F;

    let (scalar, count) = match ty.kind.as_str() {
        "scalar" => (ty.scalar_type.as_deref(), 1),
        "vector" => (scalar_type(Some(ty)), ty.element_count.unwrap_or(0)),
        _ => (None, 0),
    };

    let format = match (scalar, count) {
        (Some("float32"), 1) => F::Float32,
        (Some("float32"), 2) => F::Float32x2,
        (Some("float32"), 3) => F::Float32x3,
        (Some("float32"), 4) => F::Float32x4,
        (Some("uint32"), 1) => F::Uint32,
        (Some("uint32"), 2) => F::Uint32x2,
        (Some("uint32"), 3) => F::Uint32x3,
        (Some("uint32"), 4) => F::Uint32x4,
        (Some("int32"), 1) => F::Sint32,
        (Some("int32"), 2) => F::Sint32x2,
        (Some("int32"), 3) => F::Sint32x3,
        (Some("int32"), 4) => F::Sint32x4,
        (Some("float16"), 2) => F::Float16x2,
        (Some("float16"), 4) => F::Float16x4,
        _ => {
            return Err(build_unsupported(
                name,
                "vertex input type, pass explicit vertex buffer layouts instead",
            ));
        }
    };
    Ok(format)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(json: &str) -> ShaderReflection {
        parse(json).unwrap().flatten().unwrap()
    }

    fn binding<'a>(module: &'a ShaderReflection, name: &str) -> &'a Binding {
        module
            .bindings
            .iter()
            .find(|b| b.name == name)
            .unwrap_or_else(|| panic!("no binding named {name}"))
    }

    fn one_param(json: &str) -> ShaderReflection {
        load(&format!(r#"{{ "parameters": [ {json} ] }}"#))
    }

    #[test]
    fn resource_arrays_carry_their_count() {
        let module = one_param(
            r#"{ "name": "textures", "binding": { "kind": "descriptorTableSlot", "index": 2 },
                 "type": { "kind": "array", "elementCount": 4,
                           "elementType": { "kind": "resource", "baseShape": "texture2D" } } }"#,
        );
        let textures = binding(&module, "textures");
        assert_eq!(textures.count, NonZeroU32::new(4));
        assert!(matches!(textures.kind, BindingKind::Texture { .. }));
    }

    #[test]
    fn combined_image_samplers_are_one_binding() {
        let module = one_param(
            r#"{ "name": "t", "binding": { "kind": "descriptorTableSlot", "index": 0 },
                 "type": { "kind": "array", "elementCount": 2, "elementType":
                     { "kind": "resource", "baseShape": "texture2D", "array": true, "combined": true } } }"#,
        );
        let t = binding(&module, "t");
        assert_eq!(t.count, NonZeroU32::new(2));
        assert_eq!(
            t.kind,
            BindingKind::CombinedImageSampler {
                dimension: TextureDimension::D2Array,
                sample_type: SampleType::Float { filterable: true },
                multisampled: false,
            }
        );
    }

    #[test]
    fn texture_shapes_and_sample_types() {
        use TextureDimension as Dim;
        let cases = [
            (
                r#""baseShape": "textureCube", "array": true"#,
                Dim::CubeArray,
                false,
            ),
            (r#""baseShape": "texture3D""#, Dim::D3, false),
            (
                r#""baseShape": "texture2D", "multisample": true"#,
                Dim::D2,
                true,
            ),
        ];
        for (shape, dimension, multisampled) in cases {
            let module = one_param(&format!(
                r#"{{ "name": "t", "binding": {{ "kind": "descriptorTableSlot", "index": 0 }},
                      "type": {{ "kind": "resource", {shape} }} }}"#
            ));
            match binding(&module, "t").kind {
                BindingKind::Texture {
                    dimension: got,
                    multisampled: ms,
                    sample_type,
                } => {
                    assert_eq!(got, dimension);
                    assert_eq!(ms, multisampled);
                    // multisampled float textures can't be filtered
                    assert_eq!(
                        sample_type,
                        SampleType::Float {
                            filterable: !multisampled
                        }
                    );
                }
                other => panic!("expected a texture, got {other:?}"),
            }
        }

        let module = one_param(
            r#"{ "name": "t", "binding": { "kind": "descriptorTableSlot", "index": 0 },
                 "type": { "kind": "resource", "baseShape": "texture2D",
                           "resultType": { "kind": "vector", "elementCount": 4,
                                           "elementType": { "kind": "scalar", "scalarType": "uint32" } } } }"#,
        );
        assert!(matches!(
            binding(&module, "t").kind,
            BindingKind::Texture {
                sample_type: SampleType::Uint,
                ..
            }
        ));
    }

    #[test]
    fn uniform_entry_point_parameters_are_immediates() {
        let module = load(
            r#"{ "entryPoints": [
                { "name": "cs", "stage": "compute", "parameters": [
                    { "name": "a", "binding": { "kind": "uniform", "offset": 0, "size": 4 } },
                    { "name": "s", "bindings": [
                        { "kind": "descriptorTableSlot", "index": 0 },
                        { "kind": "uniform", "offset": 16, "size": 6 } ] } ] },
                { "name": "vs", "stage": "vertex", "parameters": [
                    { "name": "pos", "binding": { "kind": "varyingInput" },
                      "type": { "kind": "scalar", "scalarType": "float32" } } ] }
            ] }"#,
        );
        assert_eq!(
            module.immediates,
            Some(ImmediateUsageInfo {
                size: 24,
                stages: Default::default()
            })
        );
    }

    #[test]
    fn unsupported_resources_are_reported_by_name() {
        for (ty, detail) in [
            (
                r#""kind": "resource", "baseShape": "texture2D", "combined": true, "access": "readWrite""#,
                "combined storage",
            ),
            (
                r#""kind": "resource", "baseShape": "textureBuffer""#,
                "textureBuffer",
            ),
            (
                r#""kind": "array", "elementCount": 0, "elementType": { "kind": "samplerState" }"#,
                "unbounded",
            ),
        ] {
            let json = format!(
                r#"{{ "parameters": [ {{ "name": "bad", "binding": {{ "kind": "descriptorTableSlot", "index": 0 }},
                                          "type": {{ {ty} }} }} ] }}"#
            );
            match parse(&json).unwrap().flatten() {
                Err(UnsupportedType { name, detail: d }) => {
                    assert_eq!(name, "bad");
                    assert!(d.contains(detail), "{d}");
                }
                other => panic!("expected an unsupported type error, got {other:?}"),
            }
        }
    }
}
