//! This module parses the reflection metadata JSON that `slangc` produces into what it declares:
//! flattened bindings, and entry points.

use std::num::NonZeroU32;

use serde::Deserialize;

use crate::{
    error::{ReflectionError, UnsupportedType},
    types::{
        Attribute, AttributeArgument, BindingCardinality, PushConstantBlock, PushConstantField,
        SampleType, ShaderStage, Slot, TextureDimension, VertexFormat, VertexInput,
    },
};

#[derive(Debug, Default)]
pub(crate) struct SlangcInfo {
    pub bindings: Vec<SlangcBinding>,
    /// Whether there are loose `uniform` globals.
    pub has_loose_globals: bool,
    // FIXME: trust this slot once slangc reports it right
    // https://github.com/shader-slang/slang/issues/14013
    /// The binding slot for the implict uniform buffer slang creates that
    /// contains all loose uniforms.
    pub loose_globals_slot: Option<Slot>,
    pub entry_points: Vec<SlangcEntryPoint>,
}

/// A [`Binding`](crate::types::Binding) as the json describes it.
#[derive(Debug)]
pub(crate) struct SlangcBinding {
    pub name: String,
    pub slot: Slot,
    pub cardinality: BindingCardinality,
    pub kind: SlangcBindingKind,
    pub attributes: Vec<Attribute>,
    /// Declared at global scope, outside of a parameter block.
    pub is_global: bool,
}

/// The kind of a [`SlangcBinding`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum SlangcBindingKind {
    UniformBuffer,
    StorageBuffer {
        read_only: bool,
    },
    Sampler,
    Texture {
        dimension: TextureDimension,
        sample_type: SampleType,
        multisampled: bool,
    },
    CombinedImageSampler {
        dimension: TextureDimension,
        sample_type: SampleType,
        multisampled: bool,
    },
    StorageTexture {
        dimension: TextureDimension,
    },
}

#[derive(Debug)]
pub(crate) struct SlangcEntryPoint {
    pub name: String,
    pub stage: Option<ShaderStage>,
    pub workgroup_size: [u32; 3],
    /// In location order.
    pub vertex_inputs: Vec<VertexInput>,
    /// The block the entry point has if it uses push constants.
    pub push_constants: Option<PushConstantBlock>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct SlangReflection {
    parameters: Vec<VarLayout>,
    global_scope: Option<ScopeJson>,
    entry_points: Vec<EntryPointJson>,
}

/// How the global scope is laid out. Its `parameters` repeat the top level ones.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct ScopeJson {
    /// `constantBuffer` if the loose globals are gathered into an implicit buffer, else `none`.
    kind: String,
    /// The implicit buffer's own binding.
    binding: Option<JsonBinding>,
    bindings: Vec<JsonBinding>,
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
                    AttributeArgJson::Int(v) => AttributeArgument::Int(*v),
                    AttributeArgJson::Float(v) => AttributeArgument::Float(*v),
                    AttributeArgJson::String(v) => AttributeArgument::String(v.clone()),
                })
                .collect(),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct TypeLayout {
    kind: String,
    /// Attributes on a struct's declaration.
    user_attribs: Vec<AttributeJson>,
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

pub(crate) fn parse_slangc_metadata(json: &str) -> Result<SlangcInfo, ReflectionError> {
    let reflection: SlangReflection = serde_json::from_str(json)?;
    Ok(reflection.flatten()?)
}

impl SlangReflection {
    fn flatten(&self) -> Result<SlangcInfo, UnsupportedType> {
        let mut out = SlangcInfo::default();
        // the `[[vk::push_constant]]` block, the biggest one if there are several
        let mut global_block: Option<PushConstantBlock> = None;

        for param in &self.parameters {
            let Some(binding) = &param.binding else {
                continue;
            };
            match binding.kind.as_str() {
                "descriptorTableSlot" => {
                    let first = out.bindings.len();
                    visit_var(&mut out.bindings, &param.name, param, binding.space, 0)?;
                    for added in &mut out.bindings[first..] {
                        added.is_global = true;
                    }
                }
                "subElementRegisterSpace" if param.ty.kind == "parameterBlock" => {
                    visit_block(&mut out.bindings, param, binding.index)?;
                }
                "pushConstantBuffer" => {
                    let size = push_constant_size(&param.ty);
                    if global_block.as_ref().is_none_or(|b| b.size < size) {
                        global_block = Some(push_constant_block(param, size));
                    }
                }
                // a loose global, their buffer isn't described
                "uniform" => out.has_loose_globals = true,
                other => {
                    return Err(build_unsupported(
                        &param.name,
                        format!("unhandled binding kind `{other}`"),
                    ));
                }
            }
        }

        // Loose global uniform buffer handling
        if let Some(scope) = &self.global_scope
            && scope.kind == "constantBuffer"
        {
            out.has_loose_globals = true;
            // FIXME: See https://github.com/shader-slang/slang/issues/14013
            // The slot can be wrong, the json still says 0 when an explicit binding takes
            // slot 0 or `-fvk-bind-globals` moves the buffer
            out.loose_globals_slot = scope
                .binding
                .iter()
                .chain(&scope.bindings)
                .find(|b| b.kind == "descriptorTableSlot")
                .map(|b| (b.space, b.index));
        }

        for entry in &self.entry_points {
            let stage = match entry.stage.as_str() {
                "vertex" => Some(ShaderStage::Vertex),
                "fragment" | "pixel" => Some(ShaderStage::Fragment),
                "compute" => Some(ShaderStage::Compute),
                _ => None,
            };
            let mut push_constants = None;
            if stage.is_some() {
                let size = uniform_params_size(&entry.parameters);
                // Vulkan has one block per entry point: its own `uniform` parameters, or else the
                // global block, which the json lists for every entry point whether it uses it or not
                push_constants = if size > 0 {
                    Some(uniform_params_block(&entry.parameters, size))
                } else {
                    global_block.clone()
                };
            }

            let mut vertex_inputs = Vec::new();
            if stage == Some(ShaderStage::Vertex) {
                for param in &entry.parameters {
                    collect_vertex_inputs(param, 0, &mut vertex_inputs)?;
                }
                vertex_inputs.sort_by_key(|input| input.location);
            }
            out.entry_points.push(SlangcEntryPoint {
                name: entry.name.clone(),
                stage,
                workgroup_size: entry.thread_group_size.unwrap_or([1, 1, 1]),
                vertex_inputs,
                push_constants,
            });
        }

        Ok(out)
    }
}

fn build_unsupported(name: &str, detail: impl Into<String>) -> UnsupportedType {
    UnsupportedType {
        name: name.to_owned(),
        detail: detail.into(),
    }
}

/// The `uniform` binding of a var, which has the offset and size in the push constants.
fn uniform_binding(var: &VarLayout) -> Option<&JsonBinding> {
    var.binding
        .iter()
        .chain(&var.bindings)
        .find(|b| b.kind == "uniform")
}

/// The attributes on the declaration of a struct type, none for other types.
fn struct_attributes(ty: &TypeLayout) -> Vec<Attribute> {
    if ty.kind == "struct" {
        ty.user_attribs.iter().map(Attribute::from).collect()
    } else {
        Vec::new()
    }
}

/// The block of a `[[vk::push_constant]]` variable, with its offsets from the block's start.
fn push_constant_block(param: &VarLayout, size: u32) -> PushConstantBlock {
    let element = param.ty.element_var_layout.as_deref().map(|e| &e.ty);
    let element = element.or(param.ty.element_type.as_deref());

    let mut fields = Vec::new();
    for field in element.map_or(&[][..], |e| &e.fields) {
        let path = format!("{}.{}", param.name, field.name);
        collect_fields(field, &path, 0, &mut fields);
    }
    PushConstantBlock {
        size: size.next_multiple_of(4),
        attributes: element.map_or_else(Vec::new, struct_attributes),
        fields,
    }
}

/// The block that an entry point's `uniform` parameters make, they have their own offsets.
fn uniform_params_block(params: &[VarLayout], size: u32) -> PushConstantBlock {
    let mut fields = Vec::new();
    for param in params {
        collect_fields(param, &param.name, 0, &mut fields);
    }
    let mut attributes = Vec::new();
    for attribute in params
        .iter()
        .filter(|p| uniform_binding(p).is_some())
        .flat_map(|p| struct_attributes(&p.ty))
    {
        // parameters of the same struct type repeat its attributes
        if !attributes.contains(&attribute) {
            attributes.push(attribute);
        }
    }
    PushConstantBlock {
        size: size.next_multiple_of(4),
        attributes,
        fields,
    }
}

/// Adds the leaves of `var` to `out`, whose `uniform` offset is relative to `parent_offset`. A
/// leaf only has its own attributes, not the ones of the structs holding it. Resources, which the
/// push constants don't hold, are skipped.
fn collect_fields(
    var: &VarLayout,
    path: &str,
    parent_offset: u32,
    out: &mut Vec<PushConstantField>,
) {
    let Some(binding) = uniform_binding(var) else {
        return;
    };
    let offset = parent_offset + binding.offset;

    if var.ty.kind == "struct" {
        for field in &var.ty.fields {
            let field_path = format!("{path}.{}", field.name);
            collect_fields(field, &field_path, offset, out);
        }
    } else {
        out.push(PushConstantField {
            name: path.to_owned(),
            offset,
            size: binding.size,
            attributes: var.user_attribs.iter().map(Attribute::from).collect(),
        });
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
    out: &mut Vec<SlangcBinding>,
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
    out: &mut Vec<SlangcBinding>,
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
    out: &mut Vec<SlangcBinding>,
    path: &str,
    set: u32,
    binding: u32,
    ty: &TypeLayout,
    attributes: &[AttributeJson],
) -> Result<(), UnsupportedType> {
    let (ty, cardinality) = if ty.kind == "array" {
        let Some(count) = ty.element_count else {
            return Err(build_unsupported(path, "array without an element count"));
        };

        // slangc writes an array without a length as one of 0 elements
        let cardinality = NonZeroU32::new(count)
            .map_or(BindingCardinality::Unbounded, BindingCardinality::Bounded);

        let element = ty
            .element_type
            .as_deref()
            .ok_or_else(|| build_unsupported(path, "array without an element type"))?;

        if element.kind == "array" {
            return Err(build_unsupported(path, "arrays of arrays"));
        }

        (element, cardinality)
    } else {
        (ty, BindingCardinality::Single)
    };

    out.push(SlangcBinding {
        name: path.to_owned(),
        slot: (set, binding),
        cardinality,
        kind: binding_kind(path, ty)?,
        attributes: attributes.iter().map(Attribute::from).collect(),
        is_global: false,
    });
    Ok(())
}

fn binding_kind(path: &str, ty: &TypeLayout) -> Result<SlangcBindingKind, UnsupportedType> {
    match ty.kind.as_str() {
        "constantBuffer" => Ok(SlangcBindingKind::UniformBuffer),
        "samplerState" => Ok(SlangcBindingKind::Sampler),
        "resource" if ty.combined => combined_kind(path, ty),
        "resource" => {
            let shape = ty.base_shape.as_deref().unwrap_or("");
            match shape {
                "structuredBuffer" | "byteAddressBuffer" => {
                    let read_only = matches!(ty.access.as_deref(), None | Some("read"));
                    Ok(SlangcBindingKind::StorageBuffer { read_only })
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

fn combined_kind(path: &str, ty: &TypeLayout) -> Result<SlangcBindingKind, UnsupportedType> {
    let shape = ty.base_shape.as_deref().unwrap_or("");
    match texture_kind(path, shape, ty)? {
        SlangcBindingKind::Texture {
            dimension,
            sample_type,
            multisampled,
        } => Ok(SlangcBindingKind::CombinedImageSampler {
            dimension,
            sample_type,
            multisampled,
        }),
        _ => Err(build_unsupported(path, "combined storage textures")),
    }
}

fn texture_kind(
    path: &str,
    shape: &str,
    ty: &TypeLayout,
) -> Result<SlangcBindingKind, UnsupportedType> {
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
        return Ok(SlangcBindingKind::StorageTexture { dimension });
    }

    let sample_type = match scalar_type(ty.result_type.as_deref()) {
        Some("int32") => SampleType::Sint,
        Some("uint32") => SampleType::Uint,
        // multisampled float textures can't be filtered
        _ => SampleType::Float {
            filterable: !ty.multisample,
        },
    };
    Ok(SlangcBindingKind::Texture {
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

    fn load(json: &str) -> SlangcInfo {
        parse_slangc_metadata(json).unwrap()
    }

    fn binding<'a>(info: &'a SlangcInfo, name: &str) -> &'a SlangcBinding {
        info.bindings
            .iter()
            .find(|b| b.name == name)
            .unwrap_or_else(|| panic!("no binding named {name}"))
    }

    /// The push constant block of an entry point, if it has one.
    fn push_constants<'a>(info: &'a SlangcInfo, entry: &str) -> Option<&'a PushConstantBlock> {
        info.entry_points
            .iter()
            .find(|e| e.name == entry)
            .unwrap_or_else(|| panic!("no entry point named {entry}"))
            .push_constants
            .as_ref()
    }

    fn block<'a>(info: &'a SlangcInfo, entry: &str) -> &'a PushConstantBlock {
        push_constants(info, entry).unwrap_or_else(|| panic!("{entry} has no push constants"))
    }

    fn one_param(json: &str) -> SlangcInfo {
        load(&format!(r#"{{ "parameters": [ {json} ] }}"#))
    }

    #[test]
    fn the_global_scope_tells_where_the_loose_globals_are() {
        let scope = |json: &str| {
            let info = load(&format!(r#"{{ "globalScope": {json} }}"#));
            (info.has_loose_globals, info.loose_globals_slot)
        };
        assert_eq!(
            scope(
                r#"{ "kind": "constantBuffer",
                     "binding": { "kind": "descriptorTableSlot", "index": 2 } }"#
            ),
            (true, Some((0, 2)))
        );
        assert_eq!(
            scope(
                r#"{ "kind": "constantBuffer",
                     "binding": { "kind": "descriptorTableSlot", "space": 1, "index": 3 } }"#
            ),
            (true, Some((1, 3)))
        );
        // not a descriptor, there is no slot to take
        assert_eq!(
            scope(
                r#"{ "kind": "constantBuffer",
                     "binding": { "kind": "constantBuffer", "index": 0 } }"#
            ),
            (true, None)
        );
        assert_eq!(scope(r#"{ "kind": "none" }"#), (false, None));
    }

    #[test]
    fn older_slangc_has_no_global_scope() {
        let module = one_param(r#"{ "name": "time", "binding": { "kind": "uniform" } }"#);
        assert!(module.has_loose_globals);
        assert_eq!(module.loose_globals_slot, None);
    }

    #[test]
    fn a_global_struct_mixing_data_and_resources_has_loose_globals() {
        // it lists several bindings, so the parameters alone don't tell
        let module = load(
            r#"{ "parameters": [ { "name": "s", "bindings": [
                     { "kind": "descriptorTableSlot", "index": 1 },
                     { "kind": "uniform", "offset": 0, "size": 4 } ] } ],
                 "globalScope": { "kind": "constantBuffer",
                     "binding": { "kind": "descriptorTableSlot", "index": 0 } } }"#,
        );
        assert!(module.has_loose_globals);
        assert_eq!(module.loose_globals_slot, Some((0, 0)));
    }

    #[test]
    fn resource_arrays_carry_their_cardinality() {
        let module = one_param(
            r#"{ "name": "textures", "binding": { "kind": "descriptorTableSlot", "index": 2 },
                 "type": { "kind": "array", "elementCount": 4,
                           "elementType": { "kind": "resource", "baseShape": "texture2D" } } }"#,
        );
        let textures = binding(&module, "textures");
        assert_eq!(textures.cardinality, bounded(4));
        assert!(matches!(textures.kind, SlangcBindingKind::Texture { .. }));
    }

    fn bounded(count: u32) -> BindingCardinality {
        BindingCardinality::Bounded(NonZeroU32::new(count).unwrap())
    }

    #[test]
    fn arrays_of_zero_elements_are_unbounded() {
        let module = one_param(
            r#"{ "name": "textures", "binding": { "kind": "descriptorTableSlot", "index": 0 },
                 "type": { "kind": "array", "elementCount": 0,
                           "elementType": { "kind": "resource", "baseShape": "texture2D" } } }"#,
        );
        assert_eq!(
            binding(&module, "textures").cardinality,
            BindingCardinality::Unbounded
        );
    }

    #[test]
    fn combined_image_samplers_are_one_binding() {
        let module = one_param(
            r#"{ "name": "t", "binding": { "kind": "descriptorTableSlot", "index": 0 },
                 "type": { "kind": "array", "elementCount": 2, "elementType":
                     { "kind": "resource", "baseShape": "texture2D", "array": true, "combined": true } } }"#,
        );
        let t = binding(&module, "t");
        assert_eq!(t.cardinality, bounded(2));
        assert_eq!(
            t.kind,
            SlangcBindingKind::CombinedImageSampler {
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
                SlangcBindingKind::Texture {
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
            SlangcBindingKind::Texture {
                sample_type: SampleType::Uint,
                ..
            }
        ));
    }

    #[test]
    fn uniform_entry_point_parameters_are_push_constants() {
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
        // 4 bytes at 0, then 6 at 16, rounded out to 4
        assert_eq!(block(&module, "cs").size, 24);
        assert!(push_constants(&module, "vs").is_none());
    }

    fn attr(name: &str) -> String {
        format!(r#"{{ "name": "Needs", "arguments": ["{name}"] }}"#)
    }

    /// A leaf field of a struct, `attrs` are names for [`attr`].
    fn leaf(name: &str, offset: u32, size: u32, attrs: &[&str]) -> String {
        let attrs: Vec<_> = attrs.iter().map(|a| attr(a)).collect();
        format!(
            r#"{{ "name": "{name}", "userAttribs": [{}], "type": {{ "kind": "scalar" }},
                  "binding": {{ "kind": "uniform", "offset": {offset}, "size": {size} }} }}"#,
            attrs.join(",")
        )
    }

    /// A struct-typed field.
    fn nested(name: &str, offset: u32, size: u32, attrs: &[&str], fields: &[String]) -> String {
        let attrs: Vec<_> = attrs.iter().map(|a| attr(a)).collect();
        format!(
            r#"{{ "name": "{name}", "userAttribs": [{}],
                  "type": {{ "kind": "struct", "fields": [{}] }},
                  "binding": {{ "kind": "uniform", "offset": {offset}, "size": {size} }} }}"#,
            attrs.join(","),
            fields.join(",")
        )
    }

    /// A `[[vk::push_constant]]` variable, which lists its struct twice. `attrs` are on the
    /// struct's declaration, `var_attrs` on the variable.
    fn push_param(
        name: &str,
        var_attrs: &[&str],
        attrs: &[&str],
        size: u32,
        fields: &[String],
    ) -> String {
        let var_attrs: Vec<_> = var_attrs.iter().map(|a| attr(a)).collect();
        let attrs: Vec<_> = attrs.iter().map(|a| attr(a)).collect();
        let fields = fields.join(",");
        let attrs = attrs.join(",");
        format!(
            r#"{{ "name": "{name}", "userAttribs": [{}], "binding": {{ "kind": "pushConstantBuffer" }},
                  "type": {{ "kind": "constantBuffer",
                    "elementType": {{ "kind": "struct", "userAttribs": [{attrs}], "fields": [{fields}] }},
                    "elementVarLayout": {{
                      "binding": {{ "kind": "uniform", "offset": 0, "size": {size} }},
                      "type": {{ "kind": "struct", "userAttribs": [{attrs}], "fields": [{fields}] }} }} }} }}"#,
            var_attrs.join(",")
        )
    }

    fn entry(name: &str, params: &[String]) -> String {
        format!(
            r#"{{ "name": "{name}", "stage": "compute", "parameters": [{}] }}"#,
            params.join(",")
        )
    }

    /// An entry point's `uniform` parameter that is a struct, whose declaration has `attrs`.
    fn uniform_param(
        name: &str,
        offset: u32,
        size: u32,
        attrs: &[&str],
        fields: &[String],
    ) -> String {
        let attrs: Vec<_> = attrs.iter().map(|a| attr(a)).collect();
        format!(
            r#"{{ "name": "{name}",
                  "type": {{ "kind": "struct", "userAttribs": [{}], "fields": [{}] }},
                  "binding": {{ "kind": "uniform", "offset": {offset}, "size": {size} }} }}"#,
            attrs.join(","),
            fields.join(",")
        )
    }

    /// `(path, offset, size, attributes)` of the entry point's fields.
    fn fields(module: &SlangcInfo, entry: &str) -> Vec<(String, u32, u32, Vec<String>)> {
        block(module, entry)
            .fields
            .iter()
            .map(|f| {
                let attrs = f
                    .attributes
                    .iter()
                    .map(|a| match &a.arguments[..] {
                        [AttributeArgument::String(name)] => name.clone(),
                        other => panic!("unexpected arguments {other:?}"),
                    })
                    .collect();
                (f.name.clone(), f.offset, f.size, attrs)
            })
            .collect()
    }

    /// The string argument of each attribute, for [`attr`] ones.
    fn attribute_arguments(attributes: &[Attribute]) -> Vec<String> {
        attributes
            .iter()
            .map(|a| match &a.arguments[..] {
                [AttributeArgument::String(name)] => name.clone(),
                other => panic!("unexpected arguments {other:?}"),
            })
            .collect()
    }

    fn field(
        name: &str,
        offset: u32,
        size: u32,
        attrs: &[&str],
    ) -> (String, u32, u32, Vec<String>) {
        (
            name.to_owned(),
            offset,
            size,
            attrs.iter().map(|a| a.to_string()).collect(),
        )
    }

    #[test]
    fn push_constant_fields_have_absolute_offsets_and_attributes() {
        let inner = nested(
            "inner",
            8,
            16,
            &[],
            &[
                leaf("verts", 0, 8, &["inner.verts"]),
                leaf("scale", 8, 4, &[]),
            ],
        );
        let middle = nested(
            "middle",
            8,
            32,
            &[],
            &[leaf("indices", 0, 8, &["middle.indices"]), inner],
        );
        // the variable's own attributes don't count, the struct's do
        let push = push_param(
            "push",
            &["on-variable"],
            &["block"],
            56,
            &[
                leaf("tint", 0, 8, &["push.tint"]),
                middle,
                leaf("untagged", 40, 4, &[]),
                leaf("tail", 48, 8, &["push.tail"]),
            ],
        );
        let module = load(&format!(
            r#"{{ "parameters": [{push}], "entryPoints": [{}, {}] }}"#,
            entry("one", &[]),
            entry("two", &[])
        ));

        let expected = [
            field("push.tint", 0, 8, &["push.tint"]),
            field("push.middle.indices", 8, 8, &["middle.indices"]),
            field("push.middle.inner.verts", 16, 8, &["inner.verts"]),
            field("push.middle.inner.scale", 24, 4, &[]),
            field("push.untagged", 40, 4, &[]),
            field("push.tail", 48, 8, &["push.tail"]),
        ];
        // the json alone gives every entry point the global block
        for name in ["one", "two"] {
            assert_eq!(fields(&module, name), expected, "{name}");
            let block = block(&module, name);
            assert_eq!(block.size, 56);
            assert_eq!(attribute_arguments(&block.attributes), ["block"]);
        }
    }

    #[test]
    fn attributes_of_a_struct_field_stay_on_that_field() {
        let inner = nested(
            "inner",
            0,
            12,
            &["inner"],
            &[leaf("a", 0, 8, &["a"]), leaf("b", 8, 4, &[])],
        );
        let outer = nested("outer", 0, 12, &["outer"], &[inner]);
        let module = load(&format!(
            r#"{{ "parameters": [{}], "entryPoints": [{}] }}"#,
            push_param("push", &[], &[], 12, &[outer]),
            entry("cs", &[])
        ));
        assert_eq!(
            fields(&module, "cs"),
            [
                field("push.outer.inner.a", 0, 8, &["a"]),
                field("push.outer.inner.b", 8, 4, &[]),
            ]
        );
    }

    #[test]
    fn uniform_parameters_are_the_entry_points_own_block() {
        let args = uniform_param(
            "args",
            0,
            40,
            &["Args"],
            &[
                leaf("tint", 0, 8, &["args.tint"]),
                nested(
                    "middle",
                    8,
                    24,
                    &[],
                    &[
                        leaf("indices", 0, 8, &["middle.indices"]),
                        nested(
                            "inner",
                            8,
                            16,
                            &[],
                            &[leaf("verts", 0, 8, &["inner.verts"])],
                        ),
                    ],
                ),
                leaf("tail", 32, 8, &["args.tail"]),
            ],
        );
        let count = leaf("count", 40, 4, &["count"]);
        let other = uniform_param(
            "other",
            0,
            8,
            &["Other"],
            &[leaf("ptr", 0, 8, &["other.ptr"])],
        );
        let module = load(&format!(
            r#"{{ "entryPoints": [{}, {}, {}] }}"#,
            entry("one", &[args.clone(), count.clone()]),
            entry("two", &[other]),
            entry("same_as_one", &[args, count]),
        ));

        let one = [
            field("args.tint", 0, 8, &["args.tint"]),
            field("args.middle.indices", 8, 8, &["middle.indices"]),
            field("args.middle.inner.verts", 16, 8, &["inner.verts"]),
            field("args.tail", 32, 8, &["args.tail"]),
            field("count", 40, 4, &["count"]),
        ];
        assert_eq!(fields(&module, "one"), one);
        assert_eq!(fields(&module, "same_as_one"), one);
        assert_eq!(
            fields(&module, "two"),
            [field("other.ptr", 0, 8, &["other.ptr"])]
        );
        let block = |name| block(&module, name);
        assert_eq!((block("one").size, block("two").size), (44, 8));
        // the struct declarations' attributes, not the fields' ones
        assert_eq!(attribute_arguments(&block("one").attributes), ["Args"]);
        assert_eq!(
            attribute_arguments(&block("same_as_one").attributes),
            ["Args"]
        );
        assert_eq!(attribute_arguments(&block("two").attributes), ["Other"]);
    }

    #[test]
    fn several_uniform_parameters_list_their_struct_attributes_once() {
        let param = |name, offset, attrs: &[&str]| {
            uniform_param(name, offset, 4, attrs, &[leaf("x", 0, 4, &["field"])])
        };
        let module = load(&format!(
            r#"{{ "entryPoints": [{}] }}"#,
            entry(
                "cs",
                &[
                    param("a", 0, &["A", "shared"]),
                    param("b", 4, &["shared", "B"]),
                    // scalars have no declaration
                    leaf("count", 8, 4, &["count"]),
                ]
            )
        ));
        let block = block(&module, "cs");
        assert_eq!(attribute_arguments(&block.attributes), ["A", "shared", "B"]);
        assert_eq!(block.fields.len(), 3);
    }

    #[test]
    fn entry_points_pick_between_the_global_block_and_their_own_parameters() {
        let module = load(&format!(
            r#"{{ "parameters": [{}], "entryPoints": [{}, {}] }}"#,
            push_param("push", &[], &[], 8, &[leaf("global", 0, 8, &["global"])]),
            entry("uses_global", &[]),
            entry(
                "has_own",
                &[uniform_param("p", 0, 4, &[], &[leaf("x", 0, 4, &["own"])])]
            ),
        ));
        assert_eq!(
            fields(&module, "uses_global"),
            [field("push.global", 0, 8, &["global"])]
        );
        assert_eq!(fields(&module, "has_own"), [field("p.x", 0, 4, &["own"])]);
    }

    #[test]
    fn resources_are_not_push_constant_fields() {
        let module = load(&format!(
            r#"{{ "parameters": [
                {{ "name": "tex", "userAttribs": [{}], "binding": {{ "kind": "descriptorTableSlot", "index": 0 }},
                   "type": {{ "kind": "samplerState" }} }} ],
                "entryPoints": [{}] }}"#,
            attr("resource"),
            entry(
                "cs",
                &[
                    // a struct mixing data and a resource
                    r#"{ "name": "mixed",
                         "bindings": [ { "kind": "descriptorTableSlot", "index": 1 },
                                       { "kind": "uniform", "offset": 0, "size": 4 } ],
                         "type": { "kind": "struct", "fields": [
                           { "name": "tex", "type": { "kind": "samplerState" },
                             "binding": { "kind": "descriptorTableSlot", "index": 0 } },
                           { "name": "n", "type": { "kind": "scalar" },
                             "binding": { "kind": "uniform", "offset": 0, "size": 4 } } ] } }"#
                        .to_owned()
                ]
            )
        ));
        assert_eq!(fields(&module, "cs"), [field("mixed.n", 0, 4, &[])]);
    }

    #[test]
    fn no_push_constants_means_no_blocks() {
        let module = load(&format!(r#"{{ "entryPoints": [{}] }}"#, entry("cs", &[])));
        assert!(push_constants(&module, "cs").is_none());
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
                r#""kind": "array", "elementType": { "kind": "samplerState" }"#,
                "without an element count",
            ),
        ] {
            let json = format!(
                r#"{{ "parameters": [ {{ "name": "bad", "binding": {{ "kind": "descriptorTableSlot", "index": 0 }},
                                          "type": {{ {ty} }} }} ] }}"#
            );
            match parse_slangc_metadata(&json) {
                Err(ReflectionError::Unsupported(UnsupportedType { name, detail: d })) => {
                    assert_eq!(name, "bad");
                    assert!(d.contains(detail), "{d}");
                }
                other => panic!("expected an unsupported type error, got {other:?}"),
            }
        }
    }
}
