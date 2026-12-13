//! What a shader declares, in API-neutral terms. Callers map them to their own API. Plain data:
//! nothing here knows about the reflection json or the SPIR-V it is built from.

use std::{
    collections::{HashMap, HashSet},
    num::NonZeroU32,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TextureDimension {
    D1,
    D2,
    D2Array,
    D3,
    Cube,
    CubeArray,
}

/// A user-defined attribute, like `[PipelineGlobalResource("params")]`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Attribute {
    pub name: String,
    pub arguments: Vec<AttributeArg>,
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AttributeArg {
    Int(i64),
    Float(f64),
    String(String),
}

/// A `(descriptor set, binding)` pair.
pub type Slot = (u32, u32);

/// Sample type from the json. [`SampleType::Depth`] only comes from the SPIR-V.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SampleType {
    Float { filterable: bool },
    Depth,
    Sint,
    Uint,
}

/// The kind of resource behind a binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BindingKind {
    UniformBuffer,
    StorageBuffer {
        read_only: bool,
    },
    Sampler {
        /// Depth comparison. Only the SPIR-V shows it, so `false` without it.
        comparison: bool,
    },
    Texture {
        dimension: TextureDimension,
        sample_type: SampleType,
        multisampled: bool,
    },
    /// A texture and its sampler in one binding, like `Sampler2D`. [`SampleType::Depth`] also means
    /// that it is sampled with depth comparison.
    CombinedImageSampler {
        dimension: TextureDimension,
        sample_type: SampleType,
        multisampled: bool,
    },
    /// Format and access come from the SPIR-V.
    StorageTexture {
        dimension: TextureDimension,
        /// `None` without the SPIR-V, for `Unknown` or unmapped formats, or if the binding was
        /// optimized out.
        format: Option<StorageFormat>,
        /// [`StorageAccess::ReadWrite`] unless the SPIR-V shows read-only or write-only.
        access: StorageAccess,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StorageAccess {
    ReadOnly,
    WriteOnly,
    ReadWrite,
}

/// Storage image formats from SPIR-V's `OpTypeImage`, minus those with no common API equivalent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StorageFormat {
    Rgba32Float,
    Rgba16Float,
    R32Float,
    Rgba8Unorm,
    Rgba8Snorm,
    Rg32Float,
    Rg16Float,
    Rg11b10Ufloat,
    R16Float,
    Rgba16Unorm,
    Rgb10a2Unorm,
    Rg16Unorm,
    Rg8Unorm,
    R16Unorm,
    R8Unorm,
    Rgba16Snorm,
    Rg16Snorm,
    Rg8Snorm,
    R16Snorm,
    R8Snorm,
    Rgba32Sint,
    Rgba16Sint,
    Rgba8Sint,
    R32Sint,
    Rg32Sint,
    Rg16Sint,
    Rg8Sint,
    R16Sint,
    R8Sint,
    Rgba32Uint,
    Rgba16Uint,
    Rgba8Uint,
    R32Uint,
    Rgb10a2Uint,
    Rg32Uint,
    Rg16Uint,
    Rg8Uint,
    R16Uint,
    R8Uint,
    R64Uint,
}

/// The formats of the vertex inputs that reflection can describe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VertexFormat {
    Float32,
    Float32x2,
    Float32x3,
    Float32x4,
    Uint32,
    Uint32x2,
    Uint32x3,
    Uint32x4,
    Sint32,
    Sint32x2,
    Sint32x3,
    Sint32x4,
    Float16x2,
    Float16x4,
}

/// Name of the implicit buffer for loose `uniform` globals. Only in [`ShaderReflection::bindings`]
/// with the SPIR-V, since the json doesn't list it.
pub const GLOBALS_NAME: &str = "$Globals";

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Binding {
    /// Dotted path for resources inside a struct or a `ParameterBlock`, like `params.shadow`.
    pub name: String,
    pub set: u32,
    pub binding: u32,
    /// Set for arrays of resources.
    pub count: Option<NonZeroU32>,
    pub kind: BindingKind,
    /// User-defined attributes on the declaration, like `[PipelineGlobalResource("params")]`.
    pub attributes: Vec<Attribute>,
}

impl Binding {
    pub fn attribute(&self, name: &str) -> Option<&Attribute> {
        self.attributes.iter().find(|a| a.name == name)
    }

    /// The first string argument of an attribute.
    pub fn string_attribute(&self, name: &str) -> Option<&str> {
        match self.attribute(name)?.arguments.first()? {
            AttributeArg::String(value) => Some(value),
            _ => None,
        }
    }

    pub fn slot(&self) -> Slot {
        (self.set, self.binding)
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VertexInput {
    /// For callers that build their own vertex buffer layouts.
    pub name: String,
    pub location: u32,
    pub format: VertexFormat,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EntryPoint {
    /// `None` for stages that pipelines don't support.
    pub stage: Option<ShaderStage>,
    pub workgroup_size: [u32; 3],
    /// In location order.
    pub vertex_inputs: Vec<VertexInput>,
    /// Slots the entry point uses, unlike the globals reflection lists regardless. `None` without
    /// the SPIR-V. Needs SPIR-V 1.4+.
    pub used_bindings: Option<HashSet<Slot>>,
}

impl EntryPoint {
    /// Whether the entry point uses a slot, `None` when that isn't known without the SPIR-V.
    pub fn uses(&self, slot: Slot) -> Option<bool> {
        self.used_bindings
            .as_ref()
            .map(|slots| slots.contains(&slot))
    }
}

/// The immediates (push constants) a shader uses.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ImmediateUsageInfo {
    /// Size in bytes of the declared push constant block or of an entry point's `uniform`
    /// parameters, whichever is larger.
    pub size: u32,
    /// Lists all stages that use push constants, from the block or `uniform` parameters.
    /// Empty without SPIR-V 1.4+, since the reflection metadata does not say which ones use them.
    pub stages: HashSet<ShaderStage>,
}

/// A reflection of a shader's bindings, push constants and entry points.
///
/// ### Data sources
///
/// - The `slangc` reflection metadata retrieves bindings, user attributes, push constants, and entry points.
/// - The shader's SPIR-V (if provided) enables retrieving storage texture format and access, per-entry-point usages, the loose globals buffer, and the push constant (aka immediate) stages.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ShaderReflection {
    pub bindings: Vec<Binding>,
    /// Information about used immediates (push constants), if any.
    /// `None` if none are declared, or if SPIR-V 1.4+ shows that no entry point uses them.
    pub immediates: Option<ImmediateUsageInfo>,
    /// Whether this shader contains loose uniform globals which aren't in a block.
    pub has_global_uniforms: bool,
    /// Entry points, keyed by their name.
    pub entry_points: HashMap<String, EntryPoint>,
    /// Whether the SPIR-V was read.
    pub spirv_scanned: bool,
}

impl ShaderReflection {
    /// A binding by its shader name, see [`Binding::name`].
    pub fn binding(&self, name: &str) -> Option<&Binding> {
        self.bindings.iter().find(|b| b.name == name)
    }
}
