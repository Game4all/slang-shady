//! What a shader declares, in API-neutral types and terms.
//! Callers map them to their own API.

use std::{
    collections::{HashMap, HashSet},
    num::NonZeroU32,
    ops::Range,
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
    pub arguments: Vec<AttributeArgument>,
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
/// One of the arguments passed to an Attribute.
pub enum AttributeArgument {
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

/// How many descriptors a binding holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BindingCardinality {
    /// A unique, single resource.
    Single,
    /// An array of a fixed length, like `Texture2D textures[4]`. `textures[1]` is `Bounded(1)`.
    Bounded(NonZeroU32),
    /// An array without a length, like `Texture2D textures[]` or a bindless heap.
    /// The application must either picks its max capacity or if the graphics API supports having no bounds, keep it no bounds.
    Unbounded,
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
        /// The texture format.
        ///
        /// Can be `None` if :
        /// - Format is `Unknown`, unmapped format.
        /// - The binding was optimized out.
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

/// Storage image formats that reflection can describe.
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

/// Name of the implicit buffer for loose `uniform` globals in [`ShaderReflection::bindings`].
/// That binding has the [`BindingFlags::GLOBAL_LOOSE_UNIFORMS`] binding flag.
pub const GLOBAL_LOOSE_UNIFORMS_BINDING_NAME: &str = "$Globals";

/// Name of the implicit descriptor heaps for `DescriptorHandle`s in [`ShaderReflection::bindings`].
/// Those bindings have the [`BindingFlags::BINDLESS_HANDLE_SLOT`] binding flag.
pub const BINDLESS_HEAP_BINDING_NAME: &str = "__slang_resource_heap";

bitflags::bitflags! {
    ///Extra flags about the binding, see [`Binding::flags`].
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    #[cfg_attr(
        feature = "serde",
        derive(serde::Serialize, serde::Deserialize),
        serde(transparent)
    )]
    pub struct BindingFlags: u32 {
        /// The binding is an implicitly created uniform buffer holding the loose `uniform` globals, like `uniform float time;`.
        /// It is named [`GLOBAL_LOOSE_UNIFORMS_BINDING_NAME`].
        const GLOBAL_LOOSE_UNIFORMS = 1 << 0;
        /// The binding is a resource declared at global scope, outside of a parameter block.
        const GLOBAL_RESOURCE = 1 << 1;
        /// The binding is a heap (or an unbounded descriptor array if you prefer) that slangc creates implicitly for `DescriptorHandle`s.
        /// The handles are indices into one of those heaps to index them.
        /// Those bindings always have an [`BindingCardinality::Unbounded`] cardinality.
        ///
        /// A slang bindless heap has [`BINDLESS_HEAP_BINDING_NAME`] as a binding name and
        /// may also have multiple binding aliases on the same slot which also share the same flag and the [`BindingFlags::ALIASED_BINDING`] binding flag.
        const BINDLESS_HANDLE_SLOT = 1 << 2;
        /// Another binding aliases to the same binding slot.
        ///
        /// ### Note
        ///
        /// Several bindings can share a slot, one per kind of resource that is reached
        /// through it. Vulkan's mutable descriptors (`VK_EXT_mutable_descriptor_type`) are made
        /// for that.
        ///
        /// wgpu can't express that, so it'll explode when converting.
        const ALIASED_BINDING = 1 << 3;
    }
}

/// A flattened resource binding entry that a shader declares, with its occupied descriptor slot.
///
/// ### Bindings are flattened
///
/// **A binding never contains other bindings.** A `ParameterBlock` or a struct of resources is turned
/// into several sibling entries in [`ShaderReflection::bindings`], one per used descriptor slot. Only the dotted
/// [`Binding::name`], and the shared [`Binding::set`] for a `ParameterBlock`, tell that they were declared together.
///
/// For instance, this resource block:
///
/// ```slang
/// struct Material {
///     float weights[8];
///     float4 tint;
///     Sampler2D albedo;
/// };
/// ParameterBlock<Material> material;
/// ```
///
/// yields in reflection two separate binding entries, in the same set:
///
/// | name              | binding | kind                                             |
/// |-------------------|---------|--------------------------------------------------|
/// | `material`        | 0       | `UniformBuffer`, holds both `weights` and `tint` |
/// | `material.albedo` | 1       | `CombinedImageSampler`                           |
///
/// The `material` entry is **not the block itself**, only the implicit uniform buffer for its plain
/// data (scalars, vectors, arrays of them...). That buffer comes first and is named after the
/// block. The plain fields are members of the buffer, not bindings, so they aren't listed. A block
/// without plain data has no such entry, and its resources start at binding 0.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Binding {
    /// Dotted path for resources inside a struct or a `ParameterBlock`, like `params.shadow`. The
    /// implicit uniform buffer of a `ParameterBlock` has the name of the block, like `params`.
    pub name: String,
    /// Set number for the binding.
    pub set: u32,
    /// Binding number in the set.
    pub binding: u32,
    /// How many descriptors the binding holds.
    pub cardinality: BindingCardinality,
    /// Type of the binding.
    pub kind: BindingKind,
    /// User-defined attributes on the binding declaration.
    pub attributes: Vec<Attribute>,
    /// Extra flags about the binding.
    pub flags: BindingFlags,
}

impl Binding {
    /// A user-defined attribute by its name, see [`Attribute::name`].
    pub fn attribute(&self, name: &str) -> Option<&Attribute> {
        self.attributes.iter().find(|a| a.name == name)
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

/// Entry point information of a shader module.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EntryPoint {
    /// `None` for stages that pipelines don't support.
    pub stage: Option<ShaderStage>,
    /// Workgroup size for the entrypoint invocations.
    pub workgroup_size: [u32; 3],
    /// In location order.
    pub vertex_inputs: Vec<VertexInput>,
    /// Binding slots the entry point uses.
    pub used_bindings: HashSet<Slot>,
    /// The entry point's push constant block information.
    pub push_constants: Option<PushConstantBlock>,
}

/// The push constants block of a shader entry point.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PushConstantBlock {
    /// Total size in bytes of the block, rounded up to a multiple of 4.
    pub size: u32,
    /// User-defined attributes on the block.
    ///
    /// ### Note
    /// This covers only attributes on **the block declaration itself not the parameter-level or variable-level attributes.**
    /// Attributes on the push constant block fields are stored in the push constant field information, see ( [`Self::fields`] and [`PushConstantField::attributes`])
    pub attributes: Vec<Attribute>,
    /// Every field (scalars, vectors, matrices, arrays, pointers), in declaration order in the block.
    pub fields: Vec<PushConstantField>,
}

impl PushConstantBlock {
    /// A user-defined attribute by its name, see [`Attribute::name`].
    pub fn attribute(&self, name: &str) -> Option<&Attribute> {
        self.attributes.iter().find(|a| a.name == name)
    }

    /// The bytes the fields cover, from the first one's start to the last one's end, rounded out
    /// to multiples of 4. The whole block if it lists no field.
    pub fn used_range(&self) -> Range<u32> {
        let start = self.fields.iter().map(|f| f.offset).min();
        let end = self.fields.iter().map(|f| f.offset + f.size).max();
        match start.zip(end) {
            Some((start, end)) => start / 4 * 4..end.next_multiple_of(4),
            None => 0..self.size,
        }
    }

    /// A field by its path, see [`PushConstantField::name`].
    pub fn field(&self, name: &str) -> Option<&PushConstantField> {
        self.fields
            .iter()
            .find(|f: &&PushConstantField| f.name == name)
    }
}

/// A flattened field of a push constant block.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PushConstantField {
    /// Dotted path from the block variable or the entry point parameter, like
    /// `push.middle.inner.verts`.
    pub name: String,
    /// Bytes from the start of the block, nested offsets included.
    pub offset: u32,
    /// Bytes the field occupies in the block.
    pub size: u32,
    /// The field's own user-defined attributes.
    pub attributes: Vec<Attribute>,
}

impl PushConstantField {
    /// A user-defined attribute by its name, see [`Attribute::name`].
    pub fn attribute(&self, name: &str) -> Option<&Attribute> {
        self.attributes.iter().find(|a| a.name == name)
    }
}

impl EntryPoint {
    /// Whether the entry point uses a slot.
    pub fn uses(&self, slot: Slot) -> bool {
        self.used_bindings.contains(&slot)
    }
}

/// The reflection of a shader.
/// It exposes:
/// - Resource bindings, with their slot, kind, cardinality, user attributes and flags, including
///   the loose globals buffer and the bindless heaps.
/// - Entry points, with their stage, workgroup size, vertex inputs and used binding slots.
/// - Push constant blocks of the entry points, with their size, fields and user attributes.
/// - Push constant budget: the biggest block size, the stages, and the byte range of each stage.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ShaderReflection {
    pub bindings: Vec<Binding>,
    /// Entry points, keyed by their name.
    pub entry_points: HashMap<String, EntryPoint>,
}

impl ShaderReflection {
    /// A binding by its shader name, see [`Binding::name`]. The bindless heaps share one name, so
    /// filter [`Self::bindings`] by [`BindingFlags::BINDLESS_HANDLE_SLOT`] to get them all.
    pub fn binding(&self, name: &str) -> Option<&Binding> {
        self.bindings.iter().find(|b| b.name == name)
    }

    /// Size in bytes of the biggest push constant block among the entry points that have one, 0
    /// if there are none. This is what a pipeline layout's push constant budget has to hold.
    pub fn max_push_constant_size(&self) -> u32 {
        self.push_constant_blocks()
            .map(|(_, b)| b.size)
            .max()
            .unwrap_or(0)
    }

    /// The stages with entry points that have push constants, see [`EntryPoint::push_constants`].
    pub fn push_constant_stages(&self) -> HashSet<ShaderStage> {
        self.push_constant_blocks()
            .map(|(stage, _)| stage)
            .collect()
    }

    /// For each stage with push constants, the byte range that its entry points' fields cover,
    /// rounded out to multiples of 4. This is the range to declare for the stage, it can be
    /// smaller than [`ShaderReflection::max_push_constant_size`]. A block listing no field covers its
    /// whole size. The stages are the ones of [`ShaderReflection::push_constant_stages`].
    pub fn push_constant_ranges(&self) -> HashMap<ShaderStage, Range<u32>> {
        let mut ranges: HashMap<ShaderStage, Range<u32>> = HashMap::new();
        for (stage, block) in self.push_constant_blocks() {
            let used = block.used_range();
            ranges
                .entry(stage)
                .and_modify(|r| *r = r.start.min(used.start)..r.end.max(used.end))
                .or_insert(used);
        }
        ranges
    }

    fn push_constant_blocks(&self) -> impl Iterator<Item = (ShaderStage, &PushConstantBlock)> {
        self.entry_points
            .values()
            .filter_map(|e| Some((e.stage?, e.push_constants.as_ref()?)))
    }
}
