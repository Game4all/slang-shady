//! The internal types for a parsed SPIR-V module.

use std::collections::{HashMap, HashSet};

use spirv::{Decoration, Dim, ImageFormat, Op, StorageClass};

use super::instructions::SpirvInstr;
use crate::{
    spirv::error::SpirvError,
    types::{SampleType, Slot, StorageAccess, StorageFormat, TextureDimension},
};

/// A type, with the arrays, sampled images and pointers around it folded into it.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Ty {
    pub shape: Shape,
    /// A sampled image, or an array of them.
    pub combined: bool,
    /// An array without a length. Only tells about the outermost one.
    pub unbounded: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) enum Shape {
    Int {
        signed: bool,
    },
    Image(ImageTy),
    Sampler,
    /// Structs, and the types that nothing is read from.
    #[default]
    Other,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ImageTy {
    /// `None` for the ones [`TextureDimension`] lacks.
    pub dimension: Option<TextureDimension>,
    /// What it holds when sampled without depth comparison.
    pub sample_type: SampleType,
    pub multisampled: bool,
    /// `None` if the format is `Unknown` or isn't one of [`StorageFormat`].
    pub format: Option<StorageFormat>,
    pub storage: bool,
}

/// A map of the module-declared types by id.
/// The ones that aren't recorded, like structs, are [`Shape::Other`].
#[derive(Default)]
pub(super) struct ModuleTypeMap(HashMap<u32, Ty>);

impl ModuleTypeMap {
    pub fn get(&self, id: u32) -> Ty {
        self.0.get(&id).copied().unwrap_or_default()
    }

    pub fn record(&mut self, inst: &SpirvInstr) -> Result<(), SpirvError> {
        let ty = match inst.op {
            Op::TypeInt => Ty {
                shape: Shape::Int {
                    signed: inst.arg(3)? == 1,
                },
                ..Default::default()
            },
            Op::TypeImage => Ty {
                shape: Shape::Image(self.image(inst)?),
                ..Default::default()
            },
            Op::TypeSampler => Ty {
                shape: Shape::Sampler,
                ..Default::default()
            },
            Op::TypeSampledImage => Ty {
                combined: true,
                ..self.get(inst.arg(2)?)
            },
            Op::TypeArray | Op::TypeRuntimeArray => Ty {
                unbounded: inst.op == Op::TypeRuntimeArray,
                ..self.get(inst.arg(2)?)
            },
            Op::TypePointer => self.get(inst.arg(3)?),
            _ => return Ok(()),
        };
        self.0.insert(inst.arg(1)?, ty);
        Ok(())
    }

    fn image(&self, inst: &SpirvInstr) -> Result<ImageTy, SpirvError> {
        let sampled_type = self.get(inst.arg(2)?).shape;
        let dim = Dim::from_u32(inst.arg(3)?);
        let arrayed = inst.arg(5)? == 1;
        let multisampled = inst.arg(6)? == 1;
        // the `Sampled` operand is 2 for storage images
        let storage = inst.arg(7)? == 2;
        let format = ImageFormat::from_u32(inst.arg(8)?).unwrap_or(ImageFormat::Unknown);

        Ok(ImageTy {
            dimension: texture_dimension(dim, arrayed),
            sample_type: match sampled_type {
                Shape::Int { signed: true } => SampleType::Sint,
                Shape::Int { signed: false } => SampleType::Uint,
                _ => SampleType::Float {
                    filterable: !multisampled,
                },
            },
            multisampled,
            format: map_storage_format(format),
            storage,
        })
    }
}

fn texture_dimension(dim: Option<Dim>, arrayed: bool) -> Option<TextureDimension> {
    use TextureDimension as T;
    Some(match (dim?, arrayed) {
        (Dim::Dim1D, false) => T::D1,
        (Dim::Dim2D, false) => T::D2,
        (Dim::Dim2D, true) => T::D2Array,
        (Dim::Dim3D, false) => T::D3,
        (Dim::DimCube, false) => T::Cube,
        (Dim::DimCube, true) => T::CubeArray,
        _ => return None,
    })
}

fn map_storage_format(format: ImageFormat) -> Option<StorageFormat> {
    use StorageFormat as T;
    Some(match format {
        ImageFormat::Rgba32f => T::Rgba32Float,
        ImageFormat::Rgba16f => T::Rgba16Float,
        ImageFormat::R32f => T::R32Float,
        ImageFormat::Rgba8 => T::Rgba8Unorm,
        ImageFormat::Rgba8Snorm => T::Rgba8Snorm,
        ImageFormat::Rg32f => T::Rg32Float,
        ImageFormat::Rg16f => T::Rg16Float,
        ImageFormat::R11fG11fB10f => T::Rg11b10Ufloat,
        ImageFormat::R16f => T::R16Float,
        ImageFormat::Rgba16 => T::Rgba16Unorm,
        ImageFormat::Rgb10A2 => T::Rgb10a2Unorm,
        ImageFormat::Rg16 => T::Rg16Unorm,
        ImageFormat::Rg8 => T::Rg8Unorm,
        ImageFormat::R16 => T::R16Unorm,
        ImageFormat::R8 => T::R8Unorm,
        ImageFormat::Rgba16Snorm => T::Rgba16Snorm,
        ImageFormat::Rg16Snorm => T::Rg16Snorm,
        ImageFormat::Rg8Snorm => T::Rg8Snorm,
        ImageFormat::R16Snorm => T::R16Snorm,
        ImageFormat::R8Snorm => T::R8Snorm,
        ImageFormat::Rgba32i => T::Rgba32Sint,
        ImageFormat::Rgba16i => T::Rgba16Sint,
        ImageFormat::Rgba8i => T::Rgba8Sint,
        ImageFormat::R32i => T::R32Sint,
        ImageFormat::Rg32i => T::Rg32Sint,
        ImageFormat::Rg16i => T::Rg16Sint,
        ImageFormat::Rg8i => T::Rg8Sint,
        ImageFormat::R16i => T::R16Sint,
        ImageFormat::R8i => T::R8Sint,
        ImageFormat::Rgba32ui => T::Rgba32Uint,
        ImageFormat::Rgba16ui => T::Rgba16Uint,
        ImageFormat::Rgba8ui => T::Rgba8Uint,
        ImageFormat::R32ui => T::R32Uint,
        ImageFormat::Rgb10a2ui => T::Rgb10a2Uint,
        ImageFormat::Rg32ui => T::Rg32Uint,
        ImageFormat::Rg16ui => T::Rg16Uint,
        ImageFormat::Rg8ui => T::Rg8Uint,
        ImageFormat::R16ui => T::R16Uint,
        ImageFormat::R8ui => T::R8Uint,
        ImageFormat::R64ui => T::R64Uint,
        ImageFormat::Unknown | ImageFormat::R64i => return None,
    })
}

/// The id of a global variable in the module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct VariableId(pub u32);

/// The id of a pointer or value that the code works on.
/// A variable's own id is one too: it is the pointer to the variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ValueId(u32);

/// Tracks the usage of a SPIR-V variable in the module.
/// This tracks the union of all the usages made with this variable.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct VariableUse {
    /// Sampled with depth comparison.
    pub comparison: bool,
    /// Sampled or fetched without depth comparison.
    pub plain: bool,
    /// Read from
    reads: bool,
    /// Written to
    writes: bool,
}

impl VariableUse {
    /// How a storage image variable is accessed.
    pub fn storage_access(self) -> StorageAccess {
        match (self.reads, self.writes) {
            (false, true) => StorageAccess::WriteOnly,
            (true, false) => StorageAccess::ReadOnly,
            // also when it's passed to a function we don't follow: read-write is the safe default
            _ => StorageAccess::ReadWrite,
        }
    }
}

/// From which variable a pointer or value id comes from.
/// Tracks what variable was referenced by a temporary local id.
#[derive(Clone, Copy)]
enum ValueOrigin {
    /// A global variable, which can be a combined image sampler.
    Variable(VariableId),
    /// A sampled image put together from a sampler and image variable.
    SampledImage {
        image: VariableId,
        sampler: VariableId,
    },
}

impl ValueOrigin {
    /// The variable, or the image's one for a sampled image.
    fn variable_id(self) -> VariableId {
        match self {
            Self::Variable(var) => var,
            Self::SampledImage { image: var, .. } => var,
        }
    }
}

/// Tracks how the module uses each image and sampler variable, especially depth comparison and
/// storage image access mode. Values are traced back to their variable through loads, access chains,
/// `OpSampledImage` and `OpImage`.
#[derive(Default)]
pub(super) struct ModuleVariableUsageTracker {
    /// From which variable a pointer or value id comes from.
    origins: HashMap<ValueId, ValueOrigin>,
    /// The uses seen so far, by variable id.
    usage: HashMap<VariableId, VariableUse>,
}

impl ModuleVariableUsageTracker {
    /// How the variable `var` is used.
    /// Only complete once every instruction is recorded.
    pub fn usage_of(&self, var: VariableId) -> VariableUse {
        self.usage.get(&var).copied().unwrap_or_default()
    }

    /// Returns the origin of a local value id. One that nothing was traced to is taken to be a
    /// variable's own.
    fn origin(&self, id: ValueId) -> ValueOrigin {
        self.origins
            .get(&id)
            .copied()
            .unwrap_or(ValueOrigin::Variable(VariableId(id.0)))
    }

    fn var_mut(&mut self, var: VariableId) -> &mut VariableUse {
        self.usage.entry(var).or_default()
    }

    /// The use of the variable that `id` comes from.
    fn used_through(&mut self, id: ValueId) -> &mut VariableUse {
        self.var_mut(self.origin(id).variable_id())
    }

    /// Takes in one instruction: one that makes a value out of another extends what is traced, one
    /// that works on an image marks its variables. The others are ignored.
    pub fn record(&mut self, inst: &SpirvInstr) -> Result<(), SpirvError> {
        match inst.op {
            Op::Load | Op::AccessChain | Op::InBoundsAccessChain | Op::Image => {
                // `Image` takes the image out of a sampled image, leaving the sampler
                let source = self.origin(ValueId(inst.arg(3)?));
                let origin = ValueOrigin::Variable(source.variable_id());
                self.origins.insert(ValueId(inst.arg(2)?), origin);
            }
            Op::SampledImage => {
                let origin = ValueOrigin::SampledImage {
                    image: self.origin(ValueId(inst.arg(3)?)).variable_id(),
                    sampler: self.origin(ValueId(inst.arg(4)?)).variable_id(),
                };
                self.origins.insert(ValueId(inst.arg(2)?), origin);
            }
            Op::ImageSampleDrefImplicitLod
            | Op::ImageSampleDrefExplicitLod
            | Op::ImageDrefGather
            | Op::ImageSparseSampleDrefImplicitLod
            | Op::ImageSparseSampleDrefExplicitLod
            | Op::ImageSparseDrefGather => {
                match self.origin(ValueId(inst.arg(3)?)) {
                    // a combined image sampler is loaded and sampled as it is
                    ValueOrigin::Variable(var) => self.var_mut(var).comparison = true,
                    ValueOrigin::SampledImage { image, sampler } => {
                        self.var_mut(image).comparison = true;
                        self.var_mut(sampler).comparison = true;
                    }
                }
            }
            Op::ImageSampleImplicitLod
            | Op::ImageSampleExplicitLod
            | Op::ImageSampleProjImplicitLod
            | Op::ImageSampleProjExplicitLod
            | Op::ImageGather
            | Op::ImageFetch
            | Op::ImageSparseSampleImplicitLod
            | Op::ImageSparseSampleExplicitLod
            | Op::ImageSparseGather
            | Op::ImageSparseFetch => {
                // fetches take an image, the others a sampled image
                self.used_through(ValueId(inst.arg(3)?)).plain = true;
            }
            Op::ImageRead | Op::ImageSparseRead => {
                self.used_through(ValueId(inst.arg(3)?)).reads = true;
            }
            Op::ImageWrite => {
                self.used_through(ValueId(inst.arg(1)?)).writes = true;
            }
            Op::ImageTexelPointer => {
                let var = self.used_through(ValueId(inst.arg(3)?));
                var.reads = true;
                var.writes = true;
            }
            _ => {}
        }
        Ok(())
    }
}

/// What the decorations say about an id.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Decorations {
    set: Option<u32>,
    binding: Option<u32>,
    pub non_writable: bool,
}

impl Decorations {
    pub fn slot(self) -> Option<Slot> {
        Some((self.set?, self.binding?))
    }
}

/// A variable that can be a resource.
#[derive(Debug, Clone, Copy)]
pub(super) struct Variable {
    pub id: VariableId,
    pub pointer_ty: u32,
    pub class: StorageClass,
}

pub(super) struct EntryPointDecl {
    pub name: String,
    /// The global variables it uses.
    pub interface: Vec<VariableId>,
}

#[derive(Default)]
/// The declarations of a SPIR-V module.
pub(super) struct ModuleDeclarations {
    names: HashMap<u32, String>,
    decorations: HashMap<u32, Decorations>,
    /// In declaration order.
    pub variables: Vec<Variable>,
    /// Push constant variables have no slot, so they are kept apart.
    pub push_constant_vars: HashSet<VariableId>,
    pub entry_points: Vec<EntryPointDecl>,
}

impl ModuleDeclarations {
    pub fn name(&self, var: VariableId) -> Option<&str> {
        self.names.get(&var.0).map(String::as_str)
    }

    pub fn decorations(&self, var: VariableId) -> Decorations {
        self.decorations.get(&var.0).copied().unwrap_or_default()
    }

    fn decorations_mut(&mut self, id: u32) -> &mut Decorations {
        self.decorations.entry(id).or_default()
    }

    pub fn record(&mut self, inst: &SpirvInstr) -> Result<(), SpirvError> {
        match inst.op {
            Op::Name => {
                // OpName is always emitted by slangc regardless of the debug info level and optimization level
                // a name that can't be read is left out, nothing needs it to parse the module
                if let Ok((name, _)) = inst.string(2) {
                    self.names.insert(inst.arg(1)?, name);
                }
            }
            Op::Decorate => match Decoration::from_u32(inst.arg(2)?) {
                Some(Decoration::DescriptorSet) => {
                    self.decorations_mut(inst.arg(1)?).set = Some(inst.arg(3)?);
                }
                Some(Decoration::Binding) => {
                    self.decorations_mut(inst.arg(1)?).binding = Some(inst.arg(3)?);
                }
                Some(Decoration::NonWritable) => {
                    self.decorations_mut(inst.arg(1)?).non_writable = true;
                }
                _ => {}
            },
            Op::Variable => match StorageClass::from_u32(inst.arg(3)?) {
                Some(
                    class @ (StorageClass::UniformConstant
                    | StorageClass::Uniform
                    | StorageClass::StorageBuffer),
                ) => self.variables.push(Variable {
                    id: VariableId(inst.arg(2)?),
                    pointer_ty: inst.arg(1)?,
                    class,
                }),
                Some(StorageClass::PushConstant) => {
                    self.push_constant_vars.insert(VariableId(inst.arg(2)?));
                }
                _ => {}
            },
            Op::EntryPoint => {
                let (name, next) = inst.string(3)?;
                self.entry_points.push(EntryPointDecl {
                    name,
                    interface: inst
                        .args_from(next)?
                        .iter()
                        .copied()
                        .map(VariableId)
                        .collect(),
                });
            }
            _ => {}
        }
        Ok(())
    }
}
