//! This module parses a SPIR-V binary into what it contains: the resource variables with how they
//! are used, and what each entry point uses.

use std::collections::{HashMap, HashSet};

use spirv::{Decoration, Dim, ImageFormat, Op, StorageClass};

use crate::{
    error::SpirvError,
    types::{
        BINDLESS_HEAP_BINDING_NAME, BindingKind, SampleType, Slot, StorageAccess, StorageFormat,
        TextureDimension,
    },
};

/// Minimum SPIR-V required = 1.4
const MIN_VERSION: u32 = 0x0001_0400;

/// What a resource variable is, and how the module uses it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum SpirvVariableKind {
    /// A sampled image, alone or combined with its sampler. `compared` if it goes through a
    /// depth-compare sample.
    Image {
        compared: bool,
    },
    StorageImage {
        /// `None` if the format is `Unknown` or isn't one of [`StorageFormat`].
        format: Option<StorageFormat>,
        access: StorageAccess,
    },
    Sampler {
        compared: bool,
    },
    /// Buffers, and the types that nothing is read from.
    Other,
}

/// A variable with a descriptor slot, or an array of them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SpirvVariable {
    pub slot: Slot,
    pub class: StorageClass,
    pub kind: SpirvVariableKind,
}

/// One kind of resource that a `DescriptorHandle` heap holds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SpirvHeap {
    pub slot: Slot,
    /// An error for a resource with no [`BindingKind`].
    pub kind: Result<BindingKind, ()>,
}

#[derive(Debug, Default)]
pub(crate) struct SpirvEntryPoint {
    pub used_slots: HashSet<Slot>,
    /// How many push constant blocks it uses.
    pub push_constant_blocks: usize,
}

#[derive(Debug, Default)]
pub(crate) struct SpirvInfo {
    /// In declaration order. Several variables can share a slot. The heaps aren't among them.
    pub variables: Vec<SpirvVariable>,
    /// In declaration order. Several can share a slot, and repeat a kind.
    pub bindless_heaps: Vec<SpirvHeap>,
    /// Keyed by name.
    pub entry_points: HashMap<String, SpirvEntryPoint>,
}

enum Ty {
    Int {
        signed: bool,
    },
    Image {
        sampled_type: u32,
        dim: Option<Dim>,
        arrayed: bool,
        multisampled: bool,
        format: ImageFormat,
        storage: bool,
    },
    Sampler,
    SampledImage(u32),
    Array {
        element: u32,
        unbounded: bool,
    },
    Pointer(u32),
}

#[derive(Default)]
struct VarUse {
    comparison: bool,
    /// Sampled or fetched without depth comparison.
    plain: bool,
    reads: bool,
    writes: bool,
}

/// Reads a SPIR-V binary as the little-endian words it is made of.
pub fn get_spirv_words(bytes: &[u8]) -> Result<Vec<u32>, SpirvError> {
    let (words, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(SpirvError::Misaligned);
    }
    Ok(words.iter().copied().map(u32::from_le_bytes).collect())
}

pub(crate) fn parse_spirv_words(words: &[u32]) -> Result<SpirvInfo, SpirvError> {
    if words.len() < 5 || words[0] != spirv::MAGIC_NUMBER {
        return Err(SpirvError::MissingMagic);
    }
    // older versions only list inputs and outputs in entry point interfaces, so the bindings and
    // push constants an entry point uses would be unknown
    let version = words[1];
    if version < MIN_VERSION {
        return Err(SpirvError::UnsupportedVersion {
            major: (version >> 16) as u8,
            minor: (version >> 8) as u8,
        });
    }

    let mut set_of: HashMap<u32, u32> = HashMap::new();
    let mut binding_of: HashMap<u32, u32> = HashMap::new();
    let mut non_writable: HashSet<u32> = HashSet::new();
    let mut heap_names: HashSet<u32> = HashSet::new();
    let mut types: HashMap<u32, Ty> = HashMap::new();
    let mut variables: Vec<(u32, u32, StorageClass)> = Vec::new();

    // push constant variables have no slot, so they are kept apart
    let mut push_constant_vars: HashSet<u32> = HashSet::new();

    // pointer and loaded value ids, mapped to their global variable
    let mut origin: HashMap<u32, u32> = HashMap::new();
    let mut sampled_images: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut usage: HashMap<u32, VarUse> = HashMap::new();
    let mut entries: Vec<(String, Vec<u32>)> = Vec::new();

    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 || at + count > words.len() {
            return Err(SpirvError::MalformedInstruction { at });
        }
        let inst = &words[at..at + count];
        at += count;

        let Some(op) = Op::from_u32(inst[0] & 0xFFFF) else {
            continue;
        };
        let arg = |n: usize| inst.get(n).copied().ok_or(SpirvError::Truncated { op });
        let resolve = |origin: &HashMap<u32, u32>, id: u32| origin.get(&id).copied().unwrap_or(id);

        match op {
            Op::Name => {
                // OpName is always emitted by slangc regardless of the debug info level and optimization level
                let name = inst.get(2..).and_then(|words| decode_string(words).ok());
                if name.is_some_and(|(name, _)| name == BINDLESS_HEAP_BINDING_NAME) {
                    heap_names.insert(arg(1)?);
                }
            }
            Op::Decorate => match Decoration::from_u32(arg(2)?) {
                Some(Decoration::DescriptorSet) => {
                    set_of.insert(arg(1)?, arg(3)?);
                }
                Some(Decoration::Binding) => {
                    binding_of.insert(arg(1)?, arg(3)?);
                }
                Some(Decoration::NonWritable) => {
                    non_writable.insert(arg(1)?);
                }
                _ => {}
            },
            Op::TypeImage => {
                let format = ImageFormat::from_u32(arg(8)?).unwrap_or(ImageFormat::Unknown);
                // the `Sampled` operand is 2 for storage images
                types.insert(
                    arg(1)?,
                    Ty::Image {
                        sampled_type: arg(2)?,
                        dim: Dim::from_u32(arg(3)?),
                        arrayed: arg(5)? == 1,
                        multisampled: arg(6)? == 1,
                        format,
                        storage: arg(7)? == 2,
                    },
                );
            }
            Op::TypeSampledImage => {
                types.insert(arg(1)?, Ty::SampledImage(arg(2)?));
            }
            Op::TypeSampler => {
                types.insert(arg(1)?, Ty::Sampler);
            }
            Op::TypeArray | Op::TypeRuntimeArray => {
                let element = arg(2)?;
                let unbounded = op == Op::TypeRuntimeArray;
                types.insert(arg(1)?, Ty::Array { element, unbounded });
            }
            Op::TypeInt => {
                let signed = arg(3)? == 1;
                types.insert(arg(1)?, Ty::Int { signed });
            }
            Op::TypePointer => {
                types.insert(arg(1)?, Ty::Pointer(arg(3)?));
            }
            Op::Variable => match StorageClass::from_u32(arg(3)?) {
                Some(
                    class @ (StorageClass::UniformConstant
                    | StorageClass::Uniform
                    | StorageClass::StorageBuffer),
                ) => variables.push((arg(2)?, arg(1)?, class)),
                Some(StorageClass::PushConstant) => {
                    push_constant_vars.insert(arg(2)?);
                }
                _ => {}
            },
            Op::Load | Op::AccessChain | Op::InBoundsAccessChain | Op::Image => {
                let source = resolve(&origin, arg(3)?);
                origin.insert(arg(2)?, source);
            }
            Op::SampledImage => {
                let image = resolve(&origin, arg(3)?);
                let sampler = resolve(&origin, arg(4)?);
                sampled_images.insert(arg(2)?, (image, sampler));
            }
            Op::ImageSampleDrefImplicitLod
            | Op::ImageSampleDrefExplicitLod
            | Op::ImageDrefGather
            | Op::ImageSparseSampleDrefImplicitLod
            | Op::ImageSparseSampleDrefExplicitLod
            | Op::ImageSparseDrefGather => {
                if let Some(&(image, sampler)) = sampled_images.get(&arg(3)?) {
                    usage.entry(image).or_default().comparison = true;
                    usage.entry(sampler).or_default().comparison = true;
                } else {
                    // a combined image sampler is loaded and sampled as it is
                    usage
                        .entry(resolve(&origin, arg(3)?))
                        .or_default()
                        .comparison = true;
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
                let image = match sampled_images.get(&arg(3)?) {
                    Some(&(image, _)) => image,
                    None => resolve(&origin, arg(3)?),
                };
                usage.entry(image).or_default().plain = true;
            }
            Op::ImageRead | Op::ImageSparseRead => {
                usage.entry(resolve(&origin, arg(3)?)).or_default().reads = true;
            }
            Op::ImageWrite => {
                usage.entry(resolve(&origin, arg(1)?)).or_default().writes = true;
            }
            Op::ImageTexelPointer => {
                let var = usage.entry(resolve(&origin, arg(3)?)).or_default();
                var.reads = true;
                var.writes = true;
            }
            Op::EntryPoint => {
                let (name, next) = decode_string(&inst[3..])?;
                entries.push((name, inst[3 + next..].to_vec()));
            }
            _ => {}
        }
    }

    let slot_of = |id: u32| Some((*set_of.get(&id)?, *binding_of.get(&id)?));

    let mut info = SpirvInfo::default();
    for (var, pointer_ty, class) in variables {
        let Some(slot) = slot_of(var) else { continue };

        let mut ty = match types.get(&pointer_ty) {
            Some(Ty::Pointer(pointee)) => types.get(pointee),
            _ => None,
        };

        let is_heap = heap_names.contains(&var)
            && matches!(
                ty,
                Some(Ty::Array {
                    unbounded: true,
                    ..
                })
            );

        let mut combined = false;
        while let Some(&(Ty::Array { element, .. } | Ty::SampledImage(element))) = ty {
            combined |= matches!(ty, Some(Ty::SampledImage(_)));
            ty = types.get(&element);
        }

        let var_use = usage.get(&var);
        let compared = var_use.is_some_and(|u| u.comparison);

        if is_heap {
            let read_only = non_writable.contains(&var);
            let kinds = extract_heap_kinds(class, ty, &types, combined, read_only, var_use);
            info.bindless_heaps
                .extend(kinds.into_iter().map(|kind| SpirvHeap { slot, kind }));
            continue;
        }

        let kind = match ty {
            Some(&Ty::Image {
                format,
                storage: true,
                ..
            }) => SpirvVariableKind::StorageImage {
                format: map_storage_format(format),
                access: storage_access(var_use),
            },
            Some(Ty::Image { storage: false, .. }) => SpirvVariableKind::Image { compared },
            Some(Ty::Sampler) => SpirvVariableKind::Sampler { compared },
            _ => SpirvVariableKind::Other,
        };
        info.variables.push(SpirvVariable { slot, class, kind });
    }

    for (name, interface) in entries {
        let push_constant_blocks = interface
            .iter()
            .filter(|id| push_constant_vars.contains(id))
            .count();
        let used_slots = interface.into_iter().filter_map(slot_of).collect();
        info.entry_points.insert(
            name,
            SpirvEntryPoint {
                used_slots,
                push_constant_blocks,
            },
        );
    }

    Ok(info)
}

/// What a `DescriptorHandle` heap holds, from its element type `ty`: two kinds for a texture that is
/// sampled both with and without depth comparison, else one. `combined` if the elements are sampled
/// images, `read_only` if the heap is decorated `NonWritable`.
fn extract_heap_kinds(
    class: StorageClass,
    ty: Option<&Ty>,
    types: &HashMap<u32, Ty>,
    combined: bool,
    read_only: bool,
    var_use: Option<&VarUse>,
) -> Vec<Result<BindingKind, ()>> {
    let compared = var_use.is_some_and(|u| u.comparison);
    let kind = match (class, ty) {
        (StorageClass::Uniform, _) => Ok(BindingKind::UniformBuffer),
        (StorageClass::StorageBuffer, _) => Ok(BindingKind::StorageBuffer { read_only }),
        (_, Some(Ty::Sampler)) => Ok(BindingKind::Sampler {
            comparison: compared,
        }),
        (
            _,
            Some(&Ty::Image {
                dim,
                arrayed,
                format,
                storage: true,
                ..
            }),
        ) => texture_dimension(dim, arrayed).map(|dimension| BindingKind::StorageTexture {
            dimension,
            format: map_storage_format(format),
            access: storage_access(var_use),
        }),
        (
            _,
            Some(&Ty::Image {
                sampled_type,
                dim,
                arrayed,
                multisampled,
                storage: false,
                ..
            }),
        ) => {
            let texture = |sample_type| {
                let dimension = texture_dimension(dim, arrayed)?;
                Ok(if combined {
                    BindingKind::CombinedImageSampler {
                        dimension,
                        sample_type,
                        multisampled,
                    }
                } else {
                    BindingKind::Texture {
                        dimension,
                        sample_type,
                        multisampled,
                    }
                })
            };
            // handles of one texture type share their heap, so it can be read both ways
            let mut kinds = Vec::new();
            if compared {
                kinds.push(texture(SampleType::Depth));
            }
            if !compared || var_use.is_some_and(|u| u.plain) {
                kinds.push(texture(match types.get(&sampled_type) {
                    Some(Ty::Int { signed: true }) => SampleType::Sint,
                    Some(Ty::Int { signed: false }) => SampleType::Uint,
                    _ => SampleType::Float {
                        filterable: !multisampled,
                    },
                }));
            }
            return kinds;
        }
        _ => Err(()),
    };
    vec![kind]
}

/// How a storage image variable is accessed.
fn storage_access(var_use: Option<&VarUse>) -> StorageAccess {
    match var_use {
        Some(u) if u.writes && !u.reads => StorageAccess::WriteOnly,
        Some(u) if u.reads && !u.writes => StorageAccess::ReadOnly,
        // also when it's passed to a function we don't follow: read-write is the safe default
        _ => StorageAccess::ReadWrite,
    }
}

/// The dimension of a heap's images, an error for the ones [`TextureDimension`] lacks.
fn texture_dimension(dim: Option<Dim>, arrayed: bool) -> Result<TextureDimension, ()> {
    use TextureDimension as T;
    Ok(match (dim, arrayed) {
        (Some(Dim::Dim1D), false) => T::D1,
        (Some(Dim::Dim2D), false) => T::D2,
        (Some(Dim::Dim2D), true) => T::D2Array,
        (Some(Dim::Dim3D), false) => T::D3,
        (Some(Dim::DimCube), false) => T::Cube,
        (Some(Dim::DimCube), true) => T::CubeArray,
        _ => return Err(()),
    })
}

/// Reads a nul-terminated string packed in words, returns it with the number of words it took.
fn decode_string(words: &[u32]) -> Result<(String, usize), SpirvError> {
    let mut bytes = Vec::new();
    for (i, word) in words.iter().enumerate() {
        for byte in word.to_le_bytes() {
            if byte == 0 {
                return Ok((String::from_utf8(bytes)?, i + 1));
            }
            bytes.push(byte);
        }
    }
    Err(SpirvError::UnterminatedName)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_spirv_older_than_1_4() {
        assert!(matches!(
            parse_spirv_words(&[spirv::MAGIC_NUMBER, 0x0001_0300, 0, 0, 0]),
            Err(SpirvError::UnsupportedVersion { major: 1, minor: 3 })
        ));
        assert!(parse_spirv_words(&[spirv::MAGIC_NUMBER, MIN_VERSION, 0, 0, 0]).is_ok());
    }

    #[test]
    fn rejects_garbage() {
        assert!(matches!(
            get_spirv_words(&[0; 3]),
            Err(SpirvError::Misaligned)
        ));
        assert!(matches!(
            parse_spirv_words(&[1, 2, 3]),
            Err(SpirvError::MissingMagic)
        ));
        assert!(matches!(
            parse_spirv_words(&[0xdead_beef, 0, 0, 0, 0]),
            Err(SpirvError::MissingMagic)
        ));
        // an instruction that claims to be longer than the module
        assert!(matches!(
            parse_spirv_words(&[spirv::MAGIC_NUMBER, MIN_VERSION, 0, 0, 0, 5 << 16]),
            Err(SpirvError::MalformedInstruction { at: 5 })
        ));
    }
}
