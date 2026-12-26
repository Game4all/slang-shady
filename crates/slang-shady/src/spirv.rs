//! This module scans a SPIR-V binary to extract information about storage image formats and access,
//! depth and comparison use, and the bindings each entry point uses.

use std::collections::{HashMap, HashSet};

use spirv::{Decoration, ImageFormat, Op, StorageClass};

use crate::{
    error::{ReflectionError, SpirvError, UnsupportedType},
    types::{
        Binding, BindingFlags, BindingKind, GLOBAL_LOOSE_UNIFORMS_BINDING_NAME, SampleType,
        ShaderReflection, Slot, StorageAccess, StorageFormat,
    },
};

/// Minimum SPIR-V required = 1.4
const MIN_VERSION: u32 = 0x0001_0400;

#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct SpirvBinding {
    pub is_storage_image: bool,
    /// `None` for a storage image whose format is `Unknown` or isn't one of [`StorageFormat`].
    pub storage_format: Option<StorageFormat>,
    pub storage_access: Option<StorageAccess>,
    /// A sampled image that goes through a depth-compare sample.
    pub is_depth: bool,
    pub is_comparison: bool,
}

#[derive(Debug, Default)]
pub(crate) struct SpirvInfo {
    pub bindings: HashMap<Slot, SpirvBinding>,
    /// Slots each entry point uses.
    pub entry_usage: HashMap<String, HashSet<Slot>>,
    /// Uniform buffer slots, including the implicit one for loose globals that the json omits.
    pub uniform_buffers: HashSet<Slot>,
    /// Entry points that use push constants, with how many blocks each uses.
    pub push_constant_users: HashMap<String, usize>,
}

enum Ty {
    Image { format: ImageFormat, storage: bool },
    Sampler,
    SampledImage(u32),
    Array(u32),
    Pointer(u32),
}

#[derive(Default)]
struct VarUse {
    comparison: bool,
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

pub(crate) fn scan(words: &[u32]) -> Result<SpirvInfo, SpirvError> {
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
            Op::Decorate => match Decoration::from_u32(arg(2)?) {
                Some(Decoration::DescriptorSet) => {
                    set_of.insert(arg(1)?, arg(3)?);
                }
                Some(Decoration::Binding) => {
                    binding_of.insert(arg(1)?, arg(3)?);
                }
                _ => {}
            },
            Op::TypeImage => {
                let format = ImageFormat::from_u32(arg(8)?).unwrap_or(ImageFormat::Unknown);
                // the `Sampled` operand is 2 for storage images
                types.insert(
                    arg(1)?,
                    Ty::Image {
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
                types.insert(arg(1)?, Ty::Array(arg(2)?));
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
        while let Some(Ty::Array(element) | Ty::SampledImage(element)) = ty {
            ty = types.get(element);
        }

        if class == StorageClass::Uniform {
            info.uniform_buffers.insert(slot);
        }

        let var_use = usage.get(&var);
        let mut binding = SpirvBinding::default();
        match ty {
            Some(&Ty::Image { format, storage }) => {
                binding.is_depth = var_use.is_some_and(|u| u.comparison);
                if storage {
                    binding.is_storage_image = true;
                    binding.storage_format = map_storage_format(format);
                    binding.storage_access = Some(match var_use {
                        Some(u) if u.writes && !u.reads => StorageAccess::WriteOnly,
                        Some(u) if u.reads && !u.writes => StorageAccess::ReadOnly,
                        // also when it's passed to a function we don't follow: read-write is the
                        // safe default
                        _ => StorageAccess::ReadWrite,
                    });
                }
            }
            Some(Ty::Sampler) => binding.is_comparison = var_use.is_some_and(|u| u.comparison),
            _ => {}
        }
        info.bindings.insert(slot, binding);
    }

    for (name, interface) in entries {
        let blocks = interface
            .iter()
            .filter(|id| push_constant_vars.contains(id))
            .count();
        if blocks > 0 {
            info.push_constant_users.insert(name.clone(), blocks);
        }
        let slots = interface.into_iter().filter_map(slot_of).collect();
        info.entry_usage.insert(name, slots);
    }

    Ok(info)
}

/// Fills in the ShaderReflection data with extra information from the SPIR-V.
pub(crate) fn apply_spirv_metadata(
    reflection: &mut ShaderReflection,
    mut info: SpirvInfo,
    has_global_uniforms: bool,
) -> Result<(), ReflectionError> {
    for binding in &mut reflection.bindings {
        let Some(found) = info.bindings.get(&binding.slot()) else {
            continue;
        };
        match &mut binding.kind {
            BindingKind::Texture { sample_type, .. }
            | BindingKind::CombinedImageSampler { sample_type, .. }
                if found.is_depth =>
            {
                *sample_type = SampleType::Depth;
            }
            BindingKind::Sampler { comparison } => *comparison = found.is_comparison,
            BindingKind::StorageTexture { format, access, .. } if found.is_storage_image => {
                *format = found.storage_format;
                *access = found.storage_access.unwrap_or(StorageAccess::ReadWrite);
            }
            _ => {}
        }
    }

    for (name, entry) in &mut reflection.entry_points {
        entry.used_bindings = info
            .entry_usage
            .remove(name)
            .ok_or_else(|| ReflectionError::EntryPointMismatch { name: name.clone() })?;
    }

    if let Some((name, _)) = info
        .push_constant_users
        .iter()
        .find(|&(_, &blocks)| blocks > 1)
    {
        return Err(UnsupportedType {
            name: name.clone(),
            detail: "uses several push constant blocks and Vulkan allows one per entry point, \
                     don't mix a `[[vk::push_constant]]` block with `uniform` parameters"
                .into(),
        }
        .into());
    }

    for (name, entry) in &mut reflection.entry_points {
        if !info.push_constant_users.contains_key(name) {
            entry.push_constants = None;
        }
    }

    if has_global_uniforms {
        // the json doesn't describe the loose globals' buffer, so it is found here
        let described: HashSet<Slot> = reflection.bindings.iter().map(Binding::slot).collect();
        let mut undescribed = info
            .uniform_buffers
            .iter()
            .filter(|slot| !described.contains(slot));

        // no such buffer means that every global was optimized out
        if let Some(&(set, binding)) = undescribed.next() {
            if undescribed.next().is_some() {
                return Err(UnsupportedType {
                    name: GLOBAL_LOOSE_UNIFORMS_BINDING_NAME.into(),
                    detail: "can't tell which uniform buffer holds the loose globals, \
                             wrap them in a ConstantBuffer or a ParameterBlock"
                        .into(),
                }
                .into());
            }

            reflection.bindings.push(Binding {
                name: GLOBAL_LOOSE_UNIFORMS_BINDING_NAME.into(),
                set,
                binding,
                count: None,
                kind: BindingKind::UniformBuffer,
                attributes: Vec::new(),
                flags: BindingFlags::GLOBAL_LOOSE_UNIFORMS,
            });
        }
    }

    Ok(())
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
    use crate::types::EntryPoint;

    #[test]
    fn rejects_spirv_older_than_1_4() {
        assert!(matches!(
            scan(&[spirv::MAGIC_NUMBER, 0x0001_0300, 0, 0, 0]),
            Err(SpirvError::UnsupportedVersion { major: 1, minor: 3 })
        ));
        assert!(scan(&[spirv::MAGIC_NUMBER, MIN_VERSION, 0, 0, 0]).is_ok());
    }

    #[test]
    fn an_entry_point_missing_from_the_spirv_is_an_error() {
        let entry = EntryPoint {
            stage: None,
            workgroup_size: [1, 1, 1],
            vertex_inputs: Vec::new(),
            used_bindings: HashSet::new(),
            push_constants: None,
        };
        let mut reflection = ShaderReflection::default();
        reflection.entry_points.insert("csMain".into(), entry);
        // a module without any entry point
        let info = scan(&[spirv::MAGIC_NUMBER, MIN_VERSION, 0, 0, 0]).unwrap();
        assert!(matches!(
            apply_spirv_metadata(&mut reflection, info, false),
            Err(ReflectionError::EntryPointMismatch { name }) if name == "csMain"
        ));
    }

    #[test]
    fn rejects_garbage() {
        assert!(matches!(
            get_spirv_words(&[0; 3]),
            Err(SpirvError::Misaligned)
        ));
        assert!(matches!(scan(&[1, 2, 3]), Err(SpirvError::MissingMagic)));
        assert!(matches!(
            scan(&[0xdead_beef, 0, 0, 0, 0]),
            Err(SpirvError::MissingMagic)
        ));
        // an instruction that claims to be longer than the module
        assert!(matches!(
            scan(&[spirv::MAGIC_NUMBER, MIN_VERSION, 0, 0, 0, 5 << 16]),
            Err(SpirvError::MalformedInstruction { at: 5 })
        ));
    }
}
