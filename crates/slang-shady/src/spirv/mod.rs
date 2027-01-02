//! This module parses a SPIR-V binary and extracts from it the used resource variables with how they
//! are used, and what each entry point uses.
//!
//! This parser doesn't use rpsirv because scope for parsing variables of a SPIR-V module
//! is rather small-ish and NIH is a thing. This decision may be revisited later-on if

mod error;
mod instructions;
mod types;

use std::collections::{HashMap, HashSet};

use crate::types::{SampleType, Slot, StorageAccess, StorageFormat, TextureDimension};
pub use error::SpirvError;
pub use instructions::get_spirv_words;
use instructions::iter_instructions;
use spirv::StorageClass;
use types::{
    ModuleDeclarations, ModuleTypeMap, ModuleVariableUsageTracker, Shape, Ty, Variable, VariableUse,
};

/// What a resource variable is, or what its elements are for an array, and how the module uses it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum SpirvVariableKind {
    UniformBuffer,
    StorageBuffer {
        /// Decorated `NonWritable`.
        read_only: bool,
    },
    Sampler {
        /// Goes through a depth-compare sample.
        compared: bool,
    },
    /// A sampled image, alone or combined with its sampler.
    Image {
        /// `None` for the ones [`TextureDimension`] lacks.
        dimension: Option<TextureDimension>,
        /// What it holds when sampled without depth comparison.
        sample_type: SampleType,
        multisampled: bool,
        /// Comes with its sampler.
        combined: bool,
        /// Goes through a depth-compare sample.
        compared: bool,
        /// Sampled or fetched without depth comparison.
        plain: bool,
    },
    StorageImage {
        /// `None` for the ones [`TextureDimension`] lacks.
        dimension: Option<TextureDimension>,
        /// `None` if the format is `Unknown` or isn't one of [`StorageFormat`].
        format: Option<StorageFormat>,
        access: StorageAccess,
    },
    /// The types that nothing is read from, like acceleration structures.
    Other,
}

/// A variable with a descriptor slot, or an array of them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SpirvVariable {
    pub name: Option<String>,
    pub slot: Slot,
    /// An array without a length.
    pub unbounded: bool,
    pub kind: SpirvVariableKind,
}

#[derive(Debug, Default)]
pub(crate) struct SpirvEntryPoint {
    pub used_slots: HashSet<Slot>,
    /// How many push constant blocks it uses.
    pub push_constant_blocks: usize,
}

#[derive(Debug, Default)]
pub(crate) struct SpirvInfo {
    /// In declaration order. Several variables can share a slot.
    pub variables: Vec<SpirvVariable>,
    /// Keyed by name.
    pub entry_points: HashMap<String, SpirvEntryPoint>,
}

pub(crate) fn parse_spirv_words(words: &[u32]) -> Result<SpirvInfo, SpirvError> {
    let mut types = ModuleTypeMap::default();
    let mut declarations = ModuleDeclarations::default();
    let mut uses = ModuleVariableUsageTracker::default();

    for inst in iter_instructions(words)? {
        let inst = inst?;
        types.record(&inst)?;
        declarations.record(&inst)?;
        uses.record(&inst)?;
    }

    let mut info = SpirvInfo::default();
    for &Variable {
        id,
        pointer_ty,
        class,
    } in &declarations.variables
    {
        let decorations = declarations.decorations(id);
        let Some(slot) = decorations.slot() else {
            continue;
        };
        let ty = types.get(pointer_ty);
        info.variables.push(SpirvVariable {
            name: declarations.name(id).map(str::to_owned),
            slot,
            unbounded: ty.unbounded,
            kind: variable_kind(class, ty, decorations.non_writable, uses.usage_of(id)),
        });
    }

    for entry in declarations.entry_points.iter() {
        let push_constant_blocks = entry
            .interface
            .iter()
            .filter(|id| declarations.push_constant_vars.contains(id))
            .count();
        let used_slots = entry
            .interface
            .iter()
            .filter_map(|&id| declarations.decorations(id).slot())
            .collect();
        info.entry_points.insert(
            entry.name.clone(),
            SpirvEntryPoint {
                used_slots,
                push_constant_blocks,
            },
        );
    }

    Ok(info)
}

fn variable_kind(
    class: StorageClass,
    ty: Ty,
    read_only: bool,
    var_use: VariableUse,
) -> SpirvVariableKind {
    let compared = var_use.comparison;
    match (class, ty.shape) {
        (StorageClass::Uniform, _) => SpirvVariableKind::UniformBuffer,
        (StorageClass::StorageBuffer, _) => SpirvVariableKind::StorageBuffer { read_only },
        (_, Shape::Sampler) => SpirvVariableKind::Sampler { compared },
        (_, Shape::Image(image)) if image.storage => SpirvVariableKind::StorageImage {
            dimension: image.dimension,
            format: image.format,
            access: var_use.storage_access(),
        },
        (_, Shape::Image(image)) => SpirvVariableKind::Image {
            dimension: image.dimension,
            sample_type: image.sample_type,
            multisampled: image.multisampled,
            combined: ty.combined,
            compared,
            plain: var_use.plain,
        },
        (_, Shape::Int { .. } | Shape::Other) => SpirvVariableKind::Other,
    }
}

#[cfg(test)]
mod tests {
    use spirv::Op;

    use super::{instructions::MIN_VERSION, types::VariableId, *};

    /// A module made of the instructions, each one given by its opcode and operands.
    fn module(instructions: &[(Op, &[u32])]) -> Vec<u32> {
        let mut words = vec![spirv::MAGIC_NUMBER, MIN_VERSION, 0, 0, 0];
        for &(op, operands) in instructions {
            words.push(((operands.len() as u32 + 1) << 16) | op as u32);
            words.extend_from_slice(operands);
        }
        words
    }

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

    #[test]
    fn a_truncated_entry_point_is_an_error() {
        assert!(matches!(
            parse_spirv_words(&module(&[(Op::EntryPoint, &[5])])),
            Err(SpirvError::Truncated { op: Op::EntryPoint })
        ));
    }

    #[test]
    fn variables_have_their_name_and_whether_they_are_unbounded() {
        let constant = StorageClass::UniformConstant as u32;
        let name = u32::from_le_bytes(*b"s\0\0\0");
        let info = parse_spirv_words(&module(&[
            (Op::Name, &[4, name]),
            (
                Op::Decorate,
                &[4, spirv::Decoration::DescriptorSet as u32, 1],
            ),
            (Op::Decorate, &[4, spirv::Decoration::Binding as u32, 2]),
            (Op::TypeSampler, &[1]),
            (Op::TypeRuntimeArray, &[2, 1]),
            (Op::TypePointer, &[3, constant, 2]),
            (Op::Variable, &[3, 4, constant]),
        ]))
        .unwrap();

        assert_eq!(
            info.variables,
            [SpirvVariable {
                name: Some("s".into()),
                slot: (1, 2),
                unbounded: true,
                kind: SpirvVariableKind::Sampler { compared: false },
            }]
        );
    }

    #[test]
    fn an_array_of_itself_has_no_kind() {
        let constant = StorageClass::UniformConstant as u32;
        let info = parse_spirv_words(&module(&[
            (Op::TypeRuntimeArray, &[1, 1]),
            (Op::TypePointer, &[2, constant, 1]),
            (Op::Variable, &[2, 3, constant]),
            (
                Op::Decorate,
                &[3, spirv::Decoration::DescriptorSet as u32, 0],
            ),
            (Op::Decorate, &[3, spirv::Decoration::Binding as u32, 0]),
        ]))
        .unwrap();

        assert_eq!(info.variables[0].kind, SpirvVariableKind::Other);
    }

    #[test]
    fn the_image_of_a_sampled_image_is_traced_to_its_variable() {
        // an image and a sampler, put together, then the image taken back out and fetched from
        let words = module(&[
            (Op::Load, &[1, 12, 10]),
            (Op::Load, &[2, 13, 11]),
            (Op::SampledImage, &[3, 14, 12, 13]),
            (Op::Image, &[1, 15, 14]),
            (Op::ImageFetch, &[4, 16, 15, 5]),
        ]);
        let mut uses = ModuleVariableUsageTracker::default();
        for inst in iter_instructions(&words).unwrap() {
            uses.record(&inst.unwrap()).unwrap();
        }

        assert!(uses.usage_of(VariableId(10)).plain);
        assert!(!uses.usage_of(VariableId(11)).plain);
    }
}
