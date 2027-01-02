//! The reflection pass which compares what the json declares with what the SPIR-V contains, and builds the
//! [`ShaderReflection`] from both.

use std::collections::{HashMap, HashSet};

use spirv::StorageClass;

use crate::{
    error::{ReflectionError, UnsupportedType},
    slangc_json::{SlangcBinding, SlangcBindingKind, SlangcEntryPoint, SlangcInfo},
    spirv::{SpirvHeap, SpirvInfo, SpirvVariable, SpirvVariableKind},
    types::{
        BINDLESS_HEAP_BINDING_NAME, Binding, BindingCardinality, BindingFlags, BindingKind,
        EntryPoint, GLOBAL_LOOSE_UNIFORMS_BINDING_NAME, SampleType, ShaderReflection, Slot,
        StorageAccess,
    },
};

/// Reflect both the info of the slangc metadata and the SPIR-V into a single [`crate::types::ShaderReflection`] representation.
///
/// ### Entry points
///
/// Matched by name.
///
/// | json         | SPIR-V  | result                                                             |
/// |--------------|---------|--------------------------------------------------------------------|
/// | declared     | found   | `used_bindings` comes from the SPIR-V                              |
/// | declared     | missing | [`ReflectionError::EntryPointMismatch`]                            |
/// | not declared | found   | left out of the output, its push constant blocks are still checked |
///
/// ### Push constants
///
/// The json's block is the entry point's own `uniform` parameters, or else the global
/// `[[vk::push_constant]]` block.
///
/// | json block | blocks the SPIR-V entry point uses | `push_constants`             |
/// |------------|------------------------------------|------------------------------|
/// | `Some`     | 1                                  | the json's block             |
/// | `Some`     | 0                                  | `None`                       |
/// | `None`     | 0 or 1                             | `None`                       |
/// | any        | 2 or more                          | [`ReflectionError::Unsupported`] |
///
/// ### Bindings
///
/// Every binding of the json is in the output, completed by the SPIR-V variable in the same
/// `(set, binding)` slot. If several variables share a slot, the last one declared is used. There
/// is no variable when the binding was optimized out.
///
/// | json kind                         | SPIR-V variable            | result                                  |
/// |-----------------------------------|----------------------------|-----------------------------------------|
/// | `UniformBuffer`                   | any, or none               | `UniformBuffer`                         |
/// | `StorageBuffer`                   | any, or none               | `read_only` comes from the json         |
/// | `Sampler`                         | `Sampler`, depth compared  | `comparison: true`                      |
/// | `Sampler`                         | anything else, or none     | `comparison: false`                     |
/// | `Texture`, `CombinedImageSampler` | `Image`, depth compared    | `sample_type: Depth`                    |
/// | `Texture`, `CombinedImageSampler` | anything else, or none     | `sample_type` comes from the json       |
/// | `StorageTexture`                  | `StorageImage`             | `format` and `access` from the SPIR-V   |
/// | `StorageTexture`                  | anything else, or none     | `format: None`, `access: ReadWrite`     |
///
/// Bindings declared at global scope are flagged [`BindingFlags::GLOBAL_RESOURCE`]. The output is
/// sorted by slot, and those sharing theirs are flagged [`BindingFlags::ALIASED_BINDING`]: heaps
/// of several kinds, or resources bound to the same slot by hand.
///
/// ### Bindless heaps
///
/// The reflection json doesn't describe the descriptor arrays that slangc creates for `DescriptorHandle`s,
/// they come straight from the SPIR-V as unbounded arrays named [`BINDLESS_HEAP_BINDING_NAME`].
///
/// Each slot gets one [`BindingCardinality::Unbounded`] binding per kind of resource in it, flagged
/// with [`BindingFlags::BINDLESS_HANDLE_SLOT`].
///
/// A texture heap sampled both with and without depth comparison counts as two kinds. A resource with no [`BindingKind`],
/// like a texel buffer, is a [`ReflectionError::Unsupported`].
///
/// Acceleration structure handles are addresses, they have no heap.
///
/// ### Loose globals
///
/// Their implicit buffer is pinpointed by elimination: it is in a `Uniform` storage class slot of
/// the SPIR-V that no binding of the json has. Since slangc v2026.16 the json also declares the buffer's slot (in 'globalScope'), which helps settle the choice.
///
/// | json has loose globals | such slots                        | result                                        |
/// |------------------------|-----------------------------------|-----------------------------------------------|
/// | no                     | any                               | nothing added                                 |
/// | yes                    | 0                                 | nothing added, every global was optimized out |
/// | yes                    | 1                                 | `$Globals` in that slot                       |
/// | yes                    | 2 or more, one is the declared    | `$Globals` in the declared slot               |
/// | yes                    | 2 or more, none or no declared    | [`ReflectionError::Unsupported`]              |
///
/// `$Globals` is flagged [`BindingFlags::GLOBAL_LOOSE_UNIFORMS`].
///
/// **Known limitation:** other uniform buffers can be in such a slot, like the one of an entry
/// point's `uniform ConstantBuffer<T>` parameter. Alone, one is taken for `$Globals`. Among
/// several, the declared slot can point at one of them, as slangc
/// [can get it wrong](https://github.com/shader-slang/slang/issues/14013).
///
/// ### Errors
///
/// Entry points are checked first, then push constants, then loose globals, then bindless heaps.
pub(crate) fn reflect_shader(
    slangc: SlangcInfo,
    spirv: SpirvInfo,
) -> Result<ShaderReflection, ReflectionError> {
    let entry_points = reflect_entry_points(slangc.entry_points, &spirv)?;

    // when several variables share a slot, the last one declared describes it
    let variables: HashMap<Slot, &SpirvVariable> =
        spirv.variables.iter().map(|v| (v.slot, v)).collect();

    let mut bindings: Vec<Binding> = slangc
        .bindings
        .into_iter()
        .map(|declared| {
            let found = variables.get(&declared.slot).copied();
            reflect_binding(declared, found)
        })
        .collect();

    if slangc.has_loose_globals {
        let loose_globals = find_loose_globals(&bindings, &spirv, slangc.loose_globals_slot)?;
        bindings.extend(loose_globals);
    }
    bindings.extend(reflect_bindless_heaps(&spirv.bindless_heaps)?);
    bindings.sort_by_key(Binding::slot);

    // flag bindings which share an aliased slot
    flag_aliased_bindings(&mut bindings);

    Ok(ShaderReflection {
        bindings,
        entry_points,
    })
}

/// Adds to each declared entry point what the SPIR-V shows it uses.
fn reflect_entry_points(
    declared: Vec<SlangcEntryPoint>,
    spirv: &SpirvInfo,
) -> Result<HashMap<String, EntryPoint>, ReflectionError> {
    let mut entry_points = HashMap::new();
    for entry in declared {
        let Some(found) = spirv.entry_points.get(&entry.name) else {
            return Err(ReflectionError::EntryPointMismatch { name: entry.name });
        };
        entry_points.insert(
            entry.name,
            EntryPoint {
                stage: entry.stage,
                workgroup_size: entry.workgroup_size,
                vertex_inputs: entry.vertex_inputs,
                used_bindings: found.used_slots.clone(),
                // the json lists the global block for every entry point, the SPIR-V tells which
                // ones use it
                push_constants: entry
                    .push_constants
                    .filter(|_| found.push_constant_blocks > 0),
            },
        );
    }

    if let Some((name, _)) = spirv
        .entry_points
        .iter()
        .find(|(_, entry)| entry.push_constant_blocks > 1)
    {
        return Err(UnsupportedType {
            name: name.clone(),
            detail: "uses several push constant blocks and Vulkan allows one per entry point, \
                     don't mix a `[[vk::push_constant]]` block with `uniform` parameters"
                .into(),
        }
        .into());
    }

    Ok(entry_points)
}

/// Completes a declared binding with what its SPIR-V variable shows. `found` is `None` for a
/// binding that was optimized out.
fn reflect_binding(declared: SlangcBinding, found: Option<&SpirvVariable>) -> Binding {
    use SlangcBindingKind as Declared;
    use SpirvVariableKind as Found;

    let found = found.map(|variable| variable.kind);
    // sampled with depth comparison, the json doesn't tell
    let sample_type = |declared| match found {
        Some(Found::Image { compared: true }) => SampleType::Depth,
        _ => declared,
    };

    let kind = match declared.kind {
        Declared::UniformBuffer => BindingKind::UniformBuffer,
        Declared::StorageBuffer { read_only } => BindingKind::StorageBuffer { read_only },
        Declared::Sampler => BindingKind::Sampler {
            comparison: matches!(found, Some(Found::Sampler { compared: true })),
        },
        Declared::Texture {
            dimension,
            sample_type: declared,
            multisampled,
        } => BindingKind::Texture {
            dimension,
            sample_type: sample_type(declared),
            multisampled,
        },
        Declared::CombinedImageSampler {
            dimension,
            sample_type: declared,
            multisampled,
        } => BindingKind::CombinedImageSampler {
            dimension,
            sample_type: sample_type(declared),
            multisampled,
        },
        Declared::StorageTexture { dimension } => {
            let (format, access) = match found {
                Some(Found::StorageImage { format, access }) => (format, access),
                _ => (None, StorageAccess::ReadWrite),
            };
            BindingKind::StorageTexture {
                dimension,
                format,
                access,
            }
        }
    };

    let mut flags = BindingFlags::empty();
    flags.set(BindingFlags::GLOBAL_RESOURCE, declared.is_global);

    Binding {
        name: declared.name,
        set: declared.slot.0,
        binding: declared.slot.1,
        cardinality: declared.cardinality,
        kind,
        attributes: declared.attributes,
        flags,
    }
}

/// Flags the bindings that share their slot. `bindings` must be sorted by slot.
fn flag_aliased_bindings(bindings: &mut [Binding]) {
    for group in bindings.chunk_by_mut(|a, b| a.slot() == b.slot()) {
        if group.len() > 1 {
            for binding in group {
                binding.flags |= BindingFlags::ALIASED_BINDING;
            }
        }
    }
}

/// One binding per slot and kind of the `DescriptorHandle` heaps.
fn reflect_bindless_heaps(heaps: &[SpirvHeap]) -> Result<Vec<Binding>, UnsupportedType> {
    let mut seen = HashSet::new();
    let mut bindings = Vec::new();

    for heap in heaps {
        let kind = heap.kind.map_err(|()| UnsupportedType {
            name: BINDLESS_HEAP_BINDING_NAME.into(),
            detail: "can't describe a `DescriptorHandle` to this kind of resource".into(),
        })?;

        // handles of different types can be alike once reduced to a kind
        if seen.insert((heap.slot, kind)) {
            bindings.push(Binding {
                name: BINDLESS_HEAP_BINDING_NAME.into(),
                set: heap.slot.0,
                binding: heap.slot.1,
                cardinality: BindingCardinality::Unbounded,
                kind,
                attributes: Vec::new(),
                flags: BindingFlags::BINDLESS_HANDLE_SLOT,
            });
        }
    }
    Ok(bindings)
}

/// The implicit buffer of the loose globals: the uniform buffer of the SPIR-V that none of the
/// `described` bindings accounts for. `declared` is where the json says it is, which picks one
/// when there are several.
///
/// `None` if there is no such buffer, which means that every
/// global was optimized out.
fn find_loose_globals(
    described: &[Binding],
    spirv: &SpirvInfo,
    declared: Option<Slot>,
) -> Result<Option<Binding>, UnsupportedType> {
    let described: HashSet<Slot> = described.iter().map(Binding::slot).collect();
    let undescribed: HashSet<Slot> = spirv
        .variables
        .iter()
        .filter(|v| v.class == StorageClass::Uniform && !described.contains(&v.slot))
        .map(|v| v.slot)
        .collect();

    // FIXME: `declared` can be wrong, so it only breaks ties. If it names another of the
    // candidates, `$Globals` is put in the wrong slot
    // https://github.com/shader-slang/slang/issues/14013
    let slot = match declared.filter(|slot| undescribed.contains(slot)) {
        Some(slot) => Some(slot),
        None if undescribed.len() > 1 => {
            return Err(UnsupportedType {
                name: GLOBAL_LOOSE_UNIFORMS_BINDING_NAME.into(),
                detail: "can't tell which uniform buffer holds the loose globals, \
                         wrap them in a ConstantBuffer or a ParameterBlock"
                    .into(),
            });
        }
        // the only one, whatever the json says
        None => undescribed.into_iter().next(),
    };

    Ok(slot.map(|(set, binding)| Binding {
        name: GLOBAL_LOOSE_UNIFORMS_BINDING_NAME.into(),
        set,
        binding,
        cardinality: BindingCardinality::Single,
        kind: BindingKind::UniformBuffer,
        attributes: Vec::new(),
        flags: BindingFlags::GLOBAL_LOOSE_UNIFORMS,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        spirv::SpirvEntryPoint,
        types::{PushConstantBlock, ShaderStage, StorageFormat, TextureDimension},
    };

    fn heap(slot: Slot, kind: BindingKind) -> SpirvHeap {
        SpirvHeap {
            slot,
            kind: Ok(kind),
        }
    }

    fn declared(name: &str, slot: Slot, kind: SlangcBindingKind) -> SlangcBinding {
        SlangcBinding {
            name: name.into(),
            slot,
            cardinality: BindingCardinality::Single,
            kind,
            attributes: Vec::new(),
            is_global: false,
        }
    }

    fn variable(slot: Slot, class: StorageClass, kind: SpirvVariableKind) -> SpirvVariable {
        SpirvVariable { slot, class, kind }
    }

    fn uniform_buffer(slot: Slot) -> SpirvVariable {
        variable(slot, StorageClass::Uniform, SpirvVariableKind::Other)
    }

    fn compute_entry(name: &str, push_constant_size: Option<u32>) -> SlangcEntryPoint {
        SlangcEntryPoint {
            name: name.into(),
            stage: Some(ShaderStage::Compute),
            workgroup_size: [1, 1, 1],
            vertex_inputs: Vec::new(),
            push_constants: push_constant_size.map(|size| PushConstantBlock {
                size,
                attributes: Vec::new(),
                fields: Vec::new(),
            }),
        }
    }

    fn used_entry(push_constant_blocks: usize) -> SpirvEntryPoint {
        SpirvEntryPoint {
            used_slots: HashSet::new(),
            push_constant_blocks,
        }
    }

    /// The reflection of bindings alone, with loose globals.
    fn with_loose_globals(
        bindings: Vec<SlangcBinding>,
        variables: Vec<SpirvVariable>,
    ) -> Result<ShaderReflection, ReflectionError> {
        with_declared_slot(None, bindings, variables)
    }

    /// [`with_loose_globals`], when the json also declares the buffer's slot.
    fn with_declared_slot(
        loose_globals_slot: Option<Slot>,
        bindings: Vec<SlangcBinding>,
        variables: Vec<SpirvVariable>,
    ) -> Result<ShaderReflection, ReflectionError> {
        reflect_shader(
            SlangcInfo {
                bindings,
                has_loose_globals: true,
                loose_globals_slot,
                entry_points: Vec::new(),
            },
            SpirvInfo {
                variables,
                ..Default::default()
            },
        )
    }

    fn slots(reflection: &ShaderReflection) -> Vec<(&str, Slot)> {
        reflection
            .bindings
            .iter()
            .map(|b| (b.name.as_str(), b.slot()))
            .collect()
    }

    #[test]
    fn an_entry_point_missing_from_the_spirv_is_an_error() {
        let slangc = SlangcInfo {
            entry_points: vec![compute_entry("csMain", None)],
            ..Default::default()
        };
        assert!(matches!(
            reflect_shader(slangc, SpirvInfo::default()),
            Err(ReflectionError::EntryPointMismatch { name }) if name == "csMain"
        ));
    }

    #[test]
    fn only_the_entry_points_using_push_constants_keep_their_block() {
        let slangc = SlangcInfo {
            entry_points: vec![
                compute_entry("uses", Some(24)),
                compute_entry("idle", Some(56)),
            ],
            ..Default::default()
        };
        let spirv = SpirvInfo {
            entry_points: [
                ("uses".to_owned(), used_entry(1)),
                ("idle".to_owned(), used_entry(0)),
            ]
            .into(),
            ..Default::default()
        };
        let reflection = reflect_shader(slangc, spirv).unwrap();

        assert!(reflection.entry_points["idle"].push_constants.is_none());
        assert_eq!(reflection.max_push_constant_size(), 24);
        assert_eq!(
            reflection.push_constant_stages(),
            [ShaderStage::Compute].into()
        );
        // a block without fields covers its whole size
        assert_eq!(
            reflection.push_constant_ranges()[&ShaderStage::Compute],
            0..24
        );
    }

    // built by hand: newer slangc versions refuse to compile such a shader
    #[test]
    fn an_entry_point_with_two_push_constant_blocks_is_an_error() {
        let slangc = SlangcInfo {
            entry_points: vec![compute_entry("csMain", Some(16))],
            ..Default::default()
        };
        let spirv = SpirvInfo {
            entry_points: [("csMain".to_owned(), used_entry(2))].into(),
            ..Default::default()
        };
        assert!(matches!(
            reflect_shader(slangc, spirv),
            Err(ReflectionError::Unsupported(err)) if err.name == "csMain"
        ));
    }

    #[test]
    fn the_spirv_completes_the_declared_bindings() {
        use SlangcBindingKind as Declared;
        use SpirvVariableKind as Found;

        let texture = Declared::Texture {
            dimension: TextureDimension::D2,
            sample_type: SampleType::Float { filterable: true },
            multisampled: false,
        };
        let storage = Declared::StorageTexture {
            dimension: TextureDimension::D2,
        };
        let constant = StorageClass::UniformConstant;
        let reflection = reflect_shader(
            SlangcInfo {
                bindings: vec![
                    declared("depth", (0, 0), texture),
                    declared("sampler", (0, 1), Declared::Sampler),
                    declared("written", (0, 2), storage),
                    declared("optimizedOut", (0, 3), storage),
                ],
                ..Default::default()
            },
            SpirvInfo {
                variables: vec![
                    variable((0, 0), constant, Found::Image { compared: true }),
                    variable((0, 1), constant, Found::Sampler { compared: true }),
                    variable(
                        (0, 2),
                        constant,
                        Found::StorageImage {
                            format: Some(StorageFormat::R32Float),
                            access: StorageAccess::WriteOnly,
                        },
                    ),
                ],
                ..Default::default()
            },
        )
        .unwrap();

        let kinds: Vec<_> = reflection.bindings.iter().map(|b| b.kind).collect();
        assert_eq!(
            kinds,
            [
                BindingKind::Texture {
                    dimension: TextureDimension::D2,
                    sample_type: SampleType::Depth,
                    multisampled: false,
                },
                BindingKind::Sampler { comparison: true },
                BindingKind::StorageTexture {
                    dimension: TextureDimension::D2,
                    format: Some(StorageFormat::R32Float),
                    access: StorageAccess::WriteOnly,
                },
                BindingKind::StorageTexture {
                    dimension: TextureDimension::D2,
                    format: None,
                    access: StorageAccess::ReadWrite,
                },
            ]
        );
    }

    #[test]
    fn the_last_variable_of_an_aliased_slot_describes_it() {
        let sampler = |compared| {
            variable(
                (0, 0),
                StorageClass::UniformConstant,
                SpirvVariableKind::Sampler { compared },
            )
        };
        let reflection = with_loose_globals(
            vec![declared("s", (0, 0), SlangcBindingKind::Sampler)],
            vec![sampler(false), sampler(true)],
        )
        .unwrap();
        assert_eq!(
            reflection.bindings[0].kind,
            BindingKind::Sampler { comparison: true }
        );
    }

    #[test]
    fn the_loose_globals_are_in_the_undescribed_uniform_buffer() {
        let frame = || declared("frame", (0, 1), SlangcBindingKind::UniformBuffer);

        // two variables in the same slot are one buffer
        let reflection = with_loose_globals(
            vec![frame()],
            vec![
                uniform_buffer((0, 1)),
                uniform_buffer((0, 0)),
                uniform_buffer((0, 0)),
            ],
        )
        .unwrap();
        assert_eq!(
            slots(&reflection),
            [
                (GLOBAL_LOOSE_UNIFORMS_BINDING_NAME, (0, 0)),
                ("frame", (0, 1))
            ]
        );

        // every global was optimized out
        let reflection = with_loose_globals(vec![frame()], vec![uniform_buffer((0, 1))]).unwrap();
        assert_eq!(slots(&reflection), [("frame", (0, 1))]);
    }

    #[test]
    fn the_declared_slot_picks_among_several_buffers() {
        let reflection = with_declared_slot(
            Some((1, 0)),
            Vec::new(),
            vec![uniform_buffer((0, 0)), uniform_buffer((1, 0))],
        )
        .unwrap();
        assert_eq!(
            slots(&reflection),
            [(GLOBAL_LOOSE_UNIFORMS_BINDING_NAME, (1, 0))]
        );
    }

    #[test]
    fn the_spirv_wins_over_the_declared_slot() {
        // the only buffer, wherever the json puts it
        let reflection =
            with_declared_slot(Some((0, 0)), Vec::new(), vec![uniform_buffer((0, 1))]).unwrap();
        assert_eq!(
            slots(&reflection),
            [(GLOBAL_LOOSE_UNIFORMS_BINDING_NAME, (0, 1))]
        );

        // every global was optimized out
        let reflection = with_declared_slot(Some((0, 0)), Vec::new(), Vec::new()).unwrap();
        assert!(reflection.bindings.is_empty());

        // a declared slot that no candidate has settles nothing
        assert!(matches!(
            with_declared_slot(
                Some((2, 0)),
                Vec::new(),
                vec![uniform_buffer((0, 0)), uniform_buffer((1, 0))],
            ),
            Err(ReflectionError::Unsupported(_))
        ));
    }

    #[test]
    fn several_undescribed_uniform_buffers_are_ambiguous() {
        let result = with_loose_globals(
            Vec::new(),
            vec![uniform_buffer((0, 0)), uniform_buffer((1, 0))],
        );
        assert!(matches!(
            result,
            Err(ReflectionError::Unsupported(err)) if err.name == GLOBAL_LOOSE_UNIFORMS_BINDING_NAME
        ));
    }

    #[test]
    fn heaps_have_one_binding_per_slot_and_kind() {
        let buffer = BindingKind::StorageBuffer { read_only: true };
        let sampler = BindingKind::Sampler { comparison: false };
        let reflection = reflect_shader(
            SlangcInfo::default(),
            SpirvInfo {
                bindless_heaps: vec![
                    heap((1, 2), buffer),
                    heap((1, 0), sampler),
                    heap((1, 2), BindingKind::UniformBuffer),
                    heap((1, 2), buffer),
                    heap((1, 0), sampler),
                ],
                ..Default::default()
            },
        )
        .unwrap();

        let found: Vec<_> = reflection
            .bindings
            .iter()
            .map(|b| (b.slot(), b.kind, b.flags))
            .collect();
        // the sampler is repeated but is one kind, so its slot isn't aliased
        let alone = BindingFlags::BINDLESS_HANDLE_SLOT;
        let aliased = alone | BindingFlags::ALIASED_BINDING;
        assert_eq!(
            found,
            [
                ((1, 0), sampler, alone),
                ((1, 2), buffer, aliased),
                ((1, 2), BindingKind::UniformBuffer, aliased),
            ]
        );
    }

    #[test]
    fn declared_bindings_sharing_a_slot_are_flagged() {
        let sampler = |name, slot| declared(name, slot, SlangcBindingKind::Sampler);
        let reflection = reflect_shader(
            SlangcInfo {
                bindings: vec![
                    sampler("a", (0, 0)),
                    sampler("alone", (0, 1)),
                    sampler("b", (0, 0)),
                ],
                ..Default::default()
            },
            SpirvInfo::default(),
        )
        .unwrap();

        let flags: Vec<_> = reflection
            .bindings
            .iter()
            .map(|b| (b.name.as_str(), b.flags))
            .collect();
        let aliased = BindingFlags::ALIASED_BINDING;
        assert_eq!(
            flags,
            [
                ("a", aliased),
                ("b", aliased),
                ("alone", BindingFlags::empty())
            ]
        );
    }

    #[test]
    fn a_heap_without_a_binding_kind_is_an_error() {
        let spirv = SpirvInfo {
            bindless_heaps: vec![SpirvHeap {
                slot: (1, 2),
                kind: Err(()),
            }],
            ..Default::default()
        };
        assert!(matches!(
            reflect_shader(SlangcInfo::default(), spirv),
            Err(ReflectionError::Unsupported(err)) if err.name == BINDLESS_HEAP_BINDING_NAME
        ));
    }

    #[test]
    fn heaps_are_not_taken_for_the_loose_globals() {
        let reflection = reflect_shader(
            SlangcInfo {
                has_loose_globals: true,
                ..Default::default()
            },
            SpirvInfo {
                variables: vec![uniform_buffer((0, 0))],
                bindless_heaps: vec![heap((1, 2), BindingKind::UniformBuffer)],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            slots(&reflection),
            [
                (GLOBAL_LOOSE_UNIFORMS_BINDING_NAME, (0, 0)),
                (BINDLESS_HEAP_BINDING_NAME, (1, 2)),
            ]
        );
    }
}
