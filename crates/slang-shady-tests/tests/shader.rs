//! What the SPIR-V adds to the reflection json of the testdata shaders, and loading from files.

use std::collections::HashSet;

use slang_shady::{
    Binding, GLOBALS_NAME, ReflectionError, ShaderReflection, Slot,
    types::{BindingKind, SampleType, StorageAccess, StorageFormat, TextureDimension},
};
use slang_shady_tests as testdata;

fn fill(with_spirv: bool) -> ShaderReflection {
    let spirv = testdata::get_shader_fixture_spirv("fill");
    ShaderReflection::from_sources(
        &testdata::get_shader_fixture_reflection_data("fill"),
        with_spirv.then_some(spirv.as_slice()),
    )
    .unwrap()
}

fn kind(reflection: &ShaderReflection, name: &str) -> BindingKind {
    reflection
        .binding(name)
        .unwrap_or_else(|| panic!("no binding named {name}"))
        .kind
}

#[test]
fn json_alone_leaves_the_spirv_details_at_their_defaults() {
    let reflection = fill(false);

    assert!(!reflection.spirv_scanned);
    assert_eq!(
        kind(&reflection, "params.shadow"),
        BindingKind::Texture {
            dimension: TextureDimension::D2,
            sample_type: SampleType::Float { filterable: true },
            multisampled: false,
        }
    );
    assert_eq!(
        kind(&reflection, "params.shadowSampler"),
        BindingKind::Sampler { comparison: false }
    );
    assert!(matches!(
        kind(&reflection, "target"),
        BindingKind::StorageTexture {
            format: None,
            access: StorageAccess::ReadWrite,
            ..
        }
    ));
    let entry = &reflection.entry_points["csMain"];
    assert_eq!(entry.used_bindings, None);
    assert_eq!(entry.uses((0, 0)), None);
}

#[test]
fn spirv_fills_in_depth_comparison_and_storage_details() {
    let reflection = fill(true);

    assert!(reflection.spirv_scanned);
    assert!(matches!(
        kind(&reflection, "params.shadow"),
        BindingKind::Texture {
            sample_type: SampleType::Depth,
            ..
        }
    ));
    assert_eq!(
        kind(&reflection, "params.shadowSampler"),
        BindingKind::Sampler { comparison: true }
    );
    // the shader only writes to it, slang doesn't decorate that
    assert!(matches!(
        kind(&reflection, "target"),
        BindingKind::StorageTexture {
            format: Some(StorageFormat::Rgba16Float),
            access: StorageAccess::WriteOnly,
            ..
        }
    ));
    // plain buffers aren't touched
    assert_eq!(
        kind(&reflection, "output"),
        BindingKind::StorageBuffer { read_only: false }
    );
}

#[test]
fn spirv_lists_the_slots_each_entry_point_uses() {
    let reflection = fill(true);
    let entry = &reflection.entry_points["csMain"];

    let expected: HashSet<Slot> = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)].into();
    assert_eq!(entry.used_bindings.as_ref(), Some(&expected));
    assert_eq!(entry.uses((1, 1)), Some(true));
    assert_eq!(entry.uses((2, 0)), Some(false));
    assert_eq!(entry.workgroup_size, [8, 8, 1]);
}

#[test]
fn loose_globals_only_get_a_binding_with_the_spirv() {
    let json = testdata::get_shader_fixture_reflection_data("globals");
    let spirv = testdata::get_shader_fixture_spirv("globals");

    let without = ShaderReflection::from_sources(&json, None).unwrap();
    assert!(without.has_global_uniforms);
    assert!(without.binding(GLOBALS_NAME).is_none());

    let with = ShaderReflection::from_sources(&json, Some(&spirv)).unwrap();
    let globals = with.binding(GLOBALS_NAME).unwrap();
    assert_eq!(globals.slot(), (0, 0));
    assert_eq!(globals.kind, BindingKind::UniformBuffer);
    // bindings come in slot order, the globals' buffer included
    let slots: Vec<_> = with.bindings.iter().map(Binding::slot).collect();
    assert!(slots.is_sorted());
    assert_eq!(slots.len(), without.bindings.len() + 1);
}

#[test]
fn load_reads_the_files_and_the_binary_is_optional() {
    let dir = testdata::get_shader_fixture_path("");

    let json_only = ShaderReflection::load(dir.join("fill.json"), None).unwrap();
    assert!(!json_only.spirv_scanned);

    let both = ShaderReflection::load(dir.join("fill.json"), Some(&dir.join("fill.spv"))).unwrap();
    assert!(both.spirv_scanned);
    assert_eq!(both.bindings.len(), json_only.bindings.len());

    assert!(matches!(
        ShaderReflection::load(dir.join("missing.json"), None),
        Err(ReflectionError::Io { .. })
    ));
    assert!(matches!(
        ShaderReflection::load(dir.join("fill.json"), Some(&dir.join("fill.json"))),
        Err(ReflectionError::Spirv(_))
    ));
}
