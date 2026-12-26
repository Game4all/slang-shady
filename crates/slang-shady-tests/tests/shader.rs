//! What the SPIR-V adds to the reflection json of the testdata shaders, and loading from files.

use std::collections::HashSet;

use slang_shady::{
    Binding, BindingFlags, GLOBAL_LOOSE_UNIFORMS_BINDING_NAME, ReflectionError, ShaderReflection,
    Slot,
    types::{BindingKind, SampleType, ShaderStage, StorageAccess, StorageFormat},
};
use slang_shady_tests as testdata;

fn kind(reflection: &ShaderReflection, name: &str) -> BindingKind {
    reflection
        .binding(name)
        .unwrap_or_else(|| panic!("no binding named {name}"))
        .kind
}

#[test]
fn spirv_fills_in_depth_comparison_and_storage_details() {
    let reflection = testdata::reflect_shader_fixture("fill");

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
fn spirv_marks_depth_compared_combined_image_samplers() {
    let reflection = testdata::reflect_shader_fixture("combined");
    let sample_type = |name| match kind(&reflection, name) {
        BindingKind::CombinedImageSampler { sample_type, .. } => sample_type,
        other => panic!("{name} is {other:?}"),
    };

    assert_eq!(sample_type("shadow"), SampleType::Depth);
    for name in ["material.albedo", "color", "many", "sky"] {
        assert_eq!(
            sample_type(name),
            SampleType::Float { filterable: true },
            "{name}"
        );
    }
    let entry = &reflection.entry_points["csMain"];
    for binding in &reflection.bindings {
        assert!(entry.uses(binding.slot()), "{}", binding.name);
    }
}

#[test]
fn spirv_lists_the_slots_each_entry_point_uses() {
    let reflection = testdata::reflect_shader_fixture("fill");
    let entry = &reflection.entry_points["csMain"];

    let expected: HashSet<Slot> = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)].into();
    assert_eq!(entry.used_bindings, expected);
    assert!(entry.uses((1, 1)));
    assert!(!entry.uses((2, 0)));
    assert_eq!(entry.workgroup_size, [8, 8, 1]);
}

#[test]
fn spirv_narrows_push_constant_stages_to_their_users() {
    for name in ["triangle", "vertex_id"] {
        let reflection = testdata::reflect_shader_fixture(name);

        assert_eq!(
            reflection.push_constant_stages(),
            [ShaderStage::Vertex].into(),
            "{name}"
        );
    }
}

#[test]
fn spirv_keeps_every_stage_that_uses_the_push_constants() {
    // the fragment stage reads the block through a function, vsUniform is the only vertex entry
    // point using push constants. Its parameters (20 bytes) outsize the block (16).
    let reflection = testdata::reflect_shader_fixture("push_constants");
    assert_eq!(reflection.max_push_constant_size(), 20);
    assert_eq!(
        reflection.push_constant_stages(),
        [
            ShaderStage::Vertex,
            ShaderStage::Fragment,
            ShaderStage::Compute
        ]
        .into()
    );

    // each stage declares the bytes its own entry points read
    assert_eq!(
        reflection.push_constant_ranges(),
        [
            (ShaderStage::Vertex, 0..20),
            (ShaderStage::Fragment, 0..16),
            (ShaderStage::Compute, 0..16)
        ]
        .into()
    );
    assert!(reflection.entry_points["vsMain"].push_constants.is_none());
}

#[test]
fn an_entry_point_with_two_push_constant_blocks_is_an_error() {
    let json = testdata::get_shader_fixture_reflection_data("two_blocks");
    let spirv = testdata::get_shader_fixture_spirv("two_blocks");

    assert!(matches!(
        ShaderReflection::from_sources(&json, &spirv),
        Err(ReflectionError::Unsupported(err)) if err.name == "csMain"
    ));
}

#[test]
fn loose_globals_get_a_binding_from_the_spirv() {
    let reflection = testdata::reflect_shader_fixture("globals");

    let globals = reflection
        .binding(GLOBAL_LOOSE_UNIFORMS_BINDING_NAME)
        .unwrap();
    assert_eq!(globals.slot(), (0, 0));
    assert_eq!(globals.kind, BindingKind::UniformBuffer);
    assert_eq!(globals.flags, BindingFlags::GLOBAL_LOOSE_UNIFORMS);
    // bindings come in slot order, the globals' buffer included
    let slots: Vec<_> = reflection.bindings.iter().map(Binding::slot).collect();
    assert!(slots.is_sorted());
}

#[test]
fn load_reads_both_files() {
    let dir = testdata::get_shader_fixture_path("");
    let (json, spv) = (dir.join("fill.json"), dir.join("fill.spv"));

    let reflection = ShaderReflection::load(&json, &spv).unwrap();
    assert!(!reflection.bindings.is_empty());

    assert!(matches!(
        ShaderReflection::load(dir.join("missing.json"), &spv),
        Err(ReflectionError::Io { .. })
    ));
    assert!(matches!(
        ShaderReflection::load(&json, dir.join("missing.spv")),
        Err(ReflectionError::Io { .. })
    ));
    assert!(matches!(
        ShaderReflection::load(&json, &json),
        Err(ReflectionError::Spirv(_))
    ));
}

#[test]
fn files_from_different_shaders_are_an_error() {
    let json = testdata::get_shader_fixture_reflection_data("fill");
    let spirv = testdata::get_shader_fixture_spirv("triangle");

    assert!(matches!(
        ShaderReflection::from_sources(&json, &spirv),
        Err(ReflectionError::EntryPointMismatch { name }) if name == "csMain"
    ));
}

#[test]
fn spirv_drops_the_global_block_from_entry_points_not_using_it() {
    let json = testdata::get_shader_fixture_reflection_data("push_attrs");
    let spirv = testdata::get_shader_fixture_spirv("push_attrs");

    let reflection = ShaderReflection::from_sources(&json, &spirv).unwrap();
    for name in ["csMain", "csOther"] {
        let block = reflection.entry_points[name]
            .push_constants
            .as_ref()
            .unwrap();
        assert_eq!(block.size, 72, "{name}");
        assert_eq!(block.fields.len(), 8, "{name}");
    }
    assert!(reflection.entry_points["csIdle"].push_constants.is_none());
    assert_eq!(
        reflection.push_constant_stages(),
        [ShaderStage::Compute].into()
    );

    // entry points with their own parameters keep their blocks, those without any have none
    let json = testdata::get_shader_fixture_reflection_data("distinct_uniforms");
    let spirv = testdata::get_shader_fixture_spirv("distinct_uniforms");
    let reflection = ShaderReflection::from_sources(&json, &spirv).unwrap();
    assert!(reflection.entry_points["csFirst"].push_constants.is_some());
    assert!(reflection.entry_points["csSecond"].push_constants.is_some());
    assert!(reflection.entry_points["csNone"].push_constants.is_none());
}
