//! Which entry points use what according to the shader reflection, loading from files, and the errors.

use std::collections::HashSet;

use slang_shady::{ReflectionError, ShaderReflection, Slot, types::ShaderStage};
use slang_shady_tests as testdata;

#[test]
fn spirv_lists_the_slots_each_entry_point_uses() {
    let reflection = testdata::reflect_shader_fixture("fill");
    let entry = &reflection.entry_points["csMain"];

    let expected: HashSet<Slot> = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)].into();
    assert_eq!(entry.used_bindings, expected);
    assert!(entry.uses((1, 1)));
    assert!(!entry.uses((2, 0)));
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
