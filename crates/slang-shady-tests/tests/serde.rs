//! `ShaderReflection` survives a trip through serde with the `serde` feature.

use slang_shady::ShaderReflection;
use slang_shady_tests as testdata;

#[test]
fn reflection_round_trips_through_json() {
    let spirv = testdata::get_shader_fixture_spirv("fill");
    let original = ShaderReflection::from_sources(
        &testdata::get_shader_fixture_reflection_data("fill"),
        Some(&spirv),
    )
    .unwrap();

    let json = serde_json::to_string(&original).unwrap();
    let restored: ShaderReflection = serde_json::from_str(&json).unwrap();

    assert_eq!(restored.bindings.len(), original.bindings.len());
    for (a, b) in original.bindings.iter().zip(&restored.bindings) {
        assert_eq!(
            (&a.name, a.slot(), a.count, a.kind),
            (&b.name, b.slot(), b.count, b.kind)
        );
        assert_eq!(a.attributes, b.attributes);
    }
    assert_eq!(restored.has_global_uniforms, original.has_global_uniforms);
    assert_eq!(restored.spirv_scanned, original.spirv_scanned);
    assert_eq!(restored.entry_points.len(), original.entry_points.len());
    for (name, a) in &original.entry_points {
        let b = &restored.entry_points[name];
        assert_eq!((a.stage, a.workgroup_size), (b.stage, b.workgroup_size));
        assert_eq!(a.used_bindings, b.used_bindings);
    }
}

#[test]
fn push_constants_round_trip_through_json() {
    let spirv = testdata::get_shader_fixture_spirv("triangle");
    let original = ShaderReflection::from_sources(
        &testdata::get_shader_fixture_reflection_data("triangle"),
        Some(&spirv),
    )
    .unwrap();
    assert!(original.max_push_constant_size() > 0);

    let json = serde_json::to_string(&original).unwrap();
    let restored: ShaderReflection = serde_json::from_str(&json).unwrap();

    assert_eq!(
        restored.max_push_constant_size(),
        original.max_push_constant_size()
    );
    assert_eq!(
        restored.push_constant_ranges(),
        original.push_constant_ranges()
    );
}

#[test]
fn entry_point_push_constants_round_trip_through_json() {
    let original = ShaderReflection::from_sources(
        &testdata::get_shader_fixture_reflection_data("push_attrs"),
        None,
    )
    .unwrap();
    let block = original.entry_points["csMain"]
        .push_constants
        .as_ref()
        .unwrap();
    assert!(block.fields.iter().any(|f| !f.attributes.is_empty()));

    let json = serde_json::to_string(&original).unwrap();
    let restored: ShaderReflection = serde_json::from_str(&json).unwrap();

    for (name, entry) in &original.entry_points {
        assert_eq!(
            restored.entry_points[name].push_constants, entry.push_constants,
            "{name}"
        );
    }
}
