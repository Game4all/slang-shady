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
    assert_eq!(restored.immediates, original.immediates);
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
fn immediates_round_trip_through_json() {
    let spirv = testdata::get_shader_fixture_spirv("triangle");
    let original = ShaderReflection::from_sources(
        &testdata::get_shader_fixture_reflection_data("triangle"),
        Some(&spirv),
    )
    .unwrap();
    assert!(original.immediates.is_some());

    let json = serde_json::to_string(&original).unwrap();
    let restored: ShaderReflection = serde_json::from_str(&json).unwrap();

    assert_eq!(restored.immediates, original.immediates);
}
