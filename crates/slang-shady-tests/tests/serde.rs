//! `ShaderReflection` survives a trip through serde with the `serde` feature.

use slang_shady::{BindingFlags, ShaderReflection};
use slang_shady_tests as testdata;

#[test]
fn reflection_round_trips_through_json() {
    // between them, every binding flag
    for name in ["fill", "globals", "flags"] {
        assert_round_trip(name);
    }
}

fn assert_round_trip(fixture: &str) {
    let original = testdata::reflect_shader_fixture(fixture);

    let json = serde_json::to_string(&original).unwrap();
    let restored: ShaderReflection = serde_json::from_str(&json).unwrap();

    assert_eq!(restored.bindings.len(), original.bindings.len());
    for (a, b) in original.bindings.iter().zip(&restored.bindings) {
        assert_eq!(
            (&a.name, a.slot(), a.count, a.kind),
            (&b.name, b.slot(), b.count, b.kind)
        );
        assert_eq!(a.attributes, b.attributes);
        assert_eq!(a.flags, b.flags);
    }
    assert_eq!(restored.entry_points.len(), original.entry_points.len());
    for (name, a) in &original.entry_points {
        let b = &restored.entry_points[name];
        assert_eq!((a.stage, a.workgroup_size), (b.stage, b.workgroup_size));
        assert_eq!(a.used_bindings, b.used_bindings);
    }
}

#[test]
fn binding_flags_serialize_as_their_names() {
    // saved reflections hold these names: renaming a flag breaks them
    for (flags, json) in [
        (BindingFlags::empty(), r#""""#),
        (
            BindingFlags::GLOBAL_LOOSE_UNIFORMS,
            r#""GLOBAL_LOOSE_UNIFORMS""#,
        ),
        (BindingFlags::GLOBAL_RESOURCE, r#""GLOBAL_RESOURCE""#),
    ] {
        assert_eq!(serde_json::to_string(&flags).unwrap(), json);
        assert_eq!(serde_json::from_str::<BindingFlags>(json).unwrap(), flags);
    }
}

#[test]
fn push_constants_round_trip_through_json() {
    let original = testdata::reflect_shader_fixture("triangle");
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
    let original = testdata::reflect_shader_fixture("push_attrs");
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
