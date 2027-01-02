//! Testing `serde` feature works with ShaderReflection

use slang_shady::{BindingFlags, ShaderReflection, types::EntryPoint};
use slang_shady_tests as testdata;

#[test]
fn reflection_round_trips_through_json() {
    // between them: every binding flag, attributes, push constant fields and vertex inputs
    for name in [
        "bindless",
        "descriptor_arrays",
        "fill",
        "flags",
        "named",
        "push_attrs",
        "triangle",
    ] {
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
            (&a.name, a.slot(), a.cardinality, a.kind),
            (&b.name, b.slot(), b.cardinality, b.kind)
        );
        assert_eq!(a.attributes, b.attributes);
        assert_eq!(a.flags, b.flags);
    }
    assert_eq!(restored.entry_points.len(), original.entry_points.len());
    for (name, a) in &original.entry_points {
        let b = &restored.entry_points[name];
        assert_eq!((a.stage, a.workgroup_size), (b.stage, b.workgroup_size));
        assert_eq!(a.used_bindings, b.used_bindings);
        assert_eq!(a.push_constants, b.push_constants, "{fixture}: {name}");
        assert_eq!(vertex_inputs(a), vertex_inputs(b), "{fixture}: {name}");
    }
}

/// The vertex inputs in a form that can be compared.
fn vertex_inputs(entry: &EntryPoint) -> Vec<String> {
    entry
        .vertex_inputs
        .iter()
        .map(|input| format!("{input:?}"))
        .collect()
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
        (
            BindingFlags::BINDLESS_HANDLE_SLOT,
            r#""BINDLESS_HANDLE_SLOT""#,
        ),
        (BindingFlags::ALIASED_BINDING, r#""ALIASED_BINDING""#),
    ] {
        assert_eq!(serde_json::to_string(&flags).unwrap(), json);
        assert_eq!(serde_json::from_str::<BindingFlags>(json).unwrap(), flags);
    }
}
