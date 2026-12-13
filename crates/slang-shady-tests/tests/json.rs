//! What the reflection json alone says about the testdata shaders.

use slang_shady::{
    Binding, ShaderReflection,
    types::{BindingKind, SampleType, ShaderStage, TextureDimension, VertexFormat},
};
use slang_shady_tests as testdata;

fn load(json: &str) -> ShaderReflection {
    ShaderReflection::from_sources(json, None).unwrap()
}

fn binding<'a>(module: &'a ShaderReflection, name: &str) -> &'a Binding {
    module
        .binding(name)
        .unwrap_or_else(|| panic!("no binding named {name}"))
}

#[test]
fn push_constants_and_vertex_inputs() {
    let module = load(&testdata::get_shader_fixture_reflection_data("triangle"));

    assert!(module.bindings.is_empty());
    let immediates = module.immediates.as_ref().unwrap();
    assert_eq!(immediates.size, 4);
    // the json can't tell which stages use them
    assert!(immediates.stages.is_empty());

    let vertex = &module.entry_points["vsMain"];
    assert_eq!(vertex.stage, Some(ShaderStage::Vertex));
    let inputs: Vec<_> = vertex
        .vertex_inputs
        .iter()
        .map(|i| (i.name.as_str(), i.location, i.format))
        .collect();
    assert_eq!(
        inputs,
        [
            ("pos", 0, VertexFormat::Float32x2),
            ("color", 1, VertexFormat::Float32x3),
        ]
    );

    let fragment = &module.entry_points["fsMain"];
    assert_eq!(fragment.stage, Some(ShaderStage::Fragment));
    assert!(fragment.vertex_inputs.is_empty());
}

#[test]
fn vertex_id_is_not_a_vertex_input() {
    // the vertices come from constants in the shader and SV_VulkanVertexID
    let module = load(&testdata::get_shader_fixture_reflection_data("vertex_id"));

    assert!(module.entry_points["vsMain"].vertex_inputs.is_empty());
    assert_eq!(module.immediates.unwrap().size, 4);
}

#[test]
fn parameter_block_gets_its_own_set_with_an_implicit_buffer() {
    let module = load(&testdata::get_shader_fixture_reflection_data("fill"));

    let slots: Vec<_> = module
        .bindings
        .iter()
        .map(|b| (b.name.as_str(), b.set, b.binding))
        .collect();
    assert_eq!(
        slots,
        [
            ("params", 0, 0),
            ("params.shadow", 0, 1),
            ("params.shadowSampler", 0, 2),
            ("output", 1, 0),
            ("target", 1, 1),
        ]
    );

    assert_eq!(binding(&module, "params").kind, BindingKind::UniformBuffer);
    assert!(matches!(
        binding(&module, "params.shadow").kind,
        BindingKind::Texture {
            sample_type: SampleType::Float { .. },
            ..
        }
    ));
    assert_eq!(
        binding(&module, "output").kind,
        BindingKind::StorageBuffer { read_only: false }
    );
    assert!(matches!(
        binding(&module, "target").kind,
        BindingKind::StorageTexture { .. }
    ));
    assert_eq!(module.entry_points["csMain"].workgroup_size, [8, 8, 1]);
    assert_eq!(module.immediates, None);
}

#[test]
fn combined_image_samplers() {
    let module = load(&testdata::get_shader_fixture_reflection_data("combined"));

    let combined = |dimension| BindingKind::CombinedImageSampler {
        dimension,
        sample_type: SampleType::Float { filterable: true },
        multisampled: false,
    };
    for (name, slot, dimension) in [
        ("material.albedo", (0, 1), TextureDimension::D2),
        ("color", (1, 0), TextureDimension::D2),
        ("many", (1, 1), TextureDimension::D2),
        ("sky", (1, 2), TextureDimension::Cube),
        ("shadow", (1, 3), TextureDimension::D2),
    ] {
        let found = binding(&module, name);
        assert_eq!(
            (found.slot(), found.kind),
            (slot, combined(dimension)),
            "{name}"
        );
    }
    assert_eq!(binding(&module, "many").count.map(|c| c.get()), Some(3));
}

#[test]
fn loose_globals_and_structs_of_resources() {
    let module = load(&testdata::get_shader_fixture_reflection_data("globals"));

    assert!(module.has_global_uniforms);
    let slots: Vec<_> = module
        .bindings
        .iter()
        .map(|b| (b.name.as_str(), b.set, b.binding))
        .collect();
    // binding 0 is the implicit buffer for the loose globals, the struct's fields follow its
    // starting slot
    assert_eq!(
        slots,
        [
            ("tex", 0, 1),
            ("samp", 0, 2),
            ("res.a", 0, 3),
            ("res.b", 0, 4),
            ("outp", 0, 5),
        ]
    );
    assert_eq!(
        binding(&module, "res.b").kind,
        BindingKind::StorageBuffer { read_only: true }
    );
}

#[test]
fn user_attributes_end_up_on_their_bindings() {
    use slang_shady::AttributeArg;

    let module = load(&testdata::get_shader_fixture_reflection_data("named"));
    let named = |name| binding(&module, name).string_attribute("PipelineGlobalResource");

    assert_eq!(named("params"), Some("params"));
    assert_eq!(named("particles"), Some("particles"));
    assert_eq!(named("block.tex"), Some("block.tex"));
    assert_eq!(named("plain"), None);
    assert_eq!(named("block.samp"), None);
    assert_eq!(
        binding(&module, "params")
            .attribute("PipelineGlobalResource")
            .unwrap()
            .arguments,
        [AttributeArg::String("params".into())]
    );
}
