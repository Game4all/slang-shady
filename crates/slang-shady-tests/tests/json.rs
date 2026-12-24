//! What the reflection json alone says about the testdata shaders.

use slang_shady::{
    Binding, PushConstantBlock, ShaderReflection,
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
    assert_eq!(module.max_push_constant_size(), 4);
    // the json can't tell which stages use the global block: both do
    assert_eq!(
        module.push_constant_stages(),
        [ShaderStage::Vertex, ShaderStage::Fragment].into()
    );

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
    assert_eq!(module.max_push_constant_size(), 4);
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
    assert_eq!(module.max_push_constant_size(), 0);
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

/// `(path, offset, size, attribute names)` of an entry point's push constants.
fn push_fields(module: &ShaderReflection, entry: &str) -> Vec<(String, u32, u32, Vec<String>)> {
    use slang_shady::AttributeArg;

    module.entry_points[entry]
        .push_constants
        .as_ref()
        .unwrap_or_else(|| panic!("{entry} has no push constants"))
        .fields
        .iter()
        .map(|f| {
            let attributes = f
                .attributes
                .iter()
                .map(|a| {
                    assert_eq!(a.name, "NeedsAttribute");
                    match &a.arguments[..] {
                        [AttributeArg::String(name)] => name.clone(),
                        other => panic!("unexpected arguments {other:?}"),
                    }
                })
                .collect();
            (f.name.clone(), f.offset, f.size, attributes)
        })
        .collect()
}

/// The `BlockTag` argument of each of a block's attributes.
fn block_tags(block: &PushConstantBlock) -> Vec<&str> {
    use slang_shady::AttributeArg;

    block
        .attributes
        .iter()
        .map(|a| {
            assert_eq!(a.name, "BlockTag");
            match &a.arguments[..] {
                [AttributeArg::String(name)] => name.as_str(),
                other => panic!("unexpected arguments {other:?}"),
            }
        })
        .collect()
}

fn field(name: &str, offset: u32, size: u32, attrs: &[&str]) -> (String, u32, u32, Vec<String>) {
    (
        name.to_owned(),
        offset,
        size,
        attrs.iter().map(|a| a.to_string()).collect(),
    )
}

#[test]
fn vk_push_constant_fields_have_offsets_across_nested_structs() {
    let module = load(&testdata::get_shader_fixture_reflection_data("push_attrs"));
    let expected = [
        field("push.tint", 0, 8, &["push.tint"]),
        field("push.middle.indices", 8, 8, &["middle.indices"]),
        field("push.middle.inner.verts", 16, 8, &["inner.verts"]),
        field("push.middle.inner.scale", 24, 4, &[]),
        field("push.middle.more", 32, 8, &["middle.more"]),
        field("push.untagged", 40, 4, &[]),
        field("push.tail", 48, 8, &["push.tail"]),
        // an array is one field
        field("push.ids", 56, 12, &[]),
    ];

    assert_eq!(module.max_push_constant_size(), 72);
    // the json can't tell who uses the global block: every entry point gets it
    for name in ["csMain", "csOther", "csIdle"] {
        assert_eq!(push_fields(&module, name), expected, "{name}");
        let block = module.entry_points[name].push_constants.as_ref().unwrap();
        assert_eq!(block.size, 72);
        // the struct declaration's, not the variable's
        assert_eq!(block_tags(block), ["push"]);
    }
    let block = module.entry_points["csMain"]
        .push_constants
        .as_ref()
        .unwrap();
    assert_eq!(
        block
            .field("push.middle.inner.verts")
            .unwrap()
            .string_attribute("NeedsAttribute"),
        Some("inner.verts")
    );
}

#[test]
fn entry_point_uniform_fields_have_offsets_across_nested_structs() {
    let module = load(&testdata::get_shader_fixture_reflection_data(
        "uniform_attrs",
    ));

    assert_eq!(
        push_fields(&module, "csMain"),
        [
            field("args.tint", 0, 8, &["args.tint"]),
            field("args.middle.indices", 8, 8, &["middle.indices"]),
            field("args.middle.inner.verts", 16, 8, &["inner.verts"]),
            field("args.middle.inner.scale", 24, 4, &[]),
            field("args.tail", 32, 8, &["args.tail"]),
            // its own parameter, after the struct
            field("count", 40, 4, &[]),
        ]
    );
    let block = module.entry_points["csMain"]
        .push_constants
        .as_ref()
        .unwrap();
    assert_eq!(block.size, 44);
    assert_eq!(block_tags(block), ["args"]);
    assert_eq!(module.max_push_constant_size(), 44);
}

#[test]
fn entry_points_keep_their_own_uniform_fields() {
    let module = load(&testdata::get_shader_fixture_reflection_data(
        "distinct_uniforms",
    ));

    assert_eq!(
        push_fields(&module, "csFirst"),
        [
            field("first.a", 0, 8, &["first.a"]),
            field("first.count", 8, 4, &[]),
        ]
    );
    assert_eq!(
        push_fields(&module, "csSecond"),
        [
            field("second.count", 0, 4, &[]),
            field("second.b", 8, 8, &["second.b"]),
            field("second.c", 16, 8, &["second.c"]),
        ]
    );
    let tags = |name: &str| {
        block_tags(module.entry_points[name].push_constants.as_ref().unwrap()).join(",")
    };
    assert_eq!(
        (tags("csFirst").as_str(), tags("csSecond").as_str()),
        ("first", "second")
    );
    assert!(module.entry_points["csNone"].push_constants.is_none());
    let size = |name: &str| {
        module.entry_points[name]
            .push_constants
            .as_ref()
            .unwrap()
            .size
    };
    assert_eq!((size("csFirst"), size("csSecond")), (16, 24));
    // the aggregate is the biggest block
    assert_eq!(module.max_push_constant_size(), 24);
}

#[test]
fn entry_points_sharing_a_uniform_struct_each_list_its_fields() {
    let module = load(&testdata::get_shader_fixture_reflection_data(
        "flat_uniform",
    ));
    let expected = [field("p.a", 0, 8, &["a"]), field("p.b", 8, 8, &["b"])];

    assert_eq!(push_fields(&module, "csOne"), expected);
    assert_eq!(push_fields(&module, "csTwo"), expected);
}

#[test]
fn push_constants_without_attributes_have_none() {
    let module = load(&testdata::get_shader_fixture_reflection_data(
        "push_constants",
    ));

    let block = module.entry_points["vsUniform"]
        .push_constants
        .as_ref()
        .unwrap();
    assert!(!block.fields.is_empty());
    assert!(block.fields.iter().all(|f| f.attributes.is_empty()));
    let global = module.entry_points["csMain"]
        .push_constants
        .as_ref()
        .unwrap();
    assert_eq!(global.fields.len(), 1);
    assert_eq!(global.fields[0].name, "push.tint");
    assert!(global.attributes.is_empty());
}
