//! What the reflection says about the testdata shaders: bindings, attributes, push constants and
//! vertex inputs.

use slang_shady::{
    Binding, BindingFlags, GLOBAL_LOOSE_UNIFORMS_BINDING_NAME, PushConstantBlock, ShaderReflection,
    types::{BindingKind, SampleType, ShaderStage, TextureDimension, VertexFormat},
};
use slang_shady_tests as testdata;

fn binding<'a>(module: &'a ShaderReflection, name: &str) -> &'a Binding {
    module
        .binding(name)
        .unwrap_or_else(|| panic!("no binding named {name}"))
}

#[test]
fn push_constants_and_vertex_inputs() {
    let module = testdata::reflect_shader_fixture("triangle");

    assert!(module.bindings.is_empty());
    assert_eq!(module.max_push_constant_size(), 4);
    // only the vertex stage uses the block
    assert_eq!(module.push_constant_stages(), [ShaderStage::Vertex].into());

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
    let module = testdata::reflect_shader_fixture("vertex_id");

    assert!(module.entry_points["vsMain"].vertex_inputs.is_empty());
    assert_eq!(module.max_push_constant_size(), 4);
}

#[test]
fn parameter_block_gets_its_own_set_with_an_implicit_buffer() {
    let module = testdata::reflect_shader_fixture("fill");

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
            sample_type: SampleType::Depth,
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
    let module = testdata::reflect_shader_fixture("combined");

    let float = SampleType::Float { filterable: true };
    for (name, slot, dimension, sample_type) in [
        ("material.albedo", (0, 1), TextureDimension::D2, float),
        ("color", (1, 0), TextureDimension::D2, float),
        ("many", (1, 1), TextureDimension::D2, float),
        ("sky", (1, 2), TextureDimension::Cube, float),
        ("shadow", (1, 3), TextureDimension::D2, SampleType::Depth),
    ] {
        let found = binding(&module, name);
        let expected = BindingKind::CombinedImageSampler {
            dimension,
            sample_type,
            multisampled: false,
        };
        assert_eq!((found.slot(), found.kind), (slot, expected), "{name}");
    }
    assert_eq!(binding(&module, "many").count.map(|c| c.get()), Some(3));
}

#[test]
fn loose_globals_and_structs_of_resources() {
    let module = testdata::reflect_shader_fixture("globals");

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
            ("$Globals", 0, 0),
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
fn bindings_from_loose_globals_are_flagged() {
    let module = testdata::reflect_shader_fixture("globals");
    for found in &module.bindings {
        let expected = if found.name == GLOBAL_LOOSE_UNIFORMS_BINDING_NAME {
            BindingFlags::GLOBAL_LOOSE_UNIFORMS
        } else {
            BindingFlags::GLOBAL_RESOURCE
        };
        assert_eq!(found.flags, expected, "{}", found.name);
    }

    // nothing from a parameter block is global
    let module = testdata::reflect_shader_fixture("fill");
    for name in ["params", "params.shadow", "params.shadowSampler"] {
        assert_eq!(
            binding(&module, name).flags,
            BindingFlags::empty(),
            "{name}"
        );
    }
    for name in ["output", "target"] {
        assert_eq!(
            binding(&module, name).flags,
            BindingFlags::GLOBAL_RESOURCE,
            "{name}"
        );
    }
}

#[test]
fn flags_tell_where_each_binding_was_declared() {
    let module = testdata::reflect_shader_fixture("flags");
    let mut flags: Vec<_> = module
        .bindings
        .iter()
        .map(|b| (b.name.as_str(), b.flags))
        .collect();
    flags.sort_by_key(|&(name, _)| name);

    let uniforms = BindingFlags::GLOBAL_LOOSE_UNIFORMS;
    let global = BindingFlags::GLOBAL_RESOURCE;
    let block = BindingFlags::empty();
    assert_eq!(
        flags,
        [
            (GLOBAL_LOOSE_UNIFORMS_BINDING_NAME, uniforms),
            ("frame", global),
            ("layers", global),
            ("material", block),
            ("material.albedo", block),
            ("material.extra.first", block),
            ("material.extra.second", block),
            ("output", global),
            ("samplers.bilinear", block),
            ("textures.first", global),
            ("textures.second", global),
        ]
    );
}

#[test]
fn no_binding_is_flagged_as_loose_uniforms_without_any() {
    // `unused_globals` declares one, but it's optimized out
    for fixture in ["fill", "named", "combined", "unused_globals"] {
        let module = testdata::reflect_shader_fixture(fixture);
        for found in &module.bindings {
            assert!(
                !found.flags.contains(BindingFlags::GLOBAL_LOOSE_UNIFORMS),
                "{fixture}: {}",
                found.name
            );
        }
    }

    let module = testdata::reflect_shader_fixture("unused_globals");
    assert_eq!(
        binding(&module, "output").flags,
        BindingFlags::GLOBAL_RESOURCE
    );
}

#[test]
fn user_attributes_end_up_on_their_bindings() {
    use slang_shady::AttributeArg;

    let module = testdata::reflect_shader_fixture("named");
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
    let module = testdata::reflect_shader_fixture("push_attrs");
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
    for name in ["csMain", "csOther"] {
        assert_eq!(push_fields(&module, name), expected, "{name}");
        let block = module.entry_points[name].push_constants.as_ref().unwrap();
        assert_eq!(block.size, 72);
        // the struct declaration's, not the variable's
        assert_eq!(block_tags(block), ["push"]);
    }
    assert!(module.entry_points["csIdle"].push_constants.is_none());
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
    let module = testdata::reflect_shader_fixture("uniform_attrs");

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
    let module = testdata::reflect_shader_fixture("distinct_uniforms");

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
    let module = testdata::reflect_shader_fixture("flat_uniform");
    let expected = [field("p.a", 0, 8, &["a"]), field("p.b", 8, 8, &["b"])];

    assert_eq!(push_fields(&module, "csOne"), expected);
    assert_eq!(push_fields(&module, "csTwo"), expected);
}

#[test]
fn push_constants_without_attributes_have_none() {
    let module = testdata::reflect_shader_fixture("push_constants");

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
