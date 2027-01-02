//! What the shader reflection says about the testdata shaders: bindings, attributes, push constants and vertex inputs.

use std::{collections::HashSet, num::NonZeroU32};

use slang_shady::{
    AttributeArgument, BINDLESS_HEAP_BINDING_NAME, Binding, BindingCardinality, BindingFlags,
    GLOBAL_LOOSE_UNIFORMS_BINDING_NAME, PushConstantBlock, ShaderReflection, Slot,
    types::{
        BindingKind, SampleType, ShaderStage, StorageAccess, StorageFormat, TextureDimension,
        VertexFormat,
    },
};
use slang_shady_tests as testdata;

fn binding<'a>(module: &'a ShaderReflection, name: &str) -> &'a Binding {
    module
        .binding(name)
        .unwrap_or_else(|| panic!("no binding named {name}"))
}

fn bounded(count: u32) -> BindingCardinality {
    BindingCardinality::Bounded(NonZeroU32::new(count).unwrap())
}

#[test]
fn resource_arrays_have_their_cardinality() {
    let module = testdata::reflect_shader_fixture("descriptor_arrays");
    let found: Vec<_> = module
        .bindings
        .iter()
        .map(|b| (b.name.as_str(), b.slot(), b.cardinality, b.kind))
        .collect();

    let texture = texture_2d(SampleType::Float { filterable: true });
    let output = BindingKind::StorageBuffer { read_only: false };
    assert_eq!(
        found,
        [
            ("single", (0, 0), BindingCardinality::Single, texture),
            ("bounded", (0, 1), bounded(4), texture),
            ("output", (0, 2), BindingCardinality::Single, output),
            ("unbounded", (1, 0), BindingCardinality::Unbounded, texture),
        ]
    );
    let entry = &module.entry_points["csMain"];
    for found in &module.bindings {
        assert!(entry.uses(found.slot()), "{}", found.name);
    }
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

    let found: Vec<_> = module
        .bindings
        .iter()
        .map(|b| (b.name.as_str(), b.slot(), b.kind))
        .collect();

    let shadow = BindingKind::Texture {
        dimension: TextureDimension::D2,
        sample_type: SampleType::Depth,
        multisampled: false,
    };

    let comparison = BindingKind::Sampler { comparison: true };
    let storage = BindingKind::StorageBuffer { read_only: false };
    // the shader only writes to it, slang doesn't decorate that
    let target = BindingKind::StorageTexture {
        dimension: TextureDimension::D2,
        format: Some(StorageFormat::Rgba16Float),
        access: StorageAccess::WriteOnly,
    };

    assert_eq!(
        found,
        [
            ("params", (0, 0), BindingKind::UniformBuffer),
            ("params.shadow", (0, 1), shadow),
            ("params.shadowSampler", (0, 2), comparison),
            ("output", (1, 0), storage),
            ("target", (1, 1), target),
        ]
    );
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

    assert_eq!(binding(&module, "many").cardinality, bounded(3));
    let entry = &module.entry_points["csMain"];
    for found in &module.bindings {
        assert!(entry.uses(found.slot()), "{}", found.name);
    }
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
        binding(&module, GLOBAL_LOOSE_UNIFORMS_BINDING_NAME).kind,
        BindingKind::UniformBuffer
    );
    assert_eq!(
        binding(&module, "res.b").kind,
        BindingKind::StorageBuffer { read_only: true }
    );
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
fn optimized_out_loose_globals_have_no_binding() {
    // `unused_globals` declares one, but nothing reads it
    let module = testdata::reflect_shader_fixture("unused_globals");
    let names: Vec<_> = module.bindings.iter().map(|b| b.name.as_str()).collect();
    assert_eq!(names, ["output"]);
}

#[test]
fn user_attributes_end_up_on_their_bindings() {
    let module = testdata::reflect_shader_fixture("named");
    let arguments = |name| {
        binding(&module, name)
            .attribute("PipelineGlobalResource")
            .map(|a| a.arguments.clone())
    };
    let string = |value: &str| Some(vec![AttributeArgument::String(value.into())]);

    assert_eq!(arguments("params"), string("params"));
    assert_eq!(arguments("particles"), string("particles"));
    assert_eq!(arguments("block.tex"), string("block.tex"));
    assert_eq!(arguments("plain"), None);
    assert_eq!(arguments("block.samp"), None);
}

/// `(path, offset, size, attribute names)` of an entry point's push constants.
fn push_fields(module: &ShaderReflection, entry: &str) -> Vec<(String, u32, u32, Vec<String>)> {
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
                        [AttributeArgument::String(name)] => name.clone(),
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
    block
        .attributes
        .iter()
        .map(|a| {
            assert_eq!(a.name, "BlockTag");
            match &a.arguments[..] {
                [AttributeArgument::String(name)] => name.as_str(),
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
            .attribute("NeedsAttribute")
            .unwrap()
            .arguments,
        [AttributeArgument::String("inner.verts".into())]
    );
    assert_eq!(
        block.attribute("BlockTag").unwrap().arguments,
        [AttributeArgument::String("push".into())]
    );
    // it is on the variable, not on the block
    assert!(block.attribute("NeedsAttribute").is_none());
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

    // two entry points taking the same struct each list its fields and attributes
    for name in ["csFirst", "csFirstAgain"] {
        assert_eq!(
            push_fields(&module, name),
            [
                field("first.a", 0, 8, &["first.a"]),
                field("first.count", 8, 4, &[]),
            ],
            "{name}"
        );
    }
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

/// The slot and kind of each bindless heap.
fn heaps(module: &ShaderReflection) -> Vec<(Slot, BindingKind)> {
    module
        .bindings
        .iter()
        .filter(|b| b.flags.contains(BindingFlags::BINDLESS_HANDLE_SLOT))
        .map(|b| {
            assert_eq!(b.name, BINDLESS_HEAP_BINDING_NAME);
            assert_eq!(b.cardinality, BindingCardinality::Unbounded);
            (b.slot(), b.kind)
        })
        .collect()
}

fn texture_2d(sample_type: SampleType) -> BindingKind {
    BindingKind::Texture {
        dimension: TextureDimension::D2,
        sample_type,
        multisampled: false,
    }
}

#[test]
fn descriptor_handles_are_reflected_as_their_heaps() {
    let module = testdata::reflect_shader_fixture("bindless");
    let float = SampleType::Float { filterable: true };

    let expected = [
        ((1, 0), BindingKind::Sampler { comparison: false }),
        ((1, 0), BindingKind::Sampler { comparison: true }),
        (
            (1, 1),
            BindingKind::CombinedImageSampler {
                dimension: TextureDimension::D2,
                sample_type: float,
                multisampled: false,
            },
        ),
        // `color` and `shadow` are the same type of handle, sampled both ways
        ((1, 2), texture_2d(float)),
        ((1, 2), texture_2d(SampleType::Depth)),
        ((1, 2), texture_2d(SampleType::Uint)),
        (
            (1, 2),
            BindingKind::Texture {
                dimension: TextureDimension::Cube,
                sample_type: float,
                multisampled: false,
            },
        ),
        // `colors` and `indices` are alike once reduced to a kind
        ((1, 2), BindingKind::StorageBuffer { read_only: true }),
        ((1, 2), BindingKind::StorageBuffer { read_only: false }),
        ((1, 2), BindingKind::UniformBuffer),
        (
            (1, 2),
            BindingKind::StorageTexture {
                dimension: TextureDimension::D2,
                format: None,
                access: StorageAccess::WriteOnly,
            },
        ),
    ];
    let found = heaps(&module);
    assert_eq!(found.len(), expected.len(), "{found:?}");
    assert_eq!(
        found.into_iter().collect::<HashSet<_>>(),
        expected.into_iter().collect()
    );

    // `(1, 1)` holds one kind, the other slots of the set several
    for heap in module.bindings.iter().filter(|b| b.set == 1) {
        let aliased = heap.flags.contains(BindingFlags::ALIASED_BINDING);
        assert_eq!(aliased, heap.binding != 1, "{:?}", heap.kind);
    }

    // the constant buffer heap isn't taken for the loose globals
    let declared: Vec<_> = module
        .bindings
        .iter()
        .filter(|b| !b.flags.contains(BindingFlags::BINDLESS_HANDLE_SLOT))
        .map(|b| (b.name.as_str(), b.slot()))
        .collect();
    assert_eq!(
        declared,
        [
            (GLOBAL_LOOSE_UNIFORMS_BINDING_NAME, (0, 0)),
            ("output", (0, 1))
        ]
    );

    for slot in [(1, 0), (1, 1), (1, 2)] {
        assert!(module.entry_points["csMain"].uses(slot), "{slot:?}");
        assert!(!module.entry_points["csPlain"].uses(slot), "{slot:?}");
    }
}

#[test]
fn acceleration_structure_handles_have_no_heap() {
    let module = testdata::reflect_shader_fixture("bindless_accel");
    assert_eq!(
        heaps(&module),
        [((1, 2), texture_2d(SampleType::Float { filterable: true }))]
    );
}
