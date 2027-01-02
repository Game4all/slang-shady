//! The conversions of `slang_shady::convert`. Each API has its own feature, and they can't be on
//! together: run with `--features vulkan` or `--features wgpu`.

#[cfg(feature = "vulkan")]
mod vulkan {
    use std::collections::HashSet;

    use slang_shady::{
        convert::{ToBindingType, ToFormat, ToStageFlags, ToViewDimension},
        types::{
            BindingKind, SampleType, ShaderStage, StorageAccess, StorageFormat, TextureDimension,
            VertexFormat,
        },
    };

    // The values are the ones of vulkan_core.h, written out here so a wrong constant in the
    // crate can't be copied over.

    #[test]
    fn stages() {
        assert_eq!(ShaderStage::Vertex.to_stage_flags(), 0x1); // VK_SHADER_STAGE_VERTEX_BIT
        assert_eq!(ShaderStage::Fragment.to_stage_flags(), 0x10); // VK_SHADER_STAGE_FRAGMENT_BIT
        assert_eq!(ShaderStage::Compute.to_stage_flags(), 0x20); // VK_SHADER_STAGE_COMPUTE_BIT

        let set: HashSet<ShaderStage> = [ShaderStage::Vertex, ShaderStage::Compute].into();
        assert_eq!(set.to_stage_flags(), 0x21);
        assert_eq!(HashSet::<ShaderStage>::new().to_stage_flags(), 0);
    }

    #[test]
    fn descriptor_types() {
        let sample_type = SampleType::Float { filterable: true };
        let (dimension, multisampled) = (TextureDimension::D2, false);
        let cases = [
            (BindingKind::Sampler { comparison: true }, 0), // SAMPLER
            (
                BindingKind::CombinedImageSampler {
                    dimension,
                    sample_type,
                    multisampled,
                },
                1, // COMBINED_IMAGE_SAMPLER
            ),
            (
                BindingKind::Texture {
                    dimension,
                    sample_type,
                    multisampled,
                },
                2, // SAMPLED_IMAGE
            ),
            (
                BindingKind::StorageTexture {
                    dimension,
                    format: None,
                    access: StorageAccess::ReadWrite,
                },
                3, // STORAGE_IMAGE
            ),
            (BindingKind::UniformBuffer, 6), // UNIFORM_BUFFER
            (BindingKind::StorageBuffer { read_only: true }, 7), // STORAGE_BUFFER
            (BindingKind::StorageBuffer { read_only: false }, 7),
        ];
        for (kind, expected) in cases {
            assert_eq!(kind.to_binding_type(), expected, "{kind:?}");
        }
    }

    #[test]
    fn view_types() {
        let cases = [
            (TextureDimension::D1, 0),        // TYPE_1D
            (TextureDimension::D2, 1),        // TYPE_2D
            (TextureDimension::D3, 2),        // TYPE_3D
            (TextureDimension::Cube, 3),      // CUBE
            (TextureDimension::D2Array, 5),   // TYPE_2D_ARRAY
            (TextureDimension::CubeArray, 6), // CUBE_ARRAY
        ];
        for (dimension, expected) in cases {
            assert_eq!(dimension.to_view_dimension(), expected, "{dimension:?}");
        }
    }

    #[test]
    fn formats() {
        // a few from each family, including the ones whose spec name differs from ours
        assert_eq!(StorageFormat::Rgba32Float.to_format(), 109); // R32G32B32A32_SFLOAT
        assert_eq!(StorageFormat::Rgba8Unorm.to_format(), 37); // R8G8B8A8_UNORM
        assert_eq!(StorageFormat::Rg11b10Ufloat.to_format(), 122); // B10G11R11_UFLOAT_PACK32
        assert_eq!(StorageFormat::Rgb10a2Unorm.to_format(), 64); // A2B10G10R10_UNORM_PACK32
        assert_eq!(StorageFormat::R64Uint.to_format(), 110); // R64_UINT
        assert_eq!(VertexFormat::Float32x3.to_format(), 106); // R32G32B32_SFLOAT
        assert_eq!(VertexFormat::Float16x2.to_format(), 83); // R16G16_SFLOAT
    }
}

#[cfg(feature = "wgpu")]
mod wgpu {
    use std::{collections::HashSet, num::NonZeroU32};

    use slang_shady::{
        ShaderReflection,
        convert::{ToFormat, ToStageFlags, TryToBindingType, WgpuConversionError, layout_entry},
        types::{
            Binding, BindingCardinality, BindingFlags, BindingKind, ShaderStage, StorageAccess,
            StorageFormat, TextureDimension, VertexFormat,
        },
    };
    use slang_shady_tests::reflect_shader_fixture as reflect;
    use wgpu_types as w;

    fn entry(
        reflection: &ShaderReflection,
        name: &str,
    ) -> Result<w::BindGroupLayoutEntry, WgpuConversionError> {
        let binding = reflection.binding(name).unwrap();
        layout_entry(binding, w::ShaderStages::COMPUTE, None)
    }

    #[test]
    fn layout_entries_of_the_fill_shader() {
        let reflection = reflect("fill");

        let shadow = entry(&reflection, "params.shadow").unwrap();
        assert_eq!(shadow.visibility, w::ShaderStages::COMPUTE);
        assert_eq!(
            shadow.binding,
            reflection.binding("params.shadow").unwrap().binding
        );
        assert_eq!(
            shadow.ty,
            w::BindingType::Texture {
                sample_type: w::TextureSampleType::Depth,
                view_dimension: w::TextureViewDimension::D2,
                multisampled: false,
            }
        );
        assert_eq!(
            entry(&reflection, "params.shadowSampler").unwrap().ty,
            w::BindingType::Sampler(w::SamplerBindingType::Comparison)
        );
        assert_eq!(
            entry(&reflection, "output").unwrap().ty,
            w::BindingType::Buffer {
                ty: w::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            }
        );
        assert_eq!(
            entry(&reflection, "target").unwrap().ty,
            w::BindingType::StorageTexture {
                access: w::StorageTextureAccess::WriteOnly,
                format: w::TextureFormat::Rgba16Float,
                view_dimension: w::TextureViewDimension::D2,
            }
        );
        // every binding of the shader but the combined ones converts
        for binding in &reflection.bindings {
            assert!(
                binding.kind.try_to_binding_type().is_ok(),
                "{}",
                binding.name
            );
        }
    }

    #[test]
    fn what_wgpu_cant_express_is_an_error() {
        let unformatted = Binding {
            name: "target".into(),
            set: 0,
            binding: 0,
            cardinality: BindingCardinality::Single,
            kind: BindingKind::StorageTexture {
                dimension: TextureDimension::D2,
                format: None,
                access: StorageAccess::ReadWrite,
            },
            attributes: vec![],
            flags: BindingFlags::empty(),
        };
        assert_eq!(
            layout_entry(&unformatted, w::ShaderStages::COMPUTE, None),
            Err(WgpuConversionError::UnknownStorageFormat)
        );

        let combined = reflect("combined");
        let error = combined
            .bindings
            .iter()
            .find_map(|binding| layout_entry(binding, w::ShaderStages::FRAGMENT, None).err());
        assert_eq!(error, Some(WgpuConversionError::CombinedImageSampler));
    }

    #[test]
    fn only_aliased_heaps_are_unsupported() {
        let bindless = reflect("bindless");
        let aliased: Vec<_> = bindless
            .bindings
            .iter()
            .filter(|b| b.flags.contains(BindingFlags::ALIASED_BINDING))
            .collect();
        assert!(!aliased.is_empty());
        for binding in aliased {
            assert!(matches!(
                layout_entry(binding, w::ShaderStages::COMPUTE, NonZeroU32::new(8)),
                Err(WgpuConversionError::UnsupportedFeature(_))
            ));
        }

        // a heap alone in its slot converts, once it has a capacity
        let accel = reflect("bindless_accel");
        let heap = accel.binding("__slang_resource_heap").unwrap();
        let capacity = NonZeroU32::new(8);
        let entry = layout_entry(heap, w::ShaderStages::COMPUTE, capacity).unwrap();
        assert_eq!(entry.count, capacity);
    }

    #[test]
    fn the_cardinality_gives_the_count() {
        let reflection = reflect("descriptor_arrays");
        let count = |name, capacity| {
            let binding = reflection.binding(name).unwrap();
            layout_entry(binding, w::ShaderStages::COMPUTE, capacity).map(|entry| entry.count)
        };
        let capacity = NonZeroU32::new(16);

        // only unbounded arrays take the capacity
        for given in [None, capacity] {
            assert_eq!(count("single", given), Ok(None));
            assert_eq!(count("bounded", given), Ok(NonZeroU32::new(4)));
        }
        assert_eq!(count("unbounded", capacity), Ok(capacity));
        assert_eq!(
            count("unbounded", None),
            Err(WgpuConversionError::UnboundedArray)
        );
    }

    #[test]
    fn stages() {
        assert_eq!(
            ShaderStage::Vertex.to_stage_flags(),
            w::ShaderStages::VERTEX
        );
        assert_eq!(
            ShaderStage::Fragment.to_stage_flags(),
            w::ShaderStages::FRAGMENT
        );
        assert_eq!(
            ShaderStage::Compute.to_stage_flags(),
            w::ShaderStages::COMPUTE
        );

        let set: HashSet<ShaderStage> = [ShaderStage::Vertex, ShaderStage::Fragment].into();
        assert_eq!(
            ToStageFlags::to_stage_flags(&set),
            w::ShaderStages::VERTEX_FRAGMENT
        );
    }

    #[test]
    fn formats() {
        assert_eq!(
            StorageFormat::Rg11b10Ufloat.to_format(),
            w::TextureFormat::Rg11b10Ufloat
        );
        assert_eq!(
            StorageFormat::R64Uint.to_format(),
            w::TextureFormat::R64Uint
        );
        assert_eq!(
            VertexFormat::Float16x4.to_format(),
            w::VertexFormat::Float16x4
        );
        assert_eq!(
            VertexFormat::Sint32x3.to_format(),
            w::VertexFormat::Sint32x3
        );
    }
}
