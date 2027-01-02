//! `wgpu-types` values, the same types `wgpu` re-exports.

use std::{collections::HashSet, num::NonZeroU32};

use wgpu_types as w;

use super::{ToFormat, ToStageFlags, ToViewDimension, TryToBindingType};
use crate::types::{
    Binding, BindingCardinality, BindingFlags, BindingKind, SampleType, ShaderStage, StorageAccess,
    StorageFormat, TextureDimension, VertexFormat,
};

/// What wgpu can't express.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum WgpuConversionError {
    #[error("wgpu has no combined image samplers, bind the texture and the sampler separately")]
    CombinedImageSampler,
    #[error(
        "the storage texture has no known format: it declares none or an unsupported one, or it \
         was optimized out"
    )]
    UnknownStorageFormat,
    #[error("wgpu has no unbounded arrays, pass the capacity to give this one")]
    UnboundedArray,
    #[error("wgpu doesn't support {0}")]
    UnsupportedFeature(&'static str),
}

impl ToStageFlags for ShaderStage {
    type Output = w::ShaderStages;

    fn to_stage_flags(&self) -> w::ShaderStages {
        match self {
            ShaderStage::Vertex => w::ShaderStages::VERTEX,
            ShaderStage::Fragment => w::ShaderStages::FRAGMENT,
            ShaderStage::Compute => w::ShaderStages::COMPUTE,
        }
    }
}

impl ToStageFlags for HashSet<ShaderStage> {
    type Output = w::ShaderStages;

    fn to_stage_flags(&self) -> w::ShaderStages {
        self.iter().fold(w::ShaderStages::empty(), |flags, stage| {
            flags | stage.to_stage_flags()
        })
    }
}

impl ToViewDimension for TextureDimension {
    type Output = w::TextureViewDimension;

    fn to_view_dimension(&self) -> w::TextureViewDimension {
        match self {
            TextureDimension::D1 => w::TextureViewDimension::D1,
            TextureDimension::D2 => w::TextureViewDimension::D2,
            TextureDimension::D2Array => w::TextureViewDimension::D2Array,
            TextureDimension::D3 => w::TextureViewDimension::D3,
            TextureDimension::Cube => w::TextureViewDimension::Cube,
            TextureDimension::CubeArray => w::TextureViewDimension::CubeArray,
        }
    }
}

fn sample_type(sample_type: SampleType) -> w::TextureSampleType {
    match sample_type {
        SampleType::Float { filterable } => w::TextureSampleType::Float { filterable },
        SampleType::Depth => w::TextureSampleType::Depth,
        SampleType::Sint => w::TextureSampleType::Sint,
        SampleType::Uint => w::TextureSampleType::Uint,
    }
}

fn storage_access(access: StorageAccess) -> w::StorageTextureAccess {
    match access {
        StorageAccess::ReadOnly => w::StorageTextureAccess::ReadOnly,
        StorageAccess::WriteOnly => w::StorageTextureAccess::WriteOnly,
        StorageAccess::ReadWrite => w::StorageTextureAccess::ReadWrite,
    }
}

impl TryToBindingType for BindingKind {
    type Output = w::BindingType;
    type Error = WgpuConversionError;

    /// Buffers get no dynamic offset and no minimum size. A sampler is `Filtering`, or `Comparison`
    /// when it compares depth: the reflection can't tell `NonFiltering` from `Filtering`.
    fn try_to_binding_type(&self) -> Result<w::BindingType, WgpuConversionError> {
        Ok(match *self {
            BindingKind::UniformBuffer => w::BindingType::Buffer {
                ty: w::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            BindingKind::StorageBuffer { read_only } => w::BindingType::Buffer {
                ty: w::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            BindingKind::Sampler { comparison } => w::BindingType::Sampler(if comparison {
                w::SamplerBindingType::Comparison
            } else {
                w::SamplerBindingType::Filtering
            }),
            BindingKind::Texture {
                dimension,
                sample_type: ty,
                multisampled,
            } => w::BindingType::Texture {
                sample_type: sample_type(ty),
                view_dimension: dimension.to_view_dimension(),
                multisampled,
            },
            BindingKind::CombinedImageSampler { .. } => {
                return Err(WgpuConversionError::CombinedImageSampler);
            }
            BindingKind::StorageTexture {
                dimension,
                format,
                access,
            } => w::BindingType::StorageTexture {
                access: storage_access(access),
                format: format
                    .ok_or(WgpuConversionError::UnknownStorageFormat)?
                    .to_format(),
                view_dimension: dimension.to_view_dimension(),
            },
        })
    }
}

impl ToFormat for StorageFormat {
    type Output = w::TextureFormat;

    fn to_format(&self) -> w::TextureFormat {
        use w::TextureFormat as T;
        match self {
            StorageFormat::Rgba32Float => T::Rgba32Float,
            StorageFormat::Rgba16Float => T::Rgba16Float,
            StorageFormat::R32Float => T::R32Float,
            StorageFormat::Rgba8Unorm => T::Rgba8Unorm,
            StorageFormat::Rgba8Snorm => T::Rgba8Snorm,
            StorageFormat::Rg32Float => T::Rg32Float,
            StorageFormat::Rg16Float => T::Rg16Float,
            StorageFormat::Rg11b10Ufloat => T::Rg11b10Ufloat,
            StorageFormat::R16Float => T::R16Float,
            StorageFormat::Rgba16Unorm => T::Rgba16Unorm,
            StorageFormat::Rgb10a2Unorm => T::Rgb10a2Unorm,
            StorageFormat::Rg16Unorm => T::Rg16Unorm,
            StorageFormat::Rg8Unorm => T::Rg8Unorm,
            StorageFormat::R16Unorm => T::R16Unorm,
            StorageFormat::R8Unorm => T::R8Unorm,
            StorageFormat::Rgba16Snorm => T::Rgba16Snorm,
            StorageFormat::Rg16Snorm => T::Rg16Snorm,
            StorageFormat::Rg8Snorm => T::Rg8Snorm,
            StorageFormat::R16Snorm => T::R16Snorm,
            StorageFormat::R8Snorm => T::R8Snorm,
            StorageFormat::Rgba32Sint => T::Rgba32Sint,
            StorageFormat::Rgba16Sint => T::Rgba16Sint,
            StorageFormat::Rgba8Sint => T::Rgba8Sint,
            StorageFormat::R32Sint => T::R32Sint,
            StorageFormat::Rg32Sint => T::Rg32Sint,
            StorageFormat::Rg16Sint => T::Rg16Sint,
            StorageFormat::Rg8Sint => T::Rg8Sint,
            StorageFormat::R16Sint => T::R16Sint,
            StorageFormat::R8Sint => T::R8Sint,
            StorageFormat::Rgba32Uint => T::Rgba32Uint,
            StorageFormat::Rgba16Uint => T::Rgba16Uint,
            StorageFormat::Rgba8Uint => T::Rgba8Uint,
            StorageFormat::R32Uint => T::R32Uint,
            StorageFormat::Rgb10a2Uint => T::Rgb10a2Uint,
            StorageFormat::Rg32Uint => T::Rg32Uint,
            StorageFormat::Rg16Uint => T::Rg16Uint,
            StorageFormat::Rg8Uint => T::Rg8Uint,
            StorageFormat::R16Uint => T::R16Uint,
            StorageFormat::R8Uint => T::R8Uint,
            StorageFormat::R64Uint => T::R64Uint,
        }
    }
}

impl ToFormat for VertexFormat {
    type Output = w::VertexFormat;

    fn to_format(&self) -> w::VertexFormat {
        use w::VertexFormat as V;
        match self {
            VertexFormat::Float32 => V::Float32,
            VertexFormat::Float32x2 => V::Float32x2,
            VertexFormat::Float32x3 => V::Float32x3,
            VertexFormat::Float32x4 => V::Float32x4,
            VertexFormat::Uint32 => V::Uint32,
            VertexFormat::Uint32x2 => V::Uint32x2,
            VertexFormat::Uint32x3 => V::Uint32x3,
            VertexFormat::Uint32x4 => V::Uint32x4,
            VertexFormat::Sint32 => V::Sint32,
            VertexFormat::Sint32x2 => V::Sint32x2,
            VertexFormat::Sint32x3 => V::Sint32x3,
            VertexFormat::Sint32x4 => V::Sint32x4,
            VertexFormat::Float16x2 => V::Float16x2,
            VertexFormat::Float16x4 => V::Float16x4,
        }
    }
}

/// The bind group layout entry of a binding, visible from `visibility`. See
/// [`TryToBindingType::try_to_binding_type`] for what the entry assumes.
///
/// ### Notes
///
/// wgpu has no unbounded arrays, so a [`BindingCardinality::Unbounded`] binding
/// gets `unbounded_capacity` as its `count`. Check against wgpu device limits for max binding
/// arrays size. If none is provided, it will throw an [`WgpuConversionError::UnboundedArray`] error.
///
/// A [`BindingFlags::ALIASED_BINDING`] one is a [`WgpuConversionError::UnsupportedFeature`].
pub fn layout_entry(
    binding: &Binding,
    visibility: w::ShaderStages,
    unbounded_capacity: Option<NonZeroU32>,
) -> Result<w::BindGroupLayoutEntry, WgpuConversionError> {
    if binding.flags.contains(BindingFlags::ALIASED_BINDING) {
        return Err(WgpuConversionError::UnsupportedFeature(
            "multiple descriptors aliasing a single binding slot is not supported with wgpu",
        ));
    }

    let count = match binding.cardinality {
        BindingCardinality::Single => None,
        BindingCardinality::Bounded(count) => Some(count),
        BindingCardinality::Unbounded => {
            Some(unbounded_capacity.ok_or(WgpuConversionError::UnboundedArray)?)
        }
    };

    Ok(w::BindGroupLayoutEntry {
        binding: binding.binding,
        visibility,
        ty: binding.kind.try_to_binding_type()?,
        count,
    })
}
