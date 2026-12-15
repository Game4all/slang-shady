//! Raw Vulkan values. Enums are `i32` and flags `u32`, which is what `from_raw` of ash and
//! vulkanalia takes. The constants are the ones of the Vulkan spec (`vulkan_core.h`), under the
//! same names.

use std::{collections::HashSet, convert::Infallible};

use super::{ToFormat, ToStageFlags, ToViewDimension, TryToBindingType};
use crate::types::{BindingKind, ShaderStage, StorageFormat, TextureDimension, VertexFormat};

// VkShaderStageFlagBits
const VK_SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const VK_SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

// VkDescriptorType
const VK_DESCRIPTOR_TYPE_SAMPLER: i32 = 0;
const VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: i32 = 1;
const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: i32 = 2;
const VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: i32 = 3;
const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: i32 = 6;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: i32 = 7;

// VkImageViewType
const VK_IMAGE_VIEW_TYPE_1D: i32 = 0;
const VK_IMAGE_VIEW_TYPE_2D: i32 = 1;
const VK_IMAGE_VIEW_TYPE_3D: i32 = 2;
const VK_IMAGE_VIEW_TYPE_CUBE: i32 = 3;
const VK_IMAGE_VIEW_TYPE_2D_ARRAY: i32 = 5;
const VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: i32 = 6;

// VkFormat
const VK_FORMAT_R8_UNORM: i32 = 9;
const VK_FORMAT_R8_SNORM: i32 = 10;
const VK_FORMAT_R8_UINT: i32 = 13;
const VK_FORMAT_R8_SINT: i32 = 14;
const VK_FORMAT_R8G8_UNORM: i32 = 16;
const VK_FORMAT_R8G8_SNORM: i32 = 17;
const VK_FORMAT_R8G8_UINT: i32 = 20;
const VK_FORMAT_R8G8_SINT: i32 = 21;
const VK_FORMAT_R8G8B8A8_UNORM: i32 = 37;
const VK_FORMAT_R8G8B8A8_SNORM: i32 = 38;
const VK_FORMAT_R8G8B8A8_UINT: i32 = 41;
const VK_FORMAT_R8G8B8A8_SINT: i32 = 42;
const VK_FORMAT_A2B10G10R10_UNORM_PACK32: i32 = 64;
const VK_FORMAT_A2B10G10R10_UINT_PACK32: i32 = 68;
const VK_FORMAT_R16_UNORM: i32 = 70;
const VK_FORMAT_R16_SNORM: i32 = 71;
const VK_FORMAT_R16_UINT: i32 = 74;
const VK_FORMAT_R16_SINT: i32 = 75;
const VK_FORMAT_R16_SFLOAT: i32 = 76;
const VK_FORMAT_R16G16_UNORM: i32 = 77;
const VK_FORMAT_R16G16_SNORM: i32 = 78;
const VK_FORMAT_R16G16_UINT: i32 = 81;
const VK_FORMAT_R16G16_SINT: i32 = 82;
const VK_FORMAT_R16G16_SFLOAT: i32 = 83;
const VK_FORMAT_R16G16B16A16_UNORM: i32 = 91;
const VK_FORMAT_R16G16B16A16_SNORM: i32 = 92;
const VK_FORMAT_R16G16B16A16_UINT: i32 = 95;
const VK_FORMAT_R16G16B16A16_SINT: i32 = 96;
const VK_FORMAT_R16G16B16A16_SFLOAT: i32 = 97;
const VK_FORMAT_R32_UINT: i32 = 98;
const VK_FORMAT_R32_SINT: i32 = 99;
const VK_FORMAT_R32_SFLOAT: i32 = 100;
const VK_FORMAT_R32G32_UINT: i32 = 101;
const VK_FORMAT_R32G32_SINT: i32 = 102;
const VK_FORMAT_R32G32_SFLOAT: i32 = 103;
const VK_FORMAT_R32G32B32_UINT: i32 = 104;
const VK_FORMAT_R32G32B32_SINT: i32 = 105;
const VK_FORMAT_R32G32B32_SFLOAT: i32 = 106;
const VK_FORMAT_R32G32B32A32_UINT: i32 = 107;
const VK_FORMAT_R32G32B32A32_SINT: i32 = 108;
const VK_FORMAT_R32G32B32A32_SFLOAT: i32 = 109;
const VK_FORMAT_R64_UINT: i32 = 110;
const VK_FORMAT_B10G11R11_UFLOAT_PACK32: i32 = 122;

impl ToStageFlags for ShaderStage {
    type Output = u32;

    fn to_stage_flags(&self) -> u32 {
        match self {
            ShaderStage::Vertex => VK_SHADER_STAGE_VERTEX_BIT,
            ShaderStage::Fragment => VK_SHADER_STAGE_FRAGMENT_BIT,
            ShaderStage::Compute => VK_SHADER_STAGE_COMPUTE_BIT,
        }
    }
}

impl ToStageFlags for HashSet<ShaderStage> {
    type Output = u32;

    fn to_stage_flags(&self) -> u32 {
        self.iter()
            .fold(0, |flags, stage| flags | stage.to_stage_flags())
    }
}

impl TryToBindingType for BindingKind {
    type Output = i32;
    type Error = Infallible;

    fn try_to_binding_type(&self) -> Result<i32, Infallible> {
        Ok(match self {
            BindingKind::Sampler { .. } => VK_DESCRIPTOR_TYPE_SAMPLER,
            BindingKind::CombinedImageSampler { .. } => VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            BindingKind::Texture { .. } => VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            BindingKind::StorageTexture { .. } => VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            BindingKind::UniformBuffer => VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            BindingKind::StorageBuffer { .. } => VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        })
    }
}

impl ToViewDimension for TextureDimension {
    type Output = i32;

    fn to_view_dimension(&self) -> i32 {
        match self {
            TextureDimension::D1 => VK_IMAGE_VIEW_TYPE_1D,
            TextureDimension::D2 => VK_IMAGE_VIEW_TYPE_2D,
            TextureDimension::D3 => VK_IMAGE_VIEW_TYPE_3D,
            TextureDimension::Cube => VK_IMAGE_VIEW_TYPE_CUBE,
            TextureDimension::D2Array => VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            TextureDimension::CubeArray => VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
        }
    }
}

impl ToFormat for StorageFormat {
    type Output = i32;

    fn to_format(&self) -> i32 {
        use StorageFormat::*;
        match self {
            Rgba32Float => VK_FORMAT_R32G32B32A32_SFLOAT,
            Rgba16Float => VK_FORMAT_R16G16B16A16_SFLOAT,
            R32Float => VK_FORMAT_R32_SFLOAT,
            Rgba8Unorm => VK_FORMAT_R8G8B8A8_UNORM,
            Rgba8Snorm => VK_FORMAT_R8G8B8A8_SNORM,
            Rg32Float => VK_FORMAT_R32G32_SFLOAT,
            Rg16Float => VK_FORMAT_R16G16_SFLOAT,
            Rg11b10Ufloat => VK_FORMAT_B10G11R11_UFLOAT_PACK32,
            R16Float => VK_FORMAT_R16_SFLOAT,
            Rgba16Unorm => VK_FORMAT_R16G16B16A16_UNORM,
            Rgb10a2Unorm => VK_FORMAT_A2B10G10R10_UNORM_PACK32,
            Rg16Unorm => VK_FORMAT_R16G16_UNORM,
            Rg8Unorm => VK_FORMAT_R8G8_UNORM,
            R16Unorm => VK_FORMAT_R16_UNORM,
            R8Unorm => VK_FORMAT_R8_UNORM,
            Rgba16Snorm => VK_FORMAT_R16G16B16A16_SNORM,
            Rg16Snorm => VK_FORMAT_R16G16_SNORM,
            Rg8Snorm => VK_FORMAT_R8G8_SNORM,
            R16Snorm => VK_FORMAT_R16_SNORM,
            R8Snorm => VK_FORMAT_R8_SNORM,
            Rgba32Sint => VK_FORMAT_R32G32B32A32_SINT,
            Rgba16Sint => VK_FORMAT_R16G16B16A16_SINT,
            Rgba8Sint => VK_FORMAT_R8G8B8A8_SINT,
            R32Sint => VK_FORMAT_R32_SINT,
            Rg32Sint => VK_FORMAT_R32G32_SINT,
            Rg16Sint => VK_FORMAT_R16G16_SINT,
            Rg8Sint => VK_FORMAT_R8G8_SINT,
            R16Sint => VK_FORMAT_R16_SINT,
            R8Sint => VK_FORMAT_R8_SINT,
            Rgba32Uint => VK_FORMAT_R32G32B32A32_UINT,
            Rgba16Uint => VK_FORMAT_R16G16B16A16_UINT,
            Rgba8Uint => VK_FORMAT_R8G8B8A8_UINT,
            R32Uint => VK_FORMAT_R32_UINT,
            Rgb10a2Uint => VK_FORMAT_A2B10G10R10_UINT_PACK32,
            Rg32Uint => VK_FORMAT_R32G32_UINT,
            Rg16Uint => VK_FORMAT_R16G16_UINT,
            Rg8Uint => VK_FORMAT_R8G8_UINT,
            R16Uint => VK_FORMAT_R16_UINT,
            R8Uint => VK_FORMAT_R8_UINT,
            R64Uint => VK_FORMAT_R64_UINT,
        }
    }
}

impl ToFormat for VertexFormat {
    type Output = i32;

    fn to_format(&self) -> i32 {
        use VertexFormat::*;
        match self {
            Float32 => VK_FORMAT_R32_SFLOAT,
            Float32x2 => VK_FORMAT_R32G32_SFLOAT,
            Float32x3 => VK_FORMAT_R32G32B32_SFLOAT,
            Float32x4 => VK_FORMAT_R32G32B32A32_SFLOAT,
            Uint32 => VK_FORMAT_R32_UINT,
            Uint32x2 => VK_FORMAT_R32G32_UINT,
            Uint32x3 => VK_FORMAT_R32G32B32_UINT,
            Uint32x4 => VK_FORMAT_R32G32B32A32_UINT,
            Sint32 => VK_FORMAT_R32_SINT,
            Sint32x2 => VK_FORMAT_R32G32_SINT,
            Sint32x3 => VK_FORMAT_R32G32B32_SINT,
            Sint32x4 => VK_FORMAT_R32G32B32A32_SINT,
            Float16x2 => VK_FORMAT_R16G16_SFLOAT,
            Float16x4 => VK_FORMAT_R16G16B16A16_SFLOAT,
        }
    }
}
