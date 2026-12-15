//! Conversions from the neutral [`types`](crate::types) to one graphics API, picked by a cargo
//! feature. The traits are the same whichever API is enabled, only their `Output` changes:
//!
//! - `wgpu`: `wgpu-types` values, the types `wgpu` re-exports.
//! - `vulkan`: the raw integers of the Vulkan spec (`VkFormat`, `VkDescriptorType`, ...), so this
//!   crate needs no Vulkan binding. Wrap them with the binding's `from_raw`, which ash and
//!   vulkanalia both have: `vk::Format::from_raw(format.to_format())`.
//!
//! Both impls cover the same types, so the two features can't be enabled together.

use std::convert::Infallible;

// comptime error if both features are enabled
#[cfg(all(feature = "wgpu", feature = "vulkan"))]
compile_error!("slang-shady: enable only one of the `wgpu` and `vulkan` features");

#[cfg(feature = "vulkan")]
mod vulkan;
#[cfg(feature = "wgpu")]
mod wgpu;

#[cfg(feature = "wgpu")]
pub use wgpu::{WgpuConversionError, layout_entry};

/// Helper trait to convert a [`crate::types::ShaderStage`] to the underlying API stage flags.
pub trait ToStageFlags {
    type Output;

    fn to_stage_flags(&self) -> Self::Output;
}

/// Helper trait to convert a [`crate::types::BindingKind`] to the underlying binding type.
pub trait TryToBindingType {
    type Output;
    type Error;

    fn try_to_binding_type(&self) -> Result<Self::Output, Self::Error>;
}

/// Infallible version of [`TryToBindingType`], for APIs which always have a valid conversion.
pub trait ToBindingType {
    type Output;

    fn to_binding_type(&self) -> Self::Output;
}

impl<T: TryToBindingType<Error = Infallible>> ToBindingType for T {
    type Output = T::Output;

    fn to_binding_type(&self) -> T::Output {
        let Ok(output) = self.try_to_binding_type();
        output
    }
}

/// Helper trait to convert a [`crate::types::TextureDimension`] to the underlying API texture type.
pub trait ToFormat {
    type Output;

    fn to_format(&self) -> Self::Output;
}

///  Helper trait to convert a [`crate::types::TextureDimension`] to the underlying API view dimension.
pub trait ToViewDimension {
    /// `VkImageViewType` or `wgpu::TextureViewDimension`.
    type Output;

    fn to_view_dimension(&self) -> Self::Output;
}
