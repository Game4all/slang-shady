//! Interface of a slang shader: bindings, push constants and entry points, as [`ShaderReflection`].

pub mod convert;
mod error;
mod load;
mod reflect;
mod slangc_json;
mod spirv;
pub mod types;

pub use error::{ReflectionError, UnsupportedType};
pub use spirv::SpirvError;
pub use spirv::get_spirv_words;
pub use types::{
    Attribute, AttributeArgument, BINDLESS_HEAP_BINDING_NAME, Binding, BindingCardinality,
    BindingFlags, EntryPoint, GLOBAL_LOOSE_UNIFORMS_BINDING_NAME, PushConstantBlock,
    PushConstantField, ShaderReflection, Slot, VertexInput,
};
