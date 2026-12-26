//! Interface of a slang shader: bindings, push constants and entry points, as [`ShaderReflection`].
//! Built from slangc's reflection json and from the SPIR-V, which fills in what the json leaves
//! out.

pub mod convert;
mod error;
mod load;
mod slangc_json;
mod spirv;
pub mod types;

pub use error::{ReflectionError, SpirvError, UnsupportedType};
pub use spirv::get_spirv_words;
pub use types::{
    Attribute, AttributeArg, Binding, BindingFlags, EntryPoint, GLOBAL_LOOSE_UNIFORMS_BINDING_NAME,
    PushConstantBlock, PushConstantField, ShaderReflection, Slot, VertexInput,
};
