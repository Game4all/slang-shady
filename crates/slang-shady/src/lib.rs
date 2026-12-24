//! Interface of a slang shader: bindings, push constants and entry points, as [`ShaderReflection`].
//! Built from slangc's reflection json, and optionally from the SPIR-V too, which fills in what the
//! json leaves out.

pub mod convert;
mod error;
mod load;
mod slangc_json;
mod spirv;
pub mod types;

pub use error::{ReflectionError, SpirvError, UnsupportedType};
pub use spirv::get_spirv_words;
pub use types::{
    Attribute, AttributeArg, Binding, EntryPoint, GLOBALS_NAME, PushConstantBlock,
    PushConstantField, ShaderReflection, Slot, VertexInput,
};
