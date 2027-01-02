use crate::spirv::SpirvError;
use std::{io, path::PathBuf};

use thiserror::Error;

/// Failures building a [`crate::ShaderReflection`].
#[derive(Debug, Error)]
pub enum ReflectionError {
    #[error("failed to read {}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
    #[error("invalid reflection json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid SPIR-V: {0}")]
    Spirv(#[from] SpirvError),
    #[error(transparent)]
    Unsupported(#[from] UnsupportedType),
    #[error(
        "Slang shader entry point `{name}` isn't in the SPIR-V, make sure it is compiled with `-fvk-use-entrypoint-name` and \
         check that the SPIR-V files comes from the same shader source"
    )]
    EntryPointMismatch { name: String },
}

/// Reflection describes something with no binding or vertex attribute form.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("Type `{name}` isn't supported: {detail}")]
pub struct UnsupportedType {
    /// Parameter name, dotted inside structs and parameter blocks.
    pub name: String,
    pub detail: String,
}
