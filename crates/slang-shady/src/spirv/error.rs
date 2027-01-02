use std::string::FromUtf8Error;

use thiserror::Error;

/// A SPIR-V binary that can't be read.
#[derive(Debug, Error)]
pub enum SpirvError {
    #[error("size is not a multiple of 4 bytes")]
    Misaligned,
    #[error("missing the SPIR-V magic number")]
    MissingMagic,
    #[error("SPIR-V version {major}.{minor} is older than 1.4")]
    UnsupportedVersion { major: u8, minor: u8 },
    #[error("malformed instruction at word {at}")]
    MalformedInstruction { at: usize },
    #[error("truncated {op:?} instruction")]
    Truncated { op: spirv::Op },
    #[error("unterminated entry point name")]
    UnterminatedName,
    #[error("entry point name is not UTF-8")]
    NameNotUtf8(#[from] FromUtf8Error),
}
