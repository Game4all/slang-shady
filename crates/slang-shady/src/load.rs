//! Builds a [`ShaderReflection`] from the files slangc writes: reads them, parses the json, and
//! merges in the SPIR-V.

use std::{fs, path::Path};

use crate::{
    error::ReflectionError,
    slangc_json, spirv,
    types::{Binding, ShaderReflection},
};

impl ShaderReflection {
    /// Loads the reflection from the given json and optional SPIR-V words.
    pub fn from_sources(json: &str, spirv: Option<&[u32]>) -> Result<Self, ReflectionError> {
        let mut reflection = slangc_json::parse(json)?.flatten()?;
        if let Some(words) = spirv {
            spirv::apply_spirv_metadata(&mut reflection, spirv::scan(words)?)?;
        }
        reflection.bindings.sort_by_key(Binding::slot);
        Ok(reflection)
    }

    /// Reads the reflection json at `json_path`, and the SPIR-V binary at `spirv_path` when given.
    pub fn load(
        json_path: impl AsRef<Path>,
        spirv_path: Option<&Path>,
    ) -> Result<Self, ReflectionError> {
        let json_path = json_path.as_ref();
        let json = fs::read_to_string(json_path).map_err(|source| ReflectionError::Io {
            path: json_path.to_owned(),
            source,
        })?;

        let words = spirv_path
            .map(|path| {
                let bytes: Vec<u8> = fs::read(path).map_err(|source| ReflectionError::Io {
                    path: path.to_owned(),
                    source,
                })?;
                Ok::<_, ReflectionError>(spirv::get_spirv_words(&bytes)?)
            })
            .transpose()?;

        Self::from_sources(&json, words.as_deref())
    }
}
