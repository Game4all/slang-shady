//! Builds a [`ShaderReflection`] from the files slangc writes: reads them, parses the json, and
//! merges in the SPIR-V.

use std::{fs, path::Path};

use crate::{
    error::ReflectionError,
    slangc_json, spirv,
    types::{Binding, ShaderReflection},
};

impl ShaderReflection {
    /// Loads the reflection from the json and the SPIR-V words that slangc wrote for one shader.
    ///
    /// ### Notes
    /// - The shader must have been compiled **targetting a SPIR-V version >= 1.4.**
    /// - The shader must have been compiled **with the flag `-fvk-use-entrypoint-name`** so the slang entrypoints match with SPIR-V
    ///
    pub fn from_sources(json: &str, spirv: &[u32]) -> Result<Self, ReflectionError> {
        let json = slangc_json::parse(json)?;
        let mut reflection = json.flatten()?;
        spirv::apply_spirv_metadata(
            &mut reflection,
            spirv::scan(spirv)?,
            json.has_global_uniforms(),
        )?;
        reflection.bindings.sort_by_key(Binding::slot);
        Ok(reflection)
    }

    /// Reads the reflection json at `json_path` and the SPIR-V binary at `spirv_path`, see
    /// [`ShaderReflection::from_sources`].
    ///
    /// ### Notes
    /// - The shader must have been compiled **targetting a SPIR-V version >= 1.4.**
    /// - The shader must have been compiled **with the flag `-fvk-use-entrypoint-name`** so the slang entrypoints match with SPIR-V
    ///
    pub fn load(
        json_path: impl AsRef<Path>,
        spirv_path: impl AsRef<Path>,
    ) -> Result<Self, ReflectionError> {
        let json_path = json_path.as_ref();
        let json = fs::read_to_string(json_path).map_err(|source| ReflectionError::Io {
            path: json_path.to_owned(),
            source,
        })?;

        let spirv_path = spirv_path.as_ref();
        let bytes = fs::read(spirv_path).map_err(|source| ReflectionError::Io {
            path: spirv_path.to_owned(),
            source,
        })?;

        Self::from_sources(&json, &spirv::get_spirv_words(&bytes)?)
    }
}
