//! Build script utilities to compile Slang shaders into SPIR-V binaries and reflection jsons for use with slang-shady.

use std::{
    ffi::{OsStr, OsString},
    io,
    path::Path,
    process::Command,
};
use thiserror::Error;

/// slangc flags for wgpu's Vulkan passthrough, to pass to [`SlangCompile::flags`]. Order matters:
/// `-profile` applies to the `-target` on its left.
pub const WGPU_SPIRV_FLAGS: &[&str] = &[
    "-target",
    "spirv",
    "-profile",
    "spirv_1_4",
    // no glsl detour: the reflection json describes this emitter's output
    "-emit-spirv-directly",
    // entry points are looked up by name
    "-fvk-use-entrypoint-name",
];

/// slangc flags for a Vulkan renderer, to pass to [`SlangCompile::flags`]. The SPIR-V they
/// emit is version 1.4, which needs Vulkan 1.2, or Vulkan 1.1 with `VK_KHR_spirv_1_4`.
pub const VULKAN_SPIRV_FLAGS: &[&str] = &[
    "-target",
    "spirv",
    "-profile",
    "spirv_1_4",
    "-emit-spirv-directly",
    "-fvk-use-entrypoint-name",
];

/// Why running slangc failed: compiling a shader, or reading its supported language versions.
#[derive(Debug, Error)]
pub enum SlangCompileError {
    /// slangc could not be launched (not in PATH or SLANGC env var)
    #[error("could not launch slangc")]
    LaunchError(#[source] io::Error),
    /// source contains errors, held in the string
    #[error("slangc failed to compile the shader:\n{0}")]
    SourceError(String),
}

/// A slangc invocation that compiles shaders into the SPIR-V binary and its reflection json.
/// Configure it once, then [`compile`](Self::compile) any number of sources with it.
///
/// Arguments go to slangc in the order they were added. The output paths are always set by
/// [`compile`](Self::compile).
///
/// ```no_run
/// # use slang_shady_build::{SlangCompile, WGPU_SPIRV_FLAGS};
/// # use std::path::Path;
/// let slangc = SlangCompile::new()
///     .flags(WGPU_SPIRV_FLAGS)
///     .add_include("shaders/lib")
///     .add_define("DEBUG", "1");
/// slangc.compile(Path::new("a.slang"), Path::new("a.spv"), Path::new("a.json"))?;
/// # Ok::<(), slang_shady_build::SlangCompileError>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct SlangCompile {
    // OsString, not String: include paths need not be UTF-8
    args: Vec<OsString>,
}

impl SlangCompile {
    /// An invocation with no flags: add [`WGPU_SPIRV_FLAGS`], [`VULKAN_SPIRV_FLAGS`] or your own.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds one raw slangc argument.
    pub fn add_arg(mut self, arg: impl AsRef<OsStr>) -> Self {
        self.args.push(arg.as_ref().to_owned());
        self
    }

    /// Adds raw slangc arguments to the list.
    pub fn flags<I, S>(mut self, flags: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        self.args
            .extend(flags.into_iter().map(|flag| flag.as_ref().to_owned()));
        self
    }

    /// Adds a directory to search for `import`ed modules and `#include`d files (`-I`).
    pub fn add_include(self, dir: impl AsRef<Path>) -> Self {
        self.add_arg("-I").add_arg(dir.as_ref())
    }

    /// Defines a preprocessor macro (`-D name=value`).
    pub fn add_define(self, name: &str, value: &str) -> Self {
        self.add_arg("-D").add_arg(format!("{name}={value}"))
    }

    /// Compiles the slang shader `source` into the binary `spv_output_path` and its reflection
    /// `reflection_output_path`. Runs the slangc that the `SLANGC` env var points to, else
    /// `slangc` from the PATH.
    pub fn compile(
        &self,
        source: &Path,
        spv_output_path: &Path,
        reflection_output_path: &Path,
    ) -> Result<(), SlangCompileError> {
        let out = resolve_slangc_command()
            .arg(source)
            .args(&self.args)
            .arg("-o")
            .arg(spv_output_path)
            .arg("-reflection-json")
            .arg(reflection_output_path)
            .output()
            .map_err(SlangCompileError::LaunchError)?;

        if out.status.success() {
            Ok(())
        } else {
            Err(SlangCompileError::SourceError(
                String::from_utf8_lossy(&out.stderr).into_owned(),
            ))
        }
    }
}

#[inline(always)]
fn resolve_slangc_command() -> Command {
    Command::new(std::env::var_os("SLANGC").unwrap_or_else(|| "slangc".into()))
}

/// Whether slangc is available on the host machine and can be launched.
pub fn is_slangc_available() -> bool {
    resolve_slangc_command()
        .arg("-v")
        .output()
        .is_ok_and(|out| out.status.success())
}
