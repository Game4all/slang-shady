//! The `testdata/` shaders, compiled by the build script, for the tests of slang-shady and its
//! users. They are separate from noise-river's shaders, since the tests need exactly these
//! bindings. `SLANGC` overrides slangc.

use std::{
    fs,
    path::{Path, PathBuf},
};

use slang_shady::ShaderReflection;

/// The directory holding a `<name>.spv` and `<name>.json` per `testdata/<name>.slang`.
pub fn get_shader_fixtures_dir() -> &'static Path {
    Path::new(concat!(env!("OUT_DIR"), "/shaders"))
}

pub fn get_shader_fixture_path(file: &str) -> PathBuf {
    get_shader_fixtures_dir().join(file)
}

/// The reflection json of `<name>.slang`.
pub fn get_shader_fixture_reflection_data(name: &str) -> String {
    fs::read_to_string(get_shader_fixture_path(&format!("{name}.json"))).unwrap()
}

/// The SPIR-V binary of `<name>.slang`.
pub fn get_shader_fixture_spirv_bytes(name: &str) -> Vec<u8> {
    fs::read(get_shader_fixture_path(&format!("{name}.spv"))).unwrap()
}

/// The words of the SPIR-V binary of `<name>.slang`.
pub fn get_shader_fixture_spirv(name: &str) -> Vec<u32> {
    slang_shady::get_spirv_words(&get_shader_fixture_spirv_bytes(name)).unwrap()
}

/// The reflection of `<name>.slang`.
pub fn reflect_shader_fixture(name: &str) -> ShaderReflection {
    ShaderReflection::from_sources(
        &get_shader_fixture_reflection_data(name),
        &get_shader_fixture_spirv(name),
    )
    .unwrap()
}
