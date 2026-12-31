use std::fs;

use build_rs::{input, output};
use slang_shady_build::{SlangCompile, SlangCompileError, VULKAN_SPIRV_FLAGS};

fn main() {
    let sources_dir = input::cargo_manifest_dir().join("shaders");
    let out_dir = input::out_dir().join("shaders");

    output::rerun_if_changed(&sources_dir);
    output::rerun_if_env_changed("SLANGC");

    fs::create_dir_all(&out_dir).expect("failed to create the shader output directory");

    let slangc = SlangCompile::new()
        .flags(VULKAN_SPIRV_FLAGS)
        .add_include(sources_dir.join("lib"))
        .add_arg("-g0")
        .add_arg("-O3");

    for entry in fs::read_dir(&sources_dir).expect("failed to read shaders/") {
        let source = entry.expect("failed to read shaders/").path();
        if source.extension().is_none_or(|ext| ext != "slang") {
            continue;
        }
        let stem = source.file_stem().unwrap().to_string_lossy();
        let spv = out_dir.join(format!("{stem}.spv"));
        let json = out_dir.join(format!("{stem}.json"));

        match slangc.compile(&source, &spv, &json) {
            Ok(()) => {}
            Err(SlangCompileError::SourceError(stderr)) => {
                // output::error panics on newlines: one call per line
                output::error(&format!("slangc failed to compile {}:", source.display()));
                for line in stderr.lines() {
                    output::error(line);
                }
            }
            Err(SlangCompileError::LaunchError(err)) => {
                output::error(&format!(
                    "failed to find slangc in the PATH or launch it from SLANGC: {err}"
                ));
                std::process::exit(1);
            }
        }
    }
}
