use std::fs;

use build_rs::{input, output};
use slang_shady_build::{SlangCompile, SlangCompileError, WGPU_SPIRV_FLAGS};

/// Compiles each `testdata/*.slang` to `.spv` and `.json` in `OUT_DIR/shaders`.
fn main() {
    let sources_dir = input::cargo_manifest_dir().join("testdata");
    let out_dir = input::out_dir().join("shaders");

    output::rerun_if_changed(&sources_dir);
    output::rerun_if_env_changed("SLANGC");

    // OUT_DIR persists between builds: start clean so removed shaders don't linger
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir).expect("Failed to create the shader output directory");

    let sources = fs::read_dir(&sources_dir)
        .expect("Failed to read testdata/")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "slang"));

    let slangc = SlangCompile::new().flags(WGPU_SPIRV_FLAGS);

    for source in sources {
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
                    "Failed to find slang in the PATH or launch it from SLANGC: {err}"
                ));
                std::process::exit(1);
            }
        }
    }
}
