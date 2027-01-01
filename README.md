<div align="center">
    <h1><code>slang-shady</code> 🕶️</h1>
    <i>A rust crate to read Slang compiler reflection metadata </i>
    <br/>
    <hr>
</div>

## What is this

This crate (or rather two crates) aim to provide a simple to use shader reflection API for [Slang](https://shader-slang.org). It reads the reflection JSON written by `slangc`, together with the compiled SPIR-V, to extract binding and type information, so you no longer have to keep descriptor sets and binding numbers up to date by hand in your code.

The crate output is API-neutral data that you can map to `wgpu`, Vulkan (through `ash-rs`, `vulkanalia`, or maybe your own binding, who knows) and the types are serializable so you can combine them with the compiled SPIR-V to turn them into nice shader assets with reflection info built-in


## Installation

Requires `slangc` **2026.16 or newer**, which ships with recent Vulkan SDKs or can be downloaded from the [Slang releases](https://github.com/shader-slang/slang/releases).

In your `Cargo.toml`, add the following:

```toml
[dependencies]
slang-shady = { git = "https://github.com/Game4all/slang-shady" }

[build-dependencies]
slang-shady-build = { git = "https://github.com/Game4all/slang-shady" }
```

## Usage

### 1. (OPTIONAL) Compile your shaders in `build.rs`

```rust
use std::{env, path::PathBuf};

use slang_shady_build::{SlangCompile, WGPU_SPIRV_FLAGS};

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=SLANGC");

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());

    let slangc = SlangCompile::new()
        .flags(WGPU_SPIRV_FLAGS) // or VULKAN_SPIRV_FLAGS for a Vulkan renderer
        .add_include("shaders/lib");
    
    if let Err(err) = slangc.compile(
        "shaders/fill.slang".as_ref(),
        &out_dir.join("fill.spv"),
        &out_dir.join("fill.json"),
    ) {
        // slangc's diagnostics are in the error message
        panic!("{err}");
    }
}
```

### 2. Reflect them

```rust
use slang_shady::ShaderReflection;

fn main() -> Result<(), slang_shady::ReflectionError> {
    let reflection = ShaderReflection::load(
        concat!(env!("OUT_DIR"), "/fill.json"),
        concat!(env!("OUT_DIR"), "/fill.spv"),
    )?;

    // sorted by (set, binding)
    for b in &reflection.bindings {
        println!("set {} binding {} `{}`: {:?}", b.set, b.binding, b.name, b.kind);
    }

    // look up a binding by its name in the shader
    if let Some(shadow) = reflection.binding("params.shadow") {
        let used = reflection.entry_points["csMain"].uses(shadow.slot());
        println!("csMain uses params.shadow: {used}");
    }

    // what to declare in the pipeline layout: the stages with push constants and, for each, the
    // bytes its entry points use
    println!(
        "{} bytes of push constants, used by {:?}",
        reflection.max_push_constant_size(),
        reflection.push_constant_stages()
    );
    for (stage, range) in reflection.push_constant_ranges() {
        println!("{stage:?} uses bytes {range:?}");
    }

    // each entry point has its own push constant block, with the offset of every field and the
    // user attributes on it, like tagged buffer pointers
    for (name, entry) in &reflection.entry_points {
        for field in entry.push_constants.iter().flat_map(|block| &block.fields) {
            println!("{name}: {} at byte {} has {:?}", field.name, field.offset, field.attributes);
        }
    }

    Ok(())
}
```

If you already have the data in memory, use `ShaderReflection::from_sources`, with `get_spirv_words` to turn SPIR-V bytes into words.

Both files are required, and they have to come from the same `slangc` run. If you pick your own flags:

- emit SPIR-V 1.4 or newer, older versions don't list the bindings each entry point uses
- pass `-fvk-use-entrypoint-name`, so that the SPIR-V names its entry points as the reflection metadata does.

### Tagging bindings with attributes

User attributes come through reflection, which lets you match bindings by role instead of by global name, enabling some very cool stuff:

```slang
[__AttributeUsage(_AttributeTargets.Var)]
struct PipelineGlobalResourceAttribute { string name; };

struct Params { float4 a; };

[PipelineGlobalResource("params")] ConstantBuffer<Params> params;
```

```rust
for binding in &reflection.bindings {
    if let Some(attribute) = binding.attribute("PipelineGlobalResource")
        && let [AttributeArg::String(resource)] = &attribute.arguments[..]
    {
        // bind your "params" resource at binding.slot()
    }
}
```

With this not a single hardcoded binding set and binding in the horizon! (At the expense of spending a lil more time automating the bind group creation).

## Examples

The following examples aim to provide a little bit of documentation as to how to use this library:

| Example | What it reflects |
| ------- | ---------------- |
| [`classic_bindings`](crates/slang-shady-examples/src/classic_bindings.rs) | Bindings allocated by slangc, a `ParameterBlock` and user attributes |
| [`descriptor_handles`](crates/slang-shady-examples/src/descriptor_handles.rs) | `DescriptorHandle`s, buffer pointers and push constants |
| [`descriptor_handles_wgpu`](crates/slang-shady-examples/src/descriptor_handles_wgpu.rs) | The same, with non-aliased descriptor heaps that wgpu can express |

Run one with `cargo run -p slang-shady-examples --bin <name>`.

## Converting types to your graphics API

The `slang-shady` crate has additional optional mutually exclusive features to enable graphics API-specific conversion traits.

| Feature name | Extra notes                                                                                            |
|--------------|--------------------------------------------------------------------------------------------------------|
| `wgpu`       |                                                                                                        |
| `vulkan`     | Uses integer constants which may require converting from the int flag in your vulkan binding of choice |

## Tests

```sh
cargo test                # no graphics API
./scripts/test-all.sh     # every valid feature combination (none, vulkan, wgpu)
```

The tests need `slangc`

## License

MIT (see file at repo root)
