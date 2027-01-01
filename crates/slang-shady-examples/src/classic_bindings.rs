//! An example demonstrating reflection of the classic binding model: every resource has its own
//! descriptor binding.
//!
//! `shaders/classic_bindings.slang` tags what it declares with user attributes. Nothing here names a
//! set or a binding number: slang-shady reflects them from the SPIR-V shader and the compilation
//! metadata, with the attributes telling what goes in each slot.
//!
//! # Output
//!
//! This prints each reflected binding with its attributes. The plain data of the `material`
//! `ParameterBlock` is in an implicit uniform buffer named after the block, and its textures are
//! sibling bindings in the same set.
//!
//! ```sh
//! cargo run -p slang-shady-examples --bin classic_bindings
//! ```

use std::error::Error;

use slang_shady::{AttributeArgument, ShaderReflection, Slot, types::ShaderStage};

/// In pipeline order, to print them the same way on every run.
const STAGES: [ShaderStage; 3] = [
    ShaderStage::Vertex,
    ShaderStage::Fragment,
    ShaderStage::Compute,
];

/// The stages of the entry points that use a slot.
fn stages_using(reflection: &ShaderReflection, slot: Slot) -> Vec<ShaderStage> {
    STAGES
        .into_iter()
        .filter(|&stage| {
            reflection
                .entry_points
                .values()
                .any(|entry| entry.stage == Some(stage) && entry.uses(slot))
        })
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    // Build the shader reflection from BOTH the compiled SPIR-V and the slangc reflection metadata.
    let reflection = ShaderReflection::load(
        concat!(env!("OUT_DIR"), "/shaders/classic_bindings.json"),
        concat!(env!("OUT_DIR"), "/shaders/classic_bindings.spv"),
    )?;

    // Each binding is one entry of a descriptor set layout, and they are sorted by set then binding.
    println!("==== reflected descriptor sets ====");
    for binding in &reflection.bindings {
        // `count` is the length of a resource array, `None` for a single resource
        println!(
            "  set={} binding={}, stages={:?}, length={:?}",
            binding.set,
            binding.binding,
            stages_using(&reflection, binding.slot()),
            binding.count,
        );
        println!("    {:?}, flags={:?}", binding.kind, binding.flags);

        // fetch the attributes on each binding, they tell the application what to put in the slot
        let attribute = if let Some(resource) = binding.attribute("Resource") {
            let [AttributeArgument::String(name)] = &resource.arguments[..] else {
                return Err(format!(
                    "`{}` has a [Resource] attribute with weird argument types",
                    binding.name
                )
                .into());
            };
            format!("[Resource(\"{name}\")]")
        } else if let Some(config) = binding.attribute("SamplerConfig") {
            // an attribute can have several arguments, of different types
            let [
                AttributeArgument::String(filter),
                AttributeArgument::String(address_mode),
                AttributeArgument::Int(anisotropy),
            ] = &config.arguments[..]
            else {
                return Err(format!("`{}` has a malformed [SamplerConfig]", binding.name).into());
            };
            format!("[SamplerConfig(\"{filter}\", \"{address_mode}\", {anisotropy})]")
        } else {
            return Err(format!(
                "`{}` has neither [Resource] nor [SamplerConfig]",
                binding.name
            )
            .into());
        };
        println!("    {attribute} `{}`", binding.name);
    }

    Ok(())
}
