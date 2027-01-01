//! An example demonstrating bindless rendering configuration with Slang's `DescriptorHandle`s, buffer device addresses and push constants.
//!
//! `shaders/descriptor_handles.slang` declares no binding. Textures and samplers are reached through
//! `DescriptorHandle`s, and buffers through device pointers, which hold their device address.
//!
//! What is meant by descriptor heaps in that example are the descriptor binding arrays slangc declares implicitly to back the `DescriptorHandle`s.
//! It is NOT the resource heaps of the `VK_EXT_descriptor_heap` vulkan extension, as in our case these are ordinary descriptor bindings.
//!
//! slang-shady parses the SPIR-V shader and the compilation metadata to reflect the descriptor
//! arrays slangc created implicitly, backing the descriptor handles and the push constants layout.
//!
//! # Output
//!
//! This prints the layout that reflection parses: the heaps, and where each tagged field is in the
//! push constants.
//!
//! ```sh
//! cargo run -p slang-shady-examples --bin descriptor_handles
//! ```

use std::{collections::HashMap, error::Error};

use slang_shady::{
    AttributeArgument, Binding, BindingFlags, ShaderReflection, Slot, types::ShaderStage,
};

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
        concat!(env!("OUT_DIR"), "/shaders/descriptor_handles.json"),
        concat!(env!("OUT_DIR"), "/shaders/descriptor_handles.spv"),
    )?;

    // The descriptor binding arrays serving as slangc descriptor heaps have one binding per kind of resource and several kinds can share a slot
    let mut heaps: HashMap<Slot, Vec<&Binding>> = HashMap::new();
    for binding in &reflection.bindings {
        // if a descriptor binding is used by slang as a bindless heap, it is flagged with the below flag.
        if binding.flags.contains(BindingFlags::BINDLESS_HANDLE_SLOT) {
            heaps.entry(binding.slot()).or_default().push(binding);
        }
    }

    // a slot is `(set, binding)`, so this orders by set then binding
    let mut heaps: Vec<(Slot, Vec<&Binding>)> = heaps.into_iter().collect();
    heaps.sort_by_key(|&(slot, _)| slot);

    // Each slot is one VkDescriptorSetLayoutBinding of the pipeline layout: `set` and `binding`
    // place it, and `stages` goes in its stageFlags.
    println!("==== reflected descriptor sets ====");
    println!(
        "In this example all the descriptor sets are created by slangc to serve as descriptor arrays (hence why they all have a BindingFlags::BINDLESS_HANDLE_SLOT flag)"
    );
    println!(
        "Bindings may also alias to the same binding slot, so each aliasing binding has a BindingFlags::ALIASED_SLOT flag"
    );
    for &((set, binding), ref kinds) in &heaps {
        // A heap is an unbounded array, so reflection has no length for it (`None`): the application
        // picks the capacity, and gives it as the descriptorCount.
        let max_size = kinds.iter().map(|x| x.count).max().flatten();
        println!(
            "  set={set} binding={binding}, stages={:?}, length={max_size:?}",
            stages_using(&reflection, (set, binding)),
        );
        for heap in kinds {
            println!("    {:?}, flags={:?}", heap.kind, heap.flags);
        }
    }

    // slangc puts the `uniform` parameters of an entry point in the push constants, so each entry point has its own block.
    // Both take the same `Push` struct defined in the shader so it's safe to use one for the 2.
    let push_constant_block = reflection
        .entry_points
        .values()
        .find_map(|entry| entry.push_constants.as_ref())
        .ok_or("the shader has no push PushConstants")?;

    println!(
        "==== push constants ({} bytes total) ====",
        push_constant_block.size
    );

    // Fields are listed flat, each with its offset from the start of the push constant block.
    // A renderer would write every value at `field.offset`, so no offset is hardcoded.
    for field in &push_constant_block.fields {
        // fetch the attributes on each field and print whether it's a resource or a push constant
        let attribute = match (field.attribute("Resource"), field.attribute("PushConstant")) {
            (Some(attribute), _) | (_, Some(attribute)) => {
                let [AttributeArgument::String(name)] = &attribute.arguments[..] else {
                    return Err(format!(
                        "`{}` has a malformed [{}] attribute with weird argument types",
                        field.name, attribute.name
                    )
                    .into());
                };
                format!("[{}(\"{name}\")]", attribute.name)
            }
            _ => {
                return Err(
                    format!("`{}` has neither [Resource] nor [PushConstant]", field.name).into(),
                );
            }
        };
        println!(
            "  byte {:>3}, {:>2} bytes: {attribute} `{}`",
            field.offset, field.size, field.name
        );
    }

    println!("==== push constants used ranges per stage ====");

    // The offset and size of each VkPushPushConstantRange of the pipeline layout: for each stage, the
    // bytes that the fields of its entry points cover.
    let ranges = reflection.push_constant_ranges();
    for stage in STAGES {
        if let Some(range) = ranges.get(&stage) {
            println!(" {stage:?} uses bytes {range:?}");
        }
    }

    Ok(())
}
