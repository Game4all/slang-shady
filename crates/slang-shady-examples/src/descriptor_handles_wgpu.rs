//! Same as the `descriptor_handles` example, but made to work with wgpu.
//!
//! wgpu only allows one type of resource per binding slot. By default, slangc puts textures and
//! buffers in the same slot when using descriptor handles, so the shader overrides `getDescriptorFromHandle`
//! to split them up. Read-only and read-write storage buffers still share a slot, which is fine as
//! they are one type of descriptor: a single read-write entry covers them. The vertex shader reads
//! from it, so the device needs `Features::VERTEX_WRITABLE_STORAGE`.
//!
//! This examples also:
//! - only uses 2D textures and regular samplers
//! - doesn't use combined image samplers
//! - reaches its buffers through `DescriptorHandle`s instead of pointers since we don't have BDA on wgpu (yet???)
//!
//! # Output
//!
//! This prints the binding slots and the push constants layout.
//!
//! ```sh
//! cargo run -p slang-shady-examples --bin descriptor_handles_wgpu
//! ```

use std::error::Error;

use slang_shady::{
    AttributeArgument, BindingFlags, ShaderReflection, Slot,
    types::{BindingKind, ShaderStage},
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
        concat!(env!("OUT_DIR"), "/shaders/descriptor_handles_wgpu.json"),
        concat!(env!("OUT_DIR"), "/shaders/descriptor_handles_wgpu.spv"),
    )?;

    // Each heap is one BindGroupLayoutEntry: `set` is its bind group, `binding` places it in the
    // group, and `stages` goes in its visibility. Bindings are sorted by set then binding.
    println!("==== reflected bind groups ====");
    println!(
        "In this example all the descriptor sets are created by slangc to serve as descriptor arrays (hence why they all have a BindingFlags::BINDLESS_HANDLE_SLOT flag)"
    );
    // the bindings of a slot are next to each other, one per kind of resource in it
    for heaps in reflection.bindings.chunk_by(|a, b| a.slot() == b.slot()) {
        let heap = &heaps[0];
        // if a descriptor binding is used by slang as a bindless heap, it is flagged with the below flag.
        if !heap.flags.contains(BindingFlags::BINDLESS_HANDLE_SLOT) {
            continue;
        }

        let kind = match heaps {
            [heap] => heap.kind,
            // storage buffers that only differ by their access: at least one of them writes
            _ if heaps
                .iter()
                .all(|h| matches!(h.kind, BindingKind::StorageBuffer { .. })) =>
            {
                BindingKind::StorageBuffer { read_only: false }
            }
            // another type of descriptor in the same slot is something wgpu can't express
            _ => {
                return Err(format!(
                    "set={} binding={} is aliased, wgpu can't express it",
                    heap.set, heap.binding
                )
                .into());
            }
        };

        // A heap is `Unbounded`: the application picks its capacity, and gives it as the `count` of
        // the entry.
        println!(
            "  set={} binding={}, stages={:?}, cardinality={:?}",
            heap.set,
            heap.binding,
            stages_using(&reflection, heap.slot()),
            heap.cardinality,
        );
        println!("    {kind:?}");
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

    // The push constant range of each stage: the bytes that the fields of its entry points cover.
    let ranges = reflection.push_constant_ranges();
    for stage in STAGES {
        if let Some(range) = ranges.get(&stage) {
            println!(" {stage:?} uses bytes {range:?}");
        }
    }

    Ok(())
}
