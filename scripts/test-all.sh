#!/usr/bin/env bash
# Runs the tests once per valid feature combination (vulkan, wgpu, nothing)
set -euo pipefail

cd "$(dirname "$0")/.."

# the features of slang-shady-tests forward to the ones of slang-shady
combinations=("" "vulkan" "wgpu")

for features in "${combinations[@]}"; do
    echo "==> cargo test (features: ${features:-none})"
    cargo test --workspace ${features:+--features "slang-shady-tests/$features"}
done

echo "==> cargo build (features: vulkan + wgpu, must fail)"
if output=$(cargo build -p slang-shady --features vulkan,wgpu 2>&1); then
    echo "enabling both vulkan and wgpu should not compile" >&2
    exit 1
fi

echo "All feature combinations passed."
