// Invalid for Vulkan, which slangc doesn't report: one entry point with two push constant blocks.
struct Push
{
    float4 tint;
};
[[vk::push_constant]] ConstantBuffer<Push> push;

RWStructuredBuffer<float4> outp;

[shader("compute")]
[numthreads(1, 1, 1)]
void csMain(uniform float4 blebleh)
{
    outp[0] = push.tint + blebleh;
}
