struct Push
{
    float4 tint;
};
[[vk::push_constant]] ConstantBuffer<Push> push;

RWStructuredBuffer<float4> outp;

// keeps the push constant read out of the entry point's own body
[noinline]
float4 tinted()
{
    return push.tint;
}

[shader("vertex")]
float4 vsMain() : SV_Position
{
    return float4(0.0);
}

// `uniform` parameters in the entry point translate to push constants too. 
// Not mixed with `push`: Vulkan allows one block per entry point.
[shader("vertex")]
float4 vsUniform(uniform float4 blebleh, uniform float scale) : SV_Position
{
    return blebleh * scale;
}

[shader("fragment")]
float4 fsMain() : SV_Target
{
    return tinted();
}

[shader("compute")]
[numthreads(1, 1, 1)]
void csMain()
{
    outp[0] = push.tint;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void csIdle()
{
    outp[0] = float4(0.0);
}
