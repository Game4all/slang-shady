// Combined image-samplers: a texture and its sampler in one binding.
struct Material
{
    Sampler2D albedo;
    float4 tint;
};
ParameterBlock<Material> material;

[[vk::binding(0, 1)]] Sampler2D color;
[[vk::binding(1, 1)]] Sampler2D many[3];
[[vk::binding(2, 1)]] SamplerCube sky;
[[vk::binding(3, 1)]] Sampler2D<float> shadow;
[[vk::binding(4, 1)]] RWStructuredBuffer<float4> output;

[shader("compute")]
[numthreads(1, 1, 1)]
void csMain()
{
    float2 uv = float2(0.5);
    float lit = shadow.SampleCmpLevelZero(uv, 0.5);
    output[0] = color.SampleLevel(uv, 0) + many[1].SampleLevel(uv, 0) + sky.SampleLevel(float3(uv, 1), 0)
        + material.albedo.SampleLevel(uv, 0) * material.tint * lit;
}
