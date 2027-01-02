// A single resource, an array with a length and one without.
[[vk::binding(0, 0)]] Texture2D single;
[[vk::binding(1, 0)]] Texture2D bounded[4];
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> output;
[[vk::binding(0, 1)]] Texture2D unbounded[];

[shader("compute")]
[numthreads(1, 1, 1)]
void csMain(uint3 id : SV_DispatchThreadID)
{
    int3 texel = int3(0);
    output[0] = single.Load(texel) + bounded[id.x].Load(texel) + unbounded[id.x].Load(texel);
}
