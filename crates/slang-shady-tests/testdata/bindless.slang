// `DescriptorHandle`s, whose descriptors slangc gathers into implicit unbounded heaps.
struct Frame { float4 camera; };

struct Handles {
    DescriptorHandle<Texture2D> color;
    DescriptorHandle<Texture2D<uint4>> ids;
    DescriptorHandle<TextureCube> sky;
    DescriptorHandle<Texture2D> shadow;
    DescriptorHandle<SamplerState> linear;
    DescriptorHandle<SamplerComparisonState> compare;
    DescriptorHandle<Sampler2D> combined;
    DescriptorHandle<StructuredBuffer<float4>> colors;
    DescriptorHandle<StructuredBuffer<uint>> indices;
    DescriptorHandle<RWStructuredBuffer<float4>> results;
    DescriptorHandle<RWTexture2D<float4>> target;
    DescriptorHandle<ConstantBuffer<Frame>> frame;
};

[[vk::push_constant]] Handles handles;
uniform float time;
RWStructuredBuffer<float4> output;

[shader("compute")]
[numthreads(1, 1, 1)]
void csMain()
{
    float2 uv = float2(0.5);
    float4 color = handles.color.SampleLevel(handles.linear, uv, 0);
    color += handles.shadow.SampleCmpLevelZero(handles.compare, uv, 0.5);
    color += float4(handles.ids.Load(int3(0)));
    color += handles.sky.SampleLevel(handles.linear, float3(1), 0);
    color += handles.combined.SampleLevel(uv, 0);
    color += handles.colors[handles.indices[0]] + handles.frame.camera;
    handles.results[0] = color;
    handles.target[uint2(0)] = color;
    output[0] = color * time;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void csPlain()
{
    output[1] = time;
}
