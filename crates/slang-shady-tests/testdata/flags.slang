// Every way of declaring a binding that the binding flags tell apart.
struct Frame { float4 camera; };
struct Textures { Texture2D first; Texture2D second; };
struct Material { float4 tint; Texture2D albedo; Textures extra; };
struct Samplers { SamplerState bilinear; }; // no plain data, so no implicit buffer

uniform float time;
ConstantBuffer<Frame> frame;
Texture2D layers[2];
Textures textures;
RWStructuredBuffer<float4> output;
ParameterBlock<Material> material;
ParameterBlock<Samplers> samplers;

[shader("compute")]
[numthreads(1, 1, 1)]
void csMain()
{
    float2 uv = float2(0.5);
    float4 color = layers[0].SampleLevel(samplers.bilinear, uv, 0) + layers[1].Load(int3(0));
    color += textures.first.Load(int3(0)) + textures.second.Load(int3(0));
    color += material.albedo.Load(int3(0)) + material.tint;
    color += material.extra.first.Load(int3(0)) + material.extra.second.Load(int3(0));
    output[0] = color * time + frame.camera;
}
