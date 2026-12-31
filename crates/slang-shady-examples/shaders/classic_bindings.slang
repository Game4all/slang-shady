// A textured and lit mesh with the classic binding model: every resource has its own
// descriptor binding. No set or binding number is written here nor in the application, the
// attributes tell it what to put in each slot.

import shared;

struct Camera
{
    float4x4 viewProjection;
    float3 lightDirection;
};

struct Material
{
    // plain data goes in an implicit uniform buffer, named after the block
    float4 tint;
    float ambient;

    [Resource("albedo")] Texture2D albedo;
    [Resource("normal")] Texture2D normalMap;
};

[Resource("camera")] ConstantBuffer<Camera> camera;
[Resource("material")] ParameterBlock<Material> material;
[SamplerConfig("linear", "repeat", 8)] SamplerState surfaceSampler;

struct VertexIn
{
    float3 position : POSITION;
    float2 uv : TEXCOORD;
};

struct VertexOut
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD;
};

[shader("vertex")]
VertexOut vsMain(VertexIn input)
{
    VertexOut output;
    output.position = mul(camera.viewProjection, float4(input.position, 1.0));
    output.uv = input.uv;
    return output;
}

[shader("fragment")]
float4 fsMain(VertexOut input) : SV_Target
{
    float3 normal = material.normalMap.Sample(surfaceSampler, input.uv).xyz * 2.0 - 1.0;
    float light = max(dot(normalize(normal), -camera.lightDirection), material.ambient);
    return material.albedo.Sample(surfaceSampler, input.uv) * material.tint * light;
}
