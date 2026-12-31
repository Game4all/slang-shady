// A textured and lit mesh that declares no binding. Textures and samplers are `DescriptorHandle`s,
// for which slangc makes the descriptor heaps. Buffers are pointers, holding their device address.
// Each entry point takes both in a `uniform` parameter, which slangc puts in the push PushConstants.

import shared;

struct Camera
{
    float4x4 viewProjection;
    // from the light's point of view, to look up the shadow map
    float4x4 shadowViewProjection;
};

// behind a pointer, fields are packed tightly: two float3 would need the scalarBlockLayout feature
struct Light
{
    float4 direction;
    float4 color;
};

/// The push constant block, that contains a mix of device pointers to resources, descriptor handles 
/// (essentially indices to the descriptor array of the concerned kind) and good ol' push constants.
struct Push
{
    // pointers to GPU buffers which are resident in memory
    [Resource("camera")] Camera* camera;
    [Resource("lights")] Light* lights;

    // handles (indices essentially) to the descriptor array of the concerned resource type
    [Resource("albedo")] DescriptorHandle<Texture2D> albedo;
    [Resource("normal")] DescriptorHandle<Texture2D> normalMap;
    [Resource("sky")] DescriptorHandle<TextureCube> sky;
    [Resource("shadow_map")] DescriptorHandle<Texture2D> shadowMap;
    [Resource("brdf_lut")] DescriptorHandle<Sampler2D> brdfLut;
    [Resource("linear")] DescriptorHandle<SamplerState> linearSampler;
    [Resource("shadow_compare")] DescriptorHandle<SamplerComparisonState> shadowSampler;

    // regular push constant data
    [PushConstant("tint")] float4 tint;
    [PushConstant("time")] float time;
    [PushConstant("light_count")] uint lightCount;
};

struct VertexIn
{
    float3 position : POSITION;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD;
};

struct VertexOut
{
    float4 position : SV_Position;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD;
    float4 shadowPosition : SHADOW_POSITION;
};

[shader("vertex")]
VertexOut vsMain(VertexIn input, uniform Push push)
{
    VertexOut output;    
    output.position = mul(push.camera.viewProjection, float4(input.position, 1.0));
    output.normal = input.normal;
    output.uv = input.uv;
    output.shadowPosition = mul(push.camera.shadowViewProjection, float4(input.position, 1.0));
    return output;
}

[shader("fragment")]
float4 fsMain(VertexOut input, uniform Push push) : SV_Target
{
    float3 bump = push.normalMap.Sample(push.linearSampler, input.uv).xyz * 2.0 - 1.0;
    float3 normal = normalize(input.normal + bump);

    float3 shadowCoords = input.shadowPosition.xyz / input.shadowPosition.w;
    float shadow = push.shadowMap.SampleCmpLevelZero(push.shadowSampler, shadowCoords.xy * 0.5 + 0.5, shadowCoords.z);

    // the sky lights what the lights don't reach
    float3 lit = push.sky.Sample(push.linearSampler, normal).rgb * 0.1;
    for (uint i = 0; i < push.lightCount; i++)
    {
        Light light = push.lights[i];
        float facing = max(dot(normal, -light.direction.xyz), 0.0);
        lit += light.color.rgb * push.brdfLut.Sample(float2(facing, 0.5)).r * shadow;
    }
    float pulse = 0.9 + 0.1 * sin(push.time);
    float4 albedo = push.albedo.Sample(push.linearSampler, input.uv);
    return float4(albedo.rgb * lit * pulse, albedo.a) * push.tint;
}
