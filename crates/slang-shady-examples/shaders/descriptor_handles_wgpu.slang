// Same mesh as descriptor_handles.slang, but made to work with wgpu.
// wgpu wants only one type of resource per binding slot.

import shared;

struct Camera
{
    float4x4 viewProjection;
    // from the light's point of view, to look up the shadow map
    float4x4 shadowViewProjection;
};

struct Light
{
    float4 direction;
    float4 color;
};

// By default, slangc puts all textures types and buffers types in the same binding slot because Vulkan allows doing that, but wgpu does not.
// That override with `BindlessDescriptorOptions.None` basically instructs slangc to give each descriptor kind its own binding.
export T getDescriptorFromHandle<T>(DescriptorHandle<T> handle)
    where T : IOpaqueDescriptor
{
    return defaultGetDescriptorFromHandle(handle, BindlessDescriptorOptions.None);
}

/// The push constant block, that contains a mix of descriptor handles (essentially indices to the
/// descriptor array of the concerned kind) and good ol' push constants.
struct Push
{
    // handles (indices essentially) to the descriptor array of the concerned resource type
    // a storage buffer: wgpu doesn't allow arrays of uniform buffers
    [Resource("camera")]
    DescriptorHandle<StructuredBuffer<Camera>> camera;
    [Resource("lights")]
    DescriptorHandle<StructuredBuffer<Light>> lights;
    // written by the fragment shader
    [Resource("fragment_count")]
    DescriptorHandle<RWStructuredBuffer<uint>> fragmentCount;
    [Resource("albedo")]
    DescriptorHandle<Texture2D> albedo;
    [Resource("normal")]
    DescriptorHandle<Texture2D> normalMap;
    // an equirectangular or otherwise flattened sky: a cube would be a second kind of texture
    [Resource("sky")]
    DescriptorHandle<Texture2D> sky;
    [Resource("shadow_map")]
    DescriptorHandle<Texture2D> shadowMap;
    // wgpu has no combined image samplers, so this is sampled with `linearSampler`
    [Resource("brdf_lut")]
    DescriptorHandle<Texture2D> brdfLut;
    [Resource("linear")]
    DescriptorHandle<SamplerState> linearSampler;

    // regular push constant data
    [PushConstant("tint")]
    float4 tint;
    [PushConstant("time")]
    float time;
    [PushConstant("light_count")]
    uint lightCount;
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
    Camera camera = push.camera[0];
    output.position = mul(camera.viewProjection, float4(input.position, 1.0));
    output.normal = input.normal;
    output.uv = input.uv;
    output.shadowPosition = mul(camera.shadowViewProjection, float4(input.position, 1.0));
    return output;
}

[shader("fragment")]
float4 fsMain(VertexOut input, uniform Push push) : SV_Target
{
    // counts the shaded fragments
    InterlockedAdd(push.fragmentCount[0], 1);

    float3 bump = push.normalMap.Sample(push.linearSampler, input.uv).xyz * 2.0 - 1.0;
    float3 normal = normalize(input.normal + bump);

    // the depth is compared by hand: a comparison sampler would be a second kind of sampler
    float3 shadowCoords = input.shadowPosition.xyz / input.shadowPosition.w;
    float occluder = push.shadowMap.SampleLevel(push.linearSampler, shadowCoords.xy * 0.5 + 0.5, 0.0).r;
    float shadow = shadowCoords.z <= occluder ? 1.0 : 0.0;

    // the sky lights what the lights don't reach
    float3 lit = push.sky.Sample(push.linearSampler, normal.xy * 0.5 + 0.5).rgb * 0.1;
    for (uint i = 0; i < push.lightCount; i++)
    {
        Light light = push.lights[i];
        float facing = max(dot(normal, -light.direction.xyz), 0.0);
        lit += light.color.rgb * push.brdfLut.Sample(push.linearSampler, float2(facing, 0.5)).r * shadow;
    }
    float pulse = 0.9 + 0.1 * sin(push.time);
    float4 albedo = push.albedo.Sample(push.linearSampler, input.uv);
    return float4(albedo.rgb * lit * pulse, albedo.a) * push.tint;
}
