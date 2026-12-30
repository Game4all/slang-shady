// An acceleration structure handle is an address, slangc makes no heap for it.
struct Handles
{
    DescriptorHandle<RaytracingAccelerationStructure> scene;
    DescriptorHandle<Texture2D> color;
};

[[vk::push_constant]]
Handles handles;
RWStructuredBuffer<float4> output;

[shader("compute")]
[numthreads(1, 1, 1)]
void csMain()
{
    RayDesc ray;
    ray.Origin = float3(0);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0;
    ray.TMax = 1;
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(handles.scene, 0, 0xFF, ray);
    query.Proceed();
    output[0] = query.CommittedRayT() + handles.color.Load(int3(0));
}
