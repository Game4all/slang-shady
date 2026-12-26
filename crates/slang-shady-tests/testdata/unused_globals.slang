// A loose global that nothing reads, so there is no buffer for it.
uniform float unused;
RWStructuredBuffer<float4> output;

[shader("compute")]
[numthreads(1, 1, 1)]
void csMain()
{
    output[0] = float4(1);
}
