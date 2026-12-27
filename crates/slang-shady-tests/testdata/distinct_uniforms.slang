[__AttributeUsage(_AttributeTargets.Var)]
struct NeedsAttributeAttribute { string name; };

[__AttributeUsage(_AttributeTargets.Struct)]
struct BlockTagAttribute { string name; };

[BlockTag("first")]
struct First
{
    [NeedsAttribute("first.a")] float4* a;
    uint count;
};

[BlockTag("second")]
struct Second
{
    uint count;
    [NeedsAttribute("second.b")] float4* b;
    [NeedsAttribute("second.c")] uint* c;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void csFirst(uniform First first) { first.a[0] = float4(first.count); }

// the same struct as csFirst
[shader("compute")]
[numthreads(1, 1, 1)]
void csFirstAgain(uniform First first) { first.a[1] = float4(first.count); }

[shader("compute")]
[numthreads(1, 1, 1)]
void csSecond(uniform Second second) { second.b[0] = float4(second.c[0] + second.count); }

// no push constants at all
[shader("compute")]
[numthreads(1, 1, 1)]
void csNone() {}
