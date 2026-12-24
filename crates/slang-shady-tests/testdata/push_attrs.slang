[__AttributeUsage(_AttributeTargets.Var)]
struct NeedsAttributeAttribute { string name; };

[__AttributeUsage(_AttributeTargets.Struct)]
struct BlockTagAttribute { string name; };

struct Inner
{
    [NeedsAttribute("inner.verts")] float4* verts;
    float scale;
};

struct Middle
{
    [NeedsAttribute("middle.indices")] uint* indices;
    Inner inner;
    [NeedsAttribute("middle.more")] float* more;
};

[BlockTag("push")]
struct Push
{
    [NeedsAttribute("push.tint")] float4* tint;
    Middle middle;
    uint untagged;
    [NeedsAttribute("push.tail")] uint* tail;
    uint ids[3];
};

// on the variable rather than the struct: not a block attribute
[NeedsAttribute("on-variable")]
[[vk::push_constant]] ConstantBuffer<Push> push;

[shader("compute")]
[numthreads(1, 1, 1)]
void csMain()
{
    push.tint[0] = push.middle.inner.verts[0] * float(push.middle.indices[0] + push.tail[0]) + push.middle.more[0] + float(push.ids[1]);
}

// a second entry point sharing the same block
[shader("compute")]
[numthreads(1, 1, 1)]
void csOther()
{
    push.tint[1] = push.middle.inner.verts[1];
}

// never touches the push constants
[shader("compute")]
[numthreads(1, 1, 1)]
void csIdle() {}
