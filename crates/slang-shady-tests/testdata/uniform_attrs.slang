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
};

[BlockTag("args")]
struct Args
{
    [NeedsAttribute("args.tint")] float4* tint;
    Middle middle;
    [NeedsAttribute("args.tail")] uint* tail;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void csMain(uniform Args args, uniform uint count)
{
    args.tint[0] = args.middle.inner.verts[0] * float(args.middle.indices[0] + args.tail[0] + count);
}
