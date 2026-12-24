[__AttributeUsage(_AttributeTargets.Var)]
struct NeedsAttributeAttribute { string name; };

struct Pointers
{
    [NeedsAttribute("a")] float4* a;
    [NeedsAttribute("b")] float4* b;
};

// two entry points taking the same attributed struct: reported once
[shader("compute")]
[numthreads(1, 1, 1)]
void csOne(uniform Pointers p) { p.a[0] = p.b[0]; }

[shader("compute")]
[numthreads(1, 1, 1)]
void csTwo(uniform Pointers p) { p.b[0] = p.a[0]; }
