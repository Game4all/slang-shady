// The user attributes that the shaders tag their declarations with that are shared across examples

module shared;

/// Names the application resource that goes in a binding slot, or whose handle or address goes in a
/// push PushConstant field.
[__AttributeUsage(_AttributeTargets.Var)]
public struct ResourceAttribute
{
    string name;
};

/// Describes the sampler that the application creates for a slot.
[__AttributeUsage(_AttributeTargets.Var)]
public struct SamplerConfigAttribute
{
    string filter;
    string addressMode;
    int anisotropy;
};

/// Names the application value that goes in a push PushConstant field.
[__AttributeUsage(_AttributeTargets.Var)]
public struct PushConstantAttribute
{
    string name;
};
