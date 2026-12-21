module PEPSKitEnzymeExt

using PEPSKit, MPSKit, TensorKit
using PEPSKit: SVDAdjoint, EighAdjoint, QRAdjoint, CTMRGAlgorithm, dtmap, dtmap!!
using PEPSKit: InfiniteSquareNetwork
using ChainRulesCore: ignore_derivatives, ZeroTangent
using VectorInterface: add!, One
using Enzyme
using Enzyme.EnzymeCore: EnzymeRules

"""
    is_inactive(config, x::Annotation) -> Bool

Check whether the annotated argument `x` should be treated as inactive, i.e. whether no
tangent should be read from or accumulated into `x.dval`. Under runtime activity, Enzyme
may pass an argument that is inactive at run time as a `Duplicated` whose shadow aliases
the primal (`x.dval === x.val`); writing into that shadow would then corrupt the primal.
See https://enzymead.github.io/Enzyme.jl/dev/faq/#faq-runtime-activity.
"""
@inline is_inactive(config, ::Const) = true
@inline is_inactive(config, x::Annotation) = EnzymeRules.runtime_activity(config) && x.dval === x.val

@inline EnzymeRules.inactive_type(::Type{<:SVDAdjoint}) = true
@inline EnzymeRules.inactive_type(::Type{<:QRAdjoint}) = true
@inline EnzymeRules.inactive_type(::Type{<:EighAdjoint}) = true
@inline EnzymeRules.inactive_type(::Type{<:CTMRGAlgorithm}) = true
@inline EnzymeRules.inactive_type(::Type{<:PEPSKit.GradientAlgorithm}) = true

@inline EnzymeRules.inactive(::typeof(PEPSKit.checklattice), args...) = nothing
@inline EnzymeRules.inactive(::typeof(ignore_derivatives), args...) = nothing
@inline EnzymeRules.inactive(::typeof(PEPSKit.eachcoordinate), args...) = nothing

"""
Give every slot of the environment its own tensors.

`C4vCTMRGEnv` stores the same edge tensor in several places, and `Enzyme.make_zero` will
do the same for the environment's shadow. This doesn't play well with the fixed point solver,
which will apply operations to each edge/shadow, so for C4v we have to copy the edges.
"""
_unshare(env::PEPSKit.AbstractCTMRGEnv) = env
_unshare(env::PEPSKit.C4vCTMRGEnv) = PEPSKit.C4vCTMRGEnv(env.corners, map(copy, env.edges))

function _leading_boundary_augmented(config, envinit::Annotation, state::Annotation, alg::Const)
    allocator = PEPSKit.scheduler_allocator(state.val)
    env, info = MPSKit.leading_boundary(envinit.val, state.val, alg.val; allocator)
    env = _unshare(env)
    alg_fixed = PEPSKit._set_fixed_truncation(alg.val, env)
    alg_gauge = PEPSKit._scrambling_env_gauge(alg.val)
    env_conv, _ = PEPSKit.ctmrg_iteration(InfiniteSquareNetwork(state.val), env, alg_fixed, allocator)
    shadow = EnzymeRules.needs_shadow(config) ? Enzyme.make_zero((env, info)) : nothing
    denv = isnothing(shadow) ? nothing : shadow[1]
    primal = EnzymeRules.needs_primal(config) ? (env, info) : nothing
    signs, = PEPSKit.compute_gauge_fix_gauge(env_conv, env, alg_gauge, allocator)
    cache = (env, denv, alg_fixed, signs, allocator)
    return primal, shadow, cache
end

_leading_boundary_reverse!(config, cache, state::Annotation, gradmode::PEPSKit.FixedPointGradient) =
    _leading_boundary_reverse!(config, cache, state, gradmode.solver_alg)
function _leading_boundary_reverse!(config, cache, state::Annotation, solver_alg)
    env, denv, alg_fixed, signs, allocator = cache
    env_ref = deepcopy(env)
    function gauge_fixed_iteration(A, x)
        x′ = PEPSKit.ctmrg_iteration(InfiniteSquareNetwork(A), x, alg_fixed, allocator)[1]
        return PEPSKit.fix_global_phases(PEPSKit.fix_relative_phases(x′, signs, allocator), env_ref)
    end
    inner_mode = Enzyme.set_runtime_activity(ReverseSplitWithPrimal, config)
    fwd, rev = Enzyme.autodiff_thunk(inner_mode, Const{typeof(gauge_fixed_iteration)}, Duplicated, typeof(state), Duplicated{typeof(env)})
    # NOTE: the vjp MUST NOT touch the caller's shadows.  `denv` is the incoming
    # cotangent and is simultaneously `∂E∂x` for the fixed-point solve, and
    # `state.dval` already holds the gradient contributions accumulated by the
    # rest of the reverse sweep. Zeroing either silently destroys the whole gradient.
    # Instead we allocate fresh shadows per evaluation. The Krylov solver also retains
    # the returned vectors, so they MUST NOT alias a buffer we reuse.
    function vjp(Δ)
        dstate = Enzyme.make_zero(state.val)
        denv_scratch = Enzyme.make_zero(env)
        state_dup = Duplicated(state.val, dstate)
        env_dup = Duplicated(env, denv_scratch)
        # Enzyme's split-mode tape is single-use, and this vjp is called once per
        # Krylov iteration, so build a fresh one for each evaluation.
        tape, _, out_shadow = fwd(Const(gauge_fixed_iteration), state_dup, env_dup)
        add!(out_shadow, Δ, One(), One())
        rev(Const(gauge_fixed_iteration), state_dup, env_dup, tape)
        return dstate, denv_scratch
    end
    ∂f(x)::Tuple{Nothing, typeof(state.val), typeof(env)} = (nothing, vjp(x)...)
    ∂A = PEPSKit.fixedpoint_gradient(denv, ∂f, denv, solver_alg)
    if !is_inactive(config, state)
        add!(state.dval, ∂A, One(), One())
    end
    return nothing
end

_leading_boundary_augmented(config, envinit, state, alg, ::PEPSKit.FixedPointGradient) =
    _leading_boundary_augmented(config, envinit, state, alg)
function _leading_boundary_augmented(
        config, envinit::Annotation, state::Annotation, alg::Const, gradmode::PEPSKit.ImplicitGradient
    )
    PEPSKit._check_algorithm_combination(alg.val, gradmode)
    allocator = PEPSKit.scheduler_allocator(state.val)
    env, info = MPSKit.leading_boundary(envinit.val, state.val, alg.val; allocator)
    (env′, _), pullback = PEPSKit._implicit_rrule(gradmode, env, state.val, alg.val, allocator)
    env′ isa typeof(env) || throw(
        ArgumentError(
            "the `ImplicitGradient` pullback for $(typeof(alg.val)) returns an environment of type \
            $(typeof(env′)), not $(typeof(env)), which Enzyme cannot return as the primal"
        )
    )
    # the C4v pullback adds the cotangents of all four edges, so their shadows must not alias
    env = _unshare(env′)
    shadow = EnzymeRules.needs_shadow(config) ? Enzyme.make_zero((env, info)) : nothing
    primal = EnzymeRules.needs_primal(config) ? (env, info) : nothing
    return primal, shadow, (pullback, shadow)
end

function _leading_boundary_reverse!(config, cache, state::Annotation, ::PEPSKit.ImplicitGradient)
    pullback, shadow = cache
    (isnothing(shadow) || is_inactive(config, state)) && return nothing
    _, _, ∂A, _ = pullback((shadow[1], (; U = ZeroTangent())))
    add!(state.dval, ∂A, One(), One())
    return nothing
end

_hook_gradmode(alg_rrule) = something(alg_rrule, PEPSKit.FixedPointGradient())

@noinline function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(PEPSKit.hook_pullback)},
        ::Type{RT},
        ::Const{typeof(MPSKit.leading_boundary)},
        envinit::Annotation,
        state::Annotation,
        alg::Const{<:CTMRGAlgorithm};
        alg_rrule = nothing,
    ) where {RT}
    primal, shadow, cache = _leading_boundary_augmented(config, envinit, state, alg, _hook_gradmode(alg_rrule))
    return EnzymeRules.AugmentedReturn(primal, shadow, cache)
end

@noinline function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(PEPSKit.hook_pullback)},
        ::Type{RT},
        cache,
        ::Const{typeof(MPSKit.leading_boundary)},
        envinit::Annotation,
        state::Annotation,
        alg::Const{<:CTMRGAlgorithm};
        alg_rrule = nothing,
    ) where {RT}
    _leading_boundary_reverse!(config, cache, state, _hook_gradmode(alg_rrule))
    return ntuple(Returns(nothing), 4)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(MPSKit.leading_boundary)},
        ::Type{RT},
        envinit::Annotation,
        state::Annotation,
        alg::Const{<:CTMRGAlgorithm}
    ) where {RT}
    primal, shadow, cache = _leading_boundary_augmented(config, envinit, state, alg)
    return EnzymeRules.AugmentedReturn(primal, shadow, cache)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(MPSKit.leading_boundary)},
        ::Type{RT},
        cache,
        envinit::Annotation,
        state::Annotation,
        alg::Const{<:CTMRGAlgorithm}
    ) where {RT}
    _leading_boundary_reverse!(config, cache, state, PEPSKit.FixedPointGradient().solver_alg)
    return ntuple(Returns(nothing), 3)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(dtmap!!)},
        ::Type{RT},
        f::FA,
        dst::Annotation{<:AbstractArray},
        src::Annotation{<:AbstractArray},
    ) where {RT, FA <: Annotation}
    is_inactive(config, src) || !(eltype(src.val) <: Number) ||
        throw(ArgumentError("differentiating `dtmap` over scalar elements is not supported"))
    RA = eltype(dst.val) <: Number ? Active : Duplicated
    mode = Enzyme.set_runtime_activity(ReverseSplitWithPrimal, config)
    thunks = Dict{Any, Any}()
    pullbacks = Any[]
    for i in eachindex(src.val)
        arg = is_inactive(config, src) ? Const(src.val[i]) : Duplicated(src.val[i], src.dval[i])
        AT = Base.inferencebarrier(typeof(arg))
        fwd, rev = get!(() -> Enzyme.autodiff_thunk(mode, FA, RA, typeof(arg)), thunks, AT)
        tape, primal, shadow = fwd(f, arg)
        dst.val[i] = primal
        # an `Active` result has no shadow (`nothing`): the caller accumulates its cotangent
        # into a zeroed `dst.dval[i]`, which the reverse pass passes to the thunk
        is_inactive(config, dst) || (dst.dval[i] = @something(shadow, zero(primal)))
        push!(pullbacks, (rev, tape, arg))
    end
    primal = EnzymeRules.needs_primal(config) ? dst.val : nothing
    shadow = EnzymeRules.needs_shadow(config) && !isa(dst, Const) ? dst.dval : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, pullbacks)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(dtmap!!)},
        ::Type{RT},
        pullbacks,
        f::FA,
        dst::Annotation{<:AbstractArray},
        src::Annotation{<:AbstractArray},
    ) where {RT, FA <: Annotation}
    active = eltype(dst.val) <: Number
    for (i, (rev, tape, arg)) in zip(eachindex(src.val), pullbacks)
        if active
            rev(f, arg, is_inactive(config, dst) ? zero(dst.val[i]) : dst.dval[i], tape)
        else
            rev(f, arg, tape)
        end
    end
    return (nothing, nothing, nothing)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(dtmap)},
        ::Type{RT},
        f::FA,
        src::Annotation{<:AbstractArray},
    ) where {RT, FA <: Annotation}
    DT = Base.promote_op(f.val, eltype(src.val))
    isconcretetype(DT) || isempty(src.val) ||
        (DT = mapreduce(x -> Base.promote_op(f.val, typeof(x)), typejoin, src.val))
    dst_dval = similar(src.val, DT)
    DT <: Number && fill!(dst_dval, zero(DT))
    dst = Duplicated(similar(src.val, DT), dst_dval)
    pullbacks = EnzymeRules.augmented_primal(config, Const(dtmap!!), Duplicated{typeof(dst.val)}, f, dst, src).tape
    primal = EnzymeRules.needs_primal(config) ? dst.val : nothing
    shadow = EnzymeRules.needs_shadow(config) ? dst.dval : nothing
    tape = (dst, pullbacks)
    return EnzymeRules.augmented_rule_return_type(typeof(config), RT, typeof(tape))(primal, shadow, tape)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(dtmap)},
        ::Type{RT},
        (dst, pullbacks),
        f::FA,
        src::Annotation{<:AbstractArray},
    ) where {RT, FA <: Annotation}
    EnzymeRules.reverse(config, Const(dtmap!!), Duplicated{typeof(dst.val)}, pullbacks, f, dst, src)
    return (nothing, nothing)
end

end
